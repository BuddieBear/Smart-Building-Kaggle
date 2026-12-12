"""Dimension-independent per-AHU-group Supervisory Offline RL wrapper on top of the winning `mpc` base.

Key invariants:
  1. Topology-invariant: operates per AHU group g = 0..K-1 with a fixed STATE_DIM=34 state vector
     and ACTION_DIM=4 bounded action in [-1, 1]^4, so it transfers zero-shot to any unseen building.
  2. Strict zero-anchor: when supervisor is None or returns zeros (a_g == 0), this controller
     reproduces `mpc` (ArrivalFeedbackPolicy + airflow-weighted return air) to machine precision (<1e-12).
  3. 100% causal: uses only current/past observations, public building metadata, and online-identified
     RLS parameters. Zero building IDs, weather IDs, or future leakage.
  4. Action masking: inactive action dimensions are forced to 0.0 both at execution and in logged
     transitions so the offline critic learns clean credit assignment.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "baselines"
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import loader as _base_loader

STATE_DIM = 34
ACTION_DIM = 4
_SPH = 12.0

# Action scaling constants calibrated from Step 2 diagnostics (98.7% energy, 1.3% comfort):
PREHEAT_LEAD_SCALE_H = 2.0      # a0 in [-1, 1] -> [-2.0, +2.0] h start shift (+ eco precool if a0<0 warm)
OCC_LO_SHIFT_K = 0.60           # a1 in [-1, 1] -> [-0.60, +0.60] K shift on occupied lower bound
OCC_HI_SHIFT_K = 0.70           # a2 in [-1, 1] -> [-0.70, +0.70] K shift on occupied upper bound
COMFORT_COST_LOG_SCALE = 2.5    # a3 in [-1, 1] -> comfort_cost * exp(2.5*a3) in [0.082x, 12.18x]
PRE_WINDOW_MAX_H = 7.5          # widest pre-conditioning window when a0 > 0

_MPC_NS = _base_loader.build("mpc")
_BaseArrivalPolicy = _MPC_NS["ArrivalFeedbackPolicy"]
_BaseSubmissionPolicy = _MPC_NS["SubmissionPolicy"]
_to_float32 = _MPC_NS["_to_float32"]
_to_int32 = _MPC_NS["_to_int32"]


class SupervisoryPhysicsPolicy(_BaseArrivalPolicy):
    """Wraps `mpc` (ArrivalFeedbackPolicy) with a pluggable per-AHU-group supervisor.

    `supervisor` protocol (optional; None -> exact base):
      - reset(num_ahus: int, n_zones: int) -> None
      - act(states: np.ndarray [K, STATE_DIM], masks: np.ndarray [K, ACTION_DIM],
            step: int, info: dict) -> np.ndarray [K, ACTION_DIM] in [-1, 1]
    """

    name = "supervisory_mpc_offline_rl"

    def __init__(self, building_meta_data, action_spec=None, supervisor=None):
        self.supervisor = supervisor
        super().__init__(building_meta_data, action_spec)

    def reset(self):
        super().reset()
        G = len(self.groups)
        self._sup_prev_tg = None
        self._sup_prev_out_hist = []  # circular buffer of past 12 steps of per-group outdoor temp
        self._sup_prev_run = np.zeros(G, dtype=np.float64)
        self._sup_actions = np.zeros((G, ACTION_DIM), dtype=np.float64)
        self._sup_masks = np.zeros((G, ACTION_DIM), dtype=np.float64)
        self._sup_states = np.zeros((G, STATE_DIM), dtype=np.float32)
        self._sup_active_group_idx = None
        self._sup_pre_window_override = None
        self._sup_last_obs_states = None
        self._sup_last_actions = None
        self._sup_last_masks = None
        self._sup_group_area = np.array(
            [float(np.sum(self.zone_area[g])) if g.size else 1.0 for g in self.groups],
            dtype=np.float64,
        )
        self._sup_group_mean_area = np.array(
            [float(np.mean(self.zone_area[g])) if g.size else 1.0 for g in self.groups],
            dtype=np.float64,
        )
        self._sup_group_ua_ratio = np.array(
            [float(np.sum(self.zone_ua[g])) / max(float(np.sum(self.zone_area[g])), 1.0) if g.size else 0.0
             for g in self.groups],
            dtype=np.float64,
        )
        if self.supervisor is not None and hasattr(self.supervisor, "reset"):
            self.supervisor.reset(G, self.n_zones)

    # ------------------------------------------------- state & action mask
    def _compute_states_and_masks(self, obs, temperature, free_est):
        G = len(self.groups)
        hour = self._hour(obs)
        h_rad = hour * math.pi / 12.0
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else (
            self.start_hour <= hour < self.end_hour
        )
        soon = self._soon(obs)
        # Predict whether today is a comfort day without mutating _track_day state
        comfort_day = self._comfort_day(obs, now)
        rem_to_start = (self.start_hour - hour) % 24.0
        rem_to_end = max(0.0, (self.end_hour - hour) % 24.0) if now else 0.0
        if now and hour >= self.end_hour:
            rem_to_end = 0.0

        occ_present = self._occupied(obs)
        occ_raw = float(obs[self.occupancy_index]) if self.occupancy_index is not None else 0.0
        if not np.isfinite(occ_raw):
            occ_raw = 0.0
        occ_per_zone = float(np.clip(occ_raw / max(self.n_zones, 1), 0.0, 4.0) / 4.0)

        last_occ = self.step_count if occ_present else self._last_occupied_step
        hours_since_occ = max(0.0, (self.step_count - last_occ) / _SPH)
        long_setback = (self.step_count - last_occ) > self.night_lift_long_steps

        # Predict released status causally (peek without mutating self._released)
        if not now:
            released_est = False
        elif occ_present:
            released_est = False
        elif self._released:
            released_est = True
        else:
            next_empty = self._empty_steps + 1
            rel_afternoon = self.release_enabled and (next_empty >= self.release_empty_steps) and (hour >= self.release_hour)
            rel_empty_day = (
                self.empty_day_release_enabled
                and (not self._seen_this_window)
                and (next_empty >= self.empty_day_steps)
            )
            released_est = bool(rel_afternoon or rel_empty_day)

        out_g = self._group_outside(obs)
        if self._sup_prev_out_hist:
            out_1h_ago = self._sup_prev_out_hist[0]
            dout_1h = out_g - out_1h_ago
        else:
            dout_1h = np.zeros(G, dtype=np.float64)

        weight_e, weight_g = self._energy_weights()
        gas_ratio = weight_g / max(weight_e, 1e-9)
        water = self._temperature(obs, self.water_sensor, "supply_water_temperature_sensor", 340.0)

        c_lo, c_hi = float(self.comfort_band[0]), float(self.comfort_band[1])
        target_y = c_lo + float(self.parameters["comfort_margin"]) + self.y_target_margin_K
        cap_y = int(max(self.LONG_MAX_LEAD_H, PRE_WINDOW_MAX_H) * _SPH) + 1

        states = np.zeros((G, STATE_DIM), dtype=np.float32)
        masks = np.zeros((G, ACTION_DIM), dtype=np.float32)

        tg_curr = np.zeros(G, dtype=np.float64)
        for i, group in enumerate(self.groups):
            if not group.size:
                continue
            tg = self._gmean(temperature, i)
            tg_curr[i] = tg
            t_min = float(np.min(temperature[group]))
            t_q25 = float(np.quantile(temperature[group], 0.25))
            t_max = float(np.max(temperature[group]))
            slow_g = self._gmean(self.slow_temperature, i)
            dt_prev = 0.0 if self._sup_prev_tg is None else float(tg - self._sup_prev_tg[i])
            f_mean = self._gmean(free_est, i)
            f_min = float(np.min(free_est[group]))

            cool_r = self._cool_rate(i, tg, out_g[i])
            heat_r = self._heat_rate(i, tg, out_g[i])
            ready_i = 1.0 if self._ready(i) else 0.0
            if self._ready(i):
                pred_lead_h = self._lead_steps(i, tg, out_g[i], target_y, cap_y) / _SPH
            else:
                pred_lead_h = max(0.0, (target_y - tg) / max(heat_r * _SPH, 0.2))
            lead_ratio = float(np.clip(pred_lead_h / max(rem_to_start, 0.25), 0.0, 3.0) / 3.0)

            states[i] = np.array([
                # Schedule & clock (7)
                math.sin(h_rad),
                math.cos(h_rad),
                1.0 if now else 0.0,
                1.0 if soon else 0.0,
                1.0 if comfort_day else 0.0,
                float(np.clip(rem_to_start / 8.0, 0.0, 1.0)),
                float(np.clip(rem_to_end / 13.0, 0.0, 1.0)),
                # Setback & occupancy (5)
                1.0 if long_setback else 0.0,
                float(np.clip(math.log1p(min(hours_since_occ, 168.0)) / 5.0, 0.0, 1.5)),
                1.0 if occ_present else 0.0,
                occ_per_zone,
                1.0 if released_est else 0.0,
                # Group thermal state (8)
                float(np.clip((tg - c_lo) / 10.0, -4.0, 4.0)),
                float(np.clip((t_min - c_lo) / 10.0, -4.0, 4.0)),
                float(np.clip((t_q25 - c_lo) / 10.0, -4.0, 4.0)),
                float(np.clip((t_max - c_hi) / 10.0, -4.0, 4.0)),
                float(np.clip((slow_g - tg) / 5.0, -4.0, 4.0)),
                float(np.clip(dt_prev, -3.0, 3.0) / 2.0),
                float(np.clip(f_mean, -5.0, 5.0) / 3.0),
                float(np.clip(f_min, -8.0, 5.0) / 3.0),
                # Weather & TOU (5)
                float(np.clip((out_g[i] - 290.0) / 20.0, -3.0, 3.0)),
                float(np.clip((out_g[i] - tg) / 20.0, -3.5, 3.0)),
                float(np.clip(dout_1h[i], -5.0, 5.0) / 5.0),
                float((weight_e - 0.96) / 0.05),
                float((gas_ratio - 0.48) / 0.04),
                # Identified dynamics & geometry/plant scale (9)
                float(np.clip(cool_r / 0.5, -2.5, 1.0)),
                float(np.clip(heat_r / 1.0, 0.0, 3.5)),
                ready_i,
                lead_ratio,
                float(np.clip(self._sup_group_ua_ratio[i], 0.0, 5.0) / 5.0),
                float(math.log1p(self._sup_group_mean_area[i]) / 5.0),
                float((self.num_ahus / max(self.n_zones, 1)) * 10.0),
                float(self._sup_prev_run[i]),
                float(np.clip((water - 330.0) / 20.0, -2.0, 2.0)),
            ], dtype=np.float32)

            # Action masks (strictly 0 when outside active regime!)
            pre_active = (not now) and comfort_day and (0.0 < rem_to_start <= PRE_WINDOW_MAX_H)
            occ_active = now and (not released_est)
            cc_active = occ_active or (pre_active and (soon or (self._y_started is not None and bool(self._y_started[i]))))
            masks[i, 0] = 1.0 if pre_active else 0.0
            masks[i, 1] = 1.0 if occ_active else 0.0
            masks[i, 2] = 1.0 if occ_active else 0.0
            masks[i, 3] = 1.0 if cc_active else 0.0

        self._sup_prev_tg = tg_curr
        self._sup_prev_out_hist.append(out_g.copy())
        if len(self._sup_prev_out_hist) > 12:
            self._sup_prev_out_hist.pop(0)
        return states, masks

    # ----------------------------------------- hook 1: pre-conditioning a0
    def _lead_band(self, obs, low, temperature):
        # Fast exact zero-anchor path when all a0 == 0
        a0 = self._sup_actions[:, 0] * self._sup_masks[:, 0]
        if not np.any(np.abs(a0) > 1e-12):
            return super()._lead_band(obs, low, temperature)

        # Save mutable attributes we modulate cleanly
        saved_window = self.y_window_hours
        saved_max_lead = self.y_max_lead_hours
        saved_arr_lead = self.arrival_lead_hours
        saved_keep_wu = self.y_keep_wu_ramp
        saved_offsets = self._arrival_offset.copy()

        remaining = (self.start_hour - self._hour(obs)) % 24.0
        delta_h = PREHEAT_LEAD_SCALE_H * a0  # [-2.0, +2.0] h per group

        # Inject per-group delta_h into ctrl_y's _arrival_offsets_active mechanism
        # (carefully combining with ArrivalFeedbackPolicy's offset when active!)
        eligible_long = (
            self.step_count - self._last_occupied_step > self.night_lift_long_steps
            and remaining <= self.LONG_MAX_LEAD_H
            and self._comfort_day(obs, False)
        )
        base_off = self._arrival_offset if (eligible_long and self.feedback_enabled) else np.zeros(len(self.groups))
        combined_off = base_off + delta_h

        # Widen window / cap if any group asks for earlier start
        max_pos = float(np.max(np.maximum(delta_h, 0.0)))
        if max_pos > 0.0:
            self.y_window_hours = max(self.y_window_hours, min(PRE_WINDOW_MAX_H, self.y_window_hours + max_pos))
            self.y_max_lead_hours = max(self.y_max_lead_hours, min(PRE_WINDOW_MAX_H, self.y_max_lead_hours + max_pos))

        # Run ArrivalFeedbackPolicy's morning bookkeeping, but pass combined_off to ctrl_y
        if eligible_long and self._morning is None and self.occupancy_index is not None:
            self._morning = dict(
                due=self.step_count + round(remaining * 12),
                arrival=None,
                started={},
                heat={},
                ready_since={},
                errors={},
                offsets=self._arrival_offset.tolist(),
            )
        self._arrival_offsets_active = combined_off
        try:
            # Call GroupPolicy._lead_band directly so ArrivalFeedbackPolicy does not overwrite _arrival_offsets_active
            result = _MPC_NS["GroupPolicy"]._lead_band(self, obs, low, temperature)
        finally:
            self._arrival_offsets_active = None
            self.y_window_hours = saved_window
            self.y_max_lead_hours = saved_max_lead
            self.arrival_lead_hours = saved_arr_lead
            self.y_keep_wu_ramp = saved_keep_wu

        if eligible_long and self._morning is not None and self._y_started is not None:
            for i in np.flatnonzero(self._y_started):
                self._morning["started"].setdefault(int(i), self.step_count)

        # If a0[i] < 0 (requesting later start to save 05h pre-heat energy), also allow scaling down
        # Wu's fixed last-hour ramp / arrival_lead clamp proportionally for that group if not yet y_started
        neg_groups = np.flatnonzero(a0 < -1e-6)
        if neg_groups.size and remaining <= 1.5 and self._comfort_day(obs, False):
            base_standby = self._night_lift(obs, self._standby_band(temperature)[0], temperature)
            full = self.comfort_band[0] + float(self.parameters["comfort_margin"]) * self._size_w_margin
            recovery = max(1.0, float(self.parameters["recovery_steps"]))
            clamp = np.minimum(full, temperature + np.maximum((full - temperature) / recovery, 0.0))
            for i in neg_groups:
                group = self.groups[i]
                if not group.size:
                    continue
                if self._y_started is not None and self._y_started[i]:
                    continue
                # Shrink arrival lead & wu ramp horizon down as a0 -> -1
                eff_arr = max(0.08, saved_arr_lead * (1.0 + 0.85 * a0[i]))  # down to 0.08h (~1 step) at a0=-1
                eff_soon_h = max(0.10, 1.0 + 0.90 * a0[i])                  # down to 0.10h at a0=-1
                r = base_standby[group].copy()
                if remaining <= eff_soon_h:
                    prog = float(np.clip(1.0 - remaining / max(eff_soon_h, 0.1), 0.0, 1.0))
                    want = self.eco_band[0] + prog * (full[group] - self.eco_band[0])
                    want = np.minimum(want, temperature[group] + np.maximum((want - temperature[group]) / recovery, 0.0))
                    r = np.maximum(r, want)
                lead_zone = remaining <= eff_arr * self._size_w_lead[group]
                r = np.where(lead_zone, np.maximum(r, clamp[group]), r)
                result[group] = np.minimum(result[group], r)
        return result

    # ----------------------------------------- hook 2: band modulation (a0 precool, a1, a2)
    def _band(self, obs, temperature):
        low, high, now = super()._band(obs, temperature)
        a = self._sup_actions * self._sup_masks
        if not np.any(np.abs(a[:, :3]) > 1e-12):
            return low, high, now

        recovery = max(1.0, float(self.parameters["recovery_steps"]))
        # Invert Wu's recovery clamp, apply bounded shifts, re-apply recovery clamp
        raw_low = np.where(low > temperature, temperature + recovery * (low - temperature), low)
        raw_high = np.where(high < temperature, temperature - recovery * (temperature - high), high)

        modified = False
        if now and not self._released:
            for i, group in enumerate(self.groups):
                if not group.size:
                    continue
                d_lo = OCC_LO_SHIFT_K * a[i, 1]
                d_hi = OCC_HI_SHIFT_K * a[i, 2]
                if abs(d_lo) > 1e-12 or abs(d_hi) > 1e-12:
                    raw_low[group] += d_lo
                    raw_high[group] += d_hi
                    # Maintain safe positive deadband (>= 1.5 K) so heating & cooling never fight
                    mid = 0.5 * (raw_low[group] + raw_high[group])
                    too_narrow = (raw_high[group] - raw_low[group]) < 1.5
                    if np.any(too_narrow):
                        raw_low[group] = np.where(too_narrow, mid - 0.75, raw_low[group])
                        raw_high[group] = np.where(too_narrow, mid + 0.75, raw_high[group])
                    modified = True
        elif not now:
            # Economizer pre-cooling opportunity when a0 < 0 in warm pre-arrival
            out_g = self._group_outside(obs)
            c_hi = float(self.comfort_band[1])
            for i, group in enumerate(self.groups):
                if not group.size or a[i, 0] >= -1e-6:
                    continue
                tg = self._gmean(temperature, i)
                if tg > c_hi - 0.5 and out_g[i] < tg - 0.5:
                    target_hi = c_hi - 0.5 * (-a[i, 0])
                    raw_high[group] = np.minimum(raw_high[group], target_hi)
                    modified = True

        if modified:
            low = np.minimum(raw_low, temperature + np.maximum(raw_low - temperature, 0.0) / recovery)
            high = np.maximum(raw_high, temperature - np.maximum(temperature - raw_high, 0.0) / recovery)
            self._last_low = low.copy()
        return low, high, now

    # ----------------------------------------- hook 3: comfort_cost scaling (a3) in _choose_ahu
    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        # Identify which AHU group index this is
        g_idx = self._sup_active_group_idx
        if g_idx is None:
            for idx, grp in enumerate(self.groups):
                if grp.size == group.size and np.array_equal(grp, group):
                    g_idx = idx
                    break
        a3 = float(self._sup_actions[g_idx, 3] * self._sup_masks[g_idx, 3]) if g_idx is not None else 0.0
        if abs(a3) <= 1e-12:
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        saved_cc = self.parameters["comfort_cost"]
        self.parameters["comfort_cost"] = saved_cc * math.exp(COMFORT_COST_LOG_SCALE * a3)
        try:
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        finally:
            self.parameters["comfort_cost"] = saved_cc

    # ----------------------------------------- main get_action orchestration
    def get_action(self, obs):
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        # Replicate observer temperature prediction (read-only, zero state mutation!)
        observed = self._zone_temperatures(flat_obs)
        slow_est = observed.copy() if self.slow_temperature is None else self.slow_temperature.copy()

        # Compute exact observer temperature & free drift for state features WITHOUT mutating ResidualPolicy._drift_calls
        outside_ahu = np.array([
            self._temperature(flat_obs, index, "outside_air_temperature_sensor", 290.0)
            for index in self.outside_obs
        ])
        outside = outside_ahu[self.zone_ahu]
        mode = bool(flat_obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True

        # Linear drift estimate (read-only; avoids mutating self._drift_calls or self.record)
        def _readonly_drift(temp, out_v, md):
            feats = self._features(temp, out_v, md, slow_est)
            raw = np.einsum("ij,ij->i", self.theta[:, :5], feats) + self.residual
            return np.clip(raw, -self.drift_clip_K, 5.0)

        temp_est = observed.copy()
        if self.history and int(self.parameters["observation_delay"]) == 1:
            last = self.history[-1]
            d0 = _readonly_drift(observed, last["outside"], last["mode"])
            gain = self.theta[:, 5] / 1000.0
            temp_est = (observed + d0 + gain * (last["conductance"] * last["supply"] + last["reheat"])) / (
                1.0 + gain * last["conductance"]
            )
            temp_est = np.clip(temp_est, observed - 8.0, observed + 8.0)
        free_est = _readonly_drift(temp_est, outside, mode)

        # Temporarily set _r2_obs so _energy_weights() reads the current hour cleanly
        prev_r2 = getattr(self, "_r2_obs", None)
        self._r2_obs = flat_obs
        saved_slow = self.slow_temperature
        if self.slow_temperature is None:
            self.slow_temperature = slow_est
        try:
            states, masks = self._compute_states_and_masks(flat_obs, temp_est, free_est)
        finally:
            self.slow_temperature = saved_slow
            if prev_r2 is not None:
                self._r2_obs = prev_r2

        if self.supervisor is not None:
            raw_act = np.asarray(
                self.supervisor.act(states, masks, self.step_count, info={"hour": self._hour(flat_obs)}),
                dtype=np.float64,
            )
            raw_act = np.clip(np.nan_to_num(raw_act, nan=0.0, posinf=0.0, neginf=0.0), -1.0, 1.0)
            masked_act = raw_act * masks
        else:
            masked_act = np.zeros((len(self.groups), ACTION_DIM), dtype=np.float64)

        self._sup_states = states
        self._sup_masks = masks
        self._sup_actions = masked_act
        self._sup_last_obs_states = states.copy()
        self._sup_last_actions = masked_act.astype(np.float32).copy()
        self._sup_last_masks = masks.astype(np.float32).copy()

        action = super().get_action(obs)
        self._sup_prev_run = np.asarray(action["discrete_action"][:len(self.groups)], dtype=np.float64)
        return action


def make_submission_class(supervisor_factory=None):
    """Wrap SupervisoryPhysicsPolicy in the exact Kaggle Action-Contract Guarded SubmissionPolicy."""

    class SupervisedSubmissionPolicy(_BaseSubmissionPolicy):
        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            sup = supervisor_factory() if supervisor_factory is not None else None
            self._impl = SupervisoryPhysicsPolicy(building_meta_data, action_spec, supervisor=sup)

    return SupervisedSubmissionPolicy


def zero_anchored_factory():
    return make_submission_class(supervisor_factory=None)
