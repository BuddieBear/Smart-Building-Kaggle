"""Model-Based Offline RL (Value-Aware Dynamics + Gain + MOPO Uncertainty MPC) on top of `mpc`.

Architecture (100% pure-NumPy at inference, zero PyTorch, zero building/weather IDs, 100% causal):
  1. ExactAhuPolicy (`L4_exact_ahu_2iter`):
     - Refines `mpc` (`ArrivalFeedbackPolicy`) with an exact 2-iteration fixed-point solve for
       airflow-weighted `return_air` (so dampers & static pressure match the true supply air temp)
       and includes marginal hot-water pump electrical power `3.0612 * sum(v) * dp^1.5` in `_choose_ahu`.
  2. Value-Aware 2-Step Unrolled Dynamics & Gain Ensemble (`MBRLDynamicsEnsemble`):
     - 3-member Deep Ensemble (35 -> 96 -> 96 -> 3, LayerNorm + SiLU) trained offline with
       Value-Aware reward weighting and 2-step observer->planner unrolling on real V/K=9-10 buildings.
     - Predicts per-zone bounded residuals on top of `mpc`:
         * delta_d     in [-0.60, +0.60] K   (residual free drift correction)
         * delta_log_g in [-0.35, +0.35]     (multiplicative HVAC response gain correction)
         * log_sigma   -> calibrated aleatoric uncertainty sigma_alea
     - Epistemic + OOD guard: gates corrections cleanly to 0 (`ExactAhuPolicy` fallback) when
       ensemble disagreement exceeds threshold or inputs fall outside training support.
  3. MOPO Uncertainty-Calibrated Risk Control:
     - Uses total uncertainty sigma_tot = sqrt(sigma_alea^2 + sigma_epistemic^2) to adapt each
       zone's occupied comfort margin continuously (Bayes-optimal risk tradeoff between energy
       and expected linear comfort shortfall), smoothly blended with `CtrlX` margin relaxation.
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

FEAT_DIM = 35
_SPH = 12.0
_PUMP_W = 3.0612

_MPC_NS = _base_loader.build("mpc")
_BaseArrivalPolicy = _MPC_NS["ArrivalFeedbackPolicy"]
_BaseSubmissionPolicy = _MPC_NS["SubmissionPolicy"]


# --------------------------------------------------------------------------- #
# Pure-NumPy MLP Ensemble Runtime (zero PyTorch at inference!)
# --------------------------------------------------------------------------- #
def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


class MBRLDynamicsEnsemble:
    """Pure-NumPy 3-member Value-Aware Dynamics + Gain + Uncertainty Ensemble."""

    def __init__(self, weights):
        if isinstance(weights, (str, bytes)) or hasattr(weights, "__fspath__"):
            with np.load(weights, allow_pickle=False) as raw:
                self.w = {k: np.asarray(raw[k], dtype=np.float32) for k in raw.files}
        else:
            self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}

        self.seeds = [int(s) for s in self.w["seeds"].tolist()]
        self.x_mean = self.w["x_mean"]
        self.x_std = self.w["x_std"]
        self.d_limit = float(self.w.get("d_limit", np.float32(0.60)))
        self.g_limit = float(self.w.get("g_limit", np.float32(0.35)))

    def _forward_one(self, z: np.ndarray, prefix: str) -> np.ndarray:
        p = self.w
        h = z @ p[f"{prefix}.fc0.weight"].T + p[f"{prefix}.fc0.bias"]
        h = _silu(_layer_norm(h, p[f"{prefix}.ln0.weight"], p[f"{prefix}.ln0.bias"]))
        h = h @ p[f"{prefix}.fc1.weight"].T + p[f"{prefix}.fc1.bias"]
        h = _silu(_layer_norm(h, p[f"{prefix}.ln1.weight"], p[f"{prefix}.ln1.bias"]))
        return h @ p[f"{prefix}.fc2.weight"].T + p[f"{prefix}.fc2.bias"]

    def predict(self, x: np.ndarray, z_limit: float = 8.0):
        """Return (dd_mean, dd_std, dg_mean, dg_std, sigma_alea, valid) of shape (V,)."""
        x = np.asarray(x, dtype=np.float32)
        valid = np.isfinite(x).all(axis=1)
        z_raw = (np.nan_to_num(x) - self.x_mean) / self.x_std
        valid &= (np.abs(z_raw) <= z_limit).all(axis=1)
        z = np.clip(z_raw, -8.0, 8.0)

        dds, dgs, sigs = [], [], []
        for s in self.seeds:
            out = self._forward_one(z, f"m{s}")
            dd = self.d_limit * np.tanh(out[:, 0] / max(self.d_limit, 1e-3))
            dg = self.g_limit * np.tanh(out[:, 1] / max(self.g_limit, 1e-3))
            ls = np.clip(out[:, 2], -4.5, 0.5)  # sigma in [0.011, 1.65] K
            dds.append(dd)
            dgs.append(dg)
            sigs.append(np.exp(ls))

        dd_st = np.stack(dds, axis=0)
        dg_st = np.stack(dgs, axis=0)
        sg_st = np.stack(sigs, axis=0)
        valid &= np.isfinite(dd_st).all(axis=0) & np.isfinite(dg_st).all(axis=0)
        return (
            dd_st.mean(axis=0).astype(np.float64),
            dd_st.std(axis=0).astype(np.float64),
            dg_st.mean(axis=0).astype(np.float64),
            dg_st.std(axis=0).astype(np.float64),
            np.sqrt((sg_st ** 2).mean(axis=0)).astype(np.float64),
            valid,
        )


# --------------------------------------------------------------------------- #
# ExactAhuPolicy + Value-Aware MBRL + MOPO Policy
# --------------------------------------------------------------------------- #
class ExactAhuMBRLPolicy(_BaseArrivalPolicy):
    """Exact 2-iteration AHU physics + optional Value-Aware MBRL Dynamics & MOPO control.

    When `ensemble=None` and `exact_ahu=True`, runs pure `L4_exact_ahu_2iter`.
    When `ensemble=None` and `exact_ahu=False`, reproduces `mpc` bit-for-bit.
    """

    name = "mbrl_mopo_mpc"

    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        ensemble: MBRLDynamicsEnsemble | None = None,
        exact_ahu: bool = True,
        alpha_d1: float = 0.0,       # observer delay drift blend (call 1)
        alpha_g1: float = 0.0,       # observer delay gain blend (call 1)
        alpha_d2: float = 0.0,       # planner drift blend (call 2)
        alpha_g2: float = 0.0,       # planner gain blend (call 2)
        d_disagree_lim: float = 0.18,
        g_disagree_lim: float = 0.14,
        sat_gain_guard: bool = False,
        mopo_margin_k: float = 0.0,  # >0 enables MOPO uncertainty-scaled settled margin adjustment
        mopo_margin_bias: float = 0.0,
        mopo_margin_cap: float = 0.06,
        record_transitions: bool = False,
        explorer=None,
    ):
        self.mb_ensemble = ensemble
        self.exact_ahu = bool(exact_ahu)
        self.alpha_d1 = float(alpha_d1)
        self.alpha_g1 = float(alpha_g1)
        self.alpha_d2 = float(alpha_d2)
        self.alpha_g2 = float(alpha_g2)
        self.d_disagree_lim = float(d_disagree_lim)
        self.g_disagree_lim = float(g_disagree_lim)
        self.sat_gain_guard = bool(sat_gain_guard)
        self.mopo_margin_k = float(mopo_margin_k)
        self.mopo_margin_bias = float(mopo_margin_bias)
        self.mopo_margin_cap = float(mopo_margin_cap)
        self.record_transitions = bool(record_transitions)
        self.explorer = explorer
        super().__init__(building_meta_data, action_spec)

    def reset(self):
        super().reset()
        n = self.n_zones
        self._mb_prev_obs = None
        self._mb_prev_dT = np.zeros(n, dtype=np.float64)
        self._mb_prev2_dT = np.zeros(n, dtype=np.float64)
        self._mb_prev_power = np.zeros(n, dtype=np.float64)
        self._mb_prev2_power = np.zeros(n, dtype=np.float64)
        self._mb_ema_power = np.zeros(n, dtype=np.float64)
        self._mb_out_hist = []
        self._mb_last_sigma = np.full(n, 0.05, dtype=np.float64)
        self._mb_gain_mult = np.ones(n, dtype=np.float64)
        self._mb_step_log = None

        med_area = max(float(np.median(self.zone_area)), 1.0)
        self._mb_log_area = np.log1p(self.zone_area) / 5.0
        self._mb_ua_scaled = self.zone_ua / 100.0
        self._mb_ua_ratio = np.clip(self.zone_ua / np.maximum(self.zone_area, 1.0), 0.0, 5.0) / 2.0
        self._mb_rel_area = np.clip(np.log(np.maximum(self.zone_area, 1.0) / med_area), -2.0, 2.0) / 2.0

    # ------------------------------------------------- shared 35-dim zone features
    def _build_zone_features(
        self,
        obs: np.ndarray,
        temperature: np.ndarray,
        sensor_obs: np.ndarray,
        outside: np.ndarray,
        mode: bool,
        base_drift: np.ndarray,
        wu_corr: np.ndarray,
        prev_power: np.ndarray,
        prev2_power: np.ndarray,
        ema_power: np.ndarray,
        prev_dT: np.ndarray,
        prev2_dT: np.ndarray,
        max_flow: np.ndarray,
        is_call1: bool,
    ) -> np.ndarray:
        n = self.n_zones
        hour = self._hour(obs)
        h_rad = hour * math.pi / 12.0
        soon = float(self._soon(obs))
        occ_raw = float(obs[self.occupancy_index]) if self.occupancy_index is not None else 0.0
        if not np.isfinite(occ_raw):
            occ_raw = 0.0
        occ_per_zone = float(np.clip(occ_raw / max(n, 1), 0.0, 4.0) / 2.0)
        is_occ = 1.0 if occ_raw > 0.0 else 0.0
        last_occ = self.step_count if occ_raw > 0.0 else self._last_occupied_step
        hours_since = float(np.clip(math.log1p(max(0.0, (self.step_count - last_occ) / _SPH)) / 5.0, 0.0, 1.5))

        t_gmean = np.zeros(n, dtype=np.float64)
        t_gmin = np.zeros(n, dtype=np.float64)
        t_gmax = np.zeros(n, dtype=np.float64)
        for grp in self.groups:
            if grp.size:
                t_gmean[grp] = np.average(temperature[grp], weights=self.zone_area[grp])
                t_gmin[grp] = float(np.min(temperature[grp]))
                t_gmax[grp] = float(np.max(temperature[grp]))

        if self._mb_out_hist:
            dout_1h = np.clip((outside - self._mb_out_hist[0]) / 5.0, -2.0, 2.0)
        else:
            dout_1h = np.zeros(n, dtype=np.float64)

        water = self._temperature(obs, self.water_sensor, "supply_water_temperature_sensor", 340.0)
        water_s = float(np.clip((water - 330.0) / 20.0, -2.0, 2.0))
        flow_dens = np.clip(max_flow / np.maximum(self.zone_area, 1.0) * 50.0, 0.0, 5.0) / 2.0

        slow = self.slow_temperature if self.slow_temperature is not None else temperature
        x = np.column_stack((
            (temperature - 295.0) / 10.0,
            (outside - 285.0) / 20.0,
            np.clip((outside - temperature) / 20.0, -3.5, 3.5),
            np.clip((t_gmean - temperature) / 5.0, -3.0, 3.0),
            np.clip((t_gmin - temperature) / 5.0, -3.0, 3.0),
            np.clip((t_gmax - temperature) / 5.0, -3.0, 3.0),
            np.clip((slow - temperature) / 5.0, -4.0, 4.0),
            np.clip((sensor_obs - temperature) / 5.0, -3.0, 3.0),
            np.clip(base_drift, -8.0, 5.0),
            np.clip(wu_corr, -1.0, 1.0),
            np.clip(self.residual, -5.0, 5.0),
            np.clip(self.model_error, 0.0, 2.0),
            self._mb_log_area,
            self._mb_ua_scaled,
            self._mb_ua_ratio,
            self._mb_rel_area,
            self.theta[:, 5],
            flow_dens,
            np.clip(prev_power / 10.0, -3.0, 3.0),
            np.clip(prev2_power / 10.0, -3.0, 3.0),
            np.clip(ema_power / 10.0, -3.0, 3.0),
            np.clip(prev_dT, -3.0, 3.0),
            np.clip(prev2_dT, -3.0, 3.0),
            np.full(n, float(mode)),
            np.full(n, soon),
            np.full(n, math.sin(h_rad)),
            np.full(n, math.cos(h_rad)),
            np.full(n, occ_per_zone),
            np.full(n, is_occ),
            np.full(n, hours_since),
            np.clip((self.comfort_band[0] - temperature) / 5.0, -3.0, 3.0),
            np.clip((self.comfort_band[1] - temperature) / 5.0, -3.0, 3.0),
            dout_1h,
            np.full(n, water_s),
            np.full(n, 1.0 if is_call1 else 0.0),
        )).astype(np.float32)
        return x

    def _compute_wu_corr(self, obs: np.ndarray, temperature: np.ndarray, outside: np.ndarray,
                         mode: bool, base_drift: np.ndarray) -> np.ndarray:
        """Read-only Wu ResidualEnsemble correction (does NOT mutate _drift_calls)."""
        if self.alpha <= 0.0 or self.ensemble is None:
            return np.zeros(self.n_zones, dtype=np.float64)
        # Replicate wu_core.features exactly
        from wu_core import features as wu_features
        saved_obs = getattr(self, "_r2_obs", None)
        self._r2_obs = obs
        try:
            wx = wu_features(self, temperature, outside, mode, base_drift)
        finally:
            if saved_obs is not None:
                self._r2_obs = saved_obs
        pred, spread, valid = self.ensemble.predict(wx)
        valid &= spread <= self.disagreement_limit
        corr = np.where(valid, np.clip(pred, -self.correction_limit, self.correction_limit), 0.0)
        return self.alpha * corr

    def _max_flow_from_obs(self, obs: np.ndarray) -> np.ndarray:
        max_flow = np.full(self.n_zones, 2.0)
        valid = self.zone_flow_obs >= 0
        if np.any(valid):
            flow_reading = obs[self.zone_flow_obs[valid]]
            max_flow[valid] = np.where(np.isfinite(flow_reading) & (flow_reading > 0.0), flow_reading, 2.0)
        return np.clip(max_flow, 0.01, 100.0)

    def _predict_mb_residual(self, x: np.ndarray, alpha_d: float, alpha_g: float):
        """Evaluate MBRL ensemble with strict epistemic + OOD gating."""
        n = self.n_zones
        if self.mb_ensemble is None or (alpha_d <= 0.0 and alpha_g <= 0.0):
            return np.zeros(n), np.zeros(n), np.full(n, 0.05)
        dd_m, dd_s, dg_m, dg_s, sig_a, valid = self.mb_ensemble.predict(x)
        # Smooth conservative epistemic weight (1 when std <= 0.5*lim, linearly to 0 at lim)
        wd = np.clip((self.d_disagree_lim - dd_s) / max(0.5 * self.d_disagree_lim, 1e-4), 0.0, 1.0)
        wg = np.clip((self.g_disagree_lim - dg_s) / max(0.5 * self.g_disagree_lim, 1e-4), 0.0, 1.0)
        dd = np.where(valid, alpha_d * wd * dd_m, 0.0)
        dg = np.where(valid, alpha_g * wg * dg_m, 0.0)
        sig_tot = np.sqrt(sig_a ** 2 + dd_s ** 2)
        return dd, dg, sig_tot

    # ------------------------------------------------- MOPO margin modulation
    def _band(self, obs, temperature):
        low, high, now = super()._band(obs, temperature)
        if self.explorer is not None and now and not self._released:
            d_m = self.explorer.margin_jitter(self.step_count, self.n_zones)
            if np.any(np.abs(d_m) > 1e-9):
                recovery = max(1.0, float(self.parameters["recovery_steps"]))
                raw_low = np.where(low > temperature, temperature + recovery * (low - temperature), low) + d_m
                raw_high = np.where(high < temperature, temperature - recovery * (temperature - high), high) - d_m
                low = np.minimum(raw_low, temperature + np.maximum(raw_low - temperature, 0.0) / recovery)
                high = np.maximum(raw_high, temperature - np.maximum(temperature - raw_high, 0.0) / recovery)
                self._last_low = low.copy()
            return low, high, now

        return low, high, now

    # ------------------------------------------------- Exact 2-iter AHU + pump + gain
    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        if not self.exact_ahu and np.all(self._mb_gain_mult[group] == 1.0) and self.explorer is None:
            return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

        t, d, lo, hi = temperature[group], free[group], low[group], high[group]
        response = self.theta[group, 5] * self._mb_gain_mult[group]
        if self.explorer is not None:
            response = response * self.explorer.gain_jitter(self.step_count, group)
        capacity = max_flow[group]
        setpoint, recirc, inside = self._operating_points(group, temperature, high, outside)
        if self.explorer is not None:
            sa_shift = self.explorer.sa_jitter(self.step_count, int(self.zone_ahu[group[0]]))
            if abs(sa_shift) > 1e-6:
                setpoint = np.clip(setpoint + sa_shift, 285.0, 305.0)

        ret = np.full_like(setpoint, inside)
        n_iter = 2 if self.exact_ahu else 1
        for _ in range(n_iter):
            mixed = recirc * ret + (1.0 - recirc) * outside
            supply = np.minimum(mixed, setpoint)
            sa = supply[:, None]
            cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
            heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
            cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05))
            heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))
            maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
            maximum_heating_flow = maximum_water_heat / (
                self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1)
            )
            heating_flow = np.minimum(heating_flow, maximum_heating_flow)
            needed_flow = np.maximum(cooling_flow, heating_flow)
            fraction = np.max(needed_flow / capacity[None, :], axis=1)
            pressure = np.clip(self.DESIGN_PRESSURE * fraction ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
            pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
            dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
            flow = dampers * capacity[None, :] * pressure_ratio[:, None]
            total_flow = flow.sum(axis=1)
            ret = np.divide(flow @ t, total_flow, out=np.full_like(total_flow, inside), where=total_flow > 0)

        mixed = recirc * ret + (1.0 - recirc) * outside
        supply = np.minimum(mixed, setpoint)
        sa = supply[:, None]
        conductance = flow * self.AIR_CAPACITY
        water_gap = np.maximum(water - sa, 0.0)
        wanted_reheat = np.maximum(
            (lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :] + conductance * (lo[None, :] - sa),
            0.0,
        )
        reheat_limit = np.minimum(
            conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
            self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap,
        )
        reheat = np.minimum(wanted_reheat, reheat_limit)
        predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
            1.0 + response[None, :] * conductance / 1000.0
        )
        violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
        thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)
        fan = total_flow * pressure * (2.0 - recirc) / 0.9
        chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
        gas = reheat.sum(axis=1)
        weight_e, weight_g = self._energy_weights()
        if self.exact_ahu:
            v_need = reheat / (self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 1.0))
            dp_loc = np.clip(np.max(v_need, axis=1) ** 2 * self.PRESSURE_SAFETY_FACTOR, 0.0, 20.0)
            v_act = np.divide(
                v_need, np.sqrt(np.maximum(dp_loc[:, None], 1e-12)),
                out=np.zeros_like(v_need), where=dp_loc[:, None] > 1e-10,
            )
            v_act = np.clip(v_act, 0.0, 1.0)
            pump = _PUMP_W * v_act.sum(axis=1) * (dp_loc ** 1.5)
        else:
            pump = 0.0
        objective = weight_e * (fan + chiller + pump) + weight_g * gas
        objective += self.parameters["comfort_cost"] * thermal_penalty

        off_prediction = t + d
        off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
        off_objective = self.parameters["comfort_cost"] * np.sum(off_violation + 2.0 * off_violation ** 2)
        best = int(np.argmin(objective))
        if off_objective <= objective[best]:
            return {
                "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": 0.7,
                "damper": np.full(group.size, self.MIN_DAMPER),
                "conductance": np.zeros(group.size),
                "supply": np.full(group.size, mixed[best]),
                "reheat": np.zeros(group.size),
            }
        return {
            "run": 1, "pressure": float(pressure[best]), "setpoint": float(setpoint[best]),
            "recirc": float(recirc[best]), "damper": dampers[best],
            "conductance": conductance[best], "supply": np.full(group.size, supply[best]),
            "reheat": reheat[best],
        }

    # ------------------------------------------------- main get_action (exact 2-step observer + planner)
    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        flat_obs = np.asarray(obs, dtype=float).reshape(-1)
        self._r2_obs = flat_obs.copy()
        self._select_gain(flat_obs)
        observed = self._zone_temperatures(flat_obs)
        if self.slow_temperature is None:
            self.slow_temperature = observed.copy()

        # Update causal lagged diffs BEFORE _learn/step
        if self._mb_prev_obs is not None:
            self._mb_prev2_dT = self._mb_prev_dT.copy()
            self._mb_prev_dT = np.clip(observed - self._mb_prev_obs, -5.0, 5.0)
        self._mb_prev_obs = observed.copy()

        # Update lagged delivered power from history (note: history[-1] was applied at t-1 -> results in true_t[t];
        # history[-2] was applied at t-2 -> resulted in observed[t]!)
        if len(self.history) >= 2:
            h_prev2 = list(self.history)[-2]
            p_prev2 = (h_prev2["conductance"] * (h_prev2["supply"] - observed) + h_prev2["reheat"]) / 1000.0
            self._mb_prev2_power = p_prev2.copy()
        if self.history:
            h_prev1 = self.history[-1]
            p_prev1 = (h_prev1["conductance"] * (h_prev1["supply"] - observed) + h_prev1["reheat"]) / 1000.0
            self._mb_prev_power = p_prev1.copy()
            self._mb_ema_power = 0.85 * self._mb_ema_power + 0.15 * p_prev1

        self._learn(observed)

        outside_ahu = np.array([
            self._temperature(flat_obs, idx, "outside_air_temperature_sensor", 290.0)
            for idx in self.outside_obs
        ])
        outside = outside_ahu[self.zone_ahu]
        mode = bool(flat_obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        max_flow = self._max_flow_from_obs(flat_obs)

        # ---- Call 1: Delayed-observation state estimation (obs[t]=T_{t-1} + act[t-1] -> T_t) ----
        temperature = observed.copy()
        x1_log = None
        base_d1_log = None
        wu_c1_log = None
        last_u_log = None
        if self.history and int(self.parameters["observation_delay"]) == 1:
            last = self.history[-1]
            raw_d1 = np.einsum(
                "ij,ij->i", self.theta[:, :5],
                self._features(observed, last["outside"], last["mode"], self.slow_temperature),
            ) + self.residual
            base_d1 = np.clip(raw_d1, -self.drift_clip_K, 5.0)
            wu_c1 = self._compute_wu_corr(flat_obs, observed, last["outside"], last["mode"], np.clip(raw_d1, -5.0, 5.0))
            need_x1 = self.record_transitions or (self.mb_ensemble is not None and (self.alpha_d1 > 0 or self.alpha_g1 > 0))
            if need_x1:
                x1 = self._build_zone_features(
                    flat_obs, observed, observed, last["outside"], last["mode"],
                    base_d1, wu_c1,
                    self._mb_prev2_power, self._mb_prev2_power, self._mb_ema_power,
                    self._mb_prev_dT, self._mb_prev2_dT, max_flow, is_call1=True,
                )
                dd1, dg1, _ = self._predict_mb_residual(x1, self.alpha_d1, self.alpha_g1)
                x1_log = x1
                base_d1_log = base_d1.copy()
                wu_c1_log = wu_c1.copy()
                last_u_log = (last["conductance"].copy(), last["supply"].copy(), last["reheat"].copy())
            else:
                dd1 = np.zeros(self.n_zones)
                dg1 = np.zeros(self.n_zones)
            # Keep exact base behavior when alpha_d1==0 (do NOT inject wu_c1 unless ensemble active!)
            drift1 = base_d1 + (wu_c1 + dd1 if (self.mb_ensemble is not None and self.alpha_d1 > 0) else 0.0)
            drift1 = np.clip(drift1, -self.drift_clip_K, 5.0)
            gain1 = (self.theta[:, 5] / 1000.0) * np.exp(dg1)
            temperature = (observed + drift1 + gain1 * (last["conductance"] * last["supply"] + last["reheat"])) / (
                1.0 + gain1 * last["conductance"]
            )
            temperature = np.clip(temperature, observed - 8.0, observed + 8.0)

        # ---- Compute band first (exact wu_core order!) ----
        low, high, mode = self._band(flat_obs, temperature)

        # ---- Call 2: Planning free-drift & HVAC gain + MOPO sigma ----
        raw_d2 = np.einsum(
            "ij,ij->i", self.theta[:, :5],
            self._features(temperature, outside, mode, self.slow_temperature),
        ) + self.residual
        base_d2_wu = np.clip(raw_d2, -5.0, 5.0)
        wu_c2 = self._compute_wu_corr(flat_obs, temperature, outside, mode, base_d2_wu)
        drift2_base = np.where(raw_d2 < -5.0, np.maximum(raw_d2, -self.drift_clip_K), np.clip(base_d2_wu + wu_c2, -5.0, 5.0))
        base_d2 = np.clip(raw_d2, -self.drift_clip_K, 5.0)

        need_x2 = self.record_transitions or (self.mb_ensemble is not None)
        if need_x2:
            dT_est = np.clip(temperature - observed, -5.0, 5.0)
            x2 = self._build_zone_features(
                flat_obs, temperature, observed, outside, mode,
                base_d2, wu_c2,
                self._mb_prev_power, self._mb_prev2_power, self._mb_ema_power,
                dT_est, self._mb_prev_dT, max_flow, is_call1=False,
            )
            dd2, dg2, sig2 = self._predict_mb_residual(x2, self.alpha_d2, self.alpha_g2)
            if self.sat_gain_guard and self._last_pump_dp >= self.heating_gain_saturation_dp:
                # Respect CtrlX's deep-cold pump-saturation invariant: never raise HVAC gain
                # (or under-predict cold drift) on heating zones when hot-water pump is saturated!
                heating_z = (temperature < low) | (self.history[-1]["reheat"] > 1.0 if self.history else False)
                dg2 = np.where(heating_z, np.minimum(dg2, 0.0), dg2)
                dd2 = np.where(heating_z, np.minimum(dd2, 0.0), dd2)
            self._mb_last_sigma = sig2
            self._mb_gain_mult = np.exp(dg2)
            # Apply MOPO Uncertainty-Calibrated Margin using CURRENT step's sig2!
            if (
                self.mopo_margin_k != 0.0
                and self.mb_ensemble is not None
                and mode
                and not self._released
                and (self._hour(flat_obs) - self.start_hour) % 24.0 >= self.margin_relax_settle_hours
            ):
                base_m = float(self.parameters["comfort_margin"]) * self._size_w_margin - self._relax
                mopo_m = np.clip(self.mopo_margin_k * sig2 * self._size_w_margin + self.mopo_margin_bias, 0.0, 0.16)
                delta = np.clip(mopo_m - base_m, -self.mopo_margin_cap, self.mopo_margin_cap)
                recovery = max(1.0, float(self.parameters["recovery_steps"]))
                raw_low = np.where(low > temperature, temperature + recovery * (low - temperature), low) + delta
                raw_high = np.where(high < temperature, temperature - recovery * (temperature - high), high) - delta
                raw_low = np.maximum(raw_low, self.comfort_band[0])
                raw_high = np.minimum(raw_high, self.comfort_band[1])
                low = np.minimum(raw_low, temperature + np.maximum(raw_low - temperature, 0.0) / recovery)
                high = np.maximum(raw_high, temperature - np.maximum(temperature - raw_high, 0.0) / recovery)
                self._last_low = low.copy()
        else:
            x2 = None
            dd2 = np.zeros(self.n_zones)
            self._mb_gain_mult = np.ones(self.n_zones)

        free = np.clip(drift2_base + dd2, -self.drift_clip_K, 5.0)

        water_observed = self._temperature(flat_obs, self.water_sensor, "supply_water_temperature_sensor", 340.0)
        heat_demand = np.any(temperature + free < low)
        if heat_demand:
            self.last_heating_step = self.step_count
        recent_heat = self.step_count - self.last_heating_step < 24
        water_target = self.parameters["hot_water_target"] if recent_heat else 310.0
        water_available = water_observed

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.n_zones)
        supply = outside.copy()
        reheat = np.zeros(self.n_zones)
        for i, group in enumerate(self.groups):
            if not group.size:
                continue
            choice = self._choose_ahu(
                group, temperature, free, low, high, max_flow,
                float(outside_ahu[i]), float(water_available),
            )
            discrete[i] = choice["run"]
            continuous[self.temp_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_supply_air_temperature_setpoint", choice["setpoint"], 285.0, 305.0)
            continuous[self.pressure_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_supply_air_static_pressure_setpoint", choice["pressure"], 0.0, 2000.0)
            continuous[self.recirculation_indices[i]] = self._native_action(
                f"{self.ahu_ids[i]}_recirculation_percentage_command", choice["recirc"], 0.0, 1.0)
            continuous[self.damper_indices[group]] = self._native_action(
                "supply_air_damper_percentage_command", choice["damper"], 0.0, 1.0)
            conductance[group] = choice["conductance"]
            supply[group] = choice["supply"]
            reheat[group] = choice["reheat"]

        if np.any(reheat > 10.0):
            self.last_heating_step = self.step_count
            water_target = self.parameters["hot_water_target"]

        valve_need = reheat / (self.WATER_VALVE_CAPACITY * np.maximum(water_available - supply, 1.0))
        pressure_water = float(np.clip(np.max(valve_need) ** 2 * 1.05, 0.0, 20.0))
        if pressure_water > 1e-8:
            valves = np.clip(valve_need / math.sqrt(pressure_water), 0.0, 1.0)
            discrete[-1] = 1
        else:
            valves = np.zeros(self.n_zones)
        continuous[self.valve_indices] = self._native_action("reheat_valve_percentage_command", valves, 0.0, 1.0)
        if self.water_indices:
            continuous[self.water_indices[0]] = self._native_action("supply_water_temperature_setpoint", water_target, 310.0, 350.0)
        if len(self.pressure_indices) > self.num_ahus:
            continuous[self.pressure_indices[-1]] = self._native_action("differential_pressure_setpoint", pressure_water, 0.0, 20.0)

        actual_reheat = np.minimum(
            self.WATER_VALVE_CAPACITY * math.sqrt(pressure_water) * valves * np.maximum(water_available - supply, 0.0),
            conductance * np.maximum(self.MAX_DISCHARGE_K - supply, 0.0),
        )
        self.history.append({
            "conductance": conductance, "supply": supply,
            "reheat": actual_reheat, "outside": outside.copy(),
            "mode": mode, "slow": self.slow_temperature.copy(),
        })
        self.slow_temperature += (temperature - self.slow_temperature) / 48.0
        self.previous_observed = observed.copy()
        self.step_count += 1

        # Exact ApexCrownPolicy 1.001x hydraulic pump head + CtrlX water reset
        continuous = np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32)
        discrete = discrete.astype(np.int32)
        if len(self.pressure_indices) > self.num_ahus and discrete[-1]:
            p_kind = "differential_pressure_setpoint"
            v_kind = "reheat_valve_percentage_command"
            p_lim = self._norm_limits(p_kind, 0.0, 20.0)
            v_lim = self._norm_limits(v_kind, 0.0, 1.0)
            p_idx = self.pressure_indices[-1]
            old_p = float(self._native_value(p_kind, continuous[p_idx], 0.0, 20.0))
            old_v = np.clip(self._native_value(v_kind, continuous[self.valve_indices], 0.0, 1.0), 0.0, 1.0)
            v_cap = min(1.0, v_lim[1])
            if np.isfinite(old_p) and old_p > 0.0 and v_cap > 0.0:
                flow_prod = old_v * math.sqrt(old_p)
                max_fp = float(np.max(flow_prod))
                if max_fp <= 1e-10:
                    continuous[p_idx] = -1.0
                    continuous[self.valve_indices] = -1.0
                    discrete[-1] = 0
                else:
                    min_p = (max_fp / v_cap) ** 2
                    target_p = min(old_p, max(1e-6, p_lim[0], min_p * self.PRESSURE_SAFETY_FACTOR))
                    if 0.0 < target_p < old_p:
                        enc_p = self._encode_upward(p_kind, target_p, p_lim, 0.0, 20.0)
                        new_p = float(self._native_value(p_kind, enc_p, 0.0, 20.0))
                        if 0.0 < new_p < old_p:
                            des_v = flow_prod / math.sqrt(new_p)
                            if np.all(des_v <= v_cap):
                                enc_v = self._encode_upward(v_kind, des_v, v_lim, 0.0, 1.0)
                                continuous[p_idx] = enc_p
                                continuous[self.valve_indices] = enc_v

        if len(self.pressure_indices) > self.num_ahus:
            self._last_pump_dp = float(np.clip(
                self._native_value("differential_pressure_setpoint", continuous[self.pressure_indices[-1]], 0.0, 20.0),
                0.0, 20.0,
            ))
        if self.water_reset_enabled and self.water_indices and len(self.pressure_indices) > self.num_ahus:
            self._reset_water(flat_obs, continuous)

        self._mb_out_hist.append(outside.copy())
        if len(self._mb_out_hist) > 12:
            self._mb_out_hist.pop(0)

        if self.record_transitions:
            self._mb_step_log = dict(
                obs_t=observed.astype(np.float32),
                temp_est=temperature.astype(np.float32),
                x1=x1_log,
                base_d1=None if base_d1_log is None else base_d1_log.astype(np.float32),
                wu_c1=None if wu_c1_log is None else wu_c1_log.astype(np.float32),
                u1=last_u_log,
                x2=x2,
                drift2_base=drift2_base.astype(np.float32),
                g_base=(self.theta[:, 5] / 1000.0).astype(np.float32),
                u2=(conductance.astype(np.float32), supply.astype(np.float32), actual_reheat.astype(np.float32)),
                mode=bool(mode),
                soon=bool(self._soon(flat_obs)),
                occ=float(flat_obs[self.occupancy_index]) if self.occupancy_index is not None else 0.0,
                c_lo=float(self.comfort_band[0]),
                c_hi=float(self.comfort_band[1]),
            )

        action = {"continuous_action": continuous, "discrete_action": discrete}
        self.last_action = action
        return action


def make_mbrl_submission_class(**kwargs):
    """Wrap ExactAhuMBRLPolicy in the exact Kaggle Action-Contract Guarded SubmissionPolicy."""
    weights_path = kwargs.pop("weights_path", None)
    ens = MBRLDynamicsEnsemble(weights_path) if weights_path is not None else None

    class MBRLSubmissionPolicy(_BaseSubmissionPolicy):
        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._impl = ExactAhuMBRLPolicy(building_meta_data, action_spec, ensemble=ens, **kwargs)

    return MBRLSubmissionPolicy
