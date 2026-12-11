"""First-principles breakthrough experiments on top of StableCoolingEconomizer (LB 0.00922).

Three orthogonal, physics-backed levers targeting the remaining ~2.5%-3.5% gap to < 0.00900:
  1. SCE_EmptyPosterior  : Online empty-room envelope baseline (count==0 RLS [1, T_out-T_z])
                           + confirmed-empty wall-lag bias cancellation + conservation-locked
                           afternoon cumulative occupancy posterior (catches missed departures
                           AND never-arrived rooms!).
  2. SCE_TOUPrecool      : TOU + Carbon + Morning-Cool-OA mechanical pre-cooling (09:30-11:55
                           shift into thermal mass before 12:00 peak 20c/104kg, coasting back
                           to 297 K before 19:00 closing — works in Phoenix & Singapore where
                           free outdoor-air ForecastEconomizer never fires!).
  3. SCE_AdaptiveArrival : Online learned first-occupant arrival time (shifts morning preheat
                           deadline conservatively toward observed first arrival, cutting
                           pre-arrival winter gas burn without morning comfort loss).
  4. SCE_BreakthroughAll : Combined stack of all three orthogonal breakthroughs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SCE_NB = ROOT / "3. Our Solutions" / "StableCoolingEconomizer - Kaggle submission.ipynb"
OE_NB = ROOT / "3. Our Solutions" / "OverlapEconomizer - Kaggle submission.ipynb"


def _load_nb_class(nb_path: Path, cls_name: str):
    nb = json.loads(nb_path.read_bytes())
    scope: dict = {}
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class " in src and "class SubmissionPolicy(" not in src:
            exec(compile(src, str(nb_path), "exec"), scope)
    return scope[cls_name]


def _load_sce_class():
    return _load_nb_class(SCE_NB, "StableCoolingEconomizer")


def _load_oe_class():
    return _load_nb_class(OE_NB, "OverlapEconomizer")


def build_policies() -> dict[str, type]:
    SCE = _load_sce_class()

    class EmptyBaselinePosteriorMixin:
        """Learn each room's exact empty-room heat balance during count==0 hours,
        then identify unreleased empty afternoon rooms via cumulative excess heat
        with confirmed-empty wall-lag cancellation and hard headcount conservation."""

        POST_MIN_EMPTY_STEPS = 24     # >= 2 hours of clean empty calibration
        POST_MIN_AFT_STEPS = 5        # >= 25 min of clean afternoon observations
        POST_EMA_ALPHA = 0.25         # ~4-step smoothing (2x SNR boost)
        POST_EMPTY_MAX = 0.26         # must look < 0.26 person-eq
        POST_GAP_MIN = 0.32           # must trail N_rem-th highest room by >= 0.32 person-eq
        POST_REVOKE_THR = 0.55        # immediate safety revocation if heat returns
        POST_SAFETY_BUFFER = 1        # never release top (N_rem + buffer) rooms
        POST_COLD_K = 3.0             # conservative cold setback for posterior-released rooms
        POST_WARM_K = 7.0             # warm setback for posterior-released rooms

        def reset(self):
            super().reset()
            n = self.nz
            # 2-param RLS per room: q_empty = w0 + w1 * (outside - T_room)
            self._eb_w = np.zeros((n, 2), dtype=float)
            self._eb_P = np.tile(np.diag([400.0, 20.0]), (n, 1, 1))
            self._eb_n = np.zeros(n, dtype=int)
            self._eb_last_out = None
            # Afternoon cumulative posterior state
            self._post_ema = np.full(n, 1.0, dtype=float)
            self._post_clean = np.zeros(n, dtype=int)
            self._post_rel = np.zeros(n, dtype=bool)
            self._post_aft_active = False
            self.stats["post_released_steps"] = 0
            self.stats["post_revoked"] = 0

        def _sense(self, obs):
            super()._sense(obs)
            if self.sense_dead or self.count_col is None or self.cd_q_cur is None or self.seen is None:
                return
            outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                    for c in self.outside_col if c is not None]
            if not outs:
                return
            out_t = float(np.mean(outs))
            if not np.isfinite(out_t):
                return
            count = self.count_1
            if count is None:
                return

            q_cur = self.cd_q_cur
            clean = ~self.cd_disturbed
            dt_env = out_t - self.seen  # (nz,)

            # 1. Empty-building calibration (count == 0 and previous == 0)
            if count == 0.0 and (self.count_2 is None or self.count_2 == 0.0):
                self._post_ema.fill(1.0)
                self._post_clean.fill(0)
                self._post_rel.fill(False)
                self._post_aft_active = False
                if np.any(clean):
                    idx = np.flatnonzero(clean)
                    for z in idx:
                        x = np.array([1.0, float(dt_env[z])])
                        P = self._eb_P[z]
                        Px = P @ x
                        denom = 0.998 + float(x @ Px)
                        err = float(q_cur[z]) - float(x @ self._eb_w[z])
                        if self._eb_n[z] >= 12:
                            err = float(np.clip(err, -120.0, 120.0))
                        k = Px / denom
                        self._eb_w[z] += k * err
                        self._eb_P[z] = (P - np.outer(k, Px)) / 0.998
                        self._eb_n[z] += 1
                return

            # 2. If headcount increased while leaving, reset posterior releases immediately
            if self.day_off or (self.count_2 is not None and count > self.count_2):
                self._post_rel.fill(False)
                self._post_clean.fill(0)
                self._post_ema.fill(1.0)
                return

            # 3. Afternoon leaving phase: update cumulative empty-baseline posterior
            if not self.leaving or len(self.samples) < self.OCC_MIN_SAMPLES:
                self._post_rel.fill(False)
                return

            sig = float(np.median(self.samples)) * self.PERSON_W
            if sig < 25.0:
                return

            q_empty_hat = self._eb_w[:, 0] + self._eb_w[:, 1] * dt_env
            excess_w = q_cur - q_empty_hat

            # Cancel building-wide diurnal wall-lag bias using already-confirmed empty rooms
            cal_ok = self._eb_n >= self.POST_MIN_EMPTY_STEPS
            known_empty = self.released & clean & cal_ok
            if int(np.sum(known_empty)) >= 2:
                bias_w = float(np.median(excess_w[known_empty]))
            else:
                bias_w = 0.0

            p_inst = (excess_w - bias_w) / sig
            upd = clean & cal_ok
            if np.any(upd):
                first = upd & (self._post_clean == 0)
                self._post_ema = np.where(first, np.clip(p_inst, -0.5, 4.0), self._post_ema)
                cont = upd & (~first)
                self._post_ema = np.where(
                    cont,
                    (1.0 - self.POST_EMA_ALPHA) * self._post_ema + self.POST_EMA_ALPHA * np.clip(p_inst, -0.5, 4.0),
                    self._post_ema,
                )
                self._post_clean[upd] += 1

            # Immediate safety revocation if a posterior-released room shows heat
            revoke = self._post_rel & clean & (self._post_ema > self.POST_REVOKE_THR)
            if np.any(revoke):
                self._post_rel[revoke] = False
                self.stats["post_revoked"] += int(np.sum(revoke))

            # Conservation-locked release: never touch top (N_rem + buffer) rooms
            n_rem = int(round(count))
            keep_k = n_rem + self.POST_SAFETY_BUFFER
            unrel_parent = ~self.released
            if int(np.sum(unrel_parent)) <= keep_k:
                self._post_rel.fill(False)
                return

            # Rank all non-parent-released rooms by posterior heat (uncalibrated = +inf so never released)
            score = np.where(
                unrel_parent & cal_ok & (self._post_clean >= self.POST_MIN_AFT_STEPS),
                self._post_ema,
                1e6,
            )
            order = np.argsort(score)[::-1]  # highest heat first
            # Reference threshold = heat of the keep_k-th room (1-indexed -> keep_k - 1)
            ref_idx = order[min(keep_k - 1, len(order) - 1)]
            ref_val = float(score[ref_idx])
            if ref_val > 1e5:
                # Too many uncalibrated/unobserved rooms to guarantee conservation safely
                return

            protected = np.zeros(self.nz, dtype=bool)
            protected[order[:keep_k]] = True

            can_rel = (
                unrel_parent
                & (~protected)
                & cal_ok
                & (self._post_clean >= self.POST_MIN_AFT_STEPS)
                & (self._post_ema < self.POST_EMPTY_MAX)
                & ((ref_val - self._post_ema) >= self.POST_GAP_MIN)
            )
            self._post_rel |= can_rel
            self._post_rel &= unrel_parent

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and engaged and self.leaving and np.any(self._post_rel):
                # Apply conservative setback only to newly posterior-released rooms
                mask = self._post_rel & (~self.released)
                if np.any(mask):
                    self.stats["post_released_steps"] += int(np.sum(mask))
                    low = np.where(mask, np.minimum(low, self.comfort[0] - self.POST_COLD_K), low)
                    high = np.where(mask, np.maximum(high, self.comfort[1] + self.POST_WARM_K), high)
            return low, high, now, engaged

    class TOUMechanicalPrecoolMixin:
        """Shift peak afternoon (12:00-18:55, 20c/kWh, 104 kg/MWh) mechanical cooling
        into cheaper/cleaner/cooler pre-peak morning hours (09:30-11:55, 18c/kWh,
        ~100 kg/MWh, cooler 30% OA) on hot days where ForecastEconomizer cannot fire."""

        TOU_PRECOOL_START = 9.5       # Start pre-cooling at 09:30 (18c/kWh)
        TOU_PRECOOL_END = 12.0        # Stop at 12:00 sharp (20c/kWh peak begins)
        TOU_PRECOOL_DEPTH_K = 1.6     # Max pre-cooling below comfort[1] (297 -> 295.4 K)
        TOU_MIN_PEAK_LOAD_WM2 = 6.0   # Only fire on days with significant afternoon chiller load

        def reset(self):
            super().reset()
            self.stats["tou_precool_steps"] = 0

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if not (now and engaged and day < 5):
                return low, high, now, engaged
            # Check if we are in the pre-peak morning window on a hot cooling day
            if self.TOU_PRECOOL_START <= hour < self.TOU_PRECOOL_END:
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 295.0)
                        for c in self.outside_col if c is not None]
                out_t = float(np.mean(outs)) if outs else 295.0
                # Only trigger when outside air is too warm for free economizer (T_out > 295 K)
                if out_t > self.comfort[1] - 2.0 and hasattr(self, "cooling_profile"):
                    # Peak afternoon (12:00-17:59) learned chiller load per zone (W/m2)
                    peak_load = self.cooling_profile[12:18].mean(axis=0)
                    if float(np.max(peak_load)) >= self.TOU_MIN_PEAK_LOAD_WM2:
                        # Ramp precool depth smoothly as we approach 12:00 so thermal mass is
                        # fully charged right at 12:00 without holding cold unnecessarily at 09:30
                        frac = (hour - self.TOU_PRECOOL_START) / (self.TOU_PRECOOL_END - self.TOU_PRECOOL_START)
                        zone_w = np.clip((peak_load - 3.0) / 10.0, 0.0, 1.0)
                        shift = self.TOU_PRECOOL_DEPTH_K * frac * zone_w
                        active = (shift > 0.15) & (high <= self.comfort[1] + 0.15)
                        if np.any(active):
                            new_high = np.maximum(self.comfort[0] + 0.8, high - shift)
                            high = np.where(active, new_high, high)
                            self.stats["tou_precool_steps"] += 1
            return low, high, now, engaged

    class AdaptiveArrivalLeadMixin:
        """Learn the building's true earliest occupant arrival time from past workdays
        and shift morning preheat start conservatively later to cut pre-arrival gas burn."""

        ARR_SAFETY_HOURS = 0.25       # Finish preheating 15 min before earliest observed arrival
        ARR_MAX_SHIFT_HOURS = 0.85    # Never shift later than +51 min past day_start

        def reset(self):
            super().reset()
            self._arr_today_seen = False
            self._arr_was_night = True
            self._arr_hours: list[float] = []
            self._arr_shift_h = 0.0
            self.stats["arr_shift_steps"] = 0

        def _targets(self, obs, estimate, hour, day):
            count = float(obs[self.count_col]) if self.count_col is not None else 0.0
            is_wd = (day < 5)
            if hour < self.day_start - 0.5:
                self._arr_today_seen = False
                self._arr_was_night = True
            if is_wd and (not self._arr_today_seen) and count > 0.0 and self.day_start - 0.5 <= hour <= self.day_start + 4.0:
                self._arr_today_seen = True
                if self._arr_was_night:
                    self._arr_hours.append(float(hour))
                    if len(self._arr_hours) >= 2:
                        # Conservative lower quantile (min of observed arrivals minus safety buffer)
                        earliest = min(self._arr_hours)
                        self._arr_shift_h = float(np.clip(
                            earliest - self.day_start - self.ARR_SAFETY_HOURS,
                            0.0,
                            self.ARR_MAX_SHIFT_HOURS,
                        ))

            # Shift effective hour backward during pre-opening so preheat starts later
            if is_wd and self._arr_shift_h > 0.02 and count == 0.0 and hour < self.day_start + self._arr_shift_h:
                shifted_hour = (hour - self._arr_shift_h) % 24.0
                # Only shift if still in morning pre-opening window
                if shifted_hour < self.day_start:
                    self.stats["arr_shift_steps"] += 1
                    return super()._targets(obs, estimate, shifted_hour, day)
            return super()._targets(obs, estimate, hour, day)

    class FastPreheatRampMixin:
        """Faster per-AHU morning preheat lead convergence (0.70 init, 0.86 decay,
        0.30 floor, 1.30 safety rebound) to cut the 33%-35% pre-arrival winter gas burn."""

        PREHEAT_INIT_LEAD = 0.70
        PREHEAT_DECAY = 0.86
        PREHEAT_BOOST = 1.30
        PREHEAT_MIN_LEAD = 0.30

        def reset(self):
            super().reset()
            self._ahu_lead = np.full(max(1, self.na), self.PREHEAT_INIT_LEAD, dtype=float)
            self._fp_checked = False
            self._fp_was_now = False

        def _targets(self, obs, estimate, hour, day):
            # Track pre-step _ahu_lead so we can apply faster decay/rebound cleanly
            prev_lead = self._ahu_lead.copy()
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and not self._fp_was_now:
                self._fp_checked = False
            self._fp_was_now = now
            if now and not self._fp_checked and (hour - self.day_start) % 24.0 >= 0.25:
                self._fp_checked = True
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    miss = float(np.max(np.maximum(self.comfort[0] - estimate[group],
                                                   estimate[group] - self.comfort[1])))
                    if miss > 0.20:
                        self._ahu_lead[a] = float(np.clip(prev_lead[a] * self.PREHEAT_BOOST, self.PREHEAT_MIN_LEAD, 4.0))
                    elif miss <= 0.0:
                        self._ahu_lead[a] = float(np.clip(prev_lead[a] * self.PREHEAT_DECAY, self.PREHEAT_MIN_LEAD, 4.0))
                    else:
                        self._ahu_lead[a] = prev_lead[a]
            return low, high, now, engaged

    class SameDayPlateauMixin:
        """Eliminate static room-by-room night-to-day bias by comparing afternoon
        steady-state load q_cur against THIS SAME DAY'S late-morning peak plateau
        (when count == peak and change == 0), with AHU-demeaned outdoor-drift
        cancellation and strict conservation-of-people release."""

        PLAT_MIN_SAMPLES = 8          # >= 40 min of clean late-morning plateau
        PLAT_AFT_MIN_STEPS = 5        # >= 25 min of clean afternoon drop
        PLAT_EMA_ALPHA = 0.25         # ~4-step smoothing (~2x SNR over 1-step)
        PLAT_DROP_MIN = 0.82          # must drop by >= 0.82 person-eq relative to morning plateau
        PLAT_REVOKE_DROP = 0.45       # revoke if drop shrinks back below 0.45 person-eq
        PLAT_COLD_K = 2.5             # safe cold setback
        PLAT_WARM_K = 7.0             # warm setback

        def reset(self):
            super().reset()
            n = self.nz
            self._pl_sum = np.zeros(n, dtype=float)
            self._pl_cnt = np.zeros(n, dtype=int)
            self._pl_base = np.zeros(n, dtype=float)
            self._pl_ready = np.zeros(n, dtype=bool)
            self._pl_drop_ema = np.zeros(n, dtype=float)
            self._pl_aft_cnt = np.zeros(n, dtype=int)
            self._pl_rel = np.zeros(n, dtype=bool)
            self._pl_still_cnt = 0
            self.stats["plateau_released_steps"] = 0
            self.stats["plateau_revoked"] = 0

        def _sense(self, obs):
            super()._sense(obs)
            if self.sense_dead or self.count_col is None or self.cd_q_cur is None:
                return
            count = self.count_1
            prev = self.count_2
            if count is None:
                return
            if count == 0.0 and (prev is None or prev == 0.0):
                self._pl_sum.fill(0.0)
                self._pl_cnt.fill(0)
                self._pl_base.fill(0.0)
                self._pl_ready.fill(False)
                self._pl_drop_ema.fill(0.0)
                self._pl_aft_cnt.fill(0)
                self._pl_rel.fill(False)
                self._pl_still_cnt = 0
                return

            if self.day_off or (prev is not None and count > prev):
                self._pl_rel.fill(False)
                self._pl_aft_cnt.fill(0)
                self._pl_drop_ema.fill(0.0)
                self._pl_still_cnt = 0
                return

            q_cur = self.cd_q_cur
            clean = ~self.cd_disturbed

            # 1. Before departures begin: accumulate late-morning steady-state plateau
            #    when headcount has been flat (change == 0) for >= 4 steps (20 min)
            if not self.leaving:
                if prev is not None and count == prev and count > 0.0:
                    self._pl_still_cnt += 1
                else:
                    self._pl_still_cnt = 0
                if self._pl_still_cnt >= 4 and np.any(clean):
                    # Store AHU-demeaned load so diurnal outdoor-temp drift cancels cleanly!
                    q_dm = self._ahu_demean_clean(q_cur, clean)
                    self._pl_sum[clean] += q_dm[clean]
                    self._pl_cnt[clean] += 1
                    ok = self._pl_cnt >= self.PLAT_MIN_SAMPLES
                    self._pl_ready |= ok
                    self._pl_base[ok] = self._pl_sum[ok] / self._pl_cnt[ok]
                return

            # 2. Afternoon leaving phase: measure sustained drop from this morning's plateau
            if len(self.samples) < self.OCC_MIN_SAMPLES:
                return
            sig = float(np.median(self.samples)) * self.PERSON_W
            if sig < 25.0:
                return

            # Demean relative to rooms that are still unreleased & clean
            if int(np.sum(clean)) < 4:
                return
            q_dm = self._ahu_demean_clean(q_cur, clean)
            # Positive drop_pe means room lost heat compared to its own morning plateau!
            drop_pe = (self._pl_base - q_dm) / sig

            upd = clean & self._pl_ready
            if np.any(upd):
                first = upd & (self._pl_aft_cnt == 0)
                self._pl_drop_ema = np.where(first, np.clip(drop_pe, -2.0, 4.0), self._pl_drop_ema)
                cont = upd & (~first)
                self._pl_drop_ema = np.where(
                    cont,
                    (1.0 - self.PLAT_EMA_ALPHA) * self._pl_drop_ema + self.PLAT_EMA_ALPHA * np.clip(drop_pe, -2.0, 4.0),
                    self._pl_drop_ema,
                )
                self._pl_aft_cnt[upd] += 1

            # Immediate safety revocation
            revoke = self._pl_rel & clean & (self._pl_drop_ema < self.PLAT_REVOKE_DROP)
            if np.any(revoke):
                self._pl_rel[revoke] = False
                self.stats["plateau_revoked"] += int(np.sum(revoke))

            # Conservation lock: total released (parent + plateau) must leave >= (N_rem + 1) rooms conditioned!
            n_rem = int(round(count))
            cap = self._capacity()
            # Only apply plateau-drop release when capacity == 1 (so 1 person leaving empties the room!)
            if cap > 1:
                self._pl_rel.fill(False)
                return
            unrel_parent = ~self.released
            max_extra = max(0, int(np.sum(unrel_parent)) - (n_rem + 1))
            if max_extra <= 0:
                self._pl_rel.fill(False)
                return

            cand = (
                unrel_parent
                & self._pl_ready
                & (self._pl_aft_cnt >= self.PLAT_AFT_MIN_STEPS)
                & (self._pl_drop_ema >= self.PLAT_DROP_MIN)
            )
            c_idx = np.flatnonzero(cand)
            if c_idx.size > 0:
                # Pick highest-drop rooms up to max_extra
                order = c_idx[np.argsort(self._pl_drop_ema[c_idx])[::-1]]
                chosen = order[:max_extra]
                self._pl_rel[chosen] = True
            self._pl_rel &= unrel_parent

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and engaged and self.leaving and np.any(self._pl_rel):
                mask = self._pl_rel & (~self.released)
                if np.any(mask):
                    self.stats["plateau_released_steps"] += int(np.sum(mask))
                    low = np.where(mask, np.minimum(low, self.comfort[0] - self.PLAT_COLD_K), low)
                    high = np.where(mask, np.maximum(high, self.comfort[1] + self.PLAT_WARM_K), high)
            return low, high, now, engaged

    class UnclippedPreheatMixin(FastPreheatRampMixin):
        """Remove V2CD_SuperV3's hard 0.40 eff_scale floor on short weekday nights
        (allow decay down to 0.20 on Tue-Fri while keeping 0.45 floor on post-weekend
        Mondays), plus optional linear pre-opening ramp instead of slamming 294.2 K early."""

        PREHEAT_INIT_LEAD = 0.65
        PREHEAT_DECAY = 0.85
        PREHEAT_BOOST = 1.30
        PREHEAT_MIN_LEAD = 0.20
        PREHEAT_MONDAY_FLOOR = 0.45
        USE_LINEAR_RAMP = False
        RAMP_MAX_LAG_K = 3.0

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            # Re-apply unclipped per-AHU pre-opening gate when not now
            if not now and engaged:
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                min_out = float(min(outs)) if outs else 290.0
                if not (mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5):
                    comfort_low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
                    comfort_high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
                    idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                    idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                    is_long = getattr(self, "_long", False)
                    lr = getattr(self, "long_ratio", 1.0) if is_long else 1.0
                    max_h = self.LONG_LEAD_MAX_HOURS if is_long else self.LEAD_MAX_HOURS
                    base_h = max(0.0, self.LEAD_BASE_HOURS + (getattr(self, "_arrival_offset", 0.0) if is_long else 0.0))
                    floor_s = self.PREHEAT_MONDAY_FLOOR if is_long else self.PREHEAT_MIN_LEAD

                    any_active = False
                    for a, group in enumerate(self.members):
                        if not group.size:
                            continue
                        if is_long and min_out <= 258.15 and float(np.min(estimate[group])) < self.comfort[0] - 2.0:
                            any_active = True
                            continue
                        gap_a = float(np.max(np.maximum(comfort_low[group] - estimate[group],
                                                        estimate[group] - comfort_high[group])))
                        if wait > 0.30 and gap_a <= 0.0:
                            low[group] = idle_low[group]
                            high[group] = idle_high[group]
                            continue
                        eff_scale = float(np.clip(self._ahu_lead[a] * lr, floor_s, 4.0))
                        lead_a = float(np.clip((base_h + self.LEAD_HOURS_PER_K * max(gap_a, 0.0)) * eff_scale,
                                               0.20, max_h))
                        if wait <= lead_a:
                            any_active = True
                            if self.USE_LINEAR_RAMP and wait > 0.15 and lead_a > 0.25 and gap_a > 0.5:
                                # Linear ramp target: avoid holding room at 294.2 K an hour early
                                frac = float(np.clip((wait - 0.15) / max(lead_a - 0.15, 0.10), 0.0, 1.0))
                                lag_k = frac * min(gap_a * 0.7, self.RAMP_MAX_LAG_K)
                                ramp_low = np.maximum(estimate[group] + 0.15, comfort_low[group] - lag_k)
                                low[group] = np.minimum(low[group], ramp_low)
                        else:
                            low[group] = idle_low[group]
                            high[group] = idle_high[group]
                    if not any_active:
                        low, high, engaged = idle_low, idle_high, False
            return low, high, now, engaged

    class PerRoomArrivalCapMixin:
        """Track morning arrivals (change > 0) with CleanDrift + per-room unaccounted
        arrival upper bound unk_arr[z] to tighten each room's effective afternoon capacity:
            cap_eff[z] = min(capacity, arrivals[z] + unk_arr[z])
        Directly unlocks:
          1. missed_partial_cap (72%-94% of all missed vacant rooms in cap>=2 buildings)
          2. never_arrived (68% of all missed vacant rooms in cap==1 buildings)
        Only activates after leaving==True (13:00+), with zero morning arrival risk!
        """

        ARR_SUSPECT_THR = 0.30     # any clean room with people <= 0.30 provably did NOT get an arrival
        ARR_USE_CONFIRMED = False  # if True, combine with StableCooling's confirmed_leaves
        ARR_COLD_K = 4.5
        ARR_WARM_K = 10.0

        def reset(self):
            super().reset()
            n = self.nz
            self._arr_credits = np.zeros(n, dtype=int)
            self._arr_unk = np.zeros(n, dtype=int)
            self._arr_rel = np.zeros(n, dtype=bool)
            self.stats["arrcap_released_steps"] = 0
            self.stats["arrcap_arrivals_credited"] = 0
            self.stats["arrcap_arrivals_seen"] = 0

        def _sense(self, obs):
            # Capture pre-update CleanDrift q_prev / count before parent mutates them
            prev_c1 = self.count_1
            prev_c2 = self.count_2
            q_cur = self.cd_q_cur
            q_prev = self.cd_q_prev
            dist_cur = self.cd_disturbed.copy() if self.cd_disturbed is not None else np.ones(self.nz, dtype=bool)
            mode_cur = bool(self.cd_mode_cur)
            has_drift = self.cd_has_drift.copy() if hasattr(self, "cd_has_drift") else np.zeros(self.nz, dtype=bool)
            drift_vec = self.cd_drift.copy() if hasattr(self, "cd_drift") else np.zeros(self.nz, dtype=float)

            super()._sense(obs)

            if self.sense_dead or self.count_1 is None:
                self._arr_rel.fill(False)
                return

            count = self.count_1
            if count == 0.0 and (prev_c1 is None or prev_c1 == 0.0):
                self._arr_credits.fill(0)
                self._arr_unk.fill(0)
                self._arr_rel.fill(False)
                return

            # Track morning arrivals (same 1-step lagged convention as _sense_cleanmax: change = prev_c1 - prev_c2)
            if prev_c1 is not None and prev_c2 is not None:
                change = prev_c1 - prev_c2
                if change > 0.0:
                    moved = int(round(change))
                    self.stats["arrcap_arrivals_seen"] += moved
                    if (
                        q_cur is None
                        or q_prev is None
                        or not mode_cur
                        or len(self.samples) < self.OCC_MIN_SAMPLES
                        or self.day_off
                    ):
                        self._arr_unk += moved
                    else:
                        pred_q = q_prev + np.where(has_drift, drift_vec, 0.0)
                        raw = (q_cur - pred_q) / self.PERSON_W
                        clean_mask = ~dist_cur
                        if int(np.sum(clean_mask)) < 4:
                            self._arr_unk += moved
                        else:
                            surprise = self._ahu_demean_clean(raw, clean_mask)
                            sig = float(np.median(self.samples))
                            if sig <= 0.1:
                                self._arr_unk += moved
                            else:
                                people = surprise / sig
                                cap = self._capacity()
                                rem_arr = np.maximum(0, cap - self._arr_credits)
                                credit, _ = self._attribute_cleanmax(
                                    people, clean_mask, dist_cur, moved, rem_arr, strict=False
                                )
                                c_sum = int(credit.sum())
                                if c_sum > 0 and np.all(self._arr_credits + credit <= cap):
                                    self._arr_credits += credit
                                    self.stats["arrcap_arrivals_credited"] += c_sum
                                unacc = moved - c_sum
                                if unacc > 0:
                                    # Only disturbed rooms or rooms with a positive thermal blip could have received an unaccounted arrival
                                    suspect = dist_cur | (people > self.ARR_SUSPECT_THR)
                                    if not np.any(suspect):
                                        suspect[:] = True
                                    self._arr_unk[suspect] += unacc

            # Afternoon release check using per-room tightened capacity upper bound!
            if self.leaving and not self.day_off:
                cap = self._capacity()
                cap_eff = np.minimum(cap, self._arr_credits + self._arr_unk)
                if self.ARR_USE_CONFIRMED:
                    deps = np.maximum(
                        self.departures,
                        np.maximum(getattr(self, "confirmed_leaves", self.departures),
                                   getattr(self, "verified_leaves", self.departures)),
                    )
                else:
                    deps = self.departures
                # Release if room's departures meet or exceed its provable morning occupancy upper bound!
                self._arr_rel = (cap_eff < cap) & (deps >= cap_eff) & (~self.released)
            else:
                self._arr_rel.fill(False)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and engaged and self.leaving and not self.day_off and np.any(self._arr_rel):
                mask = self._arr_rel & (~self.released)
                if np.any(mask):
                    self.stats["arrcap_released_steps"] += int(np.sum(mask))
                    low = np.where(mask, np.minimum(low, self.comfort[0] - self.ARR_COLD_K), low)
                    high = np.where(mask, np.maximum(high, self.comfort[1] + self.ARR_WARM_K), high)
            return low, high, now, engaged

    class ArrivalCapZeroExpMixin:
        """Dual-Observer (CleanDrift + Separation-Guarded RoomHeatObserver) Exact-Zero-Exposure
        Morning Arrival Capacity Upper Bound.

        Releases partial-cap (deps >= 1, arr_cred <= deps) and never-arrived (deps == 0,
        arr_cred == 0) rooms after leaving==True ONLY when:
          1. M_today = nz * cap - peak_today > 0 (today actually has unfilled seats)
          2. exp_miss[z] == 0.0 (room z was NEVER disturbed, NEVER blind, and NEVER showed
             a positive blip on ANY uncredited morning arrival step!)
          3. Global afternoon headcount conservation holds.
        """

        ALLOW_NEVER_ARRIVED = True
        COLD_K = 8.0
        WARM_K = 10.0

        def reset(self):
            super().reset()
            n = self.nz
            self._az_cred = np.zeros(n, dtype=int)
            self._az_exp_miss = np.zeros(n, dtype=float)
            self._az_max_sig = np.zeros(n, dtype=float)
            self._az_peak_today = 0
            self._az_rel = np.zeros(n, dtype=bool)
            self._az_last_rho = None
            self.stats["az_released_steps"] = 0

            orig_step = self.room_heat.step

            def wrapped_step(*args, **kwargs):
                sig = orig_step(*args, **kwargs)
                self._az_last_rho = None if sig is None else sig.copy()
                return sig

            self.room_heat.step = wrapped_step

        def _sense(self, obs):
            prev_c1 = self.count_1
            prev_c2 = self.count_2
            q_cur = self.cd_q_cur
            q_prev = self.cd_q_prev
            dist_cur = self.cd_disturbed.copy() if self.cd_disturbed is not None else np.ones(self.nz, dtype=bool)
            mode_cur = bool(self.cd_mode_cur)
            has_drift = self.cd_has_drift.copy() if hasattr(self, "cd_has_drift") else np.zeros(self.nz, dtype=bool)
            drift_vec = self.cd_drift.copy() if hasattr(self, "cd_drift") else np.zeros(self.nz, dtype=float)

            self._az_last_rho = None
            super()._sense(obs)

            if self.sense_dead or self.count_1 is None:
                self._az_rel.fill(False)
                return

            count = int(round(self.count_1))
            if count == 0 and (prev_c1 is None or int(round(prev_c1)) == 0):
                self._az_cred.fill(0)
                self._az_exp_miss.fill(0.0)
                self._az_max_sig.fill(0.0)
                self._az_peak_today = 0
                self._az_rel.fill(False)
                return

            self._az_peak_today = max(self._az_peak_today, count)

            if prev_c1 is not None and prev_c2 is not None:
                change = prev_c1 - prev_c2
                if change > 0.0:
                    moved = int(round(change))
                    cap = self._capacity()
                    credit = np.zeros(self.nz, dtype=int)
                    people = None

                    # Observer 1: High-precision CleanDrift on change > 0
                    if (
                        q_cur is not None
                        and q_prev is not None
                        and mode_cur
                        and len(self.samples) >= self.OCC_MIN_SAMPLES
                    ):
                        pred_q = q_prev + np.where(has_drift, drift_vec, 0.0)
                        raw = (q_cur - pred_q) / self.PERSON_W
                        clean_mask = ~dist_cur
                        if int(np.sum(clean_mask)) >= 4:
                            surprise = self._ahu_demean_clean(raw, clean_mask)
                            sig = float(np.median(self.samples))
                            if sig > 0.1:
                                people = surprise / sig
                                rem_arr = np.maximum(0, cap - self._az_cred)
                                c_cd, _ = self._attribute_cleanmax(
                                    people, clean_mask, dist_cur, moved, rem_arr, strict=False
                                )
                                if int(c_cd.sum()) > 0 and np.all(self._az_cred + c_cd <= cap):
                                    credit += c_cd

                    # Observer 2: Separation-guarded RoomHeatObserver (best >= 2.2 * second & > 3.5 * noise)
                    rem_moved = moved - int(credit.sum())
                    rho_sig = self._az_last_rho
                    if rem_moved > 0 and rho_sig is not None and np.all(np.isfinite(rho_sig)):
                        noise = np.maximum(self.room_heat.noise, 0.14)
                        rem_cap = np.maximum(0, cap - (self._az_cred + credit))
                        elig = (rem_cap > 0) & (credit == 0)
                        if int(np.sum(elig)) >= 2:
                            vals = np.where(elig, rho_sig, -1e9)
                            order = np.argsort(vals)[::-1]
                            k = min(rem_moved, int(np.sum(elig)))
                            runner_up = float(vals[order[k]]) if k < len(order) else 0.0
                            kth_val = float(vals[order[k - 1]])
                            if kth_val > 0.70 and kth_val > 2.2 * max(runner_up, 0.0):
                                picked = order[:k]
                                if np.all(rho_sig[picked] > 3.5 * noise[picked]):
                                    credit[picked] += 1

                    c_sum = int(credit.sum())
                    if c_sum > 0:
                        self._az_cred += credit

                    unacc = moved - c_sum
                    if unacc > 0:
                        avail = self._az_cred < cap
                        if people is not None:
                            self._az_max_sig = np.maximum(
                                self._az_max_sig, np.where((credit == 0) & avail, people, 0.0)
                            )
                        if rho_sig is not None and np.all(np.isfinite(rho_sig)):
                            self._az_max_sig = np.maximum(
                                self._az_max_sig, np.where((credit == 0) & avail, rho_sig, 0.0)
                            )
                        if people is not None:
                            suspect = avail & (dist_cur | (people > 0.30))
                        else:
                            # Blind step (e.g. mode switch or warmup): mark ALL available rooms suspect!
                            suspect = avail
                        if rho_sig is not None and np.all(np.isfinite(rho_sig)):
                            suspect = suspect | (avail & (rho_sig > 0.35))
                        if not np.any(suspect):
                            suspect = avail if np.any(avail) else np.ones(self.nz, dtype=bool)
                        self._az_exp_miss[suspect] += float(unacc) / float(np.sum(suspect))

            # Afternoon Zero-Exposure Release Check
            self._az_rel.fill(False)
            if self.leaving and not self.day_off and self._az_peak_today > 0:
                cap = self._capacity()
                m_today = self.nz * cap - self._az_peak_today
                if m_today <= 0:
                    return

                deps = np.maximum(
                    self.departures,
                    np.maximum(getattr(self, "confirmed_leaves", self.departures),
                               getattr(self, "verified_leaves", self.departures)),
                )
                rel_parent = self.released | (deps >= cap) | getattr(self, "heating_release", np.zeros(self.nz, dtype=bool))
                unrel = ~rel_parent

                cand_pc = (
                    unrel
                    & (deps >= 1)
                    & (self._az_cred <= deps)
                    & (self._az_cred < cap)
                    & (self._az_exp_miss <= 1e-9)
                    & (self._az_max_sig < 0.35)
                )
                if self.ALLOW_NEVER_ARRIVED:
                    cand_na = (
                        unrel
                        & (deps == 0)
                        & (self._az_cred == 0)
                        & (self._az_exp_miss <= 1e-9)
                        & (self._az_max_sig < 0.35)
                    )
                else:
                    cand_na = np.zeros(self.nz, dtype=bool)

                cand = cand_pc | cand_na
                c_idx = np.flatnonzero(cand)
                if c_idx.size > 0:
                    max_by_cons = max(0, int(np.sum(unrel)) - int(math.ceil(count / max(1, cap))))
                    limit = min(m_today, max_by_cons)
                    if limit > 0:
                        self._az_rel[c_idx[:limit]] = True

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and engaged and self.leaving and not self.day_off and np.any(self._az_rel):
                mask = self._az_rel & (~self.released)
                if np.any(mask):
                    self.stats["az_released_steps"] += int(np.sum(mask))
                    low = np.where(mask, np.minimum(low, self.comfort[0] - self.COLD_K), low)
                    high = np.where(mask, np.maximum(high, self.comfort[1] + self.WARM_K), high)
            return low, high, now, engaged

    class ArrivalCapDualZeroMixin(ArrivalCapZeroExpMixin):
        """Dual-observer zero-exposure:
        - If NEITHER observer sees an uncredited arrival step (blind step: people is None
          AND rho_sig is None), mark ALL rooms exposed (prevents singapore_blend_2 FPs!).
        - If RoomHeatObserver IS active on that step and sees rho_sig[z] <= 0.25, clear
          CleanDrift's actuator disturbance flag for room z so non-blind days unlock 5x-10x
          more partial_cap & never_arrived rooms at ~100% precision!
        """

        RHO_CLEAR_THR = 0.25

        def _sense(self, obs):
            prev_c1 = self.count_1
            prev_c2 = self.count_2
            q_cur = self.cd_q_cur
            q_prev = self.cd_q_prev
            dist_cur = self.cd_disturbed.copy() if self.cd_disturbed is not None else np.ones(self.nz, dtype=bool)
            mode_cur = bool(self.cd_mode_cur)
            has_drift = self.cd_has_drift.copy() if hasattr(self, "cd_has_drift") else np.zeros(self.nz, dtype=bool)
            drift_vec = self.cd_drift.copy() if hasattr(self, "cd_drift") else np.zeros(self.nz, dtype=float)

            self._az_last_rho = None
            # Call SCE._sense directly (skip parent ArrivalCapZeroExpMixin._sense)
            super(ArrivalCapZeroExpMixin, self)._sense(obs)

            if self.sense_dead or self.count_1 is None:
                self._az_rel.fill(False)
                return

            count = int(round(self.count_1))
            if count == 0 and (prev_c1 is None or int(round(prev_c1)) == 0):
                self._az_cred.fill(0)
                self._az_exp_miss.fill(0.0)
                self._az_max_sig.fill(0.0)
                self._az_peak_today = 0
                self._az_rel.fill(False)
                return

            self._az_peak_today = max(self._az_peak_today, count)

            if prev_c1 is not None and prev_c2 is not None:
                change = prev_c1 - prev_c2
                if change > 0.0:
                    moved = int(round(change))
                    cap = self._capacity()
                    credit = np.zeros(self.nz, dtype=int)
                    people = None

                    if (
                        q_cur is not None
                        and q_prev is not None
                        and mode_cur
                        and len(self.samples) >= self.OCC_MIN_SAMPLES
                    ):
                        pred_q = q_prev + np.where(has_drift, drift_vec, 0.0)
                        raw = (q_cur - pred_q) / self.PERSON_W
                        clean_mask = ~dist_cur
                        if int(np.sum(clean_mask)) >= 4:
                            surprise = self._ahu_demean_clean(raw, clean_mask)
                            sig = float(np.median(self.samples))
                            if sig > 0.1:
                                people = surprise / sig
                                rem_arr = np.maximum(0, cap - self._az_cred)
                                c_cd, _ = self._attribute_cleanmax(
                                    people, clean_mask, dist_cur, moved, rem_arr, strict=False
                                )
                                if int(c_cd.sum()) > 0 and np.all(self._az_cred + c_cd <= cap):
                                    credit += c_cd

                    rem_moved = moved - int(credit.sum())
                    rho_sig = self._az_last_rho
                    rho_ok = (rho_sig is not None and np.all(np.isfinite(rho_sig)))
                    if rem_moved > 0 and rho_ok:
                        noise = np.maximum(self.room_heat.noise, 0.14)
                        rem_cap = np.maximum(0, cap - (self._az_cred + credit))
                        elig = (rem_cap > 0) & (credit == 0)
                        if int(np.sum(elig)) >= 2:
                            vals = np.where(elig, rho_sig, -1e9)
                            order = np.argsort(vals)[::-1]
                            k = min(rem_moved, int(np.sum(elig)))
                            runner_up = float(vals[order[k]]) if k < len(order) else 0.0
                            kth_val = float(vals[order[k - 1]])
                            if kth_val > 0.70 and kth_val > 2.2 * max(runner_up, 0.0):
                                picked = order[:k]
                                if np.all(rho_sig[picked] > 3.5 * noise[picked]):
                                    credit[picked] += 1

                    c_sum = int(credit.sum())
                    if c_sum > 0:
                        self._az_cred += credit

                    unacc = moved - c_sum
                    if unacc > 0:
                        avail = self._az_cred < cap
                        if people is not None:
                            self._az_max_sig = np.maximum(
                                self._az_max_sig, np.where((credit == 0) & avail, people, 0.0)
                            )
                        if rho_ok:
                            self._az_max_sig = np.maximum(
                                self._az_max_sig, np.where((credit == 0) & avail, rho_sig, 0.0)
                            )

                        # A room is suspect ONLY if neither observer cleared it!
                        cd_susp = np.ones(self.nz, dtype=bool) if people is None else (dist_cur | (people > 0.30))
                        rho_susp = np.ones(self.nz, dtype=bool) if not rho_ok else (rho_sig > self.RHO_CLEAR_THR)
                        # If BOTH observers are blind -> everyone suspect!
                        # If at least one observer sees a room cleanly & quietly -> cleared!
                        if people is None and not rho_ok:
                            suspect = avail
                        elif people is not None and rho_ok:
                            suspect = avail & ((people > 0.30) | (rho_sig > self.RHO_CLEAR_THR) | (dist_cur & (rho_sig > 0.15)))
                        elif rho_ok:
                            suspect = avail & rho_susp
                        else:
                            suspect = avail & cd_susp

                        if not np.any(suspect):
                            suspect = avail if np.any(avail) else np.ones(self.nz, dtype=bool)
                        self._az_exp_miss[suspect] += float(unacc) / float(np.sum(suspect))

            # Afternoon Zero-Exposure Release Check
            self._az_rel.fill(False)
            if self.leaving and not self.day_off and self._az_peak_today > 0:
                cap = self._capacity()
                m_today = self.nz * cap - self._az_peak_today
                if m_today <= 0:
                    return

                deps = np.maximum(
                    self.departures,
                    np.maximum(getattr(self, "confirmed_leaves", self.departures),
                               getattr(self, "verified_leaves", self.departures)),
                )
                rel_parent = self.released | (deps >= cap) | getattr(self, "heating_release", np.zeros(self.nz, dtype=bool))
                unrel = ~rel_parent

                cand_pc = (
                    unrel
                    & (deps >= 1)
                    & (self._az_cred <= deps)
                    & (self._az_cred < cap)
                    & (self._az_exp_miss <= 1e-9)
                    & (self._az_max_sig < 0.35)
                )
                if self.ALLOW_NEVER_ARRIVED:
                    cand_na = (
                        unrel
                        & (deps == 0)
                        & (self._az_cred == 0)
                        & (self._az_exp_miss <= 1e-9)
                        & (self._az_max_sig < 0.35)
                    )
                else:
                    cand_na = np.zeros(self.nz, dtype=bool)

                cand = cand_pc | cand_na
                c_idx = np.flatnonzero(cand)
                if c_idx.size > 0:
                    max_by_cons = max(0, int(np.sum(unrel)) - int(math.ceil(count / max(1, cap))))
                    limit = min(m_today, max_by_cons)
                    if limit > 0:
                        self._az_rel[c_idx[:limit]] = True

    class ArrivalCapDualZeroS0Mixin(ArrivalCapDualZeroMixin):
        """Eliminate the 06:00 AM mode-switch blind step (c=0->k) using a pure statistical
        noise-spread gate:
        Compute AHU-demeaned pe_s0 = (q_cur - q_prev) / (PERSON_W * sig) across all rooms.
        Only trust pe_s0 to clear quiet rooms (pe_s0 <= 0.25) when the robust cross-room
        spread `1.4826 * median(|pe_s0|) <= 0.18` (so a +1.0 person arrival is > 4 sigma
        above 0.25 and cannot hide in noise!). Noisy step-0 startups (e.g. hot cooling slams)
        automatically fail the spread gate and fall back to safe full-building suspect.
        """

        S0_SUSPECT_THR = 0.25
        S0_MAX_SPREAD = 0.18

        def _sense(self, obs):
            prev_c1 = self.count_1
            prev_c2 = self.count_2
            q_cur = self.cd_q_cur
            q_prev = self.cd_q_prev
            dist_cur = self.cd_disturbed.copy() if self.cd_disturbed is not None else np.ones(self.nz, dtype=bool)
            mode_cur = bool(self.cd_mode_cur)
            has_drift = self.cd_has_drift.copy() if hasattr(self, "cd_has_drift") else np.zeros(self.nz, dtype=bool)
            drift_vec = self.cd_drift.copy() if hasattr(self, "cd_drift") else np.zeros(self.nz, dtype=float)

            self._az_last_rho = None
            super(ArrivalCapZeroExpMixin, self)._sense(obs)

            if self.sense_dead or self.count_1 is None:
                self._az_rel.fill(False)
                return

            count = int(round(self.count_1))
            if count == 0 and (prev_c1 is None or int(round(prev_c1)) == 0):
                self._az_cred.fill(0)
                self._az_exp_miss.fill(0.0)
                self._az_max_sig.fill(0.0)
                self._az_peak_today = 0
                self._az_rel.fill(False)
                return

            self._az_peak_today = max(self._az_peak_today, count)

            if prev_c1 is not None and prev_c2 is not None:
                change = prev_c1 - prev_c2
                if change > 0.0:
                    moved = int(round(change))
                    cap = self._capacity()
                    credit = np.zeros(self.nz, dtype=int)
                    people = None
                    pe_s0 = None

                    if (
                        q_cur is not None
                        and q_prev is not None
                        and len(self.samples) >= self.OCC_MIN_SAMPLES
                    ):
                        sig = float(np.median(self.samples))
                        if sig > 0.1:
                            clean_mask = ~dist_cur
                            if mode_cur and int(np.sum(clean_mask)) >= 4:
                                pred_q = q_prev + np.where(has_drift, drift_vec, 0.0)
                                raw = (q_cur - pred_q) / self.PERSON_W
                                surprise = self._ahu_demean_clean(raw, clean_mask)
                                people = surprise / sig
                                rem_arr = np.maximum(0, cap - self._az_cred)
                                c_cd, _ = self._attribute_cleanmax(
                                    people, clean_mask, dist_cur, moved, rem_arr, strict=False
                                )
                                if int(c_cd.sum()) > 0 and np.all(self._az_cred + c_cd <= cap):
                                    credit += c_cd
                            else:
                                raw0 = (q_cur - q_prev) / self.PERSON_W
                                dm0 = self._ahu_demean_clean(raw0, np.ones(self.nz, dtype=bool))
                                cand_pe = dm0 / sig
                                spread0 = 1.4826 * float(np.median(np.abs(cand_pe)))
                                if spread0 <= self.S0_MAX_SPREAD:
                                    pe_s0 = cand_pe
                                    if moved == 1:
                                        rem_arr = np.maximum(0, cap - self._az_cred)
                                        elig0 = rem_arr > 0
                                        if int(np.sum(elig0)) >= 2:
                                            vals0 = np.where(elig0, pe_s0, -1e9)
                                            ord0 = np.argsort(vals0)[::-1]
                                            if float(vals0[ord0[0]]) > 1.0 and float(vals0[ord0[0]]) > 2.5 * max(float(vals0[ord0[1]]), 0.0):
                                                credit[ord0[0]] += 1

                    rem_moved = moved - int(credit.sum())
                    rho_sig = self._az_last_rho
                    rho_ok = (rho_sig is not None and np.all(np.isfinite(rho_sig)))
                    if rem_moved > 0 and rho_ok:
                        noise = np.maximum(self.room_heat.noise, 0.14)
                        rem_cap = np.maximum(0, cap - (self._az_cred + credit))
                        elig = (rem_cap > 0) & (credit == 0)
                        if int(np.sum(elig)) >= 2:
                            vals = np.where(elig, rho_sig, -1e9)
                            order = np.argsort(vals)[::-1]
                            k = min(rem_moved, int(np.sum(elig)))
                            runner_up = float(vals[order[k]]) if k < len(order) else 0.0
                            kth_val = float(vals[order[k - 1]])
                            if kth_val > 0.70 and kth_val > 2.2 * max(runner_up, 0.0):
                                picked = order[:k]
                                if np.all(rho_sig[picked] > 3.5 * noise[picked]):
                                    credit[picked] += 1

                    c_sum = int(credit.sum())
                    if c_sum > 0:
                        self._az_cred += credit

                    unacc = moved - c_sum
                    if unacc > 0:
                        avail = self._az_cred < cap
                        if people is not None:
                            self._az_max_sig = np.maximum(
                                self._az_max_sig, np.where((credit == 0) & avail, people, 0.0)
                            )
                        elif pe_s0 is not None:
                            self._az_max_sig = np.maximum(
                                self._az_max_sig, np.where((credit == 0) & avail, pe_s0, 0.0)
                            )
                        if rho_ok:
                            self._az_max_sig = np.maximum(
                                self._az_max_sig, np.where((credit == 0) & avail, rho_sig, 0.0)
                            )

                        if people is not None and rho_ok:
                            suspect = avail & ((people > 0.30) | (rho_sig > self.RHO_CLEAR_THR) | (dist_cur & (rho_sig > 0.15)))
                        elif people is not None:
                            suspect = avail & (dist_cur | (people > 0.30))
                        elif pe_s0 is not None:
                            suspect = avail & (pe_s0 > self.S0_SUSPECT_THR)
                            if rho_ok:
                                suspect = suspect | (avail & (rho_sig > self.RHO_CLEAR_THR))
                        elif rho_ok:
                            suspect = avail & (rho_sig > self.RHO_CLEAR_THR)
                        else:
                            suspect = avail

                        if not np.any(suspect):
                            suspect = avail if np.any(avail) else np.ones(self.nz, dtype=bool)
                        self._az_exp_miss[suspect] += float(unacc) / float(np.sum(suspect))

            # Afternoon Zero-Exposure Release Check
            self._az_rel.fill(False)
            if self.leaving and not self.day_off and self._az_peak_today > 0:
                cap = self._capacity()
                m_today = self.nz * cap - self._az_peak_today
                if m_today <= 0:
                    return

                deps = np.maximum(
                    self.departures,
                    np.maximum(getattr(self, "confirmed_leaves", self.departures),
                               getattr(self, "verified_leaves", self.departures)),
                )
                rel_parent = self.released | (deps >= cap) | getattr(self, "heating_release", np.zeros(self.nz, dtype=bool))
                unrel = ~rel_parent

                cand_pc = (
                    unrel
                    & (deps >= 1)
                    & (self._az_cred <= deps)
                    & (self._az_cred < cap)
                    & (self._az_exp_miss <= 1e-9)
                    & (self._az_max_sig < 0.35)
                )
                if self.ALLOW_NEVER_ARRIVED:
                    cand_na = (
                        unrel
                        & (deps == 0)
                        & (self._az_cred == 0)
                        & (self._az_exp_miss <= 1e-9)
                        & (self._az_max_sig < 0.35)
                    )
                else:
                    cand_na = np.zeros(self.nz, dtype=bool)

                cand = cand_pc | cand_na
                c_idx = np.flatnonzero(cand)
                if c_idx.size > 0:
                    max_by_cons = max(0, int(np.sum(unrel)) - int(math.ceil(count / max(1, cap))))
                    limit = min(m_today, max_by_cons)
                    if limit > 0:
                        self._az_rel[c_idx[:limit]] = True

    class _StandaloneRoomHeatObserver:
        """Self-contained 8-feature RLS room heat observer (identical to StableCoolingEconomizer)
        for parents like OverlapEconomizer that do not instantiate room_heat."""

        def __init__(self, area):
            n = len(area)
            self.scale = area * (3620.0 / (300.0 * 70.0))
            self.coef = np.zeros((n, 8))
            self.coef[:, 0] = 1.0
            self.coef[:, 1] = 0.6
            self.cov = np.tile(np.diag([0.3, 0.4, 0.5, 0.5, 0.5, 0.05, 0.15, 0.15]), (n, 1, 1))
            self.dtemp = np.zeros(n)
            self.fast = np.zeros(n)
            self.slow = np.zeros(n)
            self.deep = np.zeros(n)
            self.last_heat = None
            self.last_out = None
            self.last_mode = None
            self.noise = np.full(n, 0.3)

        def step(self, before, after, heat, outside, mode, delta):
            d = (after - before) * self.scale
            signal = None
            if self.last_heat is not None and self.last_mode == mode:
                x = np.stack((
                    d - self.dtemp, d, self.fast, self.slow, self.deep,
                    (outside - self.last_out) * self.scale,
                    np.median(d / self.scale) * self.scale,
                    np.median((d - self.dtemp) / self.scale) * self.scale,
                ), axis=1)
                heat_change = (heat - self.last_heat) / 70.0
                signal = np.sum(x * self.coef, axis=1) - heat_change
                if delta == 0:
                    px = np.einsum("zij,zj->zi", self.cov, x)
                    gain = px / (0.9995 + np.sum(px * x, axis=1))[:, None]
                    self.coef -= gain * np.clip(signal, -3.0, 3.0)[:, None]
                    self.cov = (self.cov - gain[:, :, None] * px[:, None, :]) / 0.9995
                    peak = np.maximum(1.0, self.cov.diagonal(axis1=1, axis2=2).max(axis=1) / 2.0)
                    self.cov /= peak[:, None, None]
                    self.noise = 0.92 * self.noise + 0.08 * np.minimum(1.5, np.abs(signal))
            self.dtemp = d
            self.fast += 0.25 * (d - self.fast)
            self.slow += 0.045 * (d - self.slow)
            self.deep += 0.009 * (d - self.deep)
            self.last_heat = heat
            self.last_out = outside
            self.last_mode = mode
            return signal

    class OverlapArrivalCapDualZeroS0Mixin:
        """Stack Dual-Observer Exact-Zero-Exposure ArrivalCap + 06:00 S0 recovery onto
        OverlapEconomizer (which lacks room_heat), feeding an internal identical
        RoomHeatObserver purely for morning arrival tracking & disturbance clearing."""

        ALLOW_NEVER_ARRIVED = True
        RHO_CLEAR_THR = 0.25
        S0_SUSPECT_THR = 0.25
        S0_MAX_SPREAD = 0.18
        COLD_K = 8.0
        WARM_K = 10.0

        def reset(self):
            super().reset()
            n = self.nz
            self._az_rho = _StandaloneRoomHeatObserver(self.area)
            self._az_sensor_hist = []
            self._az_cred = np.zeros(n, dtype=int)
            self._az_exp_miss = np.zeros(n, dtype=float)
            self._az_max_sig = np.zeros(n, dtype=float)
            self._az_peak_today = 0
            self._az_rel = np.zeros(n, dtype=bool)
            self.stats["az_released_steps"] = 0

        def _sense(self, obs):
            prev_c1 = self.count_1
            prev_c2 = self.count_2
            q_cur = self.cd_q_cur
            q_prev = self.cd_q_prev
            dist_cur = self.cd_disturbed.copy() if self.cd_disturbed is not None else np.ones(self.nz, dtype=bool)
            mode_cur = bool(self.cd_mode_cur)
            has_drift = self.cd_has_drift.copy() if hasattr(self, "cd_has_drift") else np.zeros(self.nz, dtype=bool)
            drift_vec = self.cd_drift.copy() if hasattr(self, "cd_drift") else np.zeros(self.nz, dtype=float)

            super()._sense(obs)

            if self.sense_dead or self.count_1 is None:
                self._az_rel.fill(False)
                return

            # Feed standalone RoomHeatObserver identically to StableCoolingEconomizer
            change_int = None if prev_c1 is None or prev_c2 is None else int(round(prev_c1 - prev_c2))
            outside = np.array([
                self._kelvin(obs[i], "outside_air_temperature_sensor", 290.0)
                if i is not None else 290.0
                for i in self.outside_col
            ])[self.zone_ahu]
            hist = self._az_sensor_hist
            self._az_sensor_hist = (hist + [(self.seen.copy() if self.seen is not None else np.full(self.nz, 295.0), outside)])[-2:]
            rho_sig = None
            if len(hist) >= 2 and len(self.applied) >= 2 and self.seen is not None:
                flow, supply, coil, mode = self.applied[-2][:4]
                heat = flow * (supply - self.seen) + coil
                rho_sig = self._az_rho.step(hist[-1][0], self.seen, heat, hist[-2][1], mode, change_int)
            self._az_last_rho_sig = rho_sig

            count = int(round(self.count_1))
            if count == 0 and (prev_c1 is None or int(round(prev_c1)) == 0):
                self._az_cred.fill(0)
                self._az_exp_miss.fill(0.0)
                self._az_max_sig.fill(0.0)
                self._az_peak_today = 0
                self._az_rel.fill(False)
                return

            self._az_peak_today = max(self._az_peak_today, count)

            if prev_c1 is not None and prev_c2 is not None:
                change = prev_c1 - prev_c2
                if change > 0.0:
                    moved = int(round(change))
                    cap = self._capacity()
                    credit = np.zeros(self.nz, dtype=int)
                    people = None
                    pe_s0 = None

                    if (
                        q_cur is not None
                        and q_prev is not None
                        and len(self.samples) >= self.OCC_MIN_SAMPLES
                    ):
                        sig = float(np.median(self.samples))
                        if sig > 0.1:
                            clean_mask = ~dist_cur
                            if mode_cur and int(np.sum(clean_mask)) >= 4:
                                pred_q = q_prev + np.where(has_drift, drift_vec, 0.0)
                                raw = (q_cur - pred_q) / self.PERSON_W
                                surprise = self._ahu_demean_clean(raw, clean_mask)
                                people = surprise / sig
                                rem_arr = np.maximum(0, cap - self._az_cred)
                                c_cd, _ = self._attribute_cleanmax(
                                    people, clean_mask, dist_cur, moved, rem_arr, strict=False
                                )
                                if int(c_cd.sum()) > 0 and np.all(self._az_cred + c_cd <= cap):
                                    credit += c_cd
                            else:
                                raw0 = (q_cur - q_prev) / self.PERSON_W
                                dm0 = self._ahu_demean_clean(raw0, np.ones(self.nz, dtype=bool))
                                cand_pe = dm0 / sig
                                spread0 = 1.4826 * float(np.median(np.abs(cand_pe)))
                                if spread0 <= self.S0_MAX_SPREAD:
                                    pe_s0 = cand_pe
                                    if moved == 1:
                                        rem_arr = np.maximum(0, cap - self._az_cred)
                                        elig0 = rem_arr > 0
                                        if int(np.sum(elig0)) >= 2:
                                            vals0 = np.where(elig0, pe_s0, -1e9)
                                            ord0 = np.argsort(vals0)[::-1]
                                            if float(vals0[ord0[0]]) > 1.0 and float(vals0[ord0[0]]) > 2.5 * max(float(vals0[ord0[1]]), 0.0):
                                                credit[ord0[0]] += 1

                    rem_moved = moved - int(credit.sum())
                    rho_ok = (rho_sig is not None and np.all(np.isfinite(rho_sig)))
                    if rem_moved > 0 and rho_ok:
                        noise = np.maximum(self._az_rho.noise, 0.14)
                        rem_cap = np.maximum(0, cap - (self._az_cred + credit))
                        elig = (rem_cap > 0) & (credit == 0)
                        if int(np.sum(elig)) >= 2:
                            vals = np.where(elig, rho_sig, -1e9)
                            order = np.argsort(vals)[::-1]
                            k = min(rem_moved, int(np.sum(elig)))
                            runner_up = float(vals[order[k]]) if k < len(order) else 0.0
                            kth_val = float(vals[order[k - 1]])
                            if kth_val > 0.70 and kth_val > 2.2 * max(runner_up, 0.0):
                                picked = order[:k]
                                if np.all(rho_sig[picked] > 3.5 * noise[picked]):
                                    credit[picked] += 1

                    c_sum = int(credit.sum())
                    if c_sum > 0:
                        self._az_cred += credit

                    unacc = moved - c_sum
                    if unacc > 0:
                        avail = self._az_cred < cap
                        if people is not None:
                            self._az_max_sig = np.maximum(
                                self._az_max_sig, np.where((credit == 0) & avail, people, 0.0)
                            )
                        elif pe_s0 is not None:
                            self._az_max_sig = np.maximum(
                                self._az_max_sig, np.where((credit == 0) & avail, pe_s0, 0.0)
                            )
                        if rho_ok:
                            self._az_max_sig = np.maximum(
                                self._az_max_sig, np.where((credit == 0) & avail, rho_sig, 0.0)
                            )

                        if people is not None and rho_ok:
                            suspect = avail & ((people > 0.30) | (rho_sig > self.RHO_CLEAR_THR) | (dist_cur & (rho_sig > 0.15)))
                        elif people is not None:
                            suspect = avail & (dist_cur | (people > 0.30))
                        elif pe_s0 is not None:
                            suspect = avail & (pe_s0 > self.S0_SUSPECT_THR)
                            if rho_ok:
                                suspect = suspect | (avail & (rho_sig > self.RHO_CLEAR_THR))
                        elif rho_ok:
                            suspect = avail & (rho_sig > self.RHO_CLEAR_THR)
                        else:
                            suspect = avail

                        if not np.any(suspect):
                            suspect = avail if np.any(avail) else np.ones(self.nz, dtype=bool)
                        self._az_exp_miss[suspect] += float(unacc) / float(np.sum(suspect))

            # Afternoon Zero-Exposure Release Check
            self._az_rel.fill(False)
            if self.leaving and not self.day_off and self._az_peak_today > 0:
                cap = self._capacity()
                m_today = self.nz * cap - self._az_peak_today
                if m_today <= 0:
                    return

                deps = np.maximum(self.departures, getattr(self, "fused_leaves", self.departures))
                rel_parent = self.released | (deps >= cap)
                unrel = ~rel_parent

                cand_pc = (
                    unrel
                    & (deps >= 1)
                    & (self._az_cred <= deps)
                    & (self._az_cred < cap)
                    & (self._az_exp_miss <= 1e-9)
                    & (self._az_max_sig < 0.35)
                )
                if self.ALLOW_NEVER_ARRIVED:
                    cand_na = (
                        unrel
                        & (deps == 0)
                        & (self._az_cred == 0)
                        & (self._az_exp_miss <= 1e-9)
                        & (self._az_max_sig < 0.35)
                    )
                else:
                    cand_na = np.zeros(self.nz, dtype=bool)

                cand = cand_pc | cand_na
                c_idx = np.flatnonzero(cand)
                if c_idx.size > 0:
                    max_by_cons = max(0, int(np.sum(unrel)) - int(math.ceil(count / max(1, cap))))
                    limit = min(m_today, max_by_cons)
                    if limit > 0:
                        self._az_rel[c_idx[:limit]] = True

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and engaged and self.leaving and not self.day_off and np.any(self._az_rel):
                mask = self._az_rel & (~self.released)
                if np.any(mask):
                    self.stats["az_released_steps"] += int(np.sum(mask))
                    low = np.where(mask, np.minimum(low, self.comfort[0] - self.COLD_K), low)
                    high = np.where(mask, np.maximum(high, self.comfort[1] + self.WARM_K), high)
            return low, high, now, engaged

    OE = _load_oe_class()

    class CleanHeatingPendingMixin:
        """Require an undisturbed initial reading (~dist_evt) for heating-regime delayed
        MultiStepV2 departure credits (eliminates the building_973000/denver_blend room 27
        false release while keeping disturbed rooms in the conservation budget)."""

        def _sense(self, obs):
            dist_now = self.cd_disturbed.copy() if self.cd_disturbed is not None else np.ones(self.nz, dtype=bool)
            pend_before = self._ms_pending
            super()._sense(obs)
            # If super()._sense created a new _ms_pending on this step, attach dist_evt to it!
            if self._ms_pending is not None and self._ms_pending is not pend_before:
                self._ms_pending["dist_evt"] = dist_now

        def _resolve_pending(self, q_now, dist_now, mode_now):
            pend = self._ms_pending
            if pend is not None and self._ms_heating_regime and "dist_evt" in pend:
                # Merge dist_evt into hard_edge_evt ONLY for heating regime so disturbed
                # rooms cannot be credited (they still count in n_ambig / conservation!)
                pend["hard_edge_evt"] = pend["hard_edge_evt"] | pend["dist_evt"]
            super()._resolve_pending(q_now, dist_now, mode_now)

    class TrueRewardWeightsMixin:
        """Align dispatch objective with exact simulator reward derivatives:
        1. Time-of-use ELECTRIC_WEIGHT(hour, day): 1.82 off-peak, 2.05 mid-peak (6-11),
           2.22 peak (12-18) on weekdays, 1.82 weekends.
        2. Occupancy-scaled COMFORT_W_PER_K(count): simulator normalizes productivity
           regret by total_occupancy, so 1 person missing by 1 K costs ~250,000 W when
           count=1 vs ~10,000 W when count=25!
        """

        USE_TRUE_ELEC_W = True
        USE_TRUE_COMFORT_W = True

        def _targets(self, obs, estimate, hour, day):
            if self.USE_TRUE_ELEC_W:
                h = int((hour + 1e-5) % 24.0)
                if day < 5 and 12 <= h <= 18:
                    self.ELECTRIC_WEIGHT = 2.22
                elif day < 5 and 6 <= h <= 11:
                    self.ELECTRIC_WEIGHT = 2.05
                else:
                    self.ELECTRIC_WEIGHT = 1.82
            if self.USE_TRUE_COMFORT_W:
                count = float(obs[self.count_col]) if self.count_col is not None else 10.0
                if np.isfinite(count) and count > 0.0:
                    self.COMFORT_W_PER_K = float(np.clip(250000.0 / max(count, 1.0), 12000.0, 250000.0))
                else:
                    self.COMFORT_W_PER_K = 30000.0
            return super()._targets(obs, estimate, hour, day)

    class HotCoolingAirflowMixin:
        """Unlock CoolingAirflowMixin's continuous pressure sizing & 0.5 K SAT
        optimization during hot mechanical cooling (outside >= comfort[1], e.g.
        Singapore / Phoenix / summer afternoons), where native _solve_ahu_grid only
        searches coarse 1.5-2 K setpoints and coarse pressure steps."""

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            stored_before = self.stats.get("economizer_steps", 0)
            base = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
            # Only act when parent CoolingAirflowMixin skipped specifically because outside >= comfort[1]
            measuring_departures = self.leaving and not self.day_off and self.count_1 is not None and self.count_1 > 0
            if (
                measuring_departures
                or not base["run"]
                or outside < self.comfort[1]
                or np.max(base["coil"]) > 1.0
                or self.stats.get("economizer_steps", 0) != stored_before
            ):
                return base
            gain = self.gain[group]
            tie = self.coupling[group]
            stiff = 1.0 / gain + tie
            forcing = temp / gain + load + tie * mass
            required = np.maximum(forcing - stiff * high, 0.0)
            if np.max(required) < self.PERSON_W:
                return base

            sat = self.COOLING_SUPPLY_TARGETS[:, None]
            headroom = high[None, :] - sat
            feasible = np.all((required == 0.0) | (headroom > 0.25), axis=1)
            demand = required / np.maximum(headroom, 0.25)
            rated = self.AIR_WK * max_flow
            pressure = np.clip(
                self.DESIGN_PRESSURE * np.max(demand / rated, axis=1) ** 2,
                self.PRESSURE_FLOOR,
                self.DESIGN_PRESSURE,
            )
            full = rated * np.sqrt(pressure[:, None] / self.DESIGN_PRESSURE)
            conductance = np.clip(demand, self.DAMPER_FLOOR * full, full)
            flow = conductance.sum(axis=1)
            ret = (conductance @ temp) / flow
            spread = ret - outside  # negative when outside > ret
            recirc = np.full_like(ret, self.RECIRCULATION_CAP)
            mixed = outside + recirc * spread
            supply = np.minimum(sat[:, 0], mixed)
            feasible &= supply >= sat[:, 0] - 0.02
            after = (forcing + conductance * supply[:, None]) / (stiff + conductance)

            old_g = base["conductance"]
            old_flow = old_g.sum()
            old_mix = outside + base["recirc"] * (float(old_g @ temp / old_flow) - outside)
            old_sat = min(base["setpoint"], old_mix)
            old_after = (forcing + old_g * old_sat + base["coil"]) / (stiff + old_g)
            feasible &= np.all(
                (after >= np.minimum(low, old_after) - 0.002)
                & (after <= np.maximum(high, old_after) + 0.002),
                axis=1,
            )
            ac = np.maximum(mixed - supply, 0.0)
            watts = flow * (
                ac / self.COOLING_COP
                + pressure * (2.0 - recirc) / (self.AIR_WK * self.FAN_EFFICIENCY)
            )
            old_ac = max(0.0, old_mix - old_sat)
            old_watts = old_flow * (
                old_ac / self.COOLING_COP
                + base["pressure"] * (2.0 - base["recirc"]) / (self.AIR_WK * self.FAN_EFFICIENCY)
            )
            watts = np.where(feasible, watts, np.inf)
            j = int(np.argmin(watts))
            if old_watts - watts[j] <= max(12.0, 0.003 * old_watts):
                return base
            self.stats["airflow_refinements"] = self.stats.get("airflow_refinements", 0) + 1
            if getattr(self, "record_cooling", False):
                original_ac = np.maximum(old_mix - base["supply"], 0.0)
                self.daily_cooling[self.last_hour, group] += (
                    conductance[j] * ac[j] - old_g * original_ac
                ) / self.area[group]
            return dict(
                run=1,
                pressure=float(pressure[j]),
                setpoint=float(sat[j, 0]),
                recirc=float(recirc[j]),
                damper=conductance[j] / full[j],
                conductance=conductance[j],
                supply=np.full(group.size, supply[j]),
                coil=np.zeros(group.size),
                miss=float(np.sum(np.maximum(low - after[j], 0.0) + np.maximum(after[j] - high, 0.0))),
            )

    class SmartTankDrainMixin:
        """Harvest the 100-250 MJ stored in the 1.5 m3 boiler tank (6.27 MJ/K)
        earlier in the afternoon (last 90 min before closing) whenever tank
        temperature has >= 3 K headroom above required coil water temp and
        pump/damper are not saturated — avoiding stranding heat overnight to
        dissipate to cold outdoor air."""

        TANK_DRAIN_WINDOW_MIN = 90.0
        TANK_DRAIN_HEADROOM_K = 3.0

        def _decide(self, obs):
            action = super()._decide(obs)
            mins = getattr(self, "_ps_mins_left", 999.0)
            if (
                self.water_slot
                and 25.0 < mins <= self.TANK_DRAIN_WINDOW_MIN
                and self.applied
                and len(self.pressure_slot) > self.na
            ):
                water = (
                    self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0)
                    if self.water_col is not None
                    else 330.0
                )
                cont = action["continuous_action"]
                conductance, supply, heat = self.applied[-1][:3]
                active = (heat > 1.0) & (conductance > 0.0)
                pump_p = float(0.5 * (cont[self.pressure_slot[-1]] + 1.0) * 20.0)
                if not np.any(active):
                    req = 310.0
                else:
                    rise = np.maximum(
                        heat[active] / conductance[active],
                        heat[active] / (self.COIL_WK * 2.0),
                    )
                    req = float(np.clip(np.max(supply[active] + rise) + 2.0, 310.0, 350.0))
                if (
                    water >= req + self.TANK_DRAIN_HEADROOM_K
                    and pump_p < 6.0
                    and getattr(self, "_sat_mean_shortfall", 0.0) < 0.15
                ):
                    cont[self.water_slot[0]] = self._encode(
                        "supply_water_temperature_setpoint", self.HOT_WATER_IDLE, 310.0, 350.0
                    )
            return action

    class UpwardComfortWeightMixin:
        """One-sided upward scaling of COMFORT_W_PER_K when occupancy count <= 8:
        never drops below 30,000 W/K at high occupancy, but raises up to 250,000 W/K
        at count=1 to match the simulator's 1/count(t) comfort normalization."""

        def _targets(self, obs, estimate, hour, day):
            count = float(obs[self.count_col]) if self.count_col is not None else 10.0
            if np.isfinite(count) and 0.0 < count <= 8.0:
                self.COMFORT_W_PER_K = float(np.clip(250000.0 / max(count, 1.0), 30000.0, 250000.0))
            else:
                self.COMFORT_W_PER_K = 30000.0
            return super()._targets(obs, estimate, hour, day)

    class OverlapEconomizer_ArrivalCapS0(OverlapArrivalCapDualZeroS0Mixin, OE):
        pass

    class OE_ArrCapS0_CleanHeat(CleanHeatingPendingMixin, OverlapEconomizer_ArrivalCapS0):
        pass

    class OE_ArrCapS0_ElecW(TrueRewardWeightsMixin, OE_ArrCapS0_CleanHeat):
        USE_TRUE_ELEC_W = True
        USE_TRUE_COMFORT_W = False

    class OE_ArrCapS0_ElecW_NoClean(TrueRewardWeightsMixin, OverlapEconomizer_ArrivalCapS0):
        USE_TRUE_ELEC_W = True
        USE_TRUE_COMFORT_W = False

    class OE_ArrCapS0_TrueWeights(TrueRewardWeightsMixin, OE_ArrCapS0_CleanHeat):
        USE_TRUE_ELEC_W = True
        USE_TRUE_COMFORT_W = True

    class DualRhoDepartureMixin:
        """Fuse the already-computed standalone 8-feature RoomHeatObserver (_az_rho)
        into AFTERNOON departures (change < 0) whenever parent CleanDrift+MultiStepV2
        leaves rem_moved > 0 uncredited, using the same zero-FP separation guard
        (kth > 0.70, kth > 2.2 * runner_up, > 3.5 * noise) after 1-day RLS warmup."""

        RHO_DEP_MIN_STEP = 288
        RHO_DEP_MIN_VAL = 0.75
        RHO_DEP_SEP = 2.4
        RHO_DEP_SNR = 3.8

        def _sense(self, obs):
            prev_c1 = self.count_1
            prev_c2 = self.count_2
            dep_before = self.departures.copy()
            super()._sense(obs)
            if (
                self.sense_dead
                or self.day_off
                or not self.leaving
                or self.k < self.RHO_DEP_MIN_STEP
                or prev_c1 is None
                or prev_c2 is None
                or not hasattr(self, "_az_rho")
            ):
                return
            change = int(round(prev_c1 - prev_c2))
            if change >= 0:
                return
            moved = -change
            parent_cred = np.maximum(0, self.departures - dep_before)
            rem_moved = moved - int(parent_cred.sum())
            if rem_moved <= 0:
                return
            # Re-read the rho signal from _az_rho? We need the signal computed in super()._sense!
            rho_sig = getattr(self, "_az_last_rho_sig", None)
            if rho_sig is None or not np.all(np.isfinite(rho_sig)):
                return
            neg_rho = -rho_sig
            noise = np.maximum(self._az_rho.noise, 0.14)
            cap = self._capacity()
            rem_cap = np.maximum(0, cap - self.departures)
            elig = (~self.released) & (rem_cap > 0) & (parent_cred == 0)
            n_elig = int(np.sum(elig))
            if n_elig < 2:
                return
            vals = np.where(elig, neg_rho, -1e9)
            order = np.argsort(vals)[::-1]
            k = min(rem_moved, n_elig)
            runner_up = float(vals[order[k]]) if k < len(order) else 0.0
            kth_val = float(vals[order[k - 1]])
            if kth_val > self.RHO_DEP_MIN_VAL and kth_val > self.RHO_DEP_SEP * max(runner_up, 0.0):
                picked = order[:k]
                if np.all(neg_rho[picked] > self.RHO_DEP_SNR * noise[picked]):
                    self.departures[picked] += 1
                    self.stats["departures_credited"] += k
                    self.stats["rho_dep_credited"] = self.stats.get("rho_dep_credited", 0) + k
                    self.released |= (self.departures >= cap)
                    if hasattr(self, "fused_leaves"):
                        self.fused_leaves = np.maximum(self.fused_leaves, self.departures)

    class MorningMultiStepArrCapMixin:
        """Upgrade OverlapArrivalCapDualZeroS0Mixin with:
        1. moved >= 2 credit on clean 06:00 step-0 (pe_s0) using separation guard.
        2. 2-step MultiStepV2 persistence on uncredited morning arrivals (change > 0):
           resolving an ambiguous arrival at t+1 credits _az_cred AND rolls back the
           provisional exp_miss added at step t, restoring zero-exposure afternoon releases!
        """

        def reset(self):
            super().reset()
            self._az_arr_pend = None
            self.stats["az_ms_arr_credited"] = 0

        def _sense(self, obs):
            q_cur_now = self.cd_q_cur.copy() if self.cd_q_cur is not None else None
            q_prev_now = self.cd_q_prev.copy() if self.cd_q_prev is not None else None
            dist_now = self.cd_disturbed.copy() if self.cd_disturbed is not None else np.ones(self.nz, dtype=bool)
            mode_now = bool(self.cd_mode_cur)
            dr_before = np.where(self.cd_has_drift, self.cd_drift, 0.0) if hasattr(self, "cd_has_drift") else np.zeros(self.nz)
            prev_c1 = self.count_1
            prev_c2 = self.count_2
            cred_before = self._az_cred.copy()
            exp_before = self._az_exp_miss.copy()

            # 1. Resolve any pending morning arrival from step t-1 BEFORE super()._sense mutates state
            pend = self._az_arr_pend
            self._az_arr_pend = None
            if (
                pend is not None
                and q_cur_now is not None
                and mode_now
                and not self.day_off
                and not self.sense_dead
                and self.count_1 is not None
                and int(round(self.count_1)) > 0
            ):
                unacc = pend["unacc"]
                sig = pend["sig"]
                raw_next = (q_cur_now - (pend["q_evt"] + pend["dr"])) / self.PERSON_W
                clean_next = ~dist_now
                if int(np.sum(clean_next)) >= 4:
                    ppl_next = self._ahu_demean_clean(raw_next, clean_next) / sig
                    mad_next = 1.4826 * float(np.median(np.abs(ppl_next[clean_next])))
                    if mad_next <= 0.22:
                        ppl_evt = pend["ppl_evt"]
                        mad_evt = pend["mad_evt"]
                        ppl_pers = ppl_evt + ppl_next
                        ppl_step = ppl_evt - ppl_next
                        cap = self._capacity()
                        rem_cap = np.maximum(0, cap - self._az_cred)
                        elig = (rem_cap > 0) & (~pend["already_cred"]) & (~dist_now)
                        cand = np.zeros(self.nz, dtype=int)
                        n_ambig = 0
                        for z in range(self.nz):
                            if rem_cap[z] <= 0 or pend["already_cred"][z]:
                                continue
                            ve = float(ppl_evt[z])
                            vn = float(ppl_next[z])
                            vp = float(ppl_pers[z])
                            vs = float(ppl_step[z])
                            is_ramp = vn > 0.22 and (vs < 0.62 or vn > 0.25 * max(ve, 0.0))
                            is_imp = vp < 0.45
                            if elig[z]:
                                if (
                                    0.70 <= ve <= 1.35
                                    and ve > max(0.70, 7.0 * mad_evt)
                                    and 0.65 <= vp <= 1.45
                                    and vs >= 0.68
                                    and (-0.28 <= vn <= 0.22)
                                ):
                                    cand[z] = 1
                                elif (not is_ramp) and (not is_imp) and (ve > max(0.42, 5.0 * mad_evt)) and (vs > 0.40):
                                    n_ambig += 1
                            else:
                                if (not is_ramp) and (not is_imp) and (ve > 0.50) and (vp > 0.45):
                                    n_ambig += 1
                        s_cand = int(cand.sum())
                        if s_cand > 0 and (s_cand + n_ambig <= unacc) and np.all(self._az_cred + cand <= cap):
                            self._az_cred += cand
                            self.stats["az_ms_arr_credited"] += s_cand
                            # Roll back the resolved share of provisional exp_miss from step t-1!
                            frac_resolved = float(s_cand) / float(unacc)
                            self._az_exp_miss = np.maximum(0.0, self._az_exp_miss - frac_resolved * pend["exp_delta"])

            super()._sense(obs)

            if self.sense_dead or self.count_1 is None or int(round(self.count_1)) == 0:
                self._az_arr_pend = None
                return

            # 2. If this step had an uncredited morning arrival, queue it for 2-step persistence!
            if prev_c1 is not None and prev_c2 is not None:
                change = prev_c1 - prev_c2
                if change > 0.0 and q_cur_now is not None and q_prev_now is not None and len(self.samples) >= self.OCC_MIN_SAMPLES:
                    moved = int(round(change))
                    cred_delta = np.maximum(0, self._az_cred - cred_before)
                    unacc = moved - int(cred_delta.sum())
                    exp_delta = np.maximum(0.0, self._az_exp_miss - exp_before)
                    if unacc > 0 and float(np.sum(exp_delta)) > 1e-9:
                        sig = float(np.median(self.samples))
                        if sig > 0.1:
                            clean_mask = ~dist_now
                            if mode_now and int(np.sum(clean_mask)) >= 4:
                                raw = (q_cur_now - (q_prev_now + dr_before)) / self.PERSON_W
                                ppl_evt = self._ahu_demean_clean(raw, clean_mask) / sig
                                mad_evt = 1.4826 * float(np.median(np.abs(ppl_evt[clean_mask])))
                                if mad_evt <= 0.22:
                                    self._az_arr_pend = {
                                        "unacc": unacc,
                                        "already_cred": cred_delta > 0,
                                        "q_evt": q_cur_now,
                                        "dr": dr_before,
                                        "sig": sig,
                                        "ppl_evt": ppl_evt,
                                        "mad_evt": mad_evt,
                                        "exp_delta": exp_delta,
                                    }

    class OE_V2_HotAirflow(HotCoolingAirflowMixin, OverlapEconomizer_ArrivalCapS0):
        pass

    class OE_V2_TankDrain(SmartTankDrainMixin, OverlapEconomizer_ArrivalCapS0):
        pass

    class OE_V2_UpComfort(UpwardComfortWeightMixin, OverlapEconomizer_ArrivalCapS0):
        pass

    class OE_V2_Full(UpwardComfortWeightMixin, SmartTankDrainMixin, HotCoolingAirflowMixin, OverlapEconomizer_ArrivalCapS0):
        pass

    class MiddayNeverArrivedMixin:
        """Release provably never-arrived rooms (arr_cred==0, exp_miss==0, max_sig<0.35)
        at midday BEFORE self.leaving flips True, once the morning arrival window has
        closed (hour >= max(day_start + 5.0, learned_max_arr_hour + 0.5) AND >= 12 quiet
        steps since the last arrival). Immediately revokes if any late arrival occurs."""

        MIDDAY_MIN_ELAPSED_H = 5.0
        MIDDAY_QUIET_STEPS = 12
        MIDDAY_COLD_K = 4.5
        MIDDAY_WARM_K = 10.0

        def reset(self):
            super().reset()
            self._md_quiet_steps = 0
            self._md_max_arr_h = self.day_start + 4.0
            self._md_cur_hour = 0.0
            self._md_rel = np.zeros(self.nz, dtype=bool)
            self.stats["midday_na_steps"] = 0

        def _sense(self, obs):
            prev_c1 = self.count_1
            prev_c2 = self.count_2
            super()._sense(obs)
            self._md_rel.fill(False)
            if self.sense_dead or self.count_1 is None:
                return
            count = int(round(self.count_1))
            if count == 0 and (prev_c1 is None or int(round(prev_c1)) == 0):
                self._md_quiet_steps = 0
                return
            hour, _ = self._clock(obs)
            self._md_cur_hour = hour
            if prev_c1 is not None and prev_c2 is not None and (prev_c1 - prev_c2) > 0.0:
                self._md_quiet_steps = 0
                if not self.leaving and self.day_start <= hour < self.day_end:
                    self._md_max_arr_h = max(self._md_max_arr_h, hour)
            elif count > 0 and not self.leaving:
                self._md_quiet_steps += 1

            # Check midday never-arrived release BEFORE self.leaving
            if (
                not self.leaving
                and not self.day_off
                and self._az_peak_today > 0
                and self._md_quiet_steps >= self.MIDDAY_QUIET_STEPS
                and hour >= max(self.day_start + self.MIDDAY_MIN_ELAPSED_H, self._md_max_arr_h + 0.5)
                and hour < self.day_end - 1.0
            ):
                cap = self._capacity()
                m_today = self.nz * cap - self._az_peak_today
                if m_today <= 0:
                    return
                cand_na = (
                    (~self.released)
                    & (self._az_cred == 0)
                    & (self._az_exp_miss <= 1e-9)
                    & (self._az_max_sig < 0.35)
                )
                c_idx = np.flatnonzero(cand_na)
                if c_idx.size > 0:
                    max_by_cons = max(0, int(np.sum(~self.released)) - int(math.ceil(count / max(1, cap))))
                    limit = min(m_today, max_by_cons)
                    if limit > 0:
                        self._md_rel[c_idx[:limit]] = True

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and engaged and (not self.leaving) and (not self.day_off) and np.any(self._md_rel):
                mask = self._md_rel & (~self.released)
                if np.any(mask):
                    self.stats["midday_na_steps"] += int(np.sum(mask))
                    low = np.where(mask, np.minimum(low, self.comfort[0] - self.MIDDAY_COLD_K), low)
                    high = np.where(mask, np.maximum(high, self.comfort[1] + self.MIDDAY_WARM_K), high)
            return low, high, now, engaged

    class SafeDistMSHeatingMixin:
        """Keep 100% of MultiStepV2 delayed heating departures (preserving Minneapolis
        recall), but demote any delayed heating release whose initial event step had
        dist_evt[z]==True from DEEP_COLD_K (8.0 K) to SAFE_COLD_K (4.5 K) to cap
        FP comfort damage on mixed/denver buildings."""

        def _resolve_pending(self, q_now, dist_now, mode_now):
            pend = self._ms_pending
            dist_evt = pend.get("dist_evt") if pend is not None else None
            rel_before = self.released.copy()
            super()._resolve_pending(q_now, dist_now, mode_now)
            if dist_evt is not None and self._ms_heating_regime:
                newly_dist = self.released & (~rel_before) & dist_evt
                if np.any(newly_dist):
                    self.cd_rel_highconf[newly_dist] = False

    class ColdCornerBoostMixin:
        """Fix two winter single-zone bottlenecks discovered in 30-day unseen-OOD audit:
        1. On cold Tue-Fri mornings (min_out <= -10 C = 263.15 K), lift LEAD_MAX_HOURS
           from 3.0 h to 5.0 h so freezing corner zones don't miss 06:00-08:00.
        2. Trigger boiler water boost when ANY single zone has shortfall >= 0.75 K
           (not just building-wide mean shortfall >= 0.50 K, which averages out 1 cold zone).
        """

        COLD_WEEKDAY_OUT_K = 263.15
        COLD_WEEKDAY_MAX_H = 5.0
        SINGLE_ZONE_BOOST_K = 0.75

        def reset(self):
            super().reset()
            self._sat_max_shortfall = 0.0

        def _targets(self, obs, estimate, hour, day):
            now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
            is_long = bool(getattr(self, "_long", False))
            saved_max = self.LEAD_MAX_HOURS
            if (not now) and (not is_long):
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                min_out = float(min(outs)) if outs else 290.0
                if min_out <= self.COLD_WEEKDAY_OUT_K and float(np.min(estimate)) < self.comfort[0] - 2.0:
                    self.LEAD_MAX_HOURS = self.COLD_WEEKDAY_MAX_H
            try:
                low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            finally:
                self.LEAD_MAX_HOURS = saved_max
            self._sat_max_shortfall = float(np.max(np.maximum(low - estimate, 0.0)))
            return low, high, now, engaged

        def _decide(self, obs):
            saved_mean = getattr(self, "_sat_mean_shortfall", 0.0)
            if getattr(self, "_sat_max_shortfall", 0.0) >= self.SINGLE_ZONE_BOOST_K:
                self._sat_mean_shortfall = max(saved_mean, 0.55)
            try:
                return super()._decide(obs)
            finally:
                self._sat_mean_shortfall = saved_mean

    class OffPeakPreCoolMixin:
        """Shift hot-climate morning pull-down earlier into the 05:00-05:55 off-peak
        tariff window (instead of waiting until 05:35 and slamming 2000 Pa at 06:00
        mid-peak tariff), using the native linear ramp to cool at low fan pressure."""

        HOT_PRECOOL_WAIT_H = 1.00

        def _targets(self, obs, estimate, hour, day):
            now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
            if not now:
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5:
                    if 0.42 < wait <= self.HOT_PRECOOL_WAIT_H:
                        # Bypass V2CD_SuperV3's wait > 0.42 cutoff and use linear ramp toward comfort_high
                        low, high, now_r, engaged = super()._targets(obs, estimate, hour, day)
                        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                                         self.BASE_MARGIN, self.MAX_MARGIN)
                        comfort_high = self.comfort[1] - margin
                        steps_left = max(1.0, wait * 12.0 - 2.0)
                        ramp_high = np.where(
                            estimate > comfort_high,
                            estimate - (estimate - comfort_high) / steps_left,
                            comfort_high,
                        )
                        high = np.maximum(ramp_high, comfort_high)
                        low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                        return low, high, now_r, True
            return super()._targets(obs, estimate, hour, day)

    class NoColdExtraRLSMixin:
        """Disable 5-feature quiet-coil RLS cold-side setback (EXTRA_COLD_K = 0.0)
        while preserving its warm-side cooling setback (EXTRA_WARM_K = 4.5 K),
        eliminating cold-side RLS FP excursions like building_973000 Day 10 z=25."""

        EXTRA_COLD_K = 0.0

    class OE_V2_DualRhoDep(DualRhoDepartureMixin, OverlapEconomizer_ArrivalCapS0):
        pass

    class OE_V2_MSArrCap(MorningMultiStepArrCapMixin, OverlapEconomizer_ArrivalCapS0):
        pass

    class OE_V2_MiddayNA(MiddayNeverArrivedMixin, OE_V2_MSArrCap):
        pass

    class OE_V2_SafeDistMS(SafeDistMSHeatingMixin, OE_V2_MSArrCap):
        pass

    class OE_V2_OccV3(SafeDistMSHeatingMixin, MiddayNeverArrivedMixin, OE_V2_MSArrCap):
        pass

    class OE_V2_OccPlus(DualRhoDepartureMixin, MorningMultiStepArrCapMixin, OverlapEconomizer_ArrivalCapS0):
        pass

    class OE_V3_ColdCorner(ColdCornerBoostMixin, OE_V2_MiddayNA):
        pass

    class OE_V3_NoColdRLS(NoColdExtraRLSMixin, OE_V2_MiddayNA):
        pass

    class OE_V3_ColdCombo(ColdCornerBoostMixin, NoColdExtraRLSMixin, OE_V2_MiddayNA):
        pass

    class OE_V3_PreCool100(OffPeakPreCoolMixin, OE_V2_MiddayNA):
        HOT_PRECOOL_WAIT_H = 1.00

    class OE_V3_PreCool075(OffPeakPreCoolMixin, OE_V2_MiddayNA):
        HOT_PRECOOL_WAIT_H = 0.75

    class LateHotPreCoolMixin:
        """Delay hot-climate morning pre-cool later than V2CD_SuperV3's 0.42 h (05:35)
        cutoff (e.g. 0.25 h = 05:45 or 0.17 h = 05:50) to cut 30% hot outdoor ventilation
        and envelope conduction before 06:00."""

        LATE_COOL_WAIT_H = 0.25

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if not now and engaged:
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5:
                    if wait > self.LATE_COOL_WAIT_H:
                        high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                        engaged = False
            return low, high, now, engaged

    class OE_V3_LateCool025(LateHotPreCoolMixin, OE_V3_NoColdRLS):
        LATE_COOL_WAIT_H = 0.25

    class OE_V3_LateCool017(LateHotPreCoolMixin, OE_V3_NoColdRLS):
        LATE_COOL_WAIT_H = 0.17

    class OE_V3_LateCool009(LateHotPreCoolMixin, OE_V3_NoColdRLS):
        LATE_COOL_WAIT_H = 0.09

    class AdaptiveHotPreCoolMixin:
        """Online per-AHU adaptive hot-climate pre-cool lead (replaces fixed 0.42 h = 05:35):
        starts at 0.42 h; each hot morning graded at 06:00-06:15 per AHU:
          - if max(estimate[group] - comfort[1]) <= 0.0 (zero hot miss): decay x0.85 down to 0.17 h (05:50)
          - if max(estimate[group] - comfort[1]) > 0.03 K: boost x1.35 up to 0.60 h
        Captures -1.35% savings on fast-cooling buildings while automatically protecting slower ones!"""

        HOT_LEAD_INIT = 0.42
        HOT_LEAD_MIN = 0.17
        HOT_LEAD_MAX = 0.60
        HOT_LEAD_DECAY = 0.85
        HOT_LEAD_BOOST = 1.35
        HOT_MISS_THR = 0.03

        def reset(self):
            super().reset()
            self._hot_lead = np.full(self.na, self.HOT_LEAD_INIT, dtype=float)
            self._hot_morning_active = False
            self._hot_graded = True
            self._hot_max_miss = np.zeros(self.na, dtype=float)

        def _targets(self, obs, estimate, hour, day):
            now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
            outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                    for c in self.outside_col if c is not None]
            mean_out = float(np.mean(outs)) if outs else 290.0

            if now:
                elapsed = (hour - self.day_start) % 24.0
                if self._hot_morning_active and not self._hot_graded:
                    if elapsed < 0.25:
                        for a, group in enumerate(self.members):
                            if group.size:
                                miss_a = float(np.max(np.maximum(estimate[group] - self.comfort[1], 0.0)))
                                self._hot_max_miss[a] = max(self._hot_max_miss[a], miss_a)
                    else:
                        for a in range(self.na):
                            if self._hot_max_miss[a] > self.HOT_MISS_THR:
                                self._hot_lead[a] = float(np.clip(self._hot_lead[a] * self.HOT_LEAD_BOOST, self.HOT_LEAD_MIN, self.HOT_LEAD_MAX))
                            else:
                                self._hot_lead[a] = float(np.clip(self._hot_lead[a] * self.HOT_LEAD_DECAY, self.HOT_LEAD_MIN, self.HOT_LEAD_MAX))
                        self._hot_graded = True
                        self._hot_morning_active = False
                return super()._targets(obs, estimate, hour, day)

            # Pre-opening hot-climate per-AHU gate
            wait = self._hours_to_start(hour, day)
            if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5 and wait <= 1.0:
                self._hot_morning_active = True
                self._hot_graded = False
                self._hot_max_miss.fill(0.0)
                low, high, now_r, engaged = super()._targets(obs, estimate, hour, day)
                if wait > self.HOT_LEAD_MAX:
                    return low, high, now_r, False
                idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                                 self.BASE_MARGIN, self.MAX_MARGIN)
                comfort_high = self.comfort[1] - margin
                steps_left = max(1.0, wait * 12.0 - 2.0)
                ramp_high = np.maximum(
                    np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high),
                    comfort_high,
                )
                any_on = False
                out_high = idle_high.copy()
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    if wait <= self._hot_lead[a]:
                        out_high[group] = ramp_high[group]
                        any_on = True
                if any_on:
                    return idle_low, out_high, now_r, True
                return idle_low, idle_high, now_r, False

            return super()._targets(obs, estimate, hour, day)

    class OE_V3_AdaptHotCool(AdaptiveHotPreCoolMixin, OE_V3_NoColdRLS):
        pass

    class OE_V3_All(OffPeakPreCoolMixin, ColdCornerBoostMixin, NoColdExtraRLSMixin, OE_V2_MiddayNA):
        HOT_PRECOOL_WAIT_H = 1.00

    class PerZonePreheatMixin:
        """Structural breakout from AHU-level preheat: each zone z computes its own
        preheat start time lead_z using an online-learned per-zone lead factor
        self._zone_lead[z] (graded at 06:15 per zone). Zones with wait > lead_z
        stay at idle_low (coil=0, damper=0.10) instead of being heated early just
        because one corner zone on the same AHU is cold."""

        ZONE_LEAD_MIN_SCALE = 0.35
        ZONE_LEAD_MAX_SCALE = 4.0
        ZONE_LEAD_DECAY = 0.94
        ZONE_LEAD_BOOST = 1.28
        ZONE_LEAD_MIN_H = 0.25
        COLD_ZONE_MAX_H = 3.0

        def reset(self):
            super().reset()
            self._zone_lead = np.ones(self.nz, dtype=float)
            self._zone_checked = True
            self._was_now_zone = False

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)

            # 1. Per-zone morning grading at 06:15 (elapsed >= 0.25 h)
            if now and not self._was_now_zone:
                self._zone_checked = False
            self._was_now_zone = now

            if now and not self._zone_checked and (hour - self.day_start) % 24.0 >= 0.25:
                self._zone_checked = True
                miss_z = np.maximum(self.comfort[0] - estimate, 0.0)
                self._zone_lead = np.where(
                    miss_z > 0.15,
                    np.clip(self._zone_lead * self.ZONE_LEAD_BOOST, self.ZONE_LEAD_MIN_SCALE, self.ZONE_LEAD_MAX_SCALE),
                    np.where(
                        miss_z <= 0.0,
                        np.clip(self._zone_lead * self.ZONE_LEAD_DECAY, self.ZONE_LEAD_MIN_SCALE, self.ZONE_LEAD_MAX_SCALE),
                        self._zone_lead,
                    ),
                )

            # 2. Pre-opening per-zone heating trajectory gate
            if not now:
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                min_out = float(min(outs)) if outs else 290.0
                is_hot_mode = (mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5)
                is_econ_cooling = (
                    bool(getattr(self, "store_cooling", False))
                    and float(np.max(getattr(self, "next_load", np.zeros(1)))) >= 2.0
                )
                if not is_hot_mode and not is_econ_cooling and wait <= 7.0:
                    margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                                     self.BASE_MARGIN, self.MAX_MARGIN)
                    comfort_low = self.comfort[0] + margin
                    idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                    idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                    is_long = bool(getattr(self, "_long", False))
                    lr = float(getattr(self, "long_ratio", 1.0)) if is_long else 1.0
                    base_h = max(0.0, self.LEAD_BASE_HOURS + (float(getattr(self, "_arrival_offset", 0.0)) if is_long else 0.0))

                    gap_z = np.maximum(comfort_low - estimate, 0.0)
                    eff_z = np.clip(self._zone_lead * lr, self.ZONE_LEAD_MIN_SCALE, self.ZONE_LEAD_MAX_SCALE)
                    if is_long:
                        max_h_z = np.full(self.nz, self.LONG_LEAD_MAX_HOURS, dtype=float)
                        if min_out <= 258.15:
                            max_h_z = np.where(estimate < self.comfort[0] - 2.0, 7.0, max_h_z)
                    else:
                        if self.COLD_ZONE_MAX_H > self.LEAD_MAX_HOURS and min_out <= 263.15:
                            max_h_z = np.where(gap_z > 4.0, self.COLD_ZONE_MAX_H, self.LEAD_MAX_HOURS)
                        else:
                            max_h_z = np.full(self.nz, self.LEAD_MAX_HOURS, dtype=float)

                    lead_z = np.clip((base_h + self.LEAD_HOURS_PER_K * gap_z) * eff_z, self.ZONE_LEAD_MIN_H, max_h_z)
                    active_z = (gap_z > 0.0) & ((wait <= lead_z) | (wait <= 0.25))

                    if np.any(active_z):
                        steps_left = max(1.0, wait * 12.0 - 3.0)
                        ramp_low = np.minimum(
                            comfort_low,
                            np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low),
                        )
                        low = np.where(active_z, ramp_low, idle_low)
                        high = np.where(active_z, np.maximum(high, self.comfort[1]), idle_high)
                        engaged = True
                    elif engaged and not np.any(estimate > self.comfort[1]):
                        low = idle_low
                        high = idle_high
                        engaged = False

            return low, high, now, engaged

    class SCE_PerZonePreheat(PerZonePreheatMixin, SCE):
        ZONE_LEAD_MIN_SCALE = 0.35
        ZONE_LEAD_DECAY = 0.94
        ZONE_LEAD_BOOST = 1.28
        ZONE_LEAD_MIN_H = 0.25
        COLD_ZONE_MAX_H = 3.0

    class SCE_PerZonePreheat_Fast(PerZonePreheatMixin, SCE):
        ZONE_LEAD_MIN_SCALE = 0.25
        ZONE_LEAD_DECAY = 0.88
        ZONE_LEAD_BOOST = 1.32
        ZONE_LEAD_MIN_H = 0.20
        COLD_ZONE_MAX_H = 5.0

    class BurstBridgeOccMixin:
        """Sliding-window burst-bridging trajectory occupancy observer:
        collects BURST_W pre/post quiet steps around multi-step (<= BURST_MAX_LEN)
        or single-step arrivals/departures and solves across the full burst window
        using median-filtered CleanDrift signals and headcount conservation."""

        ENABLE_BURST_DEP = True
        ENABLE_BURST_ARR = True
        BURST_W = 3
        BURST_MAX_LEN = 4
        BURST_MAX_MAD = 0.16
        BURST_COIL_DIFF_W = 120.0

        def reset(self):
            super().reset()
            self._bb_quiet = []
            self._bb_active = None
            self.stats["burst_dep_credited"] = 0
            self.stats["burst_arr_credited"] = 0

        def _sense(self, obs):
            prev_c1 = self.count_1
            prev_c2 = self.count_2
            q_cur = self.cd_q_cur.copy() if self.cd_q_cur is not None else None
            dist_cur = (
                self.cd_disturbed.copy()
                if self.cd_disturbed is not None
                else np.ones(self.nz, dtype=bool)
            )
            coil_cur = (
                self.cd_coil_prev1.copy()
                if self.cd_coil_prev1 is not None
                else np.zeros(self.nz)
            )
            mode_cur = bool(self.cd_mode_cur)
            dep_before = self.departures.copy()
            arr_before = self._az_cred.copy()
            exp_before = self._az_exp_miss.copy()

            super()._sense(obs)

            if (
                self.sense_dead
                or self.count_1 is None
                or (int(round(self.count_1)) == 0 and (prev_c1 is None or int(round(prev_c1)) == 0))
            ):
                self._bb_quiet.clear()
                self._bb_active = None
                return

            if q_cur is None or prev_c1 is None or prev_c2 is None:
                return

            change = int(round(prev_c1 - prev_c2))
            dep_delta = np.maximum(0, self.departures - dep_before)
            arr_delta = np.maximum(0, self._az_cred - arr_before)
            exp_delta = np.maximum(0.0, self._az_exp_miss - exp_before)

            if change == 0:
                if self._bb_active is not None:
                    self._bb_active["post"].append((q_cur, dist_cur, coil_cur, mode_cur))
                    if len(self._bb_active["post"]) >= self.BURST_W:
                        self._resolve_burst(self._bb_active)
                        self._bb_active = None
                self._bb_quiet.append((q_cur, dist_cur, coil_cur, mode_cur))
                if len(self._bb_quiet) > self.BURST_W:
                    del self._bb_quiet[:-self.BURST_W]
            else:
                sign = 1 if change > 0 else -1
                moved = abs(change)
                cred_d = arr_delta if sign == 1 else dep_delta
                if (
                    self._bb_active is not None
                    and self._bb_active["sign"] == sign
                    and len(self._bb_active["post"]) == 0
                    and self._bb_active["blen"] < self.BURST_MAX_LEN
                ):
                    self._bb_active["moved"] += moved
                    self._bb_active["already_cred"] += cred_d
                    self._bb_active["exp_delta"] += exp_delta
                    self._bb_active["blen"] += 1
                else:
                    if len(self._bb_quiet) >= 2 and (
                        (sign == -1 and self.ENABLE_BURST_DEP)
                        or (sign == 1 and self.ENABLE_BURST_ARR)
                    ):
                        self._bb_active = {
                            "sign": sign,
                            "pre": list(self._bb_quiet),
                            "post": [],
                            "moved": moved,
                            "already_cred": cred_d.copy(),
                            "exp_delta": exp_delta.copy(),
                            "blen": 1,
                        }
                    else:
                        self._bb_active = None
                self._bb_quiet.clear()

        def _resolve_burst(self, b):
            if (
                self.day_off
                or len(self.samples) < self.OCC_MIN_SAMPLES
                or not all(s[3] for s in b["pre"])
                or not all(s[3] for s in b["post"])
            ):
                return
            rem_moved = b["moved"] - int(b["already_cred"].sum())
            if rem_moved <= 0:
                return
            sig = float(np.median(self.samples))
            if sig <= 0.1:
                return

            q_pre = np.stack([s[0] for s in b["pre"]])
            d_pre = np.stack([s[1] for s in b["pre"]])
            c_pre = np.stack([s[2] for s in b["pre"]])
            q_post = np.stack([s[0] for s in b["post"]])
            d_post = np.stack([s[1] for s in b["post"]])
            c_post = np.stack([s[2] for s in b["post"]])

            win_clean = np.zeros(self.nz, dtype=bool)
            q_pre_med = np.zeros(self.nz, dtype=float)
            q_post_med = np.zeros(self.nz, dtype=float)
            for z in range(self.nz):
                pre_ok = ~d_pre[:, z]
                post_ok = ~d_post[:, z]
                coil_quiet = abs(float(np.median(c_post[:, z])) - float(np.median(c_pre[:, z]))) <= self.BURST_COIL_DIFF_W
                win_clean[z] = (int(pre_ok.sum()) >= 2) and (int(post_ok.sum()) >= 2) and coil_quiet
                q_pre_med[z] = float(np.median(q_pre[pre_ok, z])) if pre_ok.any() else float(np.median(q_pre[:, z]))
                q_post_med[z] = float(np.median(q_post[post_ok, z])) if post_ok.any() else float(np.median(q_post[:, z]))

            raw = b["sign"] * (q_post_med - q_pre_med) / self.PERSON_W
            unrel = (~self.released) if b["sign"] == -1 else np.ones(self.nz, dtype=bool)
            clean_ref = win_clean & unrel
            if int(clean_ref.sum()) < 4:
                return
            ppl = self._ahu_demean_clean(raw, clean_ref) / sig
            mad = 1.4826 * float(np.median(np.abs(ppl[clean_ref])))
            if mad > self.BURST_MAX_MAD:
                return

            cap = self._capacity()
            rem_cap = np.maximum(0, cap - (self.departures if b["sign"] == -1 else self._az_cred))
            cand = np.zeros(self.nz, dtype=int)
            n_ambig = 0
            for z in range(self.nz):
                if not unrel[z] or rem_cap[z] <= 0 or b["already_cred"][z] > 0:
                    continue
                v = float(ppl[z])
                if win_clean[z]:
                    if 0.72 <= v <= 1.32 and v > max(0.72, 6.5 * mad):
                        cand[z] = 1
                    elif v > 1.32 and v > 6.5 * mad and 2 <= int(round(v)) <= int(rem_cap[z]) and abs(v - round(v)) <= 0.28:
                        cand[z] = int(round(v))
                    elif v > max(0.42, 4.5 * mad):
                        n_ambig += 1
                else:
                    if v > 0.45:
                        n_ambig += 1

            s_cand = int(cand.sum())
            if s_cand > 0 and (s_cand + n_ambig <= rem_moved):
                if b["sign"] == -1 and np.all(self.departures + cand <= cap):
                    self.departures += cand
                    self.stats["departures_credited"] += s_cand
                    self.stats["burst_dep_credited"] += s_cand
                    newly = (self.departures >= cap) & (~self.released)
                    self.released |= (self.departures >= cap)
                    if hasattr(self, "cd_rel_highconf"):
                        self.cd_rel_highconf |= newly
                    if hasattr(self, "fused_leaves"):
                        self.fused_leaves = np.maximum(self.fused_leaves, self.departures)
                elif b["sign"] == 1 and np.all(self._az_cred + cand <= cap):
                    self._az_cred += cand
                    self.stats["burst_arr_credited"] += s_cand
                    frac = min(1.0, float(s_cand) / float(rem_moved))
                    self._az_exp_miss = np.maximum(0.0, self._az_exp_miss - frac * b["exp_delta"])

    class SCE_ArrivalCap_DualZero_S0(ArrivalCapDualZeroS0Mixin, SCE):
        ALLOW_NEVER_ARRIVED = True

    class SCE_BurstDep(BurstBridgeOccMixin, SCE_ArrivalCap_DualZero_S0):
        ENABLE_BURST_DEP = True
        ENABLE_BURST_ARR = False

    class SCE_BurstArr(BurstBridgeOccMixin, SCE_ArrivalCap_DualZero_S0):
        ENABLE_BURST_DEP = False
        ENABLE_BURST_ARR = True

    class SCE_MultiStepV2Mixin:
        """Port MultiStepV2 (Triple Step-Function Lock, D2_ECHO_AT_T1, scale-invariant
        ramp-ghost rejection, sign-symmetric heating-only DeferS23) directly onto
        SCE_ArrivalCap_DualZero_S0 (StableCoolingEconomizer LB 0.00922 base), without
        touching _targets or extra_rls."""

        MS_TIER = 1
        VN_MIN = -0.28
        VN_MAX = 0.22
        CLEAN_HEAT_PENDING = False

        def reset(self):
            super().reset()
            self._ms_pending = None
            self._ms_q_prev2 = None
            self._ms_dist_prev = None
            self._ms_chg_prev = 0
            self._ms_run_edge = np.zeros(self.nz, dtype=bool)
            self._ms_coil_edge = np.zeros(self.nz, dtype=bool)
            self._ms_stats_cred = 0
            self._ms_heating_regime = True
            self._ms_min_out = 290.0

        def _observe(self, reading):
            run_prev = self.cd_run_prev.copy() if self.cd_run_prev is not None else None
            c1_prev = self.cd_coil_prev1.copy() if self.cd_coil_prev1 is not None else None
            super()._observe(reading)
            self._ms_run_edge = np.zeros(self.nz, dtype=bool)
            self._ms_coil_edge = np.zeros(self.nz, dtype=bool)
            if len(self.applied) >= 2 and self.cd_q_cur is not None:
                rec = self.applied[-2]
                r_cur = rec[0] > 0.0
                c_cur = rec[2]
                if run_prev is not None:
                    self._ms_run_edge = (r_cur != run_prev)
                if c1_prev is not None:
                    self._ms_coil_edge = ((c_cur > 1.0) != (c1_prev > 1.0))

        def _attribute_cleanmax(self, ppl, clean_mask, dist_unrel, moved, rem_cap, strict=False):
            credit, tier = super()._attribute_cleanmax(
                ppl, clean_mask, dist_unrel, moved, rem_cap, strict=strict
            )
            if (not strict) and self._ms_heating_regime and tier != 1:
                return np.zeros(self.nz, dtype=int), 0
            return credit, tier

        def _resolve_pending(self, q_now, dist_now, mode_now):
            pend = self._ms_pending
            self._ms_pending = None
            if pend is None or q_now is None or not mode_now or self.day_off or self.sense_dead:
                return
            rem_moved = pend["rem_moved"]
            if rem_moved <= 0:
                return

            sig = pend["sig"]
            dr = pend["dr"]
            q_evt = pend["q_evt"]
            q_pre = pend["q_pre"]
            q_pre2 = pend["q_pre2"]
            unrel_now = (~self.released) & (~pend["already_cred_mask"])
            if int(np.sum(unrel_now)) < 4:
                return

            raw_next = -(q_now - (q_evt + dr)) / self.PERSON_W
            clean_next = (~dist_now) & unrel_now
            if int(np.sum(clean_next)) < 4:
                return
            ppl_next = self._ahu_demean_clean(raw_next, clean_next) / sig
            mad_next = 1.4826 * float(np.median(np.abs(ppl_next[clean_next])))
            if mad_next > 0.22:
                return

            ppl_evt = pend["ppl_evt"]
            mad_evt = pend["mad_evt"]
            ppl_pers = ppl_evt + ppl_next
            ppl_step = ppl_evt - ppl_next

            has_pre = (q_pre2 is not None and pend["chg_pre"] == 0)
            if has_pre:
                raw_pre = -(q_pre - (q_pre2 + dr)) / self.PERSON_W
                clean_pre = (~pend["dist_pre"]) & unrel_now
                if int(np.sum(clean_pre)) >= 4:
                    ppl_pre = self._ahu_demean_clean(raw_pre, clean_pre) / sig
                else:
                    has_pre = False

            hard_edge_now = self._ms_run_edge | self._ms_coil_edge
            h_evt = pend.get("h_evt")
            c_evt = pend.get("coil_evt")
            if (
                h_evt is not None
                and c_evt is not None
                and self.cd_h_prev1 is not None
                and self.cd_coil_prev1 is not None
            ):
                d1_h_ok = np.abs(self.cd_h_prev1 - h_evt) <= self.HVAC_D2_LIMIT
                d1_c_ok = np.abs(self.cd_coil_prev1 - c_evt) <= self.COIL_D2_LIMIT
                clean_next_z = (~dist_now) | ((~hard_edge_now) & d1_h_ok & d1_c_ok)
            else:
                clean_next_z = ~dist_now

            hard_edge_evt = pend["hard_edge_evt"]
            if self.CLEAN_HEAT_PENDING and self._ms_heating_regime:
                hard_edge_evt = hard_edge_evt | pend["dist_evt"]

            capacity = self._capacity()
            rem_cap = np.maximum(0, capacity - self.departures)
            elig = unrel_now & (rem_cap > 0) & (~hard_edge_evt) & clean_next_z

            cand = np.zeros(self.nz, dtype=int)
            n_ambig = 0

            for z in range(self.nz):
                if not unrel_now[z] or rem_cap[z] <= 0:
                    continue
                ve = float(ppl_evt[z])
                vn = float(ppl_next[z])
                vp = float(ppl_pers[z])
                vs = float(ppl_step[z])

                pre_ok = True
                if has_pre and (not pend["dist_pre"][z]):
                    if (ve - float(ppl_pre[z])) < 0.58:
                        pre_ok = False

                is_ramp_ghost = (
                    (vn > self.VN_MAX and (vs < 0.62 or vn > 0.25 * max(ve, 0.0)))
                    or (not pre_ok and ve > 0.38)
                )
                is_impulse = (vp < 0.45)

                if elig[z]:
                    if (
                        0.70 <= ve <= 1.35
                        and ve > max(0.70, 7.0 * mad_evt)
                        and 0.65 <= vp <= 1.45
                        and vs >= 0.68
                        and (self.VN_MIN <= vn <= self.VN_MAX)
                        and pre_ok
                    ):
                        cand[z] = 1
                    elif (
                        ve > 1.35
                        and ve > 7.0 * mad_evt
                        and (self.VN_MIN <= vn <= self.VN_MAX)
                        and 2 <= int(round(ve)) <= int(rem_cap[z])
                        and abs(ve - round(ve)) <= 0.30
                        and abs(vp - round(ve)) <= 0.35
                        and vs >= (round(ve) - 0.32)
                        and (not has_pre or pend["dist_pre"][z] or (ve - float(ppl_pre[z])) >= (round(ve) - 0.42))
                    ):
                        cand[z] = int(round(ve))
                    elif (
                        (not is_ramp_ghost)
                        and (not is_impulse)
                        and (ve > max(0.42, 5.0 * mad_evt))
                        and (vs > 0.40)
                    ):
                        eff_v = (ve - 2.0 * vn) if vn > self.VN_MAX else ve
                        n_ambig += max(1, min(int(rem_cap[z]), int(math.ceil(max(0.5, eff_v) - 0.35))))
                else:
                    if (not is_ramp_ghost) and (not is_impulse) and (ve > 0.50) and (vp > 0.45):
                        n_ambig += 1

            s_cand = int(cand.sum())
            if s_cand > 0 and (s_cand + n_ambig <= rem_moved) and np.all(self.departures + cand <= capacity):
                self._last_credit_tier = self.MS_TIER
                self.departures += cand
                self.stats["departures_credited"] += s_cand
                self._ms_stats_cred += s_cand
                newly = (self.departures >= capacity) & (~self.released)
                self.released |= (self.departures >= capacity)
                if np.any(newly) and self.MS_TIER == 1:
                    self.cd_rel_highconf |= newly
                if hasattr(self, "fused_leaves"):
                    self.fused_leaves = np.maximum(self.fused_leaves, self.departures)

        def _sense(self, obs):
            outs = [
                self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                for c in self.outside_col
                if c is not None
            ]
            min_out = float(min(outs)) if outs else 290.0
            self._ms_min_out = min_out
            coil_now = self.cd_coil_prev1
            self._ms_heating_regime = bool(
                (coil_now is not None and np.any(coil_now > 1.0)) or (min_out < self.comfort[0])
            )

            q_cur_now = self.cd_q_cur.copy() if self.cd_q_cur is not None else None
            q_prev_now = self.cd_q_prev.copy() if self.cd_q_prev is not None else None
            dist_now = self.cd_disturbed.copy() if self.cd_disturbed is not None else np.ones(self.nz, dtype=bool)
            mode_now = bool(self.cd_mode_cur)
            hard_edge_now = self._ms_run_edge | self._ms_coil_edge
            dr_before = np.where(self.cd_has_drift, self.cd_drift, 0.0)
            c1_before, c2_before = self.count_1, self.count_2
            chg_now = int(round(c1_before - c2_before)) if (c1_before is not None and c2_before is not None) else 0

            cnt_obs = float(obs[self.count_col]) if self.count_col is not None else 1.0
            if np.isfinite(cnt_obs) and round(cnt_obs) == 0 and c1_before == 0.0:
                self._ms_pending = None
            elif self._ms_pending is not None:
                self._resolve_pending(q_cur_now, dist_now, mode_now)

            dep_after_pend = self.departures.copy()
            rel_after_pend = self.released.copy()
            super()._sense(obs)

            if (
                chg_now < 0
                and mode_now
                and not self.day_off
                and not self.sense_dead
                and q_cur_now is not None
                and q_prev_now is not None
                and len(self.samples) >= self.OCC_MIN_SAMPLES
            ):
                moved = -chg_now
                cred_now = np.maximum(0, self.departures - dep_after_pend)
                rem_moved = moved - int(cred_now.sum())
                if rem_moved > 0:
                    unrel = ~rel_after_pend
                    clean_mask = (~dist_now) & unrel
                    if int(np.sum(clean_mask)) >= 4:
                        sig = float(np.median(self.samples))
                        raw = -(q_cur_now - (q_prev_now + dr_before)) / self.PERSON_W
                        ppl_evt = self._ahu_demean_clean(raw, clean_mask) / sig
                        mad_evt = 1.4826 * float(np.median(np.abs(ppl_evt[clean_mask])))
                        if mad_evt <= 0.22:
                            self._ms_pending = {
                                "rem_moved": rem_moved,
                                "already_cred_mask": cred_now > 0,
                                "q_pre": q_prev_now,
                                "q_pre2": self._ms_q_prev2.copy() if self._ms_q_prev2 is not None else None,
                                "q_evt": q_cur_now,
                                "dr": dr_before,
                                "dist_evt": dist_now,
                                "dist_pre": (
                                    self._ms_dist_prev.copy()
                                    if self._ms_dist_prev is not None
                                    else np.ones(self.nz, dtype=bool)
                                ),
                                "hard_edge_evt": hard_edge_now,
                                "chg_pre": self._ms_chg_prev,
                                "sig": sig,
                                "ppl_evt": ppl_evt,
                                "mad_evt": mad_evt,
                            }
                            if self.cd_h_prev1 is not None:
                                self._ms_pending["h_evt"] = self.cd_h_prev1.copy()
                            if self.cd_coil_prev1 is not None:
                                self._ms_pending["coil_evt"] = self.cd_coil_prev1.copy()

            self._ms_q_prev2 = q_prev_now
            self._ms_dist_prev = dist_now
            self._ms_chg_prev = chg_now

    class SCE_GuardedMSV2Mixin(SCE_MultiStepV2Mixin):
        """Dual-observer guarded MultiStepV2 fixing both negative exceptions from task-4022:
        1. Strict OverlapGuard (self.count_1 != self.count_2) on both cooling & heating.
        2. Cross-observer RoomHeatObserver agreement (-rho_evt >= RHO_AGREE_THR) when USE_RHO_AGREE=True.
        3. 3-step rebound revocation (rho > 0.45) for MSV2-triggered releases when USE_MS_REBOUND=True.
        """

        CLEAN_HEAT_PENDING = True
        USE_RHO_AGREE = True
        RHO_AGREE_THR = 0.35
        USE_MS_REBOUND = True
        ALLOW_OVERLAP_BELOW_K = -1.0
        REBOUND_MIN_OUT_K = -1.0

        def reset(self):
            super().reset()
            self._ms_ver_left = np.zeros(self.nz, dtype=int)
            self._ms_rel_mask = np.zeros(self.nz, dtype=bool)
            self.stats["ms_revoked"] = 0

        def _resolve_pending(self, q_now, dist_now, mode_now):
            pend = self._ms_pending
            self._ms_pending = None
            if pend is None or q_now is None or not mode_now or self.day_off or self.sense_dead:
                return
            if self.count_1 != self.count_2 and getattr(self, "_ms_min_out", 290.0) >= self.ALLOW_OVERLAP_BELOW_K:
                return
            rem_moved = pend["rem_moved"]
            if rem_moved <= 0:
                return

            sig = pend["sig"]
            dr = pend["dr"]
            q_evt = pend["q_evt"]
            q_pre = pend["q_pre"]
            q_pre2 = pend["q_pre2"]
            unrel_now = (~self.released) & (~pend["already_cred_mask"])
            if int(np.sum(unrel_now)) < 4:
                return

            raw_next = -(q_now - (q_evt + dr)) / self.PERSON_W
            clean_next = (~dist_now) & unrel_now
            if int(np.sum(clean_next)) < 4:
                return
            ppl_next = self._ahu_demean_clean(raw_next, clean_next) / sig
            mad_next = 1.4826 * float(np.median(np.abs(ppl_next[clean_next])))
            if mad_next > 0.22:
                return

            ppl_evt = pend["ppl_evt"]
            mad_evt = pend["mad_evt"]
            ppl_pers = ppl_evt + ppl_next
            ppl_step = ppl_evt - ppl_next

            has_pre = (q_pre2 is not None and pend["chg_pre"] == 0)
            if has_pre:
                raw_pre = -(q_pre - (q_pre2 + dr)) / self.PERSON_W
                clean_pre = (~pend["dist_pre"]) & unrel_now
                if int(np.sum(clean_pre)) >= 4:
                    ppl_pre = self._ahu_demean_clean(raw_pre, clean_pre) / sig
                else:
                    has_pre = False

            hard_edge_now = self._ms_run_edge | self._ms_coil_edge
            h_evt = pend.get("h_evt")
            c_evt = pend.get("coil_evt")
            if (
                h_evt is not None
                and c_evt is not None
                and self.cd_h_prev1 is not None
                and self.cd_coil_prev1 is not None
            ):
                d1_h_ok = np.abs(self.cd_h_prev1 - h_evt) <= self.HVAC_D2_LIMIT
                d1_c_ok = np.abs(self.cd_coil_prev1 - c_evt) <= self.COIL_D2_LIMIT
                clean_next_z = (~dist_now) | ((~hard_edge_now) & d1_h_ok & d1_c_ok)
            else:
                clean_next_z = ~dist_now

            hard_edge_evt = pend["hard_edge_evt"]
            if self.CLEAN_HEAT_PENDING and self._ms_heating_regime:
                hard_edge_evt = hard_edge_evt | pend["dist_evt"]

            capacity = self._capacity()
            rem_cap = np.maximum(0, capacity - self.departures)
            elig = unrel_now & (rem_cap > 0) & (~hard_edge_evt) & clean_next_z
            rho_evt = pend.get("rho_evt") if self.USE_RHO_AGREE else None

            cand = np.zeros(self.nz, dtype=int)
            n_ambig = 0

            for z in range(self.nz):
                if not unrel_now[z] or rem_cap[z] <= 0:
                    continue
                ve = float(ppl_evt[z])
                vn = float(ppl_next[z])
                vp = float(ppl_pers[z])
                vs = float(ppl_step[z])

                pre_ok = True
                if has_pre and (not pend["dist_pre"][z]):
                    if (ve - float(ppl_pre[z])) < 0.58:
                        pre_ok = False

                is_ramp_ghost = (
                    (vn > self.VN_MAX and (vs < 0.62 or vn > 0.25 * max(ve, 0.0)))
                    or (not pre_ok and ve > 0.38)
                )
                is_impulse = (vp < 0.45)

                if elig[z]:
                    proposed = 0
                    if (
                        0.70 <= ve <= 1.35
                        and ve > max(0.70, 7.0 * mad_evt)
                        and 0.65 <= vp <= 1.45
                        and vs >= 0.68
                        and (self.VN_MIN <= vn <= self.VN_MAX)
                        and pre_ok
                    ):
                        proposed = 1
                    elif (
                        ve > 1.35
                        and ve > 7.0 * mad_evt
                        and (self.VN_MIN <= vn <= self.VN_MAX)
                        and 2 <= int(round(ve)) <= int(rem_cap[z])
                        and abs(ve - round(ve)) <= 0.30
                        and abs(vp - round(ve)) <= 0.35
                        and vs >= (round(ve) - 0.32)
                        and (not has_pre or pend["dist_pre"][z] or (ve - float(ppl_pre[z])) >= (round(ve) - 0.42))
                    ):
                        proposed = int(round(ve))

                    if proposed > 0:
                        if rho_evt is not None and (-float(rho_evt[z]) < self.RHO_AGREE_THR):
                            if ve > 0.50 and vp > 0.45:
                                n_ambig += 1
                        else:
                            cand[z] = proposed
                    elif (
                        (not is_ramp_ghost)
                        and (not is_impulse)
                        and (ve > max(0.42, 5.0 * mad_evt))
                        and (vs > 0.40)
                    ):
                        eff_v = (ve - 2.0 * vn) if vn > self.VN_MAX else ve
                        n_ambig += max(1, min(int(rem_cap[z]), int(math.ceil(max(0.5, eff_v) - 0.35))))
                else:
                    if (not is_ramp_ghost) and (not is_impulse) and (ve > 0.50) and (vp > 0.45):
                        n_ambig += 1

            s_cand = int(cand.sum())
            if s_cand > 0 and (s_cand + n_ambig <= rem_moved) and np.all(self.departures + cand <= capacity):
                self._last_credit_tier = self.MS_TIER
                self.departures += cand
                self.stats["departures_credited"] += s_cand
                self._ms_stats_cred += s_cand
                newly = (self.departures >= capacity) & (~self.released)
                self.released |= (self.departures >= capacity)
                if np.any(newly) and self.MS_TIER == 1:
                    self.cd_rel_highconf |= newly
                if hasattr(self, "fused_leaves"):
                    self.fused_leaves = np.maximum(self.fused_leaves, self.departures)
                if self.USE_MS_REBOUND and np.any(newly):
                    self._ms_rel_mask |= newly
                    self._ms_ver_left[newly] = 3

        def _sense(self, obs):
            prev_c1 = self.count_1
            super()._sense(obs)
            if (
                self.sense_dead
                or self.count_1 is None
                or (int(round(self.count_1)) == 0 and (prev_c1 is None or int(round(prev_c1)) == 0))
            ):
                self._ms_ver_left.fill(0)
                self._ms_rel_mask.fill(False)
                self._ms_pending = None
                return

            if self._ms_pending is not None and "rho_evt" not in self._ms_pending:
                last_rho = getattr(self, "_az_last_rho", None)
                self._ms_pending["rho_evt"] = (
                    last_rho.copy()
                    if (last_rho is not None and np.all(np.isfinite(last_rho)))
                    else None
                )

            if (
                self.USE_MS_REBOUND
                and getattr(self, "_ms_min_out", 290.0) >= self.REBOUND_MIN_OUT_K
                and np.any(self._ms_ver_left > 0)
            ):
                pend_v = self._ms_ver_left > 0
                last_rho = getattr(self, "_az_last_rho", None)
                if last_rho is not None and np.all(np.isfinite(last_rho)):
                    rebound = pend_v & (last_rho > 0.45)
                else:
                    rebound = np.zeros(self.nz, dtype=bool)
                if np.any(rebound):
                    self.released[rebound] = False
                    self.cd_rel_highconf[rebound] = False
                    self.departures[rebound] = np.maximum(0, self.departures[rebound] - 1)
                    if hasattr(self, "fused_leaves"):
                        self.fused_leaves[rebound] = np.minimum(self.fused_leaves[rebound], self.departures[rebound])
                    self._ms_rel_mask[rebound] = False
                    self._ms_ver_left[rebound] = 0
                    self.stats["ms_revoked"] += int(rebound.sum())
                self._ms_ver_left[pend_v & (~rebound)] -= 1

    class SCE_CleanReboundMSV2Mixin(SCE_GuardedMSV2Mixin):
        """Extend GuardedMSV2Mixin with:
        1. HEATING_ONLY_MSV2 flag (disable MSV2 in pure cooling regimes where Day-13 partial FPs happen).
        2. Arm 3-step rebound verification on ANY MSV2 departure credit (partial 0->1 as well as full release).
        """

        HEATING_ONLY_MSV2 = False

        def _resolve_pending(self, q_now, dist_now, mode_now):
            if self.HEATING_ONLY_MSV2 and not self._ms_heating_regime:
                self._ms_pending = None
                return
            dep_before = self.departures.copy()
            super()._resolve_pending(q_now, dist_now, mode_now)
            credited = self.departures > dep_before
            if self.USE_MS_REBOUND and np.any(credited):
                self._ms_ver_left[credited] = 3

    class SCE_ArrCapS0_MSV2(SCE_MultiStepV2Mixin, SCE_ArrivalCap_DualZero_S0):
        CLEAN_HEAT_PENDING = False

    class SCE_ArrCapS0_MSV2_Clean(SCE_MultiStepV2Mixin, SCE_ArrivalCap_DualZero_S0):
        CLEAN_HEAT_PENDING = True

    class SCE_ArrCapS0_GuardedMSV2(SCE_GuardedMSV2Mixin, SCE_ArrivalCap_DualZero_S0):
        USE_RHO_AGREE = False
        USE_MS_REBOUND = True

    class SCE_ArrCapS0_DualMSV2(SCE_GuardedMSV2Mixin, SCE_ArrivalCap_DualZero_S0):
        USE_RHO_AGREE = True
        USE_MS_REBOUND = True

    class SCE_ArrCapS0_HeatMSV2(SCE_CleanReboundMSV2Mixin, SCE_ArrivalCap_DualZero_S0):
        HEATING_ONLY_MSV2 = True
        USE_RHO_AGREE = False
        USE_MS_REBOUND = True

    class SCE_ColdOverlapMSV2Mixin(SCE_CleanReboundMSV2Mixin):
        """Climate-regime-aware guarded MultiStepV2:
        - Disables MSV2 in pure cooling (min_out >= MSV2_MAX_OUT_K = 15 C), preserving zero-FP ArrivalCapS0.
        - Blocks overlapping-step MSV2 in mild shoulder (5 C <= min_out < 15 C) to cure Denver 973000.
        - Allows overlapping-step MSV2 in cold winter (min_out < 5 C) + 3-step all-credit rebound
          to preserve heavy-winter gains (973300 -1.04%, fairbanks_1/8)."""

        MSV2_MAX_OUT_K = 288.15
        ALLOW_OVERLAP_BELOW_K = 278.15

        def _resolve_pending(self, q_now, dist_now, mode_now):
            if getattr(self, "_ms_min_out", 290.0) >= self.MSV2_MAX_OUT_K:
                self._ms_pending = None
                return
            super()._resolve_pending(q_now, dist_now, mode_now)

    class ExtremeColdPreBoostMixin:
        """Boost boiler water setpoint to HOT_WATER_BOOST (350 K) during final 1.5 h
        of severe cold (<= -10 C) morning preheat when any zone is > 4 K below comfort."""

        def reset(self):
            super().reset()
            self._ec_preboost = False

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            wait = self._hours_to_start(hour, day)
            outs = [
                self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                for c in self.outside_col
                if c is not None
            ]
            min_out = float(min(outs)) if outs else 290.0
            self._ec_preboost = (
                (not now)
                and engaged
                and wait <= 1.5
                and min_out <= 263.15
                and float(np.min(estimate)) < self.comfort[0] - 4.0
            )
            return low, high, now, engaged

        def _decide(self, obs):
            action = super()._decide(obs)
            if getattr(self, "_ec_preboost", False) and self.water_slot and self.heat_clock < 24:
                action["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", self.HOT_WATER_BOOST, 310.0, 350.0
                )
            return action

    class SCE_ArrCapS0_AllRebMSV2(SCE_CleanReboundMSV2Mixin, SCE_ArrivalCap_DualZero_S0):
        HEATING_ONLY_MSV2 = False
        USE_RHO_AGREE = False
        USE_MS_REBOUND = True

    class SCE_ArrCapS0_ColdMSV2(SCE_ColdOverlapMSV2Mixin, SCE_ArrivalCap_DualZero_S0):
        MSV2_MAX_OUT_K = 288.15
        ALLOW_OVERLAP_BELOW_K = 278.15
        USE_RHO_AGREE = False
        USE_MS_REBOUND = True

    class SCE_ArrCapS0_ColdMSV2_Boost(ExtremeColdPreBoostMixin, SCE_ArrCapS0_ColdMSV2):
        pass

    class SCE_ArrCapS0_WinterMSV2(SCE_ColdOverlapMSV2Mixin, SCE_ArrivalCap_DualZero_S0):
        MSV2_MAX_OUT_K = 288.15
        ALLOW_OVERLAP_BELOW_K = 278.15
        REBOUND_MIN_OUT_K = 278.15
        USE_RHO_AGREE = False
        USE_MS_REBOUND = True

    class SCE_BurstBoth(BurstBridgeOccMixin, SCE_ArrivalCap_DualZero_S0):
        ENABLE_BURST_DEP = True
        ENABLE_BURST_ARR = True

    class SCE_ArrivalCap_DualZero(ArrivalCapDualZeroMixin, SCE):
        ALLOW_NEVER_ARRIVED = True

    class SCE_ArrivalCap_ZeroExp(ArrivalCapZeroExpMixin, SCE):
        ALLOW_NEVER_ARRIVED = True

    class SCE_ArrivalCap_ZeroExpPC(ArrivalCapZeroExpMixin, SCE):
        ALLOW_NEVER_ARRIVED = False

    class SCE_ArrivalCap_Strict(PerRoomArrivalCapMixin, SCE):
        ARR_USE_CONFIRMED = False
        ARR_COLD_K = 4.5
        ARR_WARM_K = 10.0

    class SCE_ArrivalCap_Full(PerRoomArrivalCapMixin, SCE):
        ARR_USE_CONFIRMED = True
        ARR_COLD_K = 8.0
        ARR_WARM_K = 10.0

    class SCE_UnclippedPreheat(UnclippedPreheatMixin, SCE):
        USE_LINEAR_RAMP = False

    class SCE_RampPreheat(UnclippedPreheatMixin, SCE):
        USE_LINEAR_RAMP = True

    class SCE_EmptyPosterior(EmptyBaselinePosteriorMixin, SCE):
        pass

    class SCE_EmptyPosteriorDeep(EmptyBaselinePosteriorMixin, SCE):
        POST_COLD_K = 6.0
        POST_WARM_K = 10.0

    class SCE_TOUPrecool(TOUMechanicalPrecoolMixin, SCE):
        pass

    class SCE_AdaptiveArrival(AdaptiveArrivalLeadMixin, SCE):
        pass

    class SCE_FastPreheat(FastPreheatRampMixin, SCE):
        pass

    class SCE_FastPreheatV2(FastPreheatRampMixin, SCE):
        PREHEAT_INIT_LEAD = 0.55
        PREHEAT_DECAY = 0.80
        PREHEAT_BOOST = 1.35
        PREHEAT_MIN_LEAD = 0.25

    class SCE_SameDayPlateau(SameDayPlateauMixin, SCE):
        pass

    class SCE_FastPreheat_Plateau(SameDayPlateauMixin, FastPreheatRampMixin, SCE):
        pass

    class SCE_BreakthroughAll(FastPreheatRampMixin, TOUMechanicalPrecoolMixin, EmptyBaselinePosteriorMixin, SCE):
        pass

    return {
        "StableCoolingEconomizer": SCE,
        "SCE_EmptyPosterior": SCE_EmptyPosterior,
        "SCE_EmptyPosteriorDeep": SCE_EmptyPosteriorDeep,
        "SCE_TOUPrecool": SCE_TOUPrecool,
        "SCE_AdaptiveArrival": SCE_AdaptiveArrival,
        "SCE_FastPreheat": SCE_FastPreheat,
        "SCE_FastPreheatV2": SCE_FastPreheatV2,
        "SCE_UnclippedPreheat": SCE_UnclippedPreheat,
        "SCE_RampPreheat": SCE_RampPreheat,
        "OverlapEconomizer": OE,
        "OverlapEconomizer_ArrivalCapS0": OverlapEconomizer_ArrivalCapS0,
        "OE_ArrCapS0_CleanHeat": OE_ArrCapS0_CleanHeat,
        "OE_ArrCapS0_ElecW": OE_ArrCapS0_ElecW,
        "OE_ArrCapS0_ElecW_NoClean": OE_ArrCapS0_ElecW_NoClean,
        "OE_ArrCapS0_TrueWeights": OE_ArrCapS0_TrueWeights,
        "OE_V2_HotAirflow": OE_V2_HotAirflow,
        "OE_V2_TankDrain": OE_V2_TankDrain,
        "OE_V2_UpComfort": OE_V2_UpComfort,
        "OE_V2_Full": OE_V2_Full,
        "OE_V2_DualRhoDep": OE_V2_DualRhoDep,
        "OE_V2_MSArrCap": OE_V2_MSArrCap,
        "OE_V2_MiddayNA": OE_V2_MiddayNA,
        "OE_V2_SafeDistMS": OE_V2_SafeDistMS,
        "OE_V2_OccV3": OE_V2_OccV3,
        "OE_V2_OccPlus": OE_V2_OccPlus,
        "OE_V3_ColdCorner": OE_V3_ColdCorner,
        "OE_V3_NoColdRLS": OE_V3_NoColdRLS,
        "OE_V3_ColdCombo": OE_V3_ColdCombo,
        "OE_V3_PreCool100": OE_V3_PreCool100,
        "OE_V3_PreCool075": OE_V3_PreCool075,
        "OE_V3_LateCool025": OE_V3_LateCool025,
        "OE_V3_LateCool017": OE_V3_LateCool017,
        "OE_V3_LateCool009": OE_V3_LateCool009,
        "OE_V3_AdaptHotCool": OE_V3_AdaptHotCool,
        "OE_V3_All": OE_V3_All,
        "SCE_ArrivalCap_DualZero_S0": SCE_ArrivalCap_DualZero_S0,
        "SCE_BurstDep": SCE_BurstDep,
        "SCE_BurstArr": SCE_BurstArr,
        "SCE_BurstBoth": SCE_BurstBoth,
        "SCE_ArrCapS0_MSV2": SCE_ArrCapS0_MSV2,
        "SCE_ArrCapS0_MSV2_Clean": SCE_ArrCapS0_MSV2_Clean,
        "SCE_ArrCapS0_GuardedMSV2": SCE_ArrCapS0_GuardedMSV2,
        "SCE_ArrCapS0_DualMSV2": SCE_ArrCapS0_DualMSV2,
        "SCE_ArrCapS0_HeatMSV2": SCE_ArrCapS0_HeatMSV2,
        "SCE_ArrCapS0_AllRebMSV2": SCE_ArrCapS0_AllRebMSV2,
        "SCE_ArrCapS0_ColdMSV2": SCE_ArrCapS0_ColdMSV2,
        "SCE_ArrCapS0_ColdMSV2_Boost": SCE_ArrCapS0_ColdMSV2_Boost,
        "SCE_ArrCapS0_WinterMSV2": SCE_ArrCapS0_WinterMSV2,
        "SCE_PerZonePreheat": SCE_PerZonePreheat,
        "SCE_PerZonePreheat_Fast": SCE_PerZonePreheat_Fast,
        "SCE_ArrivalCap_DualZero": SCE_ArrivalCap_DualZero,
        "SCE_ArrivalCap_ZeroExp": SCE_ArrivalCap_ZeroExp,
        "SCE_ArrivalCap_ZeroExpPC": SCE_ArrivalCap_ZeroExpPC,
        "SCE_ArrivalCap_Strict": SCE_ArrivalCap_Strict,
        "SCE_ArrivalCap_Full": SCE_ArrivalCap_Full,
        "SCE_SameDayPlateau": SCE_SameDayPlateau,
        "SCE_FastPreheat_Plateau": SCE_FastPreheat_Plateau,
        "SCE_BreakthroughAll": SCE_BreakthroughAll,
    }
