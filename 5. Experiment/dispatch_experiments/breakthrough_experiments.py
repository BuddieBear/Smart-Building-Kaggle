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

    class SCE_ArrivalCap_DualZero_S0(ArrivalCapDualZeroS0Mixin, SCE):
        ALLOW_NEVER_ARRIVED = True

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
        "SCE_ArrivalCap_DualZero_S0": SCE_ArrivalCap_DualZero_S0,
        "SCE_ArrivalCap_DualZero": SCE_ArrivalCap_DualZero,
        "SCE_ArrivalCap_ZeroExp": SCE_ArrivalCap_ZeroExp,
        "SCE_ArrivalCap_ZeroExpPC": SCE_ArrivalCap_ZeroExpPC,
        "SCE_ArrivalCap_Strict": SCE_ArrivalCap_Strict,
        "SCE_ArrivalCap_Full": SCE_ArrivalCap_Full,
        "SCE_SameDayPlateau": SCE_SameDayPlateau,
        "SCE_FastPreheat_Plateau": SCE_FastPreheat_Plateau,
        "SCE_BreakthroughAll": SCE_BreakthroughAll,
    }
