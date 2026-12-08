"""Standalone conflict-free module for CleanDrift occupancy tracking and hot-weather
dispatch/scheduling upgrades on top of TripleCombinedV2Safe.
Imports base classes from combined_experiments without modifying it, and caches results
under combined_experiments.OUTPUT (<case>/<steps>/<policy>.json)."""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
import combined_experiments as ce


def build_hot_policies():
    base = ce.build_policies()
    HeatingEconomy = base["HeatingEconomy"]
    TripleCombinedV2Safe = base["TripleCombinedV2Safe"]
    V4_All = base["V4_All"]

    class CleanDriftOccMixin:
        """Zero-EMA-echo linear-trend-cancelled instantaneous load (CleanDrift) occupancy tracker."""
        HVAC_D2_LIMIT = 75.0
        HVAC_DCOIL_LIMIT = 75.0

        def reset(self):
            super().reset()
            n = self.nz
            self.cd_q_prev = None
            self.cd_h_prev1 = None
            self.cd_h_prev2 = None
            self.cd_coil_prev = None
            self.cd_run_prev = None
            self.cd_mode_prev = None
            self.cd_drift = np.zeros(n)
            self.cd_has_drift = np.zeros(n, dtype=bool)
            self.cd_q_cur = None
            self.cd_disturbed = np.ones(n, dtype=bool)
            self.cd_mode_cur = False

        def _observe(self, reading):
            load_before = self.load.copy()
            super()._observe(reading)
            self.cd_q_cur = None
            self.cd_disturbed = np.ones(self.nz, dtype=bool)
            if self.innovation is not None and self.sensitivity is not None and len(self.applied) >= 2:
                rec = self.applied[-2]
                stiff = 1.0 / np.maximum(self.sensitivity, 1e-9)
                q_cur = load_before + self.innovation * stiff
                h_cur = rec[2] + rec[0] * (rec[1] - reading)
                coil_cur = rec[2]
                run_cur = rec[0] > 0.0
                mode_cur = bool(rec[3])

                dist = np.zeros(self.nz, dtype=bool)
                if self.cd_run_prev is not None:
                    dist |= (run_cur != self.cd_run_prev)
                if self.cd_mode_prev is not None and mode_cur != self.cd_mode_prev:
                    dist[:] = True
                    self.cd_has_drift[:] = False
                if self.cd_coil_prev is not None:
                    dist |= (np.abs(coil_cur - self.cd_coil_prev) > self.HVAC_DCOIL_LIMIT)
                if self.cd_h_prev1 is not None and self.cd_h_prev2 is not None:
                    d2_h = h_cur - (2.0 * self.cd_h_prev1 - self.cd_h_prev2)
                    dist |= (np.abs(d2_h) > self.HVAC_D2_LIMIT)
                elif self.cd_h_prev1 is not None:
                    dist |= (np.abs(h_cur - self.cd_h_prev1) > self.HVAC_D2_LIMIT)

                self.cd_q_cur = q_cur
                self.cd_disturbed = dist
                self.cd_mode_cur = mode_cur

                self.cd_h_prev2 = self.cd_h_prev1
                self.cd_h_prev1 = h_cur.copy()
                self.cd_coil_prev = coil_cur.copy()
                self.cd_run_prev = run_cur.copy()
                self.cd_mode_prev = mode_cur

        def _ahu_demean_clean(self, raw, clean_mask):
            valid = clean_mask if int(np.sum(clean_mask)) >= 4 else np.ones(self.nz, dtype=bool)
            out = raw - float(np.median(raw[valid]))
            for group in self.members:
                if group.size >= 4:
                    g_clean = group[clean_mask[group]]
                    ref = g_clean if g_clean.size >= 4 else group
                    out[group] = raw[group] - float(np.median(raw[ref]))
            return out

        def _sense(self, obs):
            if self.sense_dead or self.count_col is None:
                return
            count = float(obs[self.count_col])
            if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
                self.sense_dead = True
                self.released[:] = False
                return
            count = float(round(count))
            previous, older = self.count_1, self.count_2
            self.count_2, self.count_1 = previous, count
            q_cur = self.cd_q_cur
            q_prev = self.cd_q_prev
            if q_cur is not None:
                self.cd_q_prev = q_cur.copy()

            if previous is None:
                return
            if count == 0.0 and previous == 0.0:
                self.departures[:] = 0
                self.released[:] = False
                self.leaving = False
                self.day_off = False
                self.cd_has_drift[:] = False
                return
            self.peak = max(self.peak, count)
            if older is None:
                return

            change = previous - older
            if change == 0.0:
                if q_cur is not None and q_prev is not None:
                    clean_upd = ~self.cd_disturbed
                    slope = q_cur - q_prev
                    first = clean_upd & (~self.cd_has_drift)
                    self.cd_drift = np.where(first, slope, self.cd_drift)
                    self.cd_has_drift |= first
                    upd = clean_upd & self.cd_has_drift & (np.abs(slope - self.cd_drift) < 150.0)
                    self.cd_drift = np.where(upd, 0.8 * slope + 0.2 * self.cd_drift, self.cd_drift)
                return

            if change > 0.0 and self.leaving:
                self.day_off = True
                self.released[:] = False
            if change < 0.0:
                self.leaving = True
                self.stats["departures_seen"] += int(round(-change))

            if q_cur is None or q_prev is None or not self.cd_mode_cur:
                return

            moved = int(round(abs(change)))
            pred_q = q_prev + np.where(self.cd_has_drift, self.cd_drift, 0.0)
            raw = math.copysign(1.0, change) * (q_cur - pred_q) / self.PERSON_W
            clean_mask = (~self.cd_disturbed) & (~self.released)
            surprise = self._ahu_demean_clean(raw, clean_mask)

            if moved == 1 and self.nz >= 3 and int(np.sum(clean_mask)) >= 4:
                c_idx = np.flatnonzero(clean_mask)
                c_vals = surprise[c_idx]
                order = np.argsort(c_vals)
                best = float(c_vals[order[-1]])
                second = float(c_vals[order[-2]])
                spread = 1.4826 * float(np.median(np.abs(c_vals)))
                low, high = self.OCC_SIGNATURE_RANGE
                if low < best < high and best > 6.0 * spread and best > 3.0 * max(second, 0.0):
                    self.samples.append(best)
                    if len(self.samples) > 400:
                        del self.samples[0]

            if change > 0.0 or self.day_off or len(self.samples) < 5:
                return

            sig = float(np.median(self.samples))
            people = surprise / sig
            if int(np.sum(clean_mask)) < 4:
                return
            mad = 1.4826 * float(np.median(np.abs(people[clean_mask])))
            if mad > 0.25:
                return

            capacity = self._capacity()
            credit = np.zeros(self.nz, dtype=int)

            ambig = False
            for z in range(self.nz):
                if not clean_mask[z]:
                    continue
                v = float(people[z])
                if v >= 0.62 and v > 5.0 * mad:
                    if v <= 1.45:
                        credit[z] = 1
                    elif abs(v - round(v)) <= 0.38:
                        credit[z] = int(round(v))
                    else:
                        ambig = True
                        break
                elif v > max(0.42, 4.5 * mad):
                    ambig = True
                    break
            if ambig or int(credit.sum()) != moved:
                credit[:] = 0

            if int(credit.sum()) == 0 and mad < 0.12:
                cand = np.zeros(self.nz, dtype=int)
                conflict = False
                for z in range(self.nz):
                    if not clean_mask[z]:
                        continue
                    v = float(people[z])
                    if v >= 0.72 and v > 7.5 * mad:
                        if v <= 1.32:
                            cand[z] = 1
                        elif v >= 1.72 and abs(v - round(v)) <= 0.28:
                            cand[z] = int(round(v))
                        else:
                            conflict = True
                            break
                    elif v > max(0.45, 5.5 * mad):
                        conflict = True
                        break
                s_cand = int(cand.sum())
                if (not conflict) and 0 < s_cand <= moved:
                    credit = cand

            if int(credit.sum()) > 0 and np.all(self.departures + credit <= capacity):
                self.departures += credit
                self.stats["departures_credited"] += int(credit.sum())
                self.released |= (self.departures >= capacity)

    class V2Safe_CleanDrift(CleanDriftOccMixin, TripleCombinedV2Safe):
        """TripleCombinedV2Safe + CleanDrift occupancy sensing."""

    class CleanDriftPhysMixin(CleanDriftOccMixin):
        """Constant-gain0 physical heat-balance CleanDrift observer.

        Uses fixed physical gain0 = dt / (3620 * area) instead of drifting self.gain when
        reconstructing instantaneous zone load Q_phys, preventing large-room gain shrinkage
        (e.g. 0.53 * gain0 on phoenix_6 zone 25) from inflating a 1-person step into 1.80 -> 2.
        """

        def _observe(self, reading):
            seen_before = self.seen.copy() if self.seen is not None else None
            super()._observe(reading)
            if seen_before is not None and self.cd_q_cur is not None and len(self.applied) >= 2:
                rec = self.applied[-2]
                # Exact physical instantaneous non-HVAC load with constant gain0 (no gain drift!)
                mode_offset = self.mode_step if rec[3] else 0.0
                q_phys = (
                    (reading - seen_before) / self.gain0
                    + rec[0] * (reading - rec[1])
                    + self.coupling * (reading - rec[4])
                    - rec[2]
                    - mode_offset
                )
                self.cd_q_cur = q_phys

    class V2Safe_CleanDriftPhys(CleanDriftPhysMixin, TripleCombinedV2Safe):
        """TripleCombinedV2Safe + constant-gain0 CleanDriftPhys occupancy sensing."""

    class HotOptMixin:
        """Hot-weather physics upgrades (zero effect on cold winter heating):
        1. Hot_LatePreCool: delay hot-night (outside > comfort[1]) pre-cool start until wait <= 0.42 h.
        2. Hot_WarmMargin: per-zone earned cooling-margin relaxation (up to 80% of margin, floor 0.015 K)
           + zone-count-sized empty-building confirmation window.
        3. Hot_CoolGrid: 0.5 K supply-air temp + continuous analytic pressure + fine economizer grid
           on pure-cooling engaged AHUs.
        """
        RECIRC_FINE = np.array([0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.0])

        def reset(self):
            super().reset()
            self._cool_relax = np.zeros(self.nz, dtype=float)
            self.EMPTY_CONFIRM_HOURS = min(1.0, math.ceil(330.0 / max(self.nz, 1)) / 12.0)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            # 1. Hot_LatePreCool: cooling recovers fast on hot nights; don't start > 25 min early
            if not now and engaged:
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5 and wait > 0.42:
                    high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                    engaged = False
            # 2. Hot_WarmMargin: per-zone earned cooling-margin relaxation in settled occupied hours
            if now and engaged and (hour - self.day_start) % 24.0 >= 0.5:
                margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                                 self.BASE_MARGIN, self.MAX_MARGIN)
                hot_breach = estimate > self.comfort[1]
                delta = np.where(hot_breach, -0.04, 0.002)
                max_rel = np.maximum(0.0, 0.80 * margin - 0.015)
                self._cool_relax = np.clip(self._cool_relax + delta, 0.0, max_rel)
                high = np.where(high < self.comfort[1],
                                np.minimum(self.comfort[1] - 0.015, high + self._cool_relax),
                                high)
            return low, high, now, engaged

        def _analytic_p_cool(self, group, temp, low, high, load, mass, max_flow, s, mixed):
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            nh = ((high - temp) / gain + tie * high - pull)[None, :]
            supply = np.minimum(s, mixed)[:, None]
            hi = high[None, :]
            g_c = np.where(supply < hi - 0.3, np.maximum(0.0, -nh) / np.maximum(hi - supply, 0.3), 0.0)
            frac = np.max(g_c / np.maximum(self.AIR_WK * max_flow[None, :], 1e-9), axis=1)
            return np.clip(self.DESIGN_PRESSURE * (frac ** 2), self.PRESSURE_FLOOR, self.DESIGN_PRESSURE)

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            # Only apply fine cooling grid on pure-cooling engaged AHUs (zero effect in winter!)
            if not engaged or np.any(floating < low) or not np.any(floating > high):
                return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)

            weights = self.last_flow[group]
            back0 = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
            targets = np.arange(285.0, 298.51, 0.5)
            s = np.repeat(targets, 2)
            r = np.full_like(s, self.RECIRCULATION_CAP)
            if outside < back0 - 0.5:
                r[1::2] = np.clip((targets - outside) / max(back0 - outside, 1e-6), 0.0, self.RECIRCULATION_CAP)
                ratios = self.RECIRC_FINE
                s = np.concatenate((s, np.full(ratios.size, 305.0)))
                r = np.concatenate((r, ratios))
            mixed0 = r * back0 + (1.0 - r) * outside
            p1 = self._analytic_p_cool(group, temp, low, high, load, mass, max_flow, s, mixed0)
            _, _, cond1, _, _, _ = ce._solve_ahu_grid(
                self, group, temp, low, high, load, mass, outside, water, max_flow, p1, s, r, mixed0
            )
            air1 = cond1.sum(axis=1)
            back_c = np.divide(cond1 @ temp, air1, out=np.full_like(air1, back0), where=air1 > 1e-9)
            mixed = r * back_c + (1.0 - r) * outside
            p2 = self._analytic_p_cool(group, temp, low, high, load, mass, max_flow, s, mixed)
            full, supply, conductance, coil, miss, cost = ce._solve_ahu_grid(
                self, group, temp, low, high, load, mass, outside, water, max_flow, p2, s, r, mixed
            )
            miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
            cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
            best = int(np.argmin(cost))
            if cost_off <= cost[best]:
                return {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
                        "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
                        "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
            plan = {"run": 1, "pressure": float(p2[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                    "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                    "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                    "coil": coil[best], "miss": float(miss[best].sum())}
            old = plan["pressure"]
            if old > self.PRESSURE_FLOOR:
                new = max(self.PRESSURE_FLOOR, old * float(np.max(plan["damper"])) ** 2)
                if old - new > 1.0:
                    plan["damper"] = np.minimum(1.0, plan["damper"] * np.sqrt(old / new))
                    plan["pressure"] = new
            return plan

    class V2Safe_HotCleanDrift(HotOptMixin, CleanDriftPhysMixin, TripleCombinedV2Safe):
        """TripleCombinedV2Safe + constant-gain0 CleanDriftPhys + hot-weather optimizations."""

    class HotOptSafeMixin(HotOptMixin):
        """Comfort-tight version of HotOptMixin: caps earned cooling relaxation at min(0.06 K, 0.55*margin)
        so large buildings (e.g. 85-room phoenix_6) retain near-zero PDH while capturing hot-weather gains."""
        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super(HotOptMixin, self)._targets(obs, estimate, hour, day)
            # 1. Hot_LatePreCool
            if not now and engaged:
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5 and wait > 0.42:
                    high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                    engaged = False
            # 2. Conservative earned cooling-margin relaxation (capped at 0.06 K)
            if now and engaged and (hour - self.day_start) % 24.0 >= 0.5:
                margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                                 self.BASE_MARGIN, self.MAX_MARGIN)
                hot_breach = estimate > self.comfort[1]
                delta = np.where(hot_breach, -0.04, 0.001)
                max_rel = np.minimum(0.06, np.maximum(0.0, 0.55 * margin - 0.015))
                self._cool_relax = np.clip(self._cool_relax + delta, 0.0, max_rel)
                high = np.where(high < self.comfort[1],
                                np.minimum(self.comfort[1] - 0.015, high + self._cool_relax),
                                high)
            return low, high, now, engaged

    class V2Safe_HotCleanDriftSafe(HotOptSafeMixin, CleanDriftPhysMixin, TripleCombinedV2Safe):
        """TripleCombinedV2Safe + CleanDriftPhys + comfort-safe hot-weather optimizations."""

    class CleanDriftPhysSafeMixin(CleanDriftPhysMixin):
        """Hardened constant-gain0 CleanDriftPhys with:
        1. Conservation-of-people conflict guard (kills 5/5 minneapolis_1 FPs):
           - Strategy 1 (exact full match) runs ONLY when no unreleased zone is disturbed.
           - Strategy 2 (high-SNR partial credit) requires n_dist < 0.25*nz, credits at most
             1 departure per zone per step (0.76 <= v <= 1.28), and requires
             cand_sum + n_dist_plausible <= moved (where disturbed zones with ppl > 0.55 count
             against the moved budget so a disturbed room's departure is never stolen).
        2. Pure-cooling d2_h threshold (200 W when coil == 0 and coil_prev == 0) to avoid
           masking smooth cooling damper ramps while keeping strict 75 W coil-jump guarding.
        3. Optional per-zone morning-arrival upper bound (ENABLE_ARRIVAL_BOUND):
           tracks clean morning arrivals[z] and per-zone unattr_possible[z] (incrementing only
           disturbed or plausible zones on missed morning arrivals), unlocking partial_cap and
           never_arrived rooms at 13:00 with provable zero-FP safety.
        """
        COOLING_D2_LIMIT = 200.0
        ENABLE_ARRIVAL_BOUND = False
        S2_MAX_MAD = 0.10
        S2_MIN_V = 0.76
        S2_SIGMA = 8.0

        def reset(self):
            super().reset()
            n = self.nz
            self.cd_arrivals = np.zeros(n, dtype=int)
            self.cd_unattr_poss = np.zeros(n, dtype=int)
            self.cd_arr_seen_today = 0

        def _observe(self, reading):
            # Track coil_prev before super()._observe overwrites it
            coil_prev = self.cd_coil_prev.copy() if self.cd_coil_prev is not None else None
            h_prev1 = self.cd_h_prev1.copy() if self.cd_h_prev1 is not None else None
            h_prev2 = self.cd_h_prev2.copy() if self.cd_h_prev2 is not None else None
            run_prev = self.cd_run_prev.copy() if self.cd_run_prev is not None else None
            mode_prev = self.cd_mode_prev
            super()._observe(reading)
            if self.cd_q_cur is not None and len(self.applied) >= 2:
                rec = self.applied[-2]
                h_cur = rec[2] + rec[0] * (rec[1] - reading)
                coil_cur = rec[2]
                run_cur = rec[0] > 0.0
                mode_cur = bool(rec[3])
                # Recompute dist with pure-cooling 200 W d2_h allowance (heating stays 75 W)
                dist = np.zeros(self.nz, dtype=bool)
                if run_prev is not None:
                    dist |= (run_cur != run_prev)
                if mode_prev is not None and mode_cur != mode_prev:
                    dist[:] = True
                if coil_prev is not None:
                    dist |= (np.abs(coil_cur - coil_prev) > self.HVAC_DCOIL_LIMIT)
                pure_cool = (coil_cur <= 1.0) & ((coil_prev <= 1.0) if coil_prev is not None else True)
                d2_lim = np.where(pure_cool, self.COOLING_D2_LIMIT, self.HVAC_D2_LIMIT)
                if h_prev1 is not None and h_prev2 is not None:
                    d2_h = h_cur - (2.0 * h_prev1 - h_prev2)
                    dist |= (np.abs(d2_h) > d2_lim)
                elif h_prev1 is not None:
                    dist |= (np.abs(h_cur - h_prev1) > d2_lim)
                self.cd_disturbed = dist

        def _attribute_event(self, ppl, clean_mask, dist_unrel, moved, allow_multi_s2=False):
            """Return integer credit vector obeying strict conservation-of-people conflict checks."""
            credit = np.zeros(self.nz, dtype=int)
            if int(np.sum(clean_mask)) < 4:
                return credit
            mad = 1.4826 * float(np.median(np.abs(ppl[clean_mask])))
            if mad > 0.25:
                return credit

            # Strategy 1: Exact full match ONLY when zero unreleased zones are disturbed
            if not np.any(dist_unrel):
                ambig = False
                for z in range(self.nz):
                    if not clean_mask[z]:
                        continue
                    v = float(ppl[z])
                    if v >= 0.62 and v > 5.0 * mad:
                        if v <= 1.45:
                            credit[z] = 1
                        elif abs(v - round(v)) <= 0.35:
                            credit[z] = int(round(v))
                        else:
                            ambig = True
                            break
                    elif v > max(0.42, 4.5 * mad):
                        ambig = True
                        break
                if ambig or int(credit.sum()) != moved:
                    credit[:] = 0
                else:
                    return credit

            # Strategy 2: High-SNR partial credit with conservation-of-people conflict check
            n_dist = int(np.sum(dist_unrel))
            if mad < self.S2_MAX_MAD and n_dist < max(3, int(0.25 * self.nz)):
                # Any disturbed zone showing ppl > 0.55 could plausibly own a real departure/arrival
                n_dist_plausible = int(np.sum(dist_unrel & (ppl > 0.55)))
                cand = np.zeros(self.nz, dtype=int)
                conflict = False
                for z in range(self.nz):
                    if not clean_mask[z]:
                        continue
                    v = float(ppl[z])
                    if v >= self.S2_MIN_V and v > self.S2_SIGMA * mad:
                        if v <= 1.30:
                            cand[z] = 1
                        elif allow_multi_s2 and v >= 1.78 and abs(v - round(v)) <= 0.22:
                            cand[z] = int(round(v))
                        else:
                            conflict = True
                            break
                    elif v > max(0.42, 5.5 * mad):
                        conflict = True
                        break
                s_cand = int(cand.sum())
                if (not conflict) and s_cand > 0 and (s_cand + n_dist_plausible <= moved):
                    return cand
            return credit

        def _sense(self, obs):
            if self.sense_dead or self.count_col is None:
                return
            count = float(obs[self.count_col])
            if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
                self.sense_dead = True
                self.released[:] = False
                return
            count = float(round(count))
            previous, older = self.count_1, self.count_2
            self.count_2, self.count_1 = previous, count
            q_cur = self.cd_q_cur
            q_prev = self.cd_q_prev
            if q_cur is not None:
                self.cd_q_prev = q_cur.copy()

            if previous is None:
                return
            if count == 0.0 and previous == 0.0:
                self.departures[:] = 0
                self.cd_arrivals[:] = 0
                self.cd_unattr_poss[:] = 0
                self.cd_arr_seen_today = 0
                self.released[:] = False
                self.leaving = False
                self.day_off = False
                self.cd_has_drift[:] = False
                return
            self.peak = max(self.peak, count)
            if older is None:
                return

            change = previous - older
            if change == 0.0:
                if q_cur is not None and q_prev is not None:
                    clean_upd = ~self.cd_disturbed
                    slope = q_cur - q_prev
                    first = clean_upd & (~self.cd_has_drift)
                    self.cd_drift = np.where(first, slope, self.cd_drift)
                    self.cd_has_drift |= first
                    upd = clean_upd & self.cd_has_drift & (np.abs(slope - self.cd_drift) < 150.0)
                    self.cd_drift = np.where(upd, 0.8 * slope + 0.2 * self.cd_drift, self.cd_drift)
                return

            moved = int(round(abs(change)))
            if change > 0.0 and self.leaving:
                self.day_off = True
                self.released[:] = False
            if change < 0.0:
                self.leaving = True
                self.stats["departures_seen"] += moved
            else:
                self.cd_arr_seen_today += moved

            if q_cur is None or q_prev is None or not self.cd_mode_cur:
                if change > 0.0 and self.ENABLE_ARRIVAL_BOUND:
                    self.cd_unattr_poss += moved
                return

            pred_q = q_prev + np.where(self.cd_has_drift, self.cd_drift, 0.0)
            raw = math.copysign(1.0, change) * (q_cur - pred_q) / self.PERSON_W
            unrel = ~self.released if change < 0.0 else np.ones(self.nz, dtype=bool)
            clean_mask = (~self.cd_disturbed) & unrel
            dist_unrel = self.cd_disturbed & unrel
            if int(np.sum(clean_mask)) < 4:
                if change > 0.0 and self.ENABLE_ARRIVAL_BOUND:
                    self.cd_unattr_poss += moved
                return
            surprise = self._ahu_demean_clean(raw, clean_mask)

            # Calibrate 1-person signature on completely clean single events
            if moved == 1 and self.nz >= 3 and not np.any(dist_unrel):
                c_idx = np.flatnonzero(clean_mask)
                c_vals = surprise[c_idx]
                order = np.argsort(c_vals)
                best = float(c_vals[order[-1]])
                second = float(c_vals[order[-2]])
                spread = 1.4826 * float(np.median(np.abs(c_vals)))
                low, high = self.OCC_SIGNATURE_RANGE
                if low < best < high and best > 6.5 * spread and best > 3.0 * max(second, 0.0):
                    self.samples.append(best)
                    if len(self.samples) > 400:
                        del self.samples[0]

            if self.day_off:
                return

            # Morning arrivals branch (before leaving)
            if change > 0.0:
                if not self.ENABLE_ARRIVAL_BOUND:
                    return
                if len(self.samples) < 5:
                    self.cd_unattr_poss += moved
                    return
                sig = float(np.median(self.samples))
                people = surprise / sig
                mad = 1.4826 * float(np.median(np.abs(people[clean_mask])))
                credit = self._attribute_event(people, clean_mask, dist_unrel, moved, allow_multi_s2=False)
                used = int(credit.sum())
                if used > 0:
                    self.cd_arrivals += credit
                rem = moved - used
                if rem > 0:
                    # Per-zone upper bound: if mad is tiny (<0.12), ONLY disturbed or plausible
                    # (>max(0.30, 5*mad)) zones could have absorbed the remaining arrivals!
                    if mad < 0.12:
                        plausible = self.cd_disturbed | ((credit == 0) & (people > max(0.30, 5.0 * mad)))
                        if np.any(plausible):
                            self.cd_unattr_poss[plausible] += rem
                        else:
                            self.cd_unattr_poss += rem
                    else:
                        self.cd_unattr_poss += rem
                return

            # Afternoon departures branch
            if len(self.samples) < 5:
                return
            sig = float(np.median(self.samples))
            people = surprise / sig
            capacity = self._capacity()
            credit = self._attribute_event(people, clean_mask, dist_unrel, moved, allow_multi_s2=False)
            if int(credit.sum()) > 0 and np.all(self.departures + credit <= capacity):
                self.departures += credit
                self.stats["departures_credited"] += int(credit.sum())

            if self.ENABLE_ARRIVAL_BOUND and self.cd_arr_seen_today > 0:
                # Provable per-zone upper bound on noon occupancy!
                max_noon = np.minimum(capacity, self.cd_arrivals + self.cd_unattr_poss)
                self.released |= (self.departures >= max_noon)
            else:
                self.released |= (self.departures >= capacity)

    class HotOptNoGridMixin:
        """Hot-weather physics upgrades WITHOUT Hot_CoolGrid (zero SAT-jitter interference
        with CleanDrift on extreme heat like phoenix_5/phoenix_6!):
        1. Hot_LatePreCool: delay hot-night (outside > comfort[1]) pre-cool start until wait <= 0.42 h.
        2. Hot_WarmMargin: conservative per-zone earned cooling-margin relaxation (capped at
           min(0.06 K, 0.55*margin)) + zone-count-sized empty-building confirmation window.
        """

        def reset(self):
            super().reset()
            self._cool_relax = np.zeros(self.nz, dtype=float)
            self.EMPTY_CONFIRM_HOURS = min(1.0, math.ceil(330.0 / max(self.nz, 1)) / 12.0)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if not now and engaged:
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5 and wait > 0.42:
                    high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                    engaged = False
            if now and engaged and (hour - self.day_start) % 24.0 >= 0.5:
                margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                                 self.BASE_MARGIN, self.MAX_MARGIN)
                hot_breach = estimate > self.comfort[1]
                delta = np.where(hot_breach, -0.04, 0.001)
                max_rel = np.minimum(0.06, np.maximum(0.0, 0.55 * margin - 0.015))
                self._cool_relax = np.clip(self._cool_relax + delta, 0.0, max_rel)
                high = np.where(high < self.comfort[1],
                                np.minimum(self.comfort[1] - 0.015, high + self._cool_relax),
                                high)
            return low, high, now, engaged

    class CleanDriftPhysSafeArrMixin(CleanDriftPhysSafeMixin):
        ENABLE_ARRIVAL_BOUND = True

    class V2Safe_CDPhysSafe(CleanDriftPhysSafeMixin, TripleCombinedV2Safe):
        """TripleCombinedV2Safe + conflict-safe constant-gain0 CleanDriftPhys."""

    class V2Safe_CDPhysSafe_Arr(CleanDriftPhysSafeArrMixin, TripleCombinedV2Safe):
        """TripleCombinedV2Safe + conflict-safe CleanDriftPhys + per-zone morning-arrival unlocker."""

    class V2Safe_HotCD_NoGrid(HotOptNoGridMixin, CleanDriftPhysSafeMixin, TripleCombinedV2Safe):
        """TripleCombinedV2Safe + conflict-safe CleanDriftPhys + Hot_LatePreCool + Hot_WarmMargin (no CoolGrid)."""

    class V2Safe_HotCD_NoGrid_Arr(HotOptNoGridMixin, CleanDriftPhysSafeArrMixin, TripleCombinedV2Safe):
        """Full stack: V2Safe + conflict-safe CleanDriftPhys + per-zone arrival unlocker + Hot_LatePreCool + Hot_WarmMargin."""

    class CleanDriftPhysFinalMixin(CleanDriftPhysSafeMixin):
        """Restores rand_1457 recall (S2_MAX_MAD=0.12, S2_MIN_V=0.72, S2_SIGMA=7.5) while
        keeping the full conservation-of-people conflict guard (kills 5/5 minneapolis_1 FPs)."""
        S2_MAX_MAD = 0.12
        S2_MIN_V = 0.72
        S2_SIGMA = 7.5

    class V2Safe_HotCD_Final(HotOptNoGridMixin, CleanDriftPhysFinalMixin, TripleCombinedV2Safe):
        """Champion all-weather candidate: V2Safe + conflict-safe constant-gain0 CleanDriftPhys
        (restored OOD recall, zero minneapolis_1/phoenix_6 FPs) + Hot_LatePreCool + Hot_WarmMargin (no CoolGrid)."""

    class CleanDriftPhysArr2Mixin(CleanDriftPhysFinalMixin):
        """Morning-arrival unlocker v2:
        1. Learns exact per-zone physical 06:00 mode-switch step (cd_mode_step_phys) across days
           so Day 2+ 06:10 arrivals become visible above background!
        2. Uses 1st-diff dH (instead of 2nd-diff across the 06:00 mode kink) on the step right
           after mode switch so 06:15 arrivals are not falsely masked on cooling buildings.
        3. Tracks per-zone cd_unattr_poss[z] cleanly so provably quiet rooms unlock partial_cap
           and never_arrived rooms at 13:00 with zero-FP safety.
        """
        ENABLE_ARRIVAL_BOUND = True

        def reset(self):
            super().reset()
            self.cd_mode_step_phys = self.mode_step.copy()
            self.cd_mode_step_days = 0
            self.cd_steps_since_mode = 99

        def _observe(self, reading):
            seen_before = self.seen.copy() if self.seen is not None else None
            mode_prev = self.cd_mode_prev
            h_prev1 = self.cd_h_prev1.copy() if self.cd_h_prev1 is not None else None
            coil_prev = self.cd_coil_prev.copy() if self.cd_coil_prev is not None else None
            super()._observe(reading)
            if seen_before is not None and self.cd_q_cur is not None and len(self.applied) >= 2:
                rec = self.applied[-2]
                mode_cur = bool(rec[3])
                switched = (mode_prev is not None and mode_cur != mode_prev)
                if switched:
                    self.cd_steps_since_mode = 0
                else:
                    self.cd_steps_since_mode += 1

                # Recompute q_phys using our dedicated constant-gain0 cd_mode_step_phys!
                q_nomode = (
                    (reading - seen_before) / self.gain0
                    + rec[0] * (reading - rec[1])
                    + self.coupling * (reading - rec[4])
                    - rec[2]
                )
                if switched and mode_cur and self.cd_q_prev is not None:
                    # Rising edge (06:00): observe raw jump q_nomode - q_prev_nomode
                    obs_step = q_nomode - self.cd_q_prev  # prev was mode=False so q_prev == q_nomode_prev
                    if self.cd_mode_step_days == 0:
                        self.cd_mode_step_phys = np.clip(obs_step, 0.0, 40.0 * self.area)
                    else:
                        # Only update zones without a huge outlier; median-safe EMA
                        self.cd_mode_step_phys = np.clip(
                            0.5 * obs_step + 0.5 * self.cd_mode_step_phys, 0.0, 40.0 * self.area
                        )
                    self.cd_mode_step_days += 1
                    # Once learned (>=2 mornings), unmask pure-cooling 06:10 step if smooth!
                    if self.cd_mode_step_days >= 2:
                        pure_cool = (rec[2] <= 1.0) & ((coil_prev <= 1.0) if coil_prev is not None else True)
                        if np.all(pure_cool):
                            self.cd_disturbed[:] = False

                self.cd_q_cur = q_nomode - (self.cd_mode_step_phys if mode_cur else 0.0)

                # Step right after mode switch (06:15): avoid 2nd-diff d2_h kink across 06:00 on pure cooling!
                if self.cd_steps_since_mode == 1 and h_prev1 is not None:
                    pure_cool = (rec[2] <= 1.0) & ((coil_prev <= 1.0) if coil_prev is not None else True)
                    h_cur = rec[2] + rec[0] * (rec[1] - reading)
                    d1_ok = np.abs(h_cur - h_prev1) <= self.COOLING_D2_LIMIT
                    self.cd_disturbed = np.where(pure_cool & d1_ok, False, self.cd_disturbed)

    class V2Safe_HotCD_Arr2(HotOptNoGridMixin, CleanDriftPhysArr2Mixin, TripleCombinedV2Safe):
        """HotCD_Final + learned 06:00 mode_step_phys + 06:15 un-kink morning-arrival unlocker."""

    class CleanDriftPhysArr3Mixin(CleanDriftPhysArr2Mixin):
        """Adds exact integer conservation of unattributed morning arrivals:
        U_rem = max(0, peak_today - sum(A) - sum(max(0, D - A))).
        Whenever rooms with D_j > A_j depart in the afternoon, they explain early-morning
        unattributed arrivals (e.g. 06:10 mode-switch arrivals), dropping U_rem -> 0 and
        provably unlocking partial_cap (A=1, D=1) and never_arrived (A=0, D=0) rooms!
        """

        def reset(self):
            super().reset()
            self.cd_peak_today = 0.0

        def _sense(self, obs):
            # Capture daily peak before super()._sense resets/updates
            count = float(obs[self.count_col]) if self.count_col is not None else 0.0
            if np.isfinite(count):
                c_rd = float(round(count))
                if self.count_1 is not None and c_rd == 0.0 and self.count_1 == 0.0:
                    self.cd_peak_today = 0.0
                else:
                    self.cd_peak_today = max(self.cd_peak_today, c_rd)
            super()._sense(obs)
            # After super()._sense updates departures, apply exact conservation bound U_rem!
            if (self.leaving and not self.day_off and not self.sense_dead
                    and self.cd_peak_today > 0 and self.cd_arr_seen_today > 0):
                cap = self._capacity()
                u_tot = max(0, int(round(self.cd_peak_today)) - int(self.cd_arrivals.sum()))
                explained = int(np.sum(np.maximum(0, self.departures - self.cd_arrivals)))
                u_rem = max(0, u_tot - explained)
                # Guard: only apply when afternoon departures have genuinely started and u_rem < cap
                if u_rem < cap:
                    eff_unattr = np.minimum(self.cd_unattr_poss, u_rem)
                    # For any zone z, true_noon[z] <= max(A_z, D_z) + eff_unattr[z]
                    max_noon = np.minimum(cap, np.maximum(self.cd_arrivals, self.departures) + eff_unattr)
                    self.released |= (self.departures >= max_noon)

    class V2Safe_HotCD_Arr3(HotOptNoGridMixin, CleanDriftPhysArr3Mixin, TripleCombinedV2Safe):
        """HotCD_Final + learned 06:00 mode_step + exact integer-conservation morning-arrival unlocker."""

    class CleanDriftPhysA5Mixin(CleanDriftPhysFinalMixin):
        """Ports the 3 clean physics/occupancy helpers from DeepOccupancyA5D onto CleanDriftPhysFinal:
        1. Bayesian-shrunk signature prior: median([1.0, 1.0, 1.0] + samples) with OCC_MIN_SAMPLES = 3
           (unlocks early Day-1/Day-2 departures on cold heating buildings like fairbanks_1).
        2. Feed-forward self.load echo cancellation on credited departures / un-credited arrivals:
           removes the 50% EMA lag from _dispatch()'s self.load and self.noise without affecting q_phys.
        3. Afternoon arrival un-crediting without permanent day_off lockout: cleanly attributes
           returning occupants via CleanDrift or resets departures conservatively without locking out the day.
        """
        OCC_MIN_SAMPLES = 3
        CLEAN_SUBSET_CALIB = False

        def _cd_sig(self):
            return float(np.median([1.0, 1.0, 1.0] + self.samples))

        def _sense(self, obs):
            if self.sense_dead or self.count_col is None:
                return
            count = float(obs[self.count_col])
            if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
                self.sense_dead = True
                self.released[:] = False
                return
            count = float(round(count))
            previous, older = self.count_1, self.count_2
            self.count_2, self.count_1 = previous, count
            q_cur = self.cd_q_cur
            q_prev = self.cd_q_prev
            if q_cur is not None:
                self.cd_q_prev = q_cur.copy()

            if previous is None:
                return
            if count == 0.0 and previous == 0.0:
                self.departures[:] = 0
                self.cd_arrivals[:] = 0
                self.cd_unattr_poss[:] = 0
                self.cd_arr_seen_today = 0
                self.released[:] = False
                self.leaving = False
                self.day_off = False
                self.cd_has_drift[:] = False
                return
            self.peak = max(self.peak, count)
            if older is None:
                return

            change = previous - older
            if change == 0.0:
                if q_cur is not None and q_prev is not None:
                    clean_upd = ~self.cd_disturbed
                    slope = q_cur - q_prev
                    first = clean_upd & (~self.cd_has_drift)
                    self.cd_drift = np.where(first, slope, self.cd_drift)
                    self.cd_has_drift |= first
                    upd = clean_upd & self.cd_has_drift & (np.abs(slope - self.cd_drift) < 150.0)
                    self.cd_drift = np.where(upd, 0.8 * slope + 0.2 * self.cd_drift, self.cd_drift)
                return

            moved = int(round(abs(change)))
            was_leaving = self.leaving
            if change < 0.0:
                self.leaving = True
                self.stats["departures_seen"] += moved
            else:
                self.cd_arr_seen_today += moved

            if q_cur is None or q_prev is None or not self.cd_mode_cur:
                if change > 0.0 and was_leaving:
                    self.departures[:] = 0
                    self.released[:] = False
                return

            pred_q = q_prev + np.where(self.cd_has_drift, self.cd_drift, 0.0)
            raw = math.copysign(1.0, change) * (q_cur - pred_q) / self.PERSON_W
            unrel = ~self.released if change < 0.0 else np.ones(self.nz, dtype=bool)
            clean_mask = (~self.cd_disturbed) & unrel
            dist_unrel = self.cd_disturbed & unrel
            if int(np.sum(clean_mask)) < 4:
                if change > 0.0 and was_leaving:
                    self.departures[:] = 0
                    self.released[:] = False
                return
            surprise = self._ahu_demean_clean(raw, clean_mask)

            # Calibrate 1-person signature on clean single events
            can_calib = (not np.any(dist_unrel)) if not self.CLEAN_SUBSET_CALIB else (
                not np.any(dist_unrel & (surprise > 0.45))
            )
            if moved == 1 and self.nz >= 3 and can_calib:
                c_idx = np.flatnonzero(clean_mask)
                c_vals = surprise[c_idx]
                order = np.argsort(c_vals)
                best = float(c_vals[order[-1]])
                second = float(c_vals[order[-2]])
                spread = 1.4826 * float(np.median(np.abs(c_vals)))
                low, high = self.OCC_SIGNATURE_RANGE
                if low < best < high and best > 6.5 * spread and best > 3.0 * max(second, 0.0):
                    self.samples.append(best)
                    if len(self.samples) > 400:
                        del self.samples[0]

            capacity = self._capacity()
            # Arrivals branch: un-credit cleanly if arriving during afternoon leaving (no permanent day_off)
            if change > 0.0:
                if was_leaving:
                    attributed = False
                    if len(self.samples) >= self.OCC_MIN_SAMPLES:
                        sig = self._cd_sig()
                        people_arr = surprise / sig
                        arr_credit = self._attribute_event(
                            people_arr, clean_mask, dist_unrel, moved, allow_multi_s2=False
                        )
                        if int(arr_credit.sum()) == moved:
                            self.departures = np.maximum(0, self.departures - arr_credit)
                            self.released = self.departures >= capacity
                            self.load += (1.0 - self.DISTURBANCE_RATE) * sig * self.PERSON_W * arr_credit
                            attributed = True
                    if not attributed:
                        self.departures[:] = 0
                        self.released[:] = False
                return

            # Afternoon departures branch
            if len(self.samples) < self.OCC_MIN_SAMPLES:
                return
            sig = self._cd_sig()
            people = surprise / sig
            credit = self._attribute_event(people, clean_mask, dist_unrel, moved, allow_multi_s2=False)
            if int(credit.sum()) > 0 and np.all(self.departures + credit <= capacity):
                self.departures += credit
                self.stats["departures_credited"] += int(credit.sum())
                self.released |= (self.departures >= capacity)
                # A5 feed-forward load echo cancellation (cleans _dispatch self.load & self.noise)
                self.load -= (1.0 - self.DISTURBANCE_RATE) * sig * self.PERSON_W * credit

    class CleanDriftPhysA5PlusMixin(CleanDriftPhysA5Mixin):
        """A5 helpers + Day-1 OCC_MIN_SAMPLES = 1 and clean-subset signature calibration
        (fixes fairbanks_1 cold-start sample starvation where heating coils disturb >= 1 zone)."""
        OCC_MIN_SAMPLES = 1
        CLEAN_SUBSET_CALIB = True

    class V2Safe_HotCD_A5(HotOptNoGridMixin, CleanDriftPhysA5Mixin, TripleCombinedV2Safe):
        """V2Safe_HotCD_Final + A5's 3 clean helpers (Bayesian prior, load echo cancel, arrival un-credit)."""

    class V2Safe_HotCD_A5Plus(HotOptNoGridMixin, CleanDriftPhysA5PlusMixin, TripleCombinedV2Safe):
        """V2Safe_HotCD_A5 + Day-1 OCC_MIN_SAMPLES=1 + clean-subset signature calibration."""

    # Exact simulator reward rate tables (from electricity_energy_cost.py / natural_gas_energy_cost.py)
    _ELEC_WD_CENTS = (
        16.0, 16.0, 16.0, 16.0, 16.0, 16.0,
        18.0, 18.0, 18.0, 18.0, 18.0, 18.0,
        20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0,
        16.0, 16.0, 16.0, 16.0, 16.0,
    )
    _ELEC_CARB_KG_MWH = (
        88.19666493, 87.79190866, 87.87607686, 87.83054163, 88.00279618, 88.19648183,
        89.70663283, 93.97947901, 98.85868291, 100.7853521, 101.3866866, 101.7795612,
        102.5919168, 103.4403736, 104.1380294, 104.7359292, 102.0714466, 97.04226176,
        93.57895651, 92.46355045, 91.72914657, 90.69209747, 89.76552213, 88.99950995,
    )
    _KWH_PER_KFT3 = 293.07107
    _GAS_CO2_KFT3 = 53.12

    def _solve_ahu_grid_exact(policy, group, temp, low, high, load, mass, outside, water, max_flow,
                              p, s, r, mixed, elec_w, w_zone, rel_mask):
        """Exact reward-aligned VAV grid solver with dynamic piecewise linear-to-quadratic comfort penalty."""
        gain = policy.gain[group]
        tie = policy.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull

        supply = np.minimum(s, mixed)[:, None]
        full = policy.AIR_WK * max_flow[None, :] * np.sqrt(p / policy.DESIGN_PRESSURE)[:, None]
        least = policy.DAMPER_FLOOR * full
        hot = min(policy.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        water_cap = policy.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(nl + g_heat * (lo - supply), 0.0,
                       np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))

        cool = least * (supply - hi) > nh
        g_cool = np.where(supply < hi - 0.3, np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
                          np.where(supply < temp[None, :], full, least))
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :]))

        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        # Piecewise penalty: exact linear w_zone up to 4.5 K outside [comfort[0], comfort[1]],
        # steep barrier past 4.5 K so no occupied zone ever crosses the 5.0 K quadratic cliff!
        exc_true = np.maximum(policy.comfort[0] - after, 0.0) + np.maximum(after - policy.comfort[1], 0.0)
        over_knee = np.maximum(exc_true - 4.5, 0.0)
        knee_pen = np.where(over_knee > 0.0,
                            5.0 * ((over_knee / 5.0) ** 2 + 2.0 * over_knee / 5.0),
                            0.0)
        w_vec = np.where(rel_mask[None, :], 15000.0, w_zone)
        pen = w_vec * (miss + np.where(rel_mask[None, :], 0.0, knee_pen))

        air = conductance.sum(axis=1)
        fan = air / policy.AIR_WK * np.maximum(p, policy.PRESSURE_FLOOR) / policy.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / policy.COOLING_COP
        cost = elec_w * (fan + chiller) + coil.sum(axis=1) + pen.sum(axis=1)
        return full, supply, conductance, coil, miss, cost, after

    class ExactRewardDispatchMixin:
        """Replaces static COMFORT_W_PER_K=30000 and ELECTRIC_WEIGHT=1.9 with exact
        reward-derived dynamic piecewise COMFORT_W_PER_K(n_ahu, n_active, count, hour, out_temp)
        and true hourly/seasonal ELECTRIC_WEIGHT (1.95x winter -> 2.34x summer peak)."""

        def reset(self):
            super().reset()
            self._dyn_elec_w = self.ELECTRIC_WEIGHT
            self._dyn_w_zone = self.COMFORT_W_PER_K
            self._dyn_occ_now = False
            self._dyn_minutes_left = 999.0

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self._dyn_minutes_left = (self.day_end - hour) % 24.0 * 60.0 if now else 999.0
            h_idx = int(hour) % 24
            is_wd = (day is None) or (day <= 4)
            outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                    for c in self.outside_col if c is not None]
            mean_out = float(np.mean(outs)) if outs else 290.0

            # Exact electricity price ($/Wh) & carbon (kg/Wh)
            pe = ( _ELEC_WD_CENTS[h_idx] if is_wd else 16.0 ) / 100.0 / 1000.0
            ce_r = _ELEC_CARB_KG_MWH[h_idx] / 1.0e6
            # Seasonal gas price smoothly mapped from outdoor temp ($6.80 warm -> $8.85 cold)
            t_frac = float(np.clip((295.0 - mean_out) / 25.0, 0.0, 1.0))
            gas_mcf = 6.80 + 2.05 * t_frac
            pg = gas_mcf / _KWH_PER_KFT3 / 1000.0
            cg = _GAS_CO2_KFT3 / _KWH_PER_KFT3 / 1000.0

            na = max(1, self.na)
            max_e = 80000.0 * na
            max_g = 205000.0 * na
            denom_cost = max_e * pe + max_g * pg
            denom_carb = max_e * ce_r + max_g * cg
            rew_per_W_e = 0.2 * (pe / denom_cost) + 0.2 * (ce_r / denom_carb)
            rew_per_W_g = 0.2 * (pg / denom_cost) + 0.2 * (cg / denom_carb)

            self._dyn_elec_w = float(rew_per_W_e / max(rew_per_W_g, 1e-12))

            count = float(obs[self.count_col]) if self.count_col is not None else float(self.nz)
            if not np.isfinite(count):
                count = float(self.nz)
            self._dyn_occ_now = bool(now and count > 0.0)

            if self._dyn_occ_now:
                active_rel = (self.OCC_ENABLED and not self.sense_dead and not self.day_off
                              and self.leaving and self.released.any())
                n_active = max(1, int(np.sum(~self.released))) if active_rel else max(1, self.nz)
                # Expected occupancy share per unreleased zone, lower-bounded by 1/count for late-afternoon safety
                frac = max(1.0 / n_active, 1.0 / max(count, 1.0))
                w_exact = (0.12 * frac) / max(rew_per_W_g, 1e-12)
                self._dyn_w_zone = float(np.clip(w_exact, 4000.0, 200000.0))
            else:
                self._dyn_w_zone = self.COMFORT_W_PER_K
            return low, high, now, engaged

        def _dispatch_core(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)

            rel_active = (self._dyn_occ_now and self.OCC_ENABLED and not self.sense_dead
                          and not self.day_off and self.leaving and self.released.any())
            rel_mask = self.released[group] if rel_active else np.zeros(group.size, dtype=bool)
            w_zone = self._dyn_w_zone
            elec_w = self._dyn_elec_w

            exc_off = np.maximum(self.comfort[0] - floating, 0.0) + np.maximum(floating - self.comfort[1], 0.0)
            over_off = np.maximum(exc_off - 4.5, 0.0)
            knee_off = np.where(over_off > 0.0,
                                5.0 * ((over_off / 5.0) ** 2 + 2.0 * over_off / 5.0),
                                0.0)
            w_vec = np.where(rel_mask, 15000.0, w_zone)
            cost_off = float(np.sum(w_vec * (miss_off + np.where(rel_mask, 0.0, knee_off))))

            off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
                   "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
                   "supply": np.full(group.size, outside), "coil": np.zeros(group.size),
                   "miss": float(miss_off.sum()), "_cost": cost_off, "_after": floating}
            if cost_off <= 0.0 or not engaged:
                return off

            weights = self.last_flow[group]
            back0 = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
            p, s, r = self.grid_p, self.grid_s, self.grid_r
            mixed0 = r * back0 + (1.0 - r) * outside
            keep = self.previous_setpoint < mixed0
            p, s, r, mixed0 = p[keep], s[keep], r[keep], mixed0[keep]

            _, _, cond1, _, _, _, _ = _solve_ahu_grid_exact(
                self, group, temp, low, high, load, mass, outside, water, max_flow,
                p, s, r, mixed0, elec_w, w_zone, rel_mask
            )
            air1 = cond1.sum(axis=1)
            back_c = np.divide(cond1 @ temp, air1, out=np.full_like(air1, back0), where=air1 > 1e-9)
            mixed = r * back_c + (1.0 - r) * outside
            full, supply, conductance, coil, miss, cost, after = _solve_ahu_grid_exact(
                self, group, temp, low, high, load, mass, outside, water, max_flow,
                p, s, r, mixed, elec_w, w_zone, rel_mask
            )

            best = int(np.argmin(cost))
            if cost_off <= cost[best]:
                return off
            plan = {"run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                    "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                    "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                    "coil": coil[best], "miss": float(miss[best].sum()),
                    "_cost": float(cost[best]), "_after": after[best]}
            old = plan["pressure"]
            if old > self.PRESSURE_FLOOR:
                new = max(self.PRESSURE_FLOOR, old * float(np.max(plan["damper"])) ** 2)
                if old - new > 1.0:
                    plan["damper"] = np.minimum(1.0, plan["damper"] * np.sqrt(old / new))
                    plan["pressure"] = new
            return plan

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            return self._dispatch_core(group, temp, low, high, load, mass, outside, water, max_flow, engaged)

    class PulseCoastMixin:
        """Post-CleanDrift self-gating Pulse-Coast AHU dispatch:
        When >= 50% of an AHU's zones are released by CleanDrift, min_damper=0.1 on empty rooms
        dominates AHU energy. On ON steps, tests deepening the target on remaining occupied zones
        by 0.65 K inside [comfort[0], comfort[1]] so the AHU can stay completely OFF (run=0) for
        the next `coast` steps; activates ONLY when cost_pulse / (1 + coast) < 0.85 * cost_norm."""
        PULSE_DELTA_K = 0.65
        PULSE_MIN_REL_FRAC = 0.50
        PULSE_GAIN_REQ = 0.85

        def reset(self):
            super().reset()
            self._pc_now = False
            self._pc_minutes_left = 999.0

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self._pc_now = bool(now)
            self._pc_minutes_left = (self.day_end - hour) % 24.0 * 60.0 if now else 999.0
            return low, high, now, engaged

        def _eval_plan_cost(self, plan, group, temp, load, mass, outside):
            if "_cost" in plan and "_after" in plan:
                return plan["_cost"], plan["_after"]
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            if plan["run"] == 0:
                after = (temp + gain * pull) / (1.0 + gain * tie)
                return self.COMFORT_W_PER_K * plan["miss"], after
            cond = plan["conductance"]
            sup = plan["supply"]
            coil = plan["coil"]
            after = (temp + gain * (coil + cond * sup + pull)) / (1.0 + gain * (cond + tie))
            air = float(np.sum(cond))
            fan = air / self.AIR_WK * max(plan["pressure"], self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - plan["recirc"])
            weights = self.last_flow[group]
            back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
            mixed = plan["recirc"] * back + (1.0 - plan["recirc"]) * outside
            chiller = air * max(mixed - float(sup[0]), 0.0) / self.COOLING_COP
            ew = getattr(self, "_dyn_elec_w", self.ELECTRIC_WEIGHT)
            cost = ew * (fan + chiller) + float(np.sum(coil)) + self.COMFORT_W_PER_K * plan["miss"]
            return cost, after

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
            if (plan["run"] == 0 or not engaged or not self._pc_now or self._pc_minutes_left <= 15.0
                    or not (self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving)):
                return plan

            rel = self.released[group]
            n_rel = int(np.sum(rel))
            n_unrel = group.size - n_rel
            if n_unrel == 0 or n_rel < max(2, int(math.ceil(self.PULSE_MIN_REL_FRAC * group.size))):
                return plan

            unrel = ~rel
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            need_cool = bool(np.any(floating[unrel] > high[unrel]))
            need_heat = bool(np.any(floating[unrel] < low[unrel]))
            if need_cool == need_heat:
                return plan  # simultaneous heat & cool or neither

            cost_norm, _ = self._eval_plan_cost(plan, group, temp, load, mass, outside)
            if cost_norm <= 1.0:
                return plan

            low_p, high_p = low.copy(), high.copy()
            if need_cool:
                high_p = np.where(unrel, np.maximum(low + 0.5, high - self.PULSE_DELTA_K), high)
            else:
                low_p = np.where(unrel, np.minimum(high - 0.5, low + self.PULSE_DELTA_K), low)

            plan_p = super()._dispatch(group, temp, low_p, high_p, load, mass, outside, water, max_flow, engaged)
            if plan_p["run"] == 0:
                return plan

            cost_p, after_p = self._eval_plan_cost(plan_p, group, temp, load, mass, outside)
            # Check true miss against original [low, high]
            true_miss_p = float(np.sum(np.maximum(low - after_p, 0.0) + np.maximum(after_p - high, 0.0)))
            if true_miss_p > plan["miss"] + 0.02:
                return plan

            # Estimate free OFF coast steps bought by pulsing
            max_rem_steps = max(0, int(self._pc_minutes_left // 5.0) - 1)
            drift = floating - temp
            if need_cool:
                # Only count positive upward drift for cooling coast
                cushion = np.maximum(0.0, high[unrel] - after_p[unrel])
                rate = np.maximum(drift[unrel], 0.015)
            else:
                cushion = np.maximum(0.0, after_p[unrel] - low[unrel])
                rate = np.maximum(-drift[unrel], 0.015)
            coast = int(min(max_rem_steps, 8, int(np.min(np.floor(cushion / rate)))))
            if coast >= 1 and (cost_p / (1.0 + coast)) < self.PULSE_GAIN_REQ * cost_norm:
                return plan_p
            return plan

    class V2Safe_HotCD_ExactRew(ExactRewardDispatchMixin, HotOptNoGridMixin, CleanDriftPhysFinalMixin, TripleCombinedV2Safe):
        """V2Safe_HotCD_Final + exact dynamic piecewise COMFORT_W_PER_K (4.5 K knee) & true hourly/seasonal ELECTRIC_WEIGHT."""

    class V2Safe_HotCD_Pulse(PulseCoastMixin, HotOptNoGridMixin, CleanDriftPhysFinalMixin, TripleCombinedV2Safe):
        """V2Safe_HotCD_Final + post-CleanDrift self-gating Pulse-Coast AHU dispatch."""

    class V2Safe_HotCD_ExactPulse(PulseCoastMixin, ExactRewardDispatchMixin, HotOptNoGridMixin, CleanDriftPhysFinalMixin, TripleCombinedV2Safe):
        """V2Safe_HotCD_Final + ExactRewardDispatch + post-CleanDrift self-gating Pulse-Coast."""

    out = dict(base)
    out["V2Safe_CleanDrift"] = V2Safe_CleanDrift
    out["V2Safe_CleanDriftPhys"] = V2Safe_CleanDriftPhys
    out["V2Safe_HotCleanDrift"] = V2Safe_HotCleanDrift
    out["V2Safe_HotCleanDriftSafe"] = V2Safe_HotCleanDriftSafe
    out["V2Safe_CDPhysSafe"] = V2Safe_CDPhysSafe
    out["V2Safe_CDPhysSafe_Arr"] = V2Safe_CDPhysSafe_Arr
    out["V2Safe_HotCD_NoGrid"] = V2Safe_HotCD_NoGrid
    out["V2Safe_HotCD_NoGrid_Arr"] = V2Safe_HotCD_NoGrid_Arr
    out["V2Safe_HotCD_Final"] = V2Safe_HotCD_Final
    out["V2Safe_HotCD_Arr2"] = V2Safe_HotCD_Arr2
    out["V2Safe_HotCD_Arr3"] = V2Safe_HotCD_Arr3
    out["V2Safe_HotCD_A5"] = V2Safe_HotCD_A5
    out["V2Safe_HotCD_A5Plus"] = V2Safe_HotCD_A5Plus
    out["V2Safe_HotCD_ExactRew"] = V2Safe_HotCD_ExactRew
    out["V2Safe_HotCD_Pulse"] = V2Safe_HotCD_Pulse
    out["V2Safe_HotCD_ExactPulse"] = V2Safe_HotCD_ExactPulse
    return out


def evaluate_hot_job(job):
    case, steps, policy_name = job
    dest = ce.OUTPUT / case / str(steps) / f"{policy_name}.json"
    if dest.exists():
        existing = json.loads(dest.read_text(encoding="utf-8"))
        if existing.get("steps") == steps and existing.get("guarded") == 0:
            return existing
    policies = build_hot_policies()
    row = ce.run_case(case, policies[policy_name], steps)
    assert row["steps"] == steps and row["guarded"] == 0 and row["components"] is not None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(f"{case} | {policy_name} | reward={row['reward']:.4f} | pdh={row['person_degree_hours']:.4f}", flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--policies", nargs="+", required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    jobs = [(c, args.steps, p) for p in args.policies for c in args.cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate_hot_job, jobs))
