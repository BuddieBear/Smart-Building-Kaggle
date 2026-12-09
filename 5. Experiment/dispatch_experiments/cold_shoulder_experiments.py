"""Standalone research module for Cold & Mild/Shoulder breakthroughs on top of V2Safe_CleanDrift (LB 0.00928):
  1. V2CD_WinterSense  : Bounded-gain CleanDrift + 2nd-diff coil masking (unlocks winter heating recall) + clean-subset calib
  2. V2CD_DeepRelease  : V2CD_WinterSense + deeper empty setback (8K cold / 7K warm) + 100 MJ boiler tank pre-cooldown
  3. V2CD_PerAHULead   : V2CD_WinterSense + independent per-AHU morning pre-heat lead + load-gated winter boiler clamp
  4. V2CD_ClosingCoast : V2CD_WinterSense + predictive RC closing coast (last 25 min) + free-economizer morning mass-charging
"""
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
import hot_cleandrift_experiments as hce


def build_cold_policies():
    hot = hce.build_hot_policies()
    TripleCombinedV2Safe = hot["TripleCombinedV2Safe"]
    V2Safe_CleanDrift = hot["V2Safe_CleanDrift"]
    V2Safe_HotCD_Final = hot["V2Safe_HotCD_Final"]

    class WinterCleanDriftMixin:
        """Bounded-gain CleanDrift specifically engineered for Cold & Shoulder climates:
        1. Bounded gain = clip(self.gain, 0.80*gain0, 1.8*gain0) in q_phys: prevents large-room
           0.53*gain0 collapse (phoenix_6/fairbanks_2) while still adapting on unseen OOD buildings!
        2. Coil 2nd-difference masking (|d2_coil| > 150 W + coil ON/OFF edge) instead of |d_coil| > 75 W:
           smooth winter reheat ramps are cancelled by cd_drift instead of masking out 85% of rooms!
        3. Keeps strict 75 W d2_h limit (no 200 W denver_5 false-release blow-up).
        4. Conservation-of-people conflict guard + unbiased clean-subset signature calibration (min 3 samples).
        """
        HVAC_D2_LIMIT = 75.0
        COIL_D2_LIMIT = 150.0
        OCC_MIN_SAMPLES = 3
        S2_MAX_MAD = 0.12
        S2_MIN_V = 0.72
        S2_SIGMA = 7.5

        def reset(self):
            super().reset()
            n = self.nz
            self.cd_q_prev = None
            self.cd_h_prev1 = None
            self.cd_h_prev2 = None
            self.cd_coil_prev1 = None
            self.cd_coil_prev2 = None
            self.cd_run_prev = None
            self.cd_mode_prev = None
            self.cd_drift = np.zeros(n)
            self.cd_has_drift = np.zeros(n, dtype=bool)
            self.cd_q_cur = None
            self.cd_disturbed = np.ones(n, dtype=bool)
            self.cd_mode_cur = False

        def _observe(self, reading):
            seen_before = self.seen.copy() if self.seen is not None else None
            super()._observe(reading)
            self.cd_q_cur = None
            self.cd_disturbed = np.ones(self.nz, dtype=bool)
            if seen_before is not None and len(self.applied) >= 2:
                rec = self.applied[-2]
                g_eff = np.clip(self.gain, 0.80 * self.gain0, 1.80 * self.gain0)
                mode_offset = self.mode_step if rec[3] else 0.0
                q_cur = (
                    (reading - seen_before) / g_eff
                    + rec[0] * (reading - rec[1])
                    + self.coupling * (reading - rec[4])
                    - rec[2]
                    - mode_offset
                )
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
                # Coil ON/OFF edge + 2nd-difference kink (allows smooth winter reheat ramps!)
                if self.cd_coil_prev1 is not None:
                    dist |= ((coil_cur > 1.0) != (self.cd_coil_prev1 > 1.0))
                    if self.cd_coil_prev2 is not None:
                        d2_c = coil_cur - (2.0 * self.cd_coil_prev1 - self.cd_coil_prev2)
                        dist |= (np.abs(d2_c) > self.COIL_D2_LIMIT)
                    else:
                        dist |= (np.abs(coil_cur - self.cd_coil_prev1) > self.COIL_D2_LIMIT)
                # Total HVAC 2nd-difference kink (strict 75 W -> no denver_5 cooling FP!)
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
                self.cd_coil_prev2 = self.cd_coil_prev1
                self.cd_coil_prev1 = coil_cur.copy()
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

        def _attribute_event(self, ppl, clean_mask, dist_unrel, moved):
            credit = np.zeros(self.nz, dtype=int)
            if int(np.sum(clean_mask)) < 4:
                return credit
            mad = 1.4826 * float(np.median(np.abs(ppl[clean_mask])))
            if mad > 0.25:
                return credit

            # Strategy 1: Exact full match when no disturbed unreleased zone looks plausible
            n_dist_plausible = int(np.sum(dist_unrel & (ppl > 0.50)))
            if n_dist_plausible == 0:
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

            # Strategy 2: High-SNR partial credit with conservation-of-people guard
            n_dist = int(np.sum(dist_unrel))
            if mad < self.S2_MAX_MAD and n_dist < max(4, int(0.35 * self.nz)):
                n_dist_p = int(np.sum(dist_unrel & (ppl > 0.55)))
                cand = np.zeros(self.nz, dtype=int)
                conflict = False
                for z in range(self.nz):
                    if not clean_mask[z]:
                        continue
                    v = float(ppl[z])
                    if v >= self.S2_MIN_V and v > self.S2_SIGMA * mad:
                        if v <= 1.30:
                            cand[z] = 1
                        else:
                            conflict = True
                            break
                    elif v > max(0.42, 5.5 * mad):
                        conflict = True
                        break
                s_cand = int(cand.sum())
                if (not conflict) and s_cand > 0 and (s_cand + n_dist_p <= moved):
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

            if q_cur is None or q_prev is None or not self.cd_mode_cur:
                return

            pred_q = q_prev + np.where(self.cd_has_drift, self.cd_drift, 0.0)
            raw = math.copysign(1.0, change) * (q_cur - pred_q) / self.PERSON_W
            unrel = ~self.released if change < 0.0 else np.ones(self.nz, dtype=bool)
            clean_mask = (~self.cd_disturbed) & unrel
            dist_unrel = self.cd_disturbed & unrel
            if int(np.sum(clean_mask)) < 4:
                return
            surprise = self._ahu_demean_clean(raw, clean_mask)

            # Unbiased clean-subset calibration (only requires no disturbed zone > 0.45)
            if moved == 1 and self.nz >= 3 and not np.any(dist_unrel & (surprise > 0.45)):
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

            if change > 0.0 or self.day_off or len(self.samples) < self.OCC_MIN_SAMPLES:
                return

            sig = float(np.median(self.samples))
            people = surprise / sig
            capacity = self._capacity()
            credit = self._attribute_event(people, clean_mask, dist_unrel, moved)
            if int(credit.sum()) > 0 and np.all(self.departures + credit <= capacity):
                self.departures += credit
                self.stats["departures_credited"] += int(credit.sum())
                self.released |= (self.departures >= capacity)

    class V2CD_WinterSense(WinterCleanDriftMixin, TripleCombinedV2Safe):
        """Plan #1: Bounded-gain CleanDrift + 2nd-diff coil masking + clean-subset calib."""

    class DeepReleaseTankMixin:
        """Plan #2: Deeper empty-room release setback (8 K cold, 7 K warm) + 100 MJ boiler tank
        pre-cooldown in the final 25 minutes before closing (18:35-19:00)."""
        OCC_RELEASE_COLD = 8.0
        OCC_RELEASE_WARM = 7.0

        def reset(self):
            super().reset()
            self._dr_mins_left = 999.0

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self._dr_mins_left = (self.day_end - hour) % 24.0 * 60.0 if now else 999.0
            return low, high, now, engaged

        def _decide(self, obs):
            action = super()._decide(obs)
            # Harvest 100 MJ stored boiler tank heat in final 25 min before closing!
            if self.water_slot and 0.0 < self._dr_mins_left <= 25.0:
                cont = action["continuous_action"]
                # Drop setpoint to idle (310 K) so burner turns off and coils draw stored tank heat
                cont[self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", self.HOT_WATER_IDLE, 310.0, 350.0
                )
            return action

    class V2CD_DeepRelease(DeepReleaseTankMixin, V2CD_WinterSense):
        """Plan #2: V2CD_WinterSense + deeper empty setback (8K/7K) + 100 MJ boiler pre-cooldown."""

    class PerAHULeadBoilerMixin:
        """Plan #3: Independent per-AHU morning pre-heat lead (prevents 1 slow corner AHU from
        waking up all other AHUs hours early) + load-gated winter boiler clamp."""

        def reset(self):
            super().reset()
            self._ahu_lead = np.ones(max(1, self.na), dtype=float)
            self._ahu_checked = False
            self._was_now_ahu = False

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            # Grade each AHU independently at morning opening (15 min after day_start)
            if now and not self._was_now_ahu:
                self._ahu_checked = False
            self._was_now_ahu = now

            if now and not self._ahu_checked and (hour - self.day_start) % 24.0 >= 0.25:
                self._ahu_checked = True
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    miss = float(np.max(np.maximum(self.comfort[0] - estimate[group],
                                                   estimate[group] - self.comfort[1])))
                    if miss > 0.25:
                        self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 1.25, 0.4, 4.0))
                    elif miss <= 0.0:
                        self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 0.94, 0.4, 4.0))

            # During morning pre-conditioning (not now and engaged), apply per-AHU lead gating!
            if not now and engaged:
                wait = self._hours_to_start(hour, day)
                comfort_low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
                comfort_high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
                idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                is_long = getattr(self, "_long", False)
                lr = getattr(self, "long_ratio", 1.0) if is_long else 1.0
                max_h = self.LONG_LEAD_MAX_HOURS if is_long else self.LEAD_MAX_HOURS
                base_h = max(0.0, self.LEAD_BASE_HOURS + (getattr(self, "_arrival_offset", 0.0) if is_long else 0.0))

                any_ahu_active = False
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    gap_a = float(np.max(np.maximum(comfort_low[group] - estimate[group],
                                                    estimate[group] - comfort_high[group])))
                    eff_scale = float(np.clip(self._ahu_lead[a] * lr, 0.4, 4.0))
                    lead_a = float(np.clip((base_h + self.LEAD_HOURS_PER_K * max(gap_a, 0.0)) * eff_scale,
                                           self.LEAD_MIN_HOURS, max_h))
                    if wait <= lead_a:
                        any_ahu_active = True
                    else:
                        # This AHU doesn't need to wake up yet -> keep its zones at idle setback!
                        low[group] = idle_low[group]
                        high[group] = idle_high[group]
                if not any_ahu_active:
                    engaged = False
            return low, high, now, engaged

    class V2CD_PerAHULead(PerAHULeadBoilerMixin, V2CD_WinterSense):
        """Plan #3: V2CD_WinterSense + independent per-AHU morning pre-heat lead."""

    class ClosingCoastMixin:
        """Plan #4: Predictive multi-step RC closing coast (last 25 min before day_end):
        forward-rolls each zone's RC model with u=0 to day_end and releases any zone whose
        free-floating trajectory stays inside [comfort[0]+0.15, comfort[1]-0.15] until closing."""

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if not (now and engaged):
                return low, high, now, engaged
            mins_left = (self.day_end - hour) % 24.0 * 60.0
            if 5.0 < mins_left <= 25.0 and self.mass is not None:
                steps_left = max(1, int(math.ceil(mins_left / 5.0)))
                # Forward-roll RC model with u=0 (HVAC OFF) for steps_left steps
                t_sim = estimate.copy()
                m_sim = self.mass + self.MASS_RATE * (estimate - self.mass)
                load = self._mode_load(True)
                g = self.gain
                tie = self.coupling
                t_min = t_sim.copy()
                t_max = t_sim.copy()
                for _ in range(steps_left):
                    pull = load + tie * m_sim
                    t_sim = (t_sim + g * pull) / (1.0 + g * tie)
                    m_sim = m_sim + self.MASS_RATE * (t_sim - m_sim)
                    t_min = np.minimum(t_min, t_sim)
                    t_max = np.maximum(t_max, t_sim)
                safe_coast = (t_min >= self.comfort[0] + 0.15) & (t_max <= self.comfort[1] - 0.15)
                if np.any(safe_coast):
                    low = np.where(safe_coast, self.comfort[0] - 2.0, low)
                    high = np.where(safe_coast, self.comfort[1] + 2.0, high)
            return low, high, now, engaged

    class V2CD_ClosingCoast(ClosingCoastMixin, V2CD_WinterSense):
        """Plan #4: V2CD_WinterSense + predictive RC closing coast (last 25 min)."""

    class TieredDeepReleaseBoilerMixin:
        """Tier-aware deep empty-room setback + 100 MJ boiler tank pre-cooldown + optional
        load-gated winter boiler reset:
        - High-confidence Strategy-1 / low-MAD releases get 8.0 K cold / 7.0 K warm setback
          (stops empty rooms from re-triggering 212 kW winter heating or Phoenix AC!).
        - Lower-confidence (S2 / arrival-bound) releases stay at 4.5 K (strictly inside the
          5.0 K linear-to-quadratic productivity knee!).
        - Final 25 min before closing (18:35-19:00): drops boiler target to 310 K to harvest
          100 MJ stored tank heat instead of losing it overnight.
        - Optional SMART_WINTER_BOILER: allows boiler water temp down to 316 K in winter when
          not saturated and pump_p < 6 bar (instead of blanketing >= 326 K whenever outside < 5 C).
        """
        DEEP_COLD_K = 8.0
        DEEP_WARM_K = 7.0
        SAFE_RELEASE_K = 4.5
        SMART_WINTER_BOILER = False

        def reset(self):
            super().reset()
            self._dr_mins_left = 999.0
            self.cd_rel_highconf = np.zeros(self.nz, dtype=bool)

        def _sense(self, obs):
            rel_before = self.released.copy()
            super()._sense(obs)
            # Clear high-conf flags on overnight reset or day_off
            if not np.any(self.released):
                self.cd_rel_highconf[:] = False
            else:
                newly = self.released & (~rel_before)
                if np.any(newly):
                    # Mark as high-confidence if attributed via Strategy 1 (or clean exact step)
                    if getattr(self, "_last_credit_tier", 1) == 1:
                        self.cd_rel_highconf |= newly

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self._dr_mins_left = (self.day_end - hour) % 24.0 * 60.0 if now else 999.0
            if (now and engaged and self.OCC_ENABLED and not self.sense_dead
                    and not self.day_off and self.leaving and self.released.any()):
                gone = self.released
                hc = gone & self.cd_rel_highconf
                lc = gone & (~self.cd_rel_highconf)
                low = np.where(hc, self.comfort[0] - self.DEEP_COLD_K,
                               np.where(lc, self.comfort[0] - self.SAFE_RELEASE_K, low))
                high = np.where(hc, self.comfort[1] + self.DEEP_WARM_K,
                                np.where(lc, self.comfort[1] + self.SAFE_RELEASE_K, high))
            return low, high, now, engaged

        def _decide(self, obs):
            action = super()._decide(obs)
            if not self.water_slot or len(self.pressure_slot) <= self.na or not self.applied:
                return action
            cont = action["continuous_action"]
            # 1. Final 25 min before closing: harvest 100 MJ stored boiler tank heat
            if 0.0 < self._dr_mins_left <= 25.0:
                cont[self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", self.HOT_WATER_IDLE, 310.0, 350.0
                )
                return action
            # 2. Optional load-gated winter boiler reset (unlocks 316-326 K when load is mild)
            if self.SMART_WINTER_BOILER and self.heat_clock < 24:
                conductance, supply, heat = self.applied[-1][:3]
                active = (heat > 1.0) & (conductance > 0.0)
                dampers = 0.5 * (cont[self.damper_slot] + 1.0) if len(self.damper_slot) else np.zeros(self.nz)
                heat_damper = float(np.max(np.where(active, dampers, 0.0))) if np.any(active) else 0.0
                pump_p = float(0.5 * (cont[self.pressure_slot[-1]] + 1.0) * 20.0)
                saturated = (heat_damper >= 0.80) or (pump_p >= 6.0) or (self._sat_mean_shortfall >= 0.15)
                if not saturated:
                    target = float(np.clip(self._phys_water_target, 316.0, 350.0))
                    cont[self.water_slot[0]] = self._encode(
                        "supply_water_temperature_setpoint", target, 310.0, 350.0
                    )
            return action

    class PerZoneLeadMixin:
        """Zone-level independent morning pre-heat/pre-cool lead (+ Hot_LatePreCool):
        - Each individual zone z tracks its own lead multiplier _zone_lead[z] and computes
          its own required pre-conditioning lead time from its own gap_z.
        - Warm interior zones stay at idle setback (valve = 0, 0 W reheat) until their own
          wait <= lead_z, while cold corner rooms wake up early with full boiler capacity!
        - An AHU stays OFF until at least one zone on that AHU needs to wake up.
        - Preserves Hot_LatePreCool (wait <= 0.42 h when outside > comfort[1] and warm).
        """
        ENABLE_HOT_LATE_PRECOOL = True

        def reset(self):
            super().reset()
            self._zone_lead = np.ones(self.nz, dtype=float)
            self._zlead_checked = False
            self._was_now_zlead = False

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and not self._was_now_zlead:
                self._zlead_checked = False
            self._was_now_zlead = now

            # Grade EACH zone independently right after opening (06:00-06:15)
            if now and not self._zlead_checked and (hour - self.day_start) % 24.0 >= 0.15:
                self._zlead_checked = True
                miss = np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])
                self._zone_lead = np.clip(
                    np.where(miss > 0.25, self._zone_lead * 1.25,
                             np.where(miss <= 0.0, self._zone_lead * 0.94, self._zone_lead)),
                    0.40, 4.0
                )

            if not now and engaged:
                wait = self._hours_to_start(hour, day)
                # Hot_LatePreCool on hot nights
                if self.ENABLE_HOT_LATE_PRECOOL:
                    outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                            for c in self.outside_col if c is not None]
                    mean_out = float(np.mean(outs)) if outs else 290.0
                    if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5 and wait > 0.42:
                        high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                        return low, high, now, False

                comfort_low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
                comfort_high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
                idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                is_long = getattr(self, "_long", False)
                lr = getattr(self, "long_ratio", 1.0) if is_long else 1.0
                max_h = self.LONG_LEAD_MAX_HOURS if is_long else self.LEAD_MAX_HOURS
                base_h = max(0.0, self.LEAD_BASE_HOURS + (getattr(self, "_arrival_offset", 0.0) if is_long else 0.0))

                gap_z = np.maximum(0.0, np.maximum(comfort_low - estimate, estimate - comfort_high))
                eff_scale = np.clip(self._zone_lead * lr, 0.40, 4.0)
                lead_z = np.clip((base_h + self.LEAD_HOURS_PER_K * gap_z) * eff_scale,
                                 self.LEAD_MIN_HOURS, max_h)
                wake = wait <= lead_z
                if not np.any(wake):
                    return idle_low, idle_high, now, False
                steps_left = max(1.0, wait * 12.0 - 3.0)
                ramp_low = np.minimum(comfort_low, np.where(
                    estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low
                ))
                ramp_high = np.maximum(comfort_high, np.where(
                    estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high
                ))
                low = np.where(wake, ramp_low, idle_low)
                high = np.where(wake, ramp_high, idle_high)
            return low, high, now, engaged

    class WinterCleanDriftArrSafeMixin(WinterCleanDriftMixin):
        """Extends WinterCleanDriftMixin with:
        1. _last_credit_tier tracking (1 = Strategy 1 exact match -> deep 8K/7K release;
           2 = Strategy 2 partial credit -> safe 4.5K release inside linear knee).
        2. Ultra-strict morning-arrival + integer-conservation partial_cap / never_arrived unlocker:
           - Learns exact per-zone 06:00 mode-switch step across days.
           - Credits morning arrivals ONLY on exact-match (S1) or ultra-high-SNR S2 (mad<0.08, v>=0.80, v>10*mad).
           - Conservatively increments cd_unattr_poss for any unattributed arrival.
           - After 13:00 (self.leaving), ONLY unlocks partial_cap/never_arrived when morning tracking
             was clean (u_tot <= max(3, int(0.15 * peak_today))), and caps those unlocks at SAFE_RELEASE_K (4.5 K)!
        """
        ENABLE_ARR_SAFE = False

        def reset(self):
            super().reset()
            n = self.nz
            self._last_credit_tier = 1
            self.cd_arrivals = np.zeros(n, dtype=int)
            self.cd_unattr_poss = np.zeros(n, dtype=int)
            self.cd_arr_seen_today = 0
            self.cd_peak_today = 0.0
            self.cd_mode_step_phys = self.mode_step.copy()
            self.cd_mode_step_days = 0
            self.cd_steps_since_mode = 99

        def _observe(self, reading):
            seen_before = self.seen.copy() if self.seen is not None else None
            mode_prev = self.cd_mode_prev
            super()._observe(reading)
            if self.ENABLE_ARR_SAFE and seen_before is not None and self.cd_q_cur is not None and len(self.applied) >= 2:
                rec = self.applied[-2]
                mode_cur = bool(rec[3])
                switched = (mode_prev is not None and mode_cur != mode_prev)
                if switched:
                    self.cd_steps_since_mode = 0
                else:
                    self.cd_steps_since_mode += 1
                g_eff = np.clip(self.gain, 0.80 * self.gain0, 1.80 * self.gain0)
                q_nomode = (
                    (reading - seen_before) / g_eff
                    + rec[0] * (reading - rec[1])
                    + self.coupling * (reading - rec[4])
                    - rec[2]
                )
                if switched and mode_cur and self.cd_q_prev is not None:
                    est_step = np.clip(q_nomode - self.cd_q_prev, 0.0, 40.0 * self.area)
                    if self.cd_mode_step_days == 0:
                        self.cd_mode_step_phys = est_step.copy()
                    else:
                        self.cd_mode_step_phys = 0.5 * est_step + 0.5 * self.cd_mode_step_phys
                    self.cd_mode_step_days += 1
                self.cd_q_cur = q_nomode - (self.cd_mode_step_phys if mode_cur else 0.0)

        def _attribute_with_tier(self, ppl, clean_mask, dist_unrel, moved, strict=False):
            credit = np.zeros(self.nz, dtype=int)
            if int(np.sum(clean_mask)) < 4:
                return credit, 0
            mad = 1.4826 * float(np.median(np.abs(ppl[clean_mask])))
            if mad > (0.15 if strict else 0.25):
                return credit, 0

            # Strategy 1: Exact full match when no disturbed unreleased zone looks plausible
            n_dist_plausible = int(np.sum(dist_unrel & (ppl > (0.45 if strict else 0.50))))
            if n_dist_plausible == 0:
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
                    return credit, 1

            # Strategy 2: High-SNR partial credit with conservation-of-people guard
            max_mad = 0.08 if strict else self.S2_MAX_MAD
            min_v = 0.80 if strict else self.S2_MIN_V
            max_v = 1.22 if strict else 1.30
            sig_m = 10.0 if strict else self.S2_SIGMA
            n_dist = int(np.sum(dist_unrel))
            if mad < max_mad and n_dist < max(4, int(0.35 * self.nz)):
                n_dist_p = int(np.sum(dist_unrel & (ppl > 0.50)))
                cand = np.zeros(self.nz, dtype=int)
                conflict = False
                for z in range(self.nz):
                    if not clean_mask[z]:
                        continue
                    v = float(ppl[z])
                    if v >= min_v and v > sig_m * mad:
                        if v <= max_v:
                            cand[z] = 1
                        else:
                            conflict = True
                            break
                    elif v > max(0.40, 5.5 * mad):
                        conflict = True
                        break
                s_cand = int(cand.sum())
                if (not conflict) and s_cand > 0 and (s_cand + n_dist_p <= moved):
                    return cand, 2
            return credit, 0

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
                self.cd_peak_today = 0.0
                self.released[:] = False
                self.leaving = False
                self.day_off = False
                self.cd_has_drift[:] = False
                return
            self.peak = max(self.peak, count)
            self.cd_peak_today = max(self.cd_peak_today, count)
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
                if change > 0.0 and self.ENABLE_ARR_SAFE:
                    self.cd_unattr_poss += moved
                return

            pred_q = q_prev + np.where(self.cd_has_drift, self.cd_drift, 0.0)
            raw = math.copysign(1.0, change) * (q_cur - pred_q) / self.PERSON_W
            unrel = ~self.released if change < 0.0 else np.ones(self.nz, dtype=bool)
            clean_mask = (~self.cd_disturbed) & unrel
            dist_unrel = self.cd_disturbed & unrel
            if int(np.sum(clean_mask)) < 4:
                if change > 0.0 and self.ENABLE_ARR_SAFE:
                    self.cd_unattr_poss += moved
                return
            surprise = self._ahu_demean_clean(raw, clean_mask)

            if moved == 1 and self.nz >= 3 and not np.any(dist_unrel & (surprise > 0.45)):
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

            # Morning arrivals branch
            if change > 0.0:
                if not self.ENABLE_ARR_SAFE:
                    return
                if len(self.samples) < self.OCC_MIN_SAMPLES:
                    self.cd_unattr_poss += moved
                    return
                sig = float(np.median(self.samples))
                people = surprise / sig
                mad = 1.4826 * float(np.median(np.abs(people[clean_mask])))
                credit, _ = self._attribute_with_tier(people, clean_mask, dist_unrel, moved, strict=True)
                used = int(credit.sum())
                if used > 0:
                    self.cd_arrivals += credit
                rem = moved - used
                if rem > 0:
                    if mad < 0.12:
                        plausible = self.cd_disturbed | ((credit == 0) & (people > max(0.25, 4.0 * mad)))
                        if np.any(plausible):
                            self.cd_unattr_poss[plausible] += rem
                        else:
                            self.cd_unattr_poss += rem
                    else:
                        self.cd_unattr_poss += rem
                return

            # Afternoon departures branch
            if len(self.samples) < self.OCC_MIN_SAMPLES:
                return
            sig = float(np.median(self.samples))
            people = surprise / sig
            capacity = self._capacity()
            credit, tier = self._attribute_with_tier(people, clean_mask, dist_unrel, moved, strict=False)
            self._last_credit_tier = tier
            if int(credit.sum()) > 0 and np.all(self.departures + credit <= capacity):
                self.departures += credit
                self.stats["departures_credited"] += int(credit.sum())
                self.released |= (self.departures >= capacity)

            # Ultra-safe integer-conservation unlocker for partial_cap & never_arrived (tier 2 -> 4.5 K cap!)
            if (self.ENABLE_ARR_SAFE and self.cd_peak_today > 0 and self.cd_arr_seen_today > 0):
                u_tot = max(0, int(round(self.cd_peak_today)) - int(self.cd_arrivals.sum()))
                # Only unlock on clean mornings where >= 85% of arrivals were strictly attributed
                if u_tot <= max(3, int(0.15 * self.cd_peak_today)):
                    explained = int(np.sum(np.maximum(0, self.departures - self.cd_arrivals)))
                    u_rem = max(0, u_tot - explained)
                    if u_rem < capacity:
                        eff_unattr = np.minimum(self.cd_unattr_poss, u_rem)
                        max_noon = np.minimum(capacity, np.maximum(self.cd_arrivals, self.departures) + eff_unattr)
                        arr_rel = (self.departures >= max_noon) & (~self.released)
                        if np.any(arr_rel):
                            self._last_credit_tier = 2  # keep at safe 4.5 K cap!
                            self.released |= arr_rel

    class TieredDeepSmartBoilerMixin(TieredDeepReleaseBoilerMixin):
        SMART_WINTER_BOILER = True

    class WinterCleanDriftArrOnMixin(WinterCleanDriftArrSafeMixin):
        ENABLE_ARR_SAFE = True

    class V2CD_ColdBase(TieredDeepReleaseBoilerMixin, PerAHULeadBoilerMixin, WinterCleanDriftArrSafeMixin, TripleCombinedV2Safe):
        """Full 30d candidate 1: WinterSense + PerAHULead + TieredDeepRelease (8K/7K S1, 4.5K S2) + 100 MJ tank cooldown."""

    class V2CD_PerZone(TieredDeepSmartBoilerMixin, PerZoneLeadMixin, WinterCleanDriftArrSafeMixin, TripleCombinedV2Safe):
        """Full 30d candidate 2: WinterSense + PerZoneLead (+Hot_LatePreCool) + TieredDeepRelease + SmartWinterBoiler."""

    class V2CD_Full(TieredDeepSmartBoilerMixin, PerZoneLeadMixin, WinterCleanDriftArrOnMixin, TripleCombinedV2Safe):
        """Full 30d candidate 3: V2CD_PerZone + ultra-safe morning-arrival conservation unlocker (4.5 K capped)."""

    class PerZoneLeadSafeMixin:
        """Hole-fixed PerZoneLead + extreme-cold (-15 C) RecoveryFloor + Hot_LatePreCool:
        - Fixes V2CD_PerZone's Regret spikes on rand_1457 (-8.00) and phoenix_5 (-0.59) by:
          (1) Raising decay floor from 0.40 -> 0.65 and slowing decay from 0.94 -> 0.96 (matching GroupPolicy),
          (2) Applying PerZoneLead ONLY on heating mornings (gap on cold side); on hot cooling mornings
              uses Hot_LatePreCool (wait <= 0.42 h when outside > comfort[1]) without over-decaying cooling lead!
          (3) Adding the -15 C RecoveryFloor safeguard: after a long setback when outside <= 258.15 K (-15 C),
              any AHU with a room > 2 K below comfort[0] preserves native GroupPolicy warm-up targets!
        """

        def reset(self):
            super().reset()
            self._zone_lead = np.ones(self.nz, dtype=float)
            self._zlead_checked = False
            self._was_now_zlead = False

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and not self._was_now_zlead:
                self._zlead_checked = False
            self._was_now_zlead = now

            if now and not self._zlead_checked and (hour - self.day_start) % 24.0 >= 0.15:
                self._zlead_checked = True
                cold_miss = self.comfort[0] - estimate
                self._zone_lead = np.clip(
                    np.where(cold_miss > 0.25, self._zone_lead * 1.25,
                             np.where(cold_miss <= 0.0, self._zone_lead * 0.96, self._zone_lead)),
                    0.65, 4.0
                )

            if not now and engaged:
                orig_low, orig_high = low.copy(), high.copy()
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                min_out = float(min(outs)) if outs else 290.0

                # 1. Hot_LatePreCool on warm/hot nights (keeps phoenix_5 / singapore crisp!)
                if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5:
                    if wait > 0.42:
                        return low, np.full(self.nz, self.comfort[1] + self.SETBACK_WARM), now, False
                    return low, high, now, engaged

                # 2. Only apply zone-level delayed pre-heat on heating mornings!
                comfort_low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
                comfort_high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
                if not np.any(estimate < comfort_low):
                    return low, high, now, engaged

                idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                is_long = getattr(self, "_long", False)
                lr = getattr(self, "long_ratio", 1.0) if is_long else 1.0
                max_h = self.LONG_LEAD_MAX_HOURS if is_long else self.LEAD_MAX_HOURS
                base_h = max(0.0, self.LEAD_BASE_HOURS + (getattr(self, "_arrival_offset", 0.0) if is_long else 0.0))

                gap_z = np.maximum(0.0, comfort_low - estimate)
                eff_scale = np.clip(self._zone_lead * lr, 0.65, 4.0)
                lead_z = np.clip((base_h + self.LEAD_HOURS_PER_K * gap_z) * eff_scale,
                                 self.LEAD_MIN_HOURS, max_h)
                wake = wait <= lead_z
                steps_left = max(1.0, wait * 12.0 - 3.0)
                ramp_low = np.minimum(comfort_low, np.where(
                    estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low
                ))
                low = np.where(wake, ramp_low, idle_low)
                high = np.where(wake, comfort_high, idle_high)

                # 3. Extreme-cold (-15 C) RecoveryFloor after long closure: restore native warm-up
                #    for any AHU holding a room > 2 K below comfort[0]!
                if is_long and min_out <= 258.15:
                    for group in self.members:
                        if group.size and float(np.min(estimate[group])) < self.comfort[0] - 2.0:
                            low[group] = orig_low[group]
                            high[group] = orig_high[group]
                            wake[group] = True

                if not np.any(wake):
                    return idle_low, idle_high, now, False
            return low, high, now, engaged

    class PumpSafeDeepReleaseMixin:
        """Hole-fixed deep release + pump-safe 100 MJ boiler tank pre-cooldown:
        - Preserves native OCC_RELEASE_WARM = 10.0 K (fixes phoenix_5 & denver_5 shrinkage bug!).
        - Deepens OCC_RELEASE_COLD to 8.0 K on Strategy-1 exact releases and 4.5 K on Strategy-2
          (safely inside the 5.0 K linear productivity knee!).
        - Pump-safe boiler pre-cooldown (18:35-19:00): drops boiler target toward 310 K ONLY when
          current pump_p < 5.0 bar (harvests free stored tank heat WITHOUT spiking pump electricity!).
        """
        DEEP_COLD_K = 8.0
        SAFE_COLD_K = 4.5
        DEEP_WARM_K = 10.0
        SAFE_WARM_K = 10.0

        def reset(self):
            super().reset()
            self._ps_mins_left = 999.0
            self.cd_rel_highconf = np.zeros(self.nz, dtype=bool)

        def _sense(self, obs):
            rel_before = self.released.copy()
            super()._sense(obs)
            if not np.any(self.released):
                self.cd_rel_highconf[:] = False
            else:
                newly = self.released & (~rel_before)
                if np.any(newly) and getattr(self, "_last_credit_tier", 1) == 1:
                    self.cd_rel_highconf |= newly

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self._ps_mins_left = (self.day_end - hour) % 24.0 * 60.0 if now else 999.0
            if (now and engaged and self.OCC_ENABLED and not self.sense_dead
                    and not self.day_off and self.leaving and self.released.any()):
                gone = self.released
                hc = gone & self.cd_rel_highconf
                lc = gone & (~self.cd_rel_highconf)
                low = np.where(hc, self.comfort[0] - self.DEEP_COLD_K,
                               np.where(lc, self.comfort[0] - self.SAFE_COLD_K, low))
                high = np.where(hc, self.comfort[1] + self.DEEP_WARM_K,
                                np.where(lc, self.comfort[1] + self.SAFE_WARM_K, high))
            return low, high, now, engaged

        def _decide(self, obs):
            action = super()._decide(obs)
            if not self.water_slot or len(self.pressure_slot) <= self.na or not self.applied:
                return action
            if 0.0 < self._ps_mins_left <= 25.0:
                cont = action["continuous_action"]
                pump_p = float(0.5 * (cont[self.pressure_slot[-1]] + 1.0) * 20.0)
                if pump_p < 5.0:
                    cont[self.water_slot[0]] = self._encode(
                        "supply_water_temperature_setpoint", self.HOT_WATER_IDLE, 310.0, 350.0
                    )
            return action

    class LearnedDepAndArrMixin:
        """Fuses two orthogonal occupancy expanders (safely bounded inside the 5.0 K linear knee):
        1. Per-room 5-feature RLS LearnedDeparture (adapted from staged_cleandrift.py): catches
           winter/shoulder departures during smooth HVAC transitions -> 3.0 K cold / 4.5 K warm release.
        2. Conservative ArrivalBounds (only requires confirmed departure > 0 & clean morning exclusion)
           -> unlocks partial_cap rooms with 3.0 K cold / 4.5 K warm release!
        """
        EXTRA_COLD_K = 3.0
        EXTRA_WARM_K = 4.5

        def reset(self):
            super().reset()
            self.thermal_coef = np.zeros((self.nz, 5))
            self.thermal_coef[:, 0] = 0.85
            self.thermal_cov = np.tile(np.eye(5)[None, :, :] * 0.1, (self.nz, 1, 1))
            self.thermal_history = []
            self.thermal_errors = np.ones(self.nz)
            self.thermal_samples = []
            self.fused_leaves = np.zeros(self.nz, dtype=int)
            self.thermal_event = None
            self.arrival_upper = np.zeros(self.nz, dtype=int)
            self.arrivals_complete = False

        def _observe(self, reading):
            old = self.seen
            super()._observe(reading)
            self.thermal_event = None
            if old is None or len(self.applied) < 2:
                return
            flow, supply, coil, mode = self.applied[-2][:4]
            air = flow * (supply - reading)
            g_eff = np.clip(self.gain, 0.80 * self.gain0, 1.80 * self.gain0)
            velocity = (reading - old) / g_eff
            h = self.thermal_history
            if len(h) == 2 and h[0][3] == h[1][3] == mode:
                v1, air1, coil1, _ = h[1]
                v2, air2, coil2, _ = h[0]
                change = ((air - air1) + (coil - coil1)) / self.PERSON_W
                previous = ((air1 - air2) + (coil1 - coil2)) / self.PERSON_W
                x = np.stack((change, (coil - coil1) / self.PERSON_W, previous,
                              (v1 - v2) / self.PERSON_W, v1 / self.PERSON_W), axis=1)
                actual = (velocity - v1) / self.PERSON_W
                error = actual - np.sum(self.thermal_coef * x, axis=1)
                self.thermal_event = x, error
            self.thermal_history = (h + [(velocity, air, coil.copy(), mode)])[-2:]

        def _sense(self, obs):
            previous, older = self.count_1, self.count_2
            prior_load = self.cd_q_prev
            original = self.departures.copy()
            super()._sense(obs)
            if self.sense_dead or self.count_1 is None:
                self.arrivals_complete = False
                return
            if self.count_1 == 0 and previous == 0:
                self.fused_leaves.fill(0)
                self.arrival_upper.fill(0)
                self.arrivals_complete = True
                return
            if older is None or previous is None:
                return
            delta = int(round(previous - older))

            # 1. Conservative ArrivalBounds on morning arrivals (delta > 0)
            if delta > 0 and self.arrivals_complete:
                possible = np.ones(self.nz, dtype=bool)
                if (prior_load is not None and self.cd_q_cur is not None and self.cd_mode_cur
                        and len(self.samples) >= self.OCC_MIN_SAMPLES):
                    clean = self.cd_has_drift & (~self.cd_disturbed)
                    if int(clean.sum()) >= 4:
                        expected = prior_load + np.where(self.cd_has_drift, self.cd_drift, 0.0)
                        raw = (self.cd_q_cur - expected) / (self.PERSON_W * float(np.median(self.samples)))
                        ch = self._ahu_demean_clean(raw, clean)
                        if float(np.median(np.abs(ch[clean]))) < 0.10:
                            plausible = float(np.maximum(0.0, np.rint(ch[clean])).sum())
                            if plausible >= delta:
                                possible &= ~(clean & (np.abs(ch) < 0.25))
                self.arrival_upper += delta * possible
                if int(self.arrival_upper.sum()) < int(round(previous)):
                    self.arrivals_complete = False

            # 2. Per-room 5-feature RLS LearnedDeparture
            if self.thermal_event is None:
                return
            x, error = self.thermal_event
            if delta == 0:
                px = np.einsum("zij,zj->zi", self.thermal_cov, x)
                denom = 0.997 + np.sum(x * px, axis=1)
                gain = px / denom[:, None]
                self.thermal_coef += gain * np.clip(error, -3.0, 3.0)[:, None]
                self.thermal_cov = (self.thermal_cov - gain[:, :, None] * px[:, None, :]) / 0.997
                peak = np.maximum(1.0, self.thermal_cov.diagonal(axis1=1, axis2=2).max(axis=1) / 4.0)
                self.thermal_cov /= peak[:, None, None]
                self.thermal_errors = 0.9 * self.thermal_errors + 0.1 * np.minimum(np.abs(error), 2.0)
                return
            if not self.cd_mode_cur or self.day_off:
                return
            trusted = (self.thermal_errors < 0.16) & (np.max(np.abs(x[:, :3]), axis=1) < 3.0)
            if int(trusted.sum()) < 4:
                return
            signal = self._ahu_demean_clean(error * np.sign(delta), trusted)
            noise = 1.4826 * float(np.median(np.abs(signal[trusted])))
            ordered = np.sort(signal[trusted])
            if abs(delta) == 1 and 0.45 < ordered[-1] < 1.30 and ordered[-1] > max(7.0 * noise, 3.0 * ordered[-2]):
                self.thermal_samples = (self.thermal_samples + [float(ordered[-1])])[-160:]
            if delta >= 0:
                return
            parent_credit = np.maximum(0, self.departures - original)
            credit = parent_credit
            if len(self.thermal_samples) >= 5 and noise < 0.12:
                people = signal / float(np.median(self.thermal_samples))
                extra = (trusted & (np.abs(people - 1.0) < 0.18) & (signal > 7.0 * noise)).astype(int)
                union = np.maximum(parent_credit, extra)
                if int(union.sum()) <= -delta:
                    credit = union
            self.fused_leaves = np.maximum(self.departures, self.fused_leaves + credit)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and engaged and self.leaving and not self.day_off and not self.sense_dead:
                cap = self._capacity()
                extra_rls = (self.fused_leaves >= cap) & (~self.released)
                extra_arr = (self.arrivals_complete & (self.departures > 0)
                             & (self.departures >= self.arrival_upper) & (~self.released))
                extra = extra_rls | extra_arr
                if np.any(extra):
                    low = np.where(extra, np.minimum(low, self.comfort[0] - self.EXTRA_COLD_K), low)
                    high = np.where(extra, np.maximum(high, self.comfort[1] + self.EXTRA_WARM_K), high)
            return low, high, now, engaged

    class V2CD_UnifiedV1(PumpSafeDeepReleaseMixin, PerZoneLeadSafeMixin, WinterCleanDriftArrSafeMixin, TripleCombinedV2Safe):
        """Hole-fixed unified Cold+All-Weather v1: WinterSense + PerZoneLeadSafe (0.65 floor, -15C RecoveryFloor,
        Hot_LatePreCool) + PumpSafeDeepRelease (8K/4.5K cold, 10K warm, pump-gated 18:35 boiler cooldown)."""

    class V2CD_UnifiedV2(LearnedDepAndArrMixin, PumpSafeDeepReleaseMixin, PerZoneLeadSafeMixin, WinterCleanDriftArrSafeMixin, TripleCombinedV2Safe):
        """Hole-fixed unified Cold+All-Weather v2: V2CD_UnifiedV1 + 5-feature RLS LearnedDeparture + ArrivalBounds (3K/4.5K)."""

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

    class BandCycleMixin:
        """Multi-Step (s, S) Deadband Band-Cycling (Charge inside [294, 297] -> AHU = OFF Coast):
        Whenever an AHU runs (run=1), min_damper=0.10 at >=200 Pa with >=30% outdoor air creates
        a large fixed per-step ventilation/fan/chiller tax on all idle, interior, and empty zones.
        When an AHU is OFF (run=0), outdoor ventilation, fan, and chiller drop to exact 0.0 W.
        On pure-cooling or pure-heating AHUs, evaluates charging active zones deeper inside the
        legal [low, high] comfort band (delta in {0.6, 1.2, 1.8, 2.3} K), forward-rolls the exact
        2-node RC model with AHU=OFF to count free coast steps K_coast, adds conservative extra
        wall-conduction loss during coast, and adopts the charge ONLY if average multi-step cost
        beats steady-state by >= 8% (requiring K_coast >= 3 in afternoon for zero-HVAC-noise CleanDrift!).
        Also fixes WinterCleanDriftMixin so consecutive OFF steps (run=0, run_prev=0) are immediately clean.
        """
        BC_DELTAS = (0.6, 1.2, 1.8, 2.3)
        BC_GAIN_REQ = 0.92
        BC_MAX_COAST = 24
        BC_AFT_MIN_COAST = 3

        def reset(self):
            super().reset()
            self._bc_now = False
            self._bc_hour = 0.0
            self._bc_mins_left = 999.0

        def _observe(self, reading):
            run_prev = self.cd_run_prev.copy() if self.cd_run_prev is not None else None
            mode_prev = self.cd_mode_prev
            super()._observe(reading)
            # If AHU was OFF on both t-1 and t (zero airflow & zero coil), there is ZERO HVAC disturbance!
            if run_prev is not None and self.cd_run_prev is not None and len(self.applied) >= 2:
                both_off = (~self.cd_run_prev) & (~run_prev)
                if np.any(both_off) and (mode_prev is not None and self.cd_mode_cur == mode_prev):
                    self.cd_disturbed = np.where(both_off, False, self.cd_disturbed)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self._bc_now = bool(now)
            self._bc_hour = float(hour)
            self._bc_mins_left = (self.day_end - hour) % 24.0 * 60.0 if now else 999.0
            return low, high, now, engaged

        def _bc_plan_cost_after(self, plan, group, temp, load, mass, outside):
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
            back = float(np.sum(cond * temp) / max(air, 1e-9)) if air > 1e-9 else float(np.mean(temp))
            mixed = plan["recirc"] * back + (1.0 - plan["recirc"]) * outside
            chiller = air * max(mixed - float(sup[0]), 0.0) / self.COOLING_COP
            ew = getattr(self, "_hour_elec_weight", self.ELECTRIC_WEIGHT)
            gw = getattr(self, "_hour_gas_weight", 1.0)
            cost = ew * (fan + chiller) + gw * float(np.sum(coil)) + self.COMFORT_W_PER_K * plan["miss"]
            return cost, after

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
            if plan["run"] == 0 or not engaged or not self._bc_now or self._bc_mins_left <= 15.0:
                return plan
            if plan["miss"] > 0.05:
                return plan

            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            need_cool = bool(np.any(floating > high))
            need_heat = bool(np.any(floating < low))
            if need_cool == need_heat:
                return plan

            cost_base, after_base = self._bc_plan_cost_after(plan, group, temp, load, mass, outside)
            if cost_base <= 1.0:
                return plan

            # Identify active (non-released) zones so we never waste energy charging empty rooms
            rel_on = (self.OCC_ENABLED and not self.sense_dead and not self.day_off
                      and self.leaving and self.released.any())
            active = (~self.released[group]) if rel_on else np.ones(group.size, dtype=bool)
            if not np.any(active):
                return plan

            max_rem_steps = max(0, int(self._bc_mins_left // 5.0) - 1)
            is_afternoon = (self._bc_hour >= 12.85) or self.leaving
            min_coast = self.BC_AFT_MIN_COAST if is_afternoon else 1
            if max_rem_steps < min_coast:
                return plan

            ew = getattr(self, "_hour_elec_weight", self.ELECTRIC_WEIGHT)
            gw = getattr(self, "_hour_gas_weight", 1.0)
            best_plan = plan
            best_avg = self.BC_GAIN_REQ * cost_base

            for delta in self.BC_DELTAS:
                low_c, high_c = low.copy(), high.copy()
                if need_cool:
                    high_c = np.where(active, np.maximum(low + 0.25, high - delta), high)
                else:
                    low_c = np.where(active, np.minimum(high - 0.25, low + delta), low)

                plan_c = super()._dispatch(group, temp, low_c, high_c, load, mass, outside, water, max_flow, engaged)
                if plan_c["run"] == 0:
                    continue
                cost_c, after_c = self._bc_plan_cost_after(plan_c, group, temp, load, mass, outside)
                # Ensure charging never creates comfort shortfall against original [low, high]
                true_miss_c = float(np.sum(np.maximum(low - after_c, 0.0) + np.maximum(after_c - high, 0.0)))
                if true_miss_c > plan["miss"] + 0.02:
                    continue

                # Forward-roll exact 2-node RC model with AHU=OFF to count guaranteed free coast steps!
                t_sim = after_c.copy()
                m_sim = mass + self.MASS_RATE * (after_c - mass)
                coast = 0
                dT_acc = np.zeros(group.size)
                lim = min(self.BC_MAX_COAST, max_rem_steps)
                for _ in range(lim):
                    t_next = (t_sim + gain * (load + tie * m_sim)) / (1.0 + gain * tie)
                    if np.any(t_next < low) or np.any(t_next > high):
                        break
                    if need_cool:
                        dT_acc += np.maximum(0.0, high - t_next)
                    else:
                        dT_acc += np.maximum(0.0, t_next - low)
                    m_sim = m_sim + self.MASS_RATE * (t_next - m_sim)
                    t_sim = t_next
                    coast += 1

                if coast < min_coast:
                    continue

                # Add conservative extra wall-conduction energy penalty over the coast horizon
                extra_wall = 0.0
                if need_cool and outside > float(np.mean(after_c)):
                    ua_ub = np.maximum(0.0, load) / np.maximum(outside - temp, 5.0)
                    # Extra heat entering walls must eventually be removed by chiller (w/ 30% OA overhead)
                    extra_wall = ew * float(np.sum(ua_ub * dT_acc)) * 1.45 / self.COOLING_COP
                elif need_heat and outside < float(np.mean(after_c)):
                    ua_ub = np.maximum(0.0, -load) / np.maximum(temp - outside, 5.0)
                    extra_wall = gw * float(np.sum(ua_ub * dT_acc)) * 1.5

                avg_cost = (cost_c + extra_wall) / (1.0 + coast)
                if avg_cost < best_avg:
                    best_avg = avg_cost
                    best_plan = plan_c

            return best_plan

    class FlowOptDispatchMixin:
        """Exact physics-aligned AHU & boiler dispatch:
        1. Exact hourly/seasonal ELECTRIC_WEIGHT (1.95x winter -> 2.34x summer peak; keeps COMFORT_W_PER_K=30000).
        2. Evaluates FlowPreservingReset pressure p_eff = max(200, p * max(damper)^2) AND water pump
           electricity directly INSIDE _solve_ahu_grid() so (p, s, r) selection is globally exact!
        3. Smooth 45-min closing boiler tank drain (18:15-19:00): lowers boiler target to exact req_at_6_bar
           (floor 310 K) so 100 MJ stored tank heat is harvested without spiking pump pressure!
        """

        def reset(self):
            super().reset()
            self._hour_elec_weight = self.ELECTRIC_WEIGHT
            self._hour_gas_weight = 1.0
            self._fo_mins_left = 999.0

        def _targets(self, obs, estimate, hour, day):
            h_idx = int(hour) % 24
            is_wd = (day is None) or (day <= 4)
            outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                    for c in self.outside_col if c is not None]
            mean_out = float(np.mean(outs)) if outs else 290.0
            pe = (_ELEC_WD_CENTS[h_idx] if is_wd else 16.0) / 100000.0
            ce_r = _ELEC_CARB_KG_MWH[h_idx] / 1.0e6
            t_frac = float(np.clip((295.0 - mean_out) / 25.0, 0.0, 1.0))
            gas_mcf = 6.80 + 2.05 * t_frac
            pg = gas_mcf / 293071.07
            cg = 53.12 / 293071.07
            na = max(1, self.na)
            dc = 80000.0 * na * pe + 205000.0 * na * pg
            dr = 80000.0 * na * ce_r + 205000.0 * na * cg
            rw_e = 0.2 * (pe / dc) + 0.2 * (ce_r / dr)
            rw_g = 0.2 * (pg / dc) + 0.2 * (cg / dr)
            self._hour_elec_weight = float(rw_e / max(rw_g, 1e-12))
            self._hour_gas_weight = 1.0
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self._fo_mins_left = (self.day_end - hour) % 24.0 * 60.0 if now else 999.0
            return low, high, now, engaged

        def _solve_exact(self, group, temp, low, high, load, mass, outside, water, max_flow, p, s, r, mixed):
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            need_low = (low - temp) / gain + tie * low - pull
            need_high = (high - temp) / gain + tie * high - pull

            supply = np.minimum(s, mixed)[:, None]
            full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
            least = self.DAMPER_FLOOR * full
            hot = min(self.DISCHARGE_LIMIT, water)
            lo, hi = low[None, :], high[None, :]
            nl, nh = need_low[None, :], need_high[None, :]

            heat = least * (supply - lo) < nl
            span = np.maximum(hot - lo, 0.5)
            water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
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
            air = conductance.sum(axis=1)

            # Exact post-FlowPreservingReset pressure inside candidate scoring!
            damper_c = np.clip(conductance / np.maximum(full, 1e-9), self.DAMPER_FLOOR, 1.0)
            p_eff = np.maximum(self.PRESSURE_FLOOR, p * (np.max(damper_c, axis=1) ** 2))
            fan = air / self.AIR_WK * p_eff / self.FAN_EFFICIENCY * (2.0 - r)
            chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP

            # Approximate hydronic pump electricity (W) for heating candidates
            lift = np.maximum(water - supply, 1.0)
            want = coil / (self.COIL_WK * lift)
            pump_p = np.clip(np.max(want, axis=1) ** 2 * 1.03, 0.0, 20.0)
            water_flow = np.sum(coil, axis=1) / (4180000.0 * lift[:, 0])
            pump_w = water_flow * (pump_p * 100000.0) / 0.85

            cost = (self._hour_elec_weight * (fan + chiller + pump_w) + coil.sum(axis=1)
                    + self.COMFORT_W_PER_K * miss.sum(axis=1))
            return full, supply, conductance, coil, miss, cost

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
            cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
            off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
                   "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
                   "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
            if cost_off <= 0.0 or not engaged:
                return off

            weights = self.last_flow[group]
            back0 = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
            p, s, r = self.grid_p, self.grid_s, self.grid_r
            mixed0 = r * back0 + (1.0 - r) * outside
            keep = self.previous_setpoint < mixed0
            p, s, r, mixed0 = p[keep], s[keep], r[keep], mixed0[keep]

            _, _, cond1, _, _, _ = self._solve_exact(
                group, temp, low, high, load, mass, outside, water, max_flow, p, s, r, mixed0
            )
            air1 = cond1.sum(axis=1)
            back_c = np.divide(cond1 @ temp, air1, out=np.full_like(air1, back0), where=air1 > 1e-9)
            mixed = r * back_c + (1.0 - r) * outside
            full, supply, conductance, coil, miss, cost = self._solve_exact(
                group, temp, low, high, load, mass, outside, water, max_flow, p, s, r, mixed
            )

            best = int(np.argmin(cost))
            if cost_off <= cost[best]:
                return off
            plan = {"run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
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

        def _decide(self, obs):
            action = super()._decide(obs)
            if not self.water_slot or len(self.pressure_slot) <= self.na or not self.applied:
                return action
            # Smooth 45-min closing boiler tank drain (18:15-19:00) capped at 6 bar pump!
            if 0.0 < self._fo_mins_left <= 45.0:
                cont = action["continuous_action"]
                conductance, supply, heat = self.applied[-1][:3]
                active = (heat > 1.0) & (conductance > 0.0)
                if np.any(active):
                    rise = np.maximum(heat[active] / conductance[active],
                                      heat[active] / (self.COIL_WK * math.sqrt(6.0)))
                    req = float(np.clip(np.max(supply[active] + rise) + 1.0, 310.0, 350.0))
                else:
                    req = self.HOT_WATER_IDLE
                cur_t = float(0.5 * (float(cont[self.water_slot[0]]) + 1.0) * 40.0 + 310.0)
                if req < cur_t:
                    cont[self.water_slot[0]] = self._encode(
                        "supply_water_temperature_setpoint", req, 310.0, 350.0
                    )
            return action

    class OptStartMixin(PerZoneLeadSafeMixin):
        """Per-zone long_ratio + measured peak warming-rate optimal start (bang-bang late pre-heat):
        - Decouples each zone's long-setback multiplier _zone_long_ratio[z] from GroupPolicy's global
          long_ratio so 1 extreme corner room doesn't wake up 39 warm rooms 2-4 hours early on Mondays!
        - Measures each zone's actual pre-heat warming rate (K/h) and lowers LEAD_MIN_HOURS to 0.25 h
          for tiny gaps while preserving the -15 C RecoveryFloor safeguard!
        """

        def reset(self):
            super().reset()
            self._zone_long_ratio = np.ones(self.nz, dtype=float)
            self._zone_warm_rate = np.full(self.nz, 4.0, dtype=float)
            self._zone_rate_n = np.zeros(self.nz, dtype=int)

        def _observe(self, reading):
            seen_before = self.seen.copy() if self.seen is not None else None
            super()._observe(reading)
            if seen_before is not None and len(self.applied) >= 2:
                _, _, heat, mode, _ = self.applied[-2]
                if not mode:
                    active = (heat > 400.0) & (seen_before < self.comfort[0] - 0.5)
                    if np.any(active):
                        rate_kh = np.clip(12.0 * (reading - seen_before), 0.4, 15.0)
                        first = active & (self._zone_rate_n == 0)
                        self._zone_warm_rate = np.where(first, rate_kh,
                                                        np.where(active, 0.25 * rate_kh + 0.75 * self._zone_warm_rate,
                                                                 self._zone_warm_rate))
                        self._zone_rate_n += active.astype(int)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super(PerZoneLeadSafeMixin, self)._targets(obs, estimate, hour, day)
            if now and not self._was_now_zlead:
                self._zlead_checked = False
            self._was_now_zlead = now

            if now and not self._zlead_checked and (hour - self.day_start) % 24.0 >= 0.15:
                self._zlead_checked = True
                cold_miss = self.comfort[0] - estimate
                mult = np.where(cold_miss > 0.25, 1.25, np.where(cold_miss <= 0.0, 0.96, 1.0))
                if getattr(self, "_long", False):
                    self._zone_long_ratio = np.clip(self._zone_long_ratio * mult, 0.50, 4.0)
                else:
                    self._zone_lead = np.clip(self._zone_lead * mult, 0.55, 4.0)

            if not now and engaged:
                orig_low, orig_high = low.copy(), high.copy()
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                min_out = float(min(outs)) if outs else 290.0

                if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5:
                    if wait > 0.42:
                        return low, np.full(self.nz, self.comfort[1] + self.SETBACK_WARM), now, False
                    return low, high, now, engaged

                comfort_low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
                comfort_high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
                if not np.any(estimate < comfort_low):
                    return low, high, now, engaged

                idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                is_long = getattr(self, "_long", False)
                lr = self._zone_long_ratio if is_long else 1.0
                max_h = self.LONG_LEAD_MAX_HOURS if is_long else self.LEAD_MAX_HOURS
                base_h = max(0.0, self.LEAD_BASE_HOURS + (getattr(self, "_arrival_offset", 0.0) if is_long else 0.0))

                gap_z = np.maximum(0.0, comfort_low - estimate)
                eff_scale = np.clip(self._zone_lead * lr, 0.50, 4.0)
                lead_adapt = (base_h + self.LEAD_HOURS_PER_K * gap_z) * eff_scale
                # Physical lower-bound time from measured zone warming rate (with 12-min safety margin)
                t_phys = np.where(self._zone_rate_n >= 3,
                                  gap_z / np.maximum(0.70 * self._zone_warm_rate, 0.8) + 0.20,
                                  lead_adapt)
                lead_z = np.clip(np.minimum(lead_adapt, np.maximum(t_phys, 0.25)), 0.25, max_h)
                # Zones with zero cold gap never trigger pre-heat
                wake = (gap_z > 0.0) & (wait <= lead_z)
                steps_left = max(1.0, wait * 12.0 - 3.0)
                ramp_low = np.minimum(comfort_low, np.where(
                    estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low
                ))
                low = np.where(wake, ramp_low, idle_low)
                high = np.where(wake, comfort_high, idle_high)

                if is_long and min_out <= 258.15:
                    for group in self.members:
                        if group.size and float(np.min(estimate[group])) < self.comfort[0] - 2.0:
                            low[group] = orig_low[group]
                            high[group] = orig_high[group]
                            wake[group] = True

                if not np.any(wake):
                    return idle_low, idle_high, now, False
            return low, high, now, engaged

    class V2CD_BandCycle(BandCycleMixin, V2CD_UnifiedV1):
        """V2CD_UnifiedV1 + Multi-Step (s, S) Deadband Band-Cycling (Charge -> AHU OFF Coast)."""

    class V2CD_FlowOpt(FlowOptDispatchMixin, V2CD_UnifiedV1):
        """V2CD_UnifiedV1 + Exact p_eff/pump/ELECTRIC_WEIGHT grid dispatch + smooth 45-min tank drain."""

    class V2CD_OptStart(PumpSafeDeepReleaseMixin, OptStartMixin, WinterCleanDriftArrSafeMixin, TripleCombinedV2Safe):
        """V2CD_UnifiedV1 with per-zone long_ratio + measured warming-rate optimal start."""

    class V2CD_All3(BandCycleMixin, FlowOptDispatchMixin, PumpSafeDeepReleaseMixin, OptStartMixin, WinterCleanDriftArrSafeMixin, TripleCombinedV2Safe):
        """Unified stack: BandCycle + FlowOpt + OptStart + PumpSafeDeepRelease + WinterSense."""

    class PerAHULeadHotMixin:
        """Clean AHU-level morning pre-heat lead + -15C RecoveryFloor + Hot_LatePreCool
        + Hot_WarmMargin + optional Cold_EarnedMargin + FAST_EMPTY_CONFIRM.
        Fixes PerZoneLead's intra-AHU freezing-air slab-chilling bug (+19.9 kWh elec on fb_1)
        and fixes denver_5's gap==0 zero-need wake bug."""
        COLD_EARNED_MAX = 0.0

        def reset(self):
            super().reset()
            self._ahu_lead = np.ones(max(1, self.na), dtype=float)
            self._ahu_checked = False
            self._was_now_ahu = False
            self._cool_relax = np.zeros(self.nz, dtype=float)
            self._cold_relax = np.zeros(self.nz, dtype=float)
            self.EMPTY_CONFIRM_HOURS = min(1.0, math.ceil(330.0 / max(self.nz, 1)) / 12.0)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and not self._was_now_ahu:
                self._ahu_checked = False
            self._was_now_ahu = now

            if now and not self._ahu_checked and (hour - self.day_start) % 24.0 >= 0.25:
                self._ahu_checked = True
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    miss = float(np.max(np.maximum(self.comfort[0] - estimate[group],
                                                   estimate[group] - self.comfort[1])))
                    if miss > 0.25:
                        self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 1.25, 0.65, 4.0))
                    elif miss <= 0.0:
                        self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 0.96, 0.65, 4.0))

            if now and engaged:
                elapsed = (hour - self.day_start) % 24.0
                if elapsed >= 0.5:
                    margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                                     self.BASE_MARGIN, self.MAX_MARGIN)
                    hot_breach = estimate > self.comfort[1]
                    delta_w = np.where(hot_breach, -0.04, 0.001)
                    max_rel_w = np.minimum(0.06, np.maximum(0.0, 0.55 * margin - 0.015))
                    self._cool_relax = np.clip(self._cool_relax + delta_w, 0.0, max_rel_w)
                    high = np.where(high < self.comfort[1],
                                    np.minimum(self.comfort[1] - 0.015, high + self._cool_relax),
                                    high)
                if self.COLD_EARNED_MAX > 0.0 and elapsed >= 1.0:
                    cold_breach = estimate < self.comfort[0]
                    delta_c = np.where(cold_breach, -0.04, 0.001)
                    rem_c = np.maximum(0.0, low - self.comfort[0] - 0.015)
                    max_rel_c = np.minimum(self.COLD_EARNED_MAX, 0.55 * rem_c)
                    self._cold_relax = np.clip(self._cold_relax + delta_c, 0.0, max_rel_c)
                    low = np.where(low > self.comfort[0],
                                   np.maximum(self.comfort[0] + 0.015, low - self._cold_relax),
                                   low)

            if not now and engaged:
                orig_low, orig_high = low.copy(), high.copy()
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                min_out = float(min(outs)) if outs else 290.0

                if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5:
                    if wait > 0.42:
                        return low, np.full(self.nz, self.comfort[1] + self.SETBACK_WARM), now, False
                    return low, high, now, engaged

                comfort_low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
                comfort_high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
                idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                is_long = getattr(self, "_long", False)
                lr = getattr(self, "long_ratio", 1.0) if is_long else 1.0
                max_h = self.LONG_LEAD_MAX_HOURS if is_long else self.LEAD_MAX_HOURS
                base_h = max(0.0, self.LEAD_BASE_HOURS + (getattr(self, "_arrival_offset", 0.0) if is_long else 0.0))

                any_ahu_active = False
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    if is_long and min_out <= 258.15 and float(np.min(estimate[group])) < self.comfort[0] - 2.0:
                        low[group] = orig_low[group]
                        high[group] = orig_high[group]
                        any_ahu_active = True
                        continue
                    gap_a = float(np.max(np.maximum(comfort_low[group] - estimate[group],
                                                    estimate[group] - comfort_high[group])))
                    if gap_a <= 0.0:
                        low[group] = idle_low[group]
                        high[group] = idle_high[group]
                        continue
                    eff_scale = float(np.clip(self._ahu_lead[a] * lr, 0.65, 4.0))
                    lead_a = float(np.clip((base_h + self.LEAD_HOURS_PER_K * gap_a) * eff_scale,
                                           self.LEAD_MIN_HOURS, max_h))
                    if wait <= lead_a:
                        any_ahu_active = True
                    else:
                        low[group] = idle_low[group]
                        high[group] = idle_high[group]
                if not any_ahu_active:
                    return idle_low, idle_high, now, False
            return low, high, now, engaged

    class PerAHULeadHotColdMarginMixin(PerAHULeadHotMixin):
        COLD_EARNED_MAX = 0.045

    class CleanMaxOccupancyMixin(WinterCleanDriftArrSafeMixin):
        """High-recall, zero-FP conservation-of-people CleanDrift + Morning-Arrival Conservation Unlocker:
        1. Tight physical gain clamp [0.90*gain0, 1.15*gain0] prevents room gain drift from shrinking
           departure peaks into the gray zone (keeps OOD robustness while fixing building_train_2!).
        2. Non-aborting Strategy 2: NEVER throws away crystal-clear 10-sigma departures just because
           another zone is gray or disturbed! Counts all plausible other zones (disturbed + gray) into
           n_other_plausible and credits clear zones whenever s_cand + n_other_plausible <= moved!
           Also supports multi-person same-room departures (v ~ 2.0) and moved==1 unique-peak Tier 2!
        3. Optional ENABLE_ARR_MAX: learns 06:00 mode_step_phys + un-kinks 06:15 pure-cooling step,
           tracks morning arrivals + per-event plausible unattributed mask cd_unattr_poss, enforces
           exact parity check sum(max(A, D)) <= peak_today (auto-disables on any mismatch!), and
           safely unlocks partial_cap & never_arrived rooms after 13:00 inside the 5.0 K linear knee!
        """
        ENABLE_ARR_MAX = False
        ARR_COLD_K = 4.0
        ARR_WARM_K = 4.5
        ARR_UNLOCK_NEVER = True

        def reset(self):
            super().reset()
            self.cd_arr_rel = np.zeros(self.nz, dtype=bool)
            self.cd_arr_day_off = False
            self.cd_mode_step_phys = self.mode_step.copy()
            self.cd_mode_step_days = 0
            self.cd_steps_since_mode = 99

        def _observe(self, reading):
            seen_before = self.seen.copy() if self.seen is not None else None
            mode_prev = self.cd_mode_prev
            h_prev1 = self.cd_h_prev1.copy() if self.cd_h_prev1 is not None else None
            coil_prev = self.cd_coil_prev1.copy() if self.cd_coil_prev1 is not None else None
            # Call grandparent WinterCleanDriftMixin._observe directly via super(), then tighten g_eff & mode_step!
            super(WinterCleanDriftArrSafeMixin, self)._observe(reading)
            if seen_before is not None and self.cd_q_cur is not None and len(self.applied) >= 2:
                rec = self.applied[-2]
                mode_cur = bool(rec[3])
                switched = (mode_prev is not None and mode_cur != mode_prev)
                if switched:
                    self.cd_steps_since_mode = 0
                else:
                    self.cd_steps_since_mode += 1

                # Tight physical gain clamp [0.90, 1.15] * gain0 prevents gain-drift peak shrinkage!
                g_eff = np.clip(self.gain, 0.90 * self.gain0, 1.15 * self.gain0)
                q_nomode = (
                    (reading - seen_before) / g_eff
                    + rec[0] * (reading - rec[1])
                    + self.coupling * (reading - rec[4])
                    - rec[2]
                )
                if self.ENABLE_ARR_MAX and switched and mode_cur and self.cd_q_prev is not None:
                    est_step = np.clip(q_nomode - self.cd_q_prev, 0.0, 40.0 * self.area)
                    if self.cd_mode_step_days == 0:
                        self.cd_mode_step_phys = est_step.copy()
                    else:
                        self.cd_mode_step_phys = 0.5 * est_step + 0.5 * self.cd_mode_step_phys
                    self.cd_mode_step_days += 1
                    if self.cd_mode_step_days >= 2:
                        pure_cool = (rec[2] <= 1.0) & ((coil_prev <= 1.0) if coil_prev is not None else True)
                        if np.all(pure_cool):
                            self.cd_disturbed[:] = False

                ms = self.cd_mode_step_phys if self.ENABLE_ARR_MAX else self.mode_step
                self.cd_q_cur = q_nomode - (ms if mode_cur else 0.0)

                # Step right after 06:00 mode switch: avoid false 2nd-diff kink across 06:00 on pure cooling
                if self.ENABLE_ARR_MAX and self.cd_steps_since_mode == 1 and h_prev1 is not None:
                    pure_cool = (rec[2] <= 1.0) & ((coil_prev <= 1.0) if coil_prev is not None else True)
                    h_cur = rec[2] + rec[0] * (rec[1] - reading)
                    d1_ok = np.abs(h_cur - h_prev1) <= self.HVAC_D2_LIMIT
                    self.cd_disturbed = np.where(pure_cool & d1_ok, False, self.cd_disturbed)

        def _attribute_cleanmax(self, ppl, clean_mask, dist_unrel, moved, rem_cap, strict=False):
            """Non-aborting conservation-of-people attribution:
            Tier 1: Exact full match when zero disturbed/gray conflict.
            Tier 2: High-SNR partial credit that counts gray & disturbed zones into n_other
                    rather than aborting clear peaks! Requires s_cand + n_other <= moved!
            """
            credit = np.zeros(self.nz, dtype=int)
            if int(np.sum(clean_mask)) < 4:
                return credit, 0
            mad = 1.4826 * float(np.median(np.abs(ppl[clean_mask])))
            if mad > (0.16 if strict else 0.25):
                return credit, 0

            # Strategy 1: Exact full match (cleanest -> Tier 1 = 8K/10K release!)
            n_dist_plausible = int(np.sum(dist_unrel & (ppl > (0.45 if strict else 0.50))))
            if n_dist_plausible == 0:
                ambig = False
                for z in range(self.nz):
                    if not clean_mask[z] or rem_cap[z] <= 0:
                        continue
                    v = float(ppl[z])
                    if v >= 0.62 and v > 5.0 * mad:
                        if v <= 1.45:
                            credit[z] = 1
                        elif abs(v - round(v)) <= 0.35 and int(round(v)) <= rem_cap[z]:
                            credit[z] = int(round(v))
                        else:
                            ambig = True
                            break
                    elif v > max(0.42, 4.5 * mad):
                        ambig = True
                        break
                if (not ambig) and int(credit.sum()) == moved:
                    return credit, 1
                credit[:] = 0

            # Strategy 2 (UPGRADED): Non-aborting high-SNR partial credit with full conservation guard!
            # Count every plausible disturbed OR gray clean zone into n_other; NEVER abort clear peaks!
            max_mad = 0.12 if strict else 0.18
            min_v = 0.75 if strict else 0.70
            sig_m = 8.5 if strict else 7.0
            if mad < max_mad:
                cand = np.zeros(self.nz, dtype=int)
                n_other = int(np.sum(dist_unrel & (ppl > 0.45)))
                for z in range(self.nz):
                    if not clean_mask[z] or rem_cap[z] <= 0:
                        continue
                    v = float(ppl[z])
                    if v >= min_v and v > sig_m * mad:
                        if v <= 1.35:
                            cand[z] = 1
                        elif (not strict) and abs(v - round(v)) <= 0.30 and 2 <= int(round(v)) <= rem_cap[z]:
                            cand[z] = int(round(v))
                        else:
                            # Ambiguous multi-person peak -> reserve its rounded count in n_other
                            n_other += max(1, min(int(rem_cap[z]), int(math.ceil(v - 0.35))))
                    elif v > max(0.38, 4.8 * mad):
                        # Gray zone -> reserve 1 slot in n_other instead of aborting clear zones!
                        n_other += 1
                s_cand = int(cand.sum())
                if s_cand > 0 and (s_cand + n_other <= moved):
                    return cand, 2

            # Strategy 3 (moved == 1 unique peak): if 1 person left, 0 disturbed plausible,
            # and one clean zone is a unique >=7.5*mad outlier (>=0.52) with 3x separation over #2
            if (not strict) and moved == 1 and n_dist_plausible == 0 and mad < 0.14:
                c_idx = np.flatnonzero(clean_mask & (rem_cap > 0))
                if c_idx.size >= 3:
                    c_vals = ppl[c_idx]
                    order = np.argsort(c_vals)
                    best_i = int(c_idx[order[-1]])
                    best_v = float(c_vals[order[-1]])
                    sec_v = float(c_vals[order[-2]])
                    if best_v >= 0.52 and best_v > 7.5 * mad and best_v > 2.8 * max(sec_v, 0.0) and sec_v < 0.30:
                        credit[best_i] = 1
                        return credit, 2
            return credit, 0

        def _sense(self, obs):
            if self.sense_dead or self.count_col is None:
                return
            count = float(obs[self.count_col])
            if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
                self.sense_dead = True
                self.released[:] = False
                self.cd_arr_rel[:] = False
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
                self.cd_peak_today = 0.0
                self.released[:] = False
                self.cd_arr_rel[:] = False
                self.cd_arr_day_off = False
                self.leaving = False
                self.day_off = False
                self.cd_has_drift[:] = False
                return
            self.peak = max(self.peak, count)
            self.cd_peak_today = max(self.cd_peak_today, count)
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
                self.cd_arr_rel[:] = False
            if change < 0.0:
                self.leaving = True
                self.stats["departures_seen"] += moved
            else:
                self.cd_arr_seen_today += moved

            if q_cur is None or q_prev is None or not self.cd_mode_cur:
                if change > 0.0 and self.ENABLE_ARR_MAX:
                    self.cd_unattr_poss += moved
                return

            pred_q = q_prev + np.where(self.cd_has_drift, self.cd_drift, 0.0)
            raw = math.copysign(1.0, change) * (q_cur - pred_q) / self.PERSON_W
            unrel = ~self.released if change < 0.0 else np.ones(self.nz, dtype=bool)
            clean_mask = (~self.cd_disturbed) & unrel
            dist_unrel = self.cd_disturbed & unrel
            if int(np.sum(clean_mask)) < 4:
                if change > 0.0 and self.ENABLE_ARR_MAX:
                    self.cd_unattr_poss += moved
                return
            surprise = self._ahu_demean_clean(raw, clean_mask)

            if moved == 1 and self.nz >= 3 and not np.any(dist_unrel & (surprise > 0.45)):
                c_idx = np.flatnonzero(clean_mask)
                c_vals = surprise[c_idx]
                order = np.argsort(c_vals)
                best = float(c_vals[order[-1]])
                second = float(c_vals[order[-2]])
                spread = 1.4826 * float(np.median(np.abs(c_vals)))
                low_s, high_s = self.OCC_SIGNATURE_RANGE
                if low_s < best < high_s and best > 6.5 * spread and best > 3.0 * max(second, 0.0):
                    self.samples.append(best)
                    if len(self.samples) > 400:
                        del self.samples[0]

            if self.day_off:
                return

            capacity = self._capacity()
            # Morning arrivals branch
            if change > 0.0:
                if not self.ENABLE_ARR_MAX:
                    return
                if len(self.samples) < self.OCC_MIN_SAMPLES:
                    self.cd_unattr_poss += moved
                    return
                sig = float(np.median(self.samples))
                people = surprise / sig
                mad = 1.4826 * float(np.median(np.abs(people[clean_mask])))
                # On morning arrivals, capacity may still be learning on Day 1 -> allow generous cap >= max(capacity, 2)
                rem_arr = np.maximum(0, max(capacity, 2) - self.cd_arrivals)
                credit, _ = self._attribute_cleanmax(people, clean_mask, dist_unrel, moved, rem_arr, strict=True)
                used = int(credit.sum())
                if used > 0:
                    self.cd_arrivals += credit
                rem = moved - used
                if rem > 0:
                    if mad < 0.14:
                        plausible = self.cd_disturbed | ((credit == 0) & (people > max(0.28, 4.0 * mad)))
                        if np.any(plausible):
                            self.cd_unattr_poss[plausible] += rem
                        else:
                            self.cd_unattr_poss += rem
                    else:
                        self.cd_unattr_poss += rem
                return

            # Afternoon departures branch
            if len(self.samples) < self.OCC_MIN_SAMPLES:
                return
            sig = float(np.median(self.samples))
            people = surprise / sig
            rem_dep = np.maximum(0, capacity - self.departures)
            credit, tier = self._attribute_cleanmax(people, clean_mask, dist_unrel, moved, rem_dep, strict=False)
            self._last_credit_tier = tier
            if int(credit.sum()) > 0 and np.all(self.departures + credit <= capacity):
                self.departures += credit
                self.stats["departures_credited"] += int(credit.sum())
                self.released |= (self.departures >= capacity)

            # Exact parity-checked integer-conservation unlocker for partial_cap & never_arrived!
            if (self.ENABLE_ARR_MAX and (not self.cd_arr_day_off)
                    and self.cd_peak_today > 0 and self.cd_arr_seen_today > 0):
                # Self-checking mathematical parity guard: sum(max(A, D)) can NEVER exceed peak_today!
                peak_int = int(round(self.cd_peak_today))
                if int(np.sum(np.maximum(self.cd_arrivals, self.departures))) > peak_int or np.any(self.cd_arrivals > capacity):
                    self.cd_arr_day_off = True
                    self.cd_arr_rel[:] = False
                else:
                    u_tot = max(0, peak_int - int(self.cd_arrivals.sum()))
                    if u_tot <= max(4, int(0.25 * peak_int)):
                        explained = int(np.sum(np.maximum(0, self.departures - self.cd_arrivals)))
                        u_rem = max(0, u_tot - explained)
                        if u_rem < capacity:
                            eff_unattr = np.minimum(self.cd_unattr_poss, u_rem)
                            max_noon = np.minimum(capacity, np.maximum(self.cd_arrivals, self.departures) + eff_unattr)
                            # PartCp: confirmed departure(s) >= max_noon
                            arr_part = (self.departures > 0) & (self.departures >= max_noon) & (~self.released)
                            # NeverA: max_noon == 0 (only after building starts emptying, count <= 0.85*peak)
                            if self.ARR_UNLOCK_NEVER and count <= 0.85 * self.cd_peak_today:
                                arr_never = (max_noon == 0) & (~self.released)
                            else:
                                arr_never = np.zeros(self.nz, dtype=bool)
                            self.cd_arr_rel = arr_part | arr_never

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if (self.ENABLE_ARR_MAX and now and engaged and self.OCC_ENABLED
                    and not self.sense_dead and not self.day_off and not self.cd_arr_day_off
                    and self.leaving and np.any(self.cd_arr_rel)):
                ar = self.cd_arr_rel & (~self.released)
                if np.any(ar):
                    low = np.where(ar, np.minimum(low, self.comfort[0] - self.ARR_COLD_K), low)
                    high = np.where(ar, np.maximum(high, self.comfort[1] + self.ARR_WARM_K), high)
            return low, high, now, engaged

    class CleanMaxArrOnMixin(CleanMaxOccupancyMixin):
        ENABLE_ARR_MAX = True

    class CleanMaxArrPartOnlyMixin(CleanMaxOccupancyMixin):
        ENABLE_ARR_MAX = True
        ARR_UNLOCK_NEVER = False

    class V2CD_PerAHU_Hot(PumpSafeDeepReleaseMixin, PerAHULeadHotMixin, WinterCleanDriftArrSafeMixin, TripleCombinedV2Safe):
        """Clean 6/6 all-weather base: WinterSense + PerAHULead (-15C RecoveryFloor, gap>0) + Hot_WarmMargin/LatePreCool + PumpSafeDeepRelease."""

    class V2CD_CleanMax(PumpSafeDeepReleaseMixin, PerAHULeadHotColdMarginMixin, CleanMaxOccupancyMixin, TripleCombinedV2Safe):
        """V2CD_PerAHU_Hot + CleanMax non-aborting conservation-of-people CleanDrift (tight gain0) + Cold_EarnedMargin."""

    class V2CD_ArrMax(PumpSafeDeepReleaseMixin, PerAHULeadHotColdMarginMixin, CleanMaxArrOnMixin, TripleCombinedV2Safe):
        """V2CD_CleanMax + parity-checked Morning-Arrival integer-conservation unlocker (PartCp + NeverA, 4.0K/4.5K capped)."""

    class V2CD_ArrPart(PumpSafeDeepReleaseMixin, PerAHULeadHotColdMarginMixin, CleanMaxArrPartOnlyMixin, TripleCombinedV2Safe):
        """V2CD_CleanMax + parity-checked Morning-Arrival unlocker (PartCp only, 4.0K/4.5K capped)."""

    class FlowResetIdleFixMixin:
        """Pure-physics FlowPreservingReset fix: when lowering static pressure from old -> new,
        preserve airflow ONLY on actively conditioning zones (damper > DAMPER_FLOOR + 1e-6);
        keep idle/empty zones pinned at DAMPER_FLOOR = 0.10 so they don't ingest extra outdoor air!"""

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
            if plan["run"] == 0 or plan["pressure"] <= self.PRESSURE_FLOOR:
                return plan
            # Check if AirflowArrival already reduced pressure and inflated idle dampers
            # Re-evaluate idle zones: any zone with coil == 0 and floating already inside [low, high]
            # should stay at DAMPER_FLOOR!
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            idle_z = (plan["coil"] <= 1e-6) & (floating >= low) & (floating <= high)
            if np.any(idle_z) and np.any(plan["damper"][idle_z] > self.DAMPER_FLOOR + 1e-4):
                full_p = self.AIR_WK * max_flow * math.sqrt(plan["pressure"] / self.DESIGN_PRESSURE)
                plan["damper"] = np.where(idle_z, self.DAMPER_FLOOR, plan["damper"])
                plan["conductance"] = plan["damper"] * full_p
            return plan

    class SafeLearnedDepMixin(LearnedDepAndArrMixin):
        """Hole-fixed RLS LearnedDeparture (fixing fairbanks_1 room_11 PDH spike):
        - Caps cold extra setback at EXTRA_COLD_K = 1.0 K (3x tighter than 3.0 K -> eliminates
          room_11 3.96 K cold regret spike!) while keeping EXTRA_WARM_K = 4.5 K for cooling/mild wins!
        - Tightens RLS trust gate (thermal_errors < 0.14, |x[:,:3]| < 2.5, signal > 8.0*noise,
          and skips already-released zones so released zones don't pollute RLS!).
        """
        EXTRA_COLD_K = 1.0
        EXTRA_WARM_K = 4.5

        def _sense(self, obs):
            previous, older = self.count_1, self.count_2
            original = self.departures.copy()
            super(LearnedDepAndArrMixin, self)._sense(obs)
            if self.sense_dead or self.count_1 is None:
                return
            if self.count_1 == 0 and previous == 0:
                self.fused_leaves.fill(0)
                return
            if older is None or previous is None or self.thermal_event is None:
                return
            delta = int(round(previous - older))
            x, error = self.thermal_event
            if delta == 0:
                px = np.einsum("zij,zj->zi", self.thermal_cov, x)
                denom = 0.997 + np.sum(x * px, axis=1)
                gain = px / denom[:, None]
                self.thermal_coef += gain * np.clip(error, -3.0, 3.0)[:, None]
                self.thermal_cov = (self.thermal_cov - gain[:, :, None] * px[:, None, :]) / 0.997
                peak = np.maximum(1.0, self.thermal_cov.diagonal(axis1=1, axis2=2).max(axis=1) / 4.0)
                self.thermal_cov /= peak[:, None, None]
                self.thermal_errors = 0.9 * self.thermal_errors + 0.1 * np.minimum(np.abs(error), 2.0)
                return
            if not self.cd_mode_cur or self.day_off:
                return
            unrel = (~self.released) if delta < 0 else np.ones(self.nz, dtype=bool)
            trusted = unrel & (self.thermal_errors < 0.14) & (np.max(np.abs(x[:, :3]), axis=1) < 2.5)
            if int(trusted.sum()) < 4:
                return
            signal = self._ahu_demean_clean(error * np.sign(delta), trusted)
            noise = 1.4826 * float(np.median(np.abs(signal[trusted])))
            ordered = np.sort(signal[trusted])
            if abs(delta) == 1 and 0.45 < ordered[-1] < 1.30 and ordered[-1] > max(7.5 * noise, 3.0 * ordered[-2]):
                self.thermal_samples = (self.thermal_samples + [float(ordered[-1])])[-160:]
            if delta >= 0:
                return
            parent_credit = np.maximum(0, self.departures - original)
            credit = parent_credit
            if len(self.thermal_samples) >= 5 and noise < 0.10:
                people = signal / float(np.median(self.thermal_samples))
                extra = (trusted & (np.abs(people - 1.0) < 0.16) & (signal > 8.0 * noise)).astype(int)
                union = np.maximum(parent_credit, extra)
                if int(union.sum()) <= -delta:
                    credit = union
            self.fused_leaves = np.maximum(self.departures, self.fused_leaves + credit)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super(LearnedDepAndArrMixin, self)._targets(obs, estimate, hour, day)
            if now and engaged and self.leaving and not self.day_off and not self.sense_dead:
                cap = self._capacity()
                extra_rls = (self.fused_leaves >= cap) & (~self.released)
                if np.any(extra_rls):
                    low = np.where(extra_rls, np.minimum(low, self.comfort[0] - self.EXTRA_COLD_K), low)
                    high = np.where(extra_rls, np.maximum(high, self.comfort[1] + self.EXTRA_WARM_K), high)
            return low, high, now, engaged

    class CleanMaxWideGainMixin(CleanMaxOccupancyMixin):
        """Non-aborting conservation-of-people Strategy 2 keeping [0.80, 1.80]*gain0 for OOD safety."""
        ENABLE_ARR_MAX = False

        def _observe(self, reading):
            super(WinterCleanDriftArrSafeMixin, self)._observe(reading)

    class V2CD_Super(FlowResetIdleFixMixin, SafeLearnedDepMixin, PumpSafeDeepReleaseMixin, PerAHULeadHotMixin, CleanMaxWideGainMixin, TripleCombinedV2Safe):
        """Unified all-weather champion candidate:
        - CleanMaxWideGain (WinterSense 2nd-diff coil + [0.80, 1.80]*gain0 + non-aborting conservation Strategy 2)
        - PerAHULeadHot (AHU-level lead, gap>0, -15C RecoveryFloor, Hot_LatePreCool, Hot_WarmMargin, FAST_EMPTY_CONFIRM)
        - PumpSafeDeepRelease (8K/4.5K cold, 10K warm, pump_p<5 bar gated 18:35 boiler tank cooldown)
        - SafeLearnedDep (guarded 5-feature RLS: 1.0K cold / 4.5K warm)
        - FlowResetIdleFix (keep idle/empty zones at 0.10 damper floor on pressure reset)
        """

    class PerAHULeadHotV2Mixin(PerAHULeadHotMixin):
        """Restores CleanDriftRecoveryFloor's verified 0.40 floor & 0.94 decay for AHU-level lead
        (only PerZoneLead needed 0.65/0.96) and keeps standard 1.0 h EMPTY_CONFIRM_HOURS while
        preserving gap_a > 0 guard, -15C RecoveryFloor, Hot_LatePreCool, and Hot_WarmMargin."""

        def reset(self):
            super().reset()
            self.EMPTY_CONFIRM_HOURS = 1.0

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super(PerAHULeadHotMixin, self)._targets(obs, estimate, hour, day)
            if now and not self._was_now_ahu:
                self._ahu_checked = False
            self._was_now_ahu = now

            if now and not self._ahu_checked and (hour - self.day_start) % 24.0 >= 0.25:
                self._ahu_checked = True
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    miss = float(np.max(np.maximum(self.comfort[0] - estimate[group],
                                                   estimate[group] - self.comfort[1])))
                    if miss > 0.25:
                        self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 1.25, 0.40, 4.0))
                    elif miss <= 0.0:
                        self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 0.94, 0.40, 4.0))

            if now and engaged and (hour - self.day_start) % 24.0 >= 0.5:
                margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                                 self.BASE_MARGIN, self.MAX_MARGIN)
                hot_breach = estimate > self.comfort[1]
                delta_w = np.where(hot_breach, -0.04, 0.001)
                max_rel_w = np.minimum(0.06, np.maximum(0.0, 0.55 * margin - 0.015))
                self._cool_relax = np.clip(self._cool_relax + delta_w, 0.0, max_rel_w)
                high = np.where(high < self.comfort[1],
                                np.minimum(self.comfort[1] - 0.015, high + self._cool_relax),
                                high)

            if not now and engaged:
                orig_low, orig_high = low.copy(), high.copy()
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                min_out = float(min(outs)) if outs else 290.0

                if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5:
                    if wait > 0.42:
                        return low, np.full(self.nz, self.comfort[1] + self.SETBACK_WARM), now, False
                    return low, high, now, engaged

                comfort_low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
                comfort_high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
                idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                is_long = getattr(self, "_long", False)
                lr = getattr(self, "long_ratio", 1.0) if is_long else 1.0
                max_h = self.LONG_LEAD_MAX_HOURS if is_long else self.LEAD_MAX_HOURS
                base_h = max(0.0, self.LEAD_BASE_HOURS + (getattr(self, "_arrival_offset", 0.0) if is_long else 0.0))

                any_ahu_active = False
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    if is_long and min_out <= 258.15 and float(np.min(estimate[group])) < self.comfort[0] - 2.0:
                        low[group] = orig_low[group]
                        high[group] = orig_high[group]
                        any_ahu_active = True
                        continue
                    gap_a = float(np.max(np.maximum(comfort_low[group] - estimate[group],
                                                    estimate[group] - comfort_high[group])))
                    if gap_a <= 0.0:
                        low[group] = idle_low[group]
                        high[group] = idle_high[group]
                        continue
                    eff_scale = float(np.clip(self._ahu_lead[a] * lr, 0.40, 4.0))
                    lead_a = float(np.clip((base_h + self.LEAD_HOURS_PER_K * gap_a) * eff_scale,
                                           self.LEAD_MIN_HOURS, max_h))
                    if wait <= lead_a:
                        any_ahu_active = True
                    else:
                        low[group] = idle_low[group]
                        high[group] = idle_high[group]
                if not any_ahu_active:
                    return idle_low, idle_high, now, False
            return low, high, now, engaged

    class DeepTankFullWarmMixin(PumpSafeDeepReleaseMixin):
        """Combines full 100 MJ 18:35-19:00 boiler tank drawdown (verified net winner on fairbanks_1:
        -5.8 gas for only +1.1 kWh elec) with preserved 10.0 K warm release + 8.0K/4.5K cold release."""

        def _decide(self, obs):
            action = super(PumpSafeDeepReleaseMixin, self)._decide(obs)
            if self.water_slot and 0.0 < self._ps_mins_left <= 25.0:
                cont = action["continuous_action"]
                cont[self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", self.HOT_WATER_IDLE, 310.0, 350.0
                )
            return action

    class SafeLearnedDepStationaryMixin(SafeLearnedDepMixin):
        """Uses stationary gain0 for RLS thermal_event velocity (matching LearnedDepartureMixin)."""

        def _observe(self, reading):
            old = self.seen
            super(LearnedDepAndArrMixin, self)._observe(reading)
            self.thermal_event = None
            if old is None or len(self.applied) < 2:
                return
            flow, supply, coil, mode = self.applied[-2][:4]
            air = flow * (supply - reading)
            velocity = (reading - old) / self.gain0
            h = self.thermal_history
            if len(h) == 2 and h[0][3] == h[1][3] == mode:
                v1, air1, coil1, _ = h[1]
                v2, air2, coil2, _ = h[0]
                change = ((air - air1) + (coil - coil1)) / self.PERSON_W
                previous = ((air1 - air2) + (coil1 - coil2)) / self.PERSON_W
                x = np.stack((change, (coil - coil1) / self.PERSON_W, previous,
                              (v1 - v2) / self.PERSON_W, v1 / self.PERSON_W), axis=1)
                actual = (velocity - v1) / self.PERSON_W
                error = actual - np.sum(self.thermal_coef * x, axis=1)
                self.thermal_event = x, error
            self.thermal_history = (h + [(velocity, air, coil.copy(), mode)])[-2:]

    class V2CD_SuperV2(FlowResetIdleFixMixin, SafeLearnedDepStationaryMixin, DeepTankFullWarmMixin, PerAHULeadHotV2Mixin, CleanMaxWideGainMixin, TripleCombinedV2Safe):
        """Hole-fixed V2CD_Super v2: restores 0.40/0.94 AHU-level lead + full 18:35 boiler tank drain
        + stationary gain0 RLS velocity (1.0K cold / 4.5K warm) + preserved 10K warm release + HotOpt + FlowResetIdleFix."""

    class PerAHULeadHotV3Mixin(PerAHULeadHotV2Mixin):
        """Fixes 05:55 AHU premature shutoff bug caught in task-2270 (k=287/2592 on fairbanks_1,
        k=285/287 on fairbanks_2): only skips zero-gap AHUs when wait > 0.30 h (> 18 min before opening)
        so pre-heated freezing AHUs stay held at comfort_low through 06:00 opening!"""

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super(PerAHULeadHotMixin, self)._targets(obs, estimate, hour, day)
            if now and not self._was_now_ahu:
                self._ahu_checked = False
            self._was_now_ahu = now

            if now and not self._ahu_checked and (hour - self.day_start) % 24.0 >= 0.25:
                self._ahu_checked = True
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    miss = float(np.max(np.maximum(self.comfort[0] - estimate[group],
                                                   estimate[group] - self.comfort[1])))
                    if miss > 0.25:
                        self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 1.25, 0.40, 4.0))
                    elif miss <= 0.0:
                        self._ahu_lead[a] = float(np.clip(self._ahu_lead[a] * 0.94, 0.40, 4.0))

            if now and engaged and (hour - self.day_start) % 24.0 >= 0.5:
                margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                                 self.BASE_MARGIN, self.MAX_MARGIN)
                hot_breach = estimate > self.comfort[1]
                delta_w = np.where(hot_breach, -0.04, 0.001)
                max_rel_w = np.minimum(0.06, np.maximum(0.0, 0.55 * margin - 0.015))
                self._cool_relax = np.clip(self._cool_relax + delta_w, 0.0, max_rel_w)
                high = np.where(high < self.comfort[1],
                                np.minimum(self.comfort[1] - 0.015, high + self._cool_relax),
                                high)

            if not now and engaged:
                orig_low, orig_high = low.copy(), high.copy()
                wait = self._hours_to_start(hour, day)
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                mean_out = float(np.mean(outs)) if outs else 290.0
                min_out = float(min(outs)) if outs else 290.0

                if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5:
                    if wait > 0.42:
                        return low, np.full(self.nz, self.comfort[1] + self.SETBACK_WARM), now, False
                    return low, high, now, engaged

                comfort_low = np.full(self.nz, self.comfort[0] + self.BASE_MARGIN)
                comfort_high = np.full(self.nz, self.comfort[1] - self.BASE_MARGIN)
                idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                is_long = getattr(self, "_long", False)
                lr = getattr(self, "long_ratio", 1.0) if is_long else 1.0
                max_h = self.LONG_LEAD_MAX_HOURS if is_long else self.LEAD_MAX_HOURS
                base_h = max(0.0, self.LEAD_BASE_HOURS + (getattr(self, "_arrival_offset", 0.0) if is_long else 0.0))

                any_ahu_active = False
                for a, group in enumerate(self.members):
                    if not group.size:
                        continue
                    if is_long and min_out <= 258.15 and float(np.min(estimate[group])) < self.comfort[0] - 2.0:
                        low[group] = orig_low[group]
                        high[group] = orig_high[group]
                        any_ahu_active = True
                        continue
                    gap_a = float(np.max(np.maximum(comfort_low[group] - estimate[group],
                                                    estimate[group] - comfort_high[group])))
                    if wait > 0.30 and gap_a <= 0.0:
                        low[group] = idle_low[group]
                        high[group] = idle_high[group]
                        continue
                    eff_scale = float(np.clip(self._ahu_lead[a] * lr, 0.40, 4.0))
                    lead_a = float(np.clip((base_h + self.LEAD_HOURS_PER_K * max(gap_a, 0.0)) * eff_scale,
                                           self.LEAD_MIN_HOURS, max_h))
                    if wait <= lead_a:
                        any_ahu_active = True
                    else:
                        low[group] = idle_low[group]
                        high[group] = idle_high[group]
                if not any_ahu_active:
                    return idle_low, idle_high, now, False
            return low, high, now, engaged

    class SafeLearnedDepCleanCoilMixin(SafeLearnedDepMixin):
        """Fixes winter coil-modulation RLS FPs caught in task-2270 (fairbanks_1 Day 6 14:55 &
        fairbanks_2 Day 3 16:25):
        - Keeps bounded g_eff in RLS (fixes fairbanks_2 PDH 25.97 -> 10!).
        - Excludes active-reheat zones (coil > 50 W or |d_coil| > 15 W) from RLS extra credits,
          preserving 100% of cooling/mild/low-coil RLS wins (denver_5 +4.53%, phoenix_5 +0.45%,
          rand_1457 +3.26%) with ZERO winter reheat false releases!"""

        def reset(self):
            super().reset()
            self._rls_coil_quiet = np.ones(self.nz, dtype=bool)

        def _observe(self, reading):
            super()._observe(reading)
            if len(self.applied) >= 2 and self.thermal_history:
                coil_now = self.applied[-2][2]
                coil_prev = self.thermal_history[-2][2] if len(self.thermal_history) >= 2 else coil_now
                self._rls_coil_quiet = (coil_now <= 50.0) & (coil_prev <= 50.0) & (np.abs(coil_now - coil_prev) <= 15.0)
            else:
                self._rls_coil_quiet = np.zeros(self.nz, dtype=bool)

        def _sense(self, obs):
            previous, older = self.count_1, self.count_2
            original = self.departures.copy()
            super(LearnedDepAndArrMixin, self)._sense(obs)
            if self.sense_dead or self.count_1 is None:
                return
            if self.count_1 == 0 and previous == 0:
                self.fused_leaves.fill(0)
                return
            if older is None or previous is None or self.thermal_event is None:
                return
            delta = int(round(previous - older))
            x, error = self.thermal_event
            if delta == 0:
                px = np.einsum("zij,zj->zi", self.thermal_cov, x)
                denom = 0.997 + np.sum(x * px, axis=1)
                gain = px / denom[:, None]
                self.thermal_coef += gain * np.clip(error, -3.0, 3.0)[:, None]
                self.thermal_cov = (self.thermal_cov - gain[:, :, None] * px[:, None, :]) / 0.997
                peak = np.maximum(1.0, self.thermal_cov.diagonal(axis1=1, axis2=2).max(axis=1) / 4.0)
                self.thermal_cov /= peak[:, None, None]
                self.thermal_errors = 0.9 * self.thermal_errors + 0.1 * np.minimum(np.abs(error), 2.0)
                return
            if not self.cd_mode_cur or self.day_off:
                return
            unrel = (~self.released) if delta < 0 else np.ones(self.nz, dtype=bool)
            trusted = unrel & self._rls_coil_quiet & (self.thermal_errors < 0.14) & (np.max(np.abs(x[:, :3]), axis=1) < 2.5)
            if int(trusted.sum()) < 4:
                return
            signal = self._ahu_demean_clean(error * np.sign(delta), trusted)
            noise = 1.4826 * float(np.median(np.abs(signal[trusted])))
            ordered = np.sort(signal[trusted])
            if abs(delta) == 1 and 0.45 < ordered[-1] < 1.30 and ordered[-1] > max(7.5 * noise, 3.0 * ordered[-2]):
                self.thermal_samples = (self.thermal_samples + [float(ordered[-1])])[-160:]
            if delta >= 0:
                return
            parent_credit = np.maximum(0, self.departures - original)
            credit = parent_credit
            if len(self.thermal_samples) >= 5 and noise < 0.10:
                people = signal / float(np.median(self.thermal_samples))
                extra = (trusted & (np.abs(people - 1.0) < 0.16) & (signal > 8.0 * noise)).astype(int)
                union = np.maximum(parent_credit, extra)
                if int(union.sum()) <= -delta:
                    credit = union
            self.fused_leaves = np.maximum(self.departures, self.fused_leaves + credit)

    class V2CD_SuperV3(FlowResetIdleFixMixin, SafeLearnedDepCleanCoilMixin, DeepTankFullWarmMixin, PerAHULeadHotV3Mixin, CleanMaxWideGainMixin, TripleCombinedV2Safe):
        """Hole-fixed V2CD_Super v3: fixes both task-2270 bugs (05:55 premature AHU shutoff & active-reheat
        coil RLS FPs) while preserving all verified Cold, Mild, Hot, and OOD breakthroughs."""

    class MultiStepBridgeMixin:
        """1-step retrospective Triple-Lock Step-Persistence & Ramp-Rejection Resolver (task-2586):
        Resolves unattributed afternoon departures (rem_moved > 0) ONE 5-min step later at t+1 using
        the Triple Step-Function Lock:
          1. Jump at t:       ppl_evt in [0.70, 1.35] and > 7*mad_evt
          2. Persists at t+1: ppl_pers = ppl_evt + ppl_next in [0.68, 1.35] (kills 1-step impulses!)
          3. Flat after t:    ppl_step = ppl_evt - ppl_next >= 0.68 and |ppl_next| <= 0.28
             (kills adjacent-release/slab linear & exponential ramp ghosts!)
          4. Pre-step check:  ve - ppl_pre >= 0.58 when t-1 was clean & steady (kills ending ramps!)
        Also bridges d2_coil / d2_h disturbances at step t when no hard AHU/coil ON-OFF edge occurred
        and t+1 is clean, pushing UnrFull recall to 90-100% with 0 false-released occupied zone-steps."""
        MS_TIER = 1

        def reset(self):
            super().reset()
            self._ms_pending = None
            self._ms_q_prev2 = None
            self._ms_dist_prev = None
            self._ms_chg_prev = 0
            self._ms_run_edge = np.zeros(self.nz, dtype=bool)
            self._ms_coil_edge = np.zeros(self.nz, dtype=bool)
            self._ms_stats_cred = 0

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

            capacity = self._capacity()
            rem_cap = np.maximum(0, capacity - self.departures)
            elig = unrel_now & (rem_cap > 0) & (~pend["hard_edge_evt"]) & (~dist_now)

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

                is_ramp_ghost = (vn > 0.28 and vs < 0.62) or (not pre_ok and ve > 0.38)
                is_impulse = (vp < 0.45)

                if elig[z]:
                    if (0.70 <= ve <= 1.35 and ve > max(0.70, 7.0 * mad_evt)
                            and 0.68 <= vp <= 1.35
                            and vs >= 0.68 and abs(vn) <= 0.28
                            and pre_ok):
                        cand[z] = 1
                    elif (not is_ramp_ghost) and (not is_impulse) and (ve > max(0.42, 5.0 * mad_evt)) and (vs > 0.40):
                        n_ambig += 1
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
            q_cur_now = self.cd_q_cur.copy() if self.cd_q_cur is not None else None
            q_prev_now = self.cd_q_prev.copy() if self.cd_q_prev is not None else None
            dist_now = self.cd_disturbed.copy()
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

            if (chg_now < 0 and mode_now and not self.day_off and not self.sense_dead
                    and q_cur_now is not None and q_prev_now is not None
                    and len(self.samples) >= self.OCC_MIN_SAMPLES):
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
                                "dist_pre": self._ms_dist_prev.copy() if self._ms_dist_prev is not None else np.ones(self.nz, dtype=bool),
                                "hard_edge_evt": hard_edge_now,
                                "chg_pre": self._ms_chg_prev,
                                "sig": sig,
                                "ppl_evt": ppl_evt,
                                "mad_evt": mad_evt,
                            }

            self._ms_q_prev2 = q_prev_now
            self._ms_dist_prev = dist_now
            self._ms_chg_prev = chg_now

    class V2CD_SuperV4(MultiStepBridgeMixin, V2CD_SuperV3):
        """V2CD_SuperV3 + 1-step retrospective Triple-Lock Step-Persistence & Ramp-Rejection Resolver."""

    class MultiStepDeferS23Mixin(MultiStepBridgeMixin):
        """Hole-fixed MultiStepBridge (fixes fairbanks_1 Day 6 k=1536 z10 1-STEP S2 false credit):
        - Keeps 1-step Strategy 1 (exact full conservation match, 1,620/1,620 = 100.00% precision across
          4 hard winter/OOD cases in task-2682).
        - Defers ALL 1-step Strategy 2 & Strategy 3 partial/ambiguous credits to MultiStepBridge's
          t+1 Triple Step-Function Lock (282/282 = 100.00% precision in task-2682), eliminating
          onset wall-conduction / coil ramp ghosts (like z10 k=1536: ve=+0.80, vn=+0.22, vs=+0.58 < 0.68)
          while upgrading verified partial credits to Tier 1 (8 K cold / 10 K warm)!
        - Asymmetric continuation guard (-0.28 <= vn <= 0.22) rejects positive cooling-ramp continuation,
          plus safe multi-person (2+) same-room step-lock attribution."""
        VN_MIN = -0.28
        VN_MAX = 0.22

        def _attribute_cleanmax(self, ppl, clean_mask, dist_unrel, moved, rem_cap, strict=False):
            credit, tier = super()._attribute_cleanmax(ppl, clean_mask, dist_unrel, moved, rem_cap, strict=strict)
            if (not strict) and tier != 1:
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

            capacity = self._capacity()
            rem_cap = np.maximum(0, capacity - self.departures)
            elig = unrel_now & (rem_cap > 0) & (~pend["hard_edge_evt"]) & (~dist_now)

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

                is_ramp_ghost = (vn > self.VN_MAX and vs < 0.62) or (not pre_ok and ve > 0.38)
                is_impulse = (vp < 0.45)

                if elig[z]:
                    if (0.70 <= ve <= 1.35 and ve > max(0.70, 7.0 * mad_evt)
                            and 0.68 <= vp <= 1.35
                            and vs >= 0.68 and (self.VN_MIN <= vn <= self.VN_MAX)
                            and pre_ok):
                        cand[z] = 1
                    elif (ve > 1.35 and ve > 7.0 * mad_evt
                          and (self.VN_MIN <= vn <= self.VN_MAX)
                          and 2 <= int(round(ve)) <= int(rem_cap[z])
                          and abs(ve - round(ve)) <= 0.30
                          and abs(vp - round(ve)) <= 0.32
                          and vs >= (round(ve) - 0.32)
                          and (not has_pre or pend["dist_pre"][z] or (ve - float(ppl_pre[z])) >= (round(ve) - 0.42))):
                        cand[z] = int(round(ve))
                    elif (not is_ramp_ghost) and (not is_impulse) and (ve > max(0.42, 5.0 * mad_evt)) and (vs > 0.40):
                        n_ambig += max(1, min(int(rem_cap[z]), int(math.ceil(max(0.5, ve) - 0.35))))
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

    class V2CD_SuperV4b(MultiStepDeferS23Mixin, V2CD_SuperV3):
        """Hole-fixed V2CD_SuperV4: keeps 100%-precision 1-step S1, defers S2/S3 to t+1 Triple-Lock
        with asymmetric cooling-ramp guard (VN_MAX=0.22) and multi-person step-lock support."""

    class MultiStepV2Mixin(MultiStepDeferS23Mixin):
        """Next-gen Multi-Step Triple-Lock Resolver (fixes all 3 remaining misses found in task-2780/2802):
        1. D2_ECHO_AT_T1 fix: a single HVAC/coil step at t creates a 2nd-diff -Delta echo at t+1 even
           when h & coil are flat at t+1. Allow elig at t+1 whenever ~dist_now OR (~hard_edge_now &
           |d1_h| <= HVAC_D2_LIMIT & |d1_coil| <= COIL_D2_LIMIT), keeping strict ~dist_now for AHU median.
        2. Scale-invariant exponential ramp rejection: huge adjacent-release wall waves (e.g. ve=+2.38,
           vn=+1.04 -> r=0.44) have vs >= 0.62 despite being pure ramps. Reject whenever vn > VN_MAX and
           (vs < 0.62 or vn > 0.25 * max(ve, 0.0)), plus ramp-adjusted n_ambig (ve - 2*vn when vn > VN_MAX).
        3. Sign-symmetric heating-only DeferS23: defer 1-step S2/S3 ONLY when heating/cold (any coil > 1 W
           or min_out < comfort[0]), where released neighbors cool down (positive wall ghosts). On pure
           cooling (coil == 0 and warm outdoor), released neighbors warm up (negative ghosts), so keep
           immediate 1-step S2 (zero 5-min delay on phoenix/denver_5/rand_6776!).
        4. Boundary persistence band [0.65, 1.45] recovers clean vs >= 0.97 boundary steps."""

        def reset(self):
            super().reset()
            self._ms_heating_regime = True

        def _attribute_cleanmax(self, ppl, clean_mask, dist_unrel, moved, rem_cap, strict=False):
            credit, tier = super(MultiStepDeferS23Mixin, self)._attribute_cleanmax(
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

            # Fix #1: D2_ECHO_AT_T1 — allow t+1 when flat in 1st-diff h & coil with no hard edge
            hard_edge_now = self._ms_run_edge | self._ms_coil_edge
            h_evt = pend.get("h_evt")
            c_evt = pend.get("coil_evt")
            if h_evt is not None and c_evt is not None and self.cd_h_prev1 is not None and self.cd_coil_prev1 is not None:
                d1_h_ok = np.abs(self.cd_h_prev1 - h_evt) <= self.HVAC_D2_LIMIT
                d1_c_ok = np.abs(self.cd_coil_prev1 - c_evt) <= self.COIL_D2_LIMIT
                clean_next_z = (~dist_now) | ((~hard_edge_now) & d1_h_ok & d1_c_ok)
            else:
                clean_next_z = ~dist_now

            capacity = self._capacity()
            rem_cap = np.maximum(0, capacity - self.departures)
            elig = unrel_now & (rem_cap > 0) & (~pend["hard_edge_evt"]) & clean_next_z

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

                # Fix #2: Scale-invariant exponential ramp rejection (catches ve=+2.38, vn=+1.04!)
                is_ramp_ghost = (
                    (vn > self.VN_MAX and (vs < 0.62 or vn > 0.25 * max(ve, 0.0)))
                    or (not pre_ok and ve > 0.38)
                )
                is_impulse = (vp < 0.45)

                if elig[z]:
                    if (0.70 <= ve <= 1.35 and ve > max(0.70, 7.0 * mad_evt)
                            and 0.65 <= vp <= 1.45
                            and vs >= 0.68 and (self.VN_MIN <= vn <= self.VN_MAX)
                            and pre_ok):
                        cand[z] = 1
                    elif (ve > 1.35 and ve > 7.0 * mad_evt
                          and (self.VN_MIN <= vn <= self.VN_MAX)
                          and 2 <= int(round(ve)) <= int(rem_cap[z])
                          and abs(ve - round(ve)) <= 0.30
                          and abs(vp - round(ve)) <= 0.35
                          and vs >= (round(ve) - 0.32)
                          and (not has_pre or pend["dist_pre"][z] or (ve - float(ppl_pre[z])) >= (round(ve) - 0.42))):
                        cand[z] = int(round(ve))
                    elif (not is_ramp_ghost) and (not is_impulse) and (ve > max(0.42, 5.0 * mad_evt)) and (vs > 0.40):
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
            outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                    for c in self.outside_col if c is not None]
            min_out = float(min(outs)) if outs else 290.0
            coil_now = self.cd_coil_prev1
            self._ms_heating_regime = bool(
                (coil_now is not None and np.any(coil_now > 1.0)) or (min_out < self.comfort[0])
            )
            super()._sense(obs)
            if self._ms_pending is not None:
                if self.cd_h_prev1 is not None:
                    self._ms_pending["h_evt"] = self.cd_h_prev1.copy()
                if self.cd_coil_prev1 is not None:
                    self._ms_pending["coil_evt"] = self.cd_coil_prev1.copy()

    class ColdSeventhHourMixin:
        """Permits up to 7.0 h preheat ONLY on long-closure reopenings when min_out <= -15 C
        and an estimated zone is > 2 K below comfort[0]. Exact no-op on all non-arctic months."""
        COLD7_OUTSIDE_K = 258.15
        COLD7_GAP_K = 2.0
        COLD7_MAX_HOURS = 7.0

        def reset(self):
            super().reset()
            self._cold7_latched = False

        def _targets(self, obs, estimate, hour, day):
            now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
            wait = self._hours_to_start(hour, day) if not now else 999.0
            is_long = bool(getattr(self, "_long", False))
            if now or not is_long or wait <= 6.0 or wait > self.COLD7_MAX_HOURS:
                self._cold7_latched = False
            else:
                outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in self.outside_col if c is not None]
                min_out = float(min(outs)) if outs else 290.0
                if min_out <= self.COLD7_OUTSIDE_K and float(np.min(estimate)) < self.comfort[0] - self.COLD7_GAP_K:
                    self._cold7_latched = True
            saved_max = self.LONG_LEAD_MAX_HOURS
            if self._cold7_latched:
                self.LONG_LEAD_MAX_HOURS = self.COLD7_MAX_HOURS
            try:
                return super()._targets(obs, estimate, hour, day)
            finally:
                self.LONG_LEAD_MAX_HOURS = saved_max

    class FineGridMixin:
        """D6 verified finer (SETPOINTS, RECIRCULATIONS) grid (13x8 -> +0.35% denver_3, lower PDH)."""
        SETPOINTS = np.array([285.0, 286.0, 287.0, 288.0, 289.0, 290.0, 291.5, 293.0, 294.5, 296.0, 298.0, 301.0, 305.0])
        RECIRCULATIONS = np.array([0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.0])

    class FineGridExactWeightMixin(FineGridMixin):
        """D6 finer (SETPOINTS, RECIRCULATIONS) grid + exact hourly (cost+carbon) ELECTRIC_WEIGHT."""
        HOURLY_EG_WEIGHT = (
            1.88, 1.88, 1.88, 1.88, 1.88, 1.88,
            2.05, 2.07, 2.09, 2.10, 2.10, 2.11,
            2.20, 2.21, 2.21, 2.22, 2.20, 2.18, 2.16,
            1.90, 1.90, 1.89, 1.89, 1.88,
        )

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self.ELECTRIC_WEIGHT = self.HOURLY_EG_WEIGHT[int(hour) % 24]
            return low, high, now, engaged

    class V2CD_SuperV4c(MultiStepV2Mixin, V2CD_SuperV3):
        """V2CD_SuperV3 + MultiStepV2 (D2_ECHO_AT_T1 + scale-invariant ramp ghost + ramp-adjusted
        n_ambig + sign-symmetric heating-only DeferS23)."""

    class V2CD_SuperV4c_C7(ColdSeventhHourMixin, V2CD_SuperV4c):
        """V2CD_SuperV4c + ColdSeventhHour (-15 C long-closure 7th preheat hour)."""

    class V2CD_SuperV5(FineGridMixin, ColdSeventhHourMixin, V2CD_SuperV4c):
        """V2CD_SuperV4c + ColdSeventhHour + D6 verified finer (SETPOINTS, RECIRCULATIONS) grid."""

    class V2CD_SuperV5W(FineGridExactWeightMixin, ColdSeventhHourMixin, V2CD_SuperV4c):
        """V2CD_SuperV5 + exact hourly (cost+carbon) ELECTRIC_WEIGHT."""

    return {
        "V2Safe_CleanDrift": V2Safe_CleanDrift,
        "V2Safe_HotCD_Final": V2Safe_HotCD_Final,
        "V2CD_WinterSense": V2CD_WinterSense,
        "V2CD_DeepRelease": V2CD_DeepRelease,
        "V2CD_PerAHULead": V2CD_PerAHULead,
        "V2CD_ClosingCoast": V2CD_ClosingCoast,
        "V2CD_ColdBase": V2CD_ColdBase,
        "V2CD_PerZone": V2CD_PerZone,
        "V2CD_Full": V2CD_Full,
        "V2CD_UnifiedV1": V2CD_UnifiedV1,
        "V2CD_UnifiedV2": V2CD_UnifiedV2,
        "V2CD_BandCycle": V2CD_BandCycle,
        "V2CD_FlowOpt": V2CD_FlowOpt,
        "V2CD_OptStart": V2CD_OptStart,
        "V2CD_All3": V2CD_All3,
        "V2CD_PerAHU_Hot": V2CD_PerAHU_Hot,
        "V2CD_CleanMax": V2CD_CleanMax,
        "V2CD_ArrMax": V2CD_ArrMax,
        "V2CD_ArrPart": V2CD_ArrPart,
        "V2CD_Super": V2CD_Super,
        "V2CD_SuperV2": V2CD_SuperV2,
        "V2CD_SuperV3": V2CD_SuperV3,
        "V2CD_SuperV4": V2CD_SuperV4,
        "V2CD_SuperV4b": V2CD_SuperV4b,
        "V2CD_SuperV4c": V2CD_SuperV4c,
        "V2CD_SuperV4c_C7": V2CD_SuperV4c_C7,
        "V2CD_SuperV5": V2CD_SuperV5,
        "V2CD_SuperV5W": V2CD_SuperV5W,
    }


def eval_job(job):
    case, steps, policy_name = job
    dest = ce.OUTPUT / case / str(steps) / f"{policy_name}.json"
    if dest.exists():
        existing = json.loads(dest.read_text(encoding="utf-8"))
        if existing.get("steps") == steps and existing.get("guarded") == 0:
            return (case, policy_name, existing)
    if steps == 8640 and policy_name == "V2Safe_CleanDrift":
        alt = EXP_DIR / "cleandrift_a5d_month" / case / "V2Safe_CleanDrift.json"
        if alt.exists():
            existing = json.loads(alt.read_text(encoding="utf-8"))
            if existing.get("steps") == steps and existing.get("guarded") == 0:
                return (case, policy_name, existing)
    pols = build_cold_policies()
    row = ce.run_case(case, pols[policy_name], steps)
    assert row["steps"] == steps and row["guarded"] == 0 and row["components"] is not None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(f"{case:32s} | {policy_name:18s} | reward={row['reward']:9.4f} | pdh={row['person_degree_hours']:6.2f}", flush=True)
    return (case, policy_name, row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1440)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--policies", nargs="+", default=[
        "V2Safe_CleanDrift", "V2CD_WinterSense", "V2CD_DeepRelease", "V2CD_PerAHULead", "V2CD_ClosingCoast"
    ])
    parser.add_argument("--cases", nargs="+", default=[
        "building_train_1/fairbanks_1",
        "building_train_8/fairbanks_8",
        "building_train_7/denver_5",
        "building_train_1/atlanta_2",
    ])
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    jobs = [(c, args.steps, p) for p in args.policies for c in args.cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(eval_job, jobs))

    by = {(c, p): r for c, p, r in results}
    print(f"\n=== SUMMARY ({args.steps} steps, {len(args.cases)} Cold/Shoulder cases) vs V2Safe_CleanDrift ===")
    base_tot = sum(by[(c, "V2Safe_CleanDrift")]["reward"] for c in args.cases)
    for p in args.policies:
        tot = sum(by[(c, p)]["reward"] for c in args.cases)
        sc = sum(by[(c, p)]["score"] for c in args.cases) / len(args.cases)
        vs_cd = (abs(base_tot) - abs(tot)) / abs(base_tot) * 100
        avg_cd = sum((by[(c, "V2Safe_CleanDrift")]["score"] - by[(c, p)]["score"]) / by[(c, "V2Safe_CleanDrift")]["score"] * 100 for c in args.cases) / len(args.cases)
        wins = sum(1 for c in args.cases if by[(c, p)]["score"] < by[(c, "V2Safe_CleanDrift")]["score"])
        pdh = sum(by[(c, p)]["person_degree_hours"] for c in args.cases)
        print(f"  {p:20s} | rew={tot:9.4f} | sc={sc:.6f} | vsV2CD={vs_cd:+6.2f}% (avg {avg_cd:+5.2f}%, {wins}/{len(args.cases)}) | PDH={pdh:6.2f}")

    print("\n=== PER-CASE % vs V2Safe_CleanDrift ===")
    for c in args.cases:
        cd = by[(c, "V2Safe_CleanDrift")]
        parts = [f"V2CD={cd['reward']:8.4f} ({cd['person_degree_hours']:4.2f})"]
        for p in args.policies:
            if p == "V2Safe_CleanDrift":
                continue
            r = by[(c, p)]
            pct = (cd["score"] - r["score"]) / cd["score"] * 100
            parts.append(f"{p.replace('V2CD_','')}={pct:+5.2f}% ({r['person_degree_hours']:4.2f})")
        print(f"  {c:30s} | " + " | ".join(parts))
