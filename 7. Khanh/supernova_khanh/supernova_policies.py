"""SuperNova V5 mixins on top of FanAwareEconomizer.

All new code for this track is isolated inside `supernova_khanh/` and imports
the unmodified base classes from `base_fanaware.py`.
"""
import math

import numpy as np

from base_fanaware import FanAwareEconomizer, V2CD_SuperV3

# Exact reward-consistent hourly ELECTRIC_WEIGHT (1 / GAS_RATIO_HOURLY)
ELEC_WEIGHT_HOURLY = (
    1.966, 1.963, 1.964, 1.963, 1.965, 1.966, 2.072, 2.099,
    2.130, 2.142, 2.146, 2.148, 2.242, 2.248, 2.252, 2.256,
    2.239, 2.206, 2.183, 1.992, 1.987, 1.981, 1.975, 1.971,
)


class ClockStateV5:
    """Shared schedule and thermal state cached once per step in `_targets`."""

    def reset(self):
        super().reset()
        self._sn_now = False
        self._sn_engaged = False
        self._sn_hour = 0.0
        self._sn_wait = 99.0
        self._sn_max_sf = 0.0
        self._sn_count = 0.0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self._sn_now = bool(now)
        self._sn_engaged = bool(engaged)
        self._sn_hour = float(hour)
        self._sn_wait = self._hours_to_start(hour, day) if not now else 0.0
        self._sn_max_sf = float(np.max(np.maximum(low - estimate, 0.0))) if engaged else 0.0
        cnt = float(obs[self.count_col]) if self.count_col is not None else float(self.nz)
        self._sn_count = cnt if (np.isfinite(cnt) and cnt > 0.0) else 0.0
        return low, high, now, engaged


class SmartBoilerV5(ClockStateV5):
    """Float32-safe tight pump pressure + post-close/starvation/end-of-day boiler control.

    Preserves HOT_WATER_ACTIVE during occupied non-draining hours when heat_clock < 24
    so simultaneous cooling+reheat scenarios never experience coil starvation.
    """

    DRAIN_MINUTES = 45.0
    PUMP_SAFETY_FACTOR = 1.005

    def _decide(self, obs):
        action = super()._decide(obs)
        cont = action["continuous_action"]
        disc = action["discrete_action"]

        # A. Float32-safe tight water pump differential pressure reset
        if len(self.pressure_slot) > self.na and len(self.valve_slot):
            p_idx = self.pressure_slot[-1]
            old_p = float(0.5 * (float(cont[p_idx]) + 1.0) * 20.0)
            old_v = np.clip(0.5 * (cont[self.valve_slot].astype(float) + 1.0), 0.0, 1.0)
            flow_prod = old_v * math.sqrt(max(old_p, 0.0))
            max_fp = float(np.max(flow_prod)) if flow_prod.size else 0.0
            if max_fp <= 1e-10:
                cont[p_idx] = -1.0
                cont[self.valve_slot] = -1.0
                disc[-1] = 0
            elif old_p > 1e-4:
                target_p = min(old_p, max(1e-6, (max_fp ** 2) * self.PUMP_SAFETY_FACTOR))
                if target_p < old_p:
                    enc_p = np.float32(self._encode("differential_pressure_setpoint", target_p, 0.0, 20.0))
                    if 0.5 * (float(enc_p) + 1.0) * 20.0 < target_p:
                        enc_p = np.nextafter(enc_p, np.float32(np.inf))
                    new_p = float(0.5 * (float(enc_p) + 1.0) * 20.0)
                    if 0.0 < new_p < old_p:
                        des_v = flow_prod / math.sqrt(new_p)
                        if np.all(des_v <= 1.0):
                            enc_v = np.asarray(
                                self._encode("reheat_valve_percentage_command", des_v, 0.0, 1.0),
                                dtype=np.float32,
                            )
                            dec_v = 0.5 * (enc_v.astype(float) + 1.0)
                            enc_v = np.where(dec_v < des_v, np.nextafter(enc_v, np.float32(np.inf)), enc_v)
                            cont[p_idx] = np.clip(enc_p, -1.0, 1.0)
                            cont[self.valve_slot] = np.clip(enc_v, -1.0, 1.0)

        # B. Safe boiler water temperature setpoint (preserves smooth base_tw, fixes 3 defects)
        if self.water_slot and self.applied:
            w_idx = self.water_slot[0]
            info = self.act_norm.get("supply_water_temperature_setpoint", {})
            w_lo = float(info.get("min_native_value", 310.0))
            w_hi = float(info.get("max_native_value", 350.0))
            n_lo = float(info.get("min_normalized_value", -1.0))
            n_hi = float(info.get("max_normalized_value", 1.0))
            base_tw = w_lo + (float(cont[w_idx]) - n_lo) * (w_hi - w_lo) / max(n_hi - n_lo, 1e-9)

            conductance, supply, delivered, now_flag, _ = self.applied[-1]
            max_c = float(np.max(delivered)) if delivered.size else 0.0
            mins_left = (self.day_end - self._sn_hour) % 24.0 * 60.0 if now_flag else 999.0
            pump_p = (
                float(0.5 * (float(cont[self.pressure_slot[-1]]) + 1.0) * 20.0)
                if len(self.pressure_slot) > self.na
                else 0.0
            )
            dampers = (
                0.5 * (cont[self.damper_slot].astype(float) + 1.0)
                if len(self.damper_slot)
                else np.zeros(self.nz)
            )
            active = (delivered > 1.0) & (conductance > 0.0)
            heat_damper = float(np.max(np.where(active, dampers, 0.0))) if np.any(active) else 0.0
            outs = [
                self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                for c in self.outside_col
                if c is not None
            ]
            min_out = min(outs) if outs else 290.0

            t_w = base_tw
            if (not now_flag) and (not self._sn_engaged) and max_c <= 1.0:
                t_w = self.HOT_WATER_IDLE
            elif now_flag and 0.0 < mins_left <= self.DRAIN_MINUTES:
                if max_c <= 1.0:
                    t_w = self.HOT_WATER_IDLE
                else:
                    idx = int(np.argmax(delivered))
                    t_min = float(supply[idx]) + max_c / (self.COIL_WK * math.sqrt(20.0)) + 2.0
                    t_w = min(base_tw, float(np.clip(t_min, self.HOT_WATER_IDLE, self.HOT_WATER_BOOST)))
            elif self._sn_engaged and (now_flag or min_out < 278.15) and max_c > 1.0:
                if pump_p >= 11.0 or (heat_damper >= 0.90 and self._sn_max_sf >= 0.25):
                    self.boost_until = max(self.boost_until, self.k + 24)
                    t_w = self.HOT_WATER_BOOST
                elif self.k < self.boost_until:
                    t_w = max(base_tw, self.HOT_WATER_BOOST)

            if abs(t_w - base_tw) > 1e-6:
                cont[w_idx] = self._encode("supply_water_temperature_setpoint", t_w, 310.0, 350.0)
        return action


class ExactRewardFloorV5(ClockStateV5):
    """Reward-exact hourly electricity weight and comfort weight floored at >= 30,000 W/K."""

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        saved_w = self.COMFORT_W_PER_K
        saved_e = self.ELECTRIC_WEIGHT
        h = int((self._sn_hour + 1e-5) % 24.0)
        self.ELECTRIC_WEIGHT = ELEC_WEIGHT_HOURLY[h]
        if self._sn_now and self._sn_count > 0.0:
            cap = float(self._capacity()) if self.peak > 0 else 1.0
            w_ex = (
                110500.0
                * (float(self.na) / max(1.0, self._sn_count))
                * min(cap, max(1.0, self._sn_count / max(1.0, float(self.nz))))
            )
            max_dev = float(np.max(np.maximum(self.comfort[0] - temp, temp - self.comfort[1])))
            if max_dev > 4.0:
                w_ex *= 1.0 + 0.5 * (max_dev - 4.0)
            self.COMFORT_W_PER_K = float(np.clip(max(saved_w, w_ex), saved_w, 350000.0))
        try:
            return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        finally:
            self.COMFORT_W_PER_K = saved_w
            self.ELECTRIC_WEIGHT = saved_e


class FastHolidayV5(ClockStateV5):
    """Stop conditioning an empty building on federal holidays via Bayesian arrival likelihood."""

    def reset(self):
        super().reset()
        self._hol_workdays_seen = 0
        self._hol_min_arr_h = 99.0
        self._hol_day_had_occ = False
        self._hol_was_now = False

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        elapsed = (hour - self.day_start) % 24.0
        if now and not self._hol_was_now:
            self._hol_day_had_occ = False
        self._hol_was_now = bool(now)

        if now and self.count_col is not None:
            cnt = float(obs[self.count_col])
            if np.isfinite(cnt) and cnt > 0.0 and not self._hol_day_had_occ:
                self._hol_day_had_occ = True
                self._hol_workdays_seen += 1
                self._hol_min_arr_h = min(self._hol_min_arr_h, elapsed)
            elif engaged and np.isfinite(cnt) and cnt == 0.0:
                eff_start = max(0.0, self._hol_min_arr_h - 0.15) if self._hol_workdays_seen >= 1 else 0.0
                if elapsed >= eff_start + 0.32:
                    people = max(float(self.peak), float(self.nz))
                    p_zero = (35.0 / 36.0) ** (people * max(1.0, (elapsed - eff_start) * 12.0))
                    if p_zero < 0.001:
                        return (
                            np.full(self.nz, self.comfort[0] - self.SETBACK_COLD),
                            np.full(self.nz, self.comfort[1] + self.SETBACK_WARM),
                            now,
                            False,
                        )
        return low, high, now, engaged


class AdaptiveHotPreCoolV5(ClockStateV5):
    """Adaptive pre-opening lead on hot mornings to prevent 06:05 overheating spikes."""

    def reset(self):
        super().reset()
        self._hot_lead_h = 0.42
        self._hot_checked = True
        self._hot_was_now = False

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and not self._hot_was_now:
            self._hot_checked = False
        self._hot_was_now = bool(now)
        if now and not self._hot_checked and (hour - self.day_start) % 24.0 >= 0.16:
            self._hot_checked = True
            hot_miss = float(np.max(estimate - self.comfort[1]))
            if hot_miss > 0.25:
                self._hot_lead_h = min(1.00, self._hot_lead_h + 0.12)
            elif hot_miss <= 0.0 and self._hot_lead_h > 0.42:
                self._hot_lead_h = max(0.42, self._hot_lead_h - 0.03)
        if not now:
            wait = self._hours_to_start(hour, day)
            outs = [
                self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                for c in self.outside_col
                if c is not None
            ]
            mean_out = float(np.mean(outs)) if outs else 290.0
            if mean_out > self.comfort[1] and float(np.min(estimate)) > self.comfort[0] + 0.5:
                hot_gap = float(np.max(np.maximum(0.0, estimate - (self.comfort[1] - self.BASE_MARGIN))))
                need_h = max(self._hot_lead_h, min(0.95, 0.30 + 0.10 * hot_gap))
                if 0.42 < wait <= need_h and hot_gap > 1.8:
                    steps_left = max(1.0, wait * 12.0 - 2.0)
                    margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
                    c_hi = self.comfort[1] - margin
                    high = np.maximum(c_hi, estimate - np.maximum(0.0, estimate - c_hi) / steps_left)
                    low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                    engaged = True
        return low, high, now, engaged


class DeeperEconV5(ClockStateV5):
    """Extend ForecastEconomizer pre-dawn free cooling window to 02:30 when daytime load is high."""

    def _targets(self, obs, estimate, hour, day):
        res = super()._targets(obs, estimate, hour, day)
        if (not res[2]) and (1.5 < self._sn_wait <= 3.5):
            day_peak = self.cooling_profile[10:18].max(axis=0)
            if float(np.max(day_peak)) >= 2.2:
                self.store_cooling = True
                self.next_load = np.maximum(self.next_load, day_peak)
        return res


class AggressiveSafeEconV5:
    """Relax FanAwareEconomizer's compressor > fan veto to 0.45 * fan while preserving true fan EMA."""

    ECON_FAN_RATIO = 0.45

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        key = int(group[0])
        had_key = key in self.occupied_power
        orig_fan, orig_comp = self.occupied_power.get(key, (0.0, 0.0))
        if had_key:
            self.occupied_power[key] = (orig_fan * self.ECON_FAN_RATIO, orig_comp)
        try:
            plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        finally:
            if self.record_cooling and key in self.occupied_power:
                new_fan, new_comp = self.occupied_power[key]
                delta = new_fan - self.power_decay * (orig_fan * self.ECON_FAN_RATIO)
                self.occupied_power[key] = (max(0.0, self.power_decay * orig_fan + delta), new_comp)
            elif had_key:
                self.occupied_power[key] = (orig_fan, orig_comp)
        return plan


class CleanOccV5:
    """Zero-false-release Pigeonhole elimination for single unresolved disturbed zones."""

    def _attribute_cleanmax(self, ppl, clean_mask, dist_unrel, moved, rem_cap, strict=False):
        credit, tier = super()._attribute_cleanmax(ppl, clean_mask, dist_unrel, moved, rem_cap, strict=strict)
        rem_m = moved - int(credit.sum())
        if rem_m == 1 and int(dist_unrel.sum()) == 1 and int(clean_mask.sum()) >= 4:
            mad = 1.4826 * float(np.median(np.abs(ppl[clean_mask])))
            rem_cm = clean_mask & (credit == 0)
            if mad < 0.10 and int(rem_cm.sum()) >= 4 and float(np.max(ppl[rem_cm])) < 0.22:
                z_star = int(np.flatnonzero(dist_unrel)[0])
                if rem_cap[z_star] >= 1 and 0.55 <= float(ppl[z_star]) <= 2.2:
                    credit = credit.copy()
                    credit[z_star] += 1
                    self.stats["pigeon_dep"] = self.stats.get("pigeon_dep", 0) + 1
                    return credit, (1 if tier == 1 else 2)
        return credit, tier


class MildColdLateBlastV5(ClockStateV5):
    """Surgically gated Pontryagin late-blast pre-heat for regular moderate cold mornings only."""

    MILD_OUT_FLOOR_K = 263.15
    MILD_MAX_GAP_K = 4.5
    MILD_SAFETY_INIT = 1.60

    def reset(self):
        super().reset()
        self._mb_scale = np.full(max(1, self.na), self.MILD_SAFETY_INIT, dtype=float)
        self._mb_delayed = np.zeros(max(1, self.na), dtype=bool)
        self._mb_checked = True
        self._mb_was_now = False
        self._mb_ahu = {int(g[0]): a for a, g in enumerate(self.members) if g.size}

    def _targets(self, obs, estimate, hour, day):
        res = super()._targets(obs, estimate, hour, day)
        now = res[2]
        if now and not self._mb_was_now:
            self._mb_checked = False
        self._mb_was_now = bool(now)
        if now and (not self._mb_checked) and (hour - self.day_start) % 24.0 >= 0.16:
            self._mb_checked = True
            for a, group in enumerate(self.members):
                if not group.size or not self._mb_delayed[a]:
                    continue
                cold_miss = max(0.0, float(np.max(self.comfort[0] - estimate[group])))
                if cold_miss > 0.15:
                    self._mb_scale[a] = min(2.8, self._mb_scale[a] * 1.25)
                elif cold_miss <= 0.0:
                    self._mb_scale[a] = max(1.10, self._mb_scale[a] * 0.96)
            self._mb_delayed[:] = False
        return res

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if (
            engaged
            and (not self._sn_now)
            and (not getattr(self, "_long", False))
            and self.MILD_OUT_FLOOR_K <= outside < self.comfort[0] - 4.0
            and self._sn_wait > 0.08
        ):
            a = self._mb_ahu.get(int(group[0]), 0)
            steps_left = self._sn_wait * 12.0
            gain = self.gain[group]
            tie = self.coupling[group]
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise[group], self.BASE_MARGIN, self.MAX_MARGIN)
            target_lo = self.comfort[0] + margin
            gap = np.maximum(0.0, target_lo - temp)
            max_gap = float(np.max(gap))
            if 0.05 < max_gap <= self.MILD_MAX_GAP_K:
                w_eff = min(self.HOT_WATER_BOOST, max(water, 332.0))
                hot = min(self.DISCHARGE_LIMIT, w_eff)
                full_hi = self.AIR_WK * max_flow
                sup_est = 0.7 * float(np.mean(temp)) + 0.3 * outside
                w_cap = self.COIL_WK * math.sqrt(20.0) * max(w_eff - sup_est, 1.0)
                q_cap = np.minimum(
                    full_hi * np.maximum(hot - target_lo, 5.0),
                    w_cap - full_hi * 0.1 * np.maximum(target_lo - sup_est, 0.0),
                )
                pull = load + tie * (mass - 0.5 * (temp + target_lo))
                q_net = np.maximum(200.0, q_cap + pull)
                dT_step = np.maximum(0.05, gain * q_net / 1.45)
                max_need = float(np.max((gap / dT_step) * self._mb_scale[a] + 1.5))
                if steps_left > max_need + 1.0:
                    self._mb_delayed[a] = True
                    return {
                        "run": 0,
                        "pressure": 0.0,
                        "setpoint": 305.0,
                        "recirc": self.RECIRCULATION_CAP,
                        "damper": np.full(group.size, self.DAMPER_FLOOR),
                        "conductance": np.zeros(group.size),
                        "supply": np.full(group.size, outside),
                        "coil": np.zeros(group.size),
                        "miss": 0.0,
                    }
                sl = max(1.0, steps_left - 1.0)
                blast = np.where(temp < target_lo, np.minimum(target_lo, temp + (target_lo - temp) / sl), low)
                low = np.maximum(low, blast)
        return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)


class Abl_SmartBoiler(SmartBoilerV5, FanAwareEconomizer):
    pass


class Abl_ExactReward(ExactRewardFloorV5, FanAwareEconomizer):
    pass


class SN_CoreV5(
    CleanOccV5,
    AdaptiveHotPreCoolV5,
    FastHolidayV5,
    ExactRewardFloorV5,
    SmartBoilerV5,
    FanAwareEconomizer,
):
    pass


class SN_CoreV5_DeepEcon(DeeperEconV5, AggressiveSafeEconV5, SN_CoreV5):
    pass


class SN_CoreV5_MildBlast(MildColdLateBlastV5, SN_CoreV5):
    pass


class SN_MaxBreakthrough(MildColdLateBlastV5, DeeperEconV5, AggressiveSafeEconV5, SN_CoreV5):
    pass


POLICIES = {
    "Base_SuperV3": V2CD_SuperV3,
    "Base_FanAware": FanAwareEconomizer,
    "Abl_SmartBoiler": Abl_SmartBoiler,
    "Abl_ExactReward": Abl_ExactReward,
    "SN_CoreV5": SN_CoreV5,
    "SN_CoreV5_DeepEcon": SN_CoreV5_DeepEcon,
    "SN_CoreV5_MildBlast": SN_CoreV5_MildBlast,
    "SN_MaxBreakthrough": SN_MaxBreakthrough,
}
