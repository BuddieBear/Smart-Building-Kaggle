"""Trace-driven breakthrough v4 candidates on top of SCE_ArrivalCap_DualZero_S0."""

from __future__ import annotations

import math
import numpy as np
import breakthrough_experiments as be


SCE_ArrivalCap_DualZero_S0 = be.build_policies()["SCE_ArrivalCap_DualZero_S0"]


class MiddayNAMixin:
    """Release exact zero-exposure never-arrived rooms during midday arrival plateau before leaving."""

    MIDDAY_MIN_ELAPSED_H = 2.0
    MIDDAY_PLATEAU_STEPS = 6
    MIDDAY_COLD_K = 4.0
    MIDDAY_WARM_K = 5.0

    def reset(self):
        super().reset()
        self._mna_rel = np.zeros(self.nz, dtype=bool)
        self._mna_no_arr_steps = 0
        self.mna_triggers = 0

    def _sense(self, obs):
        prev_c1 = self.count_1
        super()._sense(obs)
        hour, _ = self._clock(obs)

        if self.sense_dead or self.count_1 is None:
            self._mna_no_arr_steps = 0
            self._mna_rel.fill(False)
            return

        count = int(round(self.count_1))
        if count == 0:
            self._mna_no_arr_steps = 0
            self._mna_rel.fill(False)
            return

        if prev_c1 is not None and (self.count_1 - prev_c1) > 0.0:
            self._mna_no_arr_steps = 0
            self._mna_rel.fill(False)
            return

        self._mna_no_arr_steps += 1
        self._mna_rel.fill(False)

        elapsed = (hour - self.day_start) % 24.0
        if (
            not self.leaving
            and not self.day_off
            and self._az_peak_today > 0
            and elapsed >= self.MIDDAY_MIN_ELAPSED_H
            and self._mna_no_arr_steps >= self.MIDDAY_PLATEAU_STEPS
        ):
            cap = self._capacity()
            m_today = self.nz * cap - self._az_peak_today
            if m_today <= 0:
                return
            deps = np.maximum(
                self.departures,
                np.maximum(
                    getattr(self, "confirmed_leaves", self.departures),
                    getattr(self, "verified_leaves", self.departures),
                ),
            )
            rel_parent = (
                self.released
                | (deps >= cap)
                | getattr(self, "heating_release", np.zeros(self.nz, dtype=bool))
            )
            unrel = ~rel_parent
            cand_na = (
                unrel
                & (deps == 0)
                & (self._az_cred == 0)
                & (self._az_exp_miss <= 1e-9)
                & (self._az_max_sig < 0.35)
            )
            c_idx = np.flatnonzero(cand_na)
            if c_idx.size > 0:
                max_by_cons = max(0, int(np.sum(unrel)) - int(math.ceil(count / max(1, cap))))
                limit = min(m_today, max_by_cons)
                if limit > 0:
                    self._mna_rel[c_idx[:limit]] = True

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged and not self.leaving and not self.day_off and np.any(self._mna_rel):
            mask = self._mna_rel & (~self.released)
            if np.any(mask):
                self.mna_triggers += int(np.sum(mask))
                low = np.where(mask, np.minimum(low, self.comfort[0] - self.MIDDAY_COLD_K), low)
                high = np.where(mask, np.maximum(high, self.comfort[1] + self.MIDDAY_WARM_K), high)
        return low, high, now, engaged


class ZeroCountCoastMixin:
    """Graduated band relaxation / early off when count == 0 during morning confirmation window."""

    ZC_TIER1_H = 0.25
    ZC_TIER2_H = 0.50
    ZC_SOFT_K1 = 0.15
    ZC_SOFT_K2 = 0.80
    ZC_ENABLE_EARLY_OFF = False

    def reset(self):
        super().reset()
        self.zc_triggers = 0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged:
            count = float(obs[self.count_col]) if self.count_col is not None else 1.0
            if np.isfinite(count) and count == 0.0:
                elapsed = (hour - self.day_start) % 24.0
                if self.ZC_ENABLE_EARLY_OFF and elapsed >= self.ZC_TIER2_H:
                    self.zc_triggers += 1
                    idle_lo = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                    idle_hi = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                    return idle_lo, idle_hi, now, False
                if elapsed >= self.ZC_TIER1_H:
                    self.zc_triggers += 1
                    low = np.minimum(low, self.comfort[0] - self.ZC_SOFT_K2)
                    high = np.maximum(high, self.comfort[1] + self.ZC_SOFT_K2)
                elif elapsed >= 0.0:
                    self.zc_triggers += 1
                    low = np.minimum(low, self.comfort[0] - self.ZC_SOFT_K1)
                    high = np.maximum(high, self.comfort[1] + self.ZC_SOFT_K1)
        return low, high, now, engaged


class DualPontryaginPreheatDrainMixin:
    """Symmetric heat+cool early preheat back-loading (0.40 K/h) + boiler night/drain shutoff."""

    HEAT_CURVE_K = 0.40
    COOL_CURVE_K = 0.40
    PREHEAT_SAFE_H = 0.35
    DRAIN_MIN = 15.0

    def reset(self):
        super().reset()
        self.dp_preheat_triggers = 0
        self.dp_drain_triggers = 0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self._dp_now = bool(now)
        self._dp_engaged = bool(engaged)
        self._dp_hour = float(hour)
        if not now and engaged:
            h2s = self._hours_to_start(hour, day)
            if self.PREHEAT_SAFE_H < h2s <= 2.5:
                span = min(h2s - self.PREHEAT_SAFE_H, 1.5)
                low = np.maximum(self.comfort[0] - 10.0, low - self.HEAT_CURVE_K * span)
                high = np.minimum(self.comfort[1] + 10.0, high + self.COOL_CURVE_K * span)
                self.dp_preheat_triggers += 1
        return low, high, now, engaged

    def _decide(self, obs):
        action = super()._decide(obs)
        if not getattr(self, "water_slot", None):
            return action
        dp_now = getattr(self, "_dp_now", False)
        dp_eng = getattr(self, "_dp_engaged", False)
        dp_hour = getattr(self, "_dp_hour", 0.0)
        rem_min = ((self.day_end - dp_hour) % 24.0) * 60.0

        shutoff_night = (not dp_now) and (not dp_eng)
        shutoff_drain = (
            dp_now
            and (0.0 < rem_min <= self.DRAIN_MIN)
            and (getattr(self, "_sat_mean_shortfall", 0.0) < 0.20)
        )
        if shutoff_night or shutoff_drain:
            self._phys_water_target = self.HOT_WATER_IDLE
            action["continuous_action"][self.water_slot[0]] = self._encode(
                "supply_water_temperature_setpoint", self.HOT_WATER_IDLE, 310.0, 350.0
            )
            self.dp_drain_triggers += 1
        return action


class V4_MiddayNA(MiddayNAMixin, SCE_ArrivalCap_DualZero_S0):
    pass


class V4_ZeroCountSoft(ZeroCountCoastMixin, SCE_ArrivalCap_DualZero_S0):
    ZC_ENABLE_EARLY_OFF = False


class V4_ZeroCount30m(ZeroCountCoastMixin, SCE_ArrivalCap_DualZero_S0):
    ZC_ENABLE_EARLY_OFF = True


class V4_DualPreheat40_Drain(DualPontryaginPreheatDrainMixin, SCE_ArrivalCap_DualZero_S0):
    pass


class V4_Stack_Safe(
    MiddayNAMixin,
    ZeroCountCoastMixin,
    DualPontryaginPreheatDrainMixin,
    SCE_ArrivalCap_DualZero_S0,
):
    ZC_ENABLE_EARLY_OFF = False


class V4_Stack_Full(
    MiddayNAMixin,
    ZeroCountCoastMixin,
    DualPontryaginPreheatDrainMixin,
    SCE_ArrivalCap_DualZero_S0,
):
    ZC_ENABLE_EARLY_OFF = True


def build_policies() -> dict[str, type]:
    return {
        "V4_MiddayNA": V4_MiddayNA,
        "V4_ZeroCountSoft": V4_ZeroCountSoft,
        "V4_ZeroCount30m": V4_ZeroCount30m,
        "V4_DualPreheat40_Drain": V4_DualPreheat40_Drain,
        "V4_Stack_Safe": V4_Stack_Safe,
        "V4_Stack_Full": V4_Stack_Full,
    }
