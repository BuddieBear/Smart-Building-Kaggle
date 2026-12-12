"""Core V6 upgrades layered on top of V5_PrechargeClean (0.011968)."""

from __future__ import annotations

import numpy as np
import core_v5 as cv5


V5_PrechargeClean = cv5.V5_PrechargeClean


class EoDDrainMixin:
    """Drop boiler water setpoint to 310 K in final DRAIN_MIN min before day_end to harvest tank heat."""

    DRAIN_MIN = 15.0

    def _targets(self, obs, estimate, hour, day):
        self._eod_hour = float(hour)
        return super()._targets(obs, estimate, hour, day)

    def _decide(self, obs):
        action = super()._decide(obs)
        if not getattr(self, "water_slot", None):
            return action
        if getattr(self, "_pc_now", False):
            rem_min = ((self.day_end - getattr(self, "_eod_hour", 0.0)) % 24.0) * 60.0
            if 0.0 < rem_min <= self.DRAIN_MIN and getattr(self, "_sat_mean_shortfall", 0.0) < 0.20:
                self._phys_water_target = 310.0
                action["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", 310.0, 310.0, 350.0
                )
        return action


class PrechargePreheatTuneMixin:
    """Optional symmetric cooling pre-cool back-loading on top of AdaptivePontryaginPreheatMixin."""

    COOL_CURVE_K = 0.0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not now and engaged and self.COOL_CURVE_K > 0.0:
            h2s = self._hours_to_start(hour, day)
            if self.PREHEAT_SAFE_H < h2s <= 2.5:
                k_eff = self.COOL_CURVE_K / max(1.0, float(getattr(self, "lead_scale", 1.0)))
                span = min(h2s - self.PREHEAT_SAFE_H, 1.5)
                high = np.minimum(self.comfort[1] + 10.0, high + k_eff * span)
        return low, high, now, engaged


class LateFinishMixin:
    """Gently relax target in 05:42-05:55 window on fast/normal buildings so arrival finishes near 05:55."""

    FINISH_SHIFT_K = 0.35
    MAX_LEAD_SCALE = 1.25

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not now and engaged:
            h2s = self._hours_to_start(hour, day)
            ls = float(getattr(self, "lead_scale", 1.0))
            if 0.08 < h2s <= 0.30 and ls <= self.MAX_LEAD_SCALE:
                shift = self.FINISH_SHIFT_K * ((h2s - 0.08) / 0.22)
                low = np.maximum(self.comfort[0] - 10.0, low - shift)
                high = np.minimum(self.comfort[1] + 10.0, high + shift)
        return low, high, now, engaged


class V6_EoDDrain(EoDDrainMixin, V5_PrechargeClean):
    pass


class V6_Preheat85(EoDDrainMixin, V5_PrechargeClean):
    PREHEAT_CURVE_K = 0.85
    PREHEAT_SAFE_H = 0.30


class V6_Preheat105(EoDDrainMixin, V5_PrechargeClean):
    PREHEAT_CURVE_K = 1.05
    PREHEAT_SAFE_H = 0.30


class V6_DualCool50(PrechargePreheatTuneMixin, EoDDrainMixin, V5_PrechargeClean):
    PREHEAT_CURVE_K = 0.85
    PREHEAT_SAFE_H = 0.30
    COOL_CURVE_K = 0.50


class V6_LateFinish(LateFinishMixin, PrechargePreheatTuneMixin, EoDDrainMixin, V5_PrechargeClean):
    PREHEAT_CURVE_K = 0.85
    PREHEAT_SAFE_H = 0.30
    COOL_CURVE_K = 0.50


def build_policies() -> dict[str, type]:
    return {
        "V6_EoDDrain": V6_EoDDrain,
        "V6_Preheat85": V6_Preheat85,
        "V6_Preheat105": V6_Preheat105,
        "V6_DualCool50": V6_DualCool50,
        "V6_LateFinish": V6_LateFinish,
    }
