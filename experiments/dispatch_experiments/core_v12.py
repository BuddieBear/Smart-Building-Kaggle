"""Core V12 deep pure-stack upgrades on top of V11_Combo55 (0.011888 6-OOD, 0.030436 Fairbanks)."""

from __future__ import annotations

import numpy as np

import core_v7 as cv7
import core_v11 as cv11


V11_Base = cv11.V11_Combo55


class V12_PH_K85_H35(V11_Base):
    PREHEAT_CURVE_K = 0.85
    PREHEAT_SAFE_H = 0.35


class V12_PH_K100_H40(V11_Base):
    PREHEAT_CURVE_K = 1.00
    PREHEAT_SAFE_H = 0.40


class V12_PH_Long45(V11_Base):
    """Extend morning preheat back-loading window from 2.5 h to 4.5 h (cap 2.5 h)."""

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not now and engaged:
            h2s = self._hours_to_start(hour, day)
            if self.PREHEAT_SAFE_H < h2s <= 4.5:
                base_drop = (
                    self.PREHEAT_CURVE_K * min(h2s - self.PREHEAT_SAFE_H, 1.5)
                    if h2s <= 2.5
                    else 0.0
                )
                want_drop = self.PREHEAT_CURVE_K * min(h2s - self.PREHEAT_SAFE_H, 2.5)
                extra = max(0.0, want_drop - base_drop)
                if extra > 0.0:
                    low = np.maximum(self.comfort[0] - 10.0, low - extra)
        return low, high, now, engaged


class V12_OccRelCold8(V11_Base):
    OCC_RELEASE_COLD = 8.0


class V12_HW318(V11_Base):
    HOT_WATER_ACTIVE = 318.0


class V12_Drain35(V11_Base):
    DRAIN_MIN = 35.0


class V12_MarginSig18(V11_Base):
    MARGIN_SIGMA = 1.8


class V12_NarrowHalfH(V11_Base):
    """Start NarrowColdSide daytime heating margin reduction at 0.5 h instead of 1.0 h."""

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        elapsed = (hour - self.day_start) % 24.0
        if now and engaged and 0.5 <= elapsed < 1.0:
            margin = np.clip(
                self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                self.BASE_MARGIN,
                self.MAX_MARGIN,
            )
            low = np.where(low > self.comfort[0], low - margin * self.cold_reduction, low)
        return low, high, now, engaged


class V12_Pump1005(cv7.Pump1001Mixin, V11_Base):
    PUMP_MULT = 1.005


class V12_GC60_K70(V11_Base):
    GAIN_LO = 0.60
    GAIN_HI = 1.80


class V12_SafeCombo(cv7.Pump1001Mixin, V12_NarrowHalfH):
    """Zero-loss Stage-1 winners: NarrowHalfH (0.5h) + Pump1005 on V11_Combo55."""

    PUMP_MULT = 1.005


class V12_MaxCombo(cv7.Pump1001Mixin, V12_NarrowHalfH):
    """Max upside Stage-1 winners: NarrowHalfH + Pump1005 + MarginSig18 + OccRelCold8."""

    PUMP_MULT = 1.005
    MARGIN_SIGMA = 1.8
    OCC_RELEASE_COLD = 8.0


class V12_AltCombo60(cv7.Pump1001Mixin, V12_NarrowHalfH):
    """Diversified GAIN_LO=0.60 combo: NarrowHalfH + Pump1005 + MarginSig18 + OccRelCold8."""

    GAIN_LO = 0.60
    GAIN_HI = 1.80
    PUMP_MULT = 1.005
    MARGIN_SIGMA = 1.8
    OCC_RELEASE_COLD = 8.0


def build_policies() -> dict[str, type]:
    return {
        "V11_Combo55": V11_Base,
        "V12_PH_K85_H35": V12_PH_K85_H35,
        "V12_PH_K100_H40": V12_PH_K100_H40,
        "V12_PH_Long45": V12_PH_Long45,
        "V12_OccRelCold8": V12_OccRelCold8,
        "V12_HW318": V12_HW318,
        "V12_Drain35": V12_Drain35,
        "V12_MarginSig18": V12_MarginSig18,
        "V12_NarrowHalfH": V12_NarrowHalfH,
        "V12_Pump1005": V12_Pump1005,
        "V12_GC60_K70": V12_GC60_K70,
        "V12_SafeCombo": V12_SafeCombo,
        "V12_MaxCombo": V12_MaxCombo,
        "V12_AltCombo60": V12_AltCombo60,
    }
