"""Core V8 candidates on top of V7_AfternoonCooling_Preheat06 (Moves #1-#3)."""

from __future__ import annotations

import core_v7 as cv7


V7_Base = cv7.V7_AfternoonCooling_Preheat06


class V8_GC_Lo60(cv7.GainClampMixin, V7_Base):
    GAIN_LO = 0.60
    GAIN_HI = 1.80


class V8_GC_Lo70(cv7.GainClampMixin, V7_Base):
    GAIN_LO = 0.70
    GAIN_HI = 1.80


class V8_GC_HiOnly(cv7.GainClampMixin, V7_Base):
    GAIN_LO = 0.35
    GAIN_HI = 1.80


class V8_PH_K65_H30(V7_Base):
    PREHEAT_CURVE_K = 0.65
    PREHEAT_SAFE_H = 0.30


class V8_PH_K75_H35(V7_Base):
    PREHEAT_CURVE_K = 0.75
    PREHEAT_SAFE_H = 0.35


class V8_Obs_GainRate02(V7_Base):
    GAIN_RATE = 0.02


class V8_Obs_DistRate35(V7_Base):
    DISTURBANCE_RATE = 0.35


class V8_Obs_MassRate035(V7_Base):
    MASS_RATE = 0.035


class V8_BestCombo(cv7.GainClampMixin, V7_Base):
    GAIN_LO = 0.70
    GAIN_HI = 1.80
    PREHEAT_CURVE_K = 0.65
    PREHEAT_SAFE_H = 0.30


def build_policies() -> dict[str, type]:
    return {
        "V7_AfternoonCooling_Preheat06": V7_Base,
        "V8_GC_Lo60": V8_GC_Lo60,
        "V8_GC_Lo70": V8_GC_Lo70,
        "V8_GC_HiOnly": V8_GC_HiOnly,
        "V8_PH_K65_H30": V8_PH_K65_H30,
        "V8_PH_K75_H35": V8_PH_K75_H35,
        "V8_Obs_GainRate02": V8_Obs_GainRate02,
        "V8_Obs_DistRate35": V8_Obs_DistRate35,
        "V8_Obs_MassRate035": V8_Obs_MassRate035,
        "V8_BestCombo": V8_BestCombo,
    }
