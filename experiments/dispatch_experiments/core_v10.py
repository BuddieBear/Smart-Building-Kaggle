"""Core V10 pure LB-proven stack on top of RC_v3_Preheat06 (0.00916) + GainClamp (0.00919) — zero CpuBHotWater, zero StrictHolidayConfirm."""

from __future__ import annotations

import core_v7 as cv7
import rc_mpc_core as rmc


RC_v3_Preheat06 = rmc.RC_v3_Preheat06
SCE_ArrivalCap_DualZero_S0 = rmc.SCE_ArrivalCap_DualZero_S0


class V10_Pure_GC80_NoPre(cv7.GainClampMixin, SCE_ArrivalCap_DualZero_S0):
    """Exact dualzero-gainclamp.ipynb (LB 0.00919) for 30-day panel calibration."""

    GAIN_LO = 0.80
    GAIN_HI = 1.80


class V10_Pure_GC60(cv7.GainClampMixin, RC_v3_Preheat06):
    GAIN_LO = 0.60
    GAIN_HI = 1.80


class V10_Pure_GC70(cv7.GainClampMixin, RC_v3_Preheat06):
    GAIN_LO = 0.70
    GAIN_HI = 1.80


class V10_Pure_GC80(cv7.GainClampMixin, RC_v3_Preheat06):
    GAIN_LO = 0.80
    GAIN_HI = 1.80


class V10_Pure_GC60_AftCool(cv7.AfternoonCoolingMixin, V10_Pure_GC60):
    pass


class V10_Pure_GC80_AftCool(cv7.AfternoonCoolingMixin, V10_Pure_GC80):
    pass


def build_policies() -> dict[str, type]:
    return {
        "V10_Pure_GC80_NoPre": V10_Pure_GC80_NoPre,
        "V10_Pure_GC60": V10_Pure_GC60,
        "V10_Pure_GC70": V10_Pure_GC70,
        "V10_Pure_GC80": V10_Pure_GC80,
        "V10_Pure_GC60_AftCool": V10_Pure_GC60_AftCool,
        "V10_Pure_GC80_AftCool": V10_Pure_GC80_AftCool,
    }
