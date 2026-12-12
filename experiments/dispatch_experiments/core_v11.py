"""Core V11 pure-stack upgrades on top of V10_Pure_GC60_AftCool (zero CpuBHotWater, zero StrictHolidayConfirm)."""

from __future__ import annotations

import numpy as np

import core_upgrades as cu
import core_v10 as cv10


V10_Base = cv10.V10_Pure_GC60_AftCool


class V11_GC_Lo55(V10_Base):
    GAIN_LO = 0.55
    GAIN_HI = 1.80


class V11_GC_Lo65(V10_Base):
    GAIN_LO = 0.65
    GAIN_HI = 1.80


class V11_GC_Hi150(V10_Base):
    GAIN_LO = 0.60
    GAIN_HI = 1.50


class V11_HW322(V10_Base):
    """Gentler active boiler target (322 K vs 326 K) while keeping heat_clock < 24 and boost_until intact."""

    HOT_WATER_ACTIVE = 322.0


class V11_PH_K70_H35(V10_Base):
    PREHEAT_CURVE_K = 0.70
    PREHEAT_SAFE_H = 0.35


class V11_FineCoolGrid(V10_Base):
    SETPOINTS = np.array([
        285.0, 286.0, 287.0, 288.0, 289.0, 290.0, 291.0, 292.0, 293.0,
        294.0, 295.0, 296.0, 297.0, 298.0, 299.0, 301.0, 305.0,
    ])


class V11_ElecW22(V10_Base):
    ELECTRIC_WEIGHT = 2.2


class V11_BoilerDrain(cu.BoilerTankDrainMixin, V10_Base):
    pass


class V11_PlantClean(cu.BoilerTankDrainMixin, V10_Base):
    HOT_WATER_ACTIVE = 322.0
    SETPOINTS = V11_FineCoolGrid.SETPOINTS


class V11_Combo55(cu.BoilerTankDrainMixin, V10_Base):
    GAIN_LO = 0.55
    GAIN_HI = 1.80
    HOT_WATER_ACTIVE = 322.0
    PREHEAT_CURVE_K = 0.70
    PREHEAT_SAFE_H = 0.35
    SETPOINTS = V11_FineCoolGrid.SETPOINTS


def build_policies() -> dict[str, type]:
    return {
        "V10_Pure_GC60_AftCool": V10_Base,
        "V11_GC_Lo55": V11_GC_Lo55,
        "V11_GC_Lo65": V11_GC_Lo65,
        "V11_GC_Hi150": V11_GC_Hi150,
        "V11_HW322": V11_HW322,
        "V11_PH_K70_H35": V11_PH_K70_H35,
        "V11_FineCoolGrid": V11_FineCoolGrid,
        "V11_ElecW22": V11_ElecW22,
        "V11_BoilerDrain": V11_BoilerDrain,
        "V11_PlantClean": V11_PlantClean,
        "V11_Combo55": V11_Combo55,
    }
