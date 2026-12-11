"""Core V5 structural upgrades on top of SCE_ArrivalCap_DualZero_S0 & Port_SafeStack."""

from __future__ import annotations

import math
import numpy as np

import breakthrough_experiments as be
import core_upgrades as cu
import competitor_ports as cp


SCE_ArrivalCap_DualZero_S0 = be.build_policies()["SCE_ArrivalCap_DualZero_S0"]


class PrechargeCpuBHotWaterMixin:
    """Bill-aware cpu-b hot water with 45-min cold-morning boiler tank precharge."""

    WATER_HEADROOM = 0.6122487737970393
    WATER_MARGIN = 3.2918433856639675

    def reset(self):
        super().reset()
        self._pc_now = False
        self._pc_engaged = False
        self._pc_h2s = 99.0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self._pc_now = bool(now)
        self._pc_engaged = bool(engaged)
        self._pc_h2s = float(self._hours_to_start(hour, day)) if not now else 99.0
        return low, high, now, engaged

    def _decide(self, obs):
        action = super()._decide(obs)
        if not getattr(self, "water_slot", None) or not self.applied:
            return action

        arr = np.asarray(obs, dtype=float).reshape(-1)
        wcol = self.water_col[0] if isinstance(self.water_col, (list, tuple)) else self.water_col
        water_now = self._kelvin(arr[wcol], "supply_water_temperature_sensor", 340.0) if wcol is not None else 340.0
        temps = [
            self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan)
            for c in self.outside_col if c is not None
        ]
        temps = [t for t in temps if np.isfinite(t)]
        min_out = min(temps) if temps else 290.0

        conductance, supply, heat = self.applied[-1][:3]
        full = self.COIL_WK * math.sqrt(20.0)
        saturated = bool(np.any(heat / (full * np.maximum(water_now - supply, 1.0)) > 0.90))
        if saturated:
            target = float(self.HOT_WATER_BOOST)
        elif np.any(heat > 10.0):
            need = float(np.max(supply + heat / (self.WATER_HEADROOM * full)))
            target = float(np.clip(need + self.WATER_MARGIN, 310.0, 350.0))
        else:
            target = 310.0

        if (not self._pc_now and self._pc_engaged) or (
            not self._pc_now and 0.0 < self._pc_h2s <= 0.75 and min_out < 280.0
        ):
            target = max(target, float(self.HOT_WATER_ACTIVE))

        self._phys_water_target = target
        action["continuous_action"][self.water_slot[0]] = self._encode(
            "supply_water_temperature_setpoint", target, 310.0, 350.0
        )
        return action


class IdleAHUPulseMixin:
    """Zero-fan-cost thermal mass pulse when an AHU is already forced ON for <=50% of its zones."""

    PULSE_K = 0.30
    MAX_ACTIVE_FRAC = 0.50
    MAX_PULSE_P = 450.0

    def reset(self):
        super().reset()
        self.pulse_triggers = 0

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        base = super()._dispatch(
            group, temp, low, high, load, mass, outside, water, max_flow, engaged
        )
        if not engaged or base["run"] != 1 or base["miss"] > 1e-6 or base["pressure"] > self.MAX_PULSE_P:
            return base

        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        need_cool = floating > high
        need_heat = floating < low
        n_act = int(np.sum(need_cool | need_heat))

        if 1 <= n_act <= int(self.MAX_ACTIVE_FRAC * len(group)):
            high_p = np.where(need_cool, np.maximum(low + 0.5, high - self.PULSE_K), high)
            low_p = np.where(need_heat, np.minimum(high_p - 0.5, low + self.PULSE_K), low)
            pulsed = super()._dispatch(
                group, temp, low_p, high_p, load, mass, outside, water, max_flow, engaged
            )
            if pulsed["run"] == 1 and pulsed["pressure"] <= base["pressure"] + 1e-3 and pulsed["miss"] <= 1e-6:
                self.pulse_triggers += 1
                return pulsed
        return base


class PoissonHolidayConfirmMixin(cp.StrictHolidayConfirmMixin):
    """Zone-count-scaled Poisson empty-day confirmation (5-10 steps = 25-50 min)."""

    FALSE_ALARM = 1e-3
    MIN_STEPS = 5
    MAX_STEPS = 10

    def reset(self):
        super().reset()
        k = int(
            np.clip(
                math.ceil(math.log(self.FALSE_ALARM) / (max(self.nz, 1) * math.log(35.0 / 36.0))),
                self.MIN_STEPS,
                self.MAX_STEPS,
            )
        )
        self.CONFIRM_HOURS = k / 12.0


class V5_PrechargeStack(
    cp.StrictHolidayConfirmMixin,
    PrechargeCpuBHotWaterMixin,
    cu.AdaptivePontryaginPreheatMixin,
    SCE_ArrivalCap_DualZero_S0,
):
    CONFIRM_HOURS = 0.50


class V5_PoissonStack(
    PoissonHolidayConfirmMixin,
    PrechargeCpuBHotWaterMixin,
    cu.AdaptivePontryaginPreheatMixin,
    SCE_ArrivalCap_DualZero_S0,
):
    pass


class V5_IdlePulse30(IdleAHUPulseMixin, SCE_ArrivalCap_DualZero_S0):
    PULSE_K = 0.30


class V5_IdlePulse50(IdleAHUPulseMixin, SCE_ArrivalCap_DualZero_S0):
    PULSE_K = 0.50


class V5_FullStack(
    PoissonHolidayConfirmMixin,
    PrechargeCpuBHotWaterMixin,
    cu.AdaptivePontryaginPreheatMixin,
    IdleAHUPulseMixin,
    SCE_ArrivalCap_DualZero_S0,
):
    PULSE_K = 0.30


class PrechargeCleanHotWaterMixin(PrechargeCpuBHotWaterMixin):
    """Bill-aware cpu-b hot water with cold-only (min_out < 280 K) 45-min boiler precharge."""

    def _decide(self, obs):
        action = super(PrechargeCpuBHotWaterMixin, self)._decide(obs)
        if not getattr(self, "water_slot", None) or not self.applied:
            return action

        arr = np.asarray(obs, dtype=float).reshape(-1)
        wcol = self.water_col[0] if isinstance(self.water_col, (list, tuple)) else self.water_col
        water_now = self._kelvin(arr[wcol], "supply_water_temperature_sensor", 340.0) if wcol is not None else 340.0
        temps = [
            self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan)
            for c in self.outside_col if c is not None
        ]
        temps = [t for t in temps if np.isfinite(t)]
        min_out = min(temps) if temps else 290.0

        conductance, supply, heat = self.applied[-1][:3]
        full = self.COIL_WK * math.sqrt(20.0)
        saturated = bool(np.any(heat / (full * np.maximum(water_now - supply, 1.0)) > 0.90))
        if saturated:
            target = float(self.HOT_WATER_BOOST)
        elif np.any(heat > 10.0):
            need = float(np.max(supply + heat / (self.WATER_HEADROOM * full)))
            target = float(np.clip(need + self.WATER_MARGIN, 310.0, 350.0))
        else:
            target = 310.0

        if not self._pc_now and min_out < 280.0 and (self._pc_engaged or 0.0 < self._pc_h2s <= 0.75):
            target = max(target, float(self.HOT_WATER_ACTIVE))

        self._phys_water_target = target
        action["continuous_action"][self.water_slot[0]] = self._encode(
            "supply_water_temperature_setpoint", target, 310.0, 350.0
        )
        return action


class V5_PrechargeClean(
    cp.StrictHolidayConfirmMixin,
    PrechargeCleanHotWaterMixin,
    cu.AdaptivePontryaginPreheatMixin,
    SCE_ArrivalCap_DualZero_S0,
):
    CONFIRM_HOURS = 0.50


def build_policies() -> dict[str, type]:
    return {
        "V5_PrechargeStack": V5_PrechargeStack,
        "V5_PrechargeClean": V5_PrechargeClean,
        "V5_PoissonStack": V5_PoissonStack,
        "V5_IdlePulse30": V5_IdlePulse30,
        "V5_IdlePulse50": V5_IdlePulse50,
        "V5_FullStack": V5_FullStack,
    }
