"""Core V7 structural component explorations on top of V5_PrechargeClean (0.011968)."""

from __future__ import annotations

import math
import numpy as np
import core_v5 as cv5
import rc_mpc_core as rmc


V5_PrechargeClean = cv5.V5_PrechargeClean


class Pump1001Mixin:
    """Reduce boiler pump differential pressure multiplier from 1.03x to 1.001x."""

    PUMP_MULT = 1.001

    def _decide(self, obs):
        action = super()._decide(obs)
        if len(getattr(self, "pressure_slot", ())) <= self.na or not self.applied:
            return action
        conductance, supply, delivered = self.applied[-1][:3]
        if not np.any(delivered > 1.0):
            return action
        arr = np.asarray(obs, dtype=float).reshape(-1)
        wcol = self.water_col[0] if isinstance(self.water_col, (list, tuple)) else self.water_col
        water = self._kelvin(arr[wcol], "supply_water_temperature_sensor", 340.0) if wcol is not None else 340.0
        lift = np.maximum(water - supply, 1.0)
        want = delivered / (self.COIL_WK * lift)
        p_new = float(np.clip(np.max(want) ** 2 * self.PUMP_MULT, 0.0, 20.0))
        if p_new > 0.0:
            valve = np.clip(want / math.sqrt(p_new), 0.0, 1.0)
            action["continuous_action"][self.valve_slot] = self._encode(
                "reheat_valve_percentage_command", valve, 0.0, 1.0
            )
            action["continuous_action"][self.pressure_slot[-1]] = self._encode(
                "differential_pressure_setpoint", p_new, 0.0, 20.0
            )
        return action


class TightHotWaterMixin:
    """Tighter bill-aware hot water (0.78 headroom, 1.8 K margin, 30-min cold precharge)."""

    WATER_HEADROOM = 0.78
    WATER_MARGIN = 1.8
    PRECHARGE_H = 0.50

    def _decide(self, obs):
        action = super(cv5.PrechargeCpuBHotWaterMixin, self)._decide(obs)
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

        if not self._pc_now and min_out < 280.0 and (self._pc_engaged or 0.0 < self._pc_h2s <= self.PRECHARGE_H):
            target = max(target, float(self.HOT_WATER_ACTIVE))

        self._phys_water_target = target
        action["continuous_action"][self.water_slot[0]] = self._encode(
            "supply_water_temperature_setpoint", target, 310.0, 350.0
        )
        return action


class FastLeadDecayMixin:
    """Faster lead_scale recovery (0.90x instead of 0.96x) when all zones arrive comfortably in band."""

    DECAY_TARGET = 0.90

    def _targets(self, obs, estimate, hour, day):
        was_checked = bool(getattr(self, "morning_checked", False))
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not was_checked and bool(getattr(self, "morning_checked", False)):
            late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
            if late <= 0.0:
                self.lead_scale = float(np.clip(self.lead_scale * (self.DECAY_TARGET / 0.96), 0.5, 4.0))
        return low, high, now, engaged


class HotMechCoolingMixin:
    """Continuous 0.5 K minimum-pressure sizing with fixed 0.70 recirc when outside >= comfort[1]."""

    HOT_SUPPLY_TARGETS = np.arange(285.0, 299.01, 0.5)

    def reset(self):
        super().reset()
        self.hot_cool_triggers = 0

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        base = super()._dispatch(
            group, temp, low, high, load, mass, outside, water, max_flow, engaged
        )
        measuring_departures = (
            getattr(self, "leaving", False)
            and not getattr(self, "day_off", False)
            and getattr(self, "count_1", None) is not None
            and self.count_1 > 0
        )
        if (
            measuring_departures
            or not base["run"]
            or outside < self.comfort[1]
            or float(np.max(base["coil"])) > 1.0
        ):
            return base

        gain = self.gain[group]
        tie = self.coupling[group]
        stiff = 1.0 / gain + tie
        forcing = temp / gain + load + tie * mass
        required = np.maximum(forcing - stiff * high, 0.0)
        if float(np.max(required)) < self.PERSON_W:
            return base

        sat = self.HOT_SUPPLY_TARGETS[:, None]
        headroom = high[None, :] - sat
        feasible = np.all((required[None, :] == 0.0) | (headroom > 0.25), axis=1)
        demand = required[None, :] / np.maximum(headroom, 0.25)
        rated = self.AIR_WK * max_flow
        pressure = np.clip(
            self.DESIGN_PRESSURE * np.max(demand / rated[None, :], axis=1) ** 2,
            self.PRESSURE_FLOOR,
            self.DESIGN_PRESSURE,
        )
        full = rated[None, :] * np.sqrt(pressure[:, None] / self.DESIGN_PRESSURE)
        conductance = np.clip(demand, self.DAMPER_FLOOR * full, full)
        flow = conductance.sum(axis=1)
        ret = (conductance @ temp) / np.maximum(flow, 1e-9)
        recirc = float(self.RECIRCULATION_CAP)
        mixed = outside + recirc * (ret - outside)
        supply = np.minimum(sat[:, 0], mixed)
        feasible &= supply >= sat[:, 0] - 0.02
        after = (forcing[None, :] + conductance * supply[:, None]) / (stiff[None, :] + conductance)

        old_g = base["conductance"]
        old_flow = float(old_g.sum())
        old_mix = outside + base["recirc"] * (float(old_g @ temp / max(old_flow, 1e-9)) - outside)
        old_sat = min(base["setpoint"], old_mix)
        old_after = (forcing + old_g * old_sat + base["coil"]) / (stiff + old_g)

        feasible &= np.all(
            (after >= np.minimum(low, old_after)[None, :] - 0.002)
            & (after <= np.maximum(high, old_after)[None, :] + 0.002),
            axis=1,
        )
        ac = np.maximum(mixed - supply, 0.0)
        watts = flow * (
            ac / self.COOLING_COP + pressure * (2.0 - recirc) / (self.AIR_WK * self.FAN_EFFICIENCY)
        )
        old_ac = max(0.0, old_mix - old_sat)
        old_watts = old_flow * (
            old_ac / self.COOLING_COP
            + base["pressure"] * (2.0 - base["recirc"]) / (self.AIR_WK * self.FAN_EFFICIENCY)
        )
        watts = np.where(feasible, watts, np.inf)
        best = int(np.argmin(watts))
        if not np.isfinite(watts[best]) or float(watts[best]) >= old_watts - 1e-3:
            return base

        miss_b = float(np.sum(np.maximum(low - after[best], 0.0) + np.maximum(after[best] - high, 0.0)))
        if miss_b > base["miss"] + 1e-6:
            return base

        self.hot_cool_triggers += 1
        return {
            "run": 1,
            "pressure": float(pressure[best]),
            "setpoint": float(self.HOT_SUPPLY_TARGETS[best]),
            "recirc": recirc,
            "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": conductance[best],
            "supply": np.full(len(group), float(supply[best])),
            "coil": np.zeros(len(group), dtype=float),
            "miss": miss_b,
        }


class AfternoonCoolingMixin:
    """Allow CoolingAirflowMixin during afternoon leaving when headcount is unchanged (count_1 == count_2)."""

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        can_unlock = (
            getattr(self, "leaving", False)
            and not getattr(self, "day_off", False)
            and getattr(self, "count_1", None) is not None
            and getattr(self, "count_2", None) is not None
            and self.count_1 == self.count_2
            and outside < self.comfort[1]
        )
        if can_unlock:
            self.leaving = False
            try:
                return super()._dispatch(
                    group, temp, low, high, load, mass, outside, water, max_flow, engaged
                )
            finally:
                self.leaving = True
        return super()._dispatch(
            group, temp, low, high, load, mass, outside, water, max_flow, engaged
        )


class V7_Pump1001(Pump1001Mixin, V5_PrechargeClean):
    pass


class V7_HotWaterTight(TightHotWaterMixin, V5_PrechargeClean):
    pass


class V7_LeadDecay90(FastLeadDecayMixin, V5_PrechargeClean):
    pass


class V7_HotMechCooling(HotMechCoolingMixin, V5_PrechargeClean):
    pass


class V7_AfternoonCooling(AfternoonCoolingMixin, V5_PrechargeClean):
    pass


class V7_AfternoonCooling_Preheat06(
    AfternoonCoolingMixin,
    cv5.cp.StrictHolidayConfirmMixin,
    cv5.PrechargeCleanHotWaterMixin,
    rmc.PontryaginPreheatMixin,
    cv5.SCE_ArrivalCap_DualZero_S0,
):
    CONFIRM_HOURS = 0.50
    PREHEAT_CURVE_K = 0.6
    PREHEAT_SAFE_H = 0.35


class GainClampMixin:
    """Keep each room's learned heat-balance gain inside [0.80, 1.80] x gain0."""

    GAIN_LO = 0.80
    GAIN_HI = 1.80

    def _observe(self, reading):
        super()._observe(reading)
        self.gain = np.clip(self.gain, self.GAIN_LO * self.gain0, self.GAIN_HI * self.gain0)


class V7_Preheat06_GainClamp(GainClampMixin, V7_AfternoonCooling_Preheat06):
    pass


class V7_AllCombo(
    Pump1001Mixin,
    TightHotWaterMixin,
    FastLeadDecayMixin,
    HotMechCoolingMixin,
    V5_PrechargeClean,
):
    pass


def build_policies() -> dict[str, type]:
    return {
        "V7_Pump1001": V7_Pump1001,
        "V7_HotWaterTight": V7_HotWaterTight,
        "V7_LeadDecay90": V7_LeadDecay90,
        "V7_HotMechCooling": V7_HotMechCooling,
        "V7_AfternoonCooling": V7_AfternoonCooling,
        "V7_AfternoonCooling_Preheat06": V7_AfternoonCooling_Preheat06,
        "V7_Preheat06_GainClamp": V7_Preheat06_GainClamp,
        "V7_AllCombo": V7_AllCombo,
    }
