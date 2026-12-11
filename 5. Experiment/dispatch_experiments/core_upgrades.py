"""Orthogonal structural core upgrades on top of SCE_ArrivalCap_DualZero_S0."""

from __future__ import annotations

import numpy as np
import breakthrough_experiments as be


SCE_ArrivalCap_DualZero_S0 = be.build_policies()["SCE_ArrivalCap_DualZero_S0"]


class AdaptivePontryaginPreheatMixin:
    """Back-load early morning preheat inversely scaled by building lead_scale."""

    PREHEAT_CURVE_K = 0.65
    PREHEAT_SAFE_H = 0.30

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not now and engaged:
            h2s = self._hours_to_start(hour, day)
            if self.PREHEAT_SAFE_H < h2s <= 2.5:
                k_eff = self.PREHEAT_CURVE_K / max(1.0, float(getattr(self, "lead_scale", 1.0)))
                drop = k_eff * min(h2s - self.PREHEAT_SAFE_H, 1.5)
                low = np.maximum(self.comfort[0] - 10.0, low - drop)
        return low, high, now, engaged


class RCClosingShutoffMixin:
    """Multi-step passive RC rollout in final 25 min before day_end for safe AHU shutoff."""

    COAST_MAX_MIN = 25.0
    COAST_SAFE_K = 0.15

    def _targets(self, obs, estimate, hour, day):
        if not hasattr(self, "closing_off_triggers"):
            self.closing_off_triggers = 0
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged:
            minutes_left = ((self.day_end - hour) % 24.0) * 60.0
            if 5.0 < minutes_left <= self.COAST_MAX_MIN:
                K = max(1, int(np.ceil(minutes_left / 5.0)))
                mass = self.applied[-1][4] if len(self.applied) > 0 else estimate
                load_occ = self._mode_load(True)
                gain = np.maximum(self.gain, 1e-9)
                tie = self.coupling
                T_k = estimate.copy()

                active = np.ones(self.nz, dtype=bool)
                if getattr(self, "leaving", False) and hasattr(self, "released"):
                    rel = np.asarray(self.released, dtype=bool)
                    if np.any(rel) and not np.all(rel):
                        active = ~rel

                lo_safe = float(self.comfort[0]) + self.COAST_SAFE_K
                hi_safe = float(self.comfort[1]) - self.COAST_SAFE_K
                safe = True
                for _ in range(K):
                    T_k = (T_k + gain * (load_occ + tie * mass)) / (1.0 + gain * tie)
                    if np.any(T_k[active] < lo_safe) or np.any(T_k[active] > hi_safe):
                        safe = False
                        break
                if safe:
                    self.closing_off_triggers += 1
                    return low, high, now, False
        return low, high, now, engaged


class BoilerTankDrainMixin:
    """Force boiler water setpoint to HOT_WATER_IDLE during unoccupied off-hours and end-of-day drain."""

    DRAIN_MIN = 20.0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self._cu_now = bool(now)
        self._cu_engaged = bool(engaged)
        self._cu_hour = float(hour)
        return low, high, now, engaged

    def _decide(self, obs):
        if not hasattr(self, "drain_triggers"):
            self.drain_triggers = 0
        action = super()._decide(obs)
        if not getattr(self, "water_slot", None):
            return action
        cu_now = getattr(self, "_cu_now", False)
        cu_eng = getattr(self, "_cu_engaged", False)
        cu_hour = getattr(self, "_cu_hour", 0.0)
        rem_min = ((self.day_end - cu_hour) % 24.0) * 60.0

        shutoff_night = (not cu_now) and (not cu_eng)
        shutoff_drain = (
            cu_now
            and (0.0 < rem_min <= self.DRAIN_MIN)
            and (getattr(self, "_sat_mean_shortfall", 0.0) < 0.20)
        )
        if shutoff_night or shutoff_drain:
            self._phys_water_target = self.HOT_WATER_IDLE
            action["continuous_action"][self.water_slot[0]] = self._encode(
                "supply_water_temperature_setpoint", self.HOT_WATER_IDLE, 310.0, 350.0
            )
            self.drain_triggers += 1
        return action


class Core_AdaptPreheat(AdaptivePontryaginPreheatMixin, SCE_ArrivalCap_DualZero_S0):
    pass


class Core_RCClosingOff(RCClosingShutoffMixin, SCE_ArrivalCap_DualZero_S0):
    pass


class Core_BoilerDrain(BoilerTankDrainMixin, SCE_ArrivalCap_DualZero_S0):
    pass


class Core_All3(
    AdaptivePontryaginPreheatMixin,
    RCClosingShutoffMixin,
    BoilerTankDrainMixin,
    SCE_ArrivalCap_DualZero_S0,
):
    pass


def build_policies() -> dict[str, type]:
    return {
        "Core_AdaptPreheat": Core_AdaptPreheat,
        "Core_RCClosingOff": Core_RCClosingOff,
        "Core_BoilerDrain": Core_BoilerDrain,
        "Core_All3": Core_All3,
    }
