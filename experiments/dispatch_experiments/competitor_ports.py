"""Ports of high-potential mechanisms from alifeofavibecoder (0.00946) & cpu-b (0.00953) onto SCE_ArrivalCap_DualZero_S0."""

from __future__ import annotations

import math
import numpy as np
import breakthrough_experiments as be
import core_upgrades as cu


SCE_ArrivalCap_DualZero_S0 = be.build_policies()["SCE_ArrivalCap_DualZero_S0"]


class StrictHolidayConfirmMixin:
    """Confirm all-zero empty/holiday mornings faster (only while nobody has arrived today)."""

    CONFIRM_HOURS = 0.50

    def reset(self):
        super().reset()
        self._sh_seen = False

    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        if not now:
            self._sh_seen = False
        elif not np.isfinite(count) or count > 0.5:
            self._sh_seen = True

        if now and not self._sh_seen:
            saved = self.EMPTY_CONFIRM_HOURS
            self.EMPTY_CONFIRM_HOURS = self.CONFIRM_HOURS
            try:
                return super()._targets(obs, estimate, hour, day)
            finally:
                self.EMPTY_CONFIRM_HOURS = saved
        return super()._targets(obs, estimate, hour, day)


class AlifePhysicsMixin:
    """CMA-ES identified RC/observer physics constants from alifeofavibecoder (0.00946)."""

    DISTURBANCE_RATE = 0.8470960704817884
    GAIN_RATE = 0.043431718316063114
    GAIN_STEP_W_PER_M2 = 6.289992966766509
    MASS_RATE = 0.025952373733113678
    MASS_W_PER_M2K = 12.469445627915878
    ZONE_J_PER_M2K = 3892.270160151098


class AlifeDispatchMixin:
    """CMA-ES identified dispatch/water/margin/setback constants from alifeofavibecoder (0.00946)."""

    BASE_MARGIN = 0.0
    MARGIN_SIGMA = 1.3727398620470603
    MAX_MARGIN = 0.36608535682345944
    COMFORT_W_PER_K = 34146.45207138393
    ELECTRIC_WEIGHT = 2.2324403158352517
    HOT_WATER_ACTIVE = 319.85197276668424
    HOT_WATER_IDLE = 313.5136189691242
    HOT_WATER_BOOST = 350.0
    SETBACK_COLD = 13.196069061652349
    SETBACK_WARM = 12.41439924287902
    OCC_RELEASE_COLD = 7.1495120412468705
    OCC_RELEASE_WARM = 10.46399271245116


class AlifeRegimeFullMixin(AlifePhysicsMixin, AlifeDispatchMixin, StrictHolidayConfirmMixin):
    """Full alifeofavibecoder regime-switched parameters + -16C 24h EMA switch."""

    CONFIRM_HOURS = 0.25
    REGIME_THRESHOLD_K = 273.15 - 16.0
    REGIME_HYST_K = 4.0
    REGIME_ALPHA = 1.0 / (24.0 * 12.0)

    MILD_LEAD = (0.13784002531625686, 0.0, 0.7457654240881219, 4.127870798703885)
    COLD_LEAD = (0.2, 0.11, 0.5, 3.0)

    def reset(self):
        super().reset()
        self._ar_outside_ema = None
        self._ar_regime = "mild"
        self._apply_lead(*self.MILD_LEAD)

    def _apply_lead(self, base_h, per_k, min_h, max_h):
        self.LEAD_BASE_HOURS = base_h
        self.LEAD_HOURS_PER_K = per_k
        self.LEAD_MIN_HOURS = min_h
        self.LEAD_MAX_HOURS = max_h

    def _decide(self, obs):
        arr = np.asarray(obs, dtype=float).reshape(-1)
        temps = [
            self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan)
            for c in self.outside_col if c is not None
        ]
        temps = [t for t in temps if np.isfinite(t)]
        if temps:
            now_t = float(np.mean(temps))
            first = self._ar_outside_ema is None
            self._ar_outside_ema = now_t if first else self._ar_outside_ema + self.REGIME_ALPHA * (now_t - self._ar_outside_ema)
            half = 0.5 * self.REGIME_HYST_K
            if first:
                target = "cold" if self._ar_outside_ema < self.REGIME_THRESHOLD_K else "mild"
            elif self._ar_regime == "mild" and self._ar_outside_ema < self.REGIME_THRESHOLD_K - half:
                target = "cold"
            elif self._ar_regime == "cold" and self._ar_outside_ema > self.REGIME_THRESHOLD_K + half:
                target = "mild"
            else:
                target = self._ar_regime
            if target != self._ar_regime:
                self._ar_regime = target
                self._apply_lead(*(self.COLD_LEAD if target == "cold" else self.MILD_LEAD))
        return super()._decide(obs)


class CpuBHotWaterMixin:
    """Layer 2 bill-aware hot-water reset from cpu-b (0.00953)."""

    WATER_HEADROOM = 0.6122487737970393
    WATER_MARGIN = 3.2918433856639675

    def _decide(self, obs):
        action = super()._decide(obs)
        if not getattr(self, "water_slot", None) or not self.applied:
            return action

        arr = np.asarray(obs, dtype=float).reshape(-1)
        wcol = self.water_col[0] if isinstance(self.water_col, (list, tuple)) else self.water_col
        water_now = self._kelvin(arr[wcol], "supply_water_temperature_sensor", 340.0) if wcol is not None else 340.0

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

        self._phys_water_target = target
        action["continuous_action"][self.water_slot[0]] = self._encode(
            "supply_water_temperature_setpoint", target, 310.0, 350.0
        )
        return action


class CpuBNightRuleMixin:
    """Layer 3 closing-time night floor & cold-night ramp from cpu-b (0.00953)."""

    COLD_FLOOR_K = 264.5734617971857
    COLD_LEAD_H = 6.055318942790612
    BASE_FLOOR_K = 275.37172255652507
    COLD_BELOW_K = -23.738515359660425
    RECOVERY_STEPS = 2.211212669124385

    def reset(self):
        super().reset()
        self._cn_was_now = False
        self._cn_floor = 278.0
        self._cn_lead = 0.0

    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        if self._cn_was_now and not now:
            arr = np.asarray(obs, dtype=float).reshape(-1)
            temps = [
                self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan)
                for c in self.outside_col if c is not None
            ]
            temps = [t for t in temps if np.isfinite(t)]
            if temps:
                x = float(np.mean(temps)) - float(self.comfort[0])
                if x < self.COLD_BELOW_K:
                    self._cn_floor, self._cn_lead = self.COLD_FLOOR_K, self.COLD_LEAD_H
                else:
                    self._cn_floor, self._cn_lead = self.BASE_FLOOR_K, 0.0
        self._cn_was_now = now

        saved_sb = self.SETBACK_COLD
        if not now:
            self.SETBACK_COLD = max(8.0, float(self.comfort[0]) - self._cn_floor)
        try:
            low, high, now_out, engaged = super()._targets(obs, estimate, hour, day)
        finally:
            self.SETBACK_COLD = saved_sb

        if not now_out and self._cn_lead > 0.0:
            rem = self._hours_to_start(hour, day)
            if 1.0 < rem <= 1.0 + self._cn_lead:
                progress = float(np.clip(1.0 - (rem - 1.0) / self._cn_lead, 0.0, 1.0))
                target_lo = self._cn_floor + progress * (float(self.comfort[0]) - self._cn_floor)
                if progress > 0.0:
                    target_lo += float(self.BASE_MARGIN)
                ramp_lo = np.minimum(target_lo, estimate + np.maximum((target_lo - estimate) / self.RECOVERY_STEPS, 0.0))
                low = np.maximum(low, ramp_lo)
        return low, high, now_out, engaged


class Port_Empty025(StrictHolidayConfirmMixin, SCE_ArrivalCap_DualZero_S0):
    CONFIRM_HOURS = 0.25


class Port_Empty050(StrictHolidayConfirmMixin, SCE_ArrivalCap_DualZero_S0):
    CONFIRM_HOURS = 0.50


class Port_Alife_Physics(AlifePhysicsMixin, SCE_ArrivalCap_DualZero_S0):
    pass


class Port_Alife_Dispatch(AlifeDispatchMixin, SCE_ArrivalCap_DualZero_S0):
    pass


class Port_Alife_Full(AlifeRegimeFullMixin, SCE_ArrivalCap_DualZero_S0):
    pass


class Port_CpuB_HotWater(CpuBHotWaterMixin, SCE_ArrivalCap_DualZero_S0):
    pass


class Port_CpuB_NightRule(CpuBNightRuleMixin, SCE_ArrivalCap_DualZero_S0):
    pass


class Port_Stack_Preview(
    StrictHolidayConfirmMixin,
    CpuBHotWaterMixin,
    AlifeDispatchMixin,
    cu.AdaptivePontryaginPreheatMixin,
    SCE_ArrivalCap_DualZero_S0,
):
    CONFIRM_HOURS = 0.50


class AlifeLeadSwitchMixin:
    """Isolate alifeofavibecoder's -16C 24h EMA outdoor regime lead switch without margin changes."""

    REGIME_THRESHOLD_K = 273.15 - 16.0
    REGIME_HYST_K = 4.0
    REGIME_ALPHA = 1.0 / (24.0 * 12.0)

    MILD_LEAD = (0.13784002531625686, 0.0, 0.7457654240881219, 4.127870798703885)
    COLD_LEAD = (0.2, 0.11, 0.5, 3.0)

    def reset(self):
        super().reset()
        self._al_outside_ema = None
        self._al_regime = "mild"
        self._al_apply_lead(*self.MILD_LEAD)

    def _al_apply_lead(self, base_h, per_k, min_h, max_h):
        self.LEAD_BASE_HOURS = base_h
        self.LEAD_HOURS_PER_K = per_k
        self.LEAD_MIN_HOURS = min_h
        self.LEAD_MAX_HOURS = max_h

    def _decide(self, obs):
        arr = np.asarray(obs, dtype=float).reshape(-1)
        temps = [
            self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan)
            for c in self.outside_col if c is not None
        ]
        temps = [t for t in temps if np.isfinite(t)]
        if temps:
            now_t = float(np.mean(temps))
            first = self._al_outside_ema is None
            self._al_outside_ema = (
                now_t if first else self._al_outside_ema + self.REGIME_ALPHA * (now_t - self._al_outside_ema)
            )
            half = 0.5 * self.REGIME_HYST_K
            if first:
                target = "cold" if self._al_outside_ema < self.REGIME_THRESHOLD_K else "mild"
            elif self._al_regime == "mild" and self._al_outside_ema < self.REGIME_THRESHOLD_K - half:
                target = "cold"
            elif self._al_regime == "cold" and self._al_outside_ema > self.REGIME_THRESHOLD_K + half:
                target = "mild"
            else:
                target = self._al_regime
            if target != self._al_regime:
                self._al_regime = target
                self._al_apply_lead(*(self.COLD_LEAD if target == "cold" else self.MILD_LEAD))
        return super()._decide(obs)


class Port_SafeStack(
    StrictHolidayConfirmMixin,
    CpuBHotWaterMixin,
    cu.AdaptivePontryaginPreheatMixin,
    SCE_ArrivalCap_DualZero_S0,
):
    CONFIRM_HOURS = 0.50


class Port_AlifeLead_Safe(
    AlifeLeadSwitchMixin,
    StrictHolidayConfirmMixin,
    CpuBHotWaterMixin,
    SCE_ArrivalCap_DualZero_S0,
):
    CONFIRM_HOURS = 0.50


def build_policies() -> dict[str, type]:
    return {
        "Port_Empty025": Port_Empty025,
        "Port_Empty050": Port_Empty050,
        "Port_Alife_Physics": Port_Alife_Physics,
        "Port_Alife_Dispatch": Port_Alife_Dispatch,
        "Port_Alife_Full": Port_Alife_Full,
        "Port_CpuB_HotWater": Port_CpuB_HotWater,
        "Port_CpuB_NightRule": Port_CpuB_NightRule,
        "Port_Stack_Preview": Port_Stack_Preview,
        "Port_SafeStack": Port_SafeStack,
        "Port_AlifeLead_Safe": Port_AlifeLead_Safe,
    }
