"""Core V9 orthogonal upgrades on top of V8_GC_Lo60 (0.011891 6-OOD, 0.030365 Fairbanks)."""

from __future__ import annotations

import math
import numpy as np

import core_v5 as cv5
import core_v8 as cv8


V8_Base = cv8.V8_GC_Lo60


class V9_AdaptiveGC75(cv8.V7_Base):
    """Per-zone comfort-guarded GainClamp: start at 0.75*gain0, relax zone to 0.55*gain0 on >0.10 K miss."""

    GAIN_LO_STRICT = 0.75
    GAIN_LO_RELAX = 0.55
    GAIN_HI = 1.80

    def reset(self):
        super().reset()
        self._gc_lo = np.full(self.nz, self.GAIN_LO_STRICT, dtype=float)

    def _observe(self, reading):
        if self.seen is not None and len(self.applied) >= 2 and bool(self.applied[-2][3]):
            miss_z = (reading < self.comfort[0] - 0.10) | (reading > self.comfort[1] + 0.10)
            if np.any(miss_z):
                self._gc_lo = np.where(miss_z, self.GAIN_LO_RELAX, self._gc_lo)
        super()._observe(reading)
        self.gain = np.clip(self.gain, self._gc_lo * self.gain0, self.GAIN_HI * self.gain0)


class V9_GC_Lo65(V8_Base):
    GAIN_LO = 0.65
    GAIN_HI = 1.80


class V9_Lo60_K65_H30(V8_Base):
    PREHEAT_CURVE_K = 0.65
    PREHEAT_SAFE_H = 0.30


class V9_ColdRed65(V8_Base):
    cold_reduction = 0.65


class V9_WarmRed30(V8_Base):
    warm_reduction = 0.30


class V9_SafeCoast15(V8_Base):
    """Physics-verified passive RC coasting up to 15 min before day_end."""

    COAST_MAX_MIN = 15.01
    COAST_BAND_MARGIN = 0.15

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not (now and engaged) or self.mass is None:
            return low, high, now, engaged
        minutes_left = (self.day_end - hour) % 24.0 * 60.0
        if 5.01 < minutes_left <= self.COAST_MAX_MIN:
            n_steps = max(2, int(math.ceil(minutes_left / 5.0)))
            t_sim = estimate.copy()
            m_sim = self.mass.copy()
            denom = 1.0 + self.gain * self.coupling
            for _ in range(n_steps):
                t_sim = (t_sim + self.gain * (self.load + self.coupling * m_sim)) / denom
                m_sim = m_sim + self.MASS_RATE * (t_sim - m_sim)
            if bool(
                np.all(
                    (t_sim >= self.comfort[0] + self.COAST_BAND_MARGIN)
                    & (t_sim <= self.comfort[1] - self.COAST_BAND_MARGIN)
                )
            ):
                return low, high, now, False
        return low, high, now, engaged


class V9_HW_Pre30(V8_Base):
    """Shorter 30-min cold precharge and gentler 322 K target for mild-cold mornings (273.15-280 K)."""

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

        if not self._pc_now and min_out < 280.0 and (self._pc_engaged or 0.0 < self._pc_h2s <= 0.50):
            pre_tgt = float(self.HOT_WATER_ACTIVE) if min_out < 273.15 else 322.0
            target = max(target, pre_tgt)

        self._phys_water_target = target
        action["continuous_action"][self.water_slot[0]] = self._encode(
            "supply_water_temperature_setpoint", target, 310.0, 350.0
        )
        return action


class V9_FineCoolGrid(V8_Base):
    SETPOINTS = np.array([
        285.0, 286.0, 287.0, 288.0, 289.0, 290.0, 291.0, 292.0, 293.0,
        294.0, 295.0, 296.0, 297.0, 298.0, 299.0, 301.0, 305.0,
    ])


class V9_Combo(V9_HW_Pre30):
    GAIN_LO = 0.65
    GAIN_HI = 1.80
    SETPOINTS = V9_FineCoolGrid.SETPOINTS


def build_policies() -> dict[str, type]:
    return {
        "V8_GC_Lo60": V8_Base,
        "V9_AdaptiveGC75": V9_AdaptiveGC75,
        "V9_GC_Lo65": V9_GC_Lo65,
        "V9_Lo60_K65_H30": V9_Lo60_K65_H30,
        "V9_ColdRed65": V9_ColdRed65,
        "V9_WarmRed30": V9_WarmRed30,
        "V9_SafeCoast15": V9_SafeCoast15,
        "V9_HW_Pre30": V9_HW_Pre30,
        "V9_FineCoolGrid": V9_FineCoolGrid,
        "V9_Combo": V9_Combo,
    }
