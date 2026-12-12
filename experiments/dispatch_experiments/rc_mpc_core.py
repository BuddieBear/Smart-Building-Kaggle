"""Continuous Local Fine-Grid Dispatch + Back-Loaded Pontryagin Preheat v3 over SCE_ArrivalCap_DualZero_S0."""

from __future__ import annotations

import numpy as np
import breakthrough_experiments as be


SCE_ArrivalCap_DualZero_S0 = be.build_policies()["SCE_ArrivalCap_DualZero_S0"]
_solve_ahu_grid = next(
    cls._dispatch.__globals__["_solve_ahu_grid"]
    for cls in SCE_ArrivalCap_DualZero_S0.__mro__
    if hasattr(cls, "_dispatch") and "_solve_ahu_grid" in cls._dispatch.__globals__
)


class FineGridDispatchMixin:
    """2nd-pass local (p, s, r) grid refinement (5x9x5=225) around SCE's coarse grid optimum."""

    P_FACTORS = np.array([0.82, 0.91, 1.0, 1.09, 1.18], dtype=float)
    S_OFFSETS = np.array([-1.4, -1.0, -0.6, -0.3, 0.0, 0.3, 0.6, 1.0, 1.4], dtype=float)
    R_OFFSETS = np.array([-0.08, -0.04, 0.0, 0.04, 0.08], dtype=float)

    def _eval_sce_cost(self, group, temp, outside, res) -> float:
        if not res["run"]:
            return float(self.COMFORT_W_PER_K * res["miss"])
        air = float(res["conductance"].sum())
        back = float(res["conductance"] @ temp / max(air, 1e-9))
        mixed = res["recirc"] * back + (1.0 - res["recirc"]) * outside
        fan = (
            air / self.AIR_WK * max(res["pressure"], self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY
            * (2.0 - res["recirc"])
        )
        chiller = air * max(mixed - float(np.mean(res["supply"])), 0.0) / self.COOLING_COP
        return float(
            self.ELECTRIC_WEIGHT * (fan + chiller)
            + float(res["coil"].sum())
            + self.COMFORT_W_PER_K * res["miss"]
        )

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        if not hasattr(self, "fine_triggers"):
            self.fine_triggers = 0
        base = super()._dispatch(
            group, temp, low, high, load, mass, outside, water, max_flow, engaged
        )
        if not base["run"]:
            return base

        p0 = float(base["pressure"])
        s0 = float(base["setpoint"])
        r0 = float(base["recirc"])
        p_vec = np.unique(np.clip(p0 * self.P_FACTORS, self.PRESSURE_FLOOR, self.DESIGN_PRESSURE))
        s_vec = np.unique(np.clip(s0 + self.S_OFFSETS, float(self.SETPOINTS[0]), float(self.SETPOINTS[-1])))
        r_vec = np.unique(np.clip(r0 + self.R_OFFSETS, 0.0, self.RECIRCULATION_CAP))
        pg, sg, rg = np.meshgrid(p_vec, s_vec, r_vec, indexing="ij")
        pg, sg, rg = pg.ravel(), sg.ravel(), rg.ravel()

        air0 = float(base["conductance"].sum())
        back = float(base["conductance"] @ temp / max(air0, 1e-9)) if air0 > 1e-9 else float(np.mean(temp))
        mixed = rg * back + (1.0 - rg) * outside

        full, sup2, cond2, coil2, miss2, cost2 = _solve_ahu_grid(
            self, group, temp, low, high, load, mass, outside, water, max_flow,
            pg, sg, rg, mixed,
        )
        best = int(np.argmin(cost2))

        p_best = float(pg[best])
        sup_b = float(sup2[best, 0])
        cond_b = cond2[best].copy()
        coil_b = coil2[best].copy()
        miss_b = float(miss2[best].sum())
        damper_b = np.clip(cond_b / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0)

        # FlowPreservingReset consistent with SCE
        d_max = float(np.max(damper_b))
        p_final = p_best
        if 0.0 < d_max < 0.999:
            p_reset = max(self.PRESSURE_FLOOR, p_best * (d_max ** 2))
            if p_reset < p_best - 1e-6:
                scale = np.sqrt(p_best / p_reset)
                damper_b = np.clip(damper_b * scale, self.DAMPER_FLOOR, 1.0)
                cond_b = damper_b * (full[best] / max(scale, 1e-9))
                p_final = p_reset

        cand = {
            "run": 1,
            "pressure": p_final,
            "setpoint": float(sg[best]),
            "recirc": float(rg[best]),
            "damper": damper_b,
            "conductance": cond_b,
            "supply": np.full(len(group), sup_b, dtype=float),
            "coil": coil_b,
            "miss": miss_b,
        }
        base_cost = self._eval_sce_cost(group, temp, outside, base)
        cand_cost = self._eval_sce_cost(group, temp, outside, cand)
        if cand_cost + 1e-6 < base_cost and miss_b <= base["miss"] + 1e-6:
            self.fine_triggers += 1
            return cand
        return base


class PontryaginPreheatMixin:
    """Back-load early preheat target slightly to reduce U*(T - T_out) heat loss."""

    PREHEAT_CURVE_K = 0.6
    PREHEAT_SAFE_H = 0.35

    def _targets(self, obs, estimate, hour, day):
        if not hasattr(self, "preheat_triggers"):
            self.preheat_triggers = 0
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not now and engaged:
            h2s = self._hours_to_start(hour, day)
            if self.PREHEAT_SAFE_H < h2s <= 2.5:
                drop = self.PREHEAT_CURVE_K * min(h2s - self.PREHEAT_SAFE_H, 1.5)
                low = np.maximum(self.comfort[0] - 10.0, low - drop)
                self.preheat_triggers += 1
        return low, high, now, engaged


class RC_v3_FineGrid(FineGridDispatchMixin, SCE_ArrivalCap_DualZero_S0):
    pass


class RC_v3_Preheat06(PontryaginPreheatMixin, SCE_ArrivalCap_DualZero_S0):
    PREHEAT_CURVE_K = 0.6


class RC_v3_Preheat12(PontryaginPreheatMixin, SCE_ArrivalCap_DualZero_S0):
    PREHEAT_CURVE_K = 1.2


class RC_v3_FineGrid_Preheat06(
    FineGridDispatchMixin, PontryaginPreheatMixin, SCE_ArrivalCap_DualZero_S0
):
    PREHEAT_CURVE_K = 0.6


def build_policies() -> dict[str, type]:
    return {
        "RC_v3_FineGrid": RC_v3_FineGrid,
        "RC_v3_Preheat06": RC_v3_Preheat06,
        "RC_v3_Preheat12": RC_v3_Preheat12,
        "RC_v3_FineGrid_Preheat06": RC_v3_FineGrid_Preheat06,
    }
