"""5-day (1,440-step, seed 42) surgical micro-lever screen on top of
SCE_ArrivalCap_DualZero_V5PrechargeClean across all 6 unseen OOD validation buildings.

4 orthogonal, 10-25 line surgical physics fixes (zero overlap with Dung-PC):
  1. M_EconFix        : Fix saved_ac=0 pre-06:00 bug + gently widen off-peak economizer window (03:30)
  2. M_EnergyTankDrain: Exact boiler tank energy-balance (6.27 MJ/K) end-of-day drawdown to 310 K
  3. M_AdaptPrechargeT: Scale cold-morning boiler precharge target (314-326 K) by min_out severity
  4. M_ExactReturnAir : Re-evaluate mixed/chiller cost in _dispatch using exact current-step flow-weighted return air
"""
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
NB_PATH = Path(r"C:\Users\dat\.gemini\antigravity\brain\b589b0bc-bd8c-47c5-8b45-5818fbd58a04\.user_uploaded\media_1796993772626_3b3f515b.ipynb")
EXP_CWD = r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"
DATA_VAL = Path(r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases")
OUT_JSON = Path(__file__).resolve().parent / "v5_micro_5day_ood.json"

CASES = [
    ("972800_minn", str(DATA_VAL / "building_972800/minneapolis_blend/config.gin")),
    ("972901_sg2",  str(DATA_VAL / "building_972901/singapore_blend_2/config.gin")),
    ("973000_den",  str(DATA_VAL / "building_973000/denver_blend/config.gin")),
    ("973103_den2", str(DATA_VAL / "building_973103/denver_blend_2/config.gin")),
    ("973200_sg",   str(DATA_VAL / "building_973200/singapore_blend/config.gin")),
    ("973300_minn", str(DATA_VAL / "building_973300/minneapolis_blend/config.gin")),
]


def load_v5_base():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    scope = {}
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "SmartBuildingsInferenceServer" in src or "kaggle_evaluation" in src:
            continue
        exec(compile(src, f"{NB_PATH}#cell_{idx}", "exec"), scope)
    return scope["SCE_ArrivalCap_DualZero_V5PrechargeClean"]


def build_arm(Base, arm_name):
    import numpy as np

    if arm_name == "V5_Base":
        return Base

    if arm_name == "M_EconFix":
        class EconFixMixin:
            def _targets(self, obs, estimate, hour, day):
                targets = super()._targets(obs, estimate, hour, day)
                # Gently widen off-peak economizer pre-cool window from 1.5h to 2.5h
                # when afternoon chiller load is already confirmed strong (>= 3.0 W/m2).
                if not self.store_cooling and (self.day_start - 2.5 <= hour < self.day_start - 1.5):
                    h2s = self._hours_to_start(hour, day)
                    if 0.0 < h2s <= 2.5 and float(np.max(self.cooling_profile[int(self.day_start):int(self.day_end)])) >= 3.0:
                        self.store_cooling = True
                        self.next_load = self.cooling_profile[int(self.day_start):min(int(self.day_start) + 6, 24)].max(axis=0)
                return targets

            def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
                # Fix saved_ac bug before 06:00 where record_cooling=False zeroed saved_ac
                orig_rec = getattr(self, "record_cooling", False)
                if not orig_rec and getattr(self, "store_cooling", False):
                    # Temporarily let ForecastEconomizer see saved_ac without mutating daily_cooling
                    saved_dc = self.daily_cooling.copy()
                    self.record_cooling = True
                    try:
                        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
                    finally:
                        self.record_cooling = orig_rec
                        self.daily_cooling[:] = saved_dc
                    return plan
                return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)

        class V5_EconFix(EconFixMixin, Base):
            pass
        return V5_EconFix

    if arm_name == "M_EnergyTankDrain":
        class EnergyTankDrainMixin:
            """Exact boiler tank energy-balance (C = 6.27 MJ/K) end-of-day drawdown:
            shut burner off (target=310 K) once stored tank energy above 310 K exceeds
            remaining expected coil demand to closing AND coils have safe temperature margin.
            """
            TANK_J_PER_K = 4180.0 * 1000.0 * 1.5  # 6.27 MJ/K from boiler.py

            def reset(self):
                super().reset()
                self._etd_hour = 0.0
                self._etd_coil_ema = 0.0

            def _targets(self, obs, estimate, hour, day):
                self._etd_hour = float(hour)
                return super()._targets(obs, estimate, hour, day)

            def _decide(self, obs):
                action = super()._decide(obs)
                if not getattr(self, "water_slot", None) or not self.applied:
                    return action
                conductance, supply, heat = self.applied[-1][:3]
                q_tot = float(np.sum(heat))
                self._etd_coil_ema = 0.7 * self._etd_coil_ema + 0.3 * q_tot
                h_left = self.day_end - self._etd_hour
                if not (self._pc_now and 0.0 < h_left <= 1.25 and q_tot > 10.0):
                    return action

                arr = np.asarray(obs, dtype=float).reshape(-1)
                wcol = self.water_col[0] if isinstance(self.water_col, (list, tuple)) else self.water_col
                water_now = self._kelvin(arr[wcol], "supply_water_temperature_sensor", 330.0) if wcol is not None else 330.0
                full = self.COIL_WK * math.sqrt(20.0)
                need = float(np.max(supply + heat / (self.WATER_HEADROOM * full)))
                e_stored = self.TANK_J_PER_K * max(0.0, water_now - 310.0)
                e_rem = max(q_tot, self._etd_coil_ema) * (h_left * 3600.0)
                # Only drain if tank energy comfortably covers remaining draw AND coils have >= 1.5 K margin
                if e_stored >= 1.15 * e_rem and water_now >= need + 1.5:
                    action["continuous_action"][self.water_slot[0]] = self._encode(
                        "supply_water_temperature_setpoint", 310.0, 310.0, 350.0
                    )
                return action

        class V5_EnergyTankDrain(EnergyTankDrainMixin, Base):
            pass
        return V5_EnergyTankDrain

    if arm_name == "M_AdaptPrechargeT":
        class AdaptPrechargeTMixin:
            """Scale cold-morning boiler tank precharge target smoothly with outdoor cold
            (314 K at +6 C up to 326 K at -14 C) instead of flat 326 K whenever min_out < 280 K.
            """
            def _decide(self, obs):
                action = super()._decide(obs)
                if not getattr(self, "water_slot", None) or not self.applied:
                    return action
                if self._pc_now:
                    return action
                arr = np.asarray(obs, dtype=float).reshape(-1)
                temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
                temps = [t for t in temps if np.isfinite(t)]
                min_out = min(temps) if temps else 290.0
                if min_out < 280.0 and (self._pc_engaged or 0.0 < self._pc_h2s <= 0.75):
                    conductance, supply, heat = self.applied[-1][:3]
                    if not np.any(heat > 10.0):
                        # Precharge-only step: scale target with outdoor severity
                        t_pre = float(np.clip(314.0 + 0.6 * (280.0 - min_out), 314.0, float(self.HOT_WATER_ACTIVE)))
                        action["continuous_action"][self.water_slot[0]] = self._encode(
                            "supply_water_temperature_setpoint", t_pre, 310.0, 350.0
                        )
                return action

        class V5_AdaptPrechargeT(AdaptPrechargeTMixin, Base):
            pass
        return V5_AdaptPrechargeT

    if arm_name == "M_ExactReturnAir":
        class ExactReturnAirMixin:
            """Match simulator_flexible_floor_plan._recirculation_temps: refine _dispatch
            return-air weighting with a 2nd pass using the selected plan's actual flow
            when flow distribution shifts sharply from last_flow.
            """
            def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
                plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
                if not plan["run"]:
                    return plan
                old_w = self.last_flow[group]
                new_w = np.maximum(plan["conductance"] / self.AIR_WK, 1e-4)
                back_old = float(np.sum(old_w * temp) / max(np.sum(old_w), 1e-9))
                back_new = float(np.sum(new_w * temp) / max(np.sum(new_w), 1e-9))
                if abs(back_new - back_old) < 0.25:
                    return plan
                # Re-solve with updated last_flow matching actual current-step flow
                saved = self.last_flow[group].copy()
                self.last_flow[group] = new_w
                try:
                    plan2 = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
                finally:
                    self.last_flow[group] = saved
                return plan2

        class V5_ExactReturnAir(ExactReturnAirMixin, Base):
            pass
        return V5_ExactReturnAir

    raise ValueError(arm_name)


def run_job(args):
    case_name, cfg_str, arm_name, steps, seed = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(EXP_CWD)

    import numpy as np
    from smart_buildings import evaluate as ev

    Base = load_v5_base()
    PolicyCls = build_arm(Base, arm_name)

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(cfg_str)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    pol = ev.initialize_policy(PolicyCls, meta, env.action_spec())
    trk = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    ev.run_policy(env, trk, pol, steps)
    wall = time.perf_counter() - t0
    score = float(-np.mean(trk.rewards))
    comp = {}
    for row in (trk.reward_components or []):
        for k, v in row.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                comp[k] = comp.get(k, 0.0) + float(v)
    return {
        "case": case_name,
        "arm": arm_name,
        "score": score,
        "wall_s": round(wall, 1),
        "guarded": int(pol.stats.get("guarded_steps", 0)),
        "elec": round(comp.get("electricity_energy_cost", 0.0), 2),
        "gas": round(comp.get("natural_gas_energy_cost", 0.0), 2),
    }


if __name__ == "__main__":
    ARMS = ["V5_Base", "M_EconFix", "M_EnergyTankDrain", "M_AdaptPrechargeT", "M_ExactReturnAir"]
    tasks = [(c, p, a, 1440, 42) for a in ARMS for c, p in CASES]
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(run_job, tasks))
    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Done {len(tasks)} jobs in {time.perf_counter() - t_all:.1f}s -> {OUT_JSON}")

    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[r["case"]] = r
    base = by_arm["V5_Base"]
    base_mean = sum(base[c]["score"] for c, _ in CASES) / len(CASES)

    print(f"\n{'Arm':20s} | {'6-OOD Mean':>10s} | {'dAgg%':>8s} | {'dAvg%':>8s} | {'W/T/L':>7s} | {'Guarded':>7s}")
    print("-" * 76)
    for arm in ARMS:
        d = by_arm[arm]
        mean = sum(d[c]["score"] for c, _ in CASES) / len(CASES)
        d_agg = 100.0 * (mean - base_mean) / base_mean
        pcts = [100.0 * (d[c]["score"] - base[c]["score"]) / base[c]["score"] for c, _ in CASES]
        d_avg = sum(pcts) / len(pcts)
        w = sum(1 for p in pcts if p < -1e-4)
        l = sum(1 for p in pcts if p > 1e-4)
        t = len(pcts) - w - l
        g = sum(d[c]["guarded"] for c, _ in CASES)
        print(f"{arm:20s} | {mean:10.6f} | {d_agg:+7.3f}% | {d_avg:+7.3f}% | {w}/{t}/{l:>1d}   | {g:7d}")
    print("\nPer-case % vs V5_Base:")
    for arm in ARMS[1:]:
        d = by_arm[arm]
        parts = [f"{c}:{100.0*(d[c]['score']-base[c]['score'])/base[c]['score']:+.3f}%" for c, _ in CASES]
        print(f"  {arm:18s}: " + "  ".join(parts))
