"""Batch 3 (C17..C24, 48 jobs on Local PC, 1,440 steps = 5 days, seed 42)
on top of SCE_ArrivalCap_DualZero_V5PrechargeClean across all 6 unseen OOD buildings.
Reuses cached V5_Base from v5_16batch_pc_5day.json (same PC, same seed, same code).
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
OUT_DIR = Path(__file__).resolve().parent
BASE_CACHE = OUT_DIR / "v5_16batch_pc_5day.json"

CASES = [
    ("972800_minn", str(DATA_VAL / "building_972800/minneapolis_blend/config.gin")),
    ("972901_sg2",  str(DATA_VAL / "building_972901/singapore_blend_2/config.gin")),
    ("973000_den",  str(DATA_VAL / "building_973000/denver_blend/config.gin")),
    ("973103_den2", str(DATA_VAL / "building_973103/denver_blend_2/config.gin")),
    ("973200_sg",   str(DATA_VAL / "building_973200/singapore_blend/config.gin")),
    ("973300_minn", str(DATA_VAL / "building_973300/minneapolis_blend/config.gin")),
]

BATCH3_ARMS = [
    "C17_Preheat_110_S25",
    "C18_Preheat_095_S20",
    "C19_Preheat_095_Cap20",
    "C20_Preheat_095_LS13",
    "C21_LongLead_Max5h",
    "C22_Precharge_322K",
    "C23_BaseMargin_004",
    "C24_CoolPre_035_Hot",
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


def build_arm(Base, arm):
    import numpy as np

    if arm == "C17_Preheat_110_S25":
        class P(Base):
            PREHEAT_CURVE_K = 1.10
            PREHEAT_SAFE_H = 0.25
        return P

    if arm == "C18_Preheat_095_S20":
        class P(Base):
            PREHEAT_CURVE_K = 0.95
            PREHEAT_SAFE_H = 0.20
        return P

    if arm == "C19_Preheat_095_Cap20":
        class Cap20Mixin:
            def _targets(self, obs, estimate, hour, day):
                low, high, now, engaged = super()._targets(obs, estimate, hour, day)
                if not now and engaged:
                    h2s = self._hours_to_start(hour, day)
                    if 0.25 < h2s <= 2.5:
                        ls = max(1.0, float(getattr(self, "lead_scale", 1.0)))
                        old_drop = (0.65 / ls) * min(max(0.0, h2s - 0.30), 1.5) if h2s > 0.30 else 0.0
                        new_drop = (0.95 / ls) * min(h2s - 0.25, 2.0)
                        low = np.clip(low + old_drop - new_drop, self.comfort[0] - 10.0, self.comfort[0])
                return low, high, now, engaged
        class P(Cap20Mixin, Base):
            pass
        return P

    if arm == "C20_Preheat_095_LS13":
        class LS13Mixin:
            def _targets(self, obs, estimate, hour, day):
                low, high, now, engaged = super()._targets(obs, estimate, hour, day)
                if not now and engaged:
                    h2s = self._hours_to_start(hour, day)
                    if 0.25 < h2s <= 2.5:
                        ls = max(1.0, float(getattr(self, "lead_scale", 1.0)))
                        old_drop = (0.65 / ls) * min(max(0.0, h2s - 0.30), 1.5) if h2s > 0.30 else 0.0
                        new_drop = (0.95 / (ls ** 1.3)) * min(h2s - 0.25, 1.5)
                        low = np.clip(low + old_drop - new_drop, self.comfort[0] - 10.0, self.comfort[0])
                return low, high, now, engaged
        class P(LS13Mixin, Base):
            pass
        return P

    if arm == "C21_LongLead_Max5h":
        class P(Base):
            LONG_LEAD_MAX_HOURS = 5.0
        return P

    if arm == "C22_Precharge_322K":
        class Pre322Mixin:
            def _decide(self, obs):
                action = super()._decide(obs)
                if not getattr(self, "water_slot", None) or not self.applied or self._pc_now:
                    return action
                arr = np.asarray(obs, dtype=float).reshape(-1)
                temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
                temps = [t for t in temps if np.isfinite(t)]
                min_out = min(temps) if temps else 290.0
                if min_out < 280.0 and (self._pc_engaged or 0.0 < self._pc_h2s <= 0.75):
                    conductance, supply, heat = self.applied[-1][:3]
                    if not np.any(heat > 10.0):
                        action["continuous_action"][self.water_slot[0]] = self._encode(
                            "supply_water_temperature_setpoint", 322.0, 310.0, 350.0
                        )
                return action
        class P(Pre322Mixin, Base):
            pass
        return P

    if arm == "C23_BaseMargin_004":
        class P(Base):
            BASE_MARGIN = 0.04
        return P

    if arm == "C24_CoolPre_035_Hot":
        class CoolPreHotMixin:
            def _targets(self, obs, estimate, hour, day):
                low, high, now, engaged = super()._targets(obs, estimate, hour, day)
                if not now and engaged:
                    h2s = self._hours_to_start(hour, day)
                    if 0.20 < h2s <= 1.5:
                        arr = np.asarray(obs, dtype=float).reshape(-1)
                        temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
                        temps = [t for t in temps if np.isfinite(t)]
                        med_out = float(np.median(temps)) if temps else 290.0
                        if med_out > 296.0:
                            lift = 0.35 * min(h2s - 0.20, 1.0)
                            high = np.minimum(self.comfort[1] + 6.0, high + lift)
                return low, high, now, engaged
        class P(CoolPreHotMixin, Base):
            pass
        return P

    raise ValueError(arm)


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
    regret_sum = 0.0
    for row in (trk.reward_components or []):
        v = row.get("normalized_productivity_regret", 0.0)
        if isinstance(v, (int, float)) and math.isfinite(v):
            regret_sum += float(-v)
    return {
        "case": case_name,
        "arm": arm_name,
        "score": score,
        "regret_sum": round(regret_sum, 4),
        "wall_s": round(wall, 1),
        "guarded": int(pol.stats.get("guarded_steps", 0)),
    }


if __name__ == "__main__":
    cached_rows = json.loads(BASE_CACHE.read_text(encoding="utf-8"))
    base = {r["case"]: r for r in cached_rows if r["arm"] == "V5_Base"}
    base_mean = sum(base[c]["score"] for c, _ in CASES) / len(CASES)

    tasks = [(c, p, a, 1440, 42) for a in BATCH3_ARMS for c, p in CASES]
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(run_job, tasks))
    out_file = OUT_DIR / "v5_batch3_pc_5day.json"
    out_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Done {len(tasks)} jobs in {time.perf_counter() - t_all:.1f}s -> {out_file}")

    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[r["case"]] = r

    print(f"\n{'Arm':24s} | {'6-OOD Mean':>10s} | {'dAgg%':>8s} | {'dAvg%':>8s} | {'W/T/L':>7s} | {'RegSum':>7s} | {'G':>2s}")
    print("-" * 86)
    b_reg = sum(base[c]["regret_sum"] for c, _ in CASES)
    print(f"{'V5_Base (cached)':24s} | {base_mean:10.6f} |  +0.000% |  +0.000% | 0/6/0   | {b_reg:7.3f} |  0")
    for arm in BATCH3_ARMS:
        d = by_arm[arm]
        mean = sum(d[c]["score"] for c, _ in CASES) / len(CASES)
        d_agg = 100.0 * (mean - base_mean) / base_mean
        pcts = [100.0 * (d[c]["score"] - base[c]["score"]) / base[c]["score"] for c, _ in CASES]
        d_avg = sum(pcts) / len(pcts)
        w = sum(1 for p in pcts if p < -1e-4)
        l = sum(1 for p in pcts if p > 1e-4)
        t = len(pcts) - w - l
        reg = sum(d[c]["regret_sum"] for c, _ in CASES)
        g = sum(d[c]["guarded"] for c, _ in CASES)
        print(f"{arm:24s} | {mean:10.6f} | {d_agg:+7.3f}% | {d_avg:+7.3f}% | {w}/{t}/{l:>1d}   | {reg:7.3f} | {g:2d}")
