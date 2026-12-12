"""Full 30-day (8,640-step, seed 42) validation of top V5PrechargeClean candidates:
  - V5_Base
  - C15_GainClamp_075_200
  - C18_Preheat_095_S20
  - C19_Preheat_095_Cap20
  - C17_Preheat_110_S25
  - C15_C18_Combo

Suites:
  --suite ood6       : 6 unseen OOD buildings (36 jobs, run on Local PC)
  --suite fairbanks2 : fairbanks_1 + fairbanks_8 (12 jobs, run on Colab)
"""
import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

IS_COLAB = Path("/content/v5_30d").exists()
if IS_COLAB:
    BASE_WORK = Path("/content/v5_30d")
    KIT = BASE_WORK / "starter-kit"
    NB_PATH = BASE_WORK / "SCE_ArrivalCap_DualZero_V5PrechargeClean.ipynb"
    EXP_CWD = str(BASE_WORK / "5. Experiment" / "dispatch_experiments")
    DATA_VAL = BASE_WORK / "6. Data" / "expanded_panel" / "validation" / "cases"
    OUT_DIR = BASE_WORK
else:
    KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
    NB_PATH = Path(r"C:\Users\dat\.gemini\antigravity\brain\b589b0bc-bd8c-47c5-8b45-5818fbd58a04\.user_uploaded\media_1796993772626_3b3f515b.ipynb")
    EXP_CWD = r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"
    DATA_VAL = Path(r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases")
    OUT_DIR = Path(__file__).resolve().parent

OOD6_CASES = [
    ("972800_minn", str(DATA_VAL / "building_972800/minneapolis_blend/config.gin"), EXP_CWD),
    ("972901_sg2",  str(DATA_VAL / "building_972901/singapore_blend_2/config.gin"), EXP_CWD),
    ("973000_den",  str(DATA_VAL / "building_973000/denver_blend/config.gin"), EXP_CWD),
    ("973103_den2", str(DATA_VAL / "building_973103/denver_blend_2/config.gin"), EXP_CWD),
    ("973200_sg",   str(DATA_VAL / "building_973200/singapore_blend/config.gin"), EXP_CWD),
    ("973300_minn", str(DATA_VAL / "building_973300/minneapolis_blend/config.gin"), EXP_CWD),
]

TS_DIR = KIT / "smart_buildings" / "training_scenarios"
FAIRBANKS2_CASES = [
    ("fairbanks_1", str(TS_DIR / "building_train_1/fairbanks_1/config.gin"), str(KIT)),
    ("fairbanks_8", str(TS_DIR / "building_train_8/fairbanks_8/config.gin"), str(KIT)),
]

ARMS = [
    "V5_Base",
    "C15_GainClamp_075_200",
    "C18_Preheat_095_S20",
    "C19_Preheat_095_Cap20",
    "C17_Preheat_110_S25",
    "C15_C18_Combo",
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

    if arm == "V5_Base":
        return Base

    if arm == "C15_GainClamp_075_200":
        class GainClampWiderMixin:
            def _observe(self, reading):
                super()._observe(reading)
                self.gain = np.clip(self.gain, 0.75 * self.gain0, 2.00 * self.gain0)
        class P(GainClampWiderMixin, Base):
            pass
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

    if arm == "C17_Preheat_110_S25":
        class P(Base):
            PREHEAT_CURVE_K = 1.10
            PREHEAT_SAFE_H = 0.25
        return P

    if arm == "C15_C18_Combo":
        class GainClampWiderMixin:
            def _observe(self, reading):
                super()._observe(reading)
                self.gain = np.clip(self.gain, 0.75 * self.gain0, 2.00 * self.gain0)
        class P(GainClampWiderMixin, Base):
            PREHEAT_CURVE_K = 0.95
            PREHEAT_SAFE_H = 0.20
        return P

    raise ValueError(f"Unknown arm: {arm}")


def run_job(args):
    case_name, cfg_str, cwd_str, arm_name, steps, seed = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(cwd_str)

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


def print_summary(rows, cases, arms):
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[r["case"]] = r
    base = by_arm["V5_Base"]
    base_mean = sum(base[c]["score"] for c, _, _ in cases) / len(cases)

    print(f"\n{'Arm':24s} | {'Mean':>10s} | {'dAgg%':>8s} | {'dAvg%':>8s} | {'W/T/L':>7s} | {'RegSum':>7s} | {'G':>2s}", flush=True)
    print("-" * 86, flush=True)
    for arm in arms:
        d = by_arm[arm]
        mean = sum(d[c]["score"] for c, _, _ in cases) / len(cases)
        d_agg = 100.0 * (mean - base_mean) / base_mean
        pcts = [100.0 * (d[c]["score"] - base[c]["score"]) / base[c]["score"] for c, _, _ in cases]
        d_avg = sum(pcts) / len(pcts)
        w = sum(1 for p in pcts if p < -1e-4)
        l = sum(1 for p in pcts if p > 1e-4)
        t = len(pcts) - w - l
        reg = sum(d[c]["regret_sum"] for c, _, _ in cases)
        g = sum(d[c]["guarded"] for c, _, _ in cases)
        print(f"{arm:24s} | {mean:10.6f} | {d_agg:+7.3f}% | {d_avg:+7.3f}% | {w}/{t}/{l:>1d}   | {reg:7.3f} | {g:2d}", flush=True)

    print("\nPer-case deltas vs V5_Base:", flush=True)
    for c, _, _ in cases:
        b = base[c]["score"]
        parts = []
        for arm in arms[1:]:
            sc = by_arm[arm][c]["score"]
            dp = 100.0 * (sc - b) / b
            parts.append(f"{arm.split('_')[0]}:{dp:+.3f}%")
        print(f"  {c:14s} (base={b:.6f}): " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["ood6", "fairbanks2"], required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--steps", type=int, default=8640)
    args = parser.parse_args()

    cases = OOD6_CASES if args.suite == "ood6" else FAIRBANKS2_CASES
    tasks = [(c, p, cwd, a, args.steps, 42) for a in ARMS for c, p, cwd in cases]
    out_file = OUT_DIR / f"v5_30d_{args.suite}.json"
    partial_file = OUT_DIR / f"v5_30d_{args.suite}_partial.json"

    t_all = time.perf_counter()
    rows = []
    print(f"Starting {len(tasks)} jobs (steps={args.steps}, workers={args.workers}, suite={args.suite})...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_job, t): t for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            partial_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            elapsed = time.perf_counter() - t_all
            print(f"[{len(rows):2d}/{len(tasks)}] {r['arm']:22s} | {r['case']:12s} | score={r['score']:.6f} | reg={r['regret_sum']:7.3f} | G={r['guarded']} | {r['wall_s']}s (total {elapsed/60:.1f}m)", flush=True)

    out_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nDone {len(tasks)} jobs in {(time.perf_counter() - t_all)/60:.1f}m -> {out_file}", flush=True)
    print_summary(rows, cases, ARMS)
