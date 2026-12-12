"""Fast 5-day (1,440-step, seed 42) screen of all 4 combinations of:
  - MM040     : MAX_MARGIN = 0.40
  - GR0025    : GAIN_RATE = 0.025
  - RegimeObs : RegimeHBD_ObsOnly (without overwriting fixed MM040 / GR0025)
on top of SCE_ArrivalCap_DualZero_Preheat06 (LB 0.00916) across 6-Unseen-OOD.
"""
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import run_p06_16batch_and_30d as m16
import run_p06_regime_5day as mr

COMBO_ARMS = [
    "Combo_MM040_GR0025",
    "Combo_MM040_RegimeObs",
    "Combo_GR0025_RegimeObs",
    "Combo_ALL3",
]


def build_combo_cls(Base, arm):
    if arm == "Combo_MM040_GR0025":
        class P(Base):
            MAX_MARGIN = 0.40
            GAIN_RATE = 0.025
        return P
    if arm == "Combo_MM040_RegimeObs":
        subset = mr.OBS_ONLY_KEYS - {"MAX_MARGIN"}
        RegCls = mr.make_regime_cls(Base, keys_subset=subset)
        class P(RegCls):
            MAX_MARGIN = 0.40
        return P
    if arm == "Combo_GR0025_RegimeObs":
        subset = mr.OBS_ONLY_KEYS - {"GAIN_RATE"}
        RegCls = mr.make_regime_cls(Base, keys_subset=subset)
        class P(RegCls):
            GAIN_RATE = 0.025
        return P
    if arm == "Combo_ALL3":
        subset = mr.OBS_ONLY_KEYS - {"MAX_MARGIN", "GAIN_RATE"}
        RegCls = mr.make_regime_cls(Base, keys_subset=subset)
        class P(RegCls):
            MAX_MARGIN = 0.40
            GAIN_RATE = 0.025
        return P
    raise ValueError(arm)


def run_job(args):
    case_name, cfg_str, cwd_str, arm_name, steps, seed = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(m16.KIT), str(m16.KIT / ".venv/Lib/site-packages")]
    os.chdir(cwd_str)

    import numpy as np
    from smart_buildings import evaluate as ev

    Base = m16.load_p06_base()
    PolicyCls = build_combo_cls(Base, arm_name)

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
    base_rows = [
        r for r in json.loads((OUT_DIR / "p06_16batch_5day.json").read_text(encoding="utf-8"))
        if r["arm"] == "P06_Base"
    ]
    tasks = [(c, p, cwd, a, 1440, 42) for a in COMBO_ARMS for c, p, cwd in m16.OOD6_CASES]
    rows_new = []
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(run_job, t): t for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            rows_new.append(r)
            print(
                f"[{len(rows_new):2d}/{len(tasks)}] {r['arm']:22s} | {r['case']:12s} | "
                f"score={r['score']:.6f} | reg={r['regret_sum']:6.3f} | G={r['guarded']} | {r['wall_s']}s",
                flush=True,
            )

    (OUT_DIR / "p06_combos_5day.json").write_text(json.dumps(rows_new, indent=2), encoding="utf-8")
    all_rows = base_rows + rows_new
    m16.summarize(all_rows, m16.OOD6_CASES, ["P06_Base"] + COMBO_ARMS)
