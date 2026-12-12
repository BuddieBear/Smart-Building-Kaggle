"""Run 2 parallel 8640-step jobs on phx_962200 for Kaggle notebook v2 and v3."""
import argparse, hashlib, json, math, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent
KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
OUT_DIR = BASE / "phx962200_results"
CFG = BASE / "local_12jobs/scenarios/phx_962200/config.gin"

NB_V2 = BASE / "sce-arrivalcap-dualzero-spatialrc-kaggle-submission.ipynb"
NB_V3 = BASE / "sce-arrivalcap-dualzero-spatialrc-v3-kaggle-submission.ipynb"

CACHED_A = 0.0022848208334923788
CACHED_V1 = 0.0022765461196534624


def worker(ver, steps=8640, seed=42):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(BASE), str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(KIT)
    import numpy as np
    from smart_buildings import evaluate as ev

    nb_path = NB_V2 if ver == "v2" else NB_V3
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    scope = {}
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if "SmartBuildingsInferenceServer" in s or "kaggle_evaluation" in s:
            continue
        exec(compile(s, f"{nb_path.name}#{i}", "exec"), scope)
    Cls = scope["SCE_ArrivalCap_DualZero_SpatialRC"]

    random.seed(seed)
    np.random.seed(seed)
    env = ev.load_hybrid_environment(CFG)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, CFG.parent)
    policy = ev.initialize_policy(Cls, meta, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    res = ev.run_policy(env, tracker, policy, steps)
    assert res["num_steps"] == steps and np.isfinite(tracker.rewards).all()

    occ = hashlib.sha256()
    for o in tracker.occupancy:
        occ.update(f"{float(o):.3f};".encode())

    comps = {}
    for row in (tracker.reward_components or []):
        for k, v in row.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                comps[k] = comps.get(k, 0.0) + float(v)

    stats = {
        k: (float(v) if isinstance(v, float) else int(v))
        for k, v in policy.stats.items()
        if isinstance(v, (int, float))
    }
    score = float(-res["mean_reward"])
    out = {
        "case": "phx_962200",
        "ver": ver,
        "score": score,
        "score_A": CACHED_A,
        "score_V1": CACHED_V1,
        "delta_vs_A_pct": round((score - CACHED_A) / CACHED_A * 100, 4),
        "wall": round(time.perf_counter() - t0, 1),
        "occ_sha": occ.hexdigest(),
        "stats": stats,
        "comps": {k: round(v, 5) for k, v in comps.items()},
    }
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / f"phx_962200_{ver}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[DONE] phx_962200_{ver} score={score:.7f} delta={out['delta_vs_A_pct']}% wall={out['wall']}s", flush=True)


def launch(steps=8640):
    OUT_DIR.mkdir(exist_ok=True)
    py, me = sys.executable, str(Path(__file__).resolve())
    t0 = time.perf_counter()

    def run(ver):
        with open(OUT_DIR / f"phx_962200_{ver}.log", "w") as lf:
            rc = subprocess.run(
                [py, me, "--mode", "worker", "--ver", ver, "--steps", str(steps)],
                stdout=lf,
                stderr=subprocess.STDOUT,
            ).returncode
        print(f"[FINISHED] phx_962200_{ver} rc={rc}", flush=True)
        return ver, rc

    with ThreadPoolExecutor(2) as pool:
        rcs = dict(pool.map(run, ["v2", "v3"]))
    v2 = json.loads((OUT_DIR / "phx_962200_v2.json").read_text(encoding="utf-8"))
    v3 = json.loads((OUT_DIR / "phx_962200_v3.json").read_text(encoding="utf-8"))
    full = {
        "case": "phx_962200",
        "score_A": CACHED_A,
        "score_V1": CACHED_V1,
        "score_V2": v2["score"],
        "score_V3": v3["score"],
        "delta_v1_pct": round((CACHED_V1 - CACHED_A) / CACHED_A * 100, 4),
        "delta_v2_pct": v2["delta_vs_A_pct"],
        "delta_v3_pct": v3["delta_vs_A_pct"],
        "v2_stats": v2["stats"],
        "v3_stats": v3["stats"],
        "v2_comps": v2["comps"],
        "v3_comps": v3["comps"],
        "return_codes": rcs,
        "total_wall_seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(json.dumps(full, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["worker", "launch"], required=True)
    ap.add_argument("--ver", choices=["v2", "v3"], default="v2")
    ap.add_argument("--steps", type=int, default=8640)
    a = ap.parse_args()
    if a.mode == "worker":
        worker(a.ver, a.steps)
    else:
        launch(a.steps)
