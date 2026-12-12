"""Run SpatialRC v3 (exact Kaggle notebook code) on the 3 heavy OOD cases:
fb_961800, fb_962000, phx_961700 (8640 steps, seed 42, 3 parallel workers)."""
import argparse, hashlib, json, math, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent
KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
OUT_NB = BASE / "sce-arrivalcap-dualzero-spatialrc-v3-kaggle-submission.ipynb"
OUT_DIR = BASE / "v3_results"

CACHED_A = {
    "fb_961800": 0.04602561364639836,
    "fb_962000": 0.02674134314876887,
    "phx_961700": 0.015161326377697319,
}
CACHED_V2 = {
    "fb_961800": 0.045877875712696754,
    "fb_962000": 0.026589710013963163,
    "phx_961700": 0.015142913928772301,
}
CFG = {
    "fb_961800": BASE / "local_12jobs/scenarios/fb_961800/config.gin",
    "fb_962000": BASE / "local_12jobs/scenarios/fb_962000/config.gin",
    "phx_961700": BASE / "local_12jobs/scenarios/phx_961700/config.gin",
}


def worker(case, steps=8640, seed=42):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(BASE), str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(KIT)
    import numpy as np
    from smart_buildings import evaluate as ev

    nb = json.loads(OUT_NB.read_text(encoding="utf-8"))
    scope = {}
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if "SmartBuildingsInferenceServer" in s or "kaggle_evaluation" in s:
            continue
        exec(compile(s, f"nb#{i}", "exec"), scope)
    Cls = scope["SCE_ArrivalCap_DualZero_SpatialRC"]

    random.seed(seed)
    np.random.seed(seed)
    cfg = CFG[case]
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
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
        "case": case,
        "score_v3": score,
        "score_A": CACHED_A[case],
        "score_V2": CACHED_V2[case],
        "delta_v3_vs_A_pct": round((score - CACHED_A[case]) / CACHED_A[case] * 100, 4),
        "delta_v2_vs_A_pct": round((CACHED_V2[case] - CACHED_A[case]) / CACHED_A[case] * 100, 4),
        "wall": round(time.perf_counter() - t0, 1),
        "occ_sha": occ.hexdigest(),
        "stats": stats,
        "comps": {k: round(v, 5) for k, v in comps.items()},
    }
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / f"{case}_v3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[DONE]", case, out["score_v3"], out["delta_v3_vs_A_pct"], flush=True)


def launch(steps=8640):
    OUT_DIR.mkdir(exist_ok=True)
    py, me = sys.executable, str(Path(__file__).resolve())
    t0 = time.perf_counter()

    def run(case):
        with open(OUT_DIR / f"{case}.log", "w") as lf:
            rc = subprocess.run(
                [py, me, "--mode", "worker", "--case", case, "--steps", str(steps)],
                stdout=lf,
                stderr=subprocess.STDOUT,
            ).returncode
        print("[FINISHED]", case, rc, flush=True)
        return case, rc

    with ThreadPoolExecutor(3) as pool:
        rcs = dict(pool.map(run, list(CFG)))
    summ = {c: json.loads((OUT_DIR / f"{c}_v3.json").read_text(encoding="utf-8")) for c in CFG}
    ma = sum(CACHED_A[c] for c in CFG) / len(CFG)
    mv2 = sum(CACHED_V2[c] for c in CFG) / len(CFG)
    mv3 = sum(summ[c]["score_v3"] for c in CFG) / len(CFG)
    full = {
        "cases": summ,
        "mean_A": ma,
        "mean_V2": mv2,
        "mean_V3": mv3,
        "mean_delta_v2_pct": round((mv2 - ma) / ma * 100, 4),
        "mean_delta_v3_pct": round((mv3 - ma) / ma * 100, 4),
        "return_codes": rcs,
        "total_wall_seconds": round(time.perf_counter() - t0, 1),
    }
    (OUT_DIR / "v3_heavy3_summary.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(json.dumps(full, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["worker", "launch"], required=True)
    ap.add_argument("--case", default="fb_961800")
    ap.add_argument("--steps", type=int, default=8640)
    a = ap.parse_args()
    if a.mode == "worker":
        worker(a.case, a.steps)
    else:
        launch(a.steps)
