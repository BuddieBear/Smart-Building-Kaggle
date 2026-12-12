"""4-worker parallel queue runner for the 6 Local OOD cases (12 jobs = 6 cases x A/B).
Climates: Fairbanks (2), Phoenix (2), Atlanta (2) — 0 overlap with Colab.
"""
import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path(__file__).resolve().parent
KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
LOC_DIR = BASE / "local_12jobs"
RES_DIR = LOC_DIR / "results"


def run_worker(cid, label, cfg_path, arm, steps=8640, seed=42):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(BASE), str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(KIT)

    import numpy as np
    from smart_buildings import evaluate as ev
    from run_spatial_rc_ab import load_baseline_class, build_spatial_rc_class

    BaseCls, nb_sha = load_baseline_class()
    PolicyCls = BaseCls if arm == "A" else build_spatial_rc_class(BaseCls, enable_spatial=True)

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(cfg_path)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    policy = ev.initialize_policy(PolicyCls, meta, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    res = ev.run_policy(env, tracker, policy, steps)
    wall = time.perf_counter() - t0
    assert res["num_steps"] == steps and np.isfinite(tracker.rewards).all()

    occ_sig = hashlib.sha256()
    for o in tracker.occupancy:
        occ_sig.update(f"{float(o):.3f};".encode())

    comp_sums = {}
    for row in (tracker.reward_components or []):
        for k, v in row.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                comp_sums[k] = comp_sums.get(k, 0.0) + float(v)

    out = {
        "case_id": cid,
        "label": label,
        "arm": arm,
        "policy": "StableCoolingEconomizer" if arm == "A" else "SpatialRCGraphEconomizer",
        "notebook_sha256": nb_sha,
        "steps": steps,
        "seed": seed,
        "score": float(-res["mean_reward"]),
        "total_reward": float(res["total_reward"]),
        "wall_seconds": round(wall, 2),
        "guarded_steps": int(policy.stats.get("guarded_steps", 0)),
        "occupancy_sha256": occ_sig.hexdigest(),
        "reward_component_sums": {k: round(v, 5) for k, v in comp_sums.items()},
        "rc_updates": int(policy.stats.get("rc_updates", 0)),
        "rc_theta_ext": float(policy.stats.get("rc_theta_ext", 0.0)),
        "rc_theta_int": float(policy.stats.get("rc_theta_int", 0.0)),
    }
    RES_DIR.mkdir(parents=True, exist_ok=True)
    (RES_DIR / f"{cid}_{arm}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[DONE] {cid}_{arm} | score={out['score']:.7f} | {wall:.1f}s | guarded={out['guarded_steps']} | "
        f"th=({out['rc_theta_ext']:.3f}, {out['rc_theta_int']:.3f})",
        flush=True,
    )


def update_summary(manifest):
    summary = {"cases": {}}
    for item in manifest:
        cid = item["id"]
        fa, fb = RES_DIR / f"{cid}_A.json", RES_DIR / f"{cid}_B.json"
        if fa.exists() and fb.exists():
            a = json.loads(fa.read_text(encoding="utf-8"))
            b = json.loads(fb.read_text(encoding="utf-8"))
            pct = (b["score"] - a["score"]) / a["score"] * 100.0
            summary["cases"][cid] = {
                "label": item["label"],
                "score_A": a["score"],
                "score_B": b["score"],
                "delta_pct": round(pct, 4),
                "occ_match": a["occupancy_sha256"] == b["occupancy_sha256"],
                "guarded_A": a["guarded_steps"],
                "guarded_B": b["guarded_steps"],
                "rc_theta_ext": round(b["rc_theta_ext"], 4),
                "rc_theta_int": round(b["rc_theta_int"], 4),
                "wall_A": a["wall_seconds"],
                "wall_B": b["wall_seconds"],
                "comps_A": a["reward_component_sums"],
                "comps_B": b["reward_component_sums"],
            }
    if len(summary["cases"]) == len(manifest):
        ma = sum(v["score_A"] for v in summary["cases"].values()) / len(manifest)
        mb = sum(v["score_B"] for v in summary["cases"].values()) / len(manifest)
        summary["mean_A"] = ma
        summary["mean_B"] = mb
        summary["mean_delta_pct"] = round((mb - ma) / ma * 100.0, 4)
    (RES_DIR / "local_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["launch", "worker"], required=True)
    p.add_argument("--cid", default="")
    p.add_argument("--label", default="")
    p.add_argument("--cfg", default="")
    p.add_argument("--arm", default="A")
    p.add_argument("--steps", type=int, default=8640)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    if args.mode == "worker":
        run_worker(args.cid, args.label, args.cfg, args.arm, steps=args.steps)
        return

    manifest = json.loads((LOC_DIR / "manifest.json").read_text(encoding="utf-8"))
    RES_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(it["id"], it["label"], it["config"], arm) for it in manifest for arm in ("A", "B")]
    py = sys.executable
    script = str(Path(__file__).resolve())
    t0 = time.perf_counter()

    def _exec(job):
        cid, label, cfg, arm = job
        out_json = RES_DIR / f"{cid}_{arm}.json"
        if out_json.exists():
            print(f"[SKIP] {cid}_{arm} already completed.", flush=True)
            return 0
        log_f = RES_DIR / f"{cid}_{arm}.log"
        with log_f.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(
                [py, script, "--mode", "worker", "--cid", cid, "--label", label,
                 "--cfg", cfg, "--arm", arm, "--steps", str(args.steps)],
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
        update_summary(manifest)
        print(f"[FINISHED] {cid}_{arm} rc={proc.returncode}", flush=True)
        return proc.returncode

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        rcs = list(ex.map(_exec, jobs))

    summary = update_summary(manifest)
    summary["return_codes"] = rcs
    summary["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
    (RES_DIR / "local_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
