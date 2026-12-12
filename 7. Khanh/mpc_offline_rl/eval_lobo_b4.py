"""Closed-loop Leave-One-Building-Out (LOBO) validation on UNSEEN building_train_4
(trained ONLY on building_train_2 + building_train_5) across 4 diverse climates.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
ROOT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(ROOT / ".mplcache")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))
sys.path.insert(0, str(ROOT.parent / "starter-kit"))

import numpy as np
import eval_runner as er

SCENS = [
    "building_train_4/denver_2",
    "building_train_4/singapore_3",
    "building_train_4/atlanta_5",
    "building_train_4/phoenix_8",
]


def run_one(args):
    spec, scen, steps = args
    ev, env, meta = er.make_env(scen, scen_root=None)
    cls = er.resolve_policy(spec)
    pol = ev.initialize_policy(cls, meta, env.action_spec())
    total, rows = er.run_episode(env, ev, pol, steps, log=True)
    n = len(rows)
    comf = float(np.mean([-0.6 * r[3] for r in rows]))
    eng = float(np.mean([0.2 * r[4] + 0.2 * r[5] for r in rows]))
    return dict(spec=spec, scen=scen, mean_loss=abs(total) / n, comf=comf, eng=eng, fail=int(pol._failures))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1728)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument(
        "--policies",
        nargs="+",
        default=[
            "mpc",
            "mbrl_factories:exact_ahu_only",
            "mbrl_factories:lobo_d2",
            "mbrl_factories:lobo_d12",
            "mbrl_factories:lobo_dg",
            "mbrl_factories:lobo_mopo_k07",
            "mbrl_factories:lobo_mopo_k10",
        ],
    )
    a = ap.parse_args()

    jobs = [(p, sc, a.steps) for p in a.policies for sc in SCENS]
    t0 = time.time()
    print(f"LOBO closed-loop check on UNSEEN building_train_4 ({len(jobs)} jobs, {a.steps} steps)...", flush=True)
    with Pool(a.procs) as pool:
        res = list(pool.imap_unordered(run_one, jobs, chunksize=1))
    print(f"Done in {(time.time()-t0)/60:.1f} min\n")

    by_p = {}
    for r in res:
        by_p.setdefault(r["spec"], {})[r["scen"]] = r

    base_ml = float(np.mean([by_p["mpc"][s]["mean_loss"] for s in SCENS]))
    print(f"{'Policy':28s} | {'MeanLoss':>9s} {'%vs_mpc':>8s} {'Fail':>4s} | " + " | ".join(f"{s.split('/')[-1]:>14s}" for s in SCENS))
    print("-" * 124)
    for p in a.policies:
        nm = p.split(":")[-1]
        ml = float(np.mean([by_p[p][s]["mean_loss"] for s in SCENS]))
        fl = sum(by_p[p][s]["fail"] for s in SCENS)
        cells = []
        for s in SCENS:
            ds = by_p[p][s]["mean_loss"] - by_p["mpc"][s]["mean_loss"]
            pct = 100.0 * ds / by_p["mpc"][s]["mean_loss"]
            dc = by_p[p][s]["comf"] - by_p["mpc"][s]["comf"]
            cells.append(f"{pct:+6.2f}%({dc:+.4f})")
        print(f"{nm:28s} | {ml:9.6f} {100*(ml-base_ml)/base_ml:+7.2f}% {fl:4d} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
