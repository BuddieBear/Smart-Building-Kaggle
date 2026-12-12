"""Screen base policies and Offline RL (IQL) inference modes on the 6 UNSEEN compact OOD scenarios (full 8640 steps)."""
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
import numpy as np
import eval_runner as er


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--policies",
        nargs="+",
        default=[
            "mpc",
            "earlier",
            "rl_policies:iql_actor_raw",
            "rl_policies:iql_actor_lcb_a05",
            "rl_policies:iql_actor_lcb_a10",
            "rl_policies:iql_qopt_lcb",
            "rl_policies:iql_qopt_lcb_strict",
        ],
    )
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--tag", default="ood")
    a = ap.parse_args()

    ood_root = str(ROOT / "ood_scenarios")
    scens = sorted(
        f"{b.name}/{w.name}"
        for b in (ROOT / "ood_scenarios").iterdir() if b.is_dir()
        for w in b.iterdir() if (w / "config.gin").exists()
    )
    print(f"Screening {len(a.policies)} policies on {len(scens)} UNSEEN OOD scenarios (steps={a.steps}): {scens}", flush=True)

    summary = {}
    for pol in a.policies:
        name = pol.split(":")[-1]
        outdir = str(ROOT / "results" / f"{a.tag}_{name}")
        jobs = [(pol, sc, a.steps, outdir, ood_root) for sc in scens]
        t0 = time.time()
        with Pool(min(a.procs, len(jobs))) as p:
            res = list(p.imap_unordered(er.run_one, jobs, chunksize=1))
        res_map = {r["scen"]: r for r in res}
        mean_loss = float(np.mean([r["mean_loss"] for r in res]))
        fails = sum(r["failures"] for r in res)
        summary[name] = (mean_loss, fails, res_map)
        print(f"==> {name:22s}: mean_loss={mean_loss:.6f} | failures={fails} | {time.time()-t0:.0f}s", flush=True)

    print("\n================ OOD UNSEEN-BUILDING SCREENING TABLE ================")
    base_name = a.policies[0].split(":")[-1]
    base_loss, _, base_map = summary[base_name]
    header = f"{'policy':22s} | {'mean_loss':>10s} | {'delta':>10s} | {'pct':>7s} | {'wins':>5s} | {'fail':>4s}"
    print(header)
    print("-" * len(header))
    for pol in a.policies:
        name = pol.split(":")[-1]
        ml, fails, rmap = summary[name]
        d = ml - base_loss
        pct = 100.0 * d / base_loss
        wins = sum(1 for sc in scens if rmap[sc]["mean_loss"] < base_map[sc]["mean_loss"])
        print(f"{name:22s} | {ml:10.6f} | {d:+10.6f} | {pct:+6.2f}% | {wins:2d}/{len(scens):<2d} | {fails:4d}")
    print("\nPer-scenario details:")
    for sc in scens:
        line = f"  {sc:28s}: " + " | ".join(
            f"{pol.split(':')[-1]}={summary[pol.split(':')[-1]][2][sc]['mean_loss']:.6f}"
            for pol in a.policies
        )
        print(line)


if __name__ == "__main__":
    main()
