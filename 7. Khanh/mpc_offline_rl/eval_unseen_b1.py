"""Paired 10-day (2880-step) verification on the 3rd completely UNSEEN building (`building_train_1`:
fairbanks_1 [#1 weight cold], phoenix_5 [#1 weight hot], atlanta_2 [notebook demo scenario]).
Reuses cached Wave 2C results for earlier/mpc on fairbanks_1 where available.
"""
import json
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


def main():
    steps = 2880
    jobs = [
        ("mbrl_factories:prod_mopo_k07", "building_train_1/fairbanks_1", steps, str(ROOT / "results" / "b1_mbrl"), None),
        ("earlier", "building_train_1/phoenix_5", steps, str(ROOT / "results" / "b1_earlier"), None),
        ("mpc", "building_train_1/phoenix_5", steps, str(ROOT / "results" / "b1_mpc"), None),
        ("mbrl_factories:prod_mopo_k07", "building_train_1/phoenix_5", steps, str(ROOT / "results" / "b1_mbrl"), None),
        ("mpc", "building_train_1/atlanta_2", steps, str(ROOT / "results" / "b1_mpc"), None),
        ("mbrl_factories:prod_mopo_k07", "building_train_1/atlanta_2", steps, str(ROOT / "results" / "b1_mbrl"), None),
    ]
    t0 = time.time()
    print(f"Running {len(jobs)} parallel 2880-step jobs on UNSEEN building_train_1...", flush=True)
    with Pool(6) as p:
        res = list(p.imap_unordered(er.run_one, jobs, chunksize=1))
    print(f"Done in {(time.time()-t0)/60:.1f} min\n")

    # Also load cached fairbanks_1 for earlier and mpc from wave2c
    cache = {}
    for pol_lbl, fname in [
        ("earlier", ROOT / "results" / "wave2c_earlier" / "building_train_1__fairbanks_1.json"),
        ("mpc", ROOT / "results" / "wave2c_mpc" / "building_train_1__fairbanks_1.json"),
    ]:
        if fname.exists():
            d = json.load(open(fname))
            cache[(pol_lbl, "building_train_1/fairbanks_1")] = d["mean_loss"]

    for r in res:
        pol_lbl = "mbrl_mopo" if "prod_mopo_k07" in r["policy"] else r["policy"]
        cache[(pol_lbl, r["scen"])] = r["mean_loss"]

    print(f"{'Unseen building_train_1 scen':32s} | {'earlier':>9s} {'mpc':>9s} {'mbrl_mopo':>9s} | {'vs_mpc':>16s}")
    print("-" * 86)
    for sc in ("building_train_1/fairbanks_1", "building_train_1/phoenix_5", "building_train_1/atlanta_2"):
        e = cache.get(("earlier", sc), float("nan"))
        m = cache.get(("mpc", sc), float("nan"))
        o = cache.get(("mbrl_mopo", sc), float("nan"))
        d = o - m
        pct = 100.0 * d / m if np.isfinite(m) else float("nan")
        e_s = f"{e:.6f}" if np.isfinite(e) else "    n/a  "
        print(f"{sc:32s} | {e_s:>9s} {m:9.6f} {o:9.6f} | {d:+.6f} ({pct:+.2f}%)")


if __name__ == "__main__":
    main()
