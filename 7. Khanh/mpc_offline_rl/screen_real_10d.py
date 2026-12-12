"""Fast 10-day (2880-step) screening on the 6 UNSEEN real shipped scenarios (building_train_7 & building_train_8),
comparing directly against the exact first-2880-step losses of Wave 2A (`earlier`) and Wave 2B (`mpc`)."""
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
import pandas as pd
import eval_runner as er

SCENS = [
    "building_train_8/fairbanks_8",
    "building_train_7/fairbanks_7",
    "building_train_8/phoenix_4",
    "building_train_7/atlanta_8",
    "building_train_7/denver_5",
    "building_train_7/singapore_6",
]


def load_ref_prefix(folder: Path, steps: int):
    out = {}
    for sc in SCENS:
        stem = sc.replace("/", "__")
        df = pd.read_csv(folder / f"{stem}.csv").iloc[:steps]
        out[sc] = dict(
            mean_loss=float(-df["reward"].mean()),
            comf=float(-0.6 * df["normalized_productivity_regret"].mean()),
            eng=float((0.2 * df["normalized_energy_cost"] + 0.2 * df["normalized_carbon_emission"]).mean()),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--policies",
        nargs="+",
        default=[
            "rl_policies:real_occ_qopt_lcb",
            "rl_policies:real_occ_qopt_strict",
            "rl_policies:real_occ_actor_lcb",
            "rl_policies:real_occ_probe",
        ],
    )
    ap.add_argument("--steps", type=int, default=2880)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()

    ref_e = load_ref_prefix(ROOT / "results" / "earlier", a.steps)
    ref_m = load_ref_prefix(ROOT / "results" / "mpc", a.steps)
    m_mean = float(np.mean([ref_m[s]["mean_loss"] for s in SCENS]))
    e_mean = float(np.mean([ref_e[s]["mean_loss"] for s in SCENS]))
    print(f"Reference ({a.steps} steps, 6 UNSEEN real shipped scenarios): earlier={e_mean:.6f} | mpc={m_mean:.6f}", flush=True)

    summary = {"earlier": (e_mean, 0, ref_e), "mpc": (m_mean, 0, ref_m)}
    for pol in a.policies:
        name = pol.split(":")[-1]
        outdir = str(ROOT / "results" / f"real10d_{name}")
        jobs = [(pol, sc, a.steps, outdir, None) for sc in SCENS]
        t0 = time.time()
        with Pool(min(a.procs, len(jobs))) as p:
            res = list(p.imap_unordered(er.run_one, jobs, chunksize=1))
        rmap = {}
        for r in res:
            sc = r["scen"]
            df = pd.read_csv(Path(outdir) / f"{sc.replace('/', '__')}.csv")
            rmap[sc] = dict(
                mean_loss=float(r["mean_loss"]),
                comf=float(-0.6 * df["normalized_productivity_regret"].mean()),
                eng=float((0.2 * df["normalized_energy_cost"] + 0.2 * df["normalized_carbon_emission"]).mean()),
            )
        ml = float(np.mean([rmap[s]["mean_loss"] for s in SCENS]))
        fails = sum(r["failures"] for r in res)
        summary[name] = (ml, fails, rmap)
        print(f"==> {name:22s}: mean_loss={ml:.6f} ({ml - m_mean:+.6f}, {100*(ml-m_mean)/m_mean:+.2f}%) | fail={fails} | {time.time()-t0:.0f}s", flush=True)

    print("\n================ 10-DAY UNSEEN REAL-BUILDING SCREENING TABLE ================")
    for name in ["earlier", "mpc"] + [p.split(":")[-1] for p in a.policies]:
        ml, fails, rmap = summary[name]
        d = ml - m_mean
        wins = sum(1 for sc in SCENS if rmap[sc]["mean_loss"] < ref_m[sc]["mean_loss"] - 1e-9)
        losses = sum(1 for sc in SCENS if rmap[sc]["mean_loss"] > ref_m[sc]["mean_loss"] + 1e-9)
        print(f"{name:22s} | mean_loss={ml:.6f} | vs_mpc={d:+.6f} ({100*d/m_mean:+.2f}%) | W/L={wins}/{losses} | fail={fails}")
    print("\nPer-scenario diff vs mpc:")
    for sc in SCENS:
        parts = []
        for pol in a.policies:
            name = pol.split(":")[-1]
            r = summary[name][2][sc]
            b = ref_m[sc]
            parts.append(f"{name}={r['mean_loss']-b['mean_loss']:+.6f}(c{r['comf']-b['comf']:+.5f},e{r['eng']-b['eng']:+.5f})")
        print(f"  {sc:28s}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
