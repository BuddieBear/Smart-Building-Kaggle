"""Dynamics shift: how far does the learned room gain drift from the physical gain0, and does it matter?

Every controller in our line keeps a heat-balance model per room. Its gain (K per W per step) starts at
gain0 = dt / (3620 J/m2K * floor area), which is the physics of the room air alone, and is then learned
online in [0.35, 3.0] x gain0. CD_Super's occupancy sensing (CleanMax) separately clamps the gain it uses
to [0.80, 1.80] x gain0. This script asks three questions on training and unseen buildings:

  1. How far does the learned gain move from gain0? (logged at the end of every day, every room)
  2. What happens if the model does not learn the gain at all (Gain0_Fixed)?
  3. What happens if learning is kept inside the sensing clamp [0.80, 1.80] x gain0 (Gain_Clamp)?

Usage (same folders and case sets as ablation_superv3.py):
  python -X utf8 dynamics_shift.py --set val36 --workers 8 --out results_dyn          # Colab
  python -X utf8 dynamics_shift.py --set sub12 --workers 4 --out results_dyn          # laptop
  python -X utf8 dynamics_shift.py --set val36 --out results_dyn --summary
  add  --policies V2Safe_CleanDrift TripleCombinedV2Safe  for the local-vs-leaderboard table.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ablation_superv3 as ab  # noqa: E402

OUT = HERE / "results_dyn"
GAIN_POLICIES = ["Full_SuperV3", "Gain0_Fixed", "Gain_Clamp"]


class Gain0FixedMixin:
    """The room model never learns its gain: gain stays at the physical gain0."""
    GAIN_RATE = 0.0


class GainClampMixin:
    """The room model learns its gain, but only inside [0.80, 1.80] x gain0 (CleanMax's sensing range)."""
    GAIN_LO = 0.80
    GAIN_HI = 1.80

    def _observe(self, reading):
        super()._observe(reading)
        self.gain = np.clip(self.gain, self.GAIN_LO * self.gain0, self.GAIN_HI * self.gain0)


def build_policies():
    pols = ab.build_policies()
    full = pols["Full_SuperV3"]
    pols["Gain0_Fixed"] = type("SuperV3_Gain0Fixed", (Gain0FixedMixin, full), {})
    pols["Gain_Clamp"] = type("SuperV3_GainClamp", (GainClampMixin, full), {})
    return pols


class GainTrace(ab.DailyComfort):
    """Daily occupied PDH plus, at the end of each day, the spread of gain / gain0 over rooms."""

    def initialize(self, env, policy, steps):
        super().initialize(env, policy, steps)
        self.policy = policy
        self.gain_days = []

    def record(self, index, env, info, action):
        super().record(index, env, info, action)
        if index % 288 == 287:
            self.gain_days.append(self.snapshot())

    def ratio(self):
        p = self.policy
        if not hasattr(p, "gain") or not hasattr(p, "gain0"):
            return None
        return np.asarray(p.gain, dtype=float) / np.asarray(p.gain0, dtype=float)

    def snapshot(self):
        r = self.ratio()
        if r is None:
            return None
        q = np.percentile(r, [5, 25, 50, 75, 95])
        return {"q05_25_50_75_95": [round(float(x), 4) for x in q],
                "at_floor_0.35": round(float(np.mean(r <= 0.351)), 4),
                "at_ceiling_3.0": round(float(np.mean(r >= 2.99)), 4),
                "below_0.8": round(float(np.mean(r < 0.8)), 4),
                "above_1.8": round(float(np.mean(r > 1.8)), 4)}


def run_job(case, steps, name, out=None):
    global OUT
    if out:
        OUT = Path(out)
        ab.OUT = OUT
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    dest = OUT / case / str(steps) / f"{name}.json"
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8"))
    ce, _ = ab._imports()
    pols = build_policies()
    t0 = time.time()
    trace = GainTrace()
    row = ce.run_case(case, pols[name], steps, trace=trace)
    row["daily_pdh"] = [round(x, 4) for x in trace.days]
    row["gain_days"] = trace.gain_days
    p = trace.policy
    r = trace.ratio()
    if r is not None:
        row["gain_ratio_final"] = [round(float(x), 4) for x in r]
        row["zone_area_m2"] = [round(float(x), 2) for x in np.asarray(p.area, dtype=float)]
    for attr in ("lead_scale", "_ahu_lead"):
        if hasattr(p, attr):
            row[attr] = np.round(np.asarray(getattr(p, attr), dtype=float), 4).tolist()
    row["policy_label"] = name
    row["seconds"] = round(time.time() - t0, 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def load(cases, steps, names):
    rows = {}
    for c in cases:
        for n in names:
            f = OUT / c / str(steps) / f"{n}.json"
            if f.exists():
                rows[(c, n)] = json.loads(f.read_text(encoding="utf-8"))
    return rows


def summary(cases, steps, names):
    rows = load(cases, steps, names)
    done = [c for c in cases if all((c, n) in rows for n in names)]
    print(f"\n{len(done)}/{len(cases)} cases complete for {names} ({steps} steps)")
    if not done:
        return
    ref = "Full_SuperV3" if "Full_SuperV3" in names else names[0]
    print(f"{'policy':22s} {'mean score':>11s} {'vs ' + ref[:8]:>9s} {'ref wins':>8s} {'PDH':>8s} {'guard':>5s}")
    for n in names:
        sc = np.mean([rows[(c, n)]["score"] for c in done])
        fs = np.mean([rows[(c, ref)]["score"] for c in done])
        wins = sum(rows[(c, ref)]["score"] < rows[(c, n)]["score"] for c in done)
        pdh = sum(rows[(c, n)]["person_degree_hours"] for c in done)
        g = sum(rows[(c, n)]["guarded"] for c in done)
        print(f"{n:22s} {sc:11.8f} {100 * (sc - fs) / fs:+8.2f}% {wins:3d}/{len(done):<4d} {pdh:8.2f} {g:5d}")

    if "Full_SuperV3" in names:
        print("\nLearned gain / gain0 in Full_SuperV3 at the end of the run (all rooms of all cases):")
        ratios, areas, by_case = [], [], []
        for c in done:
            row = rows[(c, "Full_SuperV3")]
            r = np.asarray(row.get("gain_ratio_final", []), dtype=float)
            if r.size == 0:
                continue
            ratios.append(r)
            areas.append(np.asarray(row["zone_area_m2"], dtype=float))
            by_case.append((c, float(np.median(r)), float(np.mean(r < 0.8)), float(np.mean(r > 1.8))))
        if ratios:
            r = np.concatenate(ratios)
            a = np.concatenate(areas)
            q = np.percentile(r, [5, 25, 50, 75, 95])
            print(f"  rooms={r.size}  p5={q[0]:.2f} p25={q[1]:.2f} median={q[2]:.2f} p75={q[3]:.2f} p95={q[4]:.2f}")
            print(f"  share <0.8: {np.mean(r < 0.8):.1%}   share >1.8: {np.mean(r > 1.8):.1%}   "
                  f"at floor 0.35: {np.mean(r <= 0.351):.1%}   at ceiling 3.0: {np.mean(r >= 2.99):.1%}")
            big = a >= np.percentile(a, 75)
            small = a <= np.percentile(a, 25)
            print(f"  median ratio, largest quarter of rooms: {np.median(r[big]):.2f}; "
                  f"smallest quarter: {np.median(r[small]):.2f}")
            print("  by building/weather: median ratio, share <0.8, share >1.8")
            for c, m, lo, hi in sorted(by_case):
                print(f"    {c:44s} {m:5.2f} {lo:6.1%} {hi:6.1%}")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=4, help="0 = auto (CPU count, about 1 GB RAM each)")
    ap.add_argument("--set", choices=["sub12", "sub36", "val36", "tr36"], default="sub12")
    ap.add_argument("--policies", nargs="+")
    ap.add_argument("--cases", nargs="+")
    ap.add_argument("--out", help="results folder (default: results_dyn)")
    ap.add_argument("--smoke", action="store_true", help="2 cases x 300 steps, to check the setup")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    names = args.policies or GAIN_POLICIES
    cases = {"sub12": ab.subset12, "sub36": ab.subset36,
             "val36": lambda: ab.fresh_panel("validation"), "tr36": lambda: ab.fresh_panel("training")}[args.set]()
    if args.cases:
        cases = args.cases
    if args.out:
        OUT = Path(args.out).resolve()
    ab.OUT = OUT
    if args.smoke:
        args.steps = 300
        cases = ["l288/building_train_1/fairbanks_1", cases[-1]]
    if args.summary:
        summary(cases, args.steps, names)
        return
    if ab.L288.exists() and any(c.startswith("l288/") for c in cases):
        print("fixed gin paths:", ab.fix_l288_paths(), flush=True)

    if args.workers <= 0:
        try:
            mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        except (ValueError, AttributeError, OSError):
            mem_gb = 16
        args.workers = max(1, min(os.cpu_count() or 1, int(mem_gb) - 2))
    jobs = [(c, args.steps, n) for c in cases for n in names]
    todo = [j for j in jobs if not (OUT / j[0] / str(j[1]) / f"{j[2]}.json").exists()]
    print(f"{len(jobs)} jobs, {len(todo)} to run, {args.workers} workers -> {OUT}", flush=True)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_job, *j, str(OUT)): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            c, s, n = futs[f]
            try:
                r = f.result()
                med = np.median(r["gain_ratio_final"]) if r.get("gain_ratio_final") else float("nan")
                print(f"[{i}/{len(todo)} {(time.time() - t0) / 60:6.1f} min] {c:40s} {n:20s} "
                      f"score={r['score']:.8f} pdh={r['person_degree_hours']:7.2f} guard={r['guarded']} "
                      f"gain/gain0 median={med:.2f} ({r.get('seconds', 0):.0f}s)", flush=True)
            except Exception as e:
                print(f"[{i}/{len(todo)}] FAILED {c} {n}: {type(e).__name__}: {e}", flush=True)
    summary(cases, args.steps, names)


if __name__ == "__main__":
    main()
