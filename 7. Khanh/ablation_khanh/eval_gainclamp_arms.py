"""Evaluate GainClamp/GainFloor arms against Preheat06 using the 4 locked submission criteria.

Usage:
  python -X utf8 eval_gainclamp_arms.py --out results_nb
  python -X utf8 eval_gainclamp_arms.py --out /content/drive/MyDrive/sb_ablation/results_nb --full-table
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ablation_superv3 as ab  # noqa: E402

DEFAULT_ARMS = [
    "Preheat06_GainClamp",
    "Preheat06_GainFloor050",
    "Preheat06_GainClampOutsidePreheat",
]
CLIMATES = ["minneapolis", "denver", "singapore"]
WATCH_CASES = [
    "fp/validation/cases/building_973300/singapore_blend_2",
    "fp/validation/cases/building_973300/minneapolis_blend",
    "fp/validation/cases/building_973300/denver_blend",
    "fp/validation/cases/building_973000/minneapolis_blend",
    "fp/validation/cases/building_973200/minneapolis_blend",
]


def short_case(case: str) -> str:
    """Format a scenario path concisely for tables."""
    s = case.removeprefix("fp/validation/cases/").removeprefix("fp/training/cases/")
    return s.replace("building_", "")


def load_rows(cases, steps: int, labels: list[str], out_dir: Path) -> dict[tuple[str, str], dict]:
    """Load available result JSONs keyed by (case, label)."""
    rows = {}
    for c in cases:
        for lbl in labels:
            path = out_dir / c / str(steps) / f"{lbl}.json"
            if path.exists():
                rows[(c, lbl)] = json.loads(path.read_text(encoding="utf-8"))
    return rows


def pct_diff(val: float, ref: float) -> float:
    return 100.0 * (val - ref) / max(abs(ref), 1e-12)


def evaluate_arm(cases: list[str], rows: dict, ref: str, arm: str, full_table: bool) -> None:
    """Print detailed comparison, climate breakdown, and 4-criteria PASS/FAIL table for one arm."""
    done = [c for c in cases if (c, ref) in rows and (c, arm) in rows]
    if not done:
        print(f"\n=== {arm} vs {ref}: 0 overlapping cases (skipping) ===")
        return

    n_done = len(done)
    n_total = len(cases)
    ref_scores = np.array([rows[(c, ref)]["score"] for c in done], dtype=float)
    arm_scores = np.array([rows[(c, arm)]["score"] for c in done], dtype=float)
    ref_mean = float(np.mean(ref_scores))
    arm_mean = float(np.mean(arm_scores))
    mean_pct = pct_diff(arm_mean, ref_mean)

    per_pct = [pct_diff(rows[(c, arm)]["score"], rows[(c, ref)]["score"]) for c in done]
    wins = sum(rows[(c, arm)]["score"] < rows[(c, ref)]["score"] for c in done)
    ties = sum(rows[(c, arm)]["score"] == rows[(c, ref)]["score"] for c in done)
    losses = n_done - wins - ties

    ref_pdh = sum(rows[(c, ref)]["person_degree_hours"] for c in done)
    arm_pdh = sum(rows[(c, arm)]["person_degree_hours"] for c in done)
    ref_guard = sum(rows[(c, ref)]["guarded"] for c in done)
    arm_guard = sum(rows[(c, arm)]["guarded"] for c in done)

    print(f"\n{'=' * 78}")
    print(f"{arm} vs {ref}  ({n_done}/{n_total} cases)")
    print(f"{'=' * 78}")
    print(
        f"Mean score: {ref}={ref_mean:.8f} -> {arm}={arm_mean:.8f} ({mean_pct:+.2f}%)\n"
        f"Per-case %: mean {np.mean(per_pct):+.2f}%, median {np.median(per_pct):+.2f}%\n"
        f"Win / Tie / Loss: {wins} / {ties} / {losses} (out of {n_done})\n"
        f"Total PDH: {ref}={ref_pdh:.2f} -> {arm}={arm_pdh:.2f} ({arm_pdh - ref_pdh:+.2f})\n"
        f"Total guarded: {ref}={ref_guard} -> {arm}={arm_guard}"
    )

    # Climate breakdown
    print("\nClimate breakdown:")
    climate_means = {}
    for clim in CLIMATES:
        cc = [c for c in done if clim in c]
        if not cc:
            continue
        c_ref = float(np.mean([rows[(c, ref)]["score"] for c in cc]))
        c_arm = float(np.mean([rows[(c, arm)]["score"] for c in cc]))
        c_pct = pct_diff(c_arm, c_ref)
        c_wins = sum(rows[(c, arm)]["score"] < rows[(c, ref)]["score"] for c in cc)
        climate_means[clim] = c_pct
        print(f"  {clim:12s} ({len(cc):2d} cases): {c_pct:+6.2f}% mean, wins {c_wins}/{len(cc)}")

    # Sort cases by % change (best/most negative first, worst/most positive last)
    ranked = sorted(
        ((pct_diff(rows[(c, arm)]["score"], rows[(c, ref)]["score"]), c) for c in done),
        key=lambda x: x[0],
    )
    worst_pct, worst_case = ranked[-1]

    print("\nTop 5 best cases:")
    for p, c in ranked[:5]:
        r0, r1 = rows[(c, ref)], rows[(c, arm)]
        print(f"  {short_case(c):30s} {p:+6.2f}%  pdh {r0['person_degree_hours']:6.2f} -> {r1['person_degree_hours']:6.2f}")

    print("\nTop 5 worst cases:")
    for p, c in reversed(ranked[-5:]):
        r0, r1 = rows[(c, ref)], rows[(c, arm)]
        print(f"  {short_case(c):30s} {p:+6.2f}%  pdh {r0['person_degree_hours']:6.2f} -> {r1['person_degree_hours']:6.2f}")

    # 4 locked submission criteria
    c1_pass = mean_pct <= -1.00
    c2_complete = n_done == n_total and n_total == 36
    c2_pass = (wins >= 27) if c2_complete else False
    c3_pass = worst_pct <= 1.00
    minn_pct = climate_means.get("minneapolis")
    c4_pass = (minn_pct is not None) and (minn_pct <= 0.00)

    c2_status = ("PASS" if c2_pass else "FAIL") if c2_complete else f"INCOMPLETE ({n_done}/{n_total})"
    c4_val = f"{minn_pct:+.2f}%" if minn_pct is not None else "N/A"

    print("\n4 Locked Submission Criteria (Y_TUONG_GAINCLAMP_PREHEAT.md):")
    print(f"  1. val36 mean <= -1.00%    : {mean_pct:+7.2f}%  -> {'PASS' if c1_pass else 'FAIL'}")
    print(f"  2. wins >= 27/36           : {wins:2d}/{n_done:<2d}     -> {c2_status}")
    print(f"  3. worst case <= +1.00%    : {worst_pct:+7.2f}% ({short_case(worst_case)}) -> {'PASS' if c3_pass else 'FAIL'}")
    print(f"  4. minneapolis <= 0.00%    : {c4_val:>7s}  -> {'PASS' if c4_pass else 'FAIL'}")
    overall = c1_pass and c2_pass and c3_pass and c4_pass
    print(f"  OVERALL VERDICT            : {'PASS (worth submitting)' if overall else ('INCOMPLETE' if not c2_complete else 'FAIL (do not submit)')}")

    if full_table:
        print("\nAll cases (sorted by % change):")
        for p, c in ranked:
            r0, r1 = rows[(c, ref)], rows[(c, arm)]
            print(
                f"  {short_case(c):30s} {p:+7.2f}%  "
                f"score {r0['score']:.8f} -> {r1['score']:.8f}  "
                f"pdh {r0['person_degree_hours']:6.2f} -> {r1['person_degree_hours']:6.2f}"
            )


def print_watch_cases(rows: dict, ref: str, arms: list[str]) -> None:
    """Print key watch-cases side-by-side across reference and available arms."""
    active_labels = [lbl for lbl in [ref] + arms if any((c, lbl) in rows for c in WATCH_CASES)]
    if len(active_labels) <= 1:
        return
    present_cases = [c for c in WATCH_CASES if (c, ref) in rows]
    if not present_cases:
        return
    print(f"\n{'=' * 78}")
    print("Key watch-cases (% vs " + ref + " and PDH)")
    print(f"{'=' * 78}")
    for c in present_cases:
        r0 = rows[(c, ref)]
        parts = [f"{ref}={r0['score']:.6f}(pdh={r0['person_degree_hours']:.2f})"]
        for arm in arms:
            if (c, arm) in rows:
                r1 = rows[(c, arm)]
                p = pct_diff(r1["score"], r0["score"])
                parts.append(f"{arm}={p:+.2f}%(pdh={r1['person_degree_hours']:.2f})")
        print(f"  {short_case(c):28s} | " + " | ".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results_nb"))
    ap.add_argument("--set", choices=["sub12", "sub36", "val36", "tr36"], default="val36")
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--ref", default="Preheat06")
    ap.add_argument("--arms", nargs="+", default=DEFAULT_ARMS)
    ap.add_argument("--full-table", action="store_true")
    args = ap.parse_args()

    cases = {
        "sub12": ab.subset12,
        "sub36": ab.subset36,
        "val36": lambda: ab.fresh_panel("validation"),
        "tr36": lambda: ab.fresh_panel("training"),
    }[args.set]()
    out_dir = Path(args.out).resolve()
    labels = [args.ref] + [a for a in args.arms if a != args.ref]
    rows = load_rows(cases, args.steps, labels, out_dir)

    ref_count = sum((c, args.ref) in rows for c in cases)
    print(f"Loaded results from {out_dir} ({args.set}, {args.steps} steps): {args.ref}={ref_count}/{len(cases)}")
    for arm in args.arms:
        evaluate_arm(cases, rows, args.ref, arm, args.full_table)
    print_watch_cases(rows, args.ref, args.arms)


if __name__ == "__main__":
    main()
