"""Universal parallel experiment runner for both local PC and Google Colab.

Supports:
  - Standard training scenarios (--panel 6clim, 12clim, or explicit --cases)
  - Drop-in controller notebooks (.ipynb) or Python modules (.py) from
    3. Our Solutions/, 5. Experiment/dispatch_experiments/, or --extra-dir
  - Multi-process parallel execution with per-(case, policy) atomic JSON
    checkpointing and resume support (safe for Colab disconnects)
  - Strict matched-occupancy (SHA-256) and zero-guarded-step verification
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = ROOT / "5. Experiment" / "dispatch_experiments"
sys.path.insert(0, str(EXP_DIR))

PANELS = {
    "6clim": [
        "building_train_1/fairbanks_1",
        "building_train_2/fairbanks_2",
        "building_train_7/denver_5",
        "building_train_1/atlanta_2",
        "building_train_1/phoenix_5",
        "building_train_1/singapore_8",
    ],
    "12clim": [
        "building_train_1/fairbanks_1",
        "building_train_2/fairbanks_2",
        "building_train_8/fairbanks_8",
        "building_train_8/minneapolis_1",
        "building_train_7/denver_5",
        "building_train_5/denver_3",
        "building_train_1/atlanta_2",
        "building_train_7/atlanta_8",
        "building_train_1/phoenix_5",
        "building_train_2/phoenix_6",
        "building_train_8/phoenix_4",
        "building_train_1/singapore_8",
    ],
    "unseen_ood": [
        str(ROOT / "6. Data" / "expanded_panel" / "validation" / "cases" / "building_972800" / "minneapolis_blend"),
        str(ROOT / "6. Data" / "expanded_panel" / "validation" / "cases" / "building_973000" / "denver_blend"),
        str(ROOT / "6. Data" / "expanded_panel" / "validation" / "cases" / "building_973103" / "denver_blend_2"),
        str(ROOT / "6. Data" / "expanded_panel" / "validation" / "cases" / "building_973200" / "singapore_blend"),
        str(ROOT / "6. Data" / "expanded_panel" / "validation" / "cases" / "building_973300" / "minneapolis_blend"),
        str(ROOT / "6. Data" / "expanded_panel" / "validation" / "cases" / "building_972901" / "singapore_blend_2"),
    ],
}


def find_controller_source(name: str, extra_dirs: list[Path]) -> tuple[Path, str]:
    """Locate a controller class by name in notebooks or .py modules."""
    # Allow explicit module:ClassName syntax
    if ":" in name:
        mod_part, cls_name = name.split(":", 1)
        candidates = [Path(mod_part)] + [d / mod_part for d in extra_dirs] + [EXP_DIR / mod_part]
        for p in candidates:
            if p.exists():
                return p.resolve(), cls_name
        raise FileNotFoundError(f"Could not find module {mod_part} for {name}")

    search_dirs = list(extra_dirs) + [
        ROOT / "3. Our Solutions",
        ROOT / "4. Submission",
        EXP_DIR,
    ]
    for d in search_dirs:
        if not d.exists():
            continue
        for pat in (f"{name} - Kaggle submission.ipynb", f"{name}.ipynb", f"{name}.py"):
            p = d / pat
            if p.exists():
                return p.resolve(), name
    # Fallback: check breakthrough_experiments.py or cold_shoulder_experiments.py
    for py_name in ("breakthrough_experiments.py", "cold_shoulder_experiments.py"):
        p = EXP_DIR / py_name
        if p.exists() and f"class {name}" in p.read_text(encoding="utf-8"):
            return p.resolve(), name
    raise FileNotFoundError(f"Controller '{name}' not found in {search_dirs}")


def load_controller_cls(src_path: Path, cls_name: str):
    digest = sha256(src_path.read_bytes()).hexdigest()
    if src_path.suffix == ".ipynb":
        nb = json.loads(src_path.read_bytes())
        scope: dict = {}
        for cell in nb["cells"]:
            src = "".join(cell["source"])
            if cell["cell_type"] == "code" and "class " in src and "class SubmissionPolicy(" not in src:
                exec(compile(src, str(src_path), "exec"), scope)
        if cls_name not in scope:
            raise KeyError(f"Class {cls_name} not found in {src_path}")
        return scope[cls_name], digest
    else:
        spec = importlib.util.spec_from_file_location(src_path.stem, str(src_path))
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        if hasattr(mod, "build_policies"):
            pols = mod.build_policies()
            if cls_name in pols:
                return pols[cls_name], digest
        if hasattr(mod, cls_name):
            return getattr(mod, cls_name), digest
        raise KeyError(f"Class {cls_name} not found in {src_path}")


def run_one_job(job: tuple[str, str, str, str, int, str]) -> dict:
    case, policy_label, src_path_str, cls_name, steps, out_dir_str = job
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MPLBACKEND"] = "Agg"

    import combined_experiments as ce
    from superv4c_weather_replay import DailyTrace

    src_path = Path(src_path_str)
    out_dir = Path(out_dir_str)
    p_case = Path(case)
    safe_case = "__".join(p_case.parts[-2:]) if len(p_case.parts) >= 2 else case.replace("/", "__").replace("\\", "__")
    ckpt = out_dir / f"{steps}" / safe_case / f"{policy_label}.json"

    policy_cls, digest = load_controller_cls(src_path, cls_name)
    if ckpt.exists():
        row = json.loads(ckpt.read_text(encoding="utf-8"))
        if (
            row.get("source_sha256") == digest
            and row.get("steps") == steps
            and row.get("guarded") == 0
            and math.isfinite(row.get("score", float("nan")))
        ):
            row["cached"] = True
            return row

    t0 = time.time()
    trace = DailyTrace()
    row = ce.run_case(case, policy_cls, steps, trace)
    elapsed = time.time() - t0
    assert row["steps"] == steps and row["guarded"] == 0, f"Invalid rollout: {case} {policy_label}"
    row.update(
        scenario=case,
        policy=policy_label,
        seed=42,
        source_file=src_path.name,
        source_sha256=digest,
        occupancy_sha256=trace.occupancy.hexdigest(),
        elapsed_sec=round(elapsed, 1),
        cached=False,
    )
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(ckpt)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=sorted(PANELS.keys()), default="6clim")
    parser.add_argument("--cases", nargs="*", help="Explicit scenario list (overrides --panel)")
    parser.add_argument("--policies", nargs="+", required=True)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--steps", type=int, default=0, help="Explicit step count (overrides --days)")
    parser.add_argument("--workers", type=int, default=0, help="0 = auto (cpu_count)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-dir", action="append", default=[], help="Extra dirs to search for policies")
    args = parser.parse_args()

    cases = args.cases if args.cases else PANELS[args.panel]
    steps = args.steps if args.steps > 0 else args.days * 288
    extra_dirs = [Path(d).resolve() for d in args.extra_dir]

    resolved = []
    for p in args.policies:
        src_path, cls_name = find_controller_source(p, extra_dirs)
        label = cls_name
        resolved.append((label, str(src_path), cls_name))

    jobs = [
        (c, label, src_path, cls_name, steps, str(args.output.resolve()))
        for c in cases
        for (label, src_path, cls_name) in resolved
    ]
    workers = args.workers if args.workers > 0 else max(1, min(os.cpu_count() or 2, len(jobs)))
    print(f"Running {len(jobs)} jobs ({len(cases)} cases x {len(resolved)} policies, {steps} steps) with {workers} workers...", flush=True)

    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_one_job, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            tag = "CACHED" if r.get("cached") else f"{r.get('elapsed_sec', 0):.1f}s"
            print(
                f"  [{len(rows)}/{len(jobs)}] {r['scenario']:32s} | {r['policy']:28s} | "
                f"score={r['score']:.6f} | PDH={r['person_degree_hours']:.2f} | {tag}",
                flush=True,
            )

    # Verify matched occupancy per case
    by_case: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_case.setdefault(r["scenario"], {})[r["policy"]] = r
    for c, cmap in by_case.items():
        hashes = {r["occupancy_sha256"] for r in cmap.values()}
        assert len(hashes) == 1, f"Occupancy mismatch on {c}: {hashes}"

    # Print summary table vs first policy (reference)
    ref_name = resolved[0][0]
    print(f"\n=== SUMMARY ({len(cases)} cases, {steps} steps, ref={ref_name}, wall={time.time()-t0:.1f}s) ===", flush=True)
    for label, _, _ in resolved:
        scores = [by_case[c][label]["score"] for c in cases]
        ref_scores = [by_case[c][ref_name]["score"] for c in cases]
        mean_s = float(np.mean(scores))
        mean_ref = float(np.mean(ref_scores))
        agg_pct = 100.0 * (mean_ref - mean_s) / mean_ref
        avg_pct = float(np.mean([100.0 * (rs - s) / rs for s, rs in zip(scores, ref_scores)]))
        wins = sum(s < rs - 1e-12 for s, rs in zip(scores, ref_scores))
        ties = sum(abs(s - rs) <= 1e-12 for s, rs in zip(scores, ref_scores))
        losses = sum(s > rs + 1e-12 for s, rs in zip(scores, ref_scores))
        pdh = sum(by_case[c][label]["person_degree_hours"] for c in cases)
        print(
            f"  {label:30s} | mean={mean_s:.6f} | agg={agg_pct:+.3f}% | avg={avg_pct:+.3f}% | "
            f"W/T/L={wins}/{ties}/{losses} | PDH={pdh:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
