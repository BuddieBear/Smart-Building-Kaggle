"""Run the policy of a Kaggle submission notebook (loaded verbatim, minus the server start) on a case set.

  python -X utf8 nb_panel.py --nb "X - Kaggle submission.ipynb" --label X --set val36 --out results_nb --workers 8
  python -X utf8 nb_panel.py --summary --set val36 --out results_nb --labels A B

The notebook's first cell looks for kaggle_evaluation; --stub points it at a folder holding a minimal
kaggle_evaluation package (only the Policy base class is needed outside Kaggle).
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


def make_stub(folder):
    pkg = Path(folder) / "kaggle_evaluation"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "smart_buildings_inference_server.py").write_text(
        "class Policy:\n    def __init__(self, building_meta_data, action_spec):\n        pass\n", encoding="utf-8")
    return str(Path(folder).resolve())


def load_class(nb_path, name, stub):
    os.environ["SMART_BUILDINGS_DATA_ROOT"] = stub
    scope = {"__name__": "nbcheck"}
    cells = [c for c in json.load(open(nb_path, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    for i, c in enumerate(cells):
        s = "".join(c["source"])
        if "SmartBuildingsInferenceServer(SubmissionPolicy)" in s:
            s = s[:s.index("server = ")]
        exec(compile(s, f"{Path(nb_path).name}:cell{i}", "exec"), scope)
    return scope[name]


def run_job(case, steps, label, nb, cls, stub, out):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    dest = Path(out) / case / str(steps) / f"{label}.json"
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8"))
    ce, _ = ab._imports()
    policy = load_class(nb, cls, stub)
    t0 = time.time()
    row = ce.run_case(case, policy, steps)
    row["policy_label"] = label
    row["notebook"] = Path(nb).name
    row["seconds"] = round(time.time() - t0, 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def summary(cases, steps, labels, out):
    rows = {}
    for c in cases:
        for n in labels:
            f = Path(out) / c / str(steps) / f"{n}.json"
            if f.exists():
                rows[(c, n)] = json.loads(f.read_text(encoding="utf-8"))
    done = [c for c in cases if all((c, n) in rows for n in labels)]
    print(f"\n{len(done)}/{len(cases)} cases complete for {labels} ({steps} steps)")
    if not done:
        return
    ref = labels[0]
    for n in labels:
        sc = np.mean([rows[(c, n)]["score"] for c in done])
        fs = np.mean([rows[(c, ref)]["score"] for c in done])
        per = [100 * (rows[(c, n)]["score"] - rows[(c, ref)]["score"]) / max(rows[(c, ref)]["score"], 1e-12) for c in done]
        better = sum(p < 0 for p in per)
        pdh = sum(rows[(c, n)]["person_degree_hours"] for c in done)
        g = sum(rows[(c, n)]["guarded"] for c in done)
        print(f"{n:34s} mean {sc:.8f} {100 * (sc - fs) / fs:+7.2f}% vs {ref}; per-case mean {np.mean(per):+6.2f}% "
              f"median {np.median(per):+6.2f}%; better in {better}/{len(done)}; PDH {pdh:8.2f}; guarded {g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb")
    ap.add_argument("--cls", default="SubmissionPolicy")
    ap.add_argument("--label")
    ap.add_argument("--labels", nargs="+", help="for --summary; first one is the reference")
    ap.add_argument("--set", choices=["sub12", "sub36", "val36", "tr36"], default="val36")
    ap.add_argument("--cases", nargs="+")
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results_nb"))
    ap.add_argument("--stub", default=str(HERE / "_kstub"))
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    cases = {"sub12": ab.subset12, "sub36": ab.subset36,
             "val36": lambda: ab.fresh_panel("validation"), "tr36": lambda: ab.fresh_panel("training")}[args.set]()
    if args.cases:
        cases = args.cases
    out = str(Path(args.out).resolve())
    if args.summary:
        summary(cases, args.steps, args.labels, out)
        return
    stub = make_stub(args.stub)
    nb = str(Path(args.nb).resolve())
    load_class(nb, args.cls, stub)  # fail fast in the parent if the notebook does not load
    if ab.L288.exists() and any(c.startswith("l288/") for c in cases):
        print("fixed gin paths:", ab.fix_l288_paths(), flush=True)
    if args.workers <= 0:
        try:
            mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        except (ValueError, AttributeError, OSError):
            mem_gb = 16
        args.workers = max(1, min(os.cpu_count() or 1, int(mem_gb) - 2))
    todo = [c for c in cases if not (Path(out) / c / str(args.steps) / f"{args.label}.json").exists()]
    print(f"{args.label}: {len(cases)} cases, {len(todo)} to run, {args.workers} workers -> {out}", flush=True)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_job, c, args.steps, args.label, nb, args.cls, stub, out): c for c in todo}
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]
            try:
                r = f.result()
                print(f"[{i}/{len(todo)} {(time.time() - t0) / 60:6.1f} min] {c:44s} {args.label:30s} "
                      f"score={r['score']:.8f} pdh={r['person_degree_hours']:7.2f} guard={r['guarded']}", flush=True)
            except Exception as e:
                print(f"[{i}/{len(todo)}] FAILED {c}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
