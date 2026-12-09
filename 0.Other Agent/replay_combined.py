"""Replay a combined submission on the matched Smart Buildings 30-day panel."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--scenario", action="append", help="Scenario ID. Repeat to select multiple months.")
    parser.add_argument("--experiments", type=Path, default=root.parent / "0. Kaggle" / "5. Experiment" / "dispatch_experiments")
    parser.add_argument("--reference", type=Path, default=root / "Combined SuperV3 reevaluation.json")
    args = parser.parse_args()
    sys.path.insert(0, str(args.experiments.resolve()))
    from combined_experiments import run_case
    from cleandrift_a5d_month import ComfortTrace

    notebook = args.notebook.resolve()
    cells = json.loads(notebook.read_text(encoding="utf8"))["cells"]
    # The gateway cell names the class actually passed to the inference server.
    entry = next(c for c in ast.parse("".join(cells[-1]["source"])).body
                 if isinstance(c, ast.ClassDef) and c.name == "SubmissionPolicy")
    name = entry.bases[0].id
    scope = {}
    for cell in cells[2:-1]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), str(notebook), "exec"), scope)
    code = "".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    code_hash = hashlib.sha256(code.encode()).hexdigest()
    reference = json.loads(args.reference.read_text(encoding="utf8"))
    if "matched_months" in reference:
        by_case = {case: row["previous_combined"] for section in ("matched_months", "additional_months")
                   for case, row in reference[section].items()}
    else:
        by_case = {row["scenario"]: row["combined"] for row in reference["scenarios"]}
    for case in args.scenario or list(by_case):
        if case not in by_case:
            parser.error(f"No matched reference for {case}")
        trace = ComfortTrace()
        result = run_case(case, scope[name], 8640, trace)
        digest = trace.digest.hexdigest()
        baseline = by_case[case]
        if result["steps"] != 8640 or trace.n != 8640 or result["guarded"] or digest != baseline["occupancy_digest"]:
            raise RuntimeError(f"Pairing or action validation failed for {case}")
        print(json.dumps(dict(**result, code_sha256=code_hash, occupancy_digest=digest, worst=trace.worst,
                              guarded_departure_economizer=baseline["score"],
                              reduction_percent=100*(1 - result["score"] / baseline["score"]))), flush=True)

if __name__ == "__main__":
    main()

