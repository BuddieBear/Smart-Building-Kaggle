"""Run single-change variants of the submission notebook in the starter kit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

from combined_experiments import KAGGLE_ROOT, OUTPUT, run_case

NOTEBOOK = KAGGLE_ROOT / "4. Submission/TripleCombinedV2Safe.ipynb"
EDITS = {
    "PressureAware": (
        "        best = int(np.argmin(cost))",
        """        # Score the fan pressure that the selected plan will actually command.
        largest = np.clip(conductance / np.maximum(full, 1e-9), self.DAMPER_FLOOR, 1.0).max(axis=1)
        reset = np.maximum(self.PRESSURE_FLOOR, p * largest ** 2)
        saving = np.where(p - reset > 1.0, p - reset, 0.0)
        cost -= self.ELECTRIC_WEIGHT * conductance.sum(axis=1) / self.AIR_WK * saving * (2.0 - r) / self.FAN_EFFICIENCY
        best = int(np.argmin(cost))""",
    ),
    "TightPump": ("np.max(want) ** 2 * 1.03", "np.max(want) ** 2 * 1.001"),
    "ClosingBand": (
        "return low, high, now, False",
        "return np.minimum(low, self.comfort[0]), np.maximum(high, self.comfort[1]), now, engaged",
    ),
}


def policy_notebook(name):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf8"))
    old, new = EDITS[name]
    changed = 0
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and old in src:
            if name == "PressureAware" and "class TripleCombinedV2Safe(" not in src:
                continue
            assert src.count(old) == 1
            cell["source"] = src.replace(old, new).splitlines(True)
            changed += 1
    assert changed == 1
    return nb


def evaluate(job):
    name, case, steps = job
    dest = OUTPUT / case / str(steps) / f"V2Safe{name}.json"
    if dest.exists():
        return
    scope = {}
    for cell in policy_notebook(name)["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class " in src and "class SubmissionPolicy" not in src:
            exec(src, scope)
    row = run_case(case, scope["TripleCombinedV2Safe"], steps)
    row["policy"] = f"V2Safe{name}"
    assert row["steps"] == steps and row["guarded"] == 0 and row["components"] is not None
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(row, indent=2), encoding="utf8")
    temp.replace(dest)
    print(case, name, row["score"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--variants", nargs="+", choices=EDITS, default=list(EDITS))
    parser.add_argument("--cases", nargs="+", required=True)
    args = parser.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(evaluate, [(v, s, args.steps) for s in args.cases for v in args.variants]))
