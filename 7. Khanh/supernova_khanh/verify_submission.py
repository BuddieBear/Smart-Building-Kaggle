"""Verify every Kaggle submission notebook in `supernova_khanh/submissions/`.

Checks:
1. Valid Python AST across all code cells.
2. Zero forbidden local/dev imports or hard-coded local paths.
3. Standalone instantiation of the target policy without `supernova_policies.py`.
4. Exact (< 1e-12) 300-step rollout parity vs `supernova_policies.POLICIES` on
   `fp/training/cases/building_962000/fairbanks_blend`, with `guarded == 0`.
"""
import ast
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KIT = ROOT / "SBK-DungPC" / "2. Simulator kit" / "starter-kit-main"
FP = ROOT / "SBK-DungPC" / "5. Experiment" / "dispatch_experiments" / "fresh_panel_dec09"
SUBMISSIONS_DIR = HERE / "submissions"

FORBIDDEN_PATTERNS = (
    "supernova_policies",
    "base_fanaware",
    "cold_shoulder_experiments",
    "combined_experiments",
    "g:\\",
    "G:\\",
    "c:\\",
    "C:\\",
    "g:/",
    "G:/",
    "c:/",
    "C:/",
)


def _rollout_300(policy_cls, cdir):
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    os.chdir(KIT)
    from smart_buildings import evaluate

    random.seed(42)
    np.random.seed(42)
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    pol = policy_cls(evaluate.create_building_meta_data(env, cdir), env.action_spec())
    obs, _ = env.reset()
    total = 0.0
    steps = 300
    for _ in range(steps):
        act = evaluate.validate_action(pol.get_action(obs), env.action_spec())
        obs, rew, terminated, truncated, _ = env.step(act)
        total += float(rew)
        if terminated or truncated:
            break
    return total, abs(total) / steps, int(pol.stats.get("guarded_steps", 0))


def verify_notebook(nb_path):
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from supernova_policies import POLICIES

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]

    # 1. AST & forbidden-pattern check across all code cells
    for idx, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        ast.parse(src, filename=f"{nb_path.name}#cell_{idx}")
        for pat in FORBIDDEN_PATTERNS:
            if pat in src:
                raise AssertionError(f"{nb_path.name} cell {idx} contains forbidden string '{pat}'")

    # 2. Extract target policy class name from final cell
    final_src = "".join(cells[-1]["source"])
    m = re.search(r"class\s+SubmissionPolicy\(\s*([A-Za-z0-9_]+)\s*,", final_src)
    if not m:
        raise AssertionError(f"{nb_path.name} final cell missing SubmissionPolicy(<Class>, ...)")
    target_name = m.group(1)
    if target_name not in POLICIES:
        raise AssertionError(f"{nb_path.name} target '{target_name}' not in supernova_policies.POLICIES")

    # 3. Execute cells 2..len-2 in a clean namespace
    ns = {}
    for idx in range(2, len(cells) - 1):
        if cells[idx]["cell_type"] == "code":
            exec(compile("".join(cells[idx]["source"]), f"{nb_path.name}#cell_{idx}", "exec"), ns)

    if target_name not in ns:
        raise AssertionError(f"{nb_path.name} did not define {target_name}")

    cdir = FP / "training" / "cases" / "building_962000" / "fairbanks_blend"
    t0 = time.time()
    nb_tot, nb_sc, nb_g = _rollout_300(ns[target_name], cdir)
    ref_tot, ref_sc, ref_g = _rollout_300(POLICIES[target_name], cdir)
    diff = max(abs(nb_tot - ref_tot), abs(nb_sc - ref_sc))
    assert nb_g == 0, f"{nb_path.name} had guarded={nb_g}"
    assert ref_g == 0, f"{target_name} ref had guarded={ref_g}"
    assert diff < 1e-12, f"{nb_path.name} parity diff {diff} >= 1e-12"
    print(
        f"PASS {nb_path.name:44s} | cls={target_name:20s} | sc={nb_sc:.8f} "
        f"| diff={diff:.2e} | g={nb_g} | {time.time() - t0:.1f}s",
        flush=True,
    )


def main():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    notebooks = sorted(SUBMISSIONS_DIR.glob("*.ipynb"))
    if not notebooks:
        raise FileNotFoundError(f"No .ipynb files found in {SUBMISSIONS_DIR}")
    for nb_path in notebooks:
        verify_notebook(nb_path)
    print(f"\nAll {len(notebooks)} submission notebooks verified cleanly.", flush=True)


if __name__ == "__main__":
    main()
