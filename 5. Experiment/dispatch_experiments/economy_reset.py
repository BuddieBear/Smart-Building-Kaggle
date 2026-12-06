"""Candidate EconomyReset policy combining two-sided daytime margin economy,
pump-demand water reset, fan-pressure reset, and closing coast.

Note: Reconstructed from the codebase's existing components because the original
external EconomyResetV2 source script is not present in this repository.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Our Solutions/Fan reset - Kaggle submission.ipynb"
OUTPUT = ROOT / "dispatch_experiments/economy_reset_results"


def load_policies():
    """Load the deployed ClosingDispatch stack and define EconomyReset variants."""
    from research_dispatch import WaterResetMixin

    scope = {}
    for cell in json.loads(SOURCE.read_text(encoding="utf-8"))["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class HeatBalanceDispatchPolicy:" in src:
            exec(src, scope)
        elif cell["cell_type"] == "code" and "class GroupPolicy(" in src:
            exec(src, scope)
        elif cell["cell_type"] == "code" and "class ClosingDispatch(" in src:
            exec(src, scope)

    ClosingDispatch = scope["ClosingDispatch"]

    class WaterResetClosing(WaterResetMixin, ClosingDispatch):
        """ClosingDispatch plus pump-demand hot-water trim-and-respond reset."""

    class TwoSidedEconomyClosing(ClosingDispatch):
        """ClosingDispatch with daytime comfort margin relaxed on both cold and warm sides."""
        cold_reduction = 0.5
        warm_reduction = 0.5

    class EconomyReset(WaterResetMixin, ClosingDispatch):
        """Two-sided daytime margin economy + water-temp reset + fan reset + closing coast."""
        cold_reduction = 0.5
        warm_reduction = 0.5

    return {
        "ClosingDispatch": ClosingDispatch,
        "WaterResetClosing": WaterResetClosing,
        "TwoSidedEconomyClosing": TwoSidedEconomyClosing,
        "EconomyReset": EconomyReset,
    }


def evaluate_case(job):
    """Run one (scenario, steps, policy_name) evaluation and persist its JSON summary."""
    from run import run

    case, steps, policy_name = job
    policies = load_policies()
    policy = policies[policy_name]
    directory = ROOT / "dispatch_experiments/research_results" / case if case.startswith("generated/") else case
    row = run(str(directory), policy, steps)
    assert row["steps"] == steps and row["guarded"] == 0 and row["components"] is not None
    row["scenario"] = case
    dest = OUTPUT / case / str(steps)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{policy_name}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(case, policy_name, f"reward={row['reward']:.4f}", f"pdh={row['person_degree_hours']:.4f}", flush=True)
    return row


if __name__ == "__main__":
    variants = ("ClosingDispatch", "WaterResetClosing", "TwoSidedEconomyClosing", "EconomyReset")
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", type=int)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--policies", nargs="+", choices=variants, default=["ClosingDispatch", "EconomyReset"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    jobs = [(c, args.steps, p) for p in args.policies for c in args.cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate_case, jobs))
