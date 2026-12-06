"""Compare electricity weights using the deployed fan-reset notebook and paired seeds."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Our Solutions/Heat-balance dispatch with fan-pressure reset.ipynb"
OUTPUT = ROOT / "dispatch_experiments/electric_weight_results"

def add_pump_cost(source):
    old = "cost = (self.ELECTRIC_WEIGHT * (fan + chiller)"
    assert source.count(old) == 1
    return source.replace(old, """# Estimate this air handler's contribution to hydraulic power.
        # Each candidate needs enough pressure for its most demanding coil.
        lift = np.maximum(water - supply, 1.0)
        water_flow = coil / (4180.0 * 1000.0 * lift)
        pump_bar = np.minimum(20.0, 1.03 * np.max(coil / (self.COIL_WK * lift), axis=1) ** 2)
        pump_watts = water_flow.sum(axis=1) * pump_bar * 100000.0 / 0.98
        cost = (self.ELECTRIC_WEIGHT * (fan + chiller + pump_watts)""")


def evaluate_case(job):
    from run import run
    case, steps, weight, pump_cost = job
    scope = {}
    for cell in json.loads(SOURCE.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(name in source for name in (
                "class HeatBalanceDispatchPolicy:", "class GroupPolicy(", "class FlowPreservingReset(")):
            if pump_cost and "class HeatBalanceDispatchPolicy:" in source:
                source = add_pump_cost(source)
            exec(source, scope)
    policy = scope["FlowPreservingReset"]
    assert policy.ELECTRIC_WEIGHT == 1.9
    policy.ELECTRIC_WEIGHT = weight
    directory = (ROOT / "dispatch_experiments/research_results" / case if case.startswith("generated/") else case)
    row = run(str(directory), policy, steps)
    assert row["steps"] == steps and row["guarded"] == 0 and row["components"] is not None
    row.update(scenario=case, electricity_weight=weight, pump_cost=pump_cost)
    label = f"{weight}_pump" if pump_cost else str(weight)
    path = OUTPUT / case / str(steps) / f"{label}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=2))
    print(case, weight, row["reward"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", type=int)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--weights", type=float, nargs="+", default=[1.9, 1.4, 2.5])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pump-cost", action="store_true")
    args = parser.parse_args()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate_case, [(c, args.steps, w, args.pump_cost) for w in args.weights for c in args.cases]))
