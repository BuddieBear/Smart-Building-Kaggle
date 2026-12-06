"""Test changes at scheduled closing against the deployed fan-reset policy."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Our Solutions/Heat-balance dispatch with fan-pressure reset.ipynb"
OUTPUT = ROOT / "dispatch_experiments/closing_results"

CLOSING = '''class ClosingDispatch(FlowPreservingReset):
    """Allow the building to coast into the scheduled setback."""
    closing_steps = 1

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        minutes_left = (self.day_end - hour) % 24 * 60
        if now and engaged and 0 < minutes_left <= 5 * self.closing_steps + 0.01:
            return low, high, now, False
        return low, high, now, engaged
'''

COMFORT_BAND = '''class ClosingComfortBand(FlowPreservingReset):
    """Use the occupied comfort band directly for the final five minutes."""
    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        minutes_left = (self.day_end - hour) % 24 * 60
        if now and engaged and 0 < minutes_left <= 5.01:
            low = np.minimum(low, self.comfort[0])
            high = np.maximum(high, self.comfort[1])
        return low, high, now, engaged
'''


def evaluate_case(job):
    from run import run
    case, steps, closing = job
    scope = {}
    for cell in json.loads(SOURCE.read_text(encoding="utf-8"))["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(s in src for s in (
                "class HeatBalanceDispatchPolicy:", "class GroupPolicy(", "class FlowPreservingReset(")):
            exec(src, scope)
    if closing == "band":
        exec(COMFORT_BAND, scope)
        policy = scope["ClosingComfortBand"]
    else:
        exec(CLOSING, scope)
        policy = scope["ClosingDispatch"]
        policy.closing_steps = int(closing)
    directory = ROOT / "dispatch_experiments/research_results" / case if case.startswith("generated/") else case
    row = run(str(directory), policy, steps)
    assert row["steps"] == steps and row["guarded"] == 0 and row["components"] is not None
    row.update(scenario=case, closing_steps=1 if closing == "band" else int(closing))
    dest = OUTPUT / case / str(steps)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{closing}.json").write_text(json.dumps(row, indent=2))
    print(case, closing, row["reward"], row["person_degree_hours"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", type=int)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--closing", nargs="+", required=True, help="Step counts or 'band' for the comfort-band variant")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate_case, [(c, args.steps, n) for n in args.closing for c in args.cases]))
