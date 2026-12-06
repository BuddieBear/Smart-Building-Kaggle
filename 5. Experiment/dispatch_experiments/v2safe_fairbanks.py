"""Trace actual VAV heating during matched Fairbanks episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from combined_experiments import run_case
from fairbanks_recovery import Trace
from triple_safe_ablation import NOTEBOOK

OUT = Path(__file__).resolve().parent / "v2safe_fairbanks_results"
CASES = ["building_train_1/fairbanks_1", "building_train_2/fairbanks_2"]


class HeatingTrace(Trace):
    def initialize(self, env, policy, steps):
        super().initialize(env, policy, steps)
        self.vavs = [env.building.simulator.hvac.vavs[z] for z in policy.zones]
        self.policy = policy
        for key in ("valve", "command", "damper", "released", "low_K", "estimate_K"):
            self.data[key] = np.zeros((steps, policy.nz), dtype=np.float32)
        for key in ("pump_bar", "water_target_K", "engaged", "scheduled"):
            self.data[key] = np.zeros(steps, dtype=np.float32)
        targets = policy._targets
        def observe_targets(obs, estimate, hour, day):
            result = targets(obs, estimate, hour, day)
            self.target_state = (estimate.copy(), result[0].copy(), result[2], result[3])
            return result
        policy._targets = observe_targets

    def record(self, i, env, info, action):
        super().record(i, env, info)
        self.data["valve"][i] = [v.reheat_valve_setting for v in self.vavs]
        self.data["damper"][i] = [v.damper_setting for v in self.vavs]
        cont = action["continuous_action"]
        est, low, now, engaged = self.target_state
        self.data["estimate_K"][i] = est
        self.data["low_K"][i] = low
        self.data["released"][i] = self.policy.released
        self.data["engaged"][i] = engaged
        self.data["scheduled"][i] = now
        self.data["command"][i] = (cont[self.policy.valve_slot] + 1) / 2
        self.data["pump_bar"][i] = (cont[self.policy.pressure_slot[-1]] + 1) * 10
        self.data["water_target_K"][i] = 310 + (cont[self.policy.water_slot[0]] + 1) * 20


def evaluate(job):
    case, method, save_trace = job
    scope = {}
    for c in json.loads(NOTEBOOK.read_text(encoding="utf8"))["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and "class " in src and "class SubmissionPolicy" not in src:
            exec(src, scope)
    if method != "TripleCombinedV2Safe":
        src = Path(__file__).with_name("v2safe_fairbanks_fix.py").read_text()
        exec(src, scope)
    trace = HeatingTrace() if save_trace else None
    row = run_case(case, scope[method], 8640, trace)
    assert row["steps"] == 8640 and row["guarded"] == 0
    dest = OUT / case
    dest.mkdir(parents=True, exist_ok=True)
    if trace is not None:
        trace.save(dest / (method + ".npz"))
    (dest / (method + ".json")).write_text(json.dumps(row, indent=2))
    print(case, method, row["score"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", default="TripleCombinedV2Safe", nargs="?")
    parser.add_argument("--cases", nargs="+", default=CASES)
    parser.add_argument("--metrics-only", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(evaluate, [(case, args.method, not args.metrics_only) for case in args.cases]))
