"""Run one read-only diagnostic of the notebook policy on public local data."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from smart_buildings import evaluate as ev

notebook, scenario, out = map(Path, sys.argv[1:])
source = "".join(json.loads(notebook.read_text(encoding="utf-8"))["cells"][2]["source"])
digest = hashlib.sha256(source.encode()).hexdigest()
assert digest == "43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b"
scope = {"__name__": "nmindui_original"}
exec(compile(source, str(notebook), "exec"), scope)
random.seed(42)
np.random.seed(42)
scenario = Path("smart_buildings/training_scenarios") / scenario
env = ev.load_hybrid_environment(scenario / "config.gin")
env.metrics_path = None
env._occupancy_normalization_constant = 125.0
meta = ev.create_building_meta_data(env, scenario)
policy = ev.initialize_policy(scope["HeatBalanceDispatchPolicy"], meta, env.action_spec())
tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
original_targets = policy._targets
original_step = tracker.step
rows = []


def trace_targets(obs, estimate, hour, day):
    before = policy.lead_scale
    checked = policy.morning_checked
    result = original_targets(obs, estimate, hour, day)
    departures = np.maximum(policy.comfort[0] - estimate, estimate - policy.comfort[1])
    zone = int(np.argmax(departures))
    rows.append(dict(timestamp=env.current_local_timestamp.isoformat(), hour=hour, day=day,
                     count=float(obs[policy.count_col]) if policy.count_col is not None else None,
                     checked=int(not checked and policy.morning_checked),
                     lead_before=before, lead_after=policy.lead_scale,
                     zone=policy.zones[zone], estimate_k=float(estimate[zone]),
                     comfort_low_k=policy.comfort[0], comfort_high_k=policy.comfort[1],
                     late_k=float(departures[zone]), scheduled=int(result[2]),
                     engaged=int(result[3])))
    return result


def trace_step(action):
    assert len(rows) == len(tracker.rewards) + 1
    flags = np.asarray(action["discrete_action"])
    rows[-1].update(ahu_on=int(np.count_nonzero(flags[:policy.na])), pump_on=int(flags[-1]))
    return original_step(action)


policy._targets = trace_targets
tracker.step = trace_step
result = ev.run_policy(env, tracker, policy, 600)
assert result["num_steps"] == len(rows) == 600
assert policy.stats.get("guarded_steps", 0) == 0
with (out / "startup.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
ev.save_data(tracker, out, "A")
result.update(source_sha256=digest, scenario=str(scenario), seed=42,
              config_sha256=hashlib.sha256((scenario / "config.gin").read_bytes()).hexdigest())
(out / "audit.json").write_text(json.dumps(result, indent=2))
print(result, flush=True)
