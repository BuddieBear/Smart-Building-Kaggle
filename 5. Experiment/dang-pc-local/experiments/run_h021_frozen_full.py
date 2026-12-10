"""Run one frozen H-021 policy with the original full-horizon evaluator."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

policy_path, scenario_name, output, simulator = sys.argv[1:]
simulator = Path(simulator)
output = Path(output)
output.mkdir()
os.chdir(simulator)
sys.path.insert(0, str(simulator))
sys.path.insert(0, str(simulator / ".venv/Lib/site-packages"))
import numpy as np
from smart_buildings import evaluate as ev

commit = subprocess.check_output(["git", "-c", "safe.directory=" + simulator.as_posix(), "rev-parse", "HEAD"], text=True).strip()
assert commit == "1fb75606d12e016463fbc63de704967c5b2bf9d5"
source = Path(policy_path).read_text(encoding="utf-8")
scope = {"__name__": "frozen_h021", "margin_rows": []}
exec(compile(source, policy_path, "exec"), scope)
random.seed(42)
np.random.seed(42)
config = simulator / "smart_buildings/training_scenarios" / scenario_name / "config.gin"
env = ev.load_hybrid_environment(config)
env.metrics_path = None
env._occupancy_normalization_constant = 125.0
meta = ev.create_building_meta_data(env, config.parent)
policy = ev.initialize_policy(scope["HeatBalanceDispatchPolicy"], meta, env.action_spec())
tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
started = time.perf_counter()
result = ev.run_policy(env, tracker, policy, 8640)
assert result["num_steps"] == 8640 and np.isfinite(tracker.rewards).all()
ev.save_data(tracker, output, "H-021")
result.update(seed=42, simulator_commit=commit, scenario=scenario_name,
              policy_sha256=hashlib.sha256(source.encode()).hexdigest(),
              config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
              config_canonical_sha256=hashlib.sha256(config.read_text().encode()).hexdigest(),
              seconds=time.perf_counter()-started, machine=os.environ.get("COMPUTERNAME"),
              diagnostics=policy.experiment_diagnostics())
(output/"audit.json").write_text(json.dumps(result, indent=2))
(output/"margins.json").write_text(json.dumps(scope["margin_rows"]))
print(result, flush=True)
