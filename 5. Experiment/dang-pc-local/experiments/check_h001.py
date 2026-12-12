"""Screen H-001 with a short, paired rollout of the official PID baseline."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import distributions
import os
from pathlib import Path
import platform
import random
import sys
import tempfile

from benchmark_hvac import git, scenario_path, write_json


class PumpPolicy:
    def __init__(self, baseline, fields, occupancy_constant, disable_pump):
        self.baseline = baseline
        self.occupancy = fields.index("num_occupants")
        self.comfort_now = fields.index("comfort_mode_now")
        self.comfort_soon = fields.index("comfort_mode_soon")
        self.zero_occupancy = -occupancy_constant / (occupancy_constant + 1)
        self.disable_pump = disable_pump
        self.eligible_steps = 0
        self.pump_on_steps = 0
        self.eligible_pump_on_steps = 0
        self.overridden_steps = 0

    def get_action(self, obs):
        action = self.baseline.get_action(obs)
        discrete = action["discrete_action"]
        pump = self.baseline.water_discrete_idx
        if not 0 <= pump < len(discrete):
            raise ValueError("PID baseline did not identify a valid pump command.")
        eligible = (
            abs(float(obs[self.occupancy]) - self.zero_occupancy) < 1e-6
            and obs[self.comfort_now] == 0
            and obs[self.comfort_soon] == 0
        )
        self.eligible_steps += int(eligible)
        self.eligible_pump_on_steps += int(eligible and discrete[pump] == 1)
        if self.disable_pump and eligible and discrete[pump] == 1:
            discrete[pump] = 0
            self.overridden_steps += 1
        self.pump_on_steps += int(discrete[pump] == 1)
        return action


def run(scenario, seed, disable_pump, destination):
    import numpy as np
    from smart_buildings import evaluate

    random.seed(seed)
    np.random.seed(seed)
    path = scenario_path(scenario)
    env = evaluate.load_hybrid_environment(path / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    tracker = evaluate.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    metadata = evaluate.create_building_meta_data(env, path)
    baseline = evaluate.initialize_policy(evaluate.POLICY_MAP["pid_water"], metadata, env.action_spec())
    policy = PumpPolicy(baseline, env.field_names, env.occupancy_normalization_constant, disable_pump)
    result = evaluate.run_policy(env, tracker, policy, 288)
    if result["num_steps"] != 288:
        raise RuntimeError("The smoke-test episode stopped before 288 steps.")
    key = "pump_off" if disable_pump else "pid_water"
    evaluate.save_data(tracker, destination, key)
    write_json(destination / f"{key}-commands.json", {
        **result,
        "eligible_steps": policy.eligible_steps,
        "eligible_original_on_commands": policy.eligible_pump_on_steps,
        "submitted_pump_on_commands": policy.pump_on_steps,
        "overridden_commands": policy.overridden_steps,
    })
    return policy.eligible_pump_on_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starter-kit", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    repo = args.starter_kit.resolve()
    if git(repo, "rev-parse", "HEAD") != args.commit or git(repo, "status", "--porcelain", "-uno"):
        parser.error("Use a clean starter-kit checkout at the exact --commit SHA.")
    scenario, seed = "building_train_1/fairbanks_1", 42
    output_root = Path(__file__).resolve().parents[1] / "results" / "E-001"
    output_root.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=output_root))
    write_json(output / "manifest.json", {
        "experiment": "E-001", "hypothesis": "H-001", "starter_kit_commit": args.commit,
        "scenario": scenario, "seed": seed, "steps": 288, "soon_minutes": 60,
        "host": platform.node(), "python": platform.python_version(),
        "packages": sorted((package.metadata["Name"], package.version) for package in distributions()),
        "command": [sys.executable, *sys.argv],
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    print(f"Results: {output}", flush=True)
    candidates = run(scenario, seed, False, output)
    print(f"Baseline eligible pump-on commands: {candidates}")
    if candidates:
        run(scenario, seed, True, output)
    else:
        print("No override opportunities in this scenario window.")


if __name__ == "__main__":
    main()
