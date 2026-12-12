"""Collect short E-001 and H-002 diagnostics with the official evaluator."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys
from uuid import uuid4

from check_h001 import PumpPolicy
from benchmark_hvac import git

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("mode", choices=["peaks", "baseline"])
parser.add_argument("--starter-kit", type=Path, required=True)
args = parser.parse_args()
repo = args.starter_kit.resolve()
commit = git(repo, "rev-parse", "HEAD")
if git(repo, "status", "--porcelain", "-uno"):
    parser.error("Use a clean starter-kit checkout.")
root = Path(__file__).resolve().parents[1]
os.chdir(repo)
sys.path.insert(0, str(repo))

import numpy as np
from smart_buildings import evaluate


def setup(scenario):
    random.seed(42)
    np.random.seed(42)
    path = evaluate.DEFAULT_SCENARIOS_DIR / scenario
    env = evaluate.load_hybrid_environment(path / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    tracker = evaluate.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    metadata = evaluate.create_building_meta_data(env, path)
    policy = evaluate.initialize_policy(evaluate.POLICY_MAP["pid_water"], metadata, env.action_spec())
    tracker.reset()
    return env, tracker, policy


def step(env, tracker, action):
    obs, reward, terminated, truncated, _ = tracker.step(
        evaluate.validate_action(action, env.action_spec())
    )
    if terminated or truncated:
        raise RuntimeError("Unexpected early end")
    return obs, float(reward)


def replay_peaks():
    env, tracker, policy = setup("building_train_1/fairbanks_1")
    probe = PumpPolicy(policy, env.field_names, env.occupancy_normalization_constant, True)
    layout = [(device, name) for device, name in env._device_action_tuples
              if "supervisor_run_command" in name]
    hws = env.building.simulator._hvac.hot_water_system
    field = layout[policy.water_discrete_idx]
    if field[0] != hws.device_id():
        raise RuntimeError(f"Incorrect run command device: {field}")
    rows = []
    maximum_residual = 0.0
    obs = tracker.last_obs
    for _ in range(288):
        before = probe.overridden_steps
        action = probe.get_action(obs)
        command = int(action["discrete_action"][policy.water_discrete_idx])
        obs, reward = step(env, tracker, action)
        parts = tracker.reward_components[-1]
        reconstructed = (0.6 * parts["normalized_productivity_regret"]
                         - 0.2 * parts["normalized_energy_cost"]
                         - 0.2 * parts["normalized_carbon_emission"])
        maximum_residual = max(maximum_residual, abs(reconstructed - reward))
        timestamp = parts["timestamp"].isoformat()
        if "T04:40" <= timestamp[10:16] <= "T05:20" or probe.overridden_steps > before:
            rows.append({**parts, "timestamp": timestamp, "step_reward": reward,
                         "hws_command": command, "override": probe.overridden_steps > before,
                         "pump_w": float(hws.compute_pump_power()),
                         "supply_water_k": float(hws.supply_water_temperature_sensor)})
    total = sum(tracker.rewards)
    return {"variant_reward": total, "matches_original_reward": math.isclose(
                total, -0.23512967079295777, rel_tol=0, abs_tol=1e-10),
            "field": field, "steps": len(tracker.rewards), "overrides": probe.overridden_steps,
            "max_step_reward_residual": maximum_residual, "rows": rows}


def baseline_evidence(scenario):
    env, tracker, policy = setup(scenario)
    fields = list(env.field_names)
    occupied_idx = fields.index("num_occupants")
    comfort_idx = fields.index("comfort_mode_now")
    c = env.occupancy_normalization_constant
    zero = -c / (c + 1)
    counts = dict(occupied_steps=0, ahu_steps=0, mean_in_band=0, hidden_violation=0,
                  any_zone_over_5k=0, hidden_over_5k=0, opposite_signs=0)
    obs = tracker.last_obs
    worst_hidden = None
    for _ in range(336):
        action = policy.get_action(obs)
        if obs[comfort_idx] == 1 and float(obs[occupied_idx]) > zero + 1e-6:
            counts["occupied_steps"] += 1
            hour, day = policy._get_hour_and_day(obs)
            work = day < 5 and policy.morning_start_hour <= hour < policy.evening_start_hour
            low, high = policy.comfort_temp_window if work else policy.eco_temp_window
            for ctrl in policy.ahu_controllers:
                errors = []
                for zone, i, _ in ctrl["zones"]:
                    band = policy._zone_band(obs, zone, low, high)
                    temp = policy._denormalize_zone_temp(obs[i])
                    errors.append(float(policy._deadband_error(temp, *band)))
                if not errors:
                    continue
                worst = max(errors, key=abs)
                mean_in_band = policy._ahu_error(obs, ctrl, low, high) == 0.0
                counts["ahu_steps"] += 1
                counts["mean_in_band"] += int(mean_in_band)
                counts["hidden_violation"] += int(mean_in_band and abs(worst) > 0)
                counts["any_zone_over_5k"] += int(abs(worst) > 5)
                counts["hidden_over_5k"] += int(mean_in_band and abs(worst) > 5)
                counts["opposite_signs"] += int(min(errors) < 0 < max(errors))
                if mean_in_band and abs(worst) > abs((worst_hidden or {}).get("signed_error_k", 0)):
                    worst_hidden = dict(timestamp=env.building.current_timestamp.isoformat(),
                                        ahu=ctrl["ahu_id"], signed_error_k=worst, zone_errors_k=errors,
                                        run_command=int(action["discrete_action"][ctrl["run_discrete_idx"]]))
        obs, _ = step(env, tracker, action)
    return dict(scenario=scenario, steps=len(tracker.rewards), **counts, worst_hidden=worst_hidden)


if args.mode == "peaks":
    result = replay_peaks()
    directory = root / "results" / "E-001"
else:
    result = [baseline_evidence(f"building_train_8/{weather}") for weather in ("fairbanks_8", "singapore_7")]
    directory = root / "results" / "E-002"
directory.mkdir(parents=True, exist_ok=True)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
output = directory / f"{args.mode}-{stamp}-{uuid4().hex[:8]}.json"
with output.open("x", encoding="utf-8") as file:
    json.dump(dict(mode=args.mode, starter_commit=commit, seed=42,
                   script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), result=result),
              file, indent=2, allow_nan=False)
print(output)
