"""Run one reproducible side of a full starter-kit early-start comparison."""
import argparse
import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
KIT = HERE.parent / "2. Simulator kit" / "starter-kit-main"


def load_policy(version, module_dir):
    arrival = version in {"arrival", "arrival_control", "asymmetric", "airflow", "combined"}
    filename = {
        "arrival": "Arrival feedback early start.ipynb",
        "arrival_control": "Arrival feedback early start.ipynb",
        "asymmetric": "Asymmetric arrival feedback.ipynb",
        "airflow": "Airflow-corrected arrival feedback.ipynb",
        "combined": "Combined early start.ipynb",
        "shared": "Early start_physics-MPC_Resid.ipynb",
        "fan_dispatch": "Early Start with fan-reset dispatch.ipynb",
        "mpc_fan": "Fan Reset + MPC Residual.ipynb",
        "per_ahu": "Per-AHU early start.ipynb",
    }[version]
    cells = json.loads((HERE / filename).read_text(encoding="utf8"))["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    assignments = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(sources[0]).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in {"MODULE_SOURCES", "MODULE_SHA256"}
    }
    for name, value in assignments["MODULE_SOURCES"].items():
        data = zlib.decompress(base64.b64decode(value))
        if hashlib.sha256(data).hexdigest() != assignments["MODULE_SHA256"][name]:
            raise ValueError(f"Module checksum mismatch for {name}")
        (module_dir / f"{name}.py").write_bytes(data)
    sys.path.insert(0, str(module_dir))
    namespace = {}
    for source in sources[1:-1]:
        # The server import is used only by the final Kaggle submission cell.
        exec(source.replace("from kaggle_evaluation import smart_buildings_inference_server", ""), namespace)
    if arrival:
        cls = namespace["ArrivalFeedbackPolicy"]
        cls.feedback_enabled = version != "arrival_control"
        return cls
    if version == "fan_dispatch":
        return namespace["EarlyStartFanDispatch"]
    if version == "mpc_fan":
        return namespace["FanResetMPC"]
    return namespace["GroupPolicy" if version == "shared" else "PerAHUEarlyStart"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", help="building/weather under training_scenarios")
    parser.add_argument("version", choices=["shared", "fan_dispatch", "mpc_fan", "per_ahu", "arrival", "arrival_control", "asymmetric", "airflow", "combined"])
    parser.add_argument("--steps", type=int, default=8640)
    args = parser.parse_args()
    os.chdir(KIT)
    sys.path.insert(0, str(KIT))
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action

    random.seed(42)
    np.random.seed(42)
    folder = Path("smart_buildings/training_scenarios") / args.scenario
    env = load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    fields = ("normalized_productivity_regret", "normalized_energy_cost", "normalized_carbon_emission")
    totals = dict.fromkeys(fields, 0.0)
    occupancy_hash = hashlib.sha256()
    extension_steps = 0
    total_reward = 0.0
    with tempfile.TemporaryDirectory() as temp:
        cls = load_policy(args.version, Path(temp))
        policy = cls(create_building_meta_data(env, folder), spec)
        obs, _ = env.reset()
        for step in range(1, args.steps + 1):
            action = validate_action(policy.get_action(obs), spec)
            extension_steps += int(np.any(getattr(policy, "_extended", getattr(policy, "_ll_on", False))))
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            _, response = env.get_reward_info_and_response()
            occupancy_hash.update(np.float64(response.total_occupancy).tobytes())
            for field in fields:
                totals[field] += getattr(response, field)
            if step % 1000 == 0:
                print(args.scenario, args.version, step, flush=True)
            if terminated or truncated:
                break
    result = dict(scenario=args.scenario, version=args.version, steps=step, score=abs(total_reward / step),
                  total_reward=total_reward, extension_flag_steps=extension_steps,
                  occupancy_hash=occupancy_hash.hexdigest(), **totals)
    if hasattr(policy, "arrival_log"):
        result["arrival_log"] = policy.arrival_log
    if args.version == "mpc_fan":
        result.update(active_fan_plans=policy.active_fan_plans, pressure_resets=policy.pressure_resets)
    out = HERE / "early_start_results" / args.scenario
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.version}_{step}.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print({key: value for key, value in result.items() if key != "arrival_log"}, flush=True)


if __name__ == "__main__":
    main()
