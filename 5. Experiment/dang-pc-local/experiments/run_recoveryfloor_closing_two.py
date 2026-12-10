"""Compare RecoveryFloor and ClosingComfort on two preselected scenarios."""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SIM = BASE.parent.parent / "work" / "starter-kit"
NOTEBOOK = Path(r"C:\Users\dat\Downloads\cd-recoveryfloor.ipynb")
SCENARIOS = {
    "phoenix8": "building_train_4/phoenix_8",
    "fairbanks1": "building_train_1/fairbanks_1",
    "atlanta8": "building_train_7/atlanta_8",
    "singapore4": "building_train_5/singapore_4",
    "singapore1": "building_train_2/singapore_1",
    "singapore7": "building_train_8/singapore_7",
    "phoenix5": "building_train_1/phoenix_5",
    "phoenix6": "building_train_2/phoenix_6",
}
SOURCE_HASH = "8c499c93da3dd3bb9a79f1cdde231a008ccff72f1ad25ed31bd5007196da439a"
SIM_COMMIT = "1fb75606d12e016463fbc63de704967c5b2bf9d5"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=SCENARIOS)
    parser.add_argument("arm", choices=("A", "B"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--trace-room", default=None)
    args = parser.parse_args()
    source = NOTEBOOK.read_bytes()
    assert sha(source) == SOURCE_HASH
    original = "\n\n".join("".join(c["source"]) for c in json.loads(source)["cells"][2:6])
    needle = "return low, high, now, False"
    assert original.count(needle) == 1
    closing = original.replace(needle, "low = np.minimum(low, self.comfort[0])\n            high = np.maximum(high, self.comfort[1])\n            return low, high, now, engaged")
    assert sha(original.encode()) == "5ff9b451b3d86f8af70c95c3c0143092c098452a28db89d38ab90a77671d049f"
    assert sha(closing.encode()) == "eb9ac36afb89c335e3e5e8357a672f160c173b8b93383018459ac5ad2a0c81be"
    commit = subprocess.check_output(["git", "-c", f"safe.directory={SIM.as_posix()}", "-C", str(SIM), "rev-parse", "HEAD"], text=True).strip()
    assert commit == SIM_COMMIT
    config = SIM / "smart_buildings" / "training_scenarios" / SCENARIOS[args.case] / "config.gin"
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(scenario=SCENARIOS[args.case], arm=args.arm, steps=args.steps, seed=42,
                    simulator=commit, notebook_sha256=sha(source), config_sha256=sha(config.read_bytes()),
                    policy_sha256=sha((original if args.arm == "A" else closing).encode()),
                    config=str(config), output=str(output))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    sys.path[:0] = [str(SIM), str(SIM / ".venv/Lib/site-packages")]
    os.chdir(SIM)
    import numpy as np
    from smart_buildings import evaluate as ev
    scope = {"__name__": "recoveryfloor"}
    exec(compile(original if args.arm == "A" else closing, "recoveryfloor", "exec"), scope)
    random.seed(42)
    np.random.seed(42)
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    meta = ev.create_building_meta_data(env, config.parent)
    policy = ev.initialize_policy(scope["CleanDriftRecoveryFloor"], meta, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    room_rows = []
    if args.trace_room:
        hvac = env.building.simulator.hvac
        indices = [i for i, zone in enumerate(policy.zones) if args.trace_room in hvac.get_zones_for_vav(zone)]
        if len(indices) != 1:
            raise ValueError(f"Expected one VAV for {args.trace_room}, found {indices}")
        idx = indices[0]
        vav = hvac.vavs[policy.zones[idx]]
        targets = policy._targets
        get_reward = env.get_reward_info_and_response
        state = {}

        def record_targets(obs, *args, **kwargs):
            result = targets(obs, *args, **kwargs)
            low, high, now, engaged = result
            state.update(low=float(low[idx]), high=float(high[idx]), released=bool(policy.released[idx]),
                         engaged=bool(engaged), comfort=bool(now),
                         observation_count=float(obs[policy.count_col]) if policy.count_col is not None else None)
            return result

        def record_reward():
            result = get_reward()
            zone = result[0].zone_reward_infos[args.trace_room]
            if state:
                state.update(occupancy=float(zone.average_occupancy), temp_k=float(zone.zone_air_temperature),
                             valve=float(vav.reheat_valve_setting), flow=float(vav.flow_rate_demand))
            return result

        tracker_step = tracker.step
        def record_step(action):
            result = tracker_step(action)
            room_rows.append(dict(state, step=len(room_rows)+1, timestamp=tracker.timestamps[-1].isoformat()))
            return result

        policy._targets = record_targets
        env.get_reward_info_and_response = record_reward
        tracker.step = record_step
    get_action = policy.get_action
    start = time.perf_counter()
    last_elapsed = 0.0
    last_step = 0
    def progress(step, status):
        nonlocal last_elapsed, last_step
        elapsed = time.perf_counter() - start
        rate = (step-last_step)/max(elapsed-last_elapsed, 1e-9)
        payload = dict(scenario=manifest["scenario"], arm=args.arm, pid=os.getpid(),
                       completed_steps=step, target_steps=args.steps, elapsed_seconds=elapsed,
                       status=status, eta_seconds=(args.steps-step)/rate if rate > 0 and status == "running" else None)
        pending = output / "progress.tmp"
        pending.write_text(json.dumps(payload))
        pending.replace(output / "progress.json")
        last_step, last_elapsed = step, elapsed
    step = 0
    progress(step, "running")
    with (output / "actions.jsonl").open("x", encoding="utf-8") as trace:
        def traced(obs):
            nonlocal step
            if step and step % 288 == 0:
                trace.flush()
                progress(step, "running")
            action = get_action(obs)
            trace.write(json.dumps({k: np.asarray(v).tolist() for k, v in action.items()}) + "\n")
            step += 1
            return action
        policy.get_action = traced
        result = ev.run_policy(env, tracker, policy, args.steps)
    assert result["num_steps"] == args.steps and np.isfinite(tracker.rewards).all()
    if args.trace_room:
        assert len(room_rows) == args.steps
        (output / "room_trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in room_rows))
    ev.save_data(tracker, output, "RecoveryFloor")
    result.update(manifest=manifest, wall_seconds=time.perf_counter()-start)
    (output / "audit.json").write_text(json.dumps(result, indent=2, default=float))
    progress(result["num_steps"], "complete")
    print(json.dumps(dict(scenario=manifest["scenario"], arm=args.arm, score=-result["mean_reward"], seconds=result["wall_seconds"])), flush=True)

if __name__ == "__main__":
    main()
