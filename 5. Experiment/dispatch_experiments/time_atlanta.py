"""Time three full policy rollouts and replay identical observations for controller-only timing."""
import gc
import json
import random
from time import perf_counter, process_time

from run import (RESULTS, ROOT, Path, evaluate, np)

notebooks = {
    "HeatBalanceDispatchPolicy": next(ROOT.glob("*Thermal Occupancy Sensing.ipynb")),
    "HeatingEconomy": ROOT / "heat-balance-dispatch-heating-economy.ipynb",
    "GroupPolicy": ROOT / "heat-balance-dispatch-with-long-setback-memory.ipynb",
}
policies = {}
for name, path in notebooks.items():
    ns = {}
    for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and any("class " + c in src for c in
                ("HeatBalanceDispatchPolicy", "GroupPolicy", "HeatingEconomy")):
            exec(src, ns)
    policies[name] = ns[name]

directory = Path("smart_buildings/training_scenarios/building_train_1/atlanta_2")
output = RESULTS / "atlanta_runtime.json"
trace = []
results = {}
for name, policy_cls in policies.items():
    random.seed(42)
    np.random.seed(42)
    env = evaluate.load_hybrid_environment(directory / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = evaluate.create_building_meta_data(env, directory)
    spec = env.action_spec()
    policy = policy_cls(meta, spec)
    obs, _ = env.reset()
    keep_trace = not trace
    wall, cpu = perf_counter(), process_time()
    action_seconds = reward = trace_seconds = 0.0
    for step in range(8641):
        if keep_trace:
            t = perf_counter()
            trace.append(obs.copy())
            trace_seconds += perf_counter() - t
        t = perf_counter()
        action = policy.get_action(obs)
        action_seconds += perf_counter() - t
        obs, r, terminated, truncated, _ = env.step(evaluate.validate_action(action, spec))
        reward += float(r)
        if terminated or truncated:
            break
    assert step == 8640 and (terminated or truncated)
    results[name] = dict(steps=step+1, rollout_seconds=perf_counter()-wall-trace_seconds,
                         cpu_seconds=process_time()-cpu, policy_seconds=action_seconds, reward=reward,
                         guarded_steps=policy.stats.get("guarded_steps",0))
    output.write_text(json.dumps(results, indent=2))
    print(name, results[name], flush=True)
    del env, policy
    gc.collect()

for name, policy_cls in policies.items():
    policy = policy_cls(meta, spec)
    t = perf_counter()
    for obs in trace:
        policy.get_action(obs)
    results[name]["identical_trace_policy_seconds"] = perf_counter() - t
output.write_text(json.dumps(results, indent=2))
