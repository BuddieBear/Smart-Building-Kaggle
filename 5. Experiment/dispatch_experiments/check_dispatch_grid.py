"""Compare candidate pruning on identical observations from the public simulator."""
import argparse
import ast
import json
import random
from pathlib import Path
from time import perf_counter

from closing_dispatch import ROOT, SOURCE, OUTPUT

GRID = 'self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()'
PRECOMPUTE = GRID + '''
        # At fixed pressure and recirculation, every setpoint above mixed-air
        # temperature produces identical supply air. Keep the first such row.
        previous = np.empty_like(s)
        previous[:, 0, :] = -np.inf
        previous[:, 1:, :] = s[:, :-1, :]
        self.previous_setpoint = previous.ravel()'''
MIX = 'mixed = r * back + (1.0 - r) * outside'
PRUNING = MIX + '''
        keep = self.previous_setpoint < mixed
        p, s, r, mixed = p[keep], s[keep], r[keep], mixed[keep]'''


def prune(source):
    assert source.count(GRID) == source.count(MIX) == 1
    return source.replace(GRID, PRECOMPUTE).replace(MIX, PRUNING)


def compare(case, steps, notebook=SOURCE):
    from run import evaluate, np
    random.seed(42)
    np.random.seed(42)
    directory = Path("smart_buildings/training_scenarios") / case
    env = evaluate.load_hybrid_environment(directory / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    meta = evaluate.create_building_meta_data(env, directory)
    policies = []
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    submission = next(n for n in ast.parse("".join(cells[-1]["source"])).body
                      if isinstance(n, ast.ClassDef) and n.name == "SubmissionPolicy")
    policy_name = submission.bases[0].id
    for optimized in (False, True):
        scope = {}
        for cell in cells:
            src = "".join(cell["source"])
            if cell["cell_type"] == "code" and any(s in src for s in (
                    "class HeatBalanceDispatchPolicy:", "class GroupPolicy(", "class FlowPreservingReset(")):
                if "class HeatBalanceDispatchPolicy:" in src:
                    if PRUNING in src:
                        src = src.replace(PRECOMPUTE, GRID).replace(PRUNING, MIX)
                    if optimized:
                        src = prune(src)
                exec(src, scope)
        policies.append(scope[policy_name](meta, env.action_spec()))
    obs, _ = env.reset()
    elapsed = [0., 0.]
    for step in range(steps):
        actions = {}
        for i in ((0, 1) if step % 2 == 0 else (1, 0)):
            start = perf_counter()
            actions[i] = policies[i].get_action(obs)
            elapsed[i] += perf_counter()-start
        for key in actions[0]:
            np.testing.assert_array_equal(actions[0][key], actions[1][key], err_msg=f"{case} step {step}, {key}")
        obs, _, terminated, truncated, _ = env.step(evaluate.validate_action(actions[0], env.action_spec()))
        if terminated or truncated:
            assert step == steps-1
    assert all(p.stats.get("guarded_steps", 0) == 0 for p in policies)
    row = dict(case=case, identical_steps=steps, original_seconds=elapsed[0], pruned_seconds=elapsed[1])
    path = OUTPUT / case / ("grid_timing.json" if notebook == SOURCE else f"{policy_name}_timing.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, indent=2))
    print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--steps", type=int, default=864)
    parser.add_argument("--notebook", type=Path, default=SOURCE)
    args = parser.parse_args()
    notebook = args.notebook.resolve()
    for case in args.cases:
        compare(case, args.steps, notebook)
