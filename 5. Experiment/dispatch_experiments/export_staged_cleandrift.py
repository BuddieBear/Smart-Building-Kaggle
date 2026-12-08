"""Export the exact simulation policy into the existing offline Kaggle gateway notebook."""
import argparse
import ast
import json
from pathlib import Path
from textwrap import dedent


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
TEMPLATE = WORKSPACE / "3. Our Solutions/Fan reset - Kaggle submission.ipynb"


def definitions(file, names):
    src = (HERE / file).read_text(encoding="utf-8")
    nodes = {n.name: n for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    lines = src.splitlines(keepends=True)
    return "\n\n".join(dedent("".join(lines[nodes[name].lineno - 1:nodes[name].end_lineno])) for name in names)


def export(name):
    nb = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    base = [c for c in code if any(t in "".join(c["source"]) for t in (
        "def find_root(", "class HeatBalanceDispatchPolicy:", "class GroupPolicy(", "class ClosingDispatch("))]
    final = next(c for c in code if "SmartBuildingsInferenceServer(SubmissionPolicy)" in "".join(c["source"]))
    source = definitions("combined_experiments.py", [
        "_solve_ahu_grid", "AirflowArrivalMixin", "SatWaterTwoSidedMixin", "PhysicsBoilerFineEconMixin",
        "SatPhysicsWaterMixin", "TripleCombinedV2", "TripleCombinedV2Safe"])
    source += "\n\n" + definitions("cold_shoulder_experiments.py", [
        "WinterCleanDriftMixin", "PerAHULeadBoilerMixin", "DeepReleaseTankMixin"])
    source += "\n\nclass CleanDriftStaged(DeepReleaseTankMixin, PerAHULeadBoilerMixin, WinterCleanDriftMixin, TripleCombinedV2Safe):\n    pass\n"
    if name == "CleanDriftArrivalBound":
        source += "\n\n" + definitions("staged_cleandrift.py", ["ArrivalBoundsMixin"])
        source += "\n\nclass CleanDriftArrivalBound(ArrivalBoundsMixin, CleanDriftStaged):\n    pass\n"
    if name in ("CleanDriftRecoveryFloor", "CleanDriftFrozenStarts"):
        source += "\n\n" + definitions("staged_cleandrift.py", ["CaptureRecoveryMixin", "RestoreRecoveryMixin"])
        source += ("\n\nclass CleanDriftRecoveryFloor(DeepReleaseTankMixin, RestoreRecoveryMixin, "
                   "PerAHULeadBoilerMixin, CaptureRecoveryMixin, WinterCleanDriftMixin, TripleCombinedV2Safe):\n    pass\n")
        if name == "CleanDriftFrozenStarts":
            source += "\n\n" + definitions("staged_cleandrift.py", ["CleanDriftFrozenStarts"])
    if name == "CleanDriftColdStart":
        source += "\n\n" + definitions("hot_cleandrift_experiments.py", ["CleanDriftOccMixin", "V2Safe_CleanDrift"])
        source += "\n\n" + definitions("staged_cleandrift.py", ["ColdStartSelector"])
        source += ("\n\nclass CleanDriftColdStart(ColdStartSelector):\n"
                   "    mild_policy = V2Safe_CleanDrift\n    winter_policy = CleanDriftStaged\n")
    server = "".join(final["source"])
    start = server.index("class SubmissionPolicy(")
    end = server.index("smart_buildings_inference_server.Policy", start)
    final["source"] = (server[:start] + "class SubmissionPolicy(" + name + ", " + server[end:]).splitlines(True)
    title = {"cell_type": "markdown", "id": "controller-description", "metadata": {},
             "source": ["# " + name + "\n", "\n",
                        "Independent air-handler recovery, room departure sensing and late-day boiler control."]}
    policy = {"cell_type": "code", "id": "staged-recovery", "execution_count": None, "metadata": {},
              "outputs": [], "source": source.splitlines(True)}
    nb["cells"] = [title, *base, policy, final]
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
            cell.update(execution_count=None, outputs=[])
    dest = WORKSPACE / "4. Submission" / (name + ".ipynb")
    dest.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest


def verify_actions(path, name, steps):
    import numpy as np
    from combined_experiments import run_case
    from staged_cleandrift import policies

    scope = {}
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and not ("find_root(" in source or "class SubmissionPolicy(" in source):
            exec(compile(source, cell["id"], "exec"), scope)
    research = policies()[name]
    exported = scope[name]

    class Compare(research):
        def __init__(self, meta, spec):
            super().__init__(meta, spec)
            self.exported = exported(meta, spec)

        def get_action(self, obs):
            action = super().get_action(obs)
            other = self.exported.get_action(obs)
            for k in action:
                np.testing.assert_array_equal(action[k], other[k], err_msg=f"{k} at step {self.k}")
            assert self.exported.stats.get("guarded_steps", 0) == 0
            if self.k == steps and name in ("CleanDriftRecoveryFloor", "CleanDriftFrozenStarts"):
                assert self.exported.stats.get("restored_ahu_steps", 0) > 0
            return action

    row = run_case("building_train_1/fairbanks_1", Compare, steps)
    assert row["guarded"] == 0 and row["steps"] == steps
    print(f"{steps} steps with identical continuous and discrete actions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["CleanDriftStaged", "CleanDriftArrivalBound",
                                         "CleanDriftRecoveryFloor", "CleanDriftFrozenStarts", "CleanDriftColdStart"])
    parser.add_argument("--verify-actions", action="store_true")
    parser.add_argument("--verification-steps", type=int, default=1152)
    args = parser.parse_args()
    path = export(args.name)
    print(path.name, flush=True)
    if args.verify_actions:
        verify_actions(path, args.name, args.verification_steps)
