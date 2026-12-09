"""Replay individual cooling controls with the original occupancy estimator and weather."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent / "5. Experiment" / "dispatch_experiments"))
import fresh_panel_dec09 as panel

PARENT = "V2CD_SuperV4c_C7_OverlapGuard"
COMBINED = "OverlapEconomizer"
CASES = {
    "denver_audit": DATA / "peer_audit/cases/building_984207/denver_audit",
    "denver_cold": panel.ROOT / "validation/cases/building_973103/denver_blend",
    "phoenix": panel.ROOT / "training/cases/building_962200/phoenix_blend_2",
    "transfer_denver": DATA / "peer_audit/cases/building_985207/denver_audit",
    "transfer_hot": DATA / "peer_audit/cases/building_985207/singapore_audit",
    "holdout_denver": panel.ROOT / "validation/cases/building_973300/denver_blend",
    "holdout_denver_2": panel.ROOT / "validation/cases/building_973300/denver_blend_2",
}
OUT = DATA / "economizer_diagnosis"


class EnergyTrace(panel.DailyTrace):
    def record(self, i, env, info, action):
        super().record(i, env, info, action)
        day = self.days[-1]
        hours_to_kwh = self.policy.STEP_SECONDS / 3_600_000
        for field, key in (("blower_electrical_energy_rate", "fan_kwh"),
                           ("air_conditioning_electrical_energy_rate", "ac_kwh")):
            watts = sum(abs(getattr(a, field)) for a in info.air_handler_reward_infos.values())
            day[key] = day.get(key, 0.0) + watts * hours_to_kwh
        for key in ("economizer_steps", "airflow_refinements", "storage_vetoes"):
            day[key + "_cumulative"] = int(self.policy.stats.get(key, 0))


def run(job):
    case, policy = job
    endpoint = policy in (PARENT, COMBINED, "ForecastOnly", "AirflowOnly")
    notebook = panel.notebook(COMBINED if endpoint else policy)
    digest = panel.digest(notebook)
    dest = OUT / case / (policy + ".json")
    if dest.exists():
        row = json.loads(dest.read_bytes())
        assert row["notebook_sha256"] == digest and row["steps"] == panel.STEPS and row["guarded"] == 0
        return
    scope = {}
    for cell in json.loads(notebook.read_bytes())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class " in source and "class SubmissionPolicy(" not in source:
            exec(compile(source, str(notebook), "exec"), scope)

    class AirflowOnly(scope.get(COMBINED, scope.get(policy))):
        def _targets(self, *args):
            result = super()._targets(*args)
            self.store_cooling = False
            return result

    scope.update(AirflowOnly=AirflowOnly, ForecastOnly=scope["ForecastEconomizer"])
    trace = EnergyTrace()
    row = panel.ce.run_case(str(CASES[case]), scope[policy], panel.STEPS, trace)
    row.update(scenario=case, policy=policy, notebook_sha256=digest,
               occupancy_sha256=trace.occupancy.hexdigest(), days=trace.days)
    assert row["steps"] == panel.STEPS and row["guarded"] == 0
    source = CASES[case]
    root = DATA / "peer_audit" if source.is_relative_to(DATA / "peer_audit") else panel.ROOT
    archive = root / "results" / source.relative_to(root)
    reference = archive / (PARENT + ".json")
    if reference.exists() or not case.startswith("holdout_"):
        base = json.loads(reference.read_bytes())
        assert row["occupancy_sha256"] == base["occupancy_sha256"]
    if policy in (PARENT, COMBINED):
        expected = json.loads((archive / (policy + ".json")).read_bytes())
        assert abs(row["score"] - expected["score"]) < 1e-12
    panel.write_json(dest, row)
    print(case, policy, row["score"], row["person_degree_hours"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", nargs="+", choices=CASES, required=True)
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    jobs = [(case, policy) for case in args.cases for policy in args.policies]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, jobs))
