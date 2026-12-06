"""Compare four controllers on the official starter-kit training manifest."""
import json
import math
from pathlib import Path
from statistics import mean

import yaml


ROOT = Path(__file__).resolve().parent
KIT = ROOT.parents[1] / "2. Simulator kit" / "starter-kit-main"
TRIPLE = "TripleCombinedV2Safe"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    manifest = yaml.safe_load((KIT / "smart_buildings/training_set.yaml").read_text())
    cases = [f"{row['building']}/{row['weather']}" for row in manifest["scenarios"]]
    assert len(cases) == len(set(cases)) == 30
    fan_index = {r["scenario"]: r for r in read(ROOT / "zone_margin_results/comparison.json")["scenarios"]
                 if r["variant"] == "fan" and r["steps"] == 8640}
    scenarios = {}
    for case in cases:
        paths = {
            "HeatingEconomy": ROOT / fan_index[case]["baseline_path"],
            "FlowPreservingReset": ROOT / fan_index[case]["candidate_path"],
            "ClosingDispatch": ROOT / "closing_results" / case / "8640/1.json",
            TRIPLE: ROOT / "combined_results" / case / "8640" / f"{TRIPLE}.json",
        }
        results = {}
        for name, path in paths.items():
            r = read(path)
            assert (r["scenario"], r["policy"], r["steps"], r["guarded"]) == (case, name, 8640, 0), path
            results[name] = dict(score=abs(r["reward"]) / r["steps"], person_hours=r["person_hours"],
                                 outside_person_hours=r["outside_person_hours"], person_degree_hours=r["person_degree_hours"],
                                 electricity_cost=r["components"]["electricity_energy_cost"],
                                 gas_cost=r["components"]["natural_gas_energy_cost"])
            assert all(math.isfinite(v) and v >= 0 for v in results[name].values()), path
            assert math.isclose(r["person_hours"], results["HeatingEconomy"]["person_hours"], rel_tol=0, abs_tol=1e-5), path
        scenarios[case] = results
    summary = {}
    paired = {}
    for name, metrics in next(iter(scenarios.values())).items():
        summary[name] = {k: (mean if k == "score" else sum)(r[name][k] for r in scenarios.values()) for k in metrics}
        if name != TRIPLE:
            paired[name] = {k: sum(r[TRIPLE][k] < r[name][k] for r in scenarios.values())
                            for k in ("score", "outside_person_hours", "person_degree_hours")}
    report = dict(steps_per_scenario=8640, scenarios_per_controller=len(cases), summary=summary,
                  scenarios_where_triple_is_lower=paired, scenarios=scenarios)
    (ROOT / "training_comparison_triple_safe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps([summary, paired], indent=2))


if __name__ == "__main__":
    main()
