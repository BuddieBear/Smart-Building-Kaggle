"""Compare screen, full-episode, and generated-building runs to matching HeatingEconomy records."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
results = root / "research_results"


def compare(candidate_file, baseline_file):
    new, base = (json.loads(p.read_text()) for p in (candidate_file, baseline_file))
    assert new["scenario"] == base["scenario"] and new["steps"] == base["steps"]
    assert base["policy"] == baseline_name(new["policy"]) and new["guarded"] == base["guarded"] == 0
    assert abs(new["person_hours"] - base["person_hours"]) < 1e-5
    return dict(scenario=new["scenario"], baseline=base["policy"], policy=new["policy"], steps=new["steps"],
                base_reward=base["reward"], candidate_reward=new["reward"],
                base_outside_hours=base["outside_person_hours"], candidate_outside_hours=new["outside_person_hours"],
                base_degree_hours=base["person_degree_hours"], candidate_degree_hours=new["person_degree_hours"],
                person_hours=base["person_hours"], delta_reward=new["reward"]-base["reward"],
                delta_outside_hours=new["outside_person_hours"]-base["outside_person_hours"],
                delta_degree_hours=new["person_degree_hours"]-base["person_degree_hours"],
                delta_gas=new["components"]["natural_gas_energy_cost"]-base["components"]["natural_gas_energy_cost"],
                delta_electric=new["components"]["electricity_energy_cost"]-base["components"]["electricity_energy_cost"])


def baseline_name(policy):
    return "HeatBalanceDispatchPolicy" if policy == "OriginalHeatReset" else "HeatingEconomy"


if __name__ == "__main__":
    rows = []
    for file in sorted(results.glob("building_*/*/*/*.json")):
        if file.stem in ("HeatingEconomy", "HeatBalanceDispatchPolicy"):
            continue
        building, weather, steps, _ = file.relative_to(results).parts
        baseline = file.with_name(baseline_name(file.stem) + ".json")
        if not baseline.exists() and steps == "8640":
            baseline = root / "official_8640" / building / weather / "HeatingEconomy/summary.json"
        rows.append(compare(file, baseline))
    for file in sorted((results / "generated").glob("*/*/*.json")):
        if file.stem not in ("HeatingEconomy", "HeatBalanceDispatchPolicy"):
            rows.append(compare(file, file.with_name(baseline_name(file.stem) + ".json")))
    (results / "comparison.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(r["steps"], r["scenario"], r["policy"],
              *(round(r[f], 6) for f in ("delta_reward", "delta_outside_hours", "delta_degree_hours")))
