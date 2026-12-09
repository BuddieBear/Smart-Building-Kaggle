"""Compare matched full-month ablations and the demand-backed storage candidate."""
import json
import hashlib
from pathlib import Path

DATA = Path(__file__).resolve().parent
OUT = DATA / "economizer_diagnosis"
EXPANDED = DATA.parent / "5. Experiment/dispatch_experiments/fresh_panel_dec09/results"
AUDIT = DATA / "peer_audit/results/cases"
PARENT = "V2CD_SuperV4c_C7_OverlapGuard"
HYBRID = "OverlapEconomizer"
PATCH = "DemandBackedEconomizer"
FAN = "FanAwareEconomizer"
CASES = {
    "denver_audit": AUDIT / "building_984207/denver_audit",
    "denver_cold": EXPANDED / "validation/cases/building_973103/denver_blend",
    "phoenix": EXPANDED / "training/cases/building_962200/phoenix_blend_2",
    "transfer_denver": AUDIT / "building_985207/denver_audit",
    "transfer_hot": AUDIT / "building_985207/singapore_audit",
    "holdout_denver": EXPANDED / "validation/cases/building_973300/denver_blend",
    "holdout_denver_2": EXPANDED / "validation/cases/building_973300/denver_blend_2",
}


def values(row):
    fields = {k:row[k] for k in ("score","person_degree_hours","outside_person_hours")}
    fields.update(row["components"])
    if "days" in row:
        assert len(row["days"]) == 30
        fields["fan_kwh"] = sum(d["fan_kwh"] for d in row["days"])
        # The simulator exposes cooling power with a negative sign. Earlier traces
        # kept its native sign. This cooling-only device bills its absolute value.
        fields["ac_kwh"] = sum(abs(d["ac_kwh"]) for d in row["days"])
        fields["storage_actions"] = row["days"][-1]["economizer_steps_cumulative"]
        fields["airflow_changes"] = row["days"][-1]["airflow_refinements_cumulative"]
        fields["storage_vetoes"] = row["days"][-1].get("storage_vetoes_cumulative", 0)
    return fields


def main():
    report = {}
    heading = "### Measured causes and demand-backed storage results"
    lines = [heading,"",
             "Each row is a matched seed-42, 8,640-step month with zero fallback actions. "
             "The ablations switch one decision on at a time with the same occupancy estimator. "
             "Building 985207 supplied the two transfer months. The fan-power correction was also "
             "frozen before inspecting either Denver result on building 973300.","",
             "| Case | Controller | Score | Occupied person-degree-hours | Outside person-hours | Electricity cost | Gas cost | Fan kWh | AC kWh |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for case, archive in CASES.items():
        cohort = {}
        occupancy = set()
        for policy in (PARENT, "ForecastOnly", "AirflowOnly", HYBRID, PATCH, FAN):
            path = OUT / case / (policy+".json")
            if not path.is_file():
                if policy in ("ForecastOnly","AirflowOnly") and case not in ("denver_audit","denver_cold"):
                    continue
                if policy == PATCH and case.startswith("holdout_"):
                    continue
                if policy in (PATCH,FAN) or case in ("denver_audit","denver_cold"):
                    raise FileNotFoundError(path)
                path = archive / (policy+".json")
            row = json.loads(path.read_bytes())
            assert row["guarded"] == 0 and row["steps"] == 8640 and row["policy"] == policy
            if policy in (PATCH,FAN):
                nb = DATA.parent / "3. Our Solutions" / (policy + " - Kaggle submission.ipynb")
                assert row["notebook_sha256"] == hashlib.sha256(nb.read_bytes()).hexdigest()
            occupancy.add(row["occupancy_sha256"])
            v = cohort[policy] = values(row)
            energy = [f"{v[k]:.2f}" if k in v else "—" for k in ("fan_kwh","ac_kwh")]
            lines.append(f"| {case} | {policy} | {v['score']:.9f} | {v['person_degree_hours']:.4f} "
                         f"| {v['outside_person_hours']:.2f} | {v['electricity_energy_cost']:.3f} "
                         f"| {v['natural_gas_energy_cost']:.3f} | " + " | ".join(energy) + " |")
        assert len(occupancy) == 1
        report[case] = cohort
    lines += ["","[Machine-readable comparison](<../6. Data/economizer_diagnosis/comparison.json>) and "
              "[daily fan, compressor, score and comfort cost traces](<../6. Data/economizer_diagnosis/>)."]
    (OUT/"comparison.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    log = DATA.parent / "5. Experiment/EXPERIMENT_LOG.md"
    if heading not in log.read_text(encoding="utf-8"):
        with log.open("a",encoding="utf-8") as f:
            f.write("\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
