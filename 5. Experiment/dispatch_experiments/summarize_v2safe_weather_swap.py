"""Validate the occupancy pairing and summarize completed weather-swap runs."""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "v2safe_weather_swap_results"
CONDITIONS = ("ordinary_cold", "extreme_cold", "ordinary_hot", "extreme_hot")
METRICS = ("score", "outside_person_hours", "person_degree_hours", "electricity_energy_cost",
           "natural_gas_energy_cost", "normalized_productivity_regret")


def main():
    rows, paired = {}, {}
    for building in (1, 2, 4, 5, 7, 8):
        name = f"building_train_{building}"
        rows[name] = {}
        for c in CONDITIONS:
            r = json.loads((OUT / name / f"{c}_8640.json").read_text())
            assert (r["scenario"], r["policy"], r["steps"], r["guarded"], r["seed"]) == (
                f"{name}/{c}", "TripleCombinedV2Safe", 8640, 0, 42)
            assert isclose(r["score"], abs(r["reward"])/8640, abs_tol=1e-14)
            rows[name][c] = {k: r[k] if k in r else r["components"][k] for k in METRICS}
            assert all(isfinite(v) for v in rows[name][c].values())
            rows[name][c].update(person_hours=r["person_hours"], occupancy_digest=r["occupancy_digest"],
                                 weather=r["weather"], window=r["weather_window"])
        assert len({r["occupancy_digest"] for r in rows[name].values()}) == 1, name
        assert len({r["person_hours"] for r in rows[name].values()}) == 1, name
        paired[name] = {}
        for climate in ("cold", "hot"):
            a, b = [rows[name][f"{s}_{climate}"] for s in ("ordinary", "extreme")]
            paired[name][climate] = {k: b[k]-a[k] for k in METRICS}
            paired[name][climate]["score_ratio"] = b["score"]/a["score"]
    summary = {c:{k:(mean if k=="score" else sum)(r[c][k] for r in rows.values()) for k in METRICS}
               for c in CONDITIONS}
    original = json.loads((ROOT / "combined_results/building_train_1/fairbanks_1/8640/TripleCombinedV2Safe.json").read_text())
    check = rows["building_train_1"]["extreme_cold"]
    reproduction = {k:check[k] - original[k] for k in ("score","person_hours","outside_person_hours","person_degree_hours")}
    result = dict(steps_per_run=8640, verified_occupancy_pairing=True, summary=summary,
                  within_building_differences_extreme_minus_ordinary=paired, cases=rows,
                  original_building_1_extreme_cold_replay_differences=reproduction)
    (OUT / "comparison.json").write_text(json.dumps(result,indent=2)+"\n", encoding="utf8")
    print(json.dumps(summary))
    for n, group in paired.items():
        print(n, *(tuple(round(x[k], 5) for k in ("score_ratio", "outside_person_hours", "person_degree_hours")) for x in group.values()))
    print("Original replay differences:", reproduction)


if __name__ == "__main__":
    main()
