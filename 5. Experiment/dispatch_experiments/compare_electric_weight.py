"""Score each electricity-cost experiment against matched fan-reset rollouts."""
import json
import math
from pathlib import Path
from statistics import mean

from evaluate_electric_weight import OUTPUT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare():
    reference = read(OUTPUT.parent / "zone_margin_results/comparison.json")
    full_baselines = {row["scenario"]: OUTPUT.parent / row["candidate_path"]
                      for row in reference["scenarios"] if row["variant"] == "fan"}
    groups = {}
    for path in sorted(OUTPUT.glob("**/[0-9]*/*.json")):
        if path.stem == "1.9":
            continue
        new = read(path)
        case, steps = new["scenario"], new["steps"]
        base = read(full_baselines[case] if steps == 8640 else path.with_name("1.9.json"))
        assert base["scenario"].removeprefix("generated/") == case.removeprefix("generated/")
        assert base["guarded"] == new["guarded"] == 0 and base["steps"] == steps
        assert math.isclose(base["person_hours"], new["person_hours"], rel_tol=0, abs_tol=1e-5)
        metrics = lambda row: dict(score=abs(row["reward"]) / steps, degree_hours=row["person_degree_hours"],
                                   outside_hours=row["outside_person_hours"], **row["components"])
        split = "generated" if case.startswith("generated/") else "training"
        key = f"{split}/{steps}/{path.stem}"
        groups.setdefault(key, []).append(dict(scenario=case, baseline=metrics(base), candidate=metrics(new)))
    report = {}
    for key, rows in groups.items():
        totals = {arm: {k: (mean if k == "score" else sum)(r[arm][k] for r in rows)
                        for k in rows[0][arm]} for arm in ("baseline", "candidate")}
        report[key] = dict(**totals, improvement_pct=100*(1-totals["candidate"]["score"]/totals["baseline"]["score"]),
                           rows=rows)
        print(key, len(rows), report[key]["improvement_pct"], totals["baseline"]["degree_hours"],
              totals["candidate"]["degree_hours"])
    (OUTPUT / "comparison.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    compare()
