"""Compare saved closing-policy runs to fan reset on the same episodes."""
import json
import math
from statistics import mean

from closing_dispatch import OUTPUT


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(rows):
    base = mean(r["baseline"]["score"] for r in rows)
    candidate = mean(r["candidate"]["score"] for r in rows)
    return dict(cases=len(rows), baseline_score=base, candidate_score=candidate,
                improvement_pct=100 * (1 - candidate / base),
                wins=sum(r["candidate"]["score"] < r["baseline"]["score"] for r in rows),
                degree_hours={arm: sum(r[arm]["degree_hours"] for r in rows) for arm in ("baseline", "candidate")},
                outside_hours={arm: sum(r[arm]["outside_hours"] for r in rows) for arm in ("baseline", "candidate")})


if __name__ == "__main__":
    root = OUTPUT.parent
    previous = read(root / "zone_margin_results/comparison.json")
    baselines = {r["scenario"]: root / r["candidate_path"] for r in previous["scenarios"] if r["variant"] == "fan"}
    groups = {}
    for path in sorted(OUTPUT.glob("**/[0-9]*/*.json")):
        if path.stem not in ("1", "2", "band"):
            continue
        new = read(path)
        case, steps = new["scenario"], new["steps"]
        if steps == 8640:
            base_path = baselines.get(case, root / "fairbanks_recovery_results" / case / str(steps) / "baseline.json")
        else:
            base_path = root / "electric_weight_results" / case / str(steps) / "1.9.json"
        base = read(base_path)
        assert new["steps"] == base["steps"] and new["guarded"] == base["guarded"] == 0
        assert base["scenario"].removeprefix("generated/") == case.removeprefix("generated/")
        assert math.isclose(new["person_hours"], base["person_hours"], rel_tol=0, abs_tol=1e-5)
        def metrics(row):
            return dict(score=abs(row["reward"])/steps, degree_hours=row["person_degree_hours"],
                        outside_hours=row["outside_person_hours"])
        split = "generated" if case.startswith("generated/") else "training"
        groups.setdefault(f"{split}/{steps}/{path.stem}", []).append(
            dict(case=case, baseline=metrics(base), candidate=metrics(new)))
    totals = {k: summarize(v) for k, v in groups.items()}
    (OUTPUT / "fan_comparison.json").write_text(json.dumps(dict(aggregates=totals, paired=groups), indent=2))
    for key, values in totals.items():
        print(key, values)
