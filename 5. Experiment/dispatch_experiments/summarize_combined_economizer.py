"""Summarize and verify the locked full-month combined-economizer experiment."""
from pathlib import Path
import hashlib
import json


ROOT = Path(__file__).resolve().parent / "fresh_panel_dec09"
OUT = ROOT / "combined_economizer"
HYBRID = "OverlapEconomizer"
PARENTS = ["V2CD_SuperV4c_C7_OverlapGuard", "StableCoolingEconomizer"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(cases, results, parent, candidate=HYBRID):
    pairs = [(results[c, candidate], results[c, parent]) for c in cases]
    total = sum(p["score"] for h, p in pairs)
    differences = [h["score"] - p["score"] for h, p in pairs]
    changes = [100 * d / p["score"] for d, (h, p) in zip(differences, pairs)]
    worst = max(range(len(cases)), key=changes.__getitem__)
    by_building = {}
    for case, difference, (_, baseline) in zip(cases, differences, pairs):
        building = Path(case).parent.name
        delta, score = by_building.get(building, (0.0, 0.0))
        by_building[building] = (delta + difference, score + baseline["score"])
    net = sum(differences)
    return dict(score_change_pct=100 * sum(differences) / total,
                wins=sum(d < 0 for d in differences), ties=differences.count(0),
                losses=sum(d > 0 for d in differences), worst_case=cases[worst],
                worst_score_change_pct=changes[worst],
                building_change_pct={b:100*d/s for b,(d,s) in by_building.items()},
                leave_one_building_out_pct={b:100*(net-d)/(total-s) for b,(d,s) in by_building.items()})


def main():
    manifest = read(ROOT / "manifest_6x6.json")
    previous = read(ROOT / "manifest.json")
    report = {}
    lines = ["## Combined economizer expanded-panel results", "",
             "The frozen hybrid and both parents completed all paired 8,640-step months at seed 42. "
             "Scores below are equal-case means and comfort measures are totals. "
             "Each case had matching per-room occupancy and zero guarded actions. "
             "Six validation cases were previously inspected for older controllers. "
             "The other 30 validation cases were excluded from development.", ""]
    for phase in ("training", "validation"):
        record = read(OUT / (phase + ".json"))
        assert record["manifest"] == hashlib.sha256((ROOT / "manifest_6x6.json").read_bytes()).hexdigest()
        cases = manifest["splits"][phase]["cases"]
        assert len(set(cases)) == 36 and record["selected"] == HYBRID
        fresh = [c for c in cases if c not in previous["splits"][phase]["cases"]]
        assert len(fresh) == 30
        policies = PARENTS + [HYBRID]
        results = {(c, p): read(ROOT / "results" / c / (p + ".json")) for c in cases for p in policies}
        for c in cases:
            assert len({results[c, p]["occupancy_sha256"] for p in policies}) == 1
            for p in policies:
                row = results[c, p]
                assert row["steps"] == 8640 and row["guarded"] == 0 and row["policy"] == p
                expected = record["digest"] if p == HYBRID else manifest["notebooks"][p]
                assert row["notebook_sha256"] == expected
        phase_report = {"means": record["scores"], "all": {}, "new_30": {}}
        report[phase] = phase_report
        lines += ["### " + phase.capitalize(), "",
                  "| Controller | Mean score | Occupied person-degree-hours | Outside person-hours |",
                  "|---|---:|---:|---:|"]
        for p in policies:
            stats = record["scores"][p]
            assert abs(sum(results[c, p]["score"] for c in cases) / 36 - stats["score"]) < 1e-12
            lines.append(f"| {p} | {stats['score']:.9f} | {stats['person_degree_hours']:.3f} | {stats['outside_person_hours']:.2f} |")
        for p in PARENTS:
            phase_report["all"][p] = compare(cases, results, p)
            phase_report["new_30"][p] = compare(fresh, results, p)
            comparison = phase_report["all"][p]
            lines += ["", f"Against {p}: {comparison['score_change_pct']:+.3f}% in mean score, "
                      f"{comparison['wins']} wins, {comparison['ties']} ties, {comparison['losses']} losses. "
                      f"Worst relative case {comparison['worst_case']} ({comparison['worst_score_change_pct']:+.3f}%)."]
        lines += ["", "Each cell gives score / occupied person-degree-hours. The linked folders hold all raw results.", "",
                  "| Building / profile | OverlapGuard | StableCooling | OverlapEconomizer |", "|---|---:|---:|---:|"]
        for c in cases:
            label = "/".join(c.split("/")[-2:])
            values = [f"{results[c, p]['score']:.9f} / {results[c, p]['person_degree_hours']:.3f}" for p in policies]
            lines.append(f"| [{label}](dispatch_experiments/fresh_panel_dec09/results/{c}/) | " + " | ".join(values) + " |")
        lines.append("")
    lines += ["[Frozen hybrid notebook](<../3. Our Solutions/OverlapEconomizer - Kaggle submission.ipynb>) "
              "and [full comparison](dispatch_experiments/fresh_panel_dec09/combined_economizer/comparison.json). "
              "The separate-process local Kaggle gateway produced a valid submission in a 400-step smoke test. Public score unmeasured."]
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log = ROOT.parents[1] / "EXPERIMENT_LOG.md"
    if lines[0] not in log.read_text(encoding="utf-8"):
        with log.open("a", encoding="utf-8") as f:
            f.write("\n\n" + "\n".join(lines) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
