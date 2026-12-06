"""Summarize matched Heating Economy experiments with the competition score formula."""
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "zone_margin_results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(path, variant=None):
    new = read(path)
    case, steps = new["scenario"], new["steps"]
    if case.startswith("generated/"):
        ref = ROOT / "research_results" / case / "HeatingEconomy.json"
    elif steps == 8640:
        ref = ROOT / "official_8640" / case / "HeatingEconomy/summary.json"
    else:
        ref = ROOT / "research_results" / case / str(steps) / "HeatingEconomy.json"
    if not ref.exists():
        ref = path.with_name("baseline.json")
    base = read(ref)
    assert base["scenario"] == case.removeprefix("generated/") and base["steps"] == steps
    assert base["policy"] == "HeatingEconomy" and base["guarded"] == new["guarded"] == 0
    assert math.isclose(base["person_hours"], new["person_hours"], rel_tol=0, abs_tol=1e-5)
    metrics = ["person_hours", "person_degree_hours", "outside_person_hours"]
    def values(row):
        return {"score": abs(row["reward"]) / steps, **{k: row[k] for k in metrics}, **row["components"]}
    return {"scenario": case, "steps": steps, "variant": variant or new["variant"],
            "candidate_path": path.relative_to(ROOT).as_posix(), "baseline_path": ref.relative_to(ROOT).as_posix(),
            "baseline": values(base), "candidate": values(new)}


def summarize(rows):
    totals = {}
    for arm in ("baseline", "candidate"):
        totals[arm] = {k: sum(r[arm][k] for r in rows) for k in rows[0][arm]}
        totals[arm]["score"] = mean(r[arm]["score"] for r in rows)
    return dict(n=len(rows), wins=sum(r["candidate"]["score"] < r["baseline"]["score"] for r in rows),
                improvement_pct=100 * (1 - totals["candidate"]["score"] / totals["baseline"]["score"]), **totals)


if __name__ == "__main__":
    rows = [compare(p) for p in sorted(RESULTS.glob("**/[0-9]*/*.json"))
            if p.stem != "baseline" or (ROOT / "research_results" / read(p)["scenario"] /
                                        str(read(p)["steps"]) / "HeatingEconomy.json").exists()]
    for path in sorted((ROOT / "research_results").glob("building_*/*/8640/FlowPreservingReset.json")):
        case = read(path)["scenario"]
        assert read(path)["policy"] == "FlowPreservingReset"
        if not (RESULTS / case / "8640/fan.json").exists():
            rows.append(compare(path, "fan"))
    groups = {}
    for row in rows:
        split = "generated" if row["scenario"].startswith("generated/") else "training"
        key = f"{split}/{row['steps']}/{row['variant']}"
        groups.setdefault(key, []).append(row)
    report = {"aggregates": {k: summarize(v) for k, v in groups.items()}, "scenarios": rows}
    full = groups.get("training/8640/fan", [])
    kit = ROOT.parent / "starter-kit-main/starter-kit-main"
    manifest = (kit / "smart_buildings/training_set.yaml").read_text()
    cases = {f"{b}/{w}" for b, w in re.findall(r"- building: (\S+)\s+weather: (\S+)", manifest)}
    if len(full) == len(cases) == 30 and {r["scenario"] for r in full} == cases:
        with tempfile.TemporaryDirectory() as temp:
            for arm in ("baseline", "candidate"):
                for row in full:
                    raw = read(ROOT / row[arm + "_path"])
                    dest = Path(temp) / row["scenario"] / arm / "summary.json"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(json.dumps(dict(total_reward=raw["reward"], total_steps=raw["steps"])))
                result = subprocess.run([sys.executable, str(kit / "score_leaderboard.py"), temp, "--policy",
                                         arm, "--expect", "30", "--baselines", str(kit / "baseline_returns.json")],
                                        capture_output=True, text=True, check=True)
                expected = report["aggregates"]["training/8640/fan"][arm]["score"]
                assert f"{expected:.5f} over 30 scenarios" in result.stdout
                (RESULTS / f"official_{arm}.txt").write_text(result.stdout)
    (RESULTS / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for key, summary in report["aggregates"].items():
        print(key, summary["n"], summary["wins"], round(summary["improvement_pct"], 4))
