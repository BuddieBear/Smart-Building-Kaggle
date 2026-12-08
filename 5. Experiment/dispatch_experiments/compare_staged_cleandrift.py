"""Compare matched episodes. Negative changes mean lower scores, costs or discomfort."""
import argparse
import csv
import json
import re
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "staged_cleandrift_results"
BASE = "V2Safe_CleanDrift"
KIT = ROOT.parents[1] / "2. Simulator kit/starter-kit-main"
COLD_RECOVERY = {"CleanDriftRecoveryFloor", "CleanDriftFrozenStarts", "CleanDriftOpeningMiss"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache
def weather_floor(case, steps):
    """Conservative bound for the outdoor-temperature safeguard over this replay."""
    scenario = ROOT / "random_scenarios" / case[7:] if case.startswith("random/") else KIT / "smart_buildings/training_scenarios" / case
    gin = (scenario / "config.gin").read_text(encoding="utf-8")
    assert "weather_controller = @sim/ReplayWeatherController()" in gin
    start = datetime.fromisoformat(re.search(r"^start_timestamp = '([^']+)'", gin, re.M)[1])
    file = KIT / re.search(r"^weather_csv_path = '([^']+)'", gin, re.M)[1]
    # Include the adjacent readings used by linear interpolation and allow for
    # timezone offsets. Using the minimum over a longer window is conservative.
    lo = (start - timedelta(days=1)).strftime("%Y%m%d-%H%M")
    hi = (start + timedelta(minutes=steps * 5, days=1)).strftime("%Y%m%d-%H%M")
    with file.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["Time"] <= start.strftime("%Y%m%d-%H%M")
    assert rows[-1]["Time"] >= (start + timedelta(minutes=steps * 5)).strftime("%Y%m%d-%H%M")
    return min((float(r["TempF"]) - 32) * 5 / 9 for r in rows if lo <= r["Time"] <= hi)


def reference(case, steps, name):
    choices = [OUT / case / str(steps) / (name + ".json")]
    if steps == 8640:
        choices.append(ROOT / "cleandrift_a5d_month" / case / (name + ".json"))
    choices.append(ROOT / "combined_results" / case / str(steps) / (name + ".json"))
    if steps == 8640 and name == "V2Safe_HotCD_Final":
        choices.append(ROOT / "hotcd_selective_results" / case / "control.json")
    direct = next((read(p) for p in choices if p.exists()), None)
    if direct is not None:
        return direct
    if name in COLD_RECOVERY and weather_floor(case, steps) > -14.9:
        return reference(case, steps, "CleanDriftStaged")
    return None


def compare(name, steps, base=BASE, panel="training"):
    rows = []
    # The selector runs exactly one unchanged parent for the entire episode.
    # Its one-step trace records which branch its first live observation chose.
    routed = name in ("CleanDriftColdStart", "CleanDriftHotStart") and steps > 1
    floor = name in COLD_RECOVERY
    glob_name = "CleanDriftStaged" if floor else name
    for p in sorted(OUT.glob(f"**/{1 if routed else steps}/{glob_name}.json")):
        new = read(p)
        case = new["scenario"]
        if case.startswith("random/") != (panel == "validation"):
            continue
        if routed:
            new = reference(case, steps, new["selected"])
            if new is None:
                continue
        if floor:
            new = reference(case, steps, name)
            if new is None:
                continue
        old = reference(case, steps, base)
        if old is None:
            continue
        assert all(r["guarded"] == 0 and r["scenario"] == case and r["steps"] == steps for r in (old, new))
        assert abs(old["person_hours"] - new["person_hours"]) < 1e-5
        if old.get("occupancy_digest") and new.get("occupancy_digest"):
            assert old["occupancy_digest"] == new["occupancy_digest"]
        rows.append((case, old, new))
    return rows


def metrics(rows):
    old, new = [list(v) for v in zip(*[(a,b) for _,a,b in rows])]
    def pct(a,b):
        return 100 * (b / a - 1) if a else None
    def summarize(group):
        worst = [r.get("worst") for r in group]
        return dict(score=mean(r["score"] for r in group),
                    pdh=sum(r["person_degree_hours"] for r in group),
                    outside=sum(r["outside_person_hours"] for r in group),
                    electricity=sum(r["components"]["electricity_energy_cost"] for r in group),
                    gas=sum(r["components"]["natural_gas_energy_cost"] for r in group),
                    peak=max((w["excursion_K"] if isinstance(w,dict) else w) for w in worst) if all(w is not None for w in worst) else None)
    a, b = summarize(old), summarize(new)
    changes = {k:pct(a[k], b[k]) for k in a if a[k] is not None and b[k] is not None}
    return dict(n=len(rows), baseline=a, candidate=b, change_pct=changes,
                evaluated_policies=sorted({n["policy"] for n in new}),
                wins=sum(n["score"] < o["score"] - 1e-12 for _,o,n in rows),
                ties=sum(abs(n["score"] - o["score"]) <= 1e-12 for _,o,n in rows))


def summary(rows):
    if not rows:
        return {}
    weathers = sorted({c.split("/")[-1].split("_")[0] for c,_,_ in rows})
    ids = sorted({c.split("/")[-2] for c,_,_ in rows})
    return dict(overall=metrics(rows),
                weather={w: metrics([r for r in rows if r[0].split("/")[-1].startswith(w + "_")]) for w in weathers},
                buildings={b: metrics([r for r in rows if r[0].split("/")[-2] == b]) for b in ids},
                cases={r[0]: metrics([r]) for r in rows})


def result_table(s):
    def fmt(value):
        return "n/a" if value is None else f"{value:+.2f}%"
    lines = ["| Weather | Cases | CleanDrift score | Candidate score | Score change | Electricity | Gas | Outside person-hours | Person-degree-hours |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group, r in [*s["weather"].items(), ("All", s["overall"])]:
        d = r["change_pct"]
        lines.append(f'| {group.title()} | {r["n"]} | {r["baseline"]["score"]:.8f} | {r["candidate"]["score"]:.8f} | ' +
                     " | ".join(fmt(d.get(k)) for k in ("score", "electricity", "gas", "outside", "pdh")) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--panel", choices=["training", "validation"], default="training")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    s = summary(compare(args.name, args.steps, args.base, args.panel))
    if args.save:
        filename = f"{args.name}_vs_{args.base}_{args.panel}_{args.steps}.json"
        (OUT / filename).write_text(json.dumps(s, indent=2) + "\n", encoding="utf-8")
    if s and args.table:
        print(result_table(s).replace("CleanDrift score", args.base + " score"))
    else:
        for key, r in [("all", s["overall"]), *s["weather"].items()] if s else []:
            print(key, r["n"], f'{r["candidate"]["score"]:.8f}', r["change_pct"])
