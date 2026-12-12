"""Compare each B with its approved A on the same weather and window."""
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

ref, run = map(Path, sys.argv[1:3])
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 600


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def summarize(folder, arm):
    audit = json.loads((folder / "audit.json").read_text())
    rewards = read_csv(folder / arm / "reward_components.csv")
    trace = read_csv(folder / "startup.csv")
    assert len(rewards) == len(trace) == audit["num_steps"] == steps
    times = [datetime.fromisoformat(r["timestamp"]) for r in rewards]
    occupied = [i for i, r in enumerate(rewards) if float(r["total_occupancy"]) > 0]
    arrivals = {}
    for i in occupied:
        arrivals.setdefault(times[i].date(), times[i])
    first_hour = [i for i in occupied if times[i] < arrivals[times[i].date()] + timedelta(hours=1)]
    predawn = [i for i, t in enumerate(times) if t.weekday() in (0, 1)
               and (3, 0) < (t.hour, t.minute) <= (6, 0)]
    starts = {}
    for r in trace:
        t = datetime.fromisoformat(r["timestamp"])
        if t.weekday() in (0, 1) and int(r["ahu_on"]):
            starts.setdefault(t.date().isoformat(), t.strftime("%H:%M"))

    def total(key, indices=range(steps)):
        return sum(float(rewards[i][key]) for i in indices)

    return dict(audit=audit, score=-audit["mean_reward"], starts=starts,
                electricity=total("electricity_energy_cost"),
                gas=total("natural_gas_energy_cost"),
                predawn_electricity=total("electricity_energy_cost", predawn),
                comfort=-total("normalized_productivity_regret", occupied),
                first_hour_comfort=-total("normalized_productivity_regret", first_hour),
                energy=total("normalized_energy_cost"), carbon=total("normalized_carbon_emission"),
                ahu_steps=sum(int(r["ahu_on"]) for r in trace))


rows = []
for folder in sorted(p for p in run.iterdir() if p.is_dir()):
    arm, scenario = folder.name[:5], folder.name[6:]
    a = summarize(ref / scenario, "A")
    b = summarize(folder, arm)
    for key in ("source_sha256", "seed", "scenario", "config_sha256"):
        assert a["audit"][key] == b["audit"][key], (folder, key)
    rows.append(dict(arm=arm, scenario=scenario, a=a, b=b,
                     score_change_pct=100 * (b["score"] / a["score"] - 1)))
(run / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
for row in rows:
    print(row["arm"], row["scenario"], f'{row["score_change_pct"]:+.3f}%')
    for key, value in row["a"].items():
        if key != "audit":
            print(f'{key}: {value} -> {row["b"][key]}')
    print(row["b"]["audit"]["controller_diagnostics"])
