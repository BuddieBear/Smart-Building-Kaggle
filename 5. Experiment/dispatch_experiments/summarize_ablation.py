"""Compare the two heating changes with the baseline and their combination."""
import json
from pathlib import Path

directory = Path(__file__).resolve().parent
keys = ("reward", "outside_person_hours", "person_degree_hours")
policies = ("CoolerWater", "NarrowColdSide", "HeatingEconomy")
totals = {name: dict.fromkeys(keys, 0.0) for name in policies}

for case in ("building_train_8_minneapolis_1", "building_train_1_denver_7", "building_train_4_fairbanks_4"):
    rows = {}
    for prefix in ("full", "ablation"):
        path = directory / f"{prefix}_{case}.json"
        for row in json.loads(path.read_text()):
            rows[row["policy"]] = row
    base = rows["GroupPolicy"]
    print(case)
    for name in policies:
        row = rows[name]
        assert row["scenario"] == base["scenario"]
        assert row["finished"] and base["finished"] and row["steps"] == base["steps"]
        assert row["guarded"] == base["guarded"] == 0
        assert abs(row["person_hours"] - base["person_hours"]) < 1e-6
        delta = {key: row[key] - base[key] for key in keys}
        for key, value in delta.items():
            totals[name][key] += value
        print(name, delta, "reward retained %", 100 * delta["reward"] / (rows["HeatingEconomy"]["reward"] - base["reward"]))
print("Three-scenario totals", totals)
