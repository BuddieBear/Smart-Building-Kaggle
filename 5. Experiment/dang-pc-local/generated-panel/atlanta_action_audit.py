import csv
import json
import os
from pathlib import Path
from statistics import mean
import sys

root = Path(__file__).resolve().parent
kit = root.parent / "2026-11-29/https-docs-google-com-document-d/work/starter-kit"
sys.path[:0] = [str(kit), str(kit / ".venv/Lib/site-packages")]
os.chdir(kit)
from smart_buildings import evaluate

config = kit / "smart_buildings/training_scenarios/building_train_7/atlanta_8/config.gin"
env = evaluate.load_hybrid_environment(config)
meta = evaluate.create_building_meta_data(env, config.parent)
print("meta", list(meta), "water", meta["water_indices"], "pressure", meta["pressure_indices"])
run = root / "closing-gated-20261210-014136"
data = []
for arm in "AB":
    folder = run / f"atlanta8-{arm}"
    records = [json.loads(line)["continuous_action"] for line in (folder / "actions.jsonl").read_text().splitlines()]
    with (folder / "RecoveryFloor/reward_components.csv").open() as f:
        reward = list(csv.DictReader(f))
    data.append((records, reward))
water = meta["water_indices"][0]
pump = meta["pressure_indices"][-1]
zones = meta.get("zone_action_indices", {})
if not zones:
    for value in meta.values():
        if isinstance(value, dict) and any(isinstance(v, dict) and "reheat_valve_percentage_command" in v for v in value.values()):
            zones = value
            break
valves = [v["reheat_valve_percentage_command"] for v in zones.values()
          if isinstance(v, dict) and "reheat_valve_percentage_command" in v]
print("valves", valves)
for day in ("2023-12-04", "2023-12-11"):
    for arm, (commands, rewards) in zip("AB", data):
        for lo, hi in ((5, 9), (15, 19)):
            idx = [i for i, r in enumerate(rewards) if r["timestamp"].startswith(day)
                   and lo <= int(r["timestamp"][11:13]) < hi]
            print(day, arm, lo, "water_K", mean(330+20*commands[i][water] for i in idx),
                  "pump", mean(10*(1+commands[i][pump]) for i in idx),
                  "valve_sum", mean(sum((1+commands[i][j])/2 for j in valves) for i in idx),
                  "gas", sum(float(rewards[i]["natural_gas_energy_cost"]) for i in idx))
    cmds_a, rewards = data[0]
    cmds_b = data[1][0]
    idx = [i for i, r in enumerate(rewards) if r["timestamp"].startswith(day)
           and 15 <= int(r["timestamp"][11:13]) < 19]
    by_vav = [(mean((cmds_b[i][v["reheat_valve_percentage_command"]]
                      - cmds_a[i][v["reheat_valve_percentage_command"]])/2 for i in idx), z)
              for z, v in zones.items() if "reheat_valve_percentage_command" in v]
    previous = None
    for i in idx:
        gap = sum((cmds_a[i][j]-cmds_b[i][j])/2 for j in valves)
        if gap > 1:
            previous = (rewards[i]["timestamp"], gap, rewards[i]["total_occupancy"])
            break
    print("heating divergence", day, previous, "largest valve decreases", sorted(by_vav)[:6])
    hvac = env.building.simulator.hvac
    print("VAV_35 serves", list(hvac.get_zones_for_vav("VAV_35")))
    pos = list(hvac.vavs).index("VAV_35")
    slot = zones["VAV_35"]["reheat_valve_percentage_command"]
    for arm, commands in zip("AB", (cmds_a, cmds_b)):
        with (run / f"atlanta8-{arm}/RecoveryFloor/timeseries.csv").open() as source:
            temps = list(csv.DictReader(source))
        assert all(temps[i]["timestamp"].replace(" ", "T") == rewards[i]["timestamp"] for i in idx)
        print(day, arm, "VAV_35 target valve %",
              mean(50*(1+commands[i][slot]) for i in idx),
              "logged zone degC", mean(float(temps[i][f"zone_{pos}_temp"])-273.15 for i in idx))
