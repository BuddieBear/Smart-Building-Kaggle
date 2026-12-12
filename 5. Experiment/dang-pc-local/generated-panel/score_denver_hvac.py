"""Summarize airflow and target bands around the seven verified departures."""
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean
import sys

root = Path(__file__).resolve().parent
prior = root / "noise-diag-20261210-011321"
run = Path(sys.argv[1])
with (prior / "abstentions.csv").open() as source:
    events = [e for e in csv.DictReader(source) if e["case"] == "building_train_7-denver_5"]
old = json.loads((prior / "building_train_7-denver_5/summary.json").read_text())
new = json.loads((run / "summary.json").read_text())
for key in ("steps", "simulator", "seed", "notebook_sha256", "occupancy_sha256"):
    assert old[key] == new[key], key
assert math.isclose(old["score"], new["score"], rel_tol=1e-12)
rows = [json.loads(line) for line in (run / "trace.jsonl").read_text().splitlines()]
rooms = json.loads((run / "rooms.json").read_text())
assert len(rows) == 1440 and new["guarded"] == 0

def stats(window, room):
    return dict(
        steps=len(window),
        mean_flow_m3s=mean(row["flow"][room] for row in window),
        flow_steps=sum(row["flow"][room] > 1e-6 for row in window),
        cooler_ahu_air_steps=sum(row["flow"][room] > 1e-6 and row["supply_k"][room] < row["room_k"][room]
                                  for row in window),
        mean_cooling_air_kw=mean(
            1.2 * 1.005 * row["flow"][room] * max(0, row["room_k"][room] - row["supply_k"][room])
            for row in window
        ),
        open_reheat_steps=sum(row["valve_actual"][room] > 1e-6 for row in window),
        target_bands_k=sorted({(round(row["low"][room], 3), round(row["high"][room], 3)) for row in window}),
    )

reports = []
for event in events:
    i = int(event["controller_step"]) - 1
    room = int(event["room_index"])
    assert rows[i]["occupancy"][room] == 0
    before = rows[i-6:i]
    until_close = []
    for row in rows[i:]:
        stamp = datetime.fromisoformat(row["timestamp"])
        if row["occupancy"][room] != 0 or stamp.hour >= 19:
            break
        until_close.append(row)
    reports.append(dict(step=i+1, room=rooms[room], timestamp_end=rows[i]["timestamp"],
                        before_30m=stats(before, room), after_60m=stats(until_close[:12], room),
                        until_close=stats(until_close, room)))
(run / "hvac_comparison.json").write_text(json.dumps(reports, indent=2))
print(json.dumps(reports))
