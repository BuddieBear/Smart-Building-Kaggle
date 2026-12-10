import csv
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
old = run.parent / "closing-gated-20261210-014136"
report = {}
for arm in "AB":
    current, reference = run / arm, old / f"atlanta8-{arm}"
    audit = json.loads((current / "audit.json").read_text())
    count = audit["num_steps"]
    assert count == 8568
    with (current / "actions.jsonl").open() as new, (reference / "actions.jsonl").open() as prior:
        assert sum(x == y for x, y in zip(new, prior)) == count, f"Action replay diverged in {arm}"
    with (current / "RecoveryFloor/reward_components.csv").open() as new, (reference / "RecoveryFloor/reward_components.csv").open() as prior:
        assert sum(x == y for x, y in zip(csv.DictReader(new), csv.DictReader(prior))) == count, f"Reward replay diverged in {arm}"
    rows = [json.loads(line) for line in (current / "room_trace.jsonl").read_text().splitlines()]
    assert len(rows) == count and all("occupancy" in r and "released" in r for r in rows)
    for day in ("2023-12-04", "2023-12-11"):
        window = [r for r in rows if r["timestamp"].startswith(day) and 15 <= int(r["timestamp"][11:13]) < 19]
        assert window
        report[f"{day}/{arm}"] = dict(
            steps=len(window), occupied_steps=sum(r["occupancy"] > 0 for r in window),
            released_steps=sum(r["released"] for r in window),
            closed_valve_steps=sum(r["valve"] <= 1e-6 for r in window),
            occupied_closed_steps=sum(r["occupancy"] > 0 and r["valve"] <= 1e-6 for r in window),
            bands_c=sorted({(round(r["low"]-273.15,2), round(r["high"]-273.15,2)) for r in window}),
            first_released=next((r["timestamp"] for r in rows if r["timestamp"].startswith(day) and r["released"]), None),
            last_occupied_before_19=next((r["timestamp"] for r in reversed(rows)
                if r["timestamp"].startswith(day) and int(r["timestamp"][11:13]) < 19 and r["occupancy"] > 0), None),
        )
(run / "room35_summary.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
