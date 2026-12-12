import csv
import math
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = Path(__file__).resolve().parent
weights = {"comfort": -0.6, "energy": 0.2, "carbon": 0.2}
columns = {
    "comfort": "normalized_productivity_regret",
    "energy": "normalized_energy_cost",
    "carbon": "normalized_carbon_emission",
}

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def terms(row):
    return {key: weights[key] * float(row[column]) for key,column in columns.items()}

def aggregate(items, key):
    groups = defaultdict(list)
    for row in items:
        groups[row[key]].append(row)
    return [
        {key: label, "steps": len(rows),
         **{column: math.fsum(r[column] for r in rows)
            for column in ("loss_a", "loss_b", "delta", *weights)}}
        for label, rows in sorted(groups.items())
    ]

def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

for case in (2, 3):
    a = root / f"recoveryfloor-closing-minneapolis{case}" / "B" / "RecoveryFloor"
    b = root / f"superv3-minneapolis{case}" / "B" / "RecoveryFloor"
    logs = [read(d / "reward_components.csv") for d in (a, b)]
    ahu = [read(d / "ahu_log.csv") for d in (a, b)]
    assert all(len(rows) == 8640 for rows in (*logs, *ahu))
    items = []
    for x, y, ha, hb in zip(*logs, *ahu):
        assert (x["timestamp"], x["total_occupancy"]) == (y["timestamp"], y["total_occupancy"])
        end = datetime.fromisoformat(x["timestamp"])
        assert all(end == datetime.fromisoformat(r["timestamp"]) for r in (ha, hb))
        assert abs(float(ha["outside_air"])-float(hb["outside_air"])) < 1e-9
        start = end - timedelta(minutes=5)
        temp = float(ha["outside_air"]) - 273.15
        ta, tb = terms(x), terms(y)
        la, lb = -float(x["agent_reward"]), -float(y["agent_reward"])
        assert abs(sum(ta.values())-la) < 1e-7 and abs(sum(tb.values())-lb) < 1e-7, (end, ta, la, tb, lb)
        occupied = float(x["total_occupancy"]) > 0
        band = "below_0C" if temp < 0 else "0_to_10C" if temp < 10 else "10_to_22C" if temp < 22 else "22C_or_more"
        items.append(dict(start=start.isoformat(), end=end.isoformat(),
                          day=start.date().isoformat(), hour=f"{start.hour:02}",
                          occupancy="occupied" if occupied else "empty",
                          temperature=band, weather_occupancy=f"{band}/{int(occupied)}",
                          loss_a=la, loss_b=lb, delta=lb-la,
                          **{key: tb[key]-ta[key] for key in weights}))
    for key in ("day", "hour", "occupancy", "weather_occupancy"):
        summary=aggregate(items,key)
        write(out/f"minneapolis_{case}-{key}.csv",summary)
        if key in ("day","weather_occupancy"):
            print(case,key,len(summary),"top losses",[(r[key],round(r["delta"],6)) for r in sorted(summary,key=lambda r:-r["delta"])[:4]])
    print(case,"worst",[(r['start'],round(r['delta'],6),round(r['comfort'],6),round(r['energy'],6),round(r['carbon'],6)) for r in sorted(items,key=lambda r:-r["delta"])[:5]])
    write(out/f"minneapolis_{case}-step.csv",items)

