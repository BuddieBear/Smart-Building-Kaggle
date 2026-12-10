"""Descriptive checks of the approved baseline scan."""
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
manifest=json.loads((root/"manifest.json").read_text())
records=manifest["records"]
rows=[]
for name,record in sorted(records.items()):
    folder=Path(record["folder"])
    with (folder/"A/reward_components.csv").open() as f:
        reward=list(csv.DictReader(f))
    with (folder/"startup.csv").open() as f:
        trace=list(csv.DictReader(f))
    assert len(reward)==len(trace)==1440
    arrivals={}
    for r in reward:
        t=datetime.fromisoformat(r["timestamp"])
        if float(r["total_occupancy"])>0:
            arrivals.setdefault(t.date(),t)
    total=first=empty_energy=energy=0.
    examples=[]
    for r in reward:
        t=datetime.fromisoformat(r["timestamp"])
        regret=-float(r["normalized_productivity_regret"])
        total+=regret
        energy+=float(r["normalized_energy_cost"])
        if float(r["total_occupancy"])==0:
            empty_energy+=float(r["normalized_energy_cost"])
        if t.date() in arrivals and arrivals[t.date()]<=t<arrivals[t.date()]+timedelta(hours=1):
            first+=regret
            if regret>0:
                examples.append((regret,r["timestamp"]))
    increases=[r for r in trace if r["checked"]=="1" and float(r["lead_after"])>float(r["lead_before"])]
    empty_increases=[r for r in increases if r["count"]!="" and float(r["count"])==0]
    rows.append(dict(scenario=name,comfort=total,first_hour_comfort=first,
                     first_hour_share=first/total if total>0 else None,
                     early_comfort_pattern=bool(total>0 and first/total>=.5),
                     energy=energy,empty_energy=empty_energy,
                     empty_energy_share=empty_energy/energy if energy>0 else None,
                     empty_energy_pattern=bool(energy>0 and empty_energy/energy>=.2),
                     increases=len(increases),empty_increases=len(empty_increases),
                     worst_early_timestamp=max(examples)[1] if examples else None,
                     update_examples=[dict(timestamp=r["timestamp"],count=r["count"],late_k=r["late_k"],
                                           before=r["lead_before"],after=r["lead_after"]) for r in empty_increases],
                     folder=str(folder)))
(root/"observations.json").write_text(json.dumps(rows,indent=2))
with (root/"observations.csv").open("w",newline="") as f:
    fields=[k for k in rows[0] if k!="update_examples"]
    writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(dict(total=len(rows),
    early_comfort=sum(r["early_comfort_pattern"] for r in rows),
    empty_energy=sum(r["empty_energy_pattern"] for r in rows),
    empty_lead_increase=sum(r["empty_increases"]>0 for r in rows)),indent=2))
