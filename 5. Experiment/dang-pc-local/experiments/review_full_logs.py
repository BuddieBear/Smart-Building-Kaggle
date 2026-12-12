import csv,json,hashlib,math
from pathlib import Path
from datetime import datetime,timedelta
base=Path(__file__).resolve().parents[3]
repo=base/"outputs/ML-Competition"
root=repo/"results/nmindui-full30-6ef9f365"
manifest=json.loads((root/"manifest.json").read_text())
out=repo/"results/log-review-20261206"
out.mkdir(exist_ok=True)
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
rows=[]
for name,record in manifest["records"].items():
    folder=Path(record["folder"])
    a=json.loads((folder/"audit.json").read_text())
    config=base/"work/starter-kit/smart_buildings/training_scenarios"/name/"config.gin"
    assert a["num_steps"]==8640 and a["seed"]==42
    assert a["source_sha256"]==a["variant_sha256"]==manifest["policy_sha256"]
    assert a["config_sha256"]==hashlib.sha256(config.read_bytes()).hexdigest()
    assert Path(a["scenario"]).as_posix().replace("\\","/").endswith(name)
    r=read(folder/"A/reward_components.csv")
    t=read(folder/"A/timeseries.csv")
    h=read(folder/"A/ahu_log.csv")
    assert len(r)==len(t)==len(h)==8640
    first={}
    for i,x in enumerate(r):
        assert x["timestamp"]==t[i]["timestamp"]
        assert datetime.fromisoformat(x["timestamp"])==datetime.fromisoformat(h[i]["timestamp"])
        if float(x["total_occupancy"])>0:
            dt=datetime.fromisoformat(x["timestamp"])
            first.setdefault(dt.date(),dt)
    total=early=late=vacenergy=energy=0.
    peak=(0,None)
    for x in r:
        dt=datetime.fromisoformat(x["timestamp"])
        c=-float(x["normalized_productivity_regret"])
        total+=c
        energy+=float(x["normalized_energy_cost"])
        if float(x["total_occupancy"])>0:
            if dt<first[dt.date()]+timedelta(hours=1):early+=c
            else:late+=c
            if c>peak[0]:peak=(c,x["timestamp"])
        else:vacenergy+=float(x["normalized_energy_cost"])
    rows.append(dict(scenario=name,comfort=total,first_hour=early,later=late,
        first_hour_fraction=early/total if total else 0,energy=energy,vacant_energy_fraction=vacenergy/energy if energy else 0,
        peak_comfort=peak[0],peak_timestamp=peak[1],folder=str(folder)))
with (out/"patterns.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
print("first hour >=50%",sum(x["first_hour_fraction"]>=.5 and x["comfort"]>0 for x in rows))
for x in sorted(rows,key=lambda x:x["comfort"],reverse=True)[:10]:print(x)
print("energy vacant >=20%",sum(x["vacant_energy_fraction"]>=.2 for x in rows))
