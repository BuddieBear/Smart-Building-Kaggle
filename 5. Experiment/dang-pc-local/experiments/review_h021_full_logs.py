"""Analyze matched full-horizon reward and temperature logs."""
import csv
import json
import math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
out = root / "h021-log-review"
out.mkdir(exist_ok=True)
a_manifest = json.loads((root/"nmindui-full30-6ef9f365/manifest.json").read_text())
b_manifest = json.loads((root/"H-021-final20-revised/manifest.json").read_text())
assert len(a_manifest["records"]) == 30 and len(b_manifest["sources"]) == 20
keys = ("normalized_productivity_regret", "normalized_energy_cost", "normalized_carbon_emission")
weights = (-.6,.2,.2)

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def dump(name, rows):
    with (out/name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

base, pairs, peaks = [], [], []
totals = Counter()
for name, record in sorted(a_manifest["records"].items()):
    pa = Path(record["folder"])
    qa = json.loads((pa/"audit.json").read_text())
    a = read(pa/"A/reward_components.csv")
    assert len(a)==qa["num_steps"]==8640 and qa["seed"]==42
    assert qa["source_sha256"]==qa["variant_sha256"]==a_manifest["policy_sha256"]
    c,e,k = [w*math.fsum(float(r[key]) for r in a) for w,key in zip(weights,keys)]
    base.append(dict(scenario=name,comfort=c,energy=e,carbon=k,paired=name in b_manifest["sources"]))
    if name not in b_manifest["sources"]:
        continue
    pb = Path(b_manifest["sources"][name])
    qb = json.loads((pb/"audit.json").read_text())
    assert qb["seed"]==42 and qb["scenario"]==name and qb["num_steps"]==8640
    assert qb["simulator_commit"]==a_manifest["commit"] and qb["policy_sha256"].startswith("05c6628f")
    b = read(pb/"H-021/reward_components.csv")
    ta = read(pa/"A/timeseries.csv")
    tb = read(pb/"H-021/timeseries.csv")
    assert len(b)==len(ta)==len(tb)==8640
    changed_steps = {r["step"] for r in json.loads((pb/"margins.json").read_text()) if r["changed_zones"]}
    first, case, events = {}, Counter(), []
    for i,(x,y,u,v) in enumerate(zip(a,b,ta,tb,strict=True)):
        assert x["timestamp"]==y["timestamp"]==u["timestamp"]==v["timestamp"]
        assert x["total_occupancy"]==y["total_occupancy"]
        dt = datetime.fromisoformat(x["timestamp"])
        occupied = float(x["total_occupancy"])>0
        if occupied:
            first.setdefault(dt.date(),dt)
        period = "vacant" if not occupied else "first_hour" if dt-first[dt.date()]<timedelta(hours=1) else "later"
        c,e,k = [w*(float(y[key])-float(x[key])) for w,key in zip(weights,keys)]
        net = float(x["agent_reward"])-float(y["agent_reward"])
        assert abs(c+e+k-net)<1e-7
        for metric,value in zip(("comfort","energy","carbon","net"),(c,e,k,net)):
            case[period,metric]+=value
            totals[period,metric]+=value
        if c>1e-9:
            zones = [k for k in v if k.startswith("zone_")]
            crossings = sum(float(v[k])<294<=float(u[k]) for k in zones)
            events.append(dict(scenario=name,timestamp=x["timestamp"],period=period,occupancy=x["total_occupancy"],
                               comfort_delta=c,energy_delta=e,carbon_delta=k,net_delta=net,
                               min_a_k=min(float(u[k]) for k in zones),min_b_k=min(float(v[k]) for k in zones),
                               cold_crossing_zones=crossings,margin_changed=i in changed_steps))
    row = dict(scenario=name,positive_steps=len(events),margin_steps=len(changed_steps),
               positives_with_change=sum(r["margin_changed"] for r in events),
               positives_with_crossings=sum(r["cold_crossing_zones"]>0 for r in events))
    row.update({f"{period}_{metric}":case[period,metric] for period in ("vacant","first_hour","later") for metric in ("comfort","energy","carbon","net")})
    pairs.append(row)
    peaks.extend(sorted(events,key=lambda r:r["comfort_delta"],reverse=True)[:3])
dump("baseline-weighted.csv",base)
dump("paired-attribution.csv",pairs)
dump("comfort-peaks.csv",peaks)
summary = {p:{m:totals[p,m] for m in ("comfort","energy","carbon","net")} for p in ("vacant","first_hour","later")}
summary["baseline_totals"] = {m:sum(r[m] for r in base) for m in ("comfort","energy","carbon")}
(out/"summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
