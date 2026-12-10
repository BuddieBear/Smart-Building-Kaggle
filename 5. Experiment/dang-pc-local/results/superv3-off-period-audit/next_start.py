from pathlib import Path
from datetime import datetime,timedelta
import csv, statistics
root=Path("results")
out=[]
for p in [*sorted(root.glob("H-031-partial-heat35/building*/A/A")),*sorted(root.glob("superv3-minneapolis[23]/B/RecoveryFloor"))]:
    with (p/"ahu_log.csv").open() as f: h=list(csv.DictReader(f))
    with (p/"reward_components.csv").open() as f: v=list(csv.DictReader(f))
    assert len(h)==len(v)==8640
    on=[any(float(x[k])>0 for k in x if k.startswith("ahu_run_cmds")) for x in h]
    for i,(x,y) in enumerate(zip(h,v)):
        t=datetime.fromisoformat(y["timestamp"])
        assert datetime.fromisoformat(x["timestamp"])==t
        t-=timedelta(minutes=5)
        if t.weekday()>=5 or (t.hour,t.minute)!=(19,0) or on[i]: continue
        j=next((j for j in range(i+1,len(h)) if on[j]),None)
        if j is None: continue
        gas=sum(float(z["natural_gas_energy_cost"]) for z in v[i:min(j,i+24)])
        if gas>0: out.append([p.parts[-3],t.isoformat(),(j-i)/12,gas])
with (root/"superv3-off-period-audit/next-start.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["case","closing","hours_to_next_AHU","first_2h_gas_cost"]);w.writerows(out)
for case in sorted(set(x[0] for x in out)):
    h=[x[2] for x in out if x[0]==case];print(case,len(h),min(h),statistics.median(h),max(h))
