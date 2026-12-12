from pathlib import Path
exec(Path(__file__).with_name("review_full_logs.py").read_text().split("rows=[]")[0])
details=[]
for name,record in manifest["records"].items():
    f=Path(record["folder"]);r=read(f/"A/reward_components.csv");t=read(f/"A/timeseries.csv")
    events=[]
    for x,y in zip(r,t):
        temps=[float(v) for k,v in y.items() if k.startswith("zone_")]
        gap=max(max(294-min(temps),0),max(max(temps)-297,0))
        c=-float(x["normalized_productivity_regret"])
        if float(x["total_occupancy"])>0 and gap>5:
            events.append(dict(timestamp=x["timestamp"],gap=gap,comfort=c,minimum_k=min(temps),maximum_k=max(temps)))
    details.append(dict(scenario=name,steps=len(events),comfort=sum(e["comfort"] for e in events),events=sorted(events,key=lambda e:e["comfort"],reverse=True)[:3]))
(out/"deep-gaps.json").write_text(json.dumps(details,indent=2))
for x in details:
    if x["steps"]:print(x)

