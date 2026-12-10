from pathlib import Path
exec(Path(__file__).with_name("review_full_logs.py").read_text().split("rows=[]")[0])
rows=[]
for name,record in manifest["records"].items():
    f=Path(record["folder"]);r=read(f/"A/reward_components.csv");t=read(f/"A/timeseries.csv")
    count=0;energy=0.;carbon=0.;example=None;short=0
    for i,(x,y) in enumerate(zip(r,t)):
        temps=[float(v) for k,v in y.items() if k.startswith("zone_")]
        dt=datetime.fromisoformat(x["timestamp"])
        if dt.hour>=7 and float(x["total_occupancy"])>0 and min(temps)>=294 and max(temps)<=297 and float(x["natural_gas_energy_cost"])>0:
            count+=1;short+=i<1440
            energy+=float(x["normalized_energy_cost"]);carbon+=float(x["normalized_carbon_emission"])
            example=example or x["timestamp"]
    rows.append(dict(scenario=name,steps=count,short_steps=short,energy=energy,carbon=carbon,example=example))
with (out/"warm-heating.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
for x in sorted(rows,key=lambda x:x["energy"],reverse=True)[:12]:print(x)
print("cases",sum(x["steps"]>0 for x in rows))
