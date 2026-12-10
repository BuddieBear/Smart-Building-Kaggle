"""Read-only analysis of three full extreme-hot baseline cases."""
import csv,json,math
from pathlib import Path
from datetime import datetime,timedelta
repo=Path(__file__).resolve().parents[1]
m=json.loads((repo/'results/nmindui-full30-6ef9f365/manifest.json').read_text())
out=repo/'results/extreme-hot-review-20261207';out.mkdir(exist_ok=True)
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
rows=[];events=[]
for name in ('building_train_1/phoenix_5','building_train_2/phoenix_6','building_train_8/phoenix_4'):
    p=Path(m['records'][name]['folder'])
    rs=read(p/'A/reward_components.csv');ts=read(p/'A/timeseries.csv');hs=read(p/'A/ahu_log.csv')
    assert len(rs)==len(ts)==len(hs)==8640
    groups={};first={}
    zones=[k for k in ts[0] if k.startswith('zone_')]
    for i,(r,t,h) in enumerate(zip(rs,ts,hs)):
        dt=datetime.fromisoformat(r['timestamp']);assert dt==datetime.fromisoformat(h['timestamp']) and r['timestamp']==t['timestamp']
        occupied=float(r['total_occupancy'])>0
        if occupied:first.setdefault(dt.date(),dt)
        period='vacant' if not occupied else 'first_hour' if dt-first[dt.date()]<timedelta(hours=1) else 'later'
        c=-.6*float(r['normalized_productivity_regret']);e=.2*float(r['normalized_energy_cost']);k=.2*float(r['normalized_carbon_emission']);loss=-float(r['agent_reward'])
        assert abs(c+e+k-loss)<1e-7
        temp=[float(t[z]) for z in zones];mx=max(temp);mn=min(temp)
        on=sum(int(v) for k,v in h.items() if k.startswith('ahu_run_cmds_'))
        labels=['all',period]
        if occupied and dt.hour>=7 and mx<=296.5 and float(r['electricity_energy_cost'])>0:labels.append('all_zones_below_296_5_after7')
        if occupied and mn<294:labels.append('some_zone_cold')
        if occupied and mx>297:labels.append('some_zone_hot')
        if float(r['natural_gas_energy_cost'])>0:labels.append('gas_positive')
        for label in labels:
            g=groups.setdefault(label,dict(scenario=name,period=label,steps=0,comfort=0.,energy=0.,carbon=0.,loss=0.,gas=0.,electric=0.,min_k=1000.,max_k=0.))
            for key,val in [('steps',1),('comfort',c),('energy',e),('carbon',k),('loss',loss),('gas',float(r['natural_gas_energy_cost'])),('electric',float(r['electricity_energy_cost']))]:g[key]+=val
            g['min_k']=min(g['min_k'],mn);g['max_k']=max(g['max_k'],mx)
        if 'all_zones_below_296_5_after7' in labels:
            events.append(dict(scenario=name,timestamp=r['timestamp'],loss=loss,comfort=c,electric=float(r['electricity_energy_cost']),min_k=mn,max_k=mx,ahu_on=on,outside_c=float(h['outside_air'])-273.15))
    rows.extend(groups.values())
    print(name,json.dumps(groups))
for filename,data in [('periods.csv',rows),('cool-headroom-examples.csv',sorted(events,key=lambda x:x['loss'],reverse=True)[:50])]:
    if data:
        with (out/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,data[0]);w.writeheader();w.writerows(data)
