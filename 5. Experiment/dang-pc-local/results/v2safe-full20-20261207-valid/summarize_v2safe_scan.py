"""Verify and summarize mutually exclusive operating modes, without resimulation."""
import csv
import json
import math
from pathlib import Path
import sys
from collections import defaultdict

root=Path(sys.argv[1])
manifest=json.loads((root/'manifest.json').read_text())
scores=[]
modes=[]
aggregate=defaultdict(lambda: [0,0.,0.,0.,0.])
for name in manifest['scenarios']:
    folder=root/name.replace('/','-')
    audit=json.loads((folder/'audit.json').read_text())
    assert audit['num_steps']==8640 and audit['policy_sha256']==manifest['policy_sha256']
    old=Path(manifest['baseline'][name]['folder'])
    a=json.loads((old/'audit.json').read_text())
    assert a['num_steps']==8640 and a['seed']==audit['seed']==42
    assert a['source_sha256']==a['variant_sha256']=='43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b'
    assert a['config_sha256']==audit['config_sha256']
    groups=defaultdict(lambda: [0,0.,0.,0.,0.])
    paths=[folder/'V2Safe/reward_components.csv',folder/'V2Safe/ahu_log.csv',folder/'actions.jsonl',old/'A/reward_components.csv']
    with paths[0].open() as f,paths[1].open() as g,paths[2].open() as h,paths[3].open() as j:
        count=0
        for r,ahu,line,baseline in zip(csv.DictReader(f),csv.DictReader(g),h,csv.DictReader(j),strict=True):
            action=json.loads(line)
            assert action['step']==count
            assert all(math.isfinite(v) for v in action['continuous'])
            assert r['timestamp']==ahu['timestamp'].replace(' ','T')==baseline['timestamp']
            values=[float(r[k]) for k in ['agent_reward','normalized_productivity_regret','normalized_energy_cost','normalized_carbon_emission']]
            assert all(map(math.isfinite,values))
            reward,comfort,energy,carbon=values
            weighted=[-0.6*comfort,0.2*energy,0.2*carbon]
            assert abs(sum(weighted)+reward)<1e-7
            occupancy='occupied' if float(r['total_occupancy'])>0 else 'empty'
            run=any(float(v)>0 for k,v in ahu.items() if k.startswith('ahu_run_cmds'))
            service='gas' if float(r['natural_gas_energy_cost'])>1e-8 else 'no_gas'
            mode=occupancy+' / '+('AHU_on' if run else 'AHU_off')+' / '+service
            x=groups[mode];x[0]+=1;x[1]+=-reward
            for k,v in enumerate(weighted,2):x[k]+=v
            count+=1
    assert count==8640
    with (folder/'V2Safe/timeseries.csv').open() as f:
        temperatures=list(csv.DictReader(f))
    assert len(temperatures)==count
    assert all(math.isfinite(float(v)) for r in temperatures for k,v in r.items() if k.startswith('zone_'))
    total=sum(v[1] for v in groups.values())
    assert abs(total+audit['total_reward'])<1e-7
    oldscore=-a['mean_reward'];newscore=total/count
    scores.append(dict(scenario=name,score=newscore,baseline_score=oldscore,improvement_pct=100*(oldscore-newscore)/oldscore,seconds=audit['seconds'],comfort=sum(v[2] for v in groups.values()),energy=sum(v[3] for v in groups.values()),carbon=sum(v[4] for v in groups.values()),diagnostics=json.dumps(audit['diagnostics'])))
    for mode,v in groups.items():
        modes.append(dict(scenario=name,mode=mode,steps=v[0],loss=v[1],share_pct=100*v[1]/total,comfort=v[2],energy=v[3],carbon=v[4]))
        for k in range(5):aggregate[mode][k]+=v[k]
grand=sum(v[1] for v in aggregate.values())
def save(filename,rows):
    with (root/filename).open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
save('scores.csv',scores)
save('modes-by-scenario.csv',modes)
save('modes-overall.csv',[dict(mode=k,steps=v[0],loss=v[1],share_pct=100*v[1]/grand,comfort=v[2],energy=v[3],carbon=v[4]) for k,v in sorted(aggregate.items(),key=lambda x:-x[1][1])])
print(json.dumps({'cases':len(scores),'mean_score':sum(x['score'] for x in scores)/20,'mean_baseline':sum(x['baseline_score'] for x in scores)/20,'better':sum(x['score']<x['baseline_score'] for x in scores),'worse':sum(x['score']>x['baseline_score'] for x in scores)},indent=2))
