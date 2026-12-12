from pathlib import Path
import csv,json,collections,sys,os,statistics
from datetime import datetime
repo=Path.cwd();kit=(repo/'../../work/starter-kit').resolve()
sys.path[:0]=[str(kit),str(kit/'.venv/Lib/site-packages')];os.chdir(kit)
from smart_buildings import evaluate as ev
r=repo/'results';out=[]
for p in [*sorted((r/'H-031-partial-heat35').glob('building*/A/A')),*sorted(r.glob('superv3-minneapolis[23]/B/RecoveryFloor'))]:
 case=p.parts[-3]
 cfg=kit/'smart_buildings/training_scenarios'/case.replace('-','/')/'config.gin' if case.startswith('building') else (r/'recoveryfloor-minneapolis-fixtures/building_train_8'/('minneapolis_'+case[-1])/'config.gin')
 env=ev.load_hybrid_environment(cfg);m=ev.create_building_meta_data(env,cfg.parent);idx,=m['water_indices']
 h=list(csv.DictReader((p/'ahu_log.csv').open()));v=list(csv.DictReader((p/'reward_components.csv').open()));cols=[k for k in h[0] if k.startswith('ahu_run_cmds')];run=0;g=collections.defaultdict(list)
 with (p.parent/'actions.jsonl').open() as f:
  for i,line in enumerate(f):
   x=h[i];y=v[i];on=any(float(x[k])>0 for k in cols);run=0 if on else run+1
   if run<7:continue
   setpoint=310+20*(1+json.loads(line)['continuous_action'][idx]);gas=float(y['natural_gas_energy_cost'])
   label='above_min' if setpoint>310.0001 else 'minimum'
   g[label].append((gas,setpoint,-float(y['agent_reward']),y['timestamp']))
 total=-sum(float(x['agent_reward']) for x in v)
 for k,l in g.items():
  ex=max(l);rec=[case,k,len(l),sum(t[0] for t in l),max(t[1] for t in l),100*sum(t[2] for t in l)/total,*ex];out.append(rec);print(rec)
with (r/'superv3-off-period-audit/water.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['case','command','steps','gas_cost','max_target_K','score_share_pct','example_gas','example_target','example_penalty','example_end']);w.writerows(out)

