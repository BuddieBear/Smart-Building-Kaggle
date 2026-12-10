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
  temps=[310+20*(1+json.loads(line)['continuous_action'][idx]) for line in f]
 times=[datetime.fromisoformat(x['timestamp']) for x in v]
 from datetime import timedelta
 starts=[t-timedelta(minutes=5) for t in times]
 closes=[i for i,t in enumerate(starts) if t.weekday()<5 and t.strftime('%H:%M')=='19:00' and i>=5 and i+24<=len(h)]
 n=0;gas=score=0; highdays=0; example=None
 for i in closes:
  if not all(abs(t-310)<1e-4 for t in temps[i-5:i]) or temps[i]<310.001:continue
  n+=1
  ids=[]
  for j in range(i,i+24):
   if any(float(h[j][k])>0 for k in cols) or temps[j]<310.001:break
   ids.append(j)
  add=sum(float(v[j]['natural_gas_energy_cost']) for j in ids)
  if add>0:
   highdays+=1
   if example is None:example=(str(starts[i]),round(temps[i],2),len(ids)*5,round(add,4))
  gas+=add;score+=sum(-float(v[j]['agent_reward']) for j in ids)
 total=-sum(float(x['agent_reward']) for x in v)
 print(case,len(closes),n,highdays,gas,score,100*score/total,example)
 out.append([case,len(closes),n,highdays,gas,score,100*score/total,example])
with (r/'superv3-off-period-audit/closing.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['case','weekday_closings','command_rebound','positive_gas_days','gas_cost','score_sum','pct_case_score','first_example']);w.writerows(out)

