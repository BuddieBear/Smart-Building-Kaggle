import csv,json,os
from pathlib import Path
from smart_buildings import evaluate as ev

p=Path(__file__).resolve().parents[1]
os.chdir(p.parents[2]/'work/starter-kit')
jobs=[(d,d.name.replace('-','/',1),'V2Safe','CleanDrift') for d in sorted((p/'v2safe-full20-20261207-valid').iterdir()) if d.is_dir()]
for root in sorted(p.glob('recoveryfloor-gain0-*')):
 d=root/'A'
 a=d/'audit.json'
 if a.exists():
  row=json.loads(a.read_text())
  jobs.append((d,row['manifest']['scenario'],'RecoveryFloor','RecoveryFloor'))
for k in (2,3):
 jobs.append((p/f'recoveryfloor-closing-minneapolis{k}/A',f'building_train_8/minneapolis_{k}','RecoveryFloor','closing comfort'))
meta={}
out=[]
for d,sc,sub,model in jobs:
 try:
  if sc not in meta:
   cfg=(p/'recoveryfloor-minneapolis-fixtures' if 'minneapolis' in sc else Path('smart_buildings/training_scenarios'))/sc/'config.gin'
   env=ev.load_hybrid_environment(cfg)
   meta[sc]=ev.create_building_meta_data(env,cfg.parent)
  m=meta[sc]
  az={v:int(k.split('_')[-1])-1 for k,vs in m['ahu_zone_assignments'].items() for v in vs}
  slots=[(az['room_'+v.split('_')[-1]],z['supply_air_damper_percentage_command'],z['reheat_valve_percentage_command']) for v,z in sorted(m['zone_action_indices'].items(),key=lambda x:int(x[0].split('_')[-1]))]
  with (d/sub/'ahu_log.csv').open() as f:h=list(csv.DictReader(f))
  counts=[];inside=[]
  for i,line in enumerate((d/'actions.jsonl').open()):
   row=json.loads(line);a=row.get('continuous',row.get('continuous_action'))
   active=[j for j,(k,x,y) in enumerate(slots) if int(h[i][f'ahu_run_cmds_{k}']) and a[y]<-0.999998 and -.7998<a[x]<.9998]
   counts.append(len(active))
   if row.get('debug') is not None:
    temp,lo,hi=row['debug'][:3]
    inside.append(sum(lo[j]<=temp[j]<=hi[j] for j in active))
  assert len(counts)==len(h)==8640
  out.append(dict(scenario=sc,model=model,steps_with_signal=sum(x>0 for x in counts),zone_steps=sum(counts),estimate_in_target_steps=sum(x>0 for x in inside) if inside else None,log=str(d)))
 except Exception as e:
  out.append(dict(scenario=sc,model=model,error=str(e),log=str(d)))
 print(out[-1],flush=True)
(p/'log-review-20261208/damper-all-traces-checked.json').write_text(json.dumps(out,indent=2))
