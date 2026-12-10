import sys,json,csv,os,collections
from pathlib import Path
repo=Path.cwd(); kit=(repo/'../../work/starter-kit').resolve()
sys.path[:0]=[str(kit),str(kit/'.venv/Lib/site-packages')];os.chdir(kit)
from smart_buildings import evaluate as ev
dest=repo/'results/afternoon-departure-crosscase';rows=[]
for p in sorted((repo/'results').glob('X-18-*/building_train_*/audit.json')):
 d=p.parent
 if d.parent.name not in ('X-18-two-cases','X-18-expanded16'):continue
 audit=json.loads(p.read_text()); sc=audit['scenario']
 if audit['num_steps']!=8640:continue
 cfg=kit/'smart_buildings/training_scenarios'/sc/'config.gin'
 env=ev.load_hybrid_environment(cfg);m=ev.create_building_meta_data(env,cfg.parent)
 local=json.loads((d/'metadata.json').read_text());zs=local['zones'];idx=m['zone_action_indices']
 h=list(csv.DictReader((d/'V2Safe/ahu_log.csv').open()))
 group={z:k for k,g in enumerate(local['members']) for z in g}
 win=collections.deque(maxlen=8);count=last=all_on=0;example=''
 for i,line in enumerate((d/'actions.jsonl').open()):
  x=json.loads(line);win.append(x)
  if len(win)<8:continue
  w=list(win)
  if not '13:00'<=w[1]['timestamp'][11:16]<'19:00':continue
  for j,z in enumerate(zs):
   if not w[0]['zone_occupancy'][j]>0 or any(y['zone_occupancy'][j]!=0 for y in w[1:]):continue
   count+=1
   vi=idx[z]['reheat_valve_percentage_command'];di=idx[z]['supply_air_damper_percentage_command']
   def active(k):return w[k]['continuous'][vi]>-.99999 and int(h[i-7+k]['ahu_run_cmds_'+str(group[j])])>0
   last+=active(7)
   if all(active(k) for k in range(2,8)):
    all_on+=1
    if not example:example=f"{z} {w[2]['timestamp']} .. {h[i]['timestamp']}, valve% {[(round(50*(y['continuous'][vi]+1),1)) for y in w[2:]]}, damper% {[(round(50*(y['continuous'][di]+1),1)) for y in w[2:]]}"
 rows.append([sc,count,last,all_on,example]);print(rows[-1],flush=True)
 with (dest/'oracle-valve-30min.csv').open('w',newline='',encoding='utf-8-sig') as f:
  wr=csv.writer(f);wr.writerow(['scenario','empty_events','valve_and_ahu_at_end','six_steps_valve_and_ahu','first_example']);wr.writerows(rows)

