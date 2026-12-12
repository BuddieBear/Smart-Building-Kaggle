from pathlib import Path
import csv,collections,math,statistics
from datetime import datetime,timedelta
r=Path('results')
cases=[*sorted((r/'H-031-partial-heat35').glob('building*/A/A')), *sorted(r.glob('superv3-minneapolis[23]/B/RecoveryFloor'))]
out=[]
for p in cases:
 case=p.parts[-3]; case=case.replace('superv3-','')
 def rows(f):return list(csv.DictReader((p/f).open()))
 h=rows('ahu_log.csv');v=rows('reward_components.csv');assert len(h)==len(v)==8640
 cmd=[k for k in h[0] if k.startswith('ahu_run_cmds')]; flows=[k for k in h[0] if k.startswith('ahu_flow_rates')]
 off=0;days=set();by=collections.defaultdict(list);examples=[]
 for i,(x,y) in enumerate(zip(h,v)):
  end=datetime.fromisoformat(y['timestamp']);assert end==datetime.fromisoformat(x['timestamp']);t=end-timedelta(minutes=5)
  on=sum(float(x[k])>0 for k in cmd)
  off=0 if on else off+1
  score=-float(y['agent_reward']);electric=float(y['electricity_energy_cost']);gas=float(y['natural_gas_energy_cost']);en=float(y['normalized_energy_cost'])*.2;carbon=float(y['normalized_carbon_emission'])*.2
  rec=(score,electric,gas,en,carbon)
  for k in ['all', 'on' if on else 'off']:by[k].append(rec)
  if not on and off>=7:
   by['off30'].append(rec)
   if sum(float(x[k]) for k in flows)==0:by['noflow30'].append(rec)
   if gas>0:
    days.add(t.date());examples.append((gas,str(t),score))
  if not on and gas>0:by['offgas'].append(rec)
  if t.hour>=19 or t.hour<6:by['night'].append(rec)
  if on and float(y['total_occupancy'])==0:by['onempty'].append(rec)
 print(case,len(days),sorted(examples,reverse=True)[:1])
 for k in ('all','off','off30','noflow30','offgas','onempty','night'):
  a=by[k];val=[sum(x[i] for x in a) for i in range(5)];total=[sum(x[i] for x in by['all']) for i in range(5)]
  out.append([case,k,len(a),*val,100*val[0]/total[0]])
  print(k,len(a),[round(t,2) for t in val[:3]],round(100*val[0]/total[0],3))
dest=r/'superv3-off-period-audit';dest.mkdir(exist_ok=True)
with (dest/'periods.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['case','period','steps','score_sum','electricity_cost','gas_cost','weighted_energy','weighted_carbon','pct_month_score']);w.writerows(out)

