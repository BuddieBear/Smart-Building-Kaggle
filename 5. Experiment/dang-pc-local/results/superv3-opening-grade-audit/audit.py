from pathlib import Path
from collections import defaultdict
from datetime import date
import csv,re
base=Path('results')
paths=sorted((base/'v2safe-full20-20261207-valid').rglob('timeseries.csv'))+sorted(base.glob('superv3-minneapolis[23]/B/*/timeseries.csv'))
out=[]
for p in paths:
 scenario=p.parts[-3] if 'B' not in p.parts else p.parts[1]
 cfg=((Path(__import__('os').environ['STARTER_KIT'])/'smart_buildings/training_scenarios')/scenario.replace('-','/')/'config.gin') if 'B' not in p.parts else next((base/'recoveryfloor-minneapolis-fixtures').rglob(scenario.replace('superv3-minneapolis','minneapolis_')+'/config.gin'))
 cfg=cfg.read_text()
 def val(k):return float(re.search('^'+k+r'\s*=\s*([\d.]+)',cfg,re.M)[1])
 lo,hi=val('heating_setpoint_day'),val('cooling_setpoint_day')
 start=int(val('morning_start_hour'))
 days=defaultdict(dict)
 with p.open() as f:
  rd=csv.reader(f); hdr=next(rd); zones=[i for i,n in enumerate(hdr) if re.fullmatch(r'zone_\d+_temp',n)]
  for row in rd:
   d,t=row[0].split('T'); m=int(t[3:5])
   if int(t[:2])!=start or m not in (0,5,10,15,20) or date.fromisoformat(d).weekday()>4:continue
   days[d][m]=[float(row[i]) for i in zones]
 for d,w in days.items():
  if len(w)!=5:continue
  def flags(m):return {(j,s) for j,v in enumerate(w[m]) for s,g in [('cold',lo-v),('hot',v-hi)] if g>0.25}
  prior,at,after=map(flags,(10,15,20))
  opening=flags(0)&flags(5)
  out.append(dict(scenario=scenario,date=d,at15=len(at),new_only=int(bool(at) and not at&prior),transient_only=int(bool(at) and not at&(prior|after)),early_only=int(bool(opening) and not at),opening=len(opening),log=str(p)))
dest=base/'superv3-opening-grade-audit';dest.mkdir(exist_ok=True)
with (dest/'morning.csv').open('w',newline='') as f:
 wr=csv.DictWriter(f,out[0]);wr.writeheader();wr.writerows(out)
for sc in dict.fromkeys(r['scenario'] for r in out):
 rows=[r for r in out if r['scenario']==sc]; print(sc,len(rows),sum(bool(r['at15']) for r in rows),*[sum(r[k] for r in rows) for k in ['new_only','transient_only','early_only']],next((r['date'] for r in rows if r['early_only']),''))
