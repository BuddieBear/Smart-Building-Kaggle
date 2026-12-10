from pathlib import Path
from collections import defaultdict,Counter
import json,math,itertools
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("group_repo", type=Path)
root = parser.parse_args().group_repo / "5. Experiment" / "dispatch_experiments"
db=defaultdict(dict); bad=set()
for f in sorted(root.rglob('*.json')):
 try: j=json.loads(f.read_text(encoding='utf-8-sig'))
 except (UnicodeError,ValueError): continue
 for x in (j if isinstance(j,list) else [j]):
  if not isinstance(x,dict) or x.get('steps',x.get('total_steps'))!=8640 or not isinstance(x.get('reward',x.get('total_reward')),(float,int)) or not x.get('scenario') or not x.get('policy'):continue
  name=x['policy'];sc=x['scenario'];v=-x.get('reward',x.get('total_reward'))/8640
  if x.get('guarded',0) or x.get('finished') is False:continue
  if 'score' in x and abs(x['score']-v)>1e-8:continue
  if x.get('arm') and name in ('Controller','SafeguardedHotCD','Instrumented'):
   name='V2Safe_HotCD_Final' if f.parent.parent.parent.name=='hotcd_selective_results' and x['arm']=='control' else f"{f.relative_to(root).parts[0]}:{x['arm']}"
  if not isinstance(name,str) or not isinstance(sc,str) or not math.isfinite(v) or v<=0:continue
  if sc in db[name] and abs(db[name][sc][0]-v)>1e-10:bad.add((name,sc))
  db[name][sc]=(v,f,x)
for name,sc in bad:db[name].pop(sc,None)
def region(s):return s.split('/')[-1].split('_')[0]
def match(a,b):
 ss=sorted(set(db[a])&set(db[b]))
 def delta(ss):return (sum(db[b][s][0] for s in ss)/sum(db[a][s][0] for s in ss)-1)*100
 return ss,delta
from pathlib import Path
import csv
from statistics import mean
a, b, c = 'TripleCombinedV2Safe', 'V2Safe_HotCD_Final', 'V2CD_SuperV3'
ss, delta = match(a,b)
regions = sorted(set(map(region,ss)))
direct, delta_direct = match(c,b)
dest=Path('results/superv3-score-threshold-audit')
dest.mkdir(exist_ok=True)
fields=['scenario','station','old_score','hotcd_score','delta_old_pct','superv3_score','delta_superv3_pct','old_log','hotcd_log','superv3_log']
rows=[]
for s in ss:
 av,ap,ax=db[a][s]; bv,bp,bx=db[b][s]
 assert abs(ax['person_hours']-bx['person_hours'])<1e-6
 if s in direct:
  cv,cp,cx=db[c][s]
  assert abs(cx['person_hours']-bx['person_hours'])<1e-6
 rows.append(dict(zip(fields,[s,region(s),av,bv,delta([s]),cv if s in direct else '',delta_direct([s]) if s in direct else '',str(ap.relative_to(root)),str(bp.relative_to(root)),str(cp.relative_to(root)) if s in direct else ''])))
def save(fn,header,rows):
 with (dest/fn).open('w',newline='',encoding='utf-8-sig') as f:
  wr=csv.DictWriter(f,fieldnames=header); wr.writeheader();wr.writerows(rows)
save('pairs.csv',fields,rows)
comparisons=[]
for variant in sorted(set(db)-{c}):
 panel,change=match(c,variant)
 if not panel:continue
 comparisons.append(dict(variant=variant,n=len(panel),regions=len(set(map(region,panel))),delta_pct=change(panel)))
save('direct-screen.csv',list(comparisons[0]),comparisons)
def selkey(r):return (not bool(r['superv3_log']),r['scenario'].startswith('random'),r['scenario'])
groups=[sorted((r for r in rows if r['station']==rg),key=selkey) for rg in regions]
show=[g[0] for g in groups]+[g[1] for g in groups if len(g)>1][:4]
for r in sorted(show,key=lambda r:(r['station'],r['scenario'])):
 print(r['scenario'],' '.join(f'{r[k]:.6f}' if r[k]!='' else '—' for k in fields[2:7]))
for aa,panel,fn in [(a,ss,delta),(c,direct,delta_direct),(a,direct,delta)]:
 print(aa,len(panel),mean(db[aa][s][0] for s in panel),mean(db[b][s][0] for s in panel),fn(panel),sum(fn([s])<0 for s in panel),sum(fn([s])==0 for s in panel))
print('relative costs',[(k,100*(sum(db[b][s][2]['components'][k] for s in ss)/sum(db[a][s][2]['components'][k] for s in ss)-1)) for k in ('electricity_energy_cost','natural_gas_energy_cost')])
