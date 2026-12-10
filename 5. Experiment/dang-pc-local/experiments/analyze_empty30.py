"""Read completed H-025 evidence; quantify whole-day and later effects."""
import csv
import json
import math
from pathlib import Path
import sys

root=Path(sys.argv[1]).resolve()
m=json.loads((root/'manifest.json').read_text())
assert m['status']=='complete'
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
days=[]
for name,folder in m['jobs'].items():
    a=read(Path(m['baseline'][name])/'A/reward_components.csv')
    b=read(Path(folder)/'H-025/reward_components.csv')
    t=json.loads((Path(folder)/'trace.json').read_text())
    assert len(a)==len(b)==len(t)==8640
    before=[]
    for date in sorted(set(r['timestamp'][:10] for r in b)):
        ix=[i for i,x in enumerate(b) if x['timestamp'].startswith(date)]
        changed=[i for i in ix if t[i]['early_empty']]
        row=dict(scenario=name,date=date,steps=len(ix),early_empty_steps=len(changed),
                 occupied_steps=sum(float(b[i]['total_occupancy'])>0 for i in ix),
                 first_early_empty=t[changed[0]]['timestamp'] if changed else '')
        for arm,data in [('a',a),('b',b)]:
            row['loss_'+arm]=-math.fsum(float(data[i]['agent_reward']) for i in ix)
            row['comfort_'+arm]=-math.fsum(float(data[i]['normalized_productivity_regret']) for i in ix)
        row['loss_delta']=row['loss_b']-row['loss_a']
        days.append(row)
with (root/'daily-comparison.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,days[0]);w.writeheader();w.writerows(days)
for name in m['scenarios']:
    rows=[x for x in days if x['scenario']==name]
    print(name,'eligible days',sum(x['early_empty_steps']>0 for x in rows),
          'eligible steps',sum(x['early_empty_steps'] for x in rows),
          'worst day',max(rows,key=lambda x:x['loss_delta']))
    print('empty full days', [x for x in rows if x['steps']==288 and not x['occupied_steps'] and x['early_empty_steps']])
for r in m['comparisons']:
    print(json.dumps(r))
