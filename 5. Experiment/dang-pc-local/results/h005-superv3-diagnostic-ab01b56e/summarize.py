import csv,json,collections,datetime
from pathlib import Path
p=Path(__file__).parent
m=json.loads((p/'manifest.json').read_text())
low,high=m['comfort']
groups=collections.defaultdict(lambda:[0,0.,0.,0,0,0,0])
with (p/'predictions.csv').open() as f:
 for x in csv.DictReader(f):
    a,b,y=[float(x[k]) for k in ('superv3_K','rls_K','target_K')]
    t=datetime.datetime.fromisoformat(x['timestamp'])
    band=lambda v: -1 if v<low else (1 if v>high else 0)
    wrong_a,wrong_b=band(a)!=band(y),band(b)!=band(y)
    keys=['all']
    if 6<=t.hour<8 and t.weekday()<5:
        keys+=['opening',str(t.date())]
    for k in keys:
        g=groups[k]
        for i,v in enumerate([1,abs(a-y),abs(b-y),wrong_a,wrong_b,wrong_a and not wrong_b,wrong_b and not wrong_a]):
            g[i]+=v
with (p/'summary.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow(['window','zone_steps','mae_superv3','mae_rls','wrong_superv3','wrong_rls','corrected','introduced'])
 for k,(n,a,b,*counts) in groups.items():
    w.writerow([k,n,a/n,b/n,*counts])
    print(k,n,a/n,b/n,*counts)
