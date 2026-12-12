"""Read-only weather attribution of full and prefix baseline windows."""
import csv,json,math
from pathlib import Path
repo=Path(__file__).resolve().parents[1]
full=json.loads((repo/'results/nmindui-full30-6ef9f365/manifest.json').read_text())
short=json.loads((repo/'results/nmindui-scan30-268e2b67/manifest.json').read_text())
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
rows=[]
for n in (600,1440,8640):
    groups={k:[] for k in ('cold','cool','mild','hot','extreme_hot')}
    for name,rec in full['records'].items():
        folder=Path(rec['folder'])
        r=read(folder/'A/reward_components.csv')[:n]
        h=read(folder/'A/ahu_log.csv')[:n]
        assert len(r)==len(h)==n
        if n==1440:
            old=read(Path(short['records'][name]['folder'])/'A/reward_components.csv')
            assert len(old)==n
            assert all(x['timestamp']==y['timestamp'] and abs(float(x['agent_reward'])-float(y['agent_reward']))<1e-10 for x,y in zip(r,old))
        t=math.fsum(float(x['outside_air'])-273.15 for x in h)/n
        g='cold' if t<0 else 'cool' if t<10 else 'mild' if t<22 else 'hot' if t<=30 else 'extreme_hot'
        score=-math.fsum(float(x['agent_reward']) for x in r)/n
        groups[g].append((name,score))
    total=math.fsum(v for g in groups.values() for _,v in g)
    for g,v in groups.items():
        rows.append(dict(steps=n,regime=g,count=len(v),share_pct=100*math.fsum(x[1] for x in v)/total,scenarios=';'.join(x[0] for x in v)))
    print(n,{g:dict(count=len(v),share=100*math.fsum(x[1] for x in v)/total) for g,v in groups.items()})
out=repo/'results/weather-window-review'
out.mkdir(exist_ok=True)
with (out/'baseline-windows.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
