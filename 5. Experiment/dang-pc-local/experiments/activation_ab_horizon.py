"""Extract observed intervention onsets from local diagnostic traces."""
import csv,json,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results'
out=root/'ab-horizon-review-20261207'
with (out/'pairs.csv').open(encoding='utf-8') as f: rows=list(csv.DictReader(f))
for r in rows:
    label,sc=r['mechanism'],r['scenario']; key=sc.replace('/','-')
    step=None; source=''
    if label=='H-021':
        for base in [root/'H-021-full20-4991666e',root/'H-021-extra3-ddc99504']:
            p=base/key/'margins.json'
            if p.exists():
                x=json.loads(p.read_text(encoding='utf-8'))
                if x:step=min(int(z['step']) for z in x)+1
                source=str(p);break
    elif label=='H-025':
        p=Path(r['b_path']).parents[1]/'trace.json'
        if p.exists():
            x=json.loads(p.read_text(encoding='utf-8'))
            for z in x:
                if z.get('early_empty'):
                    step=int(z['step'])+1;break
            source=str(p)
    elif label=='X-18':
        p=Path(r['b_path']).parents[1]/'actions.jsonl'
        if p.exists():
            with p.open(encoding='utf-8') as f:
                for line in f:
                    if re.search(r'"blocked_zones": \[(?!\])',line):
                        step=int(re.search(r'"step": (\d+)',line).group(1))+1;break
            source=str(p)
    r['activation_step']=step if step is not None else ''
    r['activation_source']=source
with (out/'pairs.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('onsets',[(r['mechanism'],r['scenario'],r['activation_step']) for r in rows if r['steps']=='8640'])
