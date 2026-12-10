"""Verify paired run metadata, without changing any run."""
import csv,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results/ab-horizon-review-20261207'
sim=Path(__file__).resolve().parents[3]/'work/starter-kit/smart_buildings/training_scenarios'
rows=list(csv.DictReader((root/'pairs.csv').open(encoding='utf-8')))
problems=[]; inspected=[]
for r in rows:
    ap=Path(r['a_path']);bp=Path(r['b_path']);aa=ap.parents[1]/'audit.json';ba=bp.parents[1]/'audit.json'
    a=json.loads(aa.read_text(encoding='utf-8')) if aa.exists() else {}
    b=json.loads(ba.read_text(encoding='utf-8')) if ba.exists() else {}
    if not a or not b:problems.append((r['mechanism'],r['scenario'],'missing audit'))
    for key in ('seed',):
        if key in a and key in b and a[key]!=b[key]:problems.append((r['mechanism'],r['scenario'],key))
    for doc in (a,b):
        if 'scenario' in doc and not str(doc['scenario']).replace('\\','/').endswith(r['scenario']):problems.append((r['mechanism'],r['scenario'],'scenario'))
    config=sim/r['scenario']/'config.gin'
    if config.exists():
        raw=config.read_bytes(); versions={hashlib.sha256(raw).hexdigest(),hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest(),hashlib.sha256(raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')).hexdigest()}
        for doc in (a,b):
            if doc.get('config_sha256') and doc['config_sha256'] not in versions:problems.append((r['mechanism'],r['scenario'],'config_sha256'))
    for key in ('num_steps',):
        if key in b and int(b[key])!=int(r['steps']):problems.append((r['mechanism'],r['scenario'],key))
    inspected.append({'mechanism':r['mechanism'],'scenario':r['scenario'],'a_audit':str(aa),'b_audit':str(ba),'a_seed':a.get('seed',''),'b_seed':b.get('seed',''),'a_config_sha256':a.get('config_sha256',''),'b_config_sha256':b.get('config_sha256',''),'metadata_match':not any(z[:2]==(r['mechanism'],r['scenario']) for z in problems)})
with (root/'audit_checks.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(inspected[0]));w.writeheader();w.writerows(inspected)
print('pairs',len(rows),'metadata_issues',len(problems),problems[:20]);print('missing_config_hash',sum(not x['a_config_sha256'] or not x['b_config_sha256'] for x in inspected))
