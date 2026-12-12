"""Verify results and exclude the Fairbanks8 run affected by trace DST errors."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

root=Path(sys.argv[1]).resolve()
m=json.loads((root/'manifest.json').read_text())
assert m['status']=='complete'
if not (root/'initial-manifest.json').exists():
    (root/'initial-manifest.json').write_text(json.dumps(m,indent=2))
m.setdefault('excluded_runs',{})
for name in ('building_train_2/fairbanks_2','building_train_8/fairbanks_8'):
    corrected=root/'corrected-trace'/name.replace('/','-')
    if corrected.exists() and str(corrected)!=m['jobs'][name]:
        m['excluded_runs'][m['jobs'][name]]='Trace-only current_local_timestamp DST exception on 12 steps. Replaced; original output preserved.'
        m['jobs'][name]=str(corrected)
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
rows=[]
for name,folder in m['jobs'].items():
    folder=Path(folder)
    qa=json.loads((Path(m['baseline'][name])/'audit.json').read_text())
    qb=json.loads((folder/'audit.json').read_text())
    qh=json.loads((Path(m['h021'][name])/'audit.json').read_text())
    assert qa['config_sha256']==qb['config_sha256']==qh['config_sha256']
    assert qb['simulator_commit']==qh['simulator_commit']==m['simulator_commit']
    assert qb['num_steps']==qa['num_steps']==qh['num_steps']==8640
    assert qb['seed']==qa['seed']==qh['seed']==42
    assert qb['diagnostics'].get('occupancy_guarded_steps',0)==0
    assert (folder/'policy.py').read_text()==(root/'baseline.py').read_text().replace('EMPTY_CONFIRM_HOURS = 1.0','EMPTY_CONFIRM_HOURS = 0.5')
    trace=json.loads((folder/'trace.json').read_text())
    assert len(trace)==8640 and [r['step'] for r in trace]==list(range(8640))
    row=dict(scenario=name,seconds=qb['seconds'],early_empty_steps=sum(r['early_empty'] for r in trace))
    data={arm:read(p) for arm,p in {
        'a':Path(m['baseline'][name])/'A/reward_components.csv',
        'b':folder/'H-025/reward_components.csv',
        'h021':Path(m['h021'][name])/'H-021/reward_components.csv'}.items()}
    for x,y,z in zip(data['a'],data['b'],data['h021'],strict=True):
        assert x['timestamp']==y['timestamp']==z['timestamp']
        assert x['total_occupancy']==y['total_occupancy']==z['total_occupancy']
        assert all(math.isfinite(float(v)) for k,v in y.items() if k!='timestamp')
    for arm,rs in data.items():
        assert len(rs)==8640
        row['score_'+arm]=-math.fsum(float(r['agent_reward']) for r in rs)/8640
        for key in ('normalized_productivity_regret','normalized_energy_cost','normalized_carbon_emission','electricity_energy_cost','natural_gas_energy_cost'):
            row[key+'_'+arm]=math.fsum(float(r[key]) for r in rs)*(-1 if key=='normalized_productivity_regret' else 1)
    row['improvement_vs_a_pct']=100*(row['score_a']-row['score_b'])/row['score_a']
    row['improvement_vs_h021_pct']=100*(row['score_h021']-row['score_b'])/row['score_h021']
    rows.append(row)
m['comparisons']=rows
m['verification']='3 x 8640, finite rewards, matching scenario/seed/config/simulator, pure one-constant diff, zero fallback errors, 8640 trace rows per case'
(root/'manifest.json').write_text(json.dumps(m,indent=2))
with (root/'comparison-verified.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
summary={arm:math.fsum(r['score_'+arm] for r in rows)/3 for arm in ('a','b','h021')}
summary['improvement_vs_a_pct']=100*(summary['a']-summary['b'])/summary['a']
summary['improvement_vs_h021_pct']=100*(summary['h021']-summary['b'])/summary['h021']
(root/'summary-verified.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
