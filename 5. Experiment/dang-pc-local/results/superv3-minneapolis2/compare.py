import csv
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
baseline = root.parent / root.name.replace('superv3-', 'recoveryfloor-closing-') / 'B'
folders = {'A': baseline, 'B': root/'B'}
audits = [json.loads((folders[arm]/'audit.json').read_text()) for arm in ('A','B')]
assert all(a['arm']=='B' for a in audits)
ma, mb = [a['manifest'] for a in audits]
assert all(ma[key] == mb[key] for key in ('scenario','seed','steps','simulator','config_sha256'))
assert ma['policy_sha256']['B'] == mb['policy_sha256']['A']
assert all(a['num_steps']==8640 for a in audits)

def read(arm):
    with (folders[arm]/'RecoveryFloor/reward_components.csv').open(newline='') as f:
        return list(csv.DictReader(f))

a,b = map(read, ('A','B'))
assert len(a)==len(b)==8640
assert all((x['timestamp'],x['total_occupancy'])==(y['timestamp'],y['total_occupancy']) for x,y in zip(a,b))

def metrics(rows):
    total = lambda key: math.fsum(float(row[key]) for row in rows)
    return dict(score=-total('agent_reward')/len(rows), comfort=-total('normalized_productivity_regret'),
                energy=total('normalized_energy_cost'),carbon=total('normalized_carbon_emission'),
                gas=total('natural_gas_energy_cost'),electricity=total('electricity_energy_cost'))

actions = [(folders[arm]/'actions.jsonl').read_text().splitlines() for arm in ('A','B')]
assert all(len(lines)==8640 for lines in actions)
first_action = next((i+1 for i,(x,y) in enumerate(zip(*actions)) if x!=y),None)
ma,mb = metrics(a),metrics(b)
assert all(math.isfinite(v) for v in (*ma.values(),*mb.values()))
assert all(abs(m['score']+audit['mean_reward'])<1e-12 for m,audit in zip((ma,mb),audits))
result = dict(a=ma,b=mb,delta_pct=100*(mb['score']/ma['score']-1),
              first_action_difference_step=first_action,
              first_action_reward_timestamp=a[first_action-1]['timestamp'] if first_action else None,
              audits=audits)
(root/'comparison.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))


