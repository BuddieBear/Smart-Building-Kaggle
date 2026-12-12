import csv
import json
import math
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
case = sys.argv[1]
folders = [root / (case.replace('/', '-') + suffix) for suffix in ('', '-B')]
audits = [json.loads((folder / 'audit.json').read_text()) for folder in folders]
assert all(a['scenario'] == case and a['seed'] == 42 and a['num_steps'] == 8640 for a in audits)
for key in ('config_sha256', 'notebook_sha256'):
    assert audits[0][key] == audits[1][key]

def read(folder):
    with (folder / 'RecoveryFloor/reward_components.csv').open(newline='') as f:
        return list(csv.DictReader(f))

a, b = map(read, folders)
assert len(a) == len(b) == 8640
assert all((x['timestamp'], x['total_occupancy']) == (y['timestamp'], y['total_occupancy']) for x, y in zip(a, b))

def metrics(rows):
    total = lambda key: math.fsum(float(row[key]) for row in rows)
    return dict(score=-total('agent_reward')/len(rows),
                comfort=-total('normalized_productivity_regret'),
                energy=total('normalized_energy_cost'),
                carbon=total('normalized_carbon_emission'),
                gas=total('natural_gas_energy_cost'),
                electricity=total('electricity_energy_cost'))

ma, mb = metrics(a), metrics(b)
assert all(math.isfinite(v) for v in (*ma.values(), *mb.values()))
result = dict(scenario=case, steps=8640, seed=42, a=ma, b=mb,
              delta_pct=100*(mb['score']/ma['score']-1),
              protected_zone_steps=audits[1]['protected_zone_steps'],
              first_different_reward=next((i+1 for i,(x,y) in enumerate(zip(a,b))
                                          if abs(float(x['agent_reward'])-float(y['agent_reward']))>1e-10),None),
              audits=audits)
(root / (case.replace('/', '-') + '-comparison.json')).write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
