import csv
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
results = []
for case in ('fairbanks1', 'phoenix8'):
    arms = {}
    for arm in ('A', 'B'):
        directory = root / f'{case}-{arm}'
        audit = json.loads((directory / 'audit.json').read_text())
        with (directory / 'RecoveryFloor/reward_components.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == audit['num_steps'] == 8640
        assert math.isfinite(audit['mean_reward'])
        sums = {key: math.fsum(float(row[key]) for row in rows)
                for key in ('agent_reward', 'normalized_productivity_regret',
                            'normalized_energy_cost', 'normalized_carbon_emission',
                            'natural_gas_energy_cost', 'electricity_energy_cost')}
        assert abs(-sums['agent_reward']/8640 + audit['mean_reward']) < 1e-12
        actions = (directory / 'actions.jsonl').read_text().splitlines()
        assert len(actions) == 8640
        arms[arm] = dict(audit=audit, rows=rows, sums=sums, actions=actions)
    a, b = arms['A'], arms['B']
    assert a['audit']['manifest']['config_sha256'] == b['audit']['manifest']['config_sha256']
    assert all(x['timestamp'] == y['timestamp'] and x['total_occupancy'] == y['total_occupancy']
               for x,y in zip(a['rows'], b['rows']))
    first = next((i+1 for i,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x != y), None)
    score_a, score_b = -a['audit']['mean_reward'], -b['audit']['mean_reward']
    results.append(dict(case=case, closing_comfort=dict(score=score_a, **a['sums']),
                        recoveryfloor=dict(score=score_b, **b['sums']),
                        closing_delta_pct=100*(score_a/score_b-1),
                        first_action_difference_step=first,
                        first_reward_timestamp=a['rows'][first-1]['timestamp'] if first else None,
                        wall_seconds={arm:arms[arm]['audit']['wall_seconds'] for arm in ('A','B')}))
(root / 'comparison.json').write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
