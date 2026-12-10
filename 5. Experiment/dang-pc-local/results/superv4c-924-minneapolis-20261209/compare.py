import csv
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
rows_out = []
for case in ('minneapolis2', 'minneapolis3'):
    arms = {}
    for arm in ('A', 'B'):
        base = root / 'runs' / case / arm
        audit = json.loads((base/'audit.json').read_text())
        with (base/'Replay/reward_components.csv').open(newline='') as stream:
            rewards = list(csv.DictReader(stream))
        actions = (base/'actions.jsonl').read_text().splitlines()
        assert len(rewards) == len(actions) == audit['num_steps'] == 8640
        assert math.isfinite(audit['mean_reward'])
        score = -math.fsum(float(row['agent_reward']) for row in rewards)/8640
        assert abs(score+audit['mean_reward']) < 1e-12
        components = {key:math.fsum(float(row[key]) for row in rewards)
                      for key in ('normalized_productivity_regret','normalized_energy_cost',
                                  'normalized_carbon_emission','natural_gas_energy_cost',
                                  'electricity_energy_cost')}
        arms[arm] = dict(audit=audit,rewards=rewards,actions=actions,
                         score=score,components=components)
    a,b = arms['A'],arms['B']
    ma,mb = a['audit']['manifest'],b['audit']['manifest']
    assert ma['case']==mb['case'] and ma['original_config_sha256']==mb['original_config_sha256']
    assert ma['simulator']==mb['simulator'] and ma['seed']==mb['seed'] and ma['steps']==mb['steps']
    assert all((x['timestamp'],x['total_occupancy'])==(y['timestamp'],y['total_occupancy'])
               for x,y in zip(a['rewards'],b['rewards']))
    first = next((i+1 for i,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x != y),None)
    rows_out.append(dict(case=ma['case'],score_A=a['score'],score_B=b['score'],
                         delta_pct=100*(b['score']/a['score']-1),
                         first_action_difference_step=first,
                         first_reward_timestamp=a['rewards'][first-1]['timestamp'] if first else None,
                         components_A=a['components'],components_B=b['components'],
                         wall_seconds_A=a['audit']['wall_seconds'],wall_seconds_B=b['audit']['wall_seconds']))
mean_a=math.fsum(r['score_A'] for r in rows_out)/len(rows_out)
mean_b=math.fsum(r['score_B'] for r in rows_out)/len(rows_out)
result=dict(cases=rows_out,mean_score_A=mean_a,mean_score_B=mean_b,
            mean_delta_pct=100*(mean_b/mean_a-1))
(root/'comparison.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))

