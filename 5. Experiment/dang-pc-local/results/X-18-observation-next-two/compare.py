"""Paired comparison of the two further extreme cases, without using oracle data in B."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent
BASE = RESULTS / 'v2safe-full20-20261207-valid'
ORACLE = RESULTS / 'X-18-expanded16'
CASES = ['building_train_1/fairbanks_1', 'building_train_2/phoenix_6']
POLICY_SHA = hashlib.sha256((ROOT / 'policy.py').read_text(encoding='utf-8').encode()).hexdigest()
BASE_MANIFEST = json.loads((BASE / 'manifest.json').read_text(encoding='utf-8'))
assert BASE_MANIFEST['seed'] == 42 and BASE_MANIFEST['steps'] == 8640
assert BASE_MANIFEST['simulator_commit'] == '1fb75606d12e016463fbc63de704967c5b2bf9d5'
assert BASE_MANIFEST['policy_sha256'] == '8b0c51e43bedaf03bf89f3f9282b8468f0841ab4ad46ca74e25e585dea8ec39e'

def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def totals(rows):
    summed = lambda key: math.fsum(float(row[key]) for row in rows)
    return {
        'score': -summed('agent_reward') / len(rows),
        'comfort': -summed('normalized_productivity_regret'),
        'energy': summed('normalized_energy_cost'),
        'carbon': summed('normalized_carbon_emission'),
        'electricity': summed('electricity_energy_cost'),
        'gas': summed('natural_gas_energy_cost'),
    }

comparison = []
for scenario in CASES:
    key = scenario.replace('/', '-')
    a_dir = BASE / key
    b_dir = ROOT / 'full' / key
    a_audit = json.loads((a_dir / 'audit.json').read_text(encoding='utf-8'))
    b_audit = json.loads((b_dir / 'audit.json').read_text(encoding='utf-8'))
    assert a_audit['num_steps'] == b_audit['num_steps'] == 8640
    assert a_audit['seed'] == 42 and a_audit['scenario'] == scenario
    assert a_audit['policy_sha256'] == BASE_MANIFEST['policy_sha256']
    assert a_audit['config_sha256'] == b_audit['config_sha256']
    assert b_audit['seed'] == 42 and b_audit['scenario'] == scenario
    assert b_audit['simulator_commit'] == '1fb75606d12e016463fbc63de704967c5b2bf9d5'
    assert b_audit['policy_sha256'] == POLICY_SHA
    assert b_audit['diagnostics'].get('occupancy_guarded_steps', 0) == 0
    a = read_csv(a_dir / 'V2Safe' / 'reward_components.csv')
    b = read_csv(b_dir / 'ObservationGuard' / 'reward_components.csv')
    assert len(a) == len(b) == 8640
    assert all(x['timestamp'] == y['timestamp'] and float(x['total_occupancy']) == float(y['total_occupancy']) for x, y in zip(a, b))
    assert all(math.isfinite(float(row['agent_reward'])) for row in a + b)
    with (b_dir / 'actions.jsonl').open(encoding='utf-8') as f:
        actions = [json.loads(line) for line in f]
    assert len(actions) == 8640 and [z['step'] for z in actions] == list(range(8640))
    at, bt = totals(a), totals(b)
    a6480, b6480 = totals(a[:6480]), totals(b[:6480])
    oracle_file = ORACLE / key / 'V2Safe' / 'reward_components.csv'
    if not oracle_file.exists():
        oracle_file = RESULTS / 'X-18-two-cases' / key / 'V2Safe' / 'reward_components.csv'
    oracle = totals(read_csv(oracle_file)) if oracle_file.exists() else None
    comparison.append({
        'scenario': scenario, 'steps': 8640, 'baseline': at,
        'observation_guard': bt, 'oracle_diagnostic': oracle,
        'delta_score': bt['score'] - at['score'],
        'delta_score_pct': 100 * (bt['score'] - at['score']) / at['score'],
        'score_6480_a': a6480['score'],
        'score_6480_b': b6480['score'],
        'delta_6480_pct': 100 * (b6480['score'] - a6480['score']) / a6480['score'],
        'first_rejected_step': next((z['step'] + 1 for z in actions if z['partial_release_rejected']), None),
        'rejected_events': b_audit['diagnostics']['partial_release_rejected'],
        'policy_sha256': POLICY_SHA,
        'a_log': str(a_dir / 'V2Safe' / 'reward_components.csv'),
        'b_log': str(b_dir / 'ObservationGuard' / 'reward_components.csv'),
    })

(ROOT / 'comparison.json').write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(comparison, indent=2, ensure_ascii=False))
