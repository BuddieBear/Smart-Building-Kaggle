"""Compare deployable observation guard with frozen CleanDrift A and oracle diagnostic."""
import csv,hashlib,json,math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
R=ROOT.parent
BASE=R/'v2safe-full20-20261207-valid'
CASES=['building_train_8/phoenix_4','building_train_2/fairbanks_2']
SOURCE=(ROOT/'policy.py').read_text(encoding='utf-8')
SOURCE_HASH=hashlib.sha256(SOURCE.encode()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def metrics(x):
    t=lambda k:math.fsum(float(z[k]) for z in x)
    return {'score':-t('agent_reward')/len(x),'comfort':-t('normalized_productivity_regret'),
            'energy':t('normalized_energy_cost'),'carbon':t('normalized_carbon_emission'),
            'electricity':t('electricity_energy_cost'),'gas':t('natural_gas_energy_cost')}
out=[]
for sc in CASES:
    key=sc.replace('/','-')
    ap=BASE/key/'V2Safe/reward_components.csv'
    bp=ROOT/'full'/key/'ObservationGuard/reward_components.csv'
    a,b=rows(ap),rows(bp)
    assert len(a)==len(b)==8640
    assert all(x['timestamp']==y['timestamp'] and float(x['total_occupancy'])==float(y['total_occupancy']) for x,y in zip(a,b))
    audit=json.loads((ROOT/'full'/key/'audit.json').read_text(encoding='utf-8'))
    assert audit['num_steps']==8640 and audit['scenario']==sc and audit['seed']==42
    assert audit['policy_sha256']==SOURCE_HASH
    assert audit['simulator_commit']=='1fb75606d12e016463fbc63de704967c5b2bf9d5'
    assert audit['diagnostics'].get('occupancy_guarded_steps',0)==0
    with (ROOT/'full'/key/'actions.jsonl').open(encoding='utf-8') as f: actions=[json.loads(line) for line in f]
    assert len(actions)==8640 and [z['step'] for z in actions]==list(range(8640))
    first_reject=next((i for i,z in enumerate(actions) if z['partial_release_rejected']>0),None)
    first_reward=next((i for i,(x,y) in enumerate(zip(a,b)) if abs(float(x['agent_reward'])-float(y['agent_reward']))>1e-10),None)
    if first_reject is not None and first_reward is not None:
        assert first_reward>=first_reject
    aa,bb=metrics(a),metrics(b)
    op=(R/'X-18-two-cases'/key/'V2Safe/reward_components.csv')
    if not op.exists():op=R/'X-18-expanded16'/key/'V2Safe/reward_components.csv'
    oracle=metrics(rows(op)) if op.exists() else None
    out.append({'scenario':sc,'steps':8640,'a':aa,'b_observation_guard':bb,'oracle_diagnostic':oracle,
                'delta_score':bb['score']-aa['score'],
                'delta_score_pct_a':100*(bb['score']-aa['score'])/aa['score'],
                'first_rejected_partial_step':first_reject+1 if first_reject is not None else None,
                'first_reward_divergence_step':first_reward+1 if first_reward is not None else None,
                'rejected_partial_events':audit['diagnostics']['partial_release_rejected'],
                'rejected_people':audit['diagnostics']['partial_people_rejected'],
                'b_policy_sha256':SOURCE_HASH,'a_log':str(ap),'b_log':str(bp)})
(ROOT/'comparison.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(out,indent=2,ensure_ascii=False))
