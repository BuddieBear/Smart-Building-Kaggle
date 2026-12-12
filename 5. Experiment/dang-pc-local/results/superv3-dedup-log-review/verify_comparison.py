from datetime import datetime, timedelta
import collections,csv,json,math,pathlib
root=pathlib.Path(__file__).resolve().parents[1]
panel=json.loads((root/'log-review-20261208/superv3-provenance.json').read_text(encoding='utf-8-sig'))
rows=[(x['scenario'],x['a_score'],x['b_score']) for x in panel]
def pct(a,b): return 100*(b/a-1)
def report(group):
    a,b=map(sum,zip(*[(a,b) for _,a,b in group]))
    return len(group),a/len(group),b/len(group),pct(a,b),sum(b<a for _,a,b in group)
def read(path):
    with path.open(newline='') as file: return list(csv.DictReader(file))
# Hash the exact source cells loaded by the archived runner.
import hashlib
original = json.loads((pathlib.Path(r'C:/Users/dat')/'Downloads'/'cd-recoveryfloor.ipynb').read_bytes())
source = '\n\n'.join(''.join(c['source']) for c in original['cells'][2:6])
original_hash = hashlib.sha256(source.encode()).hexdigest()
assert original_hash == '5ff9b451b3d86f8af70c95c3c0143092c098452a28db89d38ab90a77671d049f'
for n in (2,3):
    old=root/f'recoveryfloor-closing-minneapolis{n}'
    new=root/f'superv3-minneapolis{n}'
    a=json.loads((old/'comparison.json').read_text())['audits'][1]
    b=json.loads((new/'comparison.json').read_text())['audits'][1]
    fields='scenario seed steps simulator config_sha256'.split()
    assert all(a['manifest'][k]==b['manifest'][k] for k in fields)
    assert a['arm']=='B' and a['manifest']['policy_sha256']['B']==original_hash
    assert b['manifest']['policy_sha256']['B']=='1280cd1a8ff73f223605add25968b3d0bd234bd1db925d7a26855614c74e44bc'
    assert a['num_steps']==b['num_steps']==8640
    c=old/'B'/'RecoveryFloor'
    d=new/'B'/'RecoveryFloor'
    items=[read(folder/name) for folder in (c,d) for name in ('reward_components.csv','ahu_log.csv')]
    assert all(len(m)==8640 for m in items)
    bands=collections.defaultdict(list)
    for x,u,y,v in zip(*items):
        assert len({datetime.fromisoformat(r['timestamp']) for r in (x,u,y,v)})==1, [r['timestamp'] for r in (x,u,y,v)]
        assert x['total_occupancy']==y['total_occupancy']
        assert abs(float(u['outside_air'])-float(v['outside_air']))<1e-9
        for row in (x,y):
            calculated=.6*float(row['normalized_productivity_regret'])-.2*float(row['normalized_energy_cost'])-.2*float(row['normalized_carbon_emission'])
            assert math.isfinite(calculated) and abs(calculated-float(row['agent_reward']))<1e-7
        temp=float(u['outside_air'])-273.15
        tag=(float(x['total_occupancy'])>0,'cold' if temp<0 else 'warm' if temp>=22 else 'mild')
        bands[tag].append((-float(x['agent_reward']),-float(y['agent_reward'])))
    for tag,vals in sorted(bands.items()):
        print('trace',n,tag,len(vals),*[round(sum(q),8) for q in zip(*vals)])
    assert all(abs(math.fsum(-float(r['agent_reward']) for r in steps)+rec['total_reward'])<1e-6 for steps,rec in ((items[0],a),(items[2],b)))
    rows.append((a['manifest']['scenario'],-a['mean_reward'],-b['mean_reward']))
groups=collections.defaultdict(list)
for row in rows:
    groups[row[0].split('/')[-1].rsplit('_',1)[0]].append(row)
for key,g in sorted(groups.items()): print(key,report(g))
print('all',report(rows),'region weighted',pct(sum(report(g)[1] for g in groups.values()),sum(report(g)[2] for g in groups.values())))
best=min(rows,key=lambda row:row[2]-row[1])
print('dropped',best,report([r for r in rows if r!=best]))
