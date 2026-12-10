"""H-025: approved three-cold-case test; only EMPTY_CONFIRM_HOURS changes."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

REPO = Path(__file__).resolve().parents[1]
SIM = REPO.parents[1] / 'work/starter-kit'
SCENARIOS = ('building_train_1/fairbanks_1', 'building_train_2/fairbanks_2', 'building_train_8/fairbanks_8')
HASH = '43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b'
COMMIT = '1fb75606d12e016463fbc63de704967c5b2bf9d5'

def read(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')

def worker(root, name, arm, steps):
    os.chdir(SIM)
    sys.path[:0] = [str(SIM), str(SIM/'.venv/Lib/site-packages')]
    import numpy as np
    from smart_buildings import evaluate as ev
    folder = root/(('validation-' if arm == 'A' else '') + name.replace('/', '-'))
    folder.mkdir()
    source = (root/('baseline.py' if arm == 'A' else 'policy.py')).read_text(encoding='utf-8')
    scope = {'__name__': 'empty30_policy'}
    exec(compile(source, str(folder/'policy.py'), 'exec'), scope)
    (folder/'policy.py').write_text(source, encoding='utf-8')
    random.seed(42)
    np.random.seed(42)
    config = SIM/'smart_buildings/training_scenarios'/name/'config.gin'
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, config.parent)
    policy = ev.initialize_policy(scope['HeatBalanceDispatchPolicy'], meta, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    trace = []
    original = policy._targets
    def targets(obs, estimate, hour, day):
        result = original(obs, estimate, hour, day)
        count = float(obs[policy.count_col]) if policy.count_col is not None else None
        elapsed = (hour-policy.day_start) % 24.0
        trace.append(dict(step=policy.k, timestamp=env.current_simulation_timestamp.isoformat(),
                          count=count, hour=hour, scheduled=bool(result[2]), engaged=bool(result[3]),
                          early_empty=bool(result[2] and count == 0 and .5 <= elapsed < 1)))
        return result
    policy._targets = targets
    started = time.perf_counter()
    result = ev.run_policy(env, tracker, policy, steps)
    seconds = time.perf_counter()-started
    assert result['num_steps'] == steps and np.isfinite(tracker.rewards).all()
    ev.save_data(tracker, folder, arm)
    dump(folder/'trace.json', trace)
    result.update(seed=42, scenario=name, simulator_commit=COMMIT, config_sha256=sha(config),
                  source_sha256=HASH, variant_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  seconds=seconds, python=sys.version, diagnostics=policy.experiment_diagnostics())
    dump(folder/'audit.json', result)
    print(json.dumps(result), flush=True)

def main():
    am = json.loads((REPO/'results/nmindui-full30-6ef9f365/manifest.json').read_text())
    bm = json.loads((REPO/'results/H-021-final20-revised/manifest.json').read_text())
    commit = subprocess.check_output(['git','-c',f'safe.directory={SIM.as_posix()}','rev-parse','HEAD'],cwd=SIM,text=True).strip()
    assert commit == COMMIT
    source = (Path(am['records'][SCENARIOS[0]]['folder'])/'policy.py').read_text(encoding='utf-8')
    assert hashlib.sha256(source.encode()).hexdigest() == HASH
    needle = 'EMPTY_CONFIRM_HOURS = 1.0'
    assert source.count(needle) == 1
    variant = source.replace(needle, 'EMPTY_CONFIRM_HOURS = 0.5')
    root = REPO/'results'/('H-025-empty30-'+uuid.uuid4().hex[:8])
    root.mkdir()
    (root/'baseline.py').write_text(source, encoding='utf-8')
    (root/'policy.py').write_text(variant, encoding='utf-8')
    manifest = dict(status='validating', hypothesis='H-025', base='nmindui original, not H-021',
                    change='EMPTY_CONFIRM_HOURS 1.0 -> 0.5 only', seed=42, steps=8640,
                    simulator_commit=commit, scenarios=SCENARIOS, native_threads=1, max_parallel=3,
                    python=sys.executable, baseline={}, h021={}, jobs={})
    for name in SCENARIOS:
        folder = Path(am['records'][name]['folder'])
        audit = json.loads((folder/'audit.json').read_text())
        config = SIM/'smart_buildings/training_scenarios'/name/'config.gin'
        assert audit['source_sha256'] == audit['variant_sha256'] == HASH
        assert audit['num_steps'] == 8640 and audit['seed'] == 42 and audit['config_sha256'] == sha(config)
        assert len(read(folder/'A/reward_components.csv')) == 8640
        manifest['baseline'][name] = str(folder)
        manifest['h021'][name] = bm['sources'][name]
    dump(root/'manifest.json', manifest)
    env = dict(os.environ, PYTHONPATH=f'{SIM};{SIM/".venv/Lib/site-packages"}', PYTHONHASHSEED='42', MPLBACKEND='Agg', PYTHONIOENCODING='utf-8')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key]='1'
    def launch(name, arm, steps):
        slug=('validation-' if arm == 'A' else '')+name.replace('/','-')
        command=[sys.executable,str(Path(__file__).resolve()),'worker',str(root),name,arm,str(steps)]
        dump(root/(slug+'-command.json'),command)
        start=time.perf_counter()
        with (root/(slug+'-stdout.log')).open('w',encoding='utf-8') as out, (root/(slug+'-stderr.log')).open('w',encoding='utf-8') as err:
            result=subprocess.run(command,cwd=SIM,env=env,stdout=out,stderr=err)
        print(f'{slug}: exit {result.returncode}, {time.perf_counter()-start:.2f}s',flush=True)
        if result.returncode: raise RuntimeError(f'Failed {slug}: see stderr')
        return root/slug
    print(root,flush=True)
    validation=launch(SCENARIOS[0],'A',1440)
    old=read(Path(manifest['baseline'][SCENARIOS[0]])/'A/reward_components.csv')[:1440]
    new=read(validation/'A/reward_components.csv')
    assert len(new)==len(old)==1440
    for x,y in zip(old,new):
        assert x['timestamp']==y['timestamp']
        for k in x:
            if k!='timestamp': assert math.isclose(float(x[k]),float(y[k]),rel_tol=1e-10,abs_tol=1e-10),(k,x,y)
    manifest['runtime_validation']='A 1440 reward components match old full-log prefix within 1e-10'
    manifest['status']='running 3 B'
    dump(root/'manifest.json',manifest)
    print(manifest['runtime_validation'],flush=True)
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        folders=list(pool.map(lambda name:launch(name,'H-025',8640),SCENARIOS))
    comparisons=[]
    for name,folder in zip(SCENARIOS,folders):
        audit=json.loads((folder/'audit.json').read_text())
        assert audit['diagnostics'].get('occupancy_guarded_steps',0)==0
        trace=json.loads((folder/'trace.json').read_text())
        assert len(trace)==8640 and [r['step'] for r in trace]==list(range(8640))
        b=read(folder/'H-025/reward_components.csv')
        a=read(Path(manifest['baseline'][name])/'A/reward_components.csv')
        h=read(Path(manifest['h021'][name])/'H-021/reward_components.csv')
        assert len(a)==len(b)==len(h)==8640
        for x,y,z in zip(a,b,h):
            assert x['timestamp']==y['timestamp']==z['timestamp']
            assert x['total_occupancy']==y['total_occupancy']==z['total_occupancy']
            assert all(math.isfinite(float(v)) for k,v in y.items() if k!='timestamp')
        row=dict(scenario=name)
        for arm,data in [('a',a),('b',b),('h021',h)]:
            row['score_'+arm]=-math.fsum(float(r['agent_reward']) for r in data)/8640
            for key in ('normalized_productivity_regret','normalized_energy_cost','normalized_carbon_emission','electricity_energy_cost','natural_gas_energy_cost'):
                row[key+'_'+arm]=math.fsum(float(r[key]) for r in data)*(-1 if key=='normalized_productivity_regret' else 1)
        row['improvement_vs_a_pct']=100*(row['score_a']-row['score_b'])/row['score_a']
        row['improvement_vs_h021_pct']=100*(row['score_h021']-row['score_b'])/row['score_h021']
        comparisons.append(row)
        manifest['jobs'][name]=str(folder)
    with (root/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,comparisons[0]);w.writeheader();w.writerows(comparisons)
    manifest.update(status='complete',seconds_three_b=time.perf_counter()-started,comparisons=comparisons)
    dump(root/'manifest.json',manifest)
    print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        worker(Path(sys.argv[2]),sys.argv[3],sys.argv[4],int(sys.argv[5]))
    else:
        main()
