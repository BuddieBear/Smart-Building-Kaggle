"""Replay six weather crossovers using the local competition simulator and exported notebooks."""
import argparse
import ast
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parent
EXP = ROOT.parent / '0. Kaggle' / '5. Experiment' / 'dispatch_experiments'
sys.path.insert(0, str(EXP))
import combined_experiments as sim
from cleandrift_a5d_month import ComfortTrace
import yaml

# Selected using geometry, material and weather metadata before scoring.
CASES = {
    'large_1039_denver4': ('random/building_rand_1039/fairbanks_8', 'denver_4'),
    'large_7158_denver6': ('random/building_rand_7158/denver_5', 'denver_6'),
    'large_6776_denver5': ('random/building_rand_6776/phoenix_7', 'denver_5'),
    'cold_train2_fairbanks1': ('building_train_2/fairbanks_2', 'fairbanks_1'),
    'cold_7158_minneapolis2': ('random/building_rand_7158/denver_5', 'minneapolis_2'),
    'cold_1171_fairbanks2': ('random/building_rand_1171/atlanta_2', 'fairbanks_2'),
}
DEVELOPMENT = ('building_train_2/fairbanks_2', 'random/building_rand_7158/denver_5')
NAMES = {'Stable':'StableCoolingEconomizer','Guarded':'GuardedDepartureEconomizer','Super':'V2CD_SuperV3',
         'Balanced':'BalancedDispatchEconomizer', 'NoMix':'BalancedDispatchEconomizer', 'Trim':'DischargeTrimEconomizer'}
def prepare(directory, case):
    source, weather = CASES[case]
    source = sim.RANDOM_DIR / source[7:] if source.startswith('random/') else sim.KIT / 'smart_buildings/training_scenarios' / source
    target = directory / case
    target.mkdir(parents=True, exist_ok=True)
    preset = yaml.safe_load((sim.KIT / 'smart_buildings/weather' / (weather + '.yaml')).read_text())
    gin = (source / 'config.gin').read_text()
    values = dict(start_timestamp=repr(str(preset['start_timestamp'])), convection_coefficient=preset['convection_coefficient'],
                  weather_csv_path=repr('smart_buildings/weather/'+preset['weather_csv']), label=repr(case),metrics_path=repr((target/'metrics').as_posix()))
    for filename in ('floor_plan','zone_map'):
        shutil.copyfile(source / (filename+'.npy'), target / (filename+'.npy'))
        values[filename+'_filepath'] = repr((target / (filename+'.npy')).as_posix())
    for key,val in values.items():
        gin, n = re.subn('^'+key+r'\s*=.*$',lambda _: f'{key} = {val}', gin, flags=re.M)
        assert n==1,(source,key)
    (target / 'config.gin').write_text(gin)
    config = yaml.safe_load((source / 'config.yaml').read_text())
    config['weather'].update({k:v for k,v in preset.items() if k!='name'})
    config['name']=case
    (target / 'config.yaml').write_text(yaml.safe_dump(config))
    return target

class Trace(ComfortTrace):
    def __init__(self, progress):
        self.progress = progress

    def initialize(self,env,policy,steps):
        super().initialize(env,policy,steps)
        self.policy=policy
        # Write cumulative daily score checkpoints without resetting the episode.
        total = 0.0
        count = 0
        original = env.step
        def step(action):
            nonlocal total, count
            result = original(action)
            total += float(result[1])
            count += 1
            if count % 288 == 0:
                record = dict(steps=count, score=abs(total)/count,
                              occupancy_digest=self.digest.hexdigest(), digest_steps=self.n,
                              fallback_actions=policy.stats.get("guarded_steps",0),
                              occupancy_sensor_active=not policy.sense_dead)
                with self.progress.open("a",encoding="utf8") as handle:
                    handle.write(json.dumps(record)+"\n")
            return result
        env.step = step

@contextmanager
def episode_lock(path):
    """Release the kernel file lock automatically if a worker exits mid-episode."""
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            import errno
            handle.seek(0)
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EDEADLK):
                        raise
                    time.sleep(5)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def run(job):
    root, case, alias, steps, out = job
    run_path = out / f"{case.replace('/', '_')}-{alias}-{steps}.json"
    with episode_lock(run_path.with_suffix(".lock")):
        run_episode(root, case, alias, steps, run_path)


def run_episode(root, case, alias, steps, run_path):
    notebook=ROOT/(NAMES[alias]+' - Kaggle submission.ipynb')
    cells=json.loads(notebook.read_text(encoding='utf-8-sig'))['cells']
    entry=next(x for x in ast.parse(''.join(cells[-1]['source'])).body if isinstance(x,ast.ClassDef) and x.name=='SubmissionPolicy').bases[0].id
    assert entry==NAMES[alias]
    scope={}
    for c in cells[2:-1]:
        if c['cell_type']=='code':
            source=''.join(c['source'])
            if alias=='NoMix' and 'class BalancedDispatchEconomizer(' in source:
                # Ablate only the final supply-preserving mixing optimization.
                marker='        if not plan["run"] or prior != self.stats["economizer_steps"]:'
                assert source.count(marker)==1
                source=source.replace(marker, '        return plan\n'+marker)
            exec(compile(source,str(notebook),'exec'),scope)
    digest=hashlib.sha256(notebook.read_bytes()).hexdigest()
    if run_path.exists():
        assert json.loads(run_path.read_text())['notebook_sha256']==digest
        return
    original=sim._scenario_dir
    sim._scenario_dir=lambda label:root/label if label in CASES else original(label)
    try:
        progress = run_path.with_suffix(".days.jsonl")
        progress.write_text("",encoding="utf8")
        tr=Trace(progress)
        t=time.monotonic()
        r=sim.run_case(case,scope[entry],steps,tr)
        assert tr.n==r['steps']==steps and not r['guarded'] and not tr.policy.sense_dead
        r.update(variant=alias,occupancy_digest=tr.digest.hexdigest(),notebook_sha256=digest,worst=tr.worst,
                 diagnostics=tr.policy.stats,seconds=time.monotonic()-t)
        tmp = run_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(r,indent=2,allow_nan=False,default=lambda x:x.item()))
        tmp.replace(run_path)
        print(case,alias,steps,r['score'],flush=True)
    finally:
        sim._scenario_dir=original

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',nargs='+',choices=NAMES,default=["Balanced","Stable","Guarded","Super","Trim"])
    ap.add_argument('--cases',nargs='+',choices=[*CASES,*DEVELOPMENT],default=list(CASES))
    ap.add_argument('--steps',type=int,default=8640)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='hvac-cross-') as tmp:
        root=Path(tmp)
        for case in args.cases:
            if case in CASES:prepare(root,case)
        with ProcessPoolExecutor(args.workers) as pool:
            fs=[pool.submit(run,(root,c,m,args.steps,out)) for c in args.cases for m in args.models]
            for f in as_completed(fs):f.result()

