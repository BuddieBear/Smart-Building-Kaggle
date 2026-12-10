import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
sim = root.parents[3] / 'work/starter-kit'
case = 'building_train_8/minneapolis_2'
config = root.parent / 'recoveryfloor-minneapolis-fixtures' / case / 'config.gin'
notebook = Path(r'C:\Users\dat\Downloads\cd-recoveryfloor.ipynb')
source = notebook.read_bytes()
digest = lambda value: hashlib.sha256(value).hexdigest()
assert digest(source) == '8c499c93da3dd3bb9a79f1cdde231a008ccff72f1ad25ed31bd5007196da439a'
code_a = '\n\n'.join(''.join(c['source']) for c in json.loads(source)['cells'][2:6])
original_coast = 'return low, high, now, False'
assert code_a.count(original_coast) == 1
code_b = code_a
code_a = code_a.replace(original_coast, '''low = np.minimum(low, self.comfort[0])
            high = np.maximum(high, self.comfort[1])
            return low, high, now, engaged''')
commit = subprocess.check_output(['git','-c',f'safe.directory={sim.as_posix()}','-C',str(sim),'rev-parse','HEAD'],text=True).strip()
assert commit == '1fb75606d12e016463fbc63de704967c5b2bf9d5'
manifest = dict(scenario=case, seed=42, steps=8640, simulator=commit,
                notebook_sha256=digest(source), config_sha256=digest(config.read_bytes()),
                policy_sha256={k:digest(c.encode()) for k,c in [('A',code_a),('B',code_b)]},
                config=str(config), outputs={k:str(root/k) for k in ('A','B')})
arm = sys.argv[1]
if arm == 'manifest':
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))
    sys.exit()
assert arm in ('A','B')
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
sys.path[:0]=[str(sim),str(sim/'.venv/Lib/site-packages')]
os.chdir(sim)
import numpy as np
from smart_buildings import evaluate as ev

code = code_a if arm=='A' else code_b
instrumented = code
scope = {'__name__':'recoveryfloor'}
exec(compile(instrumented,'recoveryfloor','exec'),scope)
random.seed(42)
np.random.seed(42)
env=ev.load_hybrid_environment(config)
env.metrics_path=None
env._occupancy_normalization_constant=125.
meta=ev.create_building_meta_data(env,config.parent)
policy=ev.initialize_policy(scope['CleanDriftRecoveryFloor'],meta,env.action_spec())
tracker=ev.SimulationTracker(env,vmin=280,vmax=310,capture_snapshots=False)
out=root/arm
out.mkdir()
original=policy.get_action
start=time.perf_counter()
with (out/'actions.jsonl').open('x',encoding='utf-8') as trace:
    def get_action(obs):
        action=original(obs)
        trace.write(json.dumps({key:np.asarray(value).tolist() for key,value in action.items()})+'\n')
        return action
    policy.get_action=get_action
    result=ev.run_policy(env,tracker,policy,8640)
assert result['num_steps']==8640 and np.isfinite(tracker.rewards).all()
ev.save_data(tracker,out,'RecoveryFloor')
result.update(manifest=manifest, arm=arm, gain_sensor_calls=0,
              departure_stats=policy.stats,wall_seconds=time.perf_counter()-start)
(out/'audit.json').write_text(json.dumps(result,indent=2,default=float))
print(json.dumps(result,default=float),flush=True)



