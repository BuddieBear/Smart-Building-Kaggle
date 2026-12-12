"""Chạy 1 policy trên nhiều kịch bản song song, lưu phạt theo từng bước (không vẽ chart)."""
import sys, json, time, importlib, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd

KIT = Path('/home/user/sb/starter-kit')
sys.path.insert(0, str(KIT)); sys.path.insert(0, '/home/user/sb/nmwork')

def run_one(args):
    policy_spec, scen, steps, outdir = args
    import os; os.chdir(KIT)
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
    mod, cls = policy_spec.split(':')
    Policy = getattr(importlib.import_module(mod), cls)
    d = KIT / 'smart_buildings/training_scenarios' / scen
    env = ev.load_hybrid_environment(d / 'config.gin')
    tr = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None; env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, d)
    pol = ev.initialize_policy(Policy, meta, env.action_spec())
    t0 = time.time()
    s = ev.run_policy(env, tr, pol, steps)
    df = pd.DataFrame({'ts': [x.isoformat() for x in tr.timestamps], 'reward': tr.rewards, 'occ': tr.occupancy})
    if tr.reward_components:
        rc = pd.DataFrame(tr.reward_components); df = pd.concat([df, rc.reset_index(drop=True)], axis=1)
    out = Path(outdir) / scen.replace('/', '__'); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(out) + '.csv', index=False)
    res = dict(out=Path(outdir).name, scen=scen, steps=s['num_steps'], mean_reward=s['mean_reward'], sec=time.time()-t0)
    print(json.dumps(res), flush=True)
    return res

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', required=True)        # vd: arsen_policy:SubmissionPolicy
    ap.add_argument('--scens', nargs='+', required=True)
    ap.add_argument('--steps', type=int, default=8640)
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=2)
    a = ap.parse_args(); a.out = str(Path(a.out).resolve()); Path(a.out).mkdir(parents=True, exist_ok=True)
    with Pool(a.procs) as p:
        res = p.map(run_one, [(a.policy, s, a.steps, a.out) for s in a.scens], chunksize=1)
    score = -np.mean([r['mean_reward'] for r in res])
    json.dump(dict(policy=a.policy, steps=a.steps, score=score, per=res), open(Path(a.out)/'summary.json','w'), indent=1)
    print('SCORE (thấp hơn = tốt hơn):', round(score, 6))
