"""Frozen notebook baseline scan with streaming diagnostic records."""
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO = Path(__file__).resolve().parents[2]
SIM = REPO.parents[1] / 'work/starter-kit'

def worker(root, name):
    import numpy as np
    from smart_buildings import evaluate as ev
    root = Path(root)
    folder = root / name.replace('/', '-')
    folder.mkdir()
    source = (root/'policy.py').read_text(encoding='utf8')
    scope = {'__name__': 'frozen_v2safe'}
    exec(compile(source, str(root/'policy.py'), 'exec'), scope)
    random.seed(42)
    np.random.seed(42)
    config = SIM/'smart_buildings/training_scenarios'/name/'config.gin'
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, config.parent)
    policy = ev.initialize_policy(scope['V2Safe_CleanDrift'], meta, env.action_spec())
    hvac = env.building.simulator.hvac
    rooms = []
    for zone in policy.zones:
        matches = list(hvac.get_zones_for_vav(zone))
        assert len(matches) == 1
        rooms.append(matches[0])
    oracle = None
    reward_original = env.get_reward_info_and_response
    def capture_reward():
        nonlocal oracle
        info, reward = reward_original()
        oracle = [float(info.zone_reward_infos[room].average_occupancy) for room in rooms]
        return info, reward
    env.get_reward_info_and_response = capture_reward
    targets_original = policy._targets
    blocked = []
    def targets(obs, estimate, hour, day):
        blocked.clear()
        if oracle is None:
            return targets_original(obs, estimate, hour, day)
        original_released = policy.released
        conflict = original_released & (np.asarray(oracle) > 0)
        if not np.any(conflict):
            return targets_original(obs, estimate, hour, day)
        policy.released = original_released & ~conflict
        try:
            low, high, now, engaged = targets_original(obs, estimate, hour, day)
            if now and engaged and policy.OCC_ENABLED and policy.leaving and not policy.day_off and not policy.sense_dead:
                blocked.extend(np.flatnonzero(conflict).tolist())
            return low, high, now, engaged
        finally:
            policy.released = original_released
    policy._targets = targets
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    (folder/'metadata.json').write_text(json.dumps({'zones':policy.zones,'ahus':policy.ahus,'members':[x.tolist() for x in policy.members]},indent=2))
    log = (folder/'actions.jsonl').open('w')
    original = tracker.step
    def traced(action):
        debug = getattr(policy, 'debug', None)
        record = dict(step=len(tracker.rewards), timestamp=str(env.current_simulation_timestamp),
                      continuous=np.asarray(action['continuous_action']).tolist(),discrete=np.asarray(action['discrete_action']).tolist(),
                      debug=[np.asarray(x).tolist() for x in debug] if debug is not None else None)
        record["blocked_zones"] = blocked.copy()
        outcome = original(action)
        record["zone_occupancy"] = oracle
        log.write(json.dumps(record)+'\n')
        if len(tracker.rewards)%288==0:
            log.flush()
            (folder/'progress.json').write_text(json.dumps({'steps':len(tracker.rewards)}))
        return outcome
    tracker.step = traced
    start=time.perf_counter()
    result=ev.run_policy(env,tracker,policy,8640)
    log.close()
    assert result['num_steps']==8640 and np.isfinite(tracker.rewards).all()
    ev.save_data(tracker,folder,'V2Safe')
    result.update(seconds=time.perf_counter()-start,scenario=name,seed=42,policy_sha256=hashlib.sha256(source.encode()).hexdigest(),config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),diagnostics=policy.experiment_diagnostics())
    (folder/'audit.json').write_text(json.dumps(result,indent=2))

def main():
    root=Path(sys.argv[1])
    manifest=json.loads((root/'manifest.json').read_text())
    env=dict(os.environ,PYTHONPATH=str(SIM)+';'+str(SIM/'.venv/Lib/site-packages'),PYTHONHASHSEED='42',MPLBACKEND='Agg')
    env.update({k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']})
    def launch(name):
        with (root/(name.replace('/','-')+'.log')).open('w') as f:
            code=subprocess.call([sys.executable,__file__,'worker',str(root),name],cwd=SIM,env=env,stdout=f,stderr=subprocess.STDOUT)
        print(name,code,flush=True)
        return name,code
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(launch,manifest['scenarios']))
    (root/'finished.json').write_text(json.dumps({'seconds':time.perf_counter()-start,'results':results}))

if __name__=='__main__':
    if sys.argv[1]=='worker':worker(sys.argv[2],sys.argv[3])
    else:main()
