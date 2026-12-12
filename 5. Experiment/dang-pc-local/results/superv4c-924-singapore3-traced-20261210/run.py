"""Exact submitted SuperV3/SuperV4c_C7 policies on two fixed cross-pair scenarios."""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(r'C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work')
KIT = WORK / 'starter-kit'
TEAM = Path(r'D:\chatbot\Smart-Building-Kaggle')
ZIP = Path(r'C:\Users\dat\Downloads\local-test-288.zip')
CASES = {'singapore5': 'building_train_7/singapore_5', 'singapore7': 'building_train_7/singapore_7', 'singapore3': 'building_train_7/singapore_3','singapore2': 'building_train_7/singapore_2',
         'phoenix5': 'building_train_4/phoenix_5',
         'minneapolis2': 'building_train_8/minneapolis_2',
         'minneapolis3': 'building_train_8/minneapolis_3'}
POLICIES = {'A': ('V2CD_SuperV3', '5558b56c3e379e841bae399b515b0929d81c3896e0dcb8cb8d650b71eba6979d'),
            'B': ('V2CD_SuperV4c_C7', 'fd0cf8580527ec115d71314401ad24ed7f1024627b09d145b0bffe3f1e07d064')}
SIM_COMMIT = '1fb75606d12e016463fbc63de704967c5b2bf9d5'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def prepare_data(case, arm, root):
    dest = root / 'scenarios' / case / arm
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as archive:
        for name in ('config.gin', 'floor_plan.npy', 'zone_map.npy'):
            member = f'local-test-288/{case}/{name}'
            (dest / name).write_bytes(archive.read(member))
    path = dest / 'config.gin'
    config = path.read_text()
    (dest/'metrics').mkdir(exist_ok=True)
    for label, name in [('floor_plan_filepath', 'floor_plan.npy'),
                        ('zone_map_filepath', 'zone_map.npy'),
                        ('metrics_path', 'metrics')]:
        config, count = re.subn(r'(?m)^' + label + r'\s*=.*$',
                                f'{label} = "{(dest/name).as_posix()}"', config)
        assert count == 1, (case, label, count)
    path.write_text(config)
    return path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=CASES)
    parser.add_argument('arm', choices=POLICIES)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=8640)
    args = parser.parse_args()
    root = args.root.resolve()
    case = CASES[args.case]
    name, expected_hash = POLICIES[args.arm]
    nb_path = TEAM / '3. Our Solutions' / f'{name} - Kaggle submission.ipynb'
    raw = nb_path.read_bytes()
    assert sha(raw) == expected_hash
    code = [''.join(json.loads(raw)['cells'][i]['source']) for i in (2,3,4)]
    assert subprocess.check_output(['git', '-c', f'safe.directory={KIT.as_posix()}', '-C', str(KIT), 'rev-parse', 'HEAD'], text=True).strip() == SIM_COMMIT
    config = prepare_data(case, args.arm, root)
    output = root / 'runs' / args.case / args.arm
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(case=case, arm=args.arm, policy=name, notebook_sha256=expected_hash,
                    code_sha256=sha('\n\n'.join(code).encode()),
                    original_config_sha256=sha(zipfile.ZipFile(ZIP).read(f'local-test-288/{case}/config.gin')),
                    resolved_config_sha256=sha(config.read_bytes()), seed=42, simulator=SIM_COMMIT,
                    steps=args.steps, output=str(output))
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    sys.path[:0] = [str(KIT), str(KIT/'.venv/Lib/site-packages')]
    os.chdir(KIT)
    import numpy as np
    from smart_buildings import evaluate as ev
    scope = {}
    for source in code:
        exec(compile(source, str(nb_path), 'exec'), scope)
    random.seed(42)
    np.random.seed(42)
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    metadata = ev.create_building_meta_data(env, config.parent)
    policy = ev.initialize_policy(scope[name], metadata, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    completed = 0
    def progress(status):
        data = dict(case=case, policy=name, pid=os.getpid(), completed=completed,
                    target=args.steps, elapsed=time.perf_counter()-start,
                    updated=time.time(), status=status)
        tmp = output/'progress.tmp'
        tmp.write_text(json.dumps(data))
        tmp.replace(output/'progress.json')
    # Trace occupancy state and per-zone target bounds at meaningful events.
    trace_file = (output / 'decision_trace.jsonl').open('x', encoding='utf-8')
    target_cache = {}
    if hasattr(policy, '_targets'):
        original_targets = policy._targets
        def traced_targets(obs, estimate, hour, day):
            result = original_targets(obs, estimate, hour, day)
            target_cache['targets'] = result
            return result
        policy._targets = traced_targets

    def plain(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        if isinstance(value, (bool, int, float, str)) or value is None:
            return value
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        return repr(value)

    state_names = ('count_1','count_2','leaving','day_off','sense_dead','departures','released',
                   'cd_q_cur','cd_q_prev','cd_drift','cd_has_drift','cd_disturbed','samples',
                   '_last_credit_tier','stats','peak','lead_scale')
    def snapshot():
        state = {key: plain(getattr(policy, key)) for key in state_names if hasattr(policy, key)}
        state['targets'] = plain(target_cache.get('targets'))
        return state

    original = policy.get_action
    start = time.perf_counter()
    with (output/'actions.jsonl').open('x', encoding='utf-8') as f:
        progress("running")
        def traced(obs):
            nonlocal completed
            if completed and completed % 288 == 0:
                progress("running")
            previous_state = snapshot()
            count_index = getattr(policy, 'count_col', None)
            count_value = float(obs[count_index]) if count_index is not None else None
            completed += 1
            action=original(obs)
            current_state = snapshot()
            action_json = {k:np.asarray(v).tolist() for k,v in action.items()}
            f.write(json.dumps(action_json)+'\n')
            if count_value is not None and (count_value != getattr(policy, '_trace_previous_count', None) or current_state != previous_state):
                trace_file.write(json.dumps({'step':completed,'count':count_value,'state_before':previous_state,
                                             'state_after':current_state,'action':action_json},default=float)+'\n')
                trace_file.flush()
            policy._trace_previous_count = count_value
            return action
        policy.get_action=traced
        result=ev.run_policy(env,tracker,policy,args.steps)
    assert result['num_steps']==args.steps and np.isfinite(tracker.rewards).all()
    ev.save_data(tracker,output,'Replay')
    result.update(manifest=manifest,wall_seconds=time.perf_counter()-start)
    (output/'audit.json').write_text(json.dumps(result,indent=2,default=float))
    trace_file.close()
    progress('complete')
    print(json.dumps(dict(case=case,arm=args.arm,score=-result['mean_reward'],seconds=result['wall_seconds'])),flush=True)

if __name__=='__main__':
    main()



