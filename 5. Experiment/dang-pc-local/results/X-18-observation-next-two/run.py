"""Observation-only X-18 follow-up; never calls simulator reward info inside policy."""
import argparse, hashlib, json, random, subprocess, sys, time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SIM=ROOT.parents[3]/'work/starter-kit'
CASES={'building_train_2/phoenix_6','building_train_1/fairbanks_1'}

def worker(scenario,steps,phase):
    import numpy as np
    from smart_buildings import evaluate as ev
    assert scenario in CASES and phase in {'smoke','full'}
    folder=ROOT/phase/scenario.replace('/','-')
    folder.mkdir(parents=True)
    source=(ROOT/'policy.py').read_text(encoding='utf-8')
    scope={'__name__':'x18_observation_policy'}
    exec(compile(source,str(ROOT/'policy.py'),'exec'),scope)
    random.seed(42);np.random.seed(42)
    config=SIM/'smart_buildings/training_scenarios'/scenario/'config.gin'
    env=ev.load_hybrid_environment(config)
    env.metrics_path=None
    env._occupancy_normalization_constant=125.0
    meta=ev.create_building_meta_data(env,config.parent)
    fields=list(meta['observation_field_names'])
    assert 'num_occupants' in fields
    assert not any('zone_occupancy' in x or 'average_occupancy' in x for x in fields)
    policy=ev.initialize_policy(scope['V2Safe_ObservationGuard'],meta,env.action_spec())
    assert policy.count_col is not None
    count_col=policy.count_col
    log=(folder/'actions.jsonl').open('x',encoding='utf-8')
    original=policy.get_action
    def get_action(obs):
        action=original(obs)
        log.write(json.dumps({'step':policy.k-1,'count_obs':float(obs[count_col]),
                              'released_count':int(policy.released.sum()),
                              'partial_release_rejected':policy.partial_release_rejected,
                              'continuous':np.asarray(action['continuous_action']).tolist(),
                              'discrete':np.asarray(action['discrete_action']).tolist()})+'\n')
        if policy.k%288==0:log.flush()
        return action
    policy.get_action=get_action
    tracker=ev.SimulationTracker(env,vmin=280,vmax=310,capture_snapshots=False)
    start=time.perf_counter()
    result=ev.run_policy(env,tracker,policy,steps)
    log.close()
    assert result['num_steps']==steps and np.isfinite(tracker.rewards).all()
    ev.save_data(tracker,folder,'ObservationGuard')
    result.update(seconds=time.perf_counter()-start,scenario=scenario,seed=42,
                  simulator_commit=subprocess.check_output(['git','-c',f'safe.directory={SIM}','rev-parse','HEAD'],cwd=SIM,text=True).strip(),
                  policy_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                  observation_fields_sha256=hashlib.sha256('\n'.join(fields).encode()).hexdigest(),
                  diagnostics=policy.experiment_diagnostics())
    (folder/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({'scenario':scenario,'steps':steps,'seconds':result['seconds'],
                      'score':-result['mean_reward'],'diagnostics':result['diagnostics']}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scenario',choices=sorted(CASES))
    p.add_argument('--steps',type=int,choices=[600,8640],required=True)
    p.add_argument('--phase',choices=['smoke','full'],required=True)
    args=p.parse_args();worker(args.scenario,args.steps,args.phase)

