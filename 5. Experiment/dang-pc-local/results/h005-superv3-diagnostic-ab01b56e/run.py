from pathlib import Path
import csv, hashlib, json, os, random, subprocess, sys
out=Path(__file__).resolve().parent
results=out.parent
kit=(results.parent/'../../work/starter-kit').resolve()
sys.path[:0]=[str(kit),str(kit/'.venv/Lib/site-packages')]
os.chdir(kit)
import numpy as np
from smart_buildings import evaluate as ev
case='building_train_2/fairbanks_2'
config=kit/'smart_buildings/training_scenarios'/case/'config.gin'
old=results/'H-031-partial-heat35/building_train_2-fairbanks_2/A'
ref=json.loads((old/'result.json').read_text())
nb=json.loads((results/'superv3-minneapolis2/source.ipynb').read_bytes())
code='\n\n'.join(''.join(c['source']) for c in nb['cells'][2:5])
revision=subprocess.check_output(['git','-c',f'safe.directory={kit.as_posix()}','rev-parse','HEAD'],text=True).strip()
assert revision.startswith('1fb75606')
assert hashlib.sha256(code.encode()).hexdigest()==ref['policy']
assert hashlib.sha256(config.read_bytes()).hexdigest()==ref['config']
scope={'__name__':'diagnostic'}
exec(compile(code,'SuperV3','exec'),scope)
random.seed(42)
np.random.seed(42)
env=ev.load_hybrid_environment(config)
env.metrics_path=None
env._occupancy_normalization_constant=125.
meta=ev.create_building_meta_data(env,config.parent)
p=ev.initialize_policy(scope['V2CD_SuperV3'],meta,env.action_spec())
tr=ev.SimulationTracker(env,vmin=280,vmax=310,capture_snapshots=False)
tr.reset()
obs=tr.last_obs
weights=np.zeros((p.nz,5))
cov=np.broadcast_to(np.eye(5),(p.nz,5,5)).copy()
previous=None
rewards=[]
guarded=0
with (old/'actions.jsonl').open() as actions, (out/'predictions.csv').open('x',newline='') as f, (old/'A/reward_components.csv').open() as rf:
    writer=csv.writer(f)
    writer.writerow(['step','hour','weekday','zone','superv3_K','rls_K','target_K','timestamp'])
    reference=csv.DictReader(rf)
    for step in range(1440):
        record=p.applied[-1] if p.applied else None
        action=ev.validate_action(ev.get_policy_action(p,obs),env.action_spec())
        reading=p.debug[3]
        if previous is not None:
            prior,features,baseline,forecast,hour,day,stamp=previous
            for z in range(p.nz):
                writer.writerow([step-1,hour,day,p.zones[z],baseline[z],forecast[z],reading[z],stamp])
            px=(cov@features[...,None])[...,0]
            gain=px/(0.995+(features*px).sum(axis=1))[:,None]
            weights+=gain*(reading-prior-(features*weights).sum(axis=1))[:,None]
            cov=(cov-gain[:,:,None]*px[:,None,:])/0.995
        if record is not None:
            hour,day=p._clock(obs)
            hour=(hour-1/12)%24
            outside=np.array([p._kelvin(obs[c],'outside_air_temperature_sensor',290.) if c is not None else 290. for c in p.outside_col])
            conductance,supply,coil=record[:3]
            features=np.column_stack([np.ones(p.nz),(outside[p.zone_ahu]-reading)/20,conductance*(supply-reading)/5000,coil/5000,np.full(p.nz,float(record[3]))])
            baseline=p.debug[0].copy()
            forecast=reading+np.clip((features*weights).sum(axis=1),-6,6)
            previous=(reading.copy(),features,baseline,forecast,hour,day,env.current_simulation_timestamp.isoformat())
        expected=json.loads(next(actions))
        assert all(np.array_equal(value,expected[key]) for key,value in action.items()),step
        obs,reward,term,trunc,_=tr.step(action)
        assert abs(float(reward)-float(next(reference)['agent_reward']))<1e-9,step
        rewards.append(float(reward))
        if (step+1)%360==0: print(step+1,flush=True)
(out/'manifest.json').write_text(json.dumps(dict(case=case,steps=len(rewards),seed=42,simulator=revision,policy=ref['policy'],config=ref['config'],comfort=list(p.comfort),score=-np.mean(rewards),parity=True),indent=2))
