import hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
from smart_buildings import evaluate as ev
root=Path(__file__).resolve().parent
sim=root.parents[3]/'work/starter-kit'
case=sys.argv[1]
variant=sys.argv[2] if len(sys.argv)>2 else 'A'
assert variant in {'A','B'}
source=Path(r'C:\Users\dat\Downloads\cd-recoveryfloor.ipynb').read_bytes()
sha=hashlib.sha256(source).hexdigest()
assert sha=='8c499c93da3dd3bb9a79f1cdde231a008ccff72f1ad25ed31bd5007196da439a'
book=json.loads(source)
code='\n\n'.join(''.join(c['source']) for c in book['cells'][2:6])
if variant=='B':
 old='low = np.where(low > self.comfort[0], low - margin * self.cold_reduction, low)'
 new="""eligible = low > self.comfort[0]
            deeply_cold = np.asarray(estimate) < self.comfort[0] - 2.0
            self.protected_zone_steps = getattr(self, 'protected_zone_steps', 0) + int(np.sum(eligible & deeply_cold))
            low = np.where(eligible & ~deeply_cold, low - margin * self.cold_reduction, low)"""
 assert code.count(old)==1
 code=code.replace(old,new)
scope={'__name__':'recoveryfloor'}
exec(compile(code,'recoveryfloor','exec'),scope)
config=sim/'smart_buildings/training_scenarios'/case/'config.gin'
random.seed(42);np.random.seed(42)
env=ev.load_hybrid_environment(config)
env.metrics_path=None
env._occupancy_normalization_constant=125.
meta=ev.create_building_meta_data(env,config.parent)
base=scope['CleanDriftRecoveryFloor']
out=root/(case.replace('/','-')+('-B' if variant=='B' else ''))
out.mkdir()
with (out/'targets.jsonl').open('x') as log:
 class Trace(base):
  def _targets(self,obs,estimate,hour,day):
   low,high,now,engaged=super()._targets(obs,estimate,hour,day)
   outside=[float(self._kelvin(obs[c],'outside_air_temperature_sensor',290.)) for c in self.outside_col if c is not None]
   log.write(json.dumps(dict(hour=float(hour),day=str(day),now=bool(now),engaged=bool(engaged),outside=outside,estimate=np.asarray(estimate).tolist(),low=np.asarray(low).tolist(),comfort_low=float(self.comfort[0])))+'\n')
   return low,high,now,engaged
 policy=ev.initialize_policy(Trace,meta,env.action_spec())
 tracker=ev.SimulationTracker(env,vmin=280,vmax=310,capture_snapshots=False)
 start=time.perf_counter()
 result=ev.run_policy(env,tracker,policy,8640)
 assert result['num_steps']==8640 and np.isfinite(tracker.rewards).all()
 ev.save_data(tracker,out,'RecoveryFloor')
 result.update(scenario=case,variant=variant,policy_sha256=hashlib.sha256(code.encode()).hexdigest(),protected_zone_steps=getattr(policy,"protected_zone_steps",0),seed=42,notebook_sha256=sha,config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),wall_seconds=time.perf_counter()-start)
 (out/'audit.json').write_text(json.dumps(result,indent=2))
 print(result,flush=True)

