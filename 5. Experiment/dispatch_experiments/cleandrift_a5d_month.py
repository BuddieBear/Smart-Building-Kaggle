"""Evaluate all official weather/building pairs, including occupied excursion extremes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import yaml
from cleandrift_a5d import build_pair
from combined_experiments import KIT,run_case

ROOT=Path(__file__).resolve().parent/"cleandrift_a5d_month"
NAMES=("V2Safe_CleanDrift","CleanDriftA5DMargin")

class ComfortTrace:
    def initialize(self,env,policy,steps):
        self.rooms=sorted(r for z in policy.zones for r in env.building.simulator.hvac.get_zones_for_vav(z))
        self.digest=hashlib.sha256()
        self.worst=dict(excursion_K=0.)
        self.n=0
    def record(self,i,env,info,action):
        self.n+=1
        occ=[]
        for room in self.rooms:
            z=info.zone_reward_infos[room]
            people=z.average_occupancy
            occ.append(people)
            if people<=0:
                continue
            t=z.zone_air_temperature
            lo,hi=z.heating_setpoint_temperature,z.cooling_setpoint_temperature
            excursion=max(lo-t,t-hi)
            if excursion>self.worst["excursion_K"]:
                self.worst=dict(excursion_K=excursion,room=room,time=str(env.current_simulation_timestamp),
                                temperature_K=t,lower_K=lo,upper_K=hi,occupancy=people,step=i+1)
        self.digest.update(np.asarray(occ,dtype="<f8").tobytes())

def run(job):
    case,index=job
    path=ROOT/case/(NAMES[index]+".json")
    if path.exists():
        return
    trace=ComfortTrace()
    r=run_case(case,build_pair()[index],8640,trace)
    assert r["steps"]==trace.n==8640 and r["guarded"]==0
    r.update(worst=trace.worst,occupancy_digest=trace.digest.hexdigest())
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(r,indent=2))
    tmp.replace(path)
    print(case,NAMES[index],r["score"],flush=True)

if __name__=="__main__":
    cases=[r["building"]+"/"+r["weather"] for r in yaml.safe_load((KIT/"smart_buildings/training_set.yaml").read_text())["scenarios"]]
    assert len(set(cases))==30
    for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[var]="1"
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(run,[(c,i) for c in cases for i in range(2)]))
