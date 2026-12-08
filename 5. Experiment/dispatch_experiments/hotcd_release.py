"""Compare pre-release veto and post-release recheck independently on HotCD Final."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from combined_experiments import run_case
from hot_cleandrift_experiments import build_hot_policies

ROOT=Path(__file__).resolve().parent
CASES=("building_train_7/denver_5","building_train_1/fairbanks_1","building_train_1/phoenix_5",
       "building_train_5/singapore_4","building_train_7/atlanta_8")
def run(job):
    case,arm=job
    parent=build_hot_policies()["V2Safe_HotCD_Final"]
    class SafeguardedHotCD(parent):
        def reset(self):
            super().reset()
            self.streak=np.zeros(self.nz,int)
            self.revoked=np.zeros(self.nz,bool)
            self.veto_steps=0
        def _targets(self,obs,estimate,hour,day):
            low,high,now,on=super()._targets(obs,estimate,hour,day)
            eligible=self.released & bool(now and on and self.leaving and not self.day_off)
            if arm=="gate":
                deny=eligible & self.cd_disturbed & (high-estimate < estimate-low)
            else:
                warm=estimate>self.comfort[1]+0.5
                self.streak=np.where(eligible & warm,self.streak+1,0)
                self.revoked=eligible & (self.revoked | (self.streak>=3))
                deny=self.revoked
            if deny.any():
                margin=np.clip(self.BASE_MARGIN+self.MARGIN_SIGMA*self.noise,self.BASE_MARGIN,self.MAX_MARGIN)
                low=np.where(deny,self.comfort[0]+margin,low)
                high=np.where(deny,self.comfort[1]-margin,high)
                self.veto_steps+=int(deny.sum())
            return low,high,now,on
    class Trace:
        def initialize(self,env,policy,steps):
            self.policy=policy
            self.peak=0.
        def record(self,i,env,info,action):
            for z in info.zone_reward_infos.values():
                if z.average_occupancy>0:
                    self.peak=max(self.peak,z.zone_air_temperature-z.cooling_setpoint_temperature,z.heating_setpoint_temperature-z.zone_air_temperature)
    t=Trace()
    r=run_case(case,SafeguardedHotCD,8640,t)
    assert r["steps"]==8640 and not r["guarded"]
    r.update(arm=arm,peak=t.peak,veto_zone_steps=t.policy.veto_steps)
    dest=ROOT/"hotcd_release_results"/case
    dest.mkdir(exist_ok=True,parents=True)
    (dest/(arm+".json")).write_text(json.dumps(r,indent=2))
    print(case,arm,r["score"],flush=True)
if __name__=="__main__":
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[k]="1"
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(run,[(c,a) for c in CASES for a in ("gate","recheck")]))
