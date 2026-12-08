"""Matched 30-month evaluation of a late-day, free-cooling release veto."""
from collections import deque
import sys
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from combined_experiments import KIT, run_case
from hot_cleandrift_experiments import build_hot_policies

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"hotcd_selective_results"
FOCUS=("building_train_7/denver_5","building_train_1/phoenix_5")
def run(job):
    case,arm=job
    file=OUT/case/(arm+".json")
    if file.exists():
        return
    parent=build_hot_policies()["V2Safe_HotCD_Final"]
    class Controller(parent):
        def reset(self):
            super().reset()
            self.cool_seen=deque()
        def _targets(self,obs,estimate,hour,day):
            low,high,now,on=super()._targets(obs,estimate,hour,day)
            self.proposed=self.released & bool(now and on and self.leaving and not self.day_off)
            self.broad=self.proposed & self.cd_disturbed & (high-estimate < estimate-low)
            self.deny=np.zeros(self.nz,bool)
            if arm=="coolnight":
                temps=[self._kelvin(obs[c],"outside_air_temperature_sensor",290) for c in self.outside_col if c is not None]
                if temps and max(temps)<=self.comfort[0]-3:
                    self.cool_seen.append(self.k)
                while self.cool_seen and self.cool_seen[0]<=self.k-288:
                    self.cool_seen.popleft()
            if self.broad.any():
                outdoor=[self._kelvin(obs[c],"outside_air_temperature_sensor",290) for c in self.outside_col if c is not None]
                count=obs[self.count_col] if self.count_col is not None else -1
                if arm=="broad" or (arm=="coolnight" and self.cool_seen) or (arm=="selective" and outdoor and max(outdoor)<=self.comfort[1] and 0<count<=.25*self.peak):
                    self.deny=self.broad.copy()
                if self.deny.any():
                    margin=np.clip(self.BASE_MARGIN+self.MARGIN_SIGMA*self.noise,self.BASE_MARGIN,self.MAX_MARGIN)
                    low=np.where(self.deny,self.comfort[0]+margin,low)
                    high=np.where(self.deny,self.comfort[1]-margin,high)
            return low,high,now,on
    class Trace:
        def initialize(self,env,policy,steps):
            self.p=policy
            self.rooms=[env.building.simulator.hvac.get_zones_for_vav(z)[0] for z in policy.zones]
            self.tallies=np.zeros((3,2),int)
            self.worst=0.
        def record(self,i,env,info,action):
            for j,room in enumerate(self.rooms):
                z=info.zone_reward_infos[room]
                occ=int(z.average_occupancy>0)
                if occ:
                    self.worst=max(self.worst,z.zone_air_temperature-z.cooling_setpoint_temperature,z.heating_setpoint_temperature-z.zone_air_temperature)
                if self.p.proposed[j]:
                    self.tallies[0,occ]+=1
                    self.tallies[1,occ]+=self.p.broad[j]
                    self.tallies[2,occ]+=self.p.deny[j]
    t=Trace()
    r=run_case(case,Controller,8640,t)
    assert r["steps"]==8640 and not r["guarded"]
    r.update(arm=arm,proposed_broad_denied=t.tallies.tolist(),worst=t.worst)
    file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_suffix(".tmp")
    tmp.write_text(json.dumps(r,indent=2))
    tmp.replace(file)
    print(case,arm,r["score"],flush=True)

if __name__=="__main__":
    for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[k]="1"
    cases=[s["building"]+"/"+s["weather"] for s in yaml.safe_load((KIT/"smart_buildings/training_set.yaml").read_text())["scenarios"]]
    jobs=[(c,a) for c in FOCUS for a in ("control","broad","selective")]
    for c in cases:
        if c not in FOCUS:
            jobs.append((c,"selective"))
            if not (ROOT/"combined_results"/c/"8640/V2Safe_HotCD_Final.json").exists():
                jobs.append((c,"control"))
    if "--coolnight" in sys.argv:
        jobs=[(c,"coolnight") for c in (FOCUS if "--focus" in sys.argv else cases)]
    if "--skip-focus" in sys.argv:
        jobs=[job for job in jobs if job[0] not in FOCUS]
    with ProcessPoolExecutor(4 if "--focus" in sys.argv else 10) as pool:
        list(pool.map(run,jobs))


