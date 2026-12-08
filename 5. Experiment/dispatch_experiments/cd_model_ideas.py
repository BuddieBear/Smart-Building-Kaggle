"""Five-day matched screens of two model-based baseline ideas on CleanDrift."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from combined_experiments import run_case
from hot_cleandrift_experiments import build_hot_policies

OUT=Path(__file__).resolve().parent/"cd_model_ideas"
CASES=["building_train_1/fairbanks_1","building_train_2/fairbanks_2","building_train_7/denver_5","building_train_8/phoenix_4"]
STEPS=1440

def run(job):
    case, name=job
    parent=build_hot_policies()["V2Safe_CleanDrift"]
    month=name=="gate_frozen_month"
    peak_replay=month or name in ("gate_peak","base_peak")
    if peak_replay:
        from cleandrift_a5d import build_pair
        parent=build_pair()[1]
    class Instrumented(parent):
        def _targets(self,obs,estimate,hour,day):
            low,high,now,on=super()._targets(obs,estimate,hour,day)
            self.eligible=(self.released.copy() & bool(now and on and self.leaving and not self.day_off))
            self.risk=np.where(high-estimate < estimate-low,1,0)
            # Shared feature: whether the prediction residual was disrupted by HVAC.
            self.bucket=self.cd_disturbed.astype(int)+2*self.risk
            self.granted=self.eligible.copy()
            return low,high,now,on
    class Gate(Instrumented):
        def _targets(self,obs,estimate,hour,day):
            low,high,now,on=super()._targets(obs,estimate,hour,day)
            if self.eligible.any():
                deny=self.eligible & ~allowed[self.bucket]
                self.granted &= ~deny
                margin=np.clip(self.BASE_MARGIN+self.MARGIN_SIGMA*self.noise,self.BASE_MARGIN,self.MAX_MARGIN)
                low=np.where(deny,self.comfort[0]+margin,low)
                high=np.where(deny,self.comfort[1]-margin,high)
            return low,high,now,on
    class ColdNight(Instrumented):
        def _targets(self,obs,estimate,hour,day):
            low,high,now,on=super()._targets(obs,estimate,hour,day)
            if now or not hasattr(self,"coldnight") or getattr(self,"prev_now",False):
                outdoor=[self._kelvin(obs[c],"outside_air_temperature_sensor",290) for c in self.outside_col if c is not None]
                self.coldnight=bool(outdoor and min(outdoor)<self.comfort[0]-24)
            self.prev_now=now
            if self.coldnight and not now:
                wait=self._hours_to_start(hour,day)
                if wait>1:
                    floor=265.+(self.comfort[0]-265.)*np.clip((7-wait)/6,0,1)
                    return np.full(self.nz,floor),np.full(self.nz,330.),now,True
            return low,high,now,on
    allowed=np.zeros(4,dtype=bool)
    if month:
        allowed=np.array([True,True,True,False])
    elif name in ("gate","gate_peak"):
        # Calibrate exclusively on different buildings.
        counts=sum(np.array(json.loads((OUT/c/"base.json").read_text())["counts"]) for c in CASES if c!=case)
        allowed=(counts[:,0]+1)/(counts.sum(axis=1)+2)>=np.array([.93,.93,.987,.987])
    class Trace:
        def initialize(self,env,policy,steps):
            self.p=policy
            self.rooms=[env.building.simulator.hvac.get_zones_for_vav(z)[0] for z in policy.zones]
            self.counts=np.zeros((4,2),int)
            self.peak=0
            self.open_peak=0
            self.denied=np.zeros(2,int)
            self.room22=[]
        def record(self,i,env,info,action):
            for j,z in enumerate(self.rooms):
                v=info.zone_reward_infos[z]
                occ=v.average_occupancy>0
                if self.p.eligible[j] and not self.p.granted[j]:
                    self.denied[int(occ)]+=1
                if month and case==CASES[2] and z=="room_22" and 4986<=i+1<=5031:
                    self.room22.append([i+1,bool(occ),bool(self.p.eligible[j]),bool(self.p.granted[j]),int(self.p.bucket[j]),v.zone_air_temperature])
                if self.p.granted[j]:
                    self.counts[self.p.bucket[j],int(occ)]+=1
                if occ:
                    miss=max(v.heating_setpoint_temperature-v.zone_air_temperature,v.zone_air_temperature-v.cooling_setpoint_temperature,0)
                    self.peak=max(self.peak,miss)
                    if env.current_simulation_timestamp.hour==self.p.day_start:
                        self.open_peak=max(self.open_peak,miss)
    t=Trace()
    steps=8640 if month else 5031 if peak_replay else STEPS
    r=run_case(case,{"base":Instrumented,"gate":Gate,"night":ColdNight,"base_peak":Instrumented,"gate_peak":Gate,"gate_frozen_month":Gate}[name],steps,t)
    assert r["steps"]==steps and r["guarded"]==0
    r.update(denied=t.denied.tolist(),room22=t.room22,counts=t.counts.tolist(),peak=t.peak,open_peak=t.open_peak,allowed=allowed.tolist())
    d=OUT/case
    d.mkdir(parents=True,exist_ok=True)
    (d/(name+".json")).write_text(json.dumps(r,indent=2))
    print(case,name,r["score"],flush=True)

if __name__=="__main__":
    for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[k]="1"
    with ProcessPoolExecutor(6) as pool:
        if "--month" in sys.argv:
            list(pool.map(run,[(c,"gate_frozen_month") for c in (CASES[2],"building_train_4/phoenix_8","building_train_5/singapore_4")]))
            sys.exit()
        if "--peak" in sys.argv:
            list(pool.map(run,[(CASES[2],n) for n in ("base_peak","gate_peak")]))
            sys.exit()
        list(pool.map(run,[(c,"base") for c in CASES]+[(c,"night") for c in CASES[:2]]))
        list(pool.map(run,[(c,"gate") for c in CASES]))


