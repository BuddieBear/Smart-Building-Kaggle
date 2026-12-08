"""Replay the observed Denver peak and inspect the actual comfort target."""
import json
import os
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
from cleandrift_a5d import build_pair
from combined_experiments import run_case

class Trace:
    def initialize(self,env,policy,steps):
        self.rows=[]
        self.p=policy
        rooms=[env.building.simulator.hvac.get_zones_for_vav(z)[0] for z in policy.zones]
        self.j=rooms.index("room_22")
        orig=policy._targets
        def observe(*args):
            result=orig(*args)
            self.high=float(result[1][self.j])
            return result
        policy._targets=observe
    def record(self,i,env,info,action):
        if 4900<=i+1<=5031:
            zone=info.zone_reward_infos["room_22"]
            self.rows.append(dict(step=i+1,time=str(env.current_simulation_timestamp),people=zone.average_occupancy,
                released=bool(self.p.released[self.j]),target=self.high,upper=zone.cooling_setpoint_temperature,T=zone.zone_air_temperature))
t=Trace()
r=run_case("building_train_7/denver_5",build_pair()[1],5031,t)
assert abs(t.rows[-1]["T"]-302.44342041015625)<.001
out=Path(__file__).resolve().parent/"cd_model_ideas"/"denver_peak_trace.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(t.rows,indent=2))
print(t.rows[-1])
