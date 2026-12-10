"""December fixed-delay dose comparison with daily first-arrival measurements."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import slowest_room_start as src

OUT = src.ROOT.parent / "december_delay_dose"
CASES = json.loads((src.ROOT / "design.json").read_bytes())["cases"]


class MeasuredParent(src.SlowestRoomStart):
    # The archived learned policy exactly reproduced StableCooling; verify again.
    def reset(self):
        super().reset()
        self.gate_days = defaultdict(Counter)
        self.starts = []

    def audit_gate(self, a, group, cold, low, high, estimate, target, wait):
        day = (self.audit_step + 72) // 288
        counts = self.gate_days[day]
        if not cold.size:
            ramping = (low[group] > self.comfort[0] - self.SETBACK_COLD + 1e-6) & (estimate[group] < target)
            counts["ramped_below_floor" if ramping.any() else "no_cold_active_target"] += 1
            return
        if self.started[a]:
            counts["already_started"] += 1
            return
        rates = [float(np.quantile(self.history[z], .25)) if len(self.history[z]) >= 2 else None for z in cold]
        needed = None
        if np.any(estimate[group] >= high[group]):
            reason = "cooling_conflict"
        elif None in rates:
            reason = "insufficient_history"
        elif min(rates) <= 0:
            reason = "nonpositive_rate"
        else:
            needed = float(max((target-estimate[cold])/rates))
            reason = "insufficient_slack" if wait <= needed+.5 else "delay"
        counts[reason] += 1
        self.starts.append(dict(day=day,step=self.audit_step,ahu=a,reason=reason,wait_minutes=wait*60,
                           needed_minutes=None if needed is None else needed*60, rates_Kph=rates))


class FixedDelay(src.Base):
    def reset(self):
        super().reset()
        self.elapsed_steps = 0
        self.start = {}
        self.held = 0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self.elapsed_steps += 1
        if now:
            self.start.clear()
        elif engaged:
            idle = self.comfort[0] - self.SETBACK_COLD
            for a, group in enumerate(self.members):
                rising_target = (low[group] > idle+1e-6) & (estimate[group] < self.comfort[0]+self.BASE_MARGIN)
                if rising_target.any():
                    first = self.start.setdefault(a,self.elapsed_steps)
                    if self.elapsed_steps - first < self.minutes//5:
                        low[group] = idle
                        self.held += 1
        return low, high, now, engaged


class Trace(src.panel.DailyTrace):
    def initialize(self,env,policy,steps):
        super().initialize(env,policy,steps)
        policy.audit_step = 0
        self.daily = defaultdict(lambda: dict(gas=0., carbon=0., first=None, min_K=None, max_deficit=0., pdh=0.))
    def record(self,i,env,info,action):
        super().record(i,env,info,action)
        self.policy.audit_step = i+1
        assert self.policy.stats.get("guarded_steps",0)==0
        day = self.daily[(i+72)//288]
        occupied = [z for z in info.zone_reward_infos.values() if z.average_occupancy>0]
        if occupied and day["first"] is None:
            day["first"] = i
        if day["first"] is None or i < day["first"]+12:
            day["carbon"] += self.response.carbon_emitted
            day["gas"] += sum(x.natural_gas_heating_energy_rate for x in info.boiler_reward_infos.values())/12000
            for z in occupied:
                temp = z.zone_air_temperature
                day["min_K"] = temp if day["min_K"] is None else min(day["min_K"],temp)
                deficit = max(0.,z.heating_setpoint_temperature-temp)
                day["max_deficit"] = max(day["max_deficit"],deficit)
                day["pdh"] += z.average_occupancy*deficit/12
        if (i+1)%2880==0:
            print(type(self.policy).__name__,i+1,flush=True)


def run(job):
    case,minutes=job
    path=OUT/case/f"{minutes}min.json"
    if path.exists():
        return
    cls=type(f"Delay{minutes}",(FixedDelay,),dict(minutes=minutes)) if minutes else MeasuredParent
    trace=Trace()
    row=src.panel.ce.run_case(str(src.ROOT/case),cls,src.STEPS,trace)
    parent=json.loads((src.ROOT/"results"/case/(src.PARENT+".json")).read_bytes())
    assert row["steps"]==8640 and row["guarded"]==0 and trace.occupancy.hexdigest()==parent["occupancy_sha256"]
    row.update(occupancy_sha256=trace.occupancy.hexdigest(),daily={d:v for d,v in trace.daily.items() if v["first"] is not None},
               held_ahu_steps=getattr(trace.policy,"held",0))
    if minutes==0:
        assert row["score"]==parent["score"] and trace.policy.delayed==0
        row.update(gate_days=trace.policy.gate_days,first_eligible=trace.policy.starts)
    src.panel.write_json(path,row)


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,[(c,m) for m in (0,5,15,30) for c in CASES]))
