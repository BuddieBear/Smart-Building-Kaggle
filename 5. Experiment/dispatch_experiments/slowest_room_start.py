"""Frozen paired monthly slowest-room start comparison."""
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np

from unseen_feb_sep import prepare, panel
from superv4c_weather_replay import load_controller

ROOT = panel.ce.KAGGLE_ROOT / "6. Data/slowest_room_december"
PARENT = "StableCoolingEconomizer"
STEPS = 8640
Base, parent_digest = load_controller(PARENT)


class SlowestRoomStart(Base):
    """Delay a parent heating call only when every cold zone can recover on time."""
    def reset(self):
        super().reset()
        self.history = [deque(maxlen=12) for _ in range(self.nz)]
        self.preheat_samples = [[] for _ in range(self.nz)]
        self.previous = None
        self.heating = np.zeros(self.nz, dtype=bool)
        self.started = np.zeros(self.na, dtype=bool)
        self.delayed = 0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if self.previous is not None:
            for z in np.flatnonzero(self.heating):
                self.preheat_samples[z].append(12 * (estimate[z] - self.previous[z]))
        self.previous = estimate.copy()
        self.heating.fill(False)
        if now:
            for z, samples in enumerate(self.preheat_samples):
                if len(samples) >= 3:
                    self.history[z].append(float(np.mean(samples)))
                samples.clear()
            self.started.fill(False)
            return low, high, now, engaged
        if not engaged:
            return low, high, now, engaged
        wait = self._hours_to_start(hour, day)
        target = self.comfort[0] + self.BASE_MARGIN
        for a, group in enumerate(self.members):
            cold = group[(low[group] >= self.comfort[0]) & (estimate[group] < target)]
            if hasattr(self, "audit_gate"):
                self.audit_gate(a, group, cold, low, high, estimate, target, wait)
            if not cold.size:
                continue
            if not self.started[a] and not np.any(estimate[group] >= high[group]):
                if all(len(self.history[z]) >= 2 for z in cold):
                    rates = np.array([np.quantile(self.history[z], .25) for z in cold])
                    if np.all(rates > 0):
                        needed = np.max((target - estimate[cold]) / rates)
                        if wait > needed + 0.5:
                            low[group] = self.comfort[0] - self.SETBACK_COLD
                            self.delayed += 1
                            continue
            self.started[a] = True
            self.heating[cold] = True
        return low, high, now, engaged


class OpeningTrace(panel.DailyTrace):
    def initialize(self, env, policy, steps):
        super().initialize(env, policy, steps)
        self.metrics = defaultdict(float)
        self.openings = {}

    def record(self, i, env, info, action):
        super().record(i, env, info, action)
        if self.policy.stats.get("guarded_steps", 0):
            raise RuntimeError(f"Unexpected controller fallback at step {i}")
        m = self.metrics
        m["gas_kwh"] += sum(x.natural_gas_heating_energy_rate for x in info.boiler_reward_infos.values()) / 12000
        m["carbon_kg"] += self.response.carbon_emitted
        day = (i + 72) // 288  # cases begin at 06:00
        occupied = [v for v in info.zone_reward_infos.values() if v.average_occupancy > 0]
        if occupied:
            opening = self.openings.setdefault(day, i)
            if i - opening < 12:
                for v in occupied:
                    deficit = max(0, v.heating_setpoint_temperature - v.zone_air_temperature)
                    hours = v.average_occupancy / 12
                    m["opening_cold_pdh"] += deficit * hours
                    m["opening_cold_person_hours"] += hours * (deficit > 0)
                    m["opening_max_cold_K"] = max(m["opening_max_cold_K"], deficit)
                    m["opening_temp_Kh"] += hours * v.zone_air_temperature
                    m["opening_person_hours"] += hours
        if (i+1) % 2880 == 0:
            print(type(self.policy).__name__, i+1, flush=True)


def run(job):
    case, name = job
    out = ROOT/"results"/case/(name+".json")
    if out.exists():
        return json.loads(out.read_bytes())
    trace = OpeningTrace()
    cls = Base if name == PARENT else SlowestRoomStart
    row = panel.ce.run_case(str(ROOT/case), cls, STEPS, trace)
    assert row["steps"] == STEPS and row["guarded"] == 0 and trace.metrics["opening_person_hours"] > 0
    row.update(metrics=trace.metrics, mornings=len(trace.openings), occupancy_sha256=trace.occupancy.hexdigest(),
               delayed_ahu_steps=getattr(trace.policy,"delayed",0), parent_sha256=parent_digest)
    panel.write_json(out, row)
    return row


if __name__ == "__main__":
    cases = prepare(ROOT, {"boston":"2023-12-01","albuquerque":"2023-12-01"}, (842621,842921), (1,2))
    cases = [cases[0],cases[3]]
    for case,seed in zip(cases,(39071,75169)):
        gin = ROOT/case/"config.gin"
        content = gin.read_text(encoding="utf8")
        anchor = "randomized_occupancy/RandomizedArrivalDepartureOccupancy:\n"
        if anchor+"  seed =" not in content:
            assert content.count(anchor)==1
            gin.write_text(content.replace(anchor,anchor+f"  seed = {seed}\n"),encoding="utf8")
    names = (PARENT, SlowestRoomStart.__name__)
    panel.write_json(ROOT/"design.json",dict(cases=cases, occupancy_seeds=[39071,75169], policies=names,
        parent_sha256=parent_digest, steps=STEPS, script_sha256=panel.digest(__import__("pathlib").Path(__file__))))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, [(c,n) for c in cases for n in names]))
    for a,b in zip(rows[::2],rows[1::2]):
        assert a["occupancy_sha256"] == b["occupancy_sha256"]


