"""Replay StableCooling for score attribution by occupancy and time since opening."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math

from unseen_feb_sep import ROOT, STEPS, panel
from superv4c_weather_replay import load_controller


class CostTrace(panel.DailyTrace):
    def initialize(self, env, policy, steps):
        super().initialize(env, policy, steps)
        self.phase_cost = defaultdict(lambda: defaultdict(float))
        self.seen_people_today = False

    def record(self, i, env, info, action):
        super().record(i, env, info, action)
        r = self.response
        if (i + 72) % 288 == 0:
            self.seen_people_today = False
        occupied = any(zone.average_occupancy > 0 for zone in info.zone_reward_infos.values())
        self.seen_people_today |= occupied
        phase = "occupied" if occupied else ("empty_after_occupancy" if self.seen_people_today else "empty_before_occupancy")
        totals = self.phase_cost[phase]
        w = r.productivity_weight + r.energy_cost_weight + r.carbon_emission_weight
        totals["steps"] += 1
        totals["comfort"] -= r.normalized_productivity_regret * r.productivity_weight / (w * STEPS)
        totals["energy"] += r.normalized_energy_cost * r.energy_cost_weight / (w * STEPS)
        totals["carbon"] += r.normalized_carbon_emission * r.carbon_emission_weight / (w * STEPS)
        totals["gas_cost"] += r.natural_gas_energy_cost
        totals["electric_cost"] += r.electricity_energy_cost


def diagnose(case):
    name = "StableCoolingEconomizer"
    controller, digest = load_controller(name)
    trace = CostTrace()
    row = panel.ce.run_case(str(ROOT / case), controller, STEPS, trace)
    total = sum(v[k] for v in trace.phase_cost.values() for k in ("comfort","energy","carbon"))
    assert math.isclose(total, row["score"], rel_tol=1e-6)
    assert row["steps"] == STEPS and row["guarded"] == 0
    row.update(phase=trace.phase_cost, notebook_sha256=digest, occupancy_sha256=trace.occupancy.hexdigest())
    panel.write_json(ROOT/"attribution"/case/(name+".json"), row)


if __name__ == "__main__":
    cases = json.loads((ROOT/"design.json").read_bytes())["cases"]
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(diagnose, [c for c in cases if not (ROOT/"attribution"/c/"StableCoolingEconomizer.json").exists()]))
