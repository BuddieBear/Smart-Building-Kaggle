"""Diagnose the worst cold cases: is discomfort a capacity limit (heating saturated) or a control decision?
Records per step: occupied heating shortfall, and for the cold occupied rooms whether their reheat valve,
the boiler water setpoint and the AHU supply-air setpoint were at their maxima."""
import json, sys, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_superv3 as a

OUT = Path(__file__).resolve().parent / "diag_cold"


def native(x, lo, hi):
    return lo + (float(x) + 1.0) / 2.0 * (hi - lo)


class Diag:
    def initialize(self, env, policy, steps):
        self.p = policy
        hv = env.building.simulator.hvac
        self.room_vav = {r: j for j, z in enumerate(policy.zones) for r in hv.get_zones_for_vav(z)}
        self.vav_ahu = {}
        for g, mem in enumerate(policy.members):
            for j in mem:
                self.vav_ahu[int(j)] = g
        self.rows = []

    def record(self, i, env, info, action):
        p, c = self.p, action["continuous_action"]
        water = native(c[p.water_slot[0]], 310, 350)
        sat = [native(c[s], 285, 305) for s in p.sat_slot]
        valves = [native(c[s], 0, 1) for s in p.valve_slot]
        dampers = [native(c[s], 0, 1) for s in p.damper_slot]
        pdh = 0.0; cold = []; occ_people = 0.0
        for room, z in info.zone_reward_infos.items():
            if z.average_occupancy <= 0:
                continue
            occ_people += z.average_occupancy
            short = z.heating_setpoint_temperature - z.zone_air_temperature
            if short > 0:
                pdh += z.average_occupancy * p.STEP_SECONDS / 3600 * short
                cold.append((room, short))
        gas = sum(b.natural_gas_heating_energy_rate for b in info.boiler_reward_infos.values())
        row = dict(i=i, t=str(env.current_local_timestamp)[:16], pdh=pdh, n_cold=len(cold), people=occ_people,
                   water=water, sat=sat, run=[int(x) for x in action["discrete_action"]], gas=gas,
                   outside=float(getattr(p, "_last_min_outside", float("nan")) or float("nan")))
        if cold:
            vj = [self.room_vav[r] for r, _ in cold if r in self.room_vav]
            row["cold_valve"] = float(np.mean([valves[j] for j in vj])) if vj else None
            row["cold_damper"] = float(np.mean([dampers[j] for j in vj])) if vj else None
            row["cold_sat"] = float(np.mean([sat[self.vav_ahu[j]] for j in vj])) if vj else None
            row["max_short"] = max(s for _, s in cold)
        self.rows.append(row)


def run(job):
    case, name = job
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    ce, _ = a._imports()
    pol = a.build_policies()[name]
    d = Diag()
    r = ce.run_case(case, pol, 8640, trace=d)
    dest = OUT / case.replace("/", "__") / f"{name}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(dict(summary=r, rows=d.rows)), encoding="utf-8")
    return case, name, r["score"], r["person_degree_hours"]


if __name__ == "__main__":
    jobs = [("fp/validation/cases/building_973200/minneapolis_blend", "Full_SuperV3"),
            ("l288/building_train_2/fairbanks_1", "Full_SuperV3")]
    os.environ["PYTHONUTF8"] = "1"
    with ProcessPoolExecutor(2) as ex:
        for res in ex.map(run, jobs):
            print(res, flush=True)
