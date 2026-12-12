"""Fast FULL 7-day (2016-step, Sun-Sat: includes Monday setback AND Tue-Fri normal weekdays!)
lever discovery on 54-zone TRAINING building_train_4 across 4 diverse climates:
  - building_train_4/denver_2    (cold/mixed winter)
  - building_train_4/singapore_3 (hot tropical cooling)
  - building_train_4/atlanta_5   (cold/humid winter)
  - building_train_4/phoenix_8   (mild/desert shoulder)
Strictly TRAINING building_train_4 ONLY — building_train_1/7/8 remain 100% UNSEEN!
"""
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
ROOT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(ROOT / ".mplcache")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))
sys.path.insert(0, str(ROOT.parent / "starter-kit"))

import numpy as np
import eval_runner as er
import loader as base_loader

SCENS = [
    "building_train_4/denver_2",
    "building_train_4/singapore_3",
    "building_train_4/atlanta_5",
    "building_train_4/phoenix_8",
]


def make_cls(cfg: str):
    ns = base_loader.build("mpc")
    Base = ns["ArrivalFeedbackPolicy"]
    Sub = ns["SubmissionPolicy"]

    class Probe7D(Base):
        def _band(self, obs, temperature):
            low, high, now = super()._band(obs, temperature)
            hour = self._hour(obs)
            rem_start = (self.start_hour - hour) % 24.0
            rem_end = (self.end_hour - hour) % 24.0
            long_setback = (self.step_count - self._last_occupied_step) > self.night_lift_long_steps

            if cfg == "L2_opt_precool_norm":
                # On normal overnight (non-long-setback) warm mornings, delay non-free pre-cooling to 0.50h
                # with direct pull-down (no slow ramp!)
                if (not now) and self._soon(obs) and (not long_setback) and (not self._free_cooling(obs, temperature)):
                    if rem_start > 0.50 + 1e-6:
                        high = np.full(self.n_zones, float(self.parameters["standby_maximum"]))
                    else:
                        target_hi = np.full(self.n_zones, self.comfort_band[1] - float(self.parameters["comfort_margin"]))
                        high = np.minimum(high, target_hi)

            elif cfg == "L3_precool_gap":
                # Physics-based pre-cooling start per AHU group:
                # Estimate cooling lead from max(T - c_hi) and delay start until rem_start <= lead_h!
                if (not now) and self._soon(obs) and (not self._free_cooling(obs, temperature)):
                    target_hi = self.comfort_band[1] - float(self.parameters["comfort_margin"])
                    for i, group in enumerate(self.groups):
                        if not group.size:
                            continue
                        gap = max(0.0, float(np.max(temperature[group])) - self.comfort_band[1])
                        # Need ~15 min base + 12 min per K of gap above c_hi, capped at 1.0h
                        need_h = min(1.0, 0.25 + 0.20 * gap)
                        if rem_start > need_h + 1e-6:
                            high[group] = float(self.parameters["standby_maximum"])
                        else:
                            high[group] = np.minimum(high[group], target_hi)

            elif cfg == "L5_eod_micro":
                # Micro end-of-day coasting ONLY in last 15 min (18:45-19:00): allow small 0.06 K drift
                if now and not self._released and 0.0 < rem_end <= 0.25:
                    frac = 1.0 - rem_end / 0.25
                    shift = 0.08 * frac
                    recovery = max(1.0, float(self.parameters["recovery_steps"]))
                    raw_low = np.where(low > temperature, temperature + recovery * (low - temperature), low) - shift
                    raw_high = np.where(high < temperature, temperature - recovery * (temperature - high), high) + shift
                    low = np.minimum(raw_low, temperature + np.maximum(raw_low - temperature, 0.0) / recovery)
                    high = np.maximum(raw_high, temperature - np.maximum(temperature - raw_high, 0.0) / recovery)
                    self._last_low = low.copy()

            return low, high, now

        def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
            if cfg != "L4_exact_ahu_2iter":
                return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

            # Exact 2-iteration fixed-point solve for return_air + pump power in objective!
            t, d, lo, hi = temperature[group], free[group], low[group], high[group]
            response = self.theta[group, 5]
            capacity = max_flow[group]
            setpoint, recirc, inside = self._operating_points(group, temperature, high, outside)
            ret = np.full_like(setpoint, inside)
            for _ in range(2):
                mixed = recirc * ret + (1.0 - recirc) * outside
                supply = np.minimum(mixed, setpoint)
                sa = supply[:, None]
                cool_need = np.maximum(t + d - hi, 0.0) * 1000.0 / response
                heat_need = np.maximum(lo - t - d, 0.0) * 1000.0 / response
                cooling_flow = cool_need[None, :] / (self.AIR_CAPACITY * np.maximum(hi[None, :] - sa, 0.05))
                heating_flow = heat_need[None, :] / (self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - lo[None, :], 0.5))
                maximum_water_heat = self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * np.maximum(water - sa, 0.0)
                maximum_heating_flow = maximum_water_heat / (
                    self.AIR_CAPACITY * np.maximum(self.MAX_DISCHARGE_K - sa, 0.1)
                )
                heating_flow = np.minimum(heating_flow, maximum_heating_flow)
                needed_flow = np.maximum(cooling_flow, heating_flow)
                fraction = np.max(needed_flow / capacity[None, :], axis=1)
                pressure = np.clip(self.DESIGN_PRESSURE * fraction ** 2, self.MIN_PRESSURE, self.DESIGN_PRESSURE)
                pressure_ratio = np.sqrt(pressure / self.DESIGN_PRESSURE)
                dampers = np.clip(needed_flow / (capacity[None, :] * pressure_ratio[:, None]), self.MIN_DAMPER, 1.0)
                flow = dampers * capacity[None, :] * pressure_ratio[:, None]
                total_flow = flow.sum(axis=1)
                ret = np.divide(flow @ t, total_flow, out=np.full_like(total_flow, inside), where=total_flow > 0)

            mixed = recirc * ret + (1.0 - recirc) * outside
            supply = np.minimum(mixed, setpoint)
            sa = supply[:, None]
            conductance = flow * self.AIR_CAPACITY
            water_gap = np.maximum(water - sa, 0.0)
            wanted_reheat = np.maximum(
                (lo[None, :] - t[None, :] - d[None, :]) * 1000.0 / response[None, :] + conductance * (lo[None, :] - sa),
                0.0,
            )
            reheat_limit = np.minimum(
                conductance * np.maximum(self.MAX_DISCHARGE_K - sa, 0.0),
                self.WATER_VALVE_CAPACITY * math.sqrt(20.0) * water_gap,
            )
            reheat = np.minimum(wanted_reheat, reheat_limit)
            predicted = (t[None, :] + d[None, :] + response[None, :] * (conductance * sa + reheat) / 1000.0) / (
                1.0 + response[None, :] * conductance / 1000.0
            )
            violation = np.maximum(lo[None, :] - predicted, 0.0) + np.maximum(predicted - hi[None, :], 0.0)
            thermal_penalty = np.sum(violation + 2.0 * violation ** 2, axis=1)
            fan = total_flow * pressure * (2.0 - recirc) / 0.9
            chiller = total_flow * self.AIR_CAPACITY * np.maximum(mixed - supply, 0.0) / 3.5
            gas = reheat.sum(axis=1)
            # Include marginal pump power for this AHU's reheat valves
            v_need = reheat / (self.WATER_VALVE_CAPACITY * np.maximum(water - sa, 1.0))
            dp_loc = np.clip(np.max(v_need, axis=1) ** 2 * 1.001, 0.0, 20.0)
            v_act = np.divide(v_need, np.sqrt(np.maximum(dp_loc[:, None], 1e-12)), out=np.zeros_like(v_need), where=dp_loc[:, None] > 1e-10)
            v_act = np.clip(v_act, 0.0, 1.0)
            pump = 3.0612 * v_act.sum(axis=1) * (dp_loc ** 1.5)
            weight_e, weight_g = self._energy_weights()
            objective = weight_e * (fan + chiller + pump) + weight_g * gas
            objective += self.parameters["comfort_cost"] * thermal_penalty

            off_prediction = t + d
            off_violation = np.maximum(lo - off_prediction, 0.0) + np.maximum(off_prediction - hi, 0.0)
            off_objective = self.parameters["comfort_cost"] * np.sum(off_violation + 2.0 * off_violation ** 2)
            best = int(np.argmin(objective))
            if off_objective <= objective[best]:
                return {
                    "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": 0.7,
                    "damper": np.full(group.size, self.MIN_DAMPER),
                    "conductance": np.zeros(group.size),
                    "supply": np.full(group.size, mixed[best]),
                    "reheat": np.zeros(group.size),
                }
            return {
                "run": 1, "pressure": float(pressure[best]), "setpoint": float(setpoint[best]),
                "recirc": float(recirc[best]), "damper": dampers[best],
                "conductance": conductance[best], "supply": np.full(group.size, supply[best]),
                "reheat": reheat[best],
            }

    class Sub7D(Sub):
        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            impl = Probe7D(building_meta_data, action_spec)
            if cfg == "L1_relax_0.08":
                # Allow settled zones to earn full relaxation down to 0.00 K margin!
                impl.margin_relax_max = 0.08
                impl.margin_relax_up = 0.0008
                impl.margin_relax_down = 0.02
            elif cfg == "L6_water_fast":
                # Faster morning boiler response + lower offpeak floor
                impl.water_rise_steps = 48.0
                impl.water_decay_steps = 18.0
                impl.water_morning_after_hours = 0.75
            self._impl = impl

    return Sub7D


def run_one(args):
    cfg, scen, steps = args
    ev, env, meta = er.make_env(scen, scen_root=None)
    cls = base_loader.submission_class("mpc") if cfg == "mpc" else make_cls(cfg)
    pol = ev.initialize_policy(cls, meta, env.action_spec())
    total, rows = er.run_episode(env, ev, pol, steps, log=True)
    n = len(rows)
    comf = float(np.mean([-0.6 * r[3] for r in rows]))
    return dict(cfg=cfg, scen=scen, mean_loss=abs(total) / n, comf=comf)


def main():
    steps = 2016  # Full 7 days (Sun + Mon + Tue + Wed + Thu + Fri + Sat)
    cfgs = [
        "mpc",
        "L1_relax_0.08",
        "L2_opt_precool_norm",
        "L3_precool_gap",
        "L4_exact_ahu_2iter",
        "L5_eod_micro",
        "L6_water_fast",
    ]
    jobs = [(c, sc, steps) for c in cfgs for sc in SCENS]
    t0 = time.time()
    print(f"Running {len(jobs)} 7-day probes on 54-zone building_train_4 across 6 workers...", flush=True)
    with Pool(6) as p:
        res = p.map(run_one, jobs)
    print(f"Done in {(time.time()-t0)/60:.1f} min\n")

    by_c = {}
    for r in res:
        by_c.setdefault(r["cfg"], {})[r["scen"]] = r

    base_ml = float(np.mean([by_c["mpc"][s]["mean_loss"] for s in SCENS]))
    print(f"{'Config':20s} | {'MeanLoss':>9s} {'%vs_mpc':>8s} | " + " | ".join(f"{s.split('/')[-1]:>14s}" for s in SCENS))
    print("-" * 116)
    for c in cfgs:
        ml = float(np.mean([by_c[c][s]["mean_loss"] for s in SCENS]))
        cells = []
        for s in SCENS:
            ds = by_c[c][s]["mean_loss"] - by_c["mpc"][s]["mean_loss"]
            pct = 100.0 * ds / by_c["mpc"][s]["mean_loss"]
            dc = by_c[c][s]["comf"] - by_c["mpc"][s]["comf"]
            cells.append(f"{pct:+6.2f}%({dc:+.4f})")
        print(f"{c:20s} | {ml:9.6f} {100*(ml-base_ml)/base_ml:+7.2f}% | " + " | ".join(cells))


if __name__ == "__main__":
    main()
