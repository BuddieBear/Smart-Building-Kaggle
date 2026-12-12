"""Quantify exact physical headroom of 6 distinct control levers on REAL training buildings
(building_train_2 & building_train_4 ONLY; building_train_1/7/8 remain 100% unseen!)
so we design the Offline RL action space around genuinely high-SNR, strictly profitable levers.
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
    "building_train_2/fairbanks_2",
    "building_train_2/phoenix_6",
    "building_train_4/denver_2",
    "building_train_4/singapore_3",
]


def make_probe_class(probe_name: str):
    ns = base_loader.build("mpc")
    Base = ns["ArrivalFeedbackPolicy"]
    Sub = ns["SubmissionPolicy"]

    class ProbeImpl(Base):
        def _band(self, obs, temperature):
            low, high, now = super()._band(obs, temperature)
            hour = self._hour(obs)

            if probe_name == "p1_zero_margin":
                # Push margin relaxation from 0.04 K all the way to full 0.08 K (tight to comfort band edge)
                if now and not self._released and (hour - self.start_hour) % 24.0 >= 1.0:
                    recovery = max(1.0, float(self.parameters["recovery_steps"]))
                    raw_low = np.where(low > temperature, temperature + recovery * (low - temperature), low) - 0.04
                    raw_high = np.where(high < temperature, temperature - recovery * (temperature - high), high) + 0.04
                    raw_low = np.maximum(raw_low, self.comfort_band[0])
                    raw_high = np.minimum(raw_high, self.comfort_band[1])
                    low = np.minimum(raw_low, temperature + np.maximum(raw_low - temperature, 0.0) / recovery)
                    high = np.maximum(raw_high, temperature - np.maximum(temperature - raw_high, 0.0) / recovery)
                    self._last_low = low.copy()

            elif probe_name == "p2_late_precool":
                # Delay non-free cooling pre-arrival ramp from 1.0h (05:00) to 0.25h (05:45)
                if not now and self._soon(obs) and not self._free_cooling(obs, temperature):
                    rem = (self.start_hour - hour) % 24.0
                    if rem > 0.25:
                        high = np.full(self.n_zones, float(self.parameters["standby_maximum"]))
                    else:
                        prog = float(np.clip(1.0 - rem / 0.25, 0.0, 1.0))
                        h_raw = self.eco_band[1] + prog * (self.comfort_band[1] - float(self.parameters["comfort_margin"]) - self.eco_band[1])
                        recovery = max(1.0, float(self.parameters["recovery_steps"]))
                        high = np.maximum(h_raw, temperature - np.maximum(temperature - h_raw, 0.0) / recovery)

            elif probe_name == "p3_eod_coast":
                # End-of-day coasting in the last 30 min (18:30-19:00): allow small controlled drift as rem_end -> 0
                if now and not self._released:
                    rem_end = (self.end_hour - hour) % 24.0
                    if 0.0 < rem_end <= 0.5:
                        frac = 1.0 - rem_end / 0.5  # 0 at 18:30 -> 1 at 19:00
                        # Allow up to 0.35 K coasting right before 19:00 shutdown
                        shift = 0.04 + 0.35 * (frac ** 1.5)
                        recovery = max(1.0, float(self.parameters["recovery_steps"]))
                        raw_low = np.where(low > temperature, temperature + recovery * (low - temperature), low) - shift
                        raw_high = np.where(high < temperature, temperature - recovery * (temperature - high), high) + shift
                        low = np.minimum(raw_low, temperature + np.maximum(raw_low - temperature, 0.0) / recovery)
                        high = np.maximum(raw_high, temperature - np.maximum(temperature - raw_high, 0.0) / recovery)
                        self._last_low = low.copy()

            elif probe_name == "p4_preheat_trim":
                # Trim morning pre-heat aggressiveness slightly (0.55 vs 0.75 y_safety; 0.25h vs 0.5h arrival lead)
                pass

            elif probe_name == "p5_true_off_gate":
                # Handled in _choose_ahu: evaluate OFF using true K/V comfort cost against true comfort_band
                pass

            elif probe_name == "p6_combo_1235":
                # Combine zero-margin + late-precool + eod-coast
                if not now and self._soon(obs) and not self._free_cooling(obs, temperature):
                    rem = (self.start_hour - hour) % 24.0
                    if rem > 0.25:
                        high = np.full(self.n_zones, float(self.parameters["standby_maximum"]))
                    else:
                        prog = float(np.clip(1.0 - rem / 0.25, 0.0, 1.0))
                        h_raw = self.eco_band[1] + prog * (self.comfort_band[1] - float(self.parameters["comfort_margin"]) - self.eco_band[1])
                        recovery = max(1.0, float(self.parameters["recovery_steps"]))
                        high = np.maximum(h_raw, temperature - np.maximum(temperature - h_raw, 0.0) / recovery)
                if now and not self._released:
                    recovery = max(1.0, float(self.parameters["recovery_steps"]))
                    raw_low = np.where(low > temperature, temperature + recovery * (low - temperature), low)
                    raw_high = np.where(high < temperature, temperature - recovery * (temperature - high), high)
                    if (hour - self.start_hour) % 24.0 >= 1.0:
                        raw_low = np.maximum(raw_low - 0.04, self.comfort_band[0])
                        raw_high = np.minimum(raw_high + 0.04, self.comfort_band[1])
                    rem_end = (self.end_hour - hour) % 24.0
                    if 0.0 < rem_end <= 0.5:
                        frac = 1.0 - rem_end / 0.5
                        shift = 0.35 * (frac ** 1.5)
                        raw_low -= shift
                        raw_high += shift
                    low = np.minimum(raw_low, temperature + np.maximum(raw_low - temperature, 0.0) / recovery)
                    high = np.maximum(raw_high, temperature - np.maximum(temperature - raw_high, 0.0) / recovery)
                    self._last_low = low.copy()

            return low, high, now

        def _lead_band(self, obs, low, temperature):
            if probe_name == "p4_preheat_trim":
                saved = (self.y_safety, self.arrival_lead_hours)
                self.y_safety = 0.55
                self.arrival_lead_hours = 0.25
                try:
                    return super()._lead_band(obs, low, temperature)
                finally:
                    self.y_safety, self.arrival_lead_hours = saved
            return super()._lead_band(obs, low, temperature)

        def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
            if probe_name not in ("p5_true_off_gate", "p6_combo_1235"):
                return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

            # True K/V comfort cost for the OFF-vs-ON decision during occupied hours!
            # Inside [comfort_lo, comfort_hi] violation is ZERO; outside it linear cost is ~50000*(K/V) W/K
            # (with a 2.5x multi-step continuation multiplier for mid-day, decaying to 1.0x near 19:00)
            choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
            if choice["run"] == 0:
                return choice
            obs = getattr(self, "_r2_obs", None)
            if obs is None:
                return choice
            now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
            if not now or self._released:
                return choice
            t, d = temperature[group], free[group]
            off_pred = t + d
            true_viol = np.maximum(self.comfort_band[0] - off_pred, 0.0) + np.maximum(off_pred - self.comfort_band[1], 0.0)
            # True single-step comfort penalty in W_elec units: ~50000 * (K / V) * (v + v^2/5)
            true_cc = 52000.0 * (self.num_ahus / max(self.n_zones, 1))
            rem_end = max(0.0, (self.end_hour - self._hour(obs)) % 24.0)
            # Multi-step multiplier: 1.0 near 19:00, 3.0 earlier in the day
            mult = 1.0 + 2.0 * min(rem_end / 1.0, 1.0)
            off_cost = mult * true_cc * float(np.sum(true_viol + 0.2 * (true_viol ** 2)))

            # Recompute energy cost of chosen ON action
            total_flow = float(np.sum(choice["conductance"]) / self.AIR_CAPACITY)
            inside = float(np.average(t, weights=self.zone_area[group]))
            mixed = choice["recirc"] * inside + (1.0 - choice["recirc"]) * outside
            fan = total_flow * choice["pressure"] * (2.0 - choice["recirc"]) / 0.9
            chiller = total_flow * self.AIR_CAPACITY * max(mixed - float(choice["supply"][0]), 0.0) / 3.5
            gas = float(np.sum(choice["reheat"]))
            weight_e, weight_g = self._energy_weights()
            on_cost = weight_e * (fan + chiller) + weight_g * gas

            if off_cost <= on_cost:
                return {
                    "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": 0.7,
                    "damper": np.full(group.size, self.MIN_DAMPER),
                    "conductance": np.zeros(group.size),
                    "supply": np.full(group.size, mixed),
                    "reheat": np.zeros(group.size),
                }
            return choice

    class ProbeSub(Sub):
        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._impl = ProbeImpl(building_meta_data, action_spec)

    return ProbeSub


def run_one(args):
    probe, scen, steps = args
    ev, env, meta = er.make_env(scen, scen_root=None)
    cls = base_loader.submission_class("mpc") if probe == "mpc" else make_probe_class(probe)
    pol = ev.initialize_policy(cls, meta, env.action_spec())
    total, rows = er.run_episode(env, ev, pol, steps, log=True)
    n = len(rows)
    comf = float(np.mean([-0.6 * r[3] for r in rows]))
    eng = float(np.mean([0.2 * r[4] + 0.2 * r[5] for r in rows]))
    return dict(probe=probe, scen=scen, mean_loss=abs(total) / n, comf=comf, eng=eng, fail=int(pol._failures))


def main():
    steps = 1152  # 4 days: Sun (setback) + Mon (recovery) + Tue + Wed
    probes = ["mpc", "p1_zero_margin", "p2_late_precool", "p3_eod_coast", "p4_preheat_trim", "p5_true_off_gate", "p6_combo_1235"]
    jobs = [(p, sc, steps) for p in probes for sc in SCENS]
    t0 = time.time()
    print(f"Running {len(jobs)} lever probes ({steps} steps = 4 days) across 6 workers...", flush=True)
    with Pool(6) as pool:
        res = pool.map(run_one, jobs)
    print(f"Done in {(time.time()-t0)/60:.1f} min\n")

    by_p = {}
    for r in res:
        by_p.setdefault(r["probe"], {})[r["scen"]] = r

    base_mean = float(np.mean([by_p["mpc"][s]["mean_loss"] for s in SCENS]))
    print(f"{'Probe':18s} | {'MeanLoss':>9s} {'vs_mpc':>10s} {'%':>7s} | " + " | ".join(f"{s.split('/')[-1]:>12s}" for s in SCENS))
    print("-" * 105)
    for p in probes:
        ml = float(np.mean([by_p[p][s]["mean_loss"] for s in SCENS]))
        d = ml - base_mean
        cells = []
        for s in SCENS:
            ds = by_p[p][s]["mean_loss"] - by_p["mpc"][s]["mean_loss"]
            pct = 100.0 * ds / by_p["mpc"][s]["mean_loss"]
            cells.append(f"{pct:+6.2f}%({by_p[p][s]['comf']-by_p['mpc'][s]['comf']:+.4f})")
        print(f"{p:18s} | {ml:9.6f} {d:+10.6f} {100*d/base_mean:+6.2f}% | " + " | ".join(cells))


if __name__ == "__main__":
    main()
