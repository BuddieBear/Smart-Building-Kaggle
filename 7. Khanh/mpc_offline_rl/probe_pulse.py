"""Fast physics verification of the Thermal-Battery Pulse/Charge-Coast hypothesis inside [c_lo, c_hi]
on TRAINING buildings ONLY (building_train_4 & building_train_5).

Core insight:
  Every step an AHU runs ON (run=1), minimum damper (10%), minimum pressure (200 Pa),
  and mandatory 30% outside-air intake impose a LARGE FIXED OVERHEAD (OA heating/cooling + fan).
  A 1-step myopic MPC sits glued at the band edge and runs ON on ~98% of occupied steps!
  Charging zones slightly INSIDE the 4 K comfort band when ON and turning the AHU OFF (run=0)
  while zones coast eliminates huge amounts of 30% OA infiltration & fan energy with ZERO comfort loss!
"""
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
    "building_train_5/atlanta_6",
    "building_train_5/fairbanks_5",
]


def make_pulse_class(cool_depth: float, heat_depth: float, use_true_off: bool = False):
    ns = base_loader.build("mpc")
    Base = ns["ArrivalFeedbackPolicy"]
    Sub = ns["SubmissionPolicy"]

    class PulseImpl(Base):
        def reset(self):
            super().reset()
            self._pulse_mode = np.zeros(len(self.groups), dtype=int)  # 0=idle/coast, -1=cool_charge, +1=heat_charge

        def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
            # Identify group index
            g_idx = 0
            for idx, grp in enumerate(self.groups):
                if grp.size == group.size and np.array_equal(grp, group):
                    g_idx = idx
                    break

            obs = getattr(self, "_r2_obs", None)
            now = bool(obs[self.comfort_now_index] > 0.5) if (obs is not None and self.comfort_now_index is not None) else False
            if not now or self._released:
                self._pulse_mode[g_idx] = 0
                return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

            t, d, lo, hi = temperature[group], free[group], low[group], high[group]
            off_pred = t + d
            need_cool = bool(np.any(off_pred > hi))
            need_heat = bool(np.any(off_pred < lo))

            # Hysteresis state machine inside the comfort band!
            # Only charge during cooling if not heating, and only charge during heating if not cooling
            # Also don't charge in the last 15 min of comfort day (wasted after 19:00!)
            rem_end = max(0.0, (self.end_hour - self._hour(obs)) % 24.0) if obs is not None else 1.0
            can_charge = rem_end > 0.25

            mode = int(self._pulse_mode[g_idx])
            if need_cool and not need_heat and cool_depth > 0.0 and can_charge:
                mode = -1
            elif need_heat and not need_cool and heat_depth > 0.0 and can_charge:
                mode = 1
            elif mode == -1:
                # Stop cool-charging once all zones are below (hi - cool_depth) or any zone nears lo
                if np.all(off_pred <= hi - cool_depth) or np.any(off_pred < lo + 0.5) or not can_charge:
                    mode = 0
            elif mode == 1:
                # Stop heat-charging once all zones are above (lo + heat_depth) or any zone nears hi
                if np.all(off_pred >= lo + heat_depth) or np.any(off_pred > hi - 0.5) or not can_charge:
                    mode = 0
            self._pulse_mode[g_idx] = mode

            if mode == 0:
                return super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)

            # Modify target band ONLY for this AHU group during its charge pulse
            lo_mod = low.copy()
            hi_mod = high.copy()
            if mode == -1:
                # Pull high down by cool_depth (clamped safely above lo + 0.8 K)
                hi_mod[group] = np.maximum(hi - cool_depth, lo + 0.8)
            elif mode == 1:
                # Push low up by heat_depth (clamped safely below hi - 0.8 K)
                lo_mod[group] = np.minimum(lo + heat_depth, hi - 0.8)
            return super()._choose_ahu(group, temperature, free, lo_mod, hi_mod, max_flow, outside, water)

    class PulseSub(Sub):
        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            self._impl = PulseImpl(building_meta_data, action_spec)

    return PulseSub


def run_one(args):
    name, cd, hd, scen, steps = args
    ev, env, meta = er.make_env(scen, scen_root=None)
    cls = base_loader.submission_class("mpc") if name == "mpc" else make_pulse_class(cd, hd)
    pol = ev.initialize_policy(cls, meta, env.action_spec())
    K = len(pol._impl.groups)
    on_cnt = 0
    tot_cnt = 0

    def hook(env_, rew_):
        nonlocal on_cnt, tot_cnt
        act = pol._impl.last_action
        if act is not None:
            on_cnt += float(np.mean(act["discrete_action"][:K]))
            tot_cnt += 1

    total, rows = er.run_episode(env, ev, pol, steps, log=True, on_step=hook)
    n = len(rows)
    comf = float(np.mean([-0.6 * r[3] for r in rows]))
    eng = float(np.mean([0.2 * r[4] + 0.2 * r[5] for r in rows]))
    return dict(name=name, scen=scen, mean_loss=abs(total) / n, comf=comf, eng=eng,
                ahu_on=on_cnt / max(tot_cnt, 1), fail=int(pol._failures))


def main():
    steps = 864  # 3 days (Sun setback + Mon recovery + Tue steady)
    cfgs = [
        ("mpc", 0.0, 0.0),
        ("pulse_0.3K", 0.3, 0.3),
        ("pulse_0.6K", 0.6, 0.6),
        ("pulse_1.0K", 1.0, 1.0),
        ("pulse_1.5K", 1.5, 1.5),
    ]
    jobs = [(nm, cd, hd, sc, steps) for (nm, cd, hd) in cfgs for sc in SCENS]
    t0 = time.time()
    print(f"Testing thermal-battery charge/coast ({len(jobs)} jobs, {steps} steps) on 6 workers...", flush=True)
    with Pool(6) as p:
        res = p.map(run_one, jobs)
    print(f"Done in {(time.time()-t0)/60:.1f} min\n")

    by_n = {}
    for r in res:
        by_n.setdefault(r["name"], {})[r["scen"]] = r

    base_ml = float(np.mean([by_n["mpc"][s]["mean_loss"] for s in SCENS]))
    print(f"{'Config':14s} | {'MeanLoss':>9s} {'vs_mpc':>10s} {'%':>7s} {'AHUon':>6s} | " + " | ".join(f"{s.split('/')[-1]:>16s}" for s in SCENS))
    print("-" * 120)
    for nm, _, _ in cfgs:
        ml = float(np.mean([by_n[nm][s]["mean_loss"] for s in SCENS]))
        on = float(np.mean([by_n[nm][s]["ahu_on"] for s in SCENS]))
        d = ml - base_ml
        cells = []
        for s in SCENS:
            ds = by_n[nm][s]["mean_loss"] - by_n["mpc"][s]["mean_loss"]
            pct = 100.0 * ds / by_n["mpc"][s]["mean_loss"]
            cells.append(f"{pct:+6.2f}%(on{by_n[nm][s]['ahu_on']:.2f})")
        print(f"{nm:14s} | {ml:9.6f} {d:+10.6f} {100*d/base_ml:+6.2f}% {on:6.3f} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
