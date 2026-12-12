"""Fast 2-day (576-step) probe of:
  1. Pre-cooling optimum start (replacing Wu's 1-hour 05:00 comfort_mode_soon cooling ramp with direct start at rem <= H_cool)
  2. Pre-heating optimum start without premature Wu 05:00 ramp for warm AHUs
  3. Residual drift / gain & margin effects
Strictly on TRAINING scenarios (building_train_2, 4, 5) — NEVER touches held-out 1, 7, 8!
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
    "building_train_4/singapore_3",
    "building_train_4/denver_2",
    "building_train_2/phoenix_6",
    "building_train_2/fairbanks_2",
]


def make_cls(cfg_name: str):
    ns = base_loader.build("mpc")
    Base = ns["ArrivalFeedbackPolicy"]
    Sub = ns["SubmissionPolicy"]

    class OptProbeImpl(Base):
        def _band(self, obs, temperature):
            low, high, now = super()._band(obs, temperature)
            hour = self._hour(obs)
            rem = (self.start_hour - hour) % 24.0

            # Replace Wu's 1.0h (05:00-06:00) non-free pre-cooling ramp with sharp optimum start at H_cool!
            if cfg_name.startswith("precool_") and (not now) and self._soon(obs) and not self._free_cooling(obs, temperature):
                h_cool = float(cfg_name.split("_")[1])
                if rem > h_cool + 1e-6:
                    high = np.full(self.n_zones, float(self.parameters["standby_maximum"]))
                else:
                    # Direct pull-down to comfort_hi - margin (NO slow eco_hi ramp!)
                    target_hi = np.full(self.n_zones, self.comfort_band[1] - float(self.parameters["comfort_margin"]))
                    high = np.minimum(high, target_hi)

            # Drop Wu's 1.0h 05:00 heating ramp for warm AHUs (wait until H_heat before 06:00, then direct target!)
            if cfg_name.startswith("preheat_") and (not now) and self._soon(obs) and self._comfort_day(obs, False):
                h_heat = float(cfg_name.split("_")[1])
                base_sb = self._night_lift(obs, self._standby_band(temperature)[0], temperature)
                full_lo = self.comfort_band[0] + float(self.parameters["comfort_margin"]) * self._size_w_margin
                for i, group in enumerate(self.groups):
                    if not group.size:
                        continue
                    # Only override groups that CtrlY did NOT already start early
                    y_on = self._y_started is not None and bool(self._y_started[i])
                    if y_on:
                        continue
                    if rem > h_heat + 1e-6:
                        low[group] = base_sb[group]
                    else:
                        low[group] = np.maximum(low[group], full_lo[group])
                self._last_low = low.copy()

            # Check adaptive margin = 0 on settled cooling/heating (only when inside band, never exceed band)
            if cfg_name == "margin_full_relax":
                if now and not self._released and (hour - self.start_hour) % 24.0 >= 0.5:
                    # Relax all the way to 0.00 K margin when settled!
                    pass

            # Check disabling Wu's residual ensemble (alpha=0) vs keeping it
            return low, high, now

    class OptProbeSub(Sub):
        def __init__(self, building_meta_data, action_spec):
            super().__init__(building_meta_data, action_spec)
            impl = OptProbeImpl(building_meta_data, action_spec)
            if cfg_name == "no_wu_residual":
                impl.alpha = 0.0
            elif cfg_name == "margin_0.00":
                impl.parameters["comfort_margin"] = 0.0
                impl.margin_relax_max = 0.0
            elif cfg_name == "margin_0.02":
                impl.parameters["comfort_margin"] = 0.02
                impl.margin_relax_max = 0.02
            elif cfg_name == "margin_0.04":
                impl.parameters["comfort_margin"] = 0.04
                impl.margin_relax_max = 0.04
            self._impl = impl

    return OptProbeSub


def run_one(args):
    cfg, scen, steps = args
    ev, env, meta = er.make_env(scen, scen_root=None)
    cls = base_loader.submission_class("mpc") if cfg == "mpc" else make_cls(cfg)
    pol = ev.initialize_policy(cls, meta, env.action_spec())
    total, rows = er.run_episode(env, ev, pol, steps, log=True)
    n = len(rows)
    comf = float(np.mean([-0.6 * r[3] for r in rows]))
    eng = float(np.mean([0.2 * r[4] + 0.2 * r[5] for r in rows]))
    return dict(cfg=cfg, scen=scen, mean_loss=abs(total) / n, comf=comf, eng=eng)


def main():
    steps = 576  # 2 days (Sun setback + full Mon)
    cfgs = [
        "mpc",
        "precool_0.50",
        "precool_0.33",
        "precool_0.25",
        "precool_0.17",
        "preheat_0.50",
        "preheat_0.33",
        "margin_0.00",
        "no_wu_residual",
    ]
    jobs = [(c, sc, steps) for c in cfgs for sc in SCENS]
    t0 = time.time()
    print(f"Running {len(jobs)} fast 2-day probes across 6 workers...", flush=True)
    with Pool(6) as p:
        res = p.map(run_one, jobs)
    print(f"Done in {(time.time()-t0)/60:.1f} min\n")

    by_c = {}
    for r in res:
        by_c.setdefault(r["cfg"], {})[r["scen"]] = r

    base_ml = float(np.mean([by_c["mpc"][s]["mean_loss"] for s in SCENS]))
    print(f"{'Config':16s} | {'MeanLoss':>9s} {'%vs_mpc':>8s} | " + " | ".join(f"{s.split('/')[-1]:>14s}" for s in SCENS))
    print("-" * 116)
    for c in cfgs:
        ml = float(np.mean([by_c[c][s]["mean_loss"] for s in SCENS]))
        cells = []
        for s in SCENS:
            ds = by_c[c][s]["mean_loss"] - by_c["mpc"][s]["mean_loss"]
            pct = 100.0 * ds / by_c["mpc"][s]["mean_loss"]
            dc = by_c[c][s]["comf"] - by_c["mpc"][s]["comf"]
            cells.append(f"{pct:+6.2f}%({dc:+.4f})")
        print(f"{c:16s} | {ml:9.6f} {100*(ml-base_ml)/base_ml:+7.2f}% | " + " | ".join(cells))


if __name__ == "__main__":
    main()
