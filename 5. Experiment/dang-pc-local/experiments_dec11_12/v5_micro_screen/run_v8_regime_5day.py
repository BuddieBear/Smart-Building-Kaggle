"""5-day (1,440-step, seed 42) test of RegimeHBD ported onto SCE_ArrivalCap_DualZero_V8Champion (sce-v8.ipynb).
Cases (4): fairbanks_1, 973300_minn (cold), 973000_den, 973200_sg (mild).
Arms (3):
  - V8_Base
  - V8_RegimeHBD_Full    : exact 23-constant mild/cold REGIME_PARAMS from une-vie-viber.ipynb
  - V8_RegimeHBD_ObsOnly : only switches observer/margin/water/electric knobs (preserves V8 preheat/empty/comfort)
"""
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
NB_V8 = Path(r"C:\Users\dat\.gemini\antigravity\brain\b589b0bc-bd8c-47c5-8b45-5818fbd58a04\.user_uploaded\media_1797032869344_f0b6effc.ipynb")
EXP_CWD = r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"
DATA_VAL = Path(r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases")
TS_DIR = KIT / "smart_buildings" / "training_scenarios"
OUT_DIR = Path(__file__).resolve().parent

CASES = [
    ("fairbanks_1", str(TS_DIR / "building_train_1/fairbanks_1/config.gin"), str(KIT)),
    ("973300_minn", str(DATA_VAL / "building_973300/minneapolis_blend/config.gin"), EXP_CWD),
    ("973000_den",  str(DATA_VAL / "building_973000/denver_blend/config.gin"), EXP_CWD),
    ("973200_sg",   str(DATA_VAL / "building_973200/singapore_blend/config.gin"), EXP_CWD),
]

REGIME_PARAMS = {
    "cold": {
        "BASE_MARGIN": 0.0,
        "COMFORT_W_PER_K": 34146.45207138393,
        "DISTURBANCE_RATE": 0.8470960704817884,
        "ELECTRIC_WEIGHT": 2.2324403158352517,
        "EMPTY_CONFIRM_HOURS": 0.25,
        "GAIN_RATE": 0.043431718316063114,
        "GAIN_STEP_W_PER_M2": 6.289992966766509,
        "HOT_WATER_ACTIVE": 319.85197276668424,
        "HOT_WATER_BOOST": 350.0,
        "HOT_WATER_IDLE": 313.5136189691242,
        "LEAD_BASE_HOURS": 0.2,
        "LEAD_HOURS_PER_K": 0.11,
        "LEAD_MAX_HOURS": 3.0,
        "LEAD_MIN_HOURS": 0.5,
        "MARGIN_SIGMA": 1.3727398620470603,
        "MASS_RATE": 0.025952373733113678,
        "MASS_W_PER_M2K": 12.469445627915878,
        "MAX_MARGIN": 0.36608535682345944,
        "OCC_RELEASE_COLD": 7.1495120412468705,
        "OCC_RELEASE_WARM": 10.46399271245116,
        "SETBACK_COLD": 13.196069061652349,
        "SETBACK_WARM": 12.41439924287902,
        "ZONE_J_PER_M2K": 3892.270160151098,
    },
    "mild": {
        "BASE_MARGIN": 0.03352344075714655,
        "COMFORT_W_PER_K": 22267.832256011687,
        "DISTURBANCE_RATE": 0.9,
        "ELECTRIC_WEIGHT": 2.166454871978498,
        "EMPTY_CONFIRM_HOURS": 0.25,
        "GAIN_RATE": 0.008392531360651647,
        "GAIN_STEP_W_PER_M2": 8.315128089838183,
        "HOT_WATER_ACTIVE": 320.29590406739175,
        "HOT_WATER_BOOST": 350.0,
        "HOT_WATER_IDLE": 314.0788008954194,
        "LEAD_BASE_HOURS": 0.11728666154540417,
        "LEAD_HOURS_PER_K": 0.0,
        "LEAD_MAX_HOURS": 5.155940450426034,
        "LEAD_MIN_HOURS": 0.8295463262533156,
        "MARGIN_SIGMA": 0.0,
        "MASS_RATE": 0.023169262990708716,
        "MASS_W_PER_M2K": 11.067091598692572,
        "MAX_MARGIN": 0.491238045042086,
        "OCC_RELEASE_COLD": 6.635192342922891,
        "OCC_RELEASE_WARM": 9.460884594589265,
        "SETBACK_COLD": 15.119873286803367,
        "SETBACK_WARM": 11.084937298057588,
        "ZONE_J_PER_M2K": 3703.086442223085,
    },
    "hysteresis_k": 4.0,
    "tau_hours": 24.0,
    "threshold_c": -16.0,
}

OBS_ONLY_KEYS = {
    "BASE_MARGIN", "ELECTRIC_WEIGHT", "GAIN_RATE", "HOT_WATER_ACTIVE",
    "HOT_WATER_IDLE", "MARGIN_SIGMA", "MAX_MARGIN",
}


def load_v8_base():
    nb = json.loads(NB_V8.read_text(encoding="utf-8"))
    scope = {}
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "SmartBuildingsInferenceServer" in src or "kaggle_evaluation" in src:
            continue
        exec(compile(src, f"{NB_V8}#cell_{idx}", "exec"), scope)
    return scope["SCE_ArrivalCap_DualZero_V8Champion"]


def make_regime_cls(Base, keys_subset=None):
    import numpy as np

    defaults = {k: float(getattr(Base, k)) for k in REGIME_PARAMS["cold"].keys()}
    mild_set = {k: v for k, v in REGIME_PARAMS["mild"].items() if keys_subset is None or k in keys_subset}
    cold_set = {k: v for k, v in REGIME_PARAMS["cold"].items() if keys_subset is None or k in keys_subset}
    sets = {"mild": mild_set, "cold": cold_set}

    class RegimeMixin:
        def reset(self):
            self._reg_defaults = defaults
            self._reg_sets = sets
            self._reg_threshold_k = 273.15 + REGIME_PARAMS["threshold_c"]
            self._reg_hyst_k = REGIME_PARAMS["hysteresis_k"]
            self._reg_alpha = 1.0 / max(1.0, REGIME_PARAMS["tau_hours"] * 12.0)
            self._reg_outside_ema = None
            self._reg_name = "mild"
            self._reg_switches = 0
            self._reg_steps = {"mild": 0, "cold": 0}
            self._set_regime_constants("mild")
            super().reset()

        def _set_regime_constants(self, regime):
            for k, v in self._reg_sets[regime].items():
                if v != self._reg_defaults[k]:
                    setattr(self, k, v)
                elif k in vars(self):
                    delattr(self, k)

        def _switch_regime(self, regime):
            old_zone_j = self.ZONE_J_PER_M2K
            self._set_regime_constants(regime)
            self._reg_name = regime
            self._reg_switches += 1
            if self.ZONE_J_PER_M2K != old_zone_j:
                ratio = old_zone_j / self.ZONE_J_PER_M2K
                self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
                self.gain = np.clip(self.gain * ratio, 0.60 * self.gain0, 1.80 * self.gain0)
            self.coupling = self.MASS_W_PER_M2K * self.area

        def _decide(self, obs):
            arr = np.asarray(obs, dtype=float).reshape(-1)
            temps = [
                self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan)
                for c in self.outside_col if c is not None
            ]
            temps = [t for t in temps if np.isfinite(t)]
            if temps:
                now = float(np.mean(temps))
                first = self._reg_outside_ema is None
                self._reg_outside_ema = now if first else self._reg_outside_ema + self._reg_alpha * (now - self._reg_outside_ema)
                half = 0.5 * self._reg_hyst_k
                if first:
                    target = "cold" if self._reg_outside_ema < self._reg_threshold_k else "mild"
                elif self._reg_name == "mild" and self._reg_outside_ema < self._reg_threshold_k - half:
                    target = "cold"
                elif self._reg_name == "cold" and self._reg_outside_ema > self._reg_threshold_k + half:
                    target = "mild"
                else:
                    target = self._reg_name
                if target != self._reg_name:
                    self._switch_regime(target)
            self._reg_steps[self._reg_name] += 1
            return super()._decide(obs)

    class P(RegimeMixin, Base):
        pass

    return P


def run_job(args):
    case_name, cfg_str, cwd_str, arm_name, steps, seed = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(cwd_str)

    import numpy as np
    from smart_buildings import evaluate as ev

    Base = load_v8_base()
    if arm_name == "V8_Base":
        PolicyCls = Base
    elif arm_name == "V8_RegimeHBD_Full":
        PolicyCls = make_regime_cls(Base, keys_subset=None)
    elif arm_name == "V8_RegimeHBD_ObsOnly":
        PolicyCls = make_regime_cls(Base, keys_subset=OBS_ONLY_KEYS)
    else:
        raise ValueError(arm_name)

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(cfg_str)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    pol = ev.initialize_policy(PolicyCls, meta, env.action_spec())
    trk = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    ev.run_policy(env, trk, pol, steps)
    wall = time.perf_counter() - t0
    score = float(-np.mean(trk.rewards))

    regret_sum = 0.0
    for row in (trk.reward_components or []):
        v = row.get("normalized_productivity_regret", 0.0)
        if isinstance(v, (int, float)) and math.isfinite(v):
            regret_sum += float(-v)

    return {
        "case": case_name,
        "arm": arm_name,
        "score": score,
        "regret_sum": round(regret_sum, 4),
        "wall_s": round(wall, 1),
        "guarded": int(pol.stats.get("guarded_steps", 0)),
        "cold_steps": getattr(pol, "_reg_steps", {}).get("cold", 0),
        "switches": getattr(pol, "_reg_switches", 0),
    }


if __name__ == "__main__":
    arms = ["V8_Base", "V8_RegimeHBD_Full", "V8_RegimeHBD_ObsOnly"]
    tasks = [(c, p, cwd, a, 1440, 42) for a in arms for c, p, cwd in CASES]
    rows = []
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(run_job, t): t for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            print(
                f"[{len(rows):2d}/{len(tasks)}] {r['arm']:22s} | {r['case']:12s} | "
                f"score={r['score']:.6f} | reg={r['regret_sum']:6.3f} | "
                f"cold={r['cold_steps']:4d} sw={r['switches']} | G={r['guarded']} | {r['wall_s']}s",
                flush=True,
            )

    out_file = OUT_DIR / "v8_regimehbd_5day.json"
    out_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[r["case"]] = r
    base = by_arm["V8_Base"]
    base_mean = sum(base[c]["score"] for c, _, _ in CASES) / len(CASES)

    print(f"\n{'Arm':22s} | {'Mean':>10s} | {'dAgg%':>8s} | {'dAvg%':>8s} | {'W/T/L':>7s} | {'RegSum':>7s} | {'G':>2s}", flush=True)
    print("-" * 82, flush=True)
    for arm in arms:
        d = by_arm[arm]
        mean = sum(d[c]["score"] for c, _, _ in CASES) / len(CASES)
        d_agg = 100.0 * (mean - base_mean) / base_mean
        pcts = [100.0 * (d[c]["score"] - base[c]["score"]) / base[c]["score"] for c, _, _ in CASES]
        d_avg = sum(pcts) / len(pcts)
        w = sum(1 for p in pcts if p < -1e-4)
        l = sum(1 for p in pcts if p > 1e-4)
        t = len(pcts) - w - l
        reg = sum(d[c]["regret_sum"] for c, _, _ in CASES)
        g = sum(d[c]["guarded"] for c, _, _ in CASES)
        print(f"{arm:22s} | {mean:10.6f} | {d_agg:+7.3f}% | {d_avg:+7.3f}% | {w}/{t}/{l:>1d}   | {reg:7.3f} | {g:2d}", flush=True)

    print("\nPer-case:", flush=True)
    for c, _, _ in CASES:
        b = base[c]["score"]
        p1 = 100.0 * (by_arm["V8_RegimeHBD_Full"][c]["score"] - b) / b
        p2 = 100.0 * (by_arm["V8_RegimeHBD_ObsOnly"][c]["score"] - b) / b
        print(f"  {c:12s} (base={b:.6f}): Full={p1:+.3f}% | ObsOnly={p2:+.3f}%", flush=True)
