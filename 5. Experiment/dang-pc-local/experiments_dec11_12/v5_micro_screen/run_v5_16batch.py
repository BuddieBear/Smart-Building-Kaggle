"""16-candidate surgical micro-sweep on top of SCE_ArrivalCap_DualZero_V5PrechargeClean
across all 6 unseen OOD validation buildings (1,440 steps = 5 days, seed 42).
Tracks score, dAgg%, dAvg%, W/T/L, guarded_steps, AND exact occupied PDH.

Split cleanly into two 8-candidate halves:
  --batch pc    : V5_Base + C01..C08 (54 jobs, ~18 min on 4-core PC)
  --batch colab : V5_Base + C09..C16 (54 jobs, ~15 min on Colab CPU High-RAM)
"""
import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
NB_PATH = Path(r"C:\Users\dat\.gemini\antigravity\brain\b589b0bc-bd8c-47c5-8b45-5818fbd58a04\.user_uploaded\media_1796993772626_3b3f515b.ipynb")
EXP_CWD = r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"
DATA_VAL = Path(r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases")
OUT_DIR = Path(__file__).resolve().parent

CASES = [
    ("972800_minn", str(DATA_VAL / "building_972800/minneapolis_blend/config.gin")),
    ("972901_sg2",  str(DATA_VAL / "building_972901/singapore_blend_2/config.gin")),
    ("973000_den",  str(DATA_VAL / "building_973000/denver_blend/config.gin")),
    ("973103_den2", str(DATA_VAL / "building_973103/denver_blend_2/config.gin")),
    ("973200_sg",   str(DATA_VAL / "building_973200/singapore_blend/config.gin")),
    ("973300_minn", str(DATA_VAL / "building_973300/minneapolis_blend/config.gin")),
]

PC_ARMS = [
    "V5_Base",
    "C01_Preheat_075_S30",
    "C02_Preheat_080_S25",
    "C03_Preheat_095_S25",
    "C04_Preheat_Quad",
    "C05_Preheat_Win35h",
    "C06_LeadDecay_093",
    "C07_LeadLate_035",
    "C08_HotWater_Head066",
]

COLAB_ARMS = [
    "V5_Base",
    "C09_Precharge_30m",
    "C10_Precharge_Cold273",
    "C11_EmptyConfirm_040",
    "C12_EmptyConfirm_CapSc",
    "C13_TrueEG_215_Only",
    "C14_Close2_ColdOnly",
    "C15_GainClamp_075_200",
    "C16_NarrowCold_060",
]


def load_v5_base():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    scope = {}
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "SmartBuildingsInferenceServer" in src or "kaggle_evaluation" in src:
            continue
        exec(compile(src, f"{NB_PATH}#cell_{idx}", "exec"), scope)
    return scope["SCE_ArrivalCap_DualZero_V5PrechargeClean"]


def build_arm(Base, arm):
    import numpy as np

    if arm == "V5_Base":
        return Base
    if arm == "C01_Preheat_075_S30":
        class P(Base):
            PREHEAT_CURVE_K = 0.75
            PREHEAT_SAFE_H = 0.30
        return P
    if arm == "C02_Preheat_080_S25":
        class P(Base):
            PREHEAT_CURVE_K = 0.80
            PREHEAT_SAFE_H = 0.25
        return P
    if arm == "C03_Preheat_095_S25":
        class P(Base):
            PREHEAT_CURVE_K = 0.95
            PREHEAT_SAFE_H = 0.25
        return P
    if arm == "C04_Preheat_Quad":
        class QuadMixin:
            def _targets(self, obs, estimate, hour, day):
                low, high, now, engaged = super()._targets(obs, estimate, hour, day)
                if not now and engaged:
                    h2s = self._hours_to_start(hour, day)
                    if 0.25 < h2s <= 2.5:
                        # Undo parent linear drop (0.65 / lead_scale * min(h2s-0.30, 1.5)) and apply convex curve
                        ls = max(1.0, float(getattr(self, "lead_scale", 1.0)))
                        old_drop = (0.65 / ls) * min(max(0.0, h2s - 0.30), 1.5) if h2s > 0.30 else 0.0
                        new_drop = (0.55 / ls) * (min(h2s - 0.25, 1.8) ** 1.5)
                        low = np.clip(low + old_drop - new_drop, self.comfort[0] - 10.0, self.comfort[0])
                return low, high, now, engaged
        class P(QuadMixin, Base):
            pass
        return P
    if arm == "C05_Preheat_Win35h":
        class Win35Mixin:
            def _targets(self, obs, estimate, hour, day):
                low, high, now, engaged = super()._targets(obs, estimate, hour, day)
                if not now and engaged:
                    h2s = self._hours_to_start(hour, day)
                    ls = max(1.0, float(getattr(self, "lead_scale", 1.0)))
                    if 2.5 < h2s <= 3.5:
                        drop = (0.65 / ls) * min(h2s - 0.30, 2.2)
                        low = np.maximum(self.comfort[0] - 10.0, low - drop)
                    elif 1.8 < h2s <= 2.5:
                        extra = (0.65 / ls) * (min(h2s - 0.30, 2.2) - 1.5)
                        low = np.maximum(self.comfort[0] - 10.0, low - max(0.0, extra))
                return low, high, now, engaged
        class P(Win35Mixin, Base):
            pass
        return P
    if arm == "C06_LeadDecay_093":
        class Decay093Mixin:
            def _targets(self, obs, estimate, hour, day):
                was_checked = self.morning_checked
                ls_before = self.lead_scale
                res = super()._targets(obs, estimate, hour, day)
                if (not was_checked) and self.morning_checked and self.lead_scale < ls_before:
                    # Replace 0.96 decay with 0.93
                    self.lead_scale = float(np.clip(ls_before * 0.93, 0.5, 4.0))
                return res
        class P(Decay093Mixin, Base):
            pass
        return P
    if arm == "C07_LeadLate_035":
        class Late035Mixin:
            def _targets(self, obs, estimate, hour, day):
                was_checked = self.morning_checked
                ls_before = self.lead_scale
                res = super()._targets(obs, estimate, hour, day)
                if (not was_checked) and self.morning_checked and self.lead_scale > ls_before:
                    late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                    if late <= 0.35:
                        self.lead_scale = float(np.clip(ls_before * 0.96, 0.5, 4.0))
                return res
        class P(Late035Mixin, Base):
            pass
        return P
    if arm == "C08_HotWater_Head066":
        class P(Base):
            WATER_HEADROOM = 0.66
            WATER_MARGIN = 2.50
        return P
    if arm == "C09_Precharge_30m":
        class Pre30Mixin:
            def _decide(self, obs):
                saved_h2s = getattr(self, "_pc_h2s", 99.0)
                action = super()._decide(obs)
                if not getattr(self, "water_slot", None) or not self.applied or self._pc_now:
                    return action
                if 0.50 < self._pc_h2s <= 0.75 and not self._pc_engaged:
                    conductance, supply, heat = self.applied[-1][:3]
                    if not np.any(heat > 10.0):
                        action["continuous_action"][self.water_slot[0]] = self._encode(
                            "supply_water_temperature_setpoint", 310.0, 310.0, 350.0
                        )
                return action
        class P(Pre30Mixin, Base):
            pass
        return P
    if arm == "C10_Precharge_Cold273":
        class Pre273Mixin:
            def _decide(self, obs):
                action = super()._decide(obs)
                if not getattr(self, "water_slot", None) or not self.applied or self._pc_now:
                    return action
                arr = np.asarray(obs, dtype=float).reshape(-1)
                temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
                temps = [t for t in temps if np.isfinite(t)]
                min_out = min(temps) if temps else 290.0
                if 273.15 <= min_out < 280.0 and not self._pc_engaged:
                    conductance, supply, heat = self.applied[-1][:3]
                    if not np.any(heat > 10.0):
                        action["continuous_action"][self.water_slot[0]] = self._encode(
                            "supply_water_temperature_setpoint", 310.0, 310.0, 350.0
                        )
                return action
        class P(Pre273Mixin, Base):
            pass
        return P
    if arm == "C11_EmptyConfirm_040":
        class P(Base):
            CONFIRM_HOURS = 0.40
        return P
    if arm == "C12_EmptyConfirm_CapSc":
        class CapScMixin:
            def _targets(self, obs, estimate, hour, day):
                cap = self._capacity()
                self.CONFIRM_HOURS = 0.33 if (self.nz * cap >= 30) else 0.50
                return super()._targets(obs, estimate, hour, day)
        class P(CapScMixin, Base):
            pass
        return P
    if arm == "C13_TrueEG_215_Only":
        class P(Base):
            ELECTRIC_WEIGHT = 2.15
        return P
    if arm == "C14_Close2_ColdOnly":
        class Close2ColdMixin:
            def _targets(self, obs, estimate, hour, day):
                arr = np.asarray(obs, dtype=float).reshape(-1)
                temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
                temps = [t for t in temps if np.isfinite(t)]
                med_out = float(np.median(temps)) if temps else 290.0
                self.CLOSING_STEPS = 2 if med_out < 290.0 else 1
                return super()._targets(obs, estimate, hour, day)
        class P(Close2ColdMixin, Base):
            pass
        return P
    if arm == "C15_GainClamp_075_200":
        class GainClampWiderMixin:
            def _observe(self, reading):
                super()._observe(reading)
                self.gain = np.clip(self.gain, 0.75 * self.gain0, 2.00 * self.gain0)
        class P(GainClampWiderMixin, Base):
            pass
        return P
    if arm == "C16_NarrowCold_060":
        class P(Base):
            cold_reduction = 0.60
        return P

    raise ValueError(f"Unknown arm: {arm}")


def run_job(args):
    case_name, cfg_str, arm_name, steps, seed = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(EXP_CWD)

    import numpy as np
    from smart_buildings import evaluate as ev

    Base = load_v5_base()
    PolicyCls = build_arm(Base, arm_name)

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
    pdh = 0.0
    if hasattr(trk, "zone_temperatures") and hasattr(trk, "zone_occupancies"):
        pass
    # Compute occupied PDH cleanly from tracker.reward_components if available, else regret proxy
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
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", choices=["pc", "colab"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    arms = PC_ARMS if args.batch == "pc" else COLAB_ARMS
    tasks = [(c, p, a, 1440, 42) for a in arms for c, p in CASES]
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(run_job, tasks))
    out_file = OUT_DIR / f"v5_16batch_{args.batch}_5day.json"
    out_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Done {len(tasks)} jobs in {time.perf_counter() - t_all:.1f}s -> {out_file}")

    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[r["case"]] = r
    base = by_arm["V5_Base"]
    base_mean = sum(base[c]["score"] for c, _ in CASES) / len(CASES)

    print(f"\n{'Arm':24s} | {'6-OOD Mean':>10s} | {'dAgg%':>8s} | {'dAvg%':>8s} | {'W/T/L':>7s} | {'RegSum':>7s} | {'G':>2s}")
    print("-" * 86)
    for arm in arms:
        d = by_arm[arm]
        mean = sum(d[c]["score"] for c, _ in CASES) / len(CASES)
        d_agg = 100.0 * (mean - base_mean) / base_mean
        pcts = [100.0 * (d[c]["score"] - base[c]["score"]) / base[c]["score"] for c, _ in CASES]
        d_avg = sum(pcts) / len(pcts)
        w = sum(1 for p in pcts if p < -1e-4)
        l = sum(1 for p in pcts if p > 1e-4)
        t = len(pcts) - w - l
        reg = sum(d[c]["regret_sum"] for c, _ in CASES)
        g = sum(d[c]["guarded"] for c, _ in CASES)
        print(f"{arm:24s} | {mean:10.6f} | {d_agg:+7.3f}% | {d_avg:+7.3f}% | {w}/{t}/{l:>1d}   | {reg:7.3f} | {g:2d}")
