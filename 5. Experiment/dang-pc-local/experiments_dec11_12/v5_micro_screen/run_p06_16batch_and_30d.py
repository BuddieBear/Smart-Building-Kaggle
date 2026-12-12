"""Two-stage overnight PC pipeline on top of SCE_ArrivalCap_DualZero_Preheat06 (LB 0.00916):
  Stage 1: 5-day (1,440-step) screen of Preheat06_Base + D01..D16 across 6-Unseen-OOD (102 jobs).
  Stage 2: Automatically promotes all Stage 1 winners passing:
             dAgg% <= -0.10% AND dAvg% <= -0.03% AND guarded == 0
           (up to top 5 by dAgg%) to full 30-day (8,640-step) validation across
           6-Unseen-OOD + fairbanks_1 + fairbanks_8.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
NB_PATH = Path(r"C:\Users\dat\.gemini\antigravity\brain\b589b0bc-bd8c-47c5-8b45-5818fbd58a04\.user_uploaded\media_1796996039696_656d81e6.ipynb")
EXP_CWD = r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"
DATA_VAL = Path(r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases")
TS_DIR = KIT / "smart_buildings" / "training_scenarios"
OUT_DIR = Path(__file__).resolve().parent

OOD6_CASES = [
    ("972800_minn", str(DATA_VAL / "building_972800/minneapolis_blend/config.gin"), EXP_CWD),
    ("972901_sg2",  str(DATA_VAL / "building_972901/singapore_blend_2/config.gin"), EXP_CWD),
    ("973000_den",  str(DATA_VAL / "building_973000/denver_blend/config.gin"), EXP_CWD),
    ("973103_den2", str(DATA_VAL / "building_973103/denver_blend_2/config.gin"), EXP_CWD),
    ("973200_sg",   str(DATA_VAL / "building_973200/singapore_blend/config.gin"), EXP_CWD),
    ("973300_minn", str(DATA_VAL / "building_973300/minneapolis_blend/config.gin"), EXP_CWD),
]

ALL8_CASES = OOD6_CASES + [
    ("fairbanks_1", str(TS_DIR / "building_train_1/fairbanks_1/config.gin"), str(KIT)),
    ("fairbanks_8", str(TS_DIR / "building_train_8/fairbanks_8/config.gin"), str(KIT)),
]

D_ARMS = [
    "P06_Base",
    "D01_GainClamp_070_220",
    "D02_GainClamp_080_220",
    "D03_GainClamp_Low075",
    "D04_Preheat_105_S20",
    "D05_WaterActive_323K",
    "D06_WaterBoost_342K",
    "D07_Preheat_085_S25",
    "D08_Preheat_095_S20",
    "D09_GainRate_0025",
    "D10_DisturbRate_040",
    "D11_MarginSigma_22",
    "D12_MaxMargin_040",
    "D13_EconWin_Start20h",
    "D14_EconProfile_EMA035",
    "D15_DualZero_RhoThr_020",
    "D16_CleanMax_S2MinV_068",
]


def load_p06_base():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    scope = {}
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "SmartBuildingsInferenceServer" in src or "kaggle_evaluation" in src:
            continue
        exec(compile(src, f"{NB_PATH}#cell_{idx}", "exec"), scope)
    return scope["SCE_ArrivalCap_DualZero_Preheat06"]


def build_arm(Base, arm):
    import numpy as np

    if arm == "P06_Base":
        return Base

    if arm == "D01_GainClamp_070_220":
        class M:
            def _observe(self, reading):
                super()._observe(reading)
                self.gain = np.clip(self.gain, 0.70 * self.gain0, 2.20 * self.gain0)
        class P(M, Base): pass
        return P

    if arm == "D02_GainClamp_080_220":
        class M:
            def _observe(self, reading):
                super()._observe(reading)
                self.gain = np.clip(self.gain, 0.80 * self.gain0, 2.20 * self.gain0)
        class P(M, Base): pass
        return P

    if arm == "D03_GainClamp_Low075":
        class M:
            def _observe(self, reading):
                super()._observe(reading)
                self.gain = np.maximum(self.gain, 0.75 * self.gain0)
        class P(M, Base): pass
        return P

    if arm == "D04_Preheat_105_S20":
        class P(Base):
            PREHEAT_CURVE_K = 1.05
            PREHEAT_SAFE_H = 0.20
        return P

    if arm == "D05_WaterActive_323K":
        class P(Base):
            HOT_WATER_ACTIVE = 323.0
        return P

    if arm == "D06_WaterBoost_342K":
        class P(Base):
            HOT_WATER_BOOST = 342.0
        return P

    if arm == "D07_Preheat_085_S25":
        class P(Base):
            PREHEAT_CURVE_K = 0.85
            PREHEAT_SAFE_H = 0.25
        return P

    if arm == "D08_Preheat_095_S20":
        class P(Base):
            PREHEAT_CURVE_K = 0.95
            PREHEAT_SAFE_H = 0.20
        return P

    if arm == "D09_GainRate_0025":
        class P(Base):
            GAIN_RATE = 0.025
        return P

    if arm == "D10_DisturbRate_040":
        class P(Base):
            DISTURBANCE_RATE = 0.40
        return P

    if arm == "D11_MarginSigma_22":
        class P(Base):
            MARGIN_SIGMA = 2.2
        return P

    if arm == "D12_MaxMargin_040":
        class P(Base):
            MAX_MARGIN = 0.40
        return P

    if arm == "D13_EconWin_Start20h":
        class M:
            def _targets(self, obs, estimate, hour, day):
                targets = super()._targets(obs, estimate, hour, day)
                self.store_cooling = (
                    self.day_start - 2.0 <= hour < self.day_end - 4
                    and (targets[2] or self._hours_to_start(hour, day) <= 2.0)
                )
                return targets
        class P(M, Base): pass
        return P

    if arm == "D14_EconProfile_EMA035":
        class M:
            def _targets(self, obs, estimate, hour, day):
                h = int((hour + 1e-5) % 24.0)
                if self.last_hour is not None and h < self.last_hour:
                    active = self.profile_steps >= 6
                    if np.any(active):
                        self.cooling_profile[active] = (
                            0.65 * self.cooling_profile[active]
                            + 0.35 * self.daily_cooling[active] / self.profile_steps[active, None]
                        )
                    self.profile_steps.fill(0)
                    self.daily_cooling.fill(0)
                    self.last_hour = h
                return super()._targets(obs, estimate, hour, day)
        class P(M, Base): pass
        return P

    if arm == "D15_DualZero_RhoThr_020":
        class P(Base):
            RHO_CLEAR_THR = 0.20
        return P

    if arm == "D16_CleanMax_S2MinV_068":
        class P(Base):
            S2_MIN_V = 0.68
        return P

    raise ValueError(f"Unknown arm: {arm}")


def run_job(args):
    case_name, cfg_str, cwd_str, arm_name, steps, seed = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(cwd_str)

    import numpy as np
    from smart_buildings import evaluate as ev

    Base = load_p06_base()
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


def run_stage(tasks, workers, out_file, partial_file, label):
    rows = []
    t_all = time.perf_counter()
    print(f"\n=== {label}: {len(tasks)} jobs (workers={workers}) ===", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_job, t): t for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            partial_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            elapsed = time.perf_counter() - t_all
            print(
                f"[{len(rows):3d}/{len(tasks)}] {r['arm']:24s} | {r['case']:12s} | "
                f"score={r['score']:.6f} | reg={r['regret_sum']:7.3f} | G={r['guarded']} | "
                f"{r['wall_s']}s (total {elapsed/60:.1f}m)",
                flush=True,
            )
    out_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def summarize(rows, cases, arms, base_name="P06_Base"):
    by_arm = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[r["case"]] = r
    base = by_arm[base_name]
    base_mean = sum(base[c]["score"] for c, _, _ in cases) / len(cases)

    summary = []
    print(f"\n{'Arm':24s} | {'Mean':>10s} | {'dAgg%':>8s} | {'dAvg%':>8s} | {'W/T/L':>7s} | {'RegSum':>7s} | {'G':>2s}", flush=True)
    print("-" * 86, flush=True)
    for arm in arms:
        d = by_arm[arm]
        mean = sum(d[c]["score"] for c, _, _ in cases) / len(cases)
        d_agg = 100.0 * (mean - base_mean) / base_mean
        pcts = [100.0 * (d[c]["score"] - base[c]["score"]) / base[c]["score"] for c, _, _ in cases]
        d_avg = sum(pcts) / len(pcts)
        w = sum(1 for p in pcts if p < -1e-4)
        l = sum(1 for p in pcts if p > 1e-4)
        t = len(pcts) - w - l
        reg = sum(d[c]["regret_sum"] for c, _, _ in cases)
        g = sum(d[c]["guarded"] for c, _, _ in cases)
        print(f"{arm:24s} | {mean:10.6f} | {d_agg:+7.3f}% | {d_avg:+7.3f}% | {w}/{t}/{l:>1d}   | {reg:7.3f} | {g:2d}", flush=True)
        summary.append({
            "arm": arm, "mean": mean, "d_agg": d_agg, "d_avg": d_avg,
            "w": w, "t": t, "l": l, "reg_sum": reg, "guarded": g,
        })
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    # Stage 1: 5-day screen on 6-OOD
    t1 = [(c, p, cwd, a, 1440, 42) for a in D_ARMS for c, p, cwd in OOD6_CASES]
    rows1 = run_stage(
        t1, args.workers,
        OUT_DIR / "p06_16batch_5day.json",
        OUT_DIR / "p06_16batch_5day_partial.json",
        "STAGE 1 (5-day 6-OOD)",
    )
    sum1 = summarize(rows1, OOD6_CASES, D_ARMS)

    # Filter winners meeting user's threshold: dAgg <= -0.10% and dAvg <= -0.03% and guarded == 0
    winners = [
        s for s in sum1
        if s["arm"] != "P06_Base"
        and s["d_agg"] <= -0.10
        and s["d_avg"] <= -0.03
        and s["guarded"] == 0
    ]
    winners.sort(key=lambda s: s["d_agg"])
    if len(winners) > 5:
        winners = winners[:5]

    print("\n=== STAGE 1 WINNERS PROMOTED TO 30-DAY VALIDATION ===", flush=True)
    if not winners:
        print("No arm passed (dAgg <= -0.10% and dAvg <= -0.03% and G == 0). Stopping after Stage 1.", flush=True)
        sys.exit(0)
    for w in winners:
        print(f"  PROMOTED: {w['arm']} (dAgg={w['d_agg']:+.3f}%, dAvg={w['d_avg']:+.3f}%, RegSum={w['reg_sum']:.3f})", flush=True)

    # Stage 2: Full 30-day validation on 6-OOD + 2-Fairbanks
    arms2 = ["P06_Base"] + [w["arm"] for w in winners]
    t2 = [(c, p, cwd, a, 8640, 42) for a in arms2 for c, p, cwd in ALL8_CASES]
    rows2 = run_stage(
        t2, args.workers,
        OUT_DIR / "p06_winners_30day.json",
        OUT_DIR / "p06_winners_30day_partial.json",
        "STAGE 2 (30-day 6-OOD + 2-Fairbanks)",
    )
    summarize(rows2, OOD6_CASES, arms2)
    summarize(rows2, ALL8_CASES[-2:], arms2)
    summarize(rows2, ALL8_CASES, arms2)
