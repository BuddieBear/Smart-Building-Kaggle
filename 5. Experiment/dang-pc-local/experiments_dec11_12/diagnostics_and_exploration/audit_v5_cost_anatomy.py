"""Forensic 5-minute reward-cost anatomy of SCE_ArrivalCap_DualZero_V5PrechargeClean
across all 6 unseen OOD validation buildings (1,440 steps = 5 days, seed 42).
Pinpoints exact reward-loss buckets (by phase, boiler standby/precharge, simultaneous
cool+reheat, empty-morning wait, opening hour, closing 90m, and worst regret spikes).
"""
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
OUT_JSON = Path(__file__).resolve().parent / "v5_cost_anatomy_6ood.json"

CASES = [
    ("972800_minn", str(DATA_VAL / "building_972800/minneapolis_blend/config.gin")),
    ("972901_sg2",  str(DATA_VAL / "building_972901/singapore_blend_2/config.gin")),
    ("973000_den",  str(DATA_VAL / "building_973000/denver_blend/config.gin")),
    ("973103_den2", str(DATA_VAL / "building_973103/denver_blend_2/config.gin")),
    ("973200_sg",   str(DATA_VAL / "building_973200/singapore_blend/config.gin")),
    ("973300_minn", str(DATA_VAL / "building_973300/minneapolis_blend/config.gin")),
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


def run_one(args):
    name, cfg_str, steps, seed = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(EXP_CWD)

    import numpy as np
    from smart_buildings import evaluate as ev

    Base = load_v5_base()

    class PhaseLogger(Base):
        def reset(self):
            super().reset()
            self._step_meta = []

        def _decide(self, obs):
            action = super()._decide(obs)
            arr = np.asarray(obs, dtype=float).reshape(-1)
            hour, day = self._clock(obs)
            now = bool(arr[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
            count = float(arr[self.count_col]) if self.count_col is not None else 1.0
            engaged = bool(self._pc_engaged)
            h2s = float(self._pc_h2s)
            elapsed = (hour - self.day_start) % 24.0 if now else -1.0
            if not now:
                if not engaged:
                    phase = "night_idle"
                elif h2s > 1.5:
                    phase = "preheat_early(>1.5h)"
                elif h2s > 0.30:
                    phase = "preheat_mid(0.3-1.5h)"
                else:
                    phase = "preheat_final(<0.3h)"
            else:
                if not engaged:
                    phase = "empty_holiday_off"
                elif count == 0.0 and elapsed < 0.6:
                    phase = "empty_confirm_wait"
                elif elapsed < 1.0:
                    phase = "morn_open_1h(6-7)"
                elif not self.leaving:
                    phase = "morn_mid(7-13)"
                elif hour < self.day_end - 1.5:
                    phase = "aft_leaving(13-17.5)"
                else:
                    phase = "closing_90m(17.5-19)"

            # Detect simultaneous cooling + reheat on any AHU
            rec = self.applied[-1]
            cond, sup, coil = rec[0], rec[1], rec[2]
            reading = np.array([self._kelvin(arr[c], "zone_air_temperature_sensor", 294.0) for c in self.temp_col])
            sim_cool_reheat = False
            for grp in self.members:
                if grp.size and np.any(coil[grp] > 50.0) and np.any((cond[grp] > 0.0) & (sup[grp] < reading[grp] - 2.0)):
                    # Check if AHU cooled air below mixed air? Just flag mixed-mode AHU (both heating & cooling zones)
                    if np.any(coil[grp] > 50.0) and np.any((coil[grp] < 1.0) & (reading[grp] > self.comfort[1] - 0.5)):
                        sim_cool_reheat = True

            self._step_meta.append({
                "phase": phase,
                "hour": round(float(hour), 2),
                "day": int(day),
                "count": float(count) if np.isfinite(count) else -1.0,
                "sim_cr": sim_cool_reheat,
                "min_t": round(float(np.min(reading)) - 273.15, 2),
                "max_t": round(float(np.max(reading)) - 273.15, 2),
            })
            return action

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(cfg_str)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    pol = ev.initialize_policy(PhaseLogger, meta, env.action_spec())
    trk = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    ev.run_policy(env, trk, pol, steps)

    rewards = np.asarray(trk.rewards, dtype=float)
    tot_cost = float(-np.sum(rewards))
    by_phase = {}
    sim_cr_cost = 0.0
    sim_cr_steps = 0
    top_steps = []
    n = min(len(rewards), len(pol._step_meta))
    for i in range(n):
        c = float(-rewards[i])
        m = pol._step_meta[i]
        ph = m["phase"]
        if ph not in by_phase:
            by_phase[ph] = {"steps": 0, "cost": 0.0}
        by_phase[ph]["steps"] += 1
        by_phase[ph]["cost"] += c
        if m["sim_cr"]:
            sim_cr_cost += c
            sim_cr_steps += 1
        top_steps.append((c, i, m["day"], m["hour"], m["phase"], m["count"], m["min_t"], m["max_t"]))

    top_steps.sort(reverse=True)
    phase_pct = {
        k: {"steps": v["steps"], "pct": round(100.0 * v["cost"] / max(tot_cost, 1e-12), 2), "cost": round(v["cost"], 3)}
        for k, v in sorted(by_phase.items(), key=lambda kv: -kv[1]["cost"])
    }
    return {
        "case": name,
        "wall_s": round(time.perf_counter() - t0, 1),
        "score": round(float(-np.mean(rewards)), 6),
        "tot_cost": round(tot_cost, 3),
        "sim_cr_steps": sim_cr_steps,
        "sim_cr_pct": round(100.0 * sim_cr_cost / max(tot_cost, 1e-12), 2),
        "phases": phase_pct,
        "top5_steps": [
            {"cost": round(x[0], 4), "step": x[1], "day": x[2], "hr": x[3], "ph": x[4], "cnt": x[5], "minC": x[6], "maxC": x[7]}
            for x in top_steps[:5]
        ],
    }


if __name__ == "__main__":
    tasks = [(c, p, 1440, 42) for c, p in CASES]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(run_one, tasks))
    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for r in rows:
        print(f"\n=== {r['case']} (score={r['score']}, tot_cost={r['tot_cost']}, sim_cr={r['sim_cr_pct']}%/{r['sim_cr_steps']}st) ===")
        for ph, d in r["phases"].items():
            print(f"  {ph:24s}: {d['pct']:6.2f}% ({d['cost']:6.3f}, {d['steps']:4d} steps)")
        print("  Top3 steps:", r["top5_steps"][:3])
