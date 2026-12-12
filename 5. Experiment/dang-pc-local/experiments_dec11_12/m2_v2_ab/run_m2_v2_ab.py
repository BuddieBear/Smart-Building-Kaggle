"""30-day (8,640-step, seed 42) A/B runner:
Arm A: SCE_ArrivalCap_DualZero_Preheat06 (LB 0.00916)
Arm B: SCE_Preheat06_M2GrayBox (Passive 2-node Air-Slab Gray-Box per-AHU preheat)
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
NB_PATH = Path(r"C:\Users\dat\.gemini\antigravity\brain\b589b0bc-bd8c-47c5-8b45-5818fbd58a04\.user_uploaded\media_1796996039696_656d81e6.ipynb")
EXP_CWD = r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"
DATA_VAL = Path(r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases")
OUT_DIR = Path(__file__).resolve().parent / "results"

ALL_CASES = {
    "b973300_minneapolis": (str(DATA_VAL / "building_973300/minneapolis_blend/config.gin"), EXP_CWD),
    "b973000_denver": (str(DATA_VAL / "building_973000/denver_blend/config.gin"), EXP_CWD),
    "b972800_minneapolis": (str(DATA_VAL / "building_972800/minneapolis_blend/config.gin"), EXP_CWD),
    "b973103_denver2": (str(DATA_VAL / "building_973103/denver_blend_2/config.gin"), EXP_CWD),
    "fairbanks_1": (str(KIT / "smart_buildings/training_scenarios/building_train_1/fairbanks_1/config.gin"), str(KIT)),
    "fairbanks_8": (str(KIT / "smart_buildings/training_scenarios/building_train_8/fairbanks_8/config.gin"), str(KIT)),
    "b973200_singapore": (str(DATA_VAL / "building_973200/singapore_blend/config.gin"), EXP_CWD),
    "b972901_singapore2": (str(DATA_VAL / "building_972901/singapore_blend_2/config.gin"), EXP_CWD),
}


def load_base_policy():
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


def build_m2_policy(Base):
    import numpy as np

    class M2GrayBoxPreheatMixin:
        """Vectorized 9-model passive 2-node (T_air, T_slab) Gray-Box observer
        with online continuous u_o >= 0 RLS per zone, used ONLY to adapt per-AHU
        morning Pontryagin preheat curve during 0.35 < h2s <= 2.5 h.
        """
        M2_H_GRID = np.array([4.0, 8.0, 14.0])
        M2_A_GRID = np.array([0.012, 0.025, 0.050])

        def reset(self):
            super().reset()
            nz = self.nz
            hh, aa = np.meshgrid(self.M2_H_GRID, self.M2_A_GRID, indexing="ij")
            self._m2_h_pm2 = hh.ravel()   # (9,)
            self._m2_alpha = aa.ravel()   # (9,)
            self._m2_nk = self._m2_h_pm2.size
            self._m2_slab = None          # (nz, 9)
            self._m2_uo_num = np.zeros((nz, self._m2_nk), dtype=float)
            self._m2_uo_den = np.full((nz, self._m2_nk), 50.0, dtype=float)
            self._m2_uo = np.full((nz, self._m2_nk), 1.2 * self.area[:, None], dtype=float)
            self._m2_err_ema = np.full((nz, self._m2_nk), 0.05, dtype=float)
            self._m2_q_off = np.zeros(nz, dtype=float)
            self._m2_q_on = 8.0 * self.area.copy()
            self._m2_q_peak = np.maximum(60.0 * self.area, 2000.0)
            self._m2_out_last = 290.0
            self._m2_steps = 0
            self.stats["m2_preheat_boost_ahu"] = 0
            self.stats["m2_preheat_deep_ahu"] = 0

        def _observe(self, reading):
            super()._observe(reading)
            if self._m2_slab is None:
                self._m2_slab = np.repeat(reading[:, None], self._m2_nk, axis=1)
                return
            if self.seen is None or len(self.applied) < 2:
                return
            # Wait: super()._observe already set self.seen = reading; use self.innovation & applied[-2]
            rec = self.applied[-2]
            c, sup, coil, mode = rec[0], rec[1], rec[2], bool(rec[3])
            g = np.clip(self.gain, 0.6 * self.gain0, 2.0 * self.gain0)  # (nz,)
            az = self.area  # (nz,)
            h_s = az[:, None] * self._m2_h_pm2[None, :]  # (nz, 9)
            u_o = self._m2_uo  # (nz, 9)
            Ts = self._m2_slab  # (nz, 9)
            qb = self._m2_q_on if mode else self._m2_q_off
            # Approximate Ta_prev from reading - innovation (clipped)
            Ta_prev = reading - (self.innovation if self.innovation is not None else 0.0)
            Ta_p = (
                Ta_prev[:, None]
                + g[:, None] * (coil[:, None] + c[:, None] * sup[:, None] + h_s * Ts + u_o * self._m2_out_last + qb[:, None])
            ) / (1.0 + g[:, None] * (c[:, None] + h_s + u_o))
            err = np.clip(reading[:, None] - Ta_p, -2.0, 2.0)

            # Update bank EMA error & passive slab state
            self._m2_err_ema = 0.992 * self._m2_err_ema + 0.008 * (err * err)
            alpha = self._m2_alpha[None, :]
            self._m2_slab = (Ts + alpha * reading[:, None]) / (1.0 + alpha) + 0.08 * err

            # Online continuous u_o >= 0 RLS update
            d_out = self._m2_out_last - reading
            mask_out = np.abs(d_out) > 2.0
            if np.any(mask_out):
                resid_w = (
                    (reading - Ta_prev) / np.maximum(g, 1e-12)
                    - (coil + c * (sup - reading) + qb)
                )[:, None] - h_s * (Ts - reading[:, None])
                lam = 0.997
                m2 = mask_out[:, None]
                self._m2_uo_num = np.where(m2, lam * self._m2_uo_num + d_out[:, None] * resid_w, self._m2_uo_num)
                self._m2_uo_den = np.where(m2, lam * self._m2_uo_den + (d_out * d_out)[:, None], self._m2_uo_den)
                self._m2_uo = np.clip(self._m2_uo_num / np.maximum(self._m2_uo_den, 1e-3), 0.0, 6.0 * az[:, None])

            # Track best-model bias and observed peak heating power
            best_k = np.argmin(self._m2_err_ema, axis=1)
            idx_z = np.arange(self.nz)
            err_best = err[idx_z, best_k]
            stiff_best = (1.0 + g * (c + h_s[idx_z, best_k] + u_o[idx_z, best_k])) / np.maximum(g, 1e-12)
            if mode:
                self._m2_q_on = np.clip(self._m2_q_on + 0.12 * err_best * stiff_best, -10.0 * az, 35.0 * az)
            else:
                self._m2_q_off = np.clip(self._m2_q_off + 0.12 * err_best * stiff_best, -15.0 * az, 15.0 * az)
            q_hvac_obs = coil + c * (sup - reading)
            self._m2_q_peak = np.maximum(0.995 * self._m2_q_peak, q_hvac_obs)
            self._m2_steps += 1

        def _decide(self, obs):
            arr = np.asarray(obs, dtype=float).reshape(-1)
            temps = [self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan) for c in self.outside_col if c is not None]
            temps = [t for t in temps if np.isfinite(t)]
            self._m2_out_last = float(np.median(temps)) if temps else 290.0
            return super()._decide(obs)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if not now and engaged and self._m2_slab is not None and self._m2_steps >= 144:
                h2s = self._hours_to_start(hour, day)
                if self.PREHEAT_SAFE_H < h2s <= 2.5:
                    base_drop = self.PREHEAT_CURVE_K * min(h2s - self.PREHEAT_SAFE_H, 1.5)
                    best_k = np.argmin(self._m2_err_ema, axis=1)
                    idx_z = np.arange(self.nz)
                    g = np.clip(self.gain, 0.6 * self.gain0, 2.0 * self.gain0)
                    h_s = self.area * self._m2_h_pm2[best_k]
                    alpha = self._m2_alpha[best_k]
                    u_o = self._m2_uo[idx_z, best_k]
                    Ts = self._m2_slab[idx_z, best_k]
                    Ta = estimate.copy()
                    n_sim = min(24, max(1, int(round(h2s * 12.0))))
                    # Predict end-of-preheat temperature under realistic bounded heating power
                    q_cap = self._m2_q_peak
                    for _ in range(n_sim):
                        # Power needed to step toward comfort[0] - 0.5*base_drop
                        tgt = self.comfort[0] - 0.5 * base_drop
                        q_need = np.maximum(0.0, (tgt - Ta) / np.maximum(g, 1e-12) - h_s * (Ts - tgt) - u_o * (self._m2_out_last - tgt) - self._m2_q_off)
                        q_use = np.minimum(q_need, q_cap)
                        Ta = (Ta + g * (q_use + h_s * Ts + u_o * self._m2_out_last + self._m2_q_off)) / (1.0 + g * (h_s + u_o))
                        Ts = (Ts + alpha * Ta) / (1.0 + alpha)
                    miss_open = self.comfort[0] - Ta  # > 0 means zone predicted to fall short at opening
                    for grp in self.members:
                        if not grp.size:
                            continue
                        max_miss = float(np.max(miss_open[grp]))
                        if max_miss > 0.10:
                            # Restore preheat target (cancel back-load proportionally) for struggling AHUs
                            restore = min(1.0, max_miss / 0.50)
                            low[grp] = np.minimum(self.comfort[0], low[grp] + restore * base_drop)
                            self.stats["m2_preheat_boost_ahu"] += 1
                        elif max_miss < -0.15:
                            # Plenty of capacity & warm slab: slightly deepen Pontryagin back-load
                            low[grp] = np.maximum(self.comfort[0] - 10.0, low[grp] - 0.25 * min(h2s - self.PREHEAT_SAFE_H, 1.5))
                            self.stats["m2_preheat_deep_ahu"] += 1
            return low, high, now, engaged

    class SCE_Preheat06_M2GrayBox(M2GrayBoxPreheatMixin, Base):
        pass

    return SCE_Preheat06_M2GrayBox


def run_job(args):
    name, arm, steps, seed = args
    cfg_str, work_cwd = ALL_CASES[name]
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(work_cwd)

    import numpy as np
    from smart_buildings import evaluate as ev

    Base = load_base_policy()
    PolicyCls = Base if arm == "A" else build_m2_policy(Base)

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
    res = ev.run_policy(env, trk, pol, steps)
    wall = time.perf_counter() - t0
    score = float(-np.mean(trk.rewards))
    comp = {}
    for row in (trk.reward_components or []):
        for k, v in row.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                comp[k] = comp.get(k, 0.0) + float(v)
    return {
        "case": name,
        "arm": arm,
        "steps": int(res["num_steps"]),
        "wall_s": round(wall, 1),
        "score": score,
        "regret": comp.get("regret_cost", 0.0),
        "elec": comp.get("electricity_energy_cost", 0.0),
        "gas": comp.get("natural_gas_energy_cost", 0.0),
        "carbon": comp.get("carbon_emission_kg", 0.0),
        "guarded": int(pol.stats.get("guarded_steps", 0)),
        "m2_boost": int(pol.stats.get("m2_preheat_boost_ahu", 0)),
        "m2_deep": int(pol.stats.get("m2_preheat_deep_ahu", 0)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="batch1")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [(c, arm, args.steps, args.seed) for c in args.cases for arm in ("A", "B")]
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(4, len(tasks))) as ex:
        rows = list(ex.map(run_job, tasks))
    out_file = OUT_DIR / f"{args.tag}_{args.steps}.json"
    out_file.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Done {len(tasks)} jobs in {time.perf_counter() - t_all:.1f}s -> {out_file}")
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case"], {})[r["arm"]] = r
    for c, pair in by_case.items():
        a, b = pair["A"], pair["B"]
        pct = 100.0 * (b["score"] - a["score"]) / a["score"]
        print(f"{c:22s} | A={a['score']:.7f} | B={b['score']:.7f} | {pct:+.4f}% | boost={b['m2_boost']} deep={b['m2_deep']}")
