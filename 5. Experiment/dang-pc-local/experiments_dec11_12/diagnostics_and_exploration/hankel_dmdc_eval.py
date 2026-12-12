"""Open-loop multi-step (H = 6, 12, 24 steps = 30m, 1h, 2h) forecast benchmark:
Baseline V5PrechargeClean 1-node+EMA model (M1) vs Online Hankel-DMDc (M_DMDc)
on 4 unseen OOD buildings (10 days = 2,880 steps, seed 42).
"""
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
NB_PATH = Path(r"C:\Users\dat\.gemini\antigravity\brain\b589b0bc-bd8c-47c5-8b45-5818fbd58a04\.user_uploaded\media_1796993772626_3b3f515b.ipynb")
CWD_GIN = r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"
OUT_JSON = Path(__file__).resolve().parent / "hankel_dmdc_results.json"

CASES = [
    ("b961800_fairbanks", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\training\cases\building_961800\fairbanks_blend\config.gin"),
    ("b973300_minneapolis", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973300\minneapolis_blend\config.gin"),
    ("b972800_minneapolis", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_972800\minneapolis_blend\config.gin"),
    ("b973000_denver", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973000\denver_blend\config.gin"),
]


def load_v5_policy():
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


def eval_dmdc_vs_m1(trace, members):
    import numpy as np

    T = len(trace)
    nz = trace[0]["temp"].shape[0]
    area = trace[0]["area"]

    # Map zone -> AHU group
    z_to_ahu = np.zeros(nz, dtype=int)
    for a, grp in enumerate(members):
        for z in grp:
            z_to_ahu[z] = a

    # Online Hankel-DMDc (delay d=3) with forgetting RLS per zone
    # Target: dT_z = T_z[t+1] - T_z[t]
    # Features (dim=9):
    #   [T_z(t)-294, T_z(t)-T_z(t-1), T_z(t-1)-T_z(t-2),
    #    q_hvac_z(t)/(100*area_z), cond_z(t)/area_z,
    #    T_out(t)-T_z(t), T_ahu(t)-T_z(t), mode(t), 1.0]
    dim = 9
    lam = 0.997
    P_rls = np.array([np.eye(dim) * 10.0 for _ in range(nz)])
    W_rls = np.zeros((nz, dim), dtype=float)
    # Initialize W_rls with a gentle physical prior on q_hvac
    W_rls[:, 3] = 0.08  # +100 W/m2 -> ~+0.08 K per 5-min step

    def build_feat(z, T_cur, T_prev1, T_prev2, T_ahu_mean, rec):
        qhvac = (rec["coil"][z] + rec["cond"][z] * (rec["supply"][z] - T_cur)) / max(area[z], 1.0)
        return np.array([
            (T_cur - 294.0) * 0.1,
            T_cur - T_prev1,
            T_prev1 - T_prev2,
            qhvac / 100.0,
            (rec["cond"][z] / max(area[z], 1.0)) * 0.1,
            (rec["out"] - T_cur) * 0.05,
            (T_ahu_mean - T_cur) * 0.1,
            1.0 if rec["mode"] else 0.0,
            1.0,
        ], dtype=float)

    horizons = (6, 12, 24)
    err_m1_all = {h: [] for h in horizons}
    err_dm_all = {h: [] for h in horizons}
    err_m1_morn = {h: [] for h in horizons}
    err_dm_morn = {h: [] for h in horizons}

    # Causal step-by-step RLS update + rollout evaluation after warmup (t >= 288 = 1 day)
    for t in range(3, T - 25):
        # 1. Evaluate multi-step rollout every 6 steps (30 min) starting at t >= 288
        if t >= 288 and (t % 6 == 0) and trace[t]["snap"] is not None:
            snap = trace[t]["snap"]
            is_morn = 3.5 <= trace[t]["hour"] <= 7.0

            # M1 rollout (baseline 1-node + EMA)
            Ta_m1 = snap["seen"].copy()
            M_m1 = snap["mass"].copy()
            g_m1 = snap["gain"]
            coup_m1 = snap["coupling"]
            load_m1 = snap["load"]
            mstep_m1 = snap["mode_step"]
            preds_m1 = []
            for step_i in range(1, 25):
                rec = trace[t + step_i]
                tot = load_m1 + (mstep_m1 if rec["mode"] else 0.0)
                Ta_m1 = (Ta_m1 + g_m1 * (rec["coil"] + rec["cond"] * rec["supply"] + coup_m1 * M_m1 + tot)) / (
                    1.0 + g_m1 * (rec["cond"] + coup_m1)
                )
                M_m1 = M_m1 + 0.022 * (Ta_m1 - M_m1)
                preds_m1.append(Ta_m1.copy())

            # M_DMDc coupled AHU rollout
            T0 = trace[t]["temp"].copy()
            T1 = trace[t - 1]["temp"].copy()
            T2 = trace[t - 2]["temp"].copy()
            preds_dm = []
            for step_i in range(1, 25):
                rec = trace[t + step_i]
                ahu_means = [float(np.mean(T0[grp])) for grp in members if len(grp)]
                T_next = np.empty(nz, dtype=float)
                for z in range(nz):
                    x = build_feat(z, float(T0[z]), float(T1[z]), float(T2[z]), ahu_means[z_to_ahu[z]], rec)
                    dT = float(np.clip(W_rls[z] @ x, -2.5, 2.5))
                    T_next[z] = float(np.clip(T0[z] + dT, 250.0, 325.0))
                T2, T1, T0 = T1, T0, T_next
                preds_dm.append(T0.copy())

            for h in horizons:
                actual_h = trace[t + h]["temp"]
                e1 = preds_m1[h - 1] - actual_h
                ed = preds_dm[h - 1] - actual_h
                err_m1_all[h].extend(e1.tolist())
                err_dm_all[h].extend(ed.tolist())
                if is_morn:
                    err_m1_morn[h].extend(e1.tolist())
                    err_dm_morn[h].extend(ed.tolist())

        # 2. Causal RLS update using transition t -> t+1
        rec_nxt = trace[t + 1]
        T_cur = trace[t]["temp"]
        T_p1 = trace[t - 1]["temp"]
        T_p2 = trace[t - 2]["temp"]
        T_nxt = rec_nxt["temp"]
        ahu_means_now = [float(np.mean(T_cur[grp])) for grp in members if len(grp)]
        for z in range(nz):
            x = build_feat(z, float(T_cur[z]), float(T_p1[z]), float(T_p2[z]), ahu_means_now[z_to_ahu[z]], rec_nxt)
            y = float(T_nxt[z] - T_cur[z])
            if abs(y) > 3.0:
                continue
            P = P_rls[z]
            Px = P @ x
            denom = lam + float(x @ Px)
            k_gain = Px / denom
            err = y - float(W_rls[z] @ x)
            W_rls[z] = W_rls[z] + k_gain * err
            P_rls[z] = (P - np.outer(k_gain, Px)) / lam

    out = {}
    for h in horizons:
        e1 = np.asarray(err_m1_all[h])
        ed = np.asarray(err_dm_all[h])
        e1m = np.asarray(err_m1_morn[h])
        edm = np.asarray(err_dm_morn[h])
        out[f"H{h}"] = {
            "all_rmse_m1": round(float(np.sqrt(np.mean(e1 ** 2))), 4),
            "all_rmse_dmdc": round(float(np.sqrt(np.mean(ed ** 2))), 4),
            "morn_rmse_m1": round(float(np.sqrt(np.mean(e1m ** 2))), 4),
            "morn_rmse_dmdc": round(float(np.sqrt(np.mean(edm ** 2))), 4),
        }
    return out


def run_case(args):
    name, cfg_str, steps, seed = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(CWD_GIN)

    import numpy as np
    from smart_buildings import evaluate as ev

    Base = load_v5_policy()

    class TraceCollector(Base):
        def reset(self):
            super().reset()
            self._trace = []

        def _decide(self, obs):
            action = super()._decide(obs)
            snap = None
            if self.seen is not None and self.mass is not None:
                snap = {
                    "seen": self.seen.copy(),
                    "mass": self.mass.copy(),
                    "gain": self.gain.copy(),
                    "coupling": self.coupling.copy(),
                    "load": self.load.copy(),
                    "mode_step": self.mode_step.copy(),
                }
            rec = self.applied[-2] if len(self.applied) >= 2 else self.applied[-1]
            hour, day = self._clock(obs)
            out_t = float(np.nanmedian([
                self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                for c in self.outside_col if c is not None
            ]))
            reading = np.array([self._kelvin(obs[c], "zone_air_temperature_sensor", 294.0) for c in self.temp_col])
            self._trace.append({
                "temp": reading,
                "cond": rec[0].copy(),
                "supply": rec[1].copy(),
                "coil": rec[2].copy(),
                "mode": bool(rec[3]),
                "out": out_t,
                "hour": float(hour),
                "area": self.area.copy(),
                "snap": snap,
            })
            return action

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(cfg_str)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    policy = ev.initialize_policy(TraceCollector, meta, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    ev.run_policy(env, tracker, policy, steps)
    sim_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    metrics = eval_dmdc_vs_m1(policy._trace, policy.members)
    eval_s = time.perf_counter() - t1
    return {"case": name, "sim_s": round(sim_s, 1), "eval_s": round(eval_s, 1), "metrics": metrics}


if __name__ == "__main__":
    tasks = [(n, p, 2880, 42) for n, p in CASES]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(run_case, tasks))
    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
