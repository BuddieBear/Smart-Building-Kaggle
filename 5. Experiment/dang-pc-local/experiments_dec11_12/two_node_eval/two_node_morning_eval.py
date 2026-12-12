"""Open-loop morning trajectory comparison (no control changes):
Baseline 1-node/EMA model (M1) vs 2-node Air-Slab Kalman/RLS model (M2)
on 4 unseen OOD buildings (10 days = 2,880 steps, seed 42).

Answers Codex's single question:
"Using the exact actual morning heating command sequence, does the 2-node
air-slab model predict more accurately which rooms fail to warm up in time
at day_start and during the first occupied hour?"
"""
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
NB_PATH = Path(r"D:\chatbot\Smart-Building-Kaggle\3. Our Solutions\SCE_ArrivalCap_DualZero_Preheat06 - Kaggle submission.ipynb")
CWD_GIN = r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"
OUT_JSON = Path(__file__).resolve().parent / "two_node_morning_results.json"

CASES = [
    ("b961800_fairbanks", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\training\cases\building_961800\fairbanks_blend\config.gin"),
    ("b973300_minneapolis", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973300\minneapolis_blend\config.gin"),
    ("b972800_minneapolis", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_972800\minneapolis_blend\config.gin"),
    ("b973000_denver", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973000\denver_blend\config.gin"),
]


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


def fit_2node_and_eval(trace):
    """Fit per-zone 2-node (T_air, T_slab) dynamics causally on past days and
    evaluate open-loop morning rollouts vs Baseline M1.

    Physical 2-node model per zone z:
      T_air[t+1] = (T_air[t] + g_a*(q_hvac[t] + h_s*T_slab[t] + u_o*T_out[t] + q_int[mode]))
                   / (1 + g_a*(h_s + u_o))
      T_slab[t+1] = (T_slab[t] + alpha_s * T_air[t]) / (1 + alpha_s)
    where:
      g_a = gain0 (or learned gain), h_s = coupling_s, u_o = envelope UA,
      alpha_s = dt * h_s / C_slab (fitted per-zone from prior steps via grid/RLS).
    """
    import numpy as np

    T = len(trace)
    nz = trace[0]["temp"].shape[0]
    area = trace[0]["area"]
    gain0 = trace[0]["gain0"]
    comfort_low = trace[0]["comfort_low"]

    # Causal per-zone 2-node online parameter search over a compact physical grid
    # updated at the end of each day (00:00) using all prior days' 1-step residuals
    # (plus a 2-state Kalman filter for (T_air, T_slab) state estimation).
    # Grid of (u_o_per_m2, h_s_per_m2, alpha_s):
    u_grid = np.array([1.0, 2.0, 3.5, 5.5])       # W/(m2*K) envelope UA
    h_grid = np.array([4.0, 8.0, 14.0])           # W/(m2*K) air-slab coupling
    a_grid = np.array([0.010, 0.025, 0.055])      # slab rate per 5-min step

    # Default initial params per zone = baseline-like (u=2.0, h=8.0, alpha=0.022)
    z_params = [(2.0, 8.0, 0.022) for _ in range(nz)]

    def rollout_m2_zone(z, t0, t_end, T_air0, T_slab0, u_pm2, h_pm2, alpha, q_bias_off, q_bias_on):
        g = float(gain0[z])
        u_o = u_pm2 * float(area[z])
        h_s = h_pm2 * float(area[z])
        Ta = float(T_air0)
        Ts = float(T_slab0)
        preds = []
        for t in range(t0 + 1, t_end + 1):
            if t >= len(trace):
                break
            rec = trace[t]
            c = float(rec["cond"][z])
            sup = float(rec["supply"][z])
            coil = float(rec["coil"][z])
            q_int = float(q_bias_on if rec["mode"] else q_bias_off)
            Ta_next = (Ta + g * (coil + c * sup + h_s * Ts + u_o * float(rec["out"]) + q_int)) / (
                1.0 + g * (c + h_s + u_o)
            )
            Ts_next = (Ts + alpha * Ta_next) / (1.0 + alpha)
            Ta, Ts = Ta_next, Ts_next
            preds.append(Ta)
        return np.array(preds, dtype=float)

    def rollout_m1_zone(z, t0, t_end, snap):
        Ta = float(snap["seen"][z])
        M = float(snap["mass"][z])
        g = float(snap["gain"][z])
        coup = float(snap["coupling"][z])
        load_base = float(snap["load"][z])
        mstep = float(snap["mode_step"][z])
        preds = []
        for t in range(t0 + 1, t_end + 1):
            if t >= len(trace):
                break
            rec = trace[t]
            c = float(rec["cond"][z])
            sup = float(rec["supply"][z])
            coil = float(rec["coil"][z])
            tot_load = load_base + (mstep if rec["mode"] else 0.0)
            Ta = (Ta + g * (coil + c * sup + coup * M + tot_load)) / (1.0 + g * (c + coup))
            M = M + 0.022 * (Ta - M)
            preds.append(Ta)
        return np.array(preds, dtype=float)

    # Track causal Kalman-like slab state per zone step-by-step
    T_slab_est = trace[0]["temp"].copy()
    # Online per-zone bias (internal/solar residual) for M2
    q_off = np.zeros(nz, dtype=float)
    q_on = 8.0 * area.copy()

    # Identify opening steps (day >= 1, first step where now == True after now == False)
    open_steps = []
    for t in range(1, T):
        if trace[t]["now"] and not trace[t - 1]["now"] and trace[t]["day"] >= 1:
            open_steps.append(t)

    # Precompute causal slab trajectory & daily refit at midnight (hour < 0.1)
    slab_hist = [T_slab_est.copy()]
    q_off_hist = [q_off.copy()]
    q_on_hist = [q_on.copy()]
    params_hist = [list(z_params)]

    last_fit_day = 0
    for t in range(1, T):
        rec_prev = trace[t - 1]
        obs_T = trace[t]["temp"]
        # Refit (u_o, h_s, alpha_s) causally once per day using past 24h (288 steps)
        if trace[t]["day"] > last_fit_day and t >= 288:
            last_fit_day = trace[t]["day"]
            w0 = max(1, t - 576)
            for z in range(nz):
                g = float(gain0[z])
                best_loss = 1e18
                best_p = z_params[z]
                for u_pm2 in u_grid:
                    u_o = u_pm2 * float(area[z])
                    for h_pm2 in h_grid:
                        h_s = h_pm2 * float(area[z])
                        for alpha in a_grid:
                            Ts = float(trace[w0]["temp"][z])
                            sq = 0.0
                            cnt = 0
                            for k in range(w0, t - 1):
                                rk = trace[k]
                                rk_nxt = trace[k + 1]
                                Ta_k = float(rk["temp"][z])
                                Ta_nxt_true = float(rk_nxt["temp"][z])
                                c = float(rk_nxt["cond"][z])
                                sup = float(rk_nxt["supply"][z])
                                coil = float(rk_nxt["coil"][z])
                                qb = float(q_on[z] if rk_nxt["mode"] else q_off[z])
                                Ta_p = (Ta_k + g * (coil + c * sup + h_s * Ts + u_o * float(rk_nxt["out"]) + qb)) / (
                                    1.0 + g * (c + h_s + u_o)
                                )
                                Ts = (Ts + alpha * Ta_nxt_true) / (1.0 + alpha)
                                e = Ta_nxt_true - Ta_p
                                sq += e * e
                                cnt += 1
                            if cnt > 0 and sq < best_loss:
                                best_loss = sq
                                best_p = (float(u_pm2), float(h_pm2), float(alpha))
                z_params[z] = best_p

        # Step causal 2-node observer + Kalman gain update on T_slab & q_bias
        for z in range(nz):
            u_pm2, h_pm2, alpha = z_params[z]
            g = float(gain0[z])
            u_o = u_pm2 * float(area[z])
            h_s = h_pm2 * float(area[z])
            Ta_k = float(rec_prev["temp"][z])
            Ts_k = float(T_slab_est[z])
            rec_cur = trace[t]
            c = float(rec_cur["cond"][z])
            sup = float(rec_cur["supply"][z])
            coil = float(rec_cur["coil"][z])
            qb = float(q_on[z] if rec_cur["mode"] else q_off[z])
            Ta_p = (Ta_k + g * (coil + c * sup + h_s * Ts_k + u_o * float(rec_cur["out"]) + qb)) / (
                1.0 + g * (c + h_s + u_o)
            )
            err = float(obs_T[z]) - Ta_p
            # Kalman-like coupled state update: air residual gently nudges slab & bias
            Ts_pred = (Ts_k + alpha * float(obs_T[z])) / (1.0 + alpha)
            T_slab_est[z] = Ts_pred + 0.15 * err
            stiff = (1.0 + g * (c + h_s + u_o)) / max(g, 1e-12)
            if rec_cur["mode"]:
                q_on[z] = float(np.clip(q_on[z] + 0.15 * err * stiff, -10.0 * area[z], 40.0 * area[z]))
            else:
                q_off[z] = float(np.clip(q_off[z] + 0.15 * err * stiff, -20.0 * area[z], 20.0 * area[z]))

        slab_hist.append(T_slab_est.copy())
        q_off_hist.append(q_off.copy())
        q_on_hist.append(q_on.copy())
        params_hist.append(list(z_params))

    # Evaluate at lead = 12 steps (1h) and 24 steps (2h) before opening, up to opening+12 (hour 1)
    metrics = {}
    for lead_steps, label in [(12, "1h_before"), (24, "2h_before")]:
        m1_errs_open, m2_errs_open = [], []
        m1_errs_hr1, m2_errs_hr1 = [], []
        y_true_cold_open, y_m1_cold_open, y_m2_cold_open = [], [], []
        y_true_cold_hr1, y_m1_cold_hr1, y_m2_cold_hr1 = [], [], []

        for t_open in open_steps:
            t0 = t_open - lead_steps
            t_end = min(T, t_open + 12)
            if t0 < 24 or t_end <= t_open + 1:
                continue
            snap = trace[t0]["snap"]
            if snap is None:
                continue
            ts0 = slab_hist[t0]
            qo0 = q_off_hist[t0]
            qn0 = q_on_hist[t0]
            zp0 = params_hist[t0]

            idx_open = t_open - t0 - 1  # step t_open prediction index
            for z in range(nz):
                p1 = rollout_m1_zone(z, t0, t_end, snap)
                u_pm2, h_pm2, alpha = zp0[z]
                p2 = rollout_m2_zone(
                    z, t0, t_end, float(trace[t0]["temp"][z]), float(ts0[z]),
                    u_pm2, h_pm2, alpha, float(qo0[z]), float(qn0[z])
                )
                actual = np.array([trace[k + 1]["temp"][z] for k in range(t0, t_end)], dtype=float)
                if len(actual) <= idx_open:
                    continue
                # At day_start (t_open)
                m1_errs_open.append(p1[idx_open] - actual[idx_open])
                m2_errs_open.append(p2[idx_open] - actual[idx_open])
                y_true_cold_open.append(actual[idx_open] < comfort_low)
                y_m1_cold_open.append(p1[idx_open] < comfort_low)
                y_m2_cold_open.append(p2[idx_open] < comfort_low)

                # Hour 1 occupied (min temp in [t_open, t_end))
                act_min = float(np.min(actual[idx_open:]))
                p1_min = float(np.min(p1[idx_open:]))
                p2_min = float(np.min(p2[idx_open:]))
                m1_errs_hr1.extend((p1[idx_open:] - actual[idx_open:]).tolist())
                m2_errs_hr1.extend((p2[idx_open:] - actual[idx_open:]).tolist())
                y_true_cold_hr1.append(act_min < comfort_low)
                y_m1_cold_hr1.append(p1_min < comfort_low)
                y_m2_cold_hr1.append(p2_min < comfort_low)

        def clf_stats(yt, yp):
            yt = np.asarray(yt, dtype=bool)
            yp = np.asarray(yp, dtype=bool)
            tp = int(np.sum(yt & yp))
            fp = int(np.sum((~yt) & yp))
            fn = int(np.sum(yt & (~yp)))
            tn = int(np.sum((~yt) & (~yp)))
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-12)
            return {"n": int(yt.size), "pos": int(np.sum(yt)), "tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 4)}

        e1o = np.asarray(m1_errs_open, dtype=float)
        e2o = np.asarray(m2_errs_open, dtype=float)
        e1h = np.asarray(m1_errs_hr1, dtype=float)
        e2h = np.asarray(m2_errs_hr1, dtype=float)
        metrics[label] = {
            "open_rmse_m1": round(float(np.sqrt(np.mean(e1o ** 2))), 4) if e1o.size else None,
            "open_rmse_m2": round(float(np.sqrt(np.mean(e2o ** 2))), 4) if e2o.size else None,
            "hr1_rmse_m1": round(float(np.sqrt(np.mean(e1h ** 2))), 4) if e1h.size else None,
            "hr1_rmse_m2": round(float(np.sqrt(np.mean(e2h ** 2))), 4) if e2h.size else None,
            "open_clf_m1": clf_stats(y_true_cold_open, y_m1_cold_open),
            "open_clf_m2": clf_stats(y_true_cold_open, y_m2_cold_open),
            "hr1_clf_m1": clf_stats(y_true_cold_hr1, y_m1_cold_hr1),
            "hr1_clf_m2": clf_stats(y_true_cold_hr1, y_m2_cold_hr1),
        }
    return metrics


def run_case(args):
    name, cfg_str, steps, seed = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(CWD_GIN)

    import numpy as np
    from smart_buildings import evaluate as ev

    Base = load_base_policy()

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
            rec = self.applied[-2] if len(self.applied) >= 2 else self.applied[-1]  # exact action producing obs reading
            hour, day = self._clock(obs)
            now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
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
                "now": now,
                "day": int(day),
                "area": self.area.copy(),
                "gain0": self.gain0.copy(),
                "comfort_low": float(self.comfort[0]),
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
    metrics = fit_2node_and_eval(policy._trace)
    eval_s = time.perf_counter() - t1

    return {"case": name, "sim_s": round(sim_s, 1), "eval_s": round(eval_s, 1), "metrics": metrics}


if __name__ == "__main__":
    tasks = [(n, p, 2880, 42) for n, p in CASES]
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run_case, tasks))
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
