"""Quick read-only diagnostic of signed 1-step thermal forecast errors on
SCE_ArrivalCap_DualZero_Preheat06 (LB 0.00916) across 4 unseen OOD cases (5 days = 1,440 steps).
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

CASES = [
    ("b973300_minneapolis", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973300\minneapolis_blend\config.gin"),
    ("b961800_fairbanks", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\training\cases\building_961800\fairbanks_blend\config.gin"),
    ("b973000_denver", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973000\denver_blend\config.gin"),
    ("b973200_singapore", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973200\singapore_blend\config.gin"),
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


def run_one(args):
    name, cfg_str, steps, seed = args
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments")

    import numpy as np
    from smart_buildings import evaluate as ev

    Base = load_base_policy()

    class SignedErrorProbe(Base):
        def reset(self):
            super().reset()
            self._probe_err = []       # signed error = reading - predicted (occupied steps)
            self._probe_margin = []    # symmetric margin before NarrowColdSide
            self._probe_cold_m = []    # effective cold margin (0.5x after opening)
            self._probe_warm_m = []    # effective warm margin (1.0x)
            self._probe_low_viol = []  # max(0, comfort[0] - reading)
            self._probe_hi_viol = []   # max(0, reading - comfort[1])

        def _observe(self, reading):
            pre_noise = self.noise.copy()
            super()._observe(reading)
            if self.innovation is None:
                return
            # Check if building is occupied (schedule mode active in record[3])
            rec_occ = bool(self.applied[-2][3]) if len(self.applied) >= 2 else False
            if not rec_occ:
                return
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * pre_noise,
                             self.BASE_MARGIN, self.MAX_MARGIN)
            self._probe_err.append(self.innovation.copy())
            self._probe_margin.append(margin.copy())
            self._probe_cold_m.append((0.5 * margin).copy())
            self._probe_warm_m.append(margin.copy())
            self._probe_low_viol.append(np.maximum(0.0, self.comfort[0] - reading))
            self._probe_hi_viol.append(np.maximum(0.0, reading - self.comfort[1]))

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(cfg_str)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    policy = ev.initialize_policy(SignedErrorProbe, meta, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    ev.run_policy(env, tracker, policy, steps)
    wall = time.perf_counter() - t0

    err = np.concatenate(policy._probe_err)         # reading - predicted
    cold_m = np.concatenate(policy._probe_cold_m)   # effective cold margin (daytime 0.5x)
    warm_m = np.concatenate(policy._probe_warm_m)   # effective warm margin (1.0x)
    low_v = np.concatenate(policy._probe_low_viol)
    hi_v = np.concatenate(policy._probe_hi_viol)

    cold_err = np.maximum(0.0, -err)  # room colder than predicted
    warm_err = np.maximum(0.0, err)   # room warmer than predicted

    # Per-zone stability: fraction of zones whose 95th percentile |err| < 0.03 K
    err_2d = np.stack(policy._probe_err, axis=0)  # (T, nz)
    z_p95_cold = np.percentile(np.maximum(0.0, -err_2d), 95, axis=0)
    z_p95_warm = np.percentile(np.maximum(0.0, err_2d), 95, axis=0)

    return {
        "name": name,
        "wall_s": round(wall, 1),
        "n_room_steps": int(err.size),
        "nz": int(err_2d.shape[1]),
        "mean_err": float(np.mean(err)),
        "cold_p50": float(np.percentile(cold_err, 50)),
        "cold_p95": float(np.percentile(cold_err, 95)),
        "cold_p99": float(np.percentile(cold_err, 99)),
        "warm_p50": float(np.percentile(warm_err, 50)),
        "warm_p95": float(np.percentile(warm_err, 95)),
        "warm_p99": float(np.percentile(warm_err, 99)),
        "mean_cold_m": float(np.mean(cold_m)),
        "mean_warm_m": float(np.mean(warm_m)),
        "cold_exceed_pct": float(100.0 * np.mean(cold_err > cold_m)),
        "warm_exceed_pct": float(100.0 * np.mean(warm_err > warm_m)),
        "cold_slack_ratio": float(np.mean(cold_err < 0.5 * cold_m) * 100.0),
        "warm_slack_ratio": float(np.mean(warm_err < 0.5 * warm_m) * 100.0),
        "deep_cold_02_pct": float(100.0 * np.mean(cold_err > 0.2)),
        "deep_warm_02_pct": float(100.0 * np.mean(warm_err > 0.2)),
        "zones_cold_p95_lt_003": int(np.sum(z_p95_cold < 0.03)),
        "zones_warm_p95_lt_003": int(np.sum(z_p95_warm < 0.03)),
        "occ_low_viol_steps": int(np.sum(low_v > 1e-6)),
        "occ_hi_viol_steps": int(np.sum(hi_v > 1e-6)),
        "occ_low_viol_mean_when_hit": float(np.mean(low_v[low_v > 1e-6])) if np.any(low_v > 1e-6) else 0.0,
        "occ_hi_viol_mean_when_hit": float(np.mean(hi_v[hi_v > 1e-6])) if np.any(hi_v > 1e-6) else 0.0,
    }


if __name__ == "__main__":
    tasks = [(n, p, 1440, 42) for n, p in CASES]
    with ProcessPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run_one, tasks))
    print(json.dumps(results, indent=2))
