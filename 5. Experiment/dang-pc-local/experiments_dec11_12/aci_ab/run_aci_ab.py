"""5-day (1,440-step) A/B screen of SignedACIMixin on top of
SCE_ArrivalCap_DualZero_Preheat06 (LB 0.00916) across 4 unseen OOD cases.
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
NB_PATH = Path(r"D:\chatbot\Smart-Building-Kaggle\3. Our Solutions\SCE_ArrivalCap_DualZero_Preheat06 - Kaggle submission.ipynb")
CWD_GIN = r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"
OUT_JSON = Path(__file__).resolve().parent / "aci_5day_ood_results.json"

CASES = [
    ("b961800_fairbanks", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\training\cases\building_961800\fairbanks_blend\config.gin"),
    ("b973300_minneapolis", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973300\minneapolis_blend\config.gin"),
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


def build_aci_policy(Base):
    import numpy as np

    class SignedACIMixin:
        """Per-zone asymmetric Adaptive Conformal Inference (Gibbs & Candes 2021)
        updating cold-side and warm-side daytime comfort margins independently
        from signed 1-step thermal forecast residuals (reading - predicted),
        with severity weighting for deep misses.
        """
        ACI_ALPHA_COLD = 0.02
        ACI_ALPHA_WARM = 0.02
        ACI_GAMMA = 0.015
        ACI_LO = 0.015
        ACI_HI = 0.25
        ACI_WARMUP = 24  # 2 hours of occupied steps before replacing daytime margin

        def reset(self):
            super().reset()
            self._aci_cold = np.full(self.nz, 0.04, dtype=float)
            self._aci_warm = np.full(self.nz, 0.06, dtype=float)
            self._aci_steps = 0

        def _observe(self, reading):
            super()._observe(reading)
            if self.innovation is None or len(self.applied) < 2:
                return
            if not bool(self.applied[-2][3]):  # only update on occupied schedule steps
                return
            err = self.innovation  # reading - predicted
            cold_err = np.maximum(0.0, -err)
            warm_err = np.maximum(0.0, err)

            miss_c = (cold_err > self._aci_cold).astype(float) * np.clip(
                cold_err / np.maximum(self._aci_cold, 0.02), 1.0, 4.0
            )
            miss_w = (warm_err > self._aci_warm).astype(float) * np.clip(
                warm_err / np.maximum(self._aci_warm, 0.02), 1.0, 4.0
            )
            self._aci_cold = np.clip(
                self._aci_cold + self.ACI_GAMMA * (miss_c - self.ACI_ALPHA_COLD),
                self.ACI_LO,
                self.ACI_HI,
            )
            self._aci_warm = np.clip(
                self._aci_warm + self.ACI_GAMMA * (miss_w - self.ACI_ALPHA_WARM),
                self.ACI_LO,
                self.ACI_HI,
            )
            self._aci_steps += 1

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if (
                now
                and engaged
                and self._aci_steps >= self.ACI_WARMUP
                and (hour - self.day_start) % 24 >= 1
            ):
                low = np.where(low > self.comfort[0], self.comfort[0] + self._aci_cold, low)
                high = np.where(high < self.comfort[1], self.comfort[1] - self._aci_warm, high)
            return low, high, now, engaged

    class SCE_Preheat06_SignedACI(SignedACIMixin, Base):
        pass

    return SCE_Preheat06_SignedACI


def run_job(args):
    name, cfg_str, arm, steps, seed = args
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(CWD_GIN)

    import numpy as np
    from smart_buildings import evaluate as ev

    Base = load_base_policy()
    PolicyCls = Base if arm == "A" else build_aci_policy(Base)

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(cfg_str)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    policy = ev.initialize_policy(PolicyCls, meta, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    res = ev.run_policy(env, tracker, policy, steps)
    wall = time.perf_counter() - t0

    score = float(-np.mean(tracker.rewards))
    comp = {}
    for row in (tracker.reward_components or []):
        for k, v in row.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                comp[k] = comp.get(k, 0.0) + float(v)

    extra = {}
    if arm == "B":
        extra["final_aci_cold_mean"] = float(np.mean(policy._aci_cold))
        extra["final_aci_warm_mean"] = float(np.mean(policy._aci_warm))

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
        **extra,
    }


if __name__ == "__main__":
    tasks = []
    for n, p in CASES:
        tasks.append((n, p, "A", 1440, 42))
        tasks.append((n, p, "B", 1440, 42))
    t_all = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(run_job, tasks))
    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Done 8 jobs in {time.perf_counter() - t_all:.1f}s -> {OUT_JSON}")
    by_case = {}
    for r in rows:
        by_case.setdefault(r["case"], {})[r["arm"]] = r
    for c, pair in by_case.items():
        a, b = pair["A"], pair["B"]
        pct = 100.0 * (b["score"] - a["score"]) / a["score"]
        print(
            f"{c:22s} | A={a['score']:.7f} | B={b['score']:.7f} | {pct:+.4f}% "
            f"| cold_m={b['final_aci_cold_mean']:.3f} warm_m={b['final_aci_warm_mean']:.3f}"
        )
