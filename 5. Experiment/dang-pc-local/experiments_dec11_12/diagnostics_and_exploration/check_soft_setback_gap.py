"""Read-only log check for Hướng 1 (Expected-Regret Soft-Setback) on Preheat06 (0.00916)
across 4 unseen OOD cases (5 days = 1,440 steps, seed 42).
Measures Codex's exact two questions:
  1) How often are proposed soft-setback rooms truly vacant vs still occupied?
  2) Are they actually consuming significant HVAC heating/cooling energy?
"""
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

KIT = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit")
NB_PATH = Path(r"C:\Users\dat\.gemini\antigravity\brain\b589b0bc-bd8c-47c5-8b45-5818fbd58a04\.user_uploaded\media_1796996039696_656d81e6.ipynb")
CWD_GIN = r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"
OUT_JSON = Path(__file__).resolve().parent / "soft_setback_gap_check.json"

CASES = [
    ("b961800_fairbanks", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\training\cases\building_961800\fairbanks_blend\config.gin"),
    ("b973300_minneapolis", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973300\minneapolis_blend\config.gin"),
    ("b973000_denver", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973000\denver_blend\config.gin"),
    ("b973200_singapore", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973200\singapore_blend\config.gin"),
]


def load_base():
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
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(CWD_GIN)

    import numpy as np
    import pandas as pd
    from smart_buildings import evaluate as ev

    Base = load_base()

    class SoftSetbackProbe(Base):
        def reset(self):
            super().reset()
            self._env_ref = None
            self._m = {
                # Group A: partial_dep (cap>=2, 1 <= deps < cap, unreleased, N_occ >= 8)
                "A_steps": 0, "A_true_vacant": 0, "A_true_occ": 0, "A_kwh": 0.0, "A_vac_kwh": 0.0,
                # Group B: low_sig_zero_cred (deps==0, _az_cred==0, _az_max_sig<0.35, unreleased, N_occ >= 8)
                "B_steps": 0, "B_true_vacant": 0, "B_true_occ": 0, "B_kwh": 0.0, "B_vac_kwh": 0.0,
                # Group C: late afternoon low-count (N_occ <= 5, unreleased)
                "C_lowN_unrel_steps": 0, "C_lowN_vacant": 0, "C_lowN_occ": 0, "C_lowN_kwh": 0.0,
                # Total afternoon HVAC kWh for denominator
                "tot_aft_kwh": 0.0,
            }

        def _decide(self, obs):
            action = super()._decide(obs)
            if self._env_ref is None or not self.leaving or self.day_off or not self.applied:
                return action
            b = self._env_ref.building
            t_now = b.current_timestamp
            t_prev = t_now - pd.Timedelta(5, unit="minute")
            occ = np.array(
                [int(round(b._occupancy.average_zone_occupancy(z.replace("VAV_", "room_"), t_prev, t_now))) for z in self.zones],
                dtype=int,
            )
            count_obs = float(obs[self.count_col]) if self.count_col is not None else float(np.sum(occ))
            if not np.isfinite(count_obs) or count_obs <= 0.0:
                return action

            base_rel = (
                self.released
                | getattr(self, "_az_rel", np.zeros(self.nz, dtype=bool))
                | getattr(self, "heating_release", np.zeros(self.nz, dtype=bool))
            )
            unrel = ~base_rel
            cap = self._capacity()
            deps = np.maximum(
                self.departures,
                np.maximum(
                    getattr(self, "confirmed_leaves", self.departures),
                    getattr(self, "verified_leaves", self.departures),
                ),
            )
            rec = self.applied[-1]
            reading = np.array([self._kelvin(obs[c], "zone_air_temperature_sensor", 294.0) for c in self.temp_col])
            q_abs_kwh = np.abs(rec[2] + rec[0] * (rec[1] - reading)) * (300.0 / 3.6e6)
            self._m["tot_aft_kwh"] += float(np.sum(q_abs_kwh))
            vac = occ == 0

            if count_obs >= 8.0:
                # Group A: partial departure credits on multi-occupant rooms
                mask_a = unrel & (deps >= 1) & (deps < cap)
                if np.any(mask_a):
                    self._m["A_steps"] += int(np.sum(mask_a))
                    self._m["A_true_vacant"] += int(np.sum(mask_a & vac))
                    self._m["A_true_occ"] += int(np.sum(mask_a & (~vac)))
                    self._m["A_kwh"] += float(np.sum(q_abs_kwh[mask_a]))
                    self._m["A_vac_kwh"] += float(np.sum(q_abs_kwh[mask_a & vac]))

                # Group B: zero-arrival-signal rooms blocked from hard release
                az_cred = getattr(self, "_az_cred", np.zeros(self.nz, dtype=int))
                az_msig = getattr(self, "_az_max_sig", np.zeros(self.nz, dtype=float))
                mask_b = unrel & (deps == 0) & (az_cred == 0) & (az_msig < 0.35)
                if np.any(mask_b):
                    self._m["B_steps"] += int(np.sum(mask_b))
                    self._m["B_true_vacant"] += int(np.sum(mask_b & vac))
                    self._m["B_true_occ"] += int(np.sum(mask_b & (~vac)))
                    self._m["B_kwh"] += float(np.sum(q_abs_kwh[mask_b]))
                    self._m["B_vac_kwh"] += float(np.sum(q_abs_kwh[mask_b & vac]))
            elif count_obs <= 5.0:
                self._m["C_lowN_unrel_steps"] += int(np.sum(unrel))
                self._m["C_lowN_vacant"] += int(np.sum(unrel & vac))
                self._m["C_lowN_occ"] += int(np.sum(unrel & (~vac)))
                self._m["C_lowN_kwh"] += float(np.sum(q_abs_kwh[unrel]))

            return action

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(cfg_str)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    pol = ev.initialize_policy(SoftSetbackProbe, meta, env.action_spec())
    pol._env_ref = env
    trk = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    ev.run_policy(env, trk, pol, steps)
    m = pol._m
    for k in ("A_kwh", "A_vac_kwh", "B_kwh", "B_vac_kwh", "C_lowN_kwh", "tot_aft_kwh"):
        m[k] = round(m[k], 1)
    return {"case": name, "cap": int(pol._capacity()), "wall_s": round(time.perf_counter() - t0, 1), "m": m}


if __name__ == "__main__":
    tasks = [(n, p, 1440, 42) for n, p in CASES]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(run_one, tasks))
    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
