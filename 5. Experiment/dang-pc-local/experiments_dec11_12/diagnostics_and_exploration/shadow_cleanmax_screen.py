"""Read-only shadow screen on 4 OOD cases (5 days = 1,440 steps, seed 42):
Diagnoses why _attribute_cleanmax misses departure credits on 0.00916,
and measures actual HVAC power (W) spent on unreleased vacant afternoon rooms.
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
OUT_JSON = Path(__file__).resolve().parent / "shadow_cleanmax_screen.json"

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


def run_one(args):
    name, cfg_str, steps, seed = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(CWD_GIN)

    import numpy as np
    import pandas as pd
    from smart_buildings import evaluate as ev

    Base = load_base_policy()

    class ShadowProbe(Base):
        def reset(self):
            super().reset()
            self._env_ref = None
            self._diag = {
                "dep_steps_total": 0,
                "dep_people_total": 0,
                "dep_people_credited": 0,
                "dep_steps_multi": 0,
                "dep_people_multi_total": 0,
                "dep_people_multi_credited": 0,
                "miss_no_samples": 0,
                "miss_day_off": 0,
                "miss_few_clean": 0,
                "miss_high_mad_gt_025": 0,
                "miss_mad_018_to_025": 0,
                "miss_dist_plausible": 0,
                "miss_weak_peak": 0,
                "miss_other_ambig": 0,
                "topk_shadow_triggers": 0,
                "topk_shadow_credits": 0,
                "aft_unrel_vacant_kwh_hvac": 0.0,
                "aft_occ_kwh_hvac": 0.0,
                "aft_rel_vacant_kwh_hvac": 0.0,
            }

        def _attribute_cleanmax(self, ppl, clean_mask, dist_unrel, moved, rem_cap, strict=False):
            credit, tier = super()._attribute_cleanmax(ppl, clean_mask, dist_unrel, moved, rem_cap, strict=strict)
            if not strict:
                s_cred = int(credit.sum())
                self._diag["dep_steps_total"] += 1
                self._diag["dep_people_total"] += int(moved)
                self._diag["dep_people_credited"] += s_cred
                if moved >= 2:
                    self._diag["dep_steps_multi"] += 1
                    self._diag["dep_people_multi_total"] += int(moved)
                    self._diag["dep_people_multi_credited"] += s_cred

                if s_cred < moved:
                    miss_n = int(moved) - s_cred
                    n_clean = int(np.sum(clean_mask))
                    if n_clean < 4:
                        self._diag["miss_few_clean"] += miss_n
                    else:
                        mad = 1.4826 * float(np.median(np.abs(ppl[clean_mask])))
                        n_dist = int(np.sum(dist_unrel & (ppl > 0.50)))
                        c_vals = ppl[clean_mask & (rem_cap > 0)]
                        mx = float(np.max(c_vals)) if c_vals.size else 0.0
                        if mad > 0.25:
                            self._diag["miss_high_mad_gt_025"] += miss_n
                        elif mad > 0.18:
                            self._diag["miss_mad_018_to_025"] += miss_n
                        elif n_dist > 0:
                            self._diag["miss_dist_plausible"] += miss_n
                        elif mx < 0.62:
                            self._diag["miss_weak_peak"] += miss_n
                        else:
                            self._diag["miss_other_ambig"] += miss_n

                        # Shadow Top-k check for moved in (2, 3) when CleanMax got 0
                        if s_cred == 0 and moved in (2, 3) and n_dist == 0 and mad < 0.18 and c_vals.size >= moved + 2:
                            sv = np.sort(c_vals)
                            kth = float(sv[-moved])
                            nxt = float(sv[-moved - 1])
                            if 0.52 <= kth <= 1.35 and kth > 6.5 * mad and kth > 2.8 * max(nxt, 0.0) and nxt < 0.30:
                                self._diag["topk_shadow_triggers"] += 1
                                self._diag["topk_shadow_credits"] += int(moved)
            return credit, tier

        def _decide(self, obs):
            action = super()._decide(obs)
            if self._env_ref is None or not self.leaving or self.day_off or not self.applied:
                return action
            b = self._env_ref.building
            t_now = b.current_timestamp
            t_prev = t_now - pd.Timedelta(5, unit="minute")
            occ = np.array(
                [int(round(b._occupancy.average_zone_occupancy(z, t_prev, t_now))) for z in self.zones],
                dtype=int,
            )
            rel_any = (
                self.released
                | getattr(self, "_az_rel", np.zeros(self.nz, dtype=bool))
                | getattr(self, "heating_release", np.zeros(self.nz, dtype=bool))
            )
            rec = self.applied[-1]  # (conductance, supply, coil, mode, mass)
            reading = np.array([self._kelvin(obs[c], "zone_air_temperature_sensor", 294.0) for c in self.temp_col])
            # Approximate absolute thermal power delivered per zone (W) -> kWh per 5-min step
            q_abs_kwh = np.abs(rec[2] + rec[0] * (rec[1] - reading)) * (300.0 / 3.6e6)
            vac = occ == 0
            self._diag["aft_unrel_vacant_kwh_hvac"] += float(np.sum(q_abs_kwh[vac & (~rel_any)]))
            self._diag["aft_rel_vacant_kwh_hvac"] += float(np.sum(q_abs_kwh[vac & rel_any]))
            self._diag["aft_occ_kwh_hvac"] += float(np.sum(q_abs_kwh[~vac]))
            return action

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(cfg_str)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    policy = ev.initialize_policy(ShadowProbe, meta, env.action_spec())
    policy._env_ref = env
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    ev.run_policy(env, tracker, policy, steps)
    d = policy._diag
    d["aft_unrel_vacant_kwh_hvac"] = round(d["aft_unrel_vacant_kwh_hvac"], 1)
    d["aft_rel_vacant_kwh_hvac"] = round(d["aft_rel_vacant_kwh_hvac"], 1)
    d["aft_occ_kwh_hvac"] = round(d["aft_occ_kwh_hvac"], 1)
    return {"case": name, "wall_s": round(time.perf_counter() - t0, 1), "diag": d}


if __name__ == "__main__":
    tasks = [(n, p, 1440, 42) for n, p in CASES]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(run_one, tasks))
    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
