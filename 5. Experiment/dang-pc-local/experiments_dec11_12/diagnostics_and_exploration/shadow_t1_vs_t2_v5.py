"""Read-only shadow comparison on SCE_ArrivalCap_DualZero_V5PrechargeClean
(4 OOD cases x 1,440 steps, seed 42):
Only on tier==0 departure events missed by V5PrechargeClean, compares:
  - Rule A (t+1 Triple Step-Function Lock)
  - Rule B (t+2 Step-Function Window, strictly incremental over Rule A)
Reports: correct/wrong recovered credits, extra truly-vacant released zone-steps,
extra occupied FP released zone-steps, and actual HVAC kWh on newly-released vacant rooms.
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
CWD_GIN = r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"
OUT_JSON = Path(__file__).resolve().parent / "shadow_t1_vs_t2_v5.json"

CASES = [
    ("b961800_fairbanks", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\training\cases\building_961800\fairbanks_blend\config.gin"),
    ("b973300_minneapolis", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973300\minneapolis_blend\config.gin"),
    ("b973000_denver", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973000\denver_blend\config.gin"),
    ("b973200_singapore", r"D:\chatbot\Smart-Building-Kaggle\6. Data\expanded_panel\validation\cases\building_973200\singapore_blend\config.gin"),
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


def run_one(args):
    name, cfg_str, steps, seed = args
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    sys.path[:0] = [str(KIT), str(KIT / ".venv/Lib/site-packages")]
    os.chdir(CWD_GIN)

    import numpy as np
    import pandas as pd
    from smart_buildings import evaluate as ev

    Base = load_v5_policy()

    class ShadowT1T2Probe(Base):
        def reset(self):
            super().reset()
            self._env_ref = None
            self._last_day_sh = -1
            self._occ_hist = []  # recent true per-zone occ vectors
            self._pending = []   # pending tier==0 events awaiting t+1 and t+2
            # Shadow extra credits per day
            self._extra_dep_t1 = np.zeros(self.nz, dtype=int)
            self._extra_dep_t2 = np.zeros(self.nz, dtype=int)  # cumulative t1 + t2
            self._stats_sh = {
                "tier0_events": 0,
                "tier0_people": 0,
                "t1_triggers": 0,
                "t1_credits_correct": 0,
                "t1_credits_wrong": 0,
                "t2_extra_triggers": 0,
                "t2_extra_credits_correct": 0,
                "t2_extra_credits_wrong": 0,
                "t1_extra_rel_vacant_steps": 0,
                "t1_extra_rel_occ_fp_steps": 0,
                "t2_extra_rel_vacant_steps": 0,
                "t2_extra_rel_occ_fp_steps": 0,
                "t1_extra_vacant_kwh": 0.0,
                "t2_extra_vacant_kwh": 0.0,
                "base_aft_occ_kwh": 0.0,
                "base_aft_unrel_vacant_kwh": 0.0,
            }

        def _true_zone_occ(self):
            b = self._env_ref.building
            t_now = b.current_timestamp
            t_prev = t_now - pd.Timedelta(5, unit="minute")
            # Match policy zone order using building's zone_id strings
            occ = np.zeros(self.nz, dtype=int)
            for i, z in enumerate(self.zones):
                occ[i] = int(round(b._occupancy.average_zone_occupancy(z, t_prev, t_now)))
            return occ

        def _check_true_leave_near(self, z):
            """True if zone z lost >=1 occupant in the recent 4-step lag window."""
            if len(self._occ_hist) < 2:
                return False
            for j in range(max(1, len(self._occ_hist) - 5), len(self._occ_hist)):
                if self._occ_hist[j][z] < self._occ_hist[j - 1][z]:
                    return True
            return False

        def _sense_cleanmax(self, obs):
            # Capture pre-state before super() runs
            prev_c1, prev_c2 = self.count_1, self.count_2
            q_cur_pre = None if self.cd_q_cur is None else self.cd_q_cur.copy()
            q_prev_pre = None if self.cd_q_prev is None else self.cd_q_prev.copy()
            drift_pre = np.where(self.cd_has_drift, self.cd_drift, 0.0) if hasattr(self, "cd_has_drift") else np.zeros(self.nz)
            dist_pre = None if self.cd_disturbed is None else self.cd_disturbed.copy()
            dep_before = self.departures.copy()
            rel_before = self.released.copy()

            super()._sense_cleanmax(obs)

            # Evaluate pending events at age 1 (t+1) and age 2 (t+2)
            if self.cd_q_cur is not None and self.cd_disturbed is not None and not self.day_off and self.leaving:
                q_now = self.cd_q_cur
                dist_now = self.cd_disturbed
                still_pending = []
                for ev_rec in self._pending:
                    ev_rec["age"] += 1
                    age = ev_rec["age"]
                    sig = ev_rec["sig"]
                    moved = ev_rec["moved"]
                    unrel = ~self.released
                    rem_cap = np.maximum(0, self._capacity() - (self.departures + self._extra_dep_t1))

                    if age == 1:
                        # Rule A: t+1 Triple Step-Function Lock
                        raw_e = -(ev_rec["q_ev"] - ev_rec["q_pre"] - ev_rec["drift"]) / self.PERSON_W
                        raw_n = -(q_now - ev_rec["q_ev"] - ev_rec["drift"]) / self.PERSON_W
                        clean1 = (~dist_now) & unrel
                        if int(np.sum(clean1)) >= 4:
                            ve = self._ahu_demean_clean(raw_e, clean1) / sig
                            vn = self._ahu_demean_clean(raw_n, clean1) / sig
                            vp = ve + vn
                            vs = ve - vn
                            cand = (
                                clean1
                                & (rem_cap > 0)
                                & (vp >= 0.55) & (vp <= 1.45)
                                & (vn >= -0.28) & (vn <= 0.22)
                                & (vs >= 0.68) & (ve >= 0.50)
                            )
                            c_idx = np.flatnonzero(cand)
                            # Abstain if ambiguous (more candidates than moved)
                            if 0 < c_idx.size <= moved:
                                # Also check separation from non-candidate max vp
                                other = clean1 & (~cand)
                                other_max = float(np.max(vp[other])) if np.any(other) else 0.0
                                min_cand_vp = float(np.min(vp[c_idx]))
                                if min_cand_vp > 2.2 * max(other_max, 0.0) and other_max < 0.42:
                                    self._stats_sh["t1_triggers"] += 1
                                    for z in c_idx:
                                        self._extra_dep_t1[z] += 1
                                        self._extra_dep_t2[z] += 1
                                        if self._check_true_leave_near(z):
                                            self._stats_sh["t1_credits_correct"] += 1
                                        else:
                                            self._stats_sh["t1_credits_wrong"] += 1
                                    ev_rec["resolved_t1"] = True
                        ev_rec["q_t1"] = q_now.copy()
                        if not ev_rec.get("resolved_t1", False):
                            still_pending.append(ev_rec)

                    elif age == 2:
                        # Rule B: t+2 Step-Function Window (strictly incremental on events unresolved at t+1)
                        rem_cap2 = np.maximum(0, self._capacity() - (self.departures + self._extra_dep_t2))
                        raw_p2 = -(q_now - ev_rec["q_pre"] - 2.0 * ev_rec["drift"]) / self.PERSON_W
                        raw_n2 = -(q_now - ev_rec["q_t1"] - ev_rec["drift"]) / self.PERSON_W
                        clean2 = (~dist_now) & unrel
                        if int(np.sum(clean2)) >= 4:
                            vp2 = self._ahu_demean_clean(raw_p2, clean2) / sig
                            vn2 = self._ahu_demean_clean(raw_n2, clean2) / sig
                            sharp2 = vp2 - 2.0 * np.maximum(vn2, 0.0)
                            cand2 = (
                                clean2
                                & (rem_cap2 > 0)
                                & (vp2 >= 0.60) & (vp2 <= 1.45)
                                & (vn2 >= -0.25) & (vn2 <= 0.20)
                                & (sharp2 >= 0.65)
                            )
                            c_idx = np.flatnonzero(cand2)
                            if 0 < c_idx.size <= moved:
                                other = clean2 & (~cand2)
                                other_max = float(np.max(vp2[other])) if np.any(other) else 0.0
                                min_cand_vp = float(np.min(vp2[c_idx]))
                                if min_cand_vp > 2.5 * max(other_max, 0.0) and other_max < 0.35:
                                    self._stats_sh["t2_extra_triggers"] += 1
                                    for z in c_idx:
                                        self._extra_dep_t2[z] += 1
                                        if self._check_true_leave_near(z):
                                            self._stats_sh["t2_extra_credits_correct"] += 1
                                        else:
                                            self._stats_sh["t2_extra_credits_wrong"] += 1
                self._pending = still_pending

            # Check if THIS step was a departure event with tier == 0
            if prev_c1 is not None and prev_c2 is not None:
                change = prev_c1 - prev_c2
                if change < 0.0 and not self.day_off and len(self.samples) >= self.OCC_MIN_SAMPLES:
                    moved = int(round(abs(change)))
                    got = int(np.sum(self.departures - dep_before))
                    if got == 0 and q_cur_pre is not None and q_prev_pre is not None and self.cd_mode_cur:
                        self._stats_sh["tier0_events"] += 1
                        self._stats_sh["tier0_people"] += moved
                        self._pending.append({
                            "age": 0,
                            "moved": moved,
                            "sig": float(np.median(self.samples)),
                            "q_pre": q_prev_pre,
                            "q_ev": q_cur_pre,
                            "drift": drift_pre,
                            "dist_ev": dist_pre,
                        })

        def _decide(self, obs):
            if self._env_ref is not None:
                hour, day = self._clock(obs)
                if day != self._last_day_sh:
                    self._last_day_sh = day
                    self._extra_dep_t1.fill(0)
                    self._extra_dep_t2.fill(0)
                    self._pending.clear()
                occ_now = self._true_zone_occ()
                self._occ_hist.append(occ_now)
                if len(self._occ_hist) > 10:
                    del self._occ_hist[0]

            action = super()._decide(obs)

            if self._env_ref is not None and self.leaving and not self.day_off and self.applied:
                occ_now = self._occ_hist[-1]
                base_rel = (
                    self.released
                    | getattr(self, "_az_rel", np.zeros(self.nz, dtype=bool))
                    | getattr(self, "heating_release", np.zeros(self.nz, dtype=bool))
                )
                cap = self._capacity()
                base_deps = np.maximum(
                    self.departures,
                    np.maximum(
                        getattr(self, "confirmed_leaves", self.departures),
                        getattr(self, "verified_leaves", self.departures),
                    ),
                )
                new_rel_t1 = (~base_rel) & ((base_deps + self._extra_dep_t1) >= cap)
                new_rel_t2_only = (~base_rel) & (~new_rel_t1) & ((base_deps + self._extra_dep_t2) >= cap)

                rec = self.applied[-1]
                reading = np.array([self._kelvin(obs[c], "zone_air_temperature_sensor", 294.0) for c in self.temp_col])
                q_abs_kwh = np.abs(rec[2] + rec[0] * (rec[1] - reading)) * (300.0 / 3.6e6)

                vac = occ_now == 0
                self._stats_sh["base_aft_occ_kwh"] += float(np.sum(q_abs_kwh[~vac]))
                self._stats_sh["base_aft_unrel_vacant_kwh"] += float(np.sum(q_abs_kwh[vac & (~base_rel)]))

                self._stats_sh["t1_extra_rel_vacant_steps"] += int(np.sum(new_rel_t1 & vac))
                self._stats_sh["t1_extra_rel_occ_fp_steps"] += int(np.sum(new_rel_t1 & (~vac)))
                self._stats_sh["t1_extra_vacant_kwh"] += float(np.sum(q_abs_kwh[new_rel_t1 & vac]))

                self._stats_sh["t2_extra_rel_vacant_steps"] += int(np.sum(new_rel_t2_only & vac))
                self._stats_sh["t2_extra_rel_occ_fp_steps"] += int(np.sum(new_rel_t2_only & (~vac)))
                self._stats_sh["t2_extra_vacant_kwh"] += float(np.sum(q_abs_kwh[new_rel_t2_only & vac]))

            return action

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(cfg_str)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    policy = ev.initialize_policy(ShadowT1T2Probe, meta, env.action_spec())
    policy._env_ref = env
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    ev.run_policy(env, tracker, policy, steps)
    s = policy._stats_sh
    for k in ("t1_extra_vacant_kwh", "t2_extra_vacant_kwh", "base_aft_occ_kwh", "base_aft_unrel_vacant_kwh"):
        s[k] = round(s[k], 1)
    return {"case": name, "wall_s": round(time.perf_counter() - t0, 1), "stats": s}


if __name__ == "__main__":
    tasks = [(n, p, 1440, 42) for n, p in CASES]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(run_one, tasks))
    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
