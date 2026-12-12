"""Fast 5-day (1,440-step) forensic audit of the two largest untouched exploit gaps
on SCE_ArrivalCap_DualZero_Preheat06 (LB 0.00916):
  1. Afternoon UNREL_DEP: why truly empty rooms during self.leaving==True stay unreleased.
  2. close_2h (17:00-19:00): energy & vacancy breakdown in the final 2 hours.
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
OUT_JSON = Path(__file__).resolve().parent / "unrel_dep_close2h_audit.json"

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

    class ForensicProbe(Base):
        def reset(self):
            super().reset()
            self._env_ref = None
            self._day_seen_occ = np.zeros(self.nz, dtype=int)
            self._prev_true_occ = np.zeros(self.nz, dtype=int)
            self._last_day = -1
            # Per-departure-event classification
            self._dep_events = {
                "total_leaves": 0,
                "single_leave": 0,
                "multi_leave_same_step": 0,
                "leave_while_disturbed": 0,
                "leave_before_leaving_flag": 0,
            }
            # Afternoon unreleased vacant room-steps breakdown
            self._aft = {
                "total_aft_zone_steps": 0,
                "true_vacant_steps": 0,
                "released_vacant_steps": 0,
                "unrel_vacant_steps": 0,
                "unrel_never_arrived": 0,
                "unrel_never_blocked_exp_miss": 0,
                "unrel_never_blocked_max_sig": 0,
                "unrel_never_blocked_m_today": 0,
                "unrel_departed": 0,
                "unrel_dep_1_short": 0,
                "unrel_dep_2plus_short": 0,
                "unrel_dep_has_unverified_leave": 0,
                "unrel_dep_had_credit_eq_true_peak": 0,
                "false_pos_rel_occ_steps": 0,
            }
            # Final 2 hours (17:00-19:00) breakdown
            self._close2h = {
                "steps": 0,
                "occ_zone_steps": 0,
                "vacant_rel_zone_steps": 0,
                "vacant_unrel_zone_steps": 0,
                "bldg_count_le_3_steps": 0,
                "bldg_count_0_steps": 0,
            }

        def _decide(self, obs):
            action = super()._decide(obs)
            if self._env_ref is None:
                return action
            hour, day = self._clock(obs)
            if day != self._last_day:
                self._last_day = day
                self._day_seen_occ.fill(0)
                self._prev_true_occ.fill(0)

            b = self._env_ref.building
            t_now = b.current_timestamp
            t_prev = t_now - pd.Timedelta(5, unit="minute")
            occ = np.array(
                [int(round(b._occupancy.average_zone_occupancy(z, t_prev, t_now))) for z in self.zones],
                dtype=int,
            )
            self._day_seen_occ = np.maximum(self._day_seen_occ, occ)

            now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
            if now and not self.day_off:
                # Track true departure events
                delta_z = occ - self._prev_true_occ
                left_mask = delta_z < 0
                if np.any(left_mask):
                    n_left_total = int(-np.sum(delta_z[left_mask]))
                    self._dep_events["total_leaves"] += n_left_total
                    if n_left_total == 1:
                        self._dep_events["single_leave"] += 1
                    else:
                        self._dep_events["multi_leave_same_step"] += n_left_total
                    dist = self.cd_disturbed if self.cd_disturbed is not None else np.zeros(self.nz, dtype=bool)
                    for z in np.where(left_mask)[0]:
                        if dist[z]:
                            self._dep_events["leave_while_disturbed"] += int(-delta_z[z])
                    if not self.leaving:
                        self._dep_events["leave_before_leaving_flag"] += n_left_total

                # Afternoon release status
                rel_any = (
                    self.released
                    | getattr(self, "_az_rel", np.zeros(self.nz, dtype=bool))
                    | getattr(self, "heating_release", np.zeros(self.nz, dtype=bool))
                )
                cap = self._capacity()
                deps = np.maximum(
                    self.departures,
                    np.maximum(
                        getattr(self, "confirmed_leaves", self.departures),
                        getattr(self, "verified_leaves", self.departures),
                    ),
                )
                if self.leaving:
                    self._aft["total_aft_zone_steps"] += self.nz
                    vacant = occ == 0
                    self._aft["true_vacant_steps"] += int(np.sum(vacant))
                    self._aft["released_vacant_steps"] += int(np.sum(vacant & rel_any))
                    self._aft["false_pos_rel_occ_steps"] += int(np.sum((~vacant) & rel_any))

                    unrel_vac = vacant & (~rel_any)
                    self._aft["unrel_vacant_steps"] += int(np.sum(unrel_vac))
                    m_today = self.nz * cap - getattr(self, "_az_peak_today", 0)
                    for z in np.where(unrel_vac)[0]:
                        if self._day_seen_occ[z] == 0:
                            self._aft["unrel_never_arrived"] += 1
                            if m_today <= 0:
                                self._aft["unrel_never_blocked_m_today"] += 1
                            elif self._az_exp_miss[z] > 1e-9:
                                self._aft["unrel_never_blocked_exp_miss"] += 1
                            elif self._az_max_sig[z] >= 0.35:
                                self._aft["unrel_never_blocked_max_sig"] += 1
                        else:
                            self._aft["unrel_departed"] += 1
                            short = cap - int(deps[z])
                            if short <= 1:
                                self._aft["unrel_dep_1_short"] += 1
                            else:
                                self._aft["unrel_dep_2plus_short"] += 1
                            if int(deps[z]) >= int(self._day_seen_occ[z]):
                                self._aft["unrel_dep_had_credit_eq_true_peak"] += 1
                            if getattr(self, "verification_left", np.zeros(self.nz))[z] > 0:
                                self._aft["unrel_dep_has_unverified_leave"] += 1

                # Close 2h (last 2 hours before day_end)
                if (self.day_end - 2.0) <= hour < self.day_end:
                    self._close2h["steps"] += 1
                    tot_occ = int(np.sum(occ))
                    self._close2h["occ_zone_steps"] += int(np.sum(occ > 0))
                    self._close2h["vacant_rel_zone_steps"] += int(np.sum((occ == 0) & rel_any))
                    self._close2h["vacant_unrel_zone_steps"] += int(np.sum((occ == 0) & (~rel_any)))
                    if tot_occ <= 3:
                        self._close2h["bldg_count_le_3_steps"] += 1
                    if tot_occ == 0:
                        self._close2h["bldg_count_0_steps"] += 1

            self._prev_true_occ = occ.copy()
            return action

    random.seed(seed)
    np.random.seed(seed)
    cfg = Path(cfg_str)
    env = ev.load_hybrid_environment(cfg)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, cfg.parent)
    policy = ev.initialize_policy(ForensicProbe, meta, env.action_spec())
    policy._env_ref = env
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)

    t0 = time.perf_counter()
    ev.run_policy(env, tracker, policy, steps)
    return {
        "case": name,
        "wall_s": round(time.perf_counter() - t0, 1),
        "nz": int(policy.nz),
        "cap": int(policy._capacity()),
        "dep_events": policy._dep_events,
        "aft": policy._aft,
        "close2h": policy._close2h,
    }


if __name__ == "__main__":
    tasks = [(n, p, 1440, 42) for n, p in CASES]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(run_one, tasks))
    OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
