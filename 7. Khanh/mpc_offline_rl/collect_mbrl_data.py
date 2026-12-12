"""Collect rich zone-level 2-step aligned transition dataset for Value-Aware Model-Based Offline RL
strictly from the 3 TRAINING buildings (building_train_2, building_train_4, building_train_5 = 15 scenarios,
covering all 5 climates!).

STRICT HOLDOUT: building_train_1, building_train_7, building_train_8 are NEVER touched!
"""
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
ROOT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(ROOT / ".mplcache")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))
sys.path.insert(0, str(ROOT.parent / "starter-kit"))

import numpy as np
import eval_runner as er
import mbrl_policy as mp

TRAIN_15 = [
    # Largest buildings FIRST for balanced 6-worker scheduling (zero tail straggler!)
    # building_train_2 (85 zones, 9 AHUs)
    "building_train_2/fairbanks_2",
    "building_train_2/phoenix_6",
    "building_train_2/denver_8",
    "building_train_2/atlanta_3",
    "building_train_2/singapore_1",
    # building_train_5 (79 zones, 8 AHUs)
    "building_train_5/atlanta_6",
    "building_train_5/denver_3",
    "building_train_5/fairbanks_5",
    "building_train_5/phoenix_1",
    "building_train_5/singapore_4",
    # building_train_4 (54 zones, 6 AHUs)
    "building_train_4/denver_2",
    "building_train_4/singapore_3",
    "building_train_4/atlanta_5",
    "building_train_4/phoenix_8",
    "building_train_4/fairbanks_4",
]


class SafeDynamicsExplorer:
    """Gentle, safe off-policy excitation during the final 3 days (steps >= start_step)
    so HVAC power (G, Tsa, Qrh) varies independently of free drift for sharp gain identification."""

    def __init__(self, start_step: int, seed: int):
        self.start_step = int(start_step)
        self.rng = np.random.default_rng(seed)
        self._last_block = -1
        self._m_jit = None
        self._g_jit = None
        self._sa_jit = None

    def _refresh(self, step: int):
        blk = (step - self.start_step) // 6
        if blk != self._last_block or self._m_jit is None:
            self._last_block = blk
            self._m_jit = self.rng.uniform(-0.07, 0.14, size=256)
            self._g_jit = np.exp(self.rng.uniform(-0.18, 0.18, size=256))
            self._sa_jit = self.rng.uniform(-1.5, 1.5, size=64)

    def _active(self, step: int) -> bool:
        return self.start_step <= step < self.start_step + 576  # 2 full weekdays (Thu + Fri)

    def margin_jitter(self, step: int, n_zones: int) -> np.ndarray:
        if not self._active(step):
            return np.zeros(n_zones)
        self._refresh(step)
        return self._m_jit[:n_zones]

    def gain_jitter(self, step: int, group: np.ndarray) -> np.ndarray:
        if not self._active(step):
            return np.ones(group.size)
        self._refresh(step)
        return self._g_jit[group]

    def sa_jitter(self, step: int, ahu_idx: int) -> float:
        if not self._active(step):
            return 0.0
        self._refresh(step)
        return float(self._sa_jit[ahu_idx % len(self._sa_jit)])


def collect_one(args):
    scen, steps, explore_start, seed, out_dir = args
    assert not any(h in scen for h in ("building_train_1", "building_train_7", "building_train_8"))
    bldg_id = int(scen.split("/")[0].split("_")[-1])
    out_path = Path(out_dir) / f"{scen.replace('/', '__')}_s{steps}.npz"
    if out_path.exists():
        d = np.load(out_path)
        return dict(scen=scen, n=int(d["x2"].shape[0]), cached=True)

    t0 = time.time()
    ev, env, meta = er.make_env(scen, scen_root=None)
    explorer = SafeDynamicsExplorer(explore_start, seed)
    cls = mp.make_mbrl_submission_class(exact_ahu=True, record_transitions=True, explorer=explorer)
    pol = ev.initialize_policy(cls, meta, env.action_spec())
    impl = pol._impl
    er.install_reward_cache(env)
    obs, _ = env.reset()
    spec = env.action_spec()
    rng = np.random.default_rng(seed + 100)

    logs = []
    tot_r = 0.0
    for t in range(steps):
        action = ev.validate_action(ev.get_policy_action(pol, obs), spec)
        logs.append(impl._mb_step_log)
        obs, reward, term, trunc, _ = env.step(action)
        tot_r += float(reward)
        if term or trunc:
            break

    # Build exact 2-step aligned arrays:
    #   obs_t[t]   == true_t[t-1]
    #   obs_t[t+1] == true_t[t]   (exact target of Call 1)
    #   obs_t[t+2] == true_t[t+1] (exact target of Call 2)
    T = len(logs)
    keep_x1, keep_obs_t, keep_bd1, keep_wu1 = [], [], [], []
    keep_u1G, keep_u1T, keep_u1Q = [], [], []
    keep_x2, keep_te, keep_d2b, keep_gb = [], [], [], []
    keep_u2G, keep_u2T, keep_u2Q = [], [], []
    keep_t1, keep_t2, keep_w, keep_is_exp = [], [], [], []

    for t in range(2, T - 2):
        lg = logs[t]
        if lg is None or lg["x1"] is None or lg["x2"] is None:
            continue
        t_true_1 = logs[t + 1]["obs_t"]
        t_true_2 = logs[t + 2]["obs_t"]
        u2G, u2T, u2Q = lg["u2"]
        active = lg["mode"] or lg["soon"] or bool(np.any(u2G > 1e-3)) or bool(np.any(u2Q > 10.0))
        if (not active) and (rng.random() > 0.20):
            continue

        # Value-Aware Offline RL importance weight per zone:
        # proportional to marginal reward sensitivity (occupied + comfort boundary proximity!)
        c_lo, c_hi = lg["c_lo"], lg["c_hi"]
        dist_edge = np.minimum(np.abs(t_true_2 - c_lo), np.abs(t_true_2 - c_hi))
        outside_band = (t_true_2 < c_lo) | (t_true_2 > c_hi)
        if lg["mode"] and lg["occ"] > 0.0:
            vw = np.where(outside_band, 14.0, np.where(dist_edge <= 0.35, 10.0, 5.0))
        elif lg["mode"] or lg["soon"]:
            vw = np.where(dist_edge <= 0.50, 5.0, 3.0)
        else:
            vw = np.full_like(t_true_2, 1.0)

        keep_x1.append(lg["x1"])
        keep_obs_t.append(lg["obs_t"])
        keep_bd1.append(lg["base_d1"])
        keep_wu1.append(lg["wu_c1"])
        keep_u1G.append(lg["u1"][0].astype(np.float32))
        keep_u1T.append(lg["u1"][1].astype(np.float32))
        keep_u1Q.append(lg["u1"][2].astype(np.float32))

        keep_x2.append(lg["x2"])
        keep_te.append(lg["temp_est"])
        keep_d2b.append(lg["drift2_base"])
        keep_gb.append(lg["g_base"])
        keep_u2G.append(u2G)
        keep_u2T.append(u2T)
        keep_u2Q.append(u2Q)

        keep_t1.append(t_true_1)
        keep_t2.append(t_true_2)
        keep_w.append(vw.astype(np.float32))
        keep_is_exp.append(np.full(t_true_2.shape, 1 if t >= explore_start else 0, dtype=np.uint8))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    x2_cat = np.concatenate(keep_x2, axis=0)
    np.savez(
        out_path,
        x1=np.concatenate(keep_x1, axis=0),
        obs_t=np.concatenate(keep_obs_t, axis=0),
        base_d1=np.concatenate(keep_bd1, axis=0),
        wu_c1=np.concatenate(keep_wu1, axis=0),
        u1_G=np.concatenate(keep_u1G, axis=0),
        u1_Tsa=np.concatenate(keep_u1T, axis=0),
        u1_Qrh=np.concatenate(keep_u1Q, axis=0),
        x2=x2_cat,
        temp_est=np.concatenate(keep_te, axis=0),
        drift2_base=np.concatenate(keep_d2b, axis=0),
        g_base=np.concatenate(keep_gb, axis=0),
        u2_G=np.concatenate(keep_u2G, axis=0),
        u2_Tsa=np.concatenate(keep_u2T, axis=0),
        u2_Qrh=np.concatenate(keep_u2Q, axis=0),
        t_true_1=np.concatenate(keep_t1, axis=0),
        t_true_2=np.concatenate(keep_t2, axis=0),
        val_w=np.concatenate(keep_w, axis=0),
        is_exp=np.concatenate(keep_is_exp, axis=0),
        bldg_id=np.full(x2_cat.shape[0], bldg_id, dtype=np.int16),
        mean_loss=np.float64(abs(tot_r) / max(T, 1)),
        failures=np.int32(pol._failures),
    )
    info = dict(scen=scen, n=int(x2_cat.shape[0]), fail=int(pol._failures),
                mean_loss=round(abs(tot_r) / max(T, 1), 6), sec=round(time.time() - t0, 1))
    print(info, flush=True)
    return info


def main():
    out_dir = ROOT / "data" / "mbrl_shards"
    steps = 1728          # 6 full days: Sun setback + Mon-Wed clean + Thu-Fri excitation (all 5 weekdays!)
    explore_start = 1152  # Days 1-4 clean on-policy, Days 5-6 (Thu-Fri) safe off-policy excitation
    jobs = [(sc, steps, explore_start, 7000 + i, str(out_dir)) for i, sc in enumerate(TRAIN_15)]
    print(f"Collecting {len(jobs)} real-building MBRL shards ({steps} steps each) across 6 workers...", flush=True)
    t0 = time.time()
    with Pool(6) as p:
        res = list(p.imap_unordered(collect_one, jobs, chunksize=1))
    tot_n = sum(r["n"] for r in res)
    print(f"Done collecting {len(res)} shards in {(time.time()-t0)/60:.1f} min | total zone-step transitions = {tot_n:,}", flush=True)


if __name__ == "__main__":
    main()
