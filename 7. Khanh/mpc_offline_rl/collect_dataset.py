"""Collect diverse, temporally-correlated Offline RL trajectories on compact + shipped training scenarios.

STRICT HOLDOUT GUARANTEE:
  - NEVER touches building_train_1, building_train_7, building_train_8 (15 shipped scenarios held out!)
  - NEVER touches building_ood_1, building_ood_2 (6 compact OOD scenarios held out!)

Each trajectory saves a per-episode shard under mpc_offline_rl/data/shards/ (resumable),
then merges into mpc_offline_rl/data/offline_dataset.npz with both 1-step and n=6-step (30-min)
Bellman targets (gamma=0.985, continuing-task formulation with done=0).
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
import supervisory_policy as sp
from reward_attrib import PerAhuRewardAttributor

GAMMA = 0.985
NSTEP = 6


class BehaviorSupervisor:
    """Temporally-correlated supervisory exploration policies (persistent multi-hour / per-morning draws)."""

    def __init__(self, mode: str, seed: int):
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.K = 1
        self.n_zones = 1
        self._a_block = None
        self._block_rem = None
        self._morning_a0 = None
        self._in_pre_prev = None

    def reset(self, K: int, n_zones: int):
        self.K = K
        self.n_zones = n_zones
        self._a_block = np.zeros((K, sp.ACTION_DIM), dtype=np.float64)
        self._block_rem = np.zeros(K, dtype=int)
        self._morning_a0 = np.zeros(K, dtype=np.float64)
        self._in_pre_prev = np.zeros(K, dtype=bool)

    def _draw_morning_a0(self, state_i):
        t_out = state_i[20] * 20.0 + 290.0
        long_sb = state_i[7] > 0.5
        if self.mode == "b0_expert":
            return 0.0
        if self.mode == "b1_ou_mild":
            return float(self.rng.uniform(-0.7, 0.7))
        if self.mode == "b2_ou_wide":
            return float(self.rng.uniform(-1.0, 1.0))
        if self.mode == "b3_tou_precool_coast":
            # In warm weather test eco precool (a0<0); in mild test delayed preheat (a0<0)
            return float(self.rng.uniform(-1.0, 0.1))
        if self.mode == "b4_cold_preheat_energy":
            if t_out < 270.0 or long_sb:
                return float(self.rng.uniform(-0.6, 1.0))
            return float(self.rng.uniform(-1.0, 0.1))
        return 0.0

    def _draw_occ_block(self, state_i, hour):
        if self.mode == "b0_expert":
            return np.zeros(3, dtype=np.float64)
        if self.mode == "b1_ou_mild":
            return np.clip(self.rng.normal(0.0, 0.38, size=3), -1.0, 1.0)
        if self.mode == "b2_ou_wide":
            # Rich coverage across [-1, 1]^3 with good density in energy-saving quadrant
            a1 = self.rng.uniform(-1.0, 0.6) if self.rng.random() < 0.75 else self.rng.uniform(0.0, 1.0)
            a2 = self.rng.uniform(-0.8, 1.0)
            a3 = self.rng.uniform(-1.0, 0.4) if self.rng.random() < 0.8 else self.rng.uniform(-0.2, 1.0)
            return np.array([a1, a2, a3], dtype=np.float64)
        if self.mode == "b3_tou_precool_coast":
            # Morning (06-12h): pre-cool (a2 < 0) in warm weather; peak/late (12-19h): relax & coast
            if hour < 12.0:
                a1 = self.rng.uniform(-0.6, 0.1)
                a2 = self.rng.uniform(-0.85, -0.10) if state_i[20] > -0.2 else self.rng.uniform(-0.2, 0.5)
                a3 = self.rng.uniform(-0.85, 0.0)
            elif hour >= 17.5:
                a1 = self.rng.uniform(-0.95, -0.25)
                a2 = self.rng.uniform(0.30, 0.95)
                a3 = self.rng.uniform(-1.0, -0.45)
            else:
                a1 = self.rng.uniform(-0.75, -0.05)
                a2 = self.rng.uniform(0.15, 0.85)
                a3 = self.rng.uniform(-0.95, -0.20)
            return np.array([a1, a2, a3], dtype=np.float64)
        if self.mode == "b4_cold_preheat_energy":
            # Calibrated comfort_cost around theoretical K/N frontier: log(54500*(K/N)/65000)/2.5
            k_over_n = max(state_i[31] / 10.0, 0.02)
            a3_center = float(np.clip(np.log(max(54500.0 * k_over_n / 65000.0, 0.05)) / sp.COMFORT_COST_LOG_SCALE, -1.0, 0.5))
            a1 = float(np.clip(self.rng.normal(-0.30, 0.35), -1.0, 0.6))
            a2 = float(np.clip(self.rng.normal(0.25, 0.35), -0.6, 1.0))
            a3 = float(np.clip(self.rng.normal(a3_center, 0.30), -1.0, 0.5))
            return np.array([a1, a2, a3], dtype=np.float64)
        return np.zeros(3, dtype=np.float64)

    def act(self, states, masks, step, info):
        if self.mode == "b0_expert":
            return np.zeros((self.K, sp.ACTION_DIM), dtype=np.float64)
        hour = float(info.get("hour", 12.0))
        out = np.zeros((self.K, sp.ACTION_DIM), dtype=np.float64)
        for i in range(self.K):
            in_pre = masks[i, 0] > 0.5
            if in_pre and not self._in_pre_prev[i]:
                # New morning pre-conditioning window -> draw one persistent a0 for this morning
                self._morning_a0[i] = self._draw_morning_a0(states[i])
            self._in_pre_prev[i] = in_pre

            if self._block_rem[i] <= 0:
                target_occ = self._draw_occ_block(states[i], hour)
                # Smooth AR(1) blending across 1-3h blocks (12-36 steps)
                self._a_block[i, 1:4] = 0.25 * self._a_block[i, 1:4] + 0.75 * target_occ
                self._block_rem[i] = int(self.rng.integers(12, 37))
            else:
                # Tiny local jitter so critic sees smooth continuity
                self._a_block[i, 1:4] = np.clip(
                    self._a_block[i, 1:4] + self.rng.normal(0.0, 0.03, size=3), -1.0, 1.0
                )
            self._block_rem[i] -= 1
            out[i, 0] = self._morning_a0[i]
            out[i, 1:4] = self._a_block[i, 1:4]
        return out


def collect_one(args):
    scen, scen_root, beh, steps, seed, shard_dir = args
    shard_path = Path(shard_dir) / f"{scen.replace('/', '__')}__{beh}_s{steps}.npz"
    if shard_path.exists():
        d = np.load(shard_path)
        return dict(shard=shard_path.name, n=int(d["states"].shape[0]),
                    mean_loss=float(d["mean_loss"]), max_err=float(d["max_attr_err"]), sec=0.0, cached=True)

    t0 = time.time()
    ev, env, meta = er.make_env(scen, scen_root=scen_root)
    sup_cls = sp.make_submission_class(lambda: BehaviorSupervisor(beh, seed))
    pol = ev.initialize_policy(sup_cls, meta, env.action_spec())
    impl = pol._impl
    attrib = PerAhuRewardAttributor(env, impl)
    K = len(impl.groups)

    er.install_reward_cache(env)
    obs, _ = env.reset()
    spec = env.action_spec()

    S = np.zeros((steps, K, sp.STATE_DIM), dtype=np.float32)
    A = np.zeros((steps, K, sp.ACTION_DIM), dtype=np.float32)
    M = np.zeros((steps, K, sp.ACTION_DIM), dtype=np.float32)
    R = np.zeros((steps, K), dtype=np.float32)

    tot_r = 0.0
    max_err = 0.0
    t_used = 0
    for t in range(steps):
        action = ev.validate_action(ev.get_policy_action(pol, obs), spec)
        S[t] = impl._sup_last_obs_states
        A[t] = impl._sup_last_actions
        M[t] = impl._sup_last_masks

        obs, reward, terminated, truncated, _ = env.step(action)
        reward = float(reward)
        tot_r += reward
        ri, rr = env._cached_reward_pair
        rg = attrib.attribute(ri, rr, impl)
        err = abs(float(np.mean(rg)) - reward)
        if err > max_err:
            max_err = err
        R[t] = rg.astype(np.float32)
        t_used = t + 1
        if terminated or truncated:
            break

    # Trim to valid multi-step horizon [0 .. t_used - NSTEP - 1] (continuing task -> done=0)
    T = t_used - NSTEP
    assert T > 0
    # Compute exact NSTEP discounted returns for each group
    gammas = np.array([GAMMA ** k for k in range(NSTEP)], dtype=np.float32)
    R_n = np.zeros((T, K), dtype=np.float32)
    for k in range(NSTEP):
        R_n += gammas[k] * R[k : T + k]

    # Flatten (T, K, ...) -> (T*K, ...)
    states = S[:T].reshape(-1, sp.STATE_DIM)
    actions = A[:T].reshape(-1, sp.ACTION_DIM)
    masks = M[:T].reshape(-1, sp.ACTION_DIM)
    rewards = R[:T].reshape(-1)
    next_states = S[1 : T + 1].reshape(-1, sp.STATE_DIM)
    nstep_returns = R_n.reshape(-1)
    nstep_next_states = S[NSTEP : T + NSTEP].reshape(-1, sp.STATE_DIM)

    mean_loss = abs(tot_r) / max(t_used, 1)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        shard_path,
        states=states,
        actions=actions,
        masks=masks,
        rewards=rewards,
        next_states=next_states,
        nstep_returns=nstep_returns,
        nstep_next_states=nstep_next_states,
        mean_loss=np.float64(mean_loss),
        max_attr_err=np.float64(max_err),
        failures=np.int32(pol._failures),
    )
    dt = time.time() - t0
    info = dict(shard=shard_path.name, n=int(states.shape[0]), mean_loss=round(mean_loss, 6),
                max_err=float(f"{max_err:.2e}"), fail=int(pol._failures), sec=round(dt, 1), cached=False)
    print(info, flush=True)
    return info


def main():
    rl_root = str(ROOT / "rl_scenarios")
    shipped_root = None  # defaults to starter-kit training_scenarios
    shard_dir = ROOT / "data" / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    compact_scens = sorted(
        f"{b.name}/{w.name}"
        for b in (ROOT / "rl_scenarios").iterdir() if b.is_dir()
        for w in b.iterdir() if (w / "config.gin").exists()
    )
    behaviors = ["b0_expert", "b1_ou_mild", "b2_ou_wide", "b3_tou_precool_coast", "b4_cold_preheat_energy"]

    jobs = []
    seed = 1000
    # 1. 16 compact scenarios x 5 behavior policies x 4320 steps (15 days)
    for sc in compact_scens:
        for beh in behaviors:
            jobs.append((sc, rl_root, beh, 4320, seed, str(shard_dir)))
            seed += 1

    # 2. 6 real shipped training scenarios (b2, b4, b5 ONLY — b1, b7, b8 strictly held out!) x 2 behaviors x 2016 steps
    shipped_train = [
        "building_train_2/fairbanks_2",
        "building_train_2/phoenix_6",
        "building_train_4/denver_2",
        "building_train_4/singapore_3",
        "building_train_5/atlanta_6",
        "building_train_5/fairbanks_5",
    ]
    for sc in shipped_train:
        for beh in ("b0_expert", "b2_ou_wide"):
            jobs.append((sc, shipped_root, beh, 2016, seed, str(shard_dir)))
            seed += 1

    print(f"Collecting {len(jobs)} offline episodes across 6 workers...", flush=True)
    t0 = time.time()
    with Pool(6) as p:
        results = list(p.imap_unordered(collect_one, jobs, chunksize=1))
    print(f"\nCollection finished in {(time.time() - t0)/60:.1f} min. Merging shards...", flush=True)

    # Merge all shards into one clean float32 dataset
    keys = ["states", "actions", "masks", "rewards", "next_states", "nstep_returns", "nstep_next_states"]
    buf = {k: [] for k in keys}
    beh_losses = {}
    for spath in sorted(shard_dir.glob("*.npz")):
        d = np.load(spath)
        assert int(d["failures"]) == 0, f"Shard {spath.name} had failures!"
        assert float(d["max_attr_err"]) < 1e-4, f"Shard {spath.name} attribution error {d['max_attr_err']}"
        for k in keys:
            arr = d[k]
            assert np.isfinite(arr).all(), f"Non-finite in {spath.name}:{k}"
            buf[k].append(arr)
        beh_name = spath.stem.split("__")[2].rsplit("_s", 1)[0]
        beh_losses.setdefault(beh_name, []).append(float(d["mean_loss"]))

    merged = {k: np.concatenate(buf[k], axis=0) for k in keys}
    out_path = ROOT / "data" / "offline_dataset.npz"
    np.savez(out_path, **merged)
    N = merged["states"].shape[0]
    print(f"Saved {out_path} with N={N:,} per-AHU transitions ({out_path.stat().st_size / 1e6:.1f} MB)")
    print("Behavior policy mean_loss summary (lower is better):")
    for b, vals in sorted(beh_losses.items()):
        print(f"  {b:25s}: mean_loss={np.mean(vals):.6f} (n_ep={len(vals)})")
    print("Action coverage (on active masked entries):")
    for j in range(sp.ACTION_DIM):
        m = merged["masks"][:, j] > 0.5
        aj = merged["actions"][m, j]
        qs = np.quantile(aj, [0.05, 0.25, 0.5, 0.75, 0.95])
        print(f"  a{j}: active={100*m.mean():5.1f}% | q05={qs[0]:+.2f} q25={qs[1]:+.2f} q50={qs[2]:+.2f} q75={qs[3]:+.2f} q95={qs[4]:+.2f}")


if __name__ == "__main__":
    main()
