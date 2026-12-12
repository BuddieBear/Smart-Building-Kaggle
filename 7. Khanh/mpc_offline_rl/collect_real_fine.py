"""Collect 12 fine-scale exploration episodes on REAL shipped training buildings (building_train_2, 4, 5; V/K = 9.0-9.9)
and merge all 24 real-building shards (370k transitions, ZERO V/K domain shift!) into data/real_vk10_dataset.npz.

STRICT HOLDOUT: building_train_1, building_train_7, building_train_8 remain 100% UNSEEN!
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


class FineBehaviorSupervisor:
    """Fine-scale temporally-correlated exploration calibrated around the real-building V/K=9-10 frontier."""

    def __init__(self, mode: str, seed: int):
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        self.K = 1
        self._a_block = None
        self._block_rem = None
        self._morning_a0 = None
        self._in_pre_prev = None

    def reset(self, K: int, n_zones: int):
        self.K = K
        self._a_block = np.zeros((K, sp.ACTION_DIM), dtype=np.float64)
        self._block_rem = np.zeros(K, dtype=int)
        self._morning_a0 = np.zeros(K, dtype=np.float64)
        self._in_pre_prev = np.zeros(K, dtype=bool)

    def _draw_morning_a0(self):
        if self.mode == "b1_fine_sym":
            return float(np.clip(self.rng.normal(0.0, 0.25), -0.55, 0.55))
        if self.mode == "b3_tou_coast_fine":
            return float(self.rng.uniform(-0.35, 0.45))
        return 0.0

    def _draw_occ(self, state_i, hour):
        if self.mode == "b1_fine_sym":
            # Symmetric fine-scale exploration right around mpc (a=0)
            return np.clip(self.rng.normal(0.0, 0.22, size=3), -0.55, 0.55)
        if self.mode == "b3_tou_coast_fine":
            # Explores mild energy relaxation & late-day coasting AND mild pre-cooling under real V/K=9-10
            if hour < 11.5:
                a1 = self.rng.uniform(-0.25, 0.15)
                a2 = self.rng.uniform(-0.30, 0.25)
                a3 = self.rng.uniform(-0.45, 0.15)
            elif hour >= 16.5:
                # Late-afternoon coasting window (verified energy win on phoenix_4, singapore_6, denver_5!)
                a1 = self.rng.uniform(-0.45, 0.05)
                a2 = self.rng.uniform(0.05, 0.55)
                a3 = self.rng.uniform(-0.55, 0.05)
            else:
                # Peak TOU 11.5-16.5h
                a1 = self.rng.uniform(-0.35, 0.10)
                a2 = self.rng.uniform(-0.15, 0.45)
                a3 = self.rng.uniform(-0.50, 0.10)
            return np.array([a1, a2, a3], dtype=np.float64)
        return np.zeros(3, dtype=np.float64)

    def act(self, states, masks, step, info):
        hour = float(info.get("hour", 12.0))
        out = np.zeros((self.K, sp.ACTION_DIM), dtype=np.float64)
        for i in range(self.K):
            in_pre = masks[i, 0] > 0.5
            if in_pre and not self._in_pre_prev[i]:
                self._morning_a0[i] = self._draw_morning_a0()
            self._in_pre_prev[i] = in_pre

            if self._block_rem[i] <= 0:
                target_occ = self._draw_occ(states[i], hour)
                self._a_block[i, 1:4] = 0.25 * self._a_block[i, 1:4] + 0.75 * target_occ
                self._block_rem[i] = int(self.rng.integers(12, 30))
            else:
                self._a_block[i, 1:4] = np.clip(
                    self._a_block[i, 1:4] + self.rng.normal(0.0, 0.02, size=3), -0.60, 0.60
                )
            self._block_rem[i] -= 1
            out[i, 0] = self._morning_a0[i]
            out[i, 1:4] = self._a_block[i, 1:4]
        return out


def collect_one(args):
    scen, beh, steps, seed, shard_dir = args
    shard_path = Path(shard_dir) / f"{scen.replace('/', '__')}__{beh}_s{steps}.npz"
    if shard_path.exists():
        d = np.load(shard_path)
        return dict(shard=shard_path.name, n=int(d["states"].shape[0]),
                    mean_loss=float(d["mean_loss"]), cached=True)

    t0 = time.time()
    ev, env, meta = er.make_env(scen, scen_root=None)
    sup_cls = sp.make_submission_class(lambda: FineBehaviorSupervisor(beh, seed))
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
        max_err = max(max_err, abs(float(np.mean(rg)) - reward))
        R[t] = rg.astype(np.float32)
        t_used = t + 1
        if terminated or truncated:
            break

    T = t_used - NSTEP
    gammas = np.array([GAMMA ** k for k in range(NSTEP)], dtype=np.float32)
    R_n = np.zeros((T, K), dtype=np.float32)
    for k in range(NSTEP):
        R_n += gammas[k] * R[k : T + k]

    mean_loss = abs(tot_r) / max(t_used, 1)
    np.savez(
        shard_path,
        states=S[:T].reshape(-1, sp.STATE_DIM),
        actions=A[:T].reshape(-1, sp.ACTION_DIM),
        masks=M[:T].reshape(-1, sp.ACTION_DIM),
        rewards=R[:T].reshape(-1),
        next_states=S[1 : T + 1].reshape(-1, sp.STATE_DIM),
        nstep_returns=R_n.reshape(-1),
        nstep_next_states=S[NSTEP : T + NSTEP].reshape(-1, sp.STATE_DIM),
        mean_loss=np.float64(mean_loss),
        max_attr_err=np.float64(max_err),
        failures=np.int32(pol._failures),
    )
    info = dict(shard=shard_path.name, n=int(T * K), mean_loss=round(mean_loss, 6),
                max_err=float(f"{max_err:.2e}"), fail=int(pol._failures), sec=round(time.time() - t0, 1))
    print(info, flush=True)
    return info


def main():
    shard_dir = ROOT / "data" / "shards"
    shipped_train = [
        "building_train_2/fairbanks_2",
        "building_train_2/phoenix_6",
        "building_train_4/denver_2",
        "building_train_4/singapore_3",
        "building_train_5/atlanta_6",
        "building_train_5/fairbanks_5",
    ]
    jobs = []
    seed = 5000
    for sc in shipped_train:
        for beh in ("b1_fine_sym", "b3_tou_coast_fine"):
            jobs.append((sc, beh, 2016, seed, str(shard_dir)))
            seed += 1

    print(f"Collecting {len(jobs)} fine-scale real-building (V/K=9-10) episodes across 6 workers...", flush=True)
    t0 = time.time()
    with Pool(6) as p:
        p.map(collect_one, jobs)
    print(f"Done collecting in {(time.time()-t0)/60:.1f} min. Merging ALL real_vk10 shards...", flush=True)

    # Merge ONLY real shipped-building shards (building_train_2, 4, 5 -> 24 shards, V/K = 9.0-9.9!)
    keys = ["states", "actions", "masks", "rewards", "next_states", "nstep_returns", "nstep_next_states"]
    buf = {k: [] for k in keys}
    beh_losses = {}
    real_shards = sorted(p for p in shard_dir.glob("building_train_*.npz"))
    for spath in real_shards:
        # Safety assert: NEVER include held-out building_train_1, 7, 8!
        assert not any(h in spath.name for h in ("building_train_1", "building_train_7", "building_train_8"))
        d = np.load(spath)
        assert int(d["failures"]) == 0
        for k in keys:
            buf[k].append(d[k])
        beh = spath.stem.split("__")[2].rsplit("_s", 1)[0]
        beh_losses.setdefault(beh, []).append(float(d["mean_loss"]))

    merged = {k: np.concatenate(buf[k], axis=0) for k in keys}
    out_path = ROOT / "data" / "real_vk10_dataset.npz"
    np.savez(out_path, **merged)
    print(f"Saved {out_path} from {len(real_shards)} real-building shards: N={merged['states'].shape[0]:,} ({out_path.stat().st_size/1e6:.1f} MB)")
    for b, vals in sorted(beh_losses.items()):
        print(f"  {b:22s}: mean_loss={np.mean(vals):.6f} (n_ep={len(vals)})")
    for j in range(sp.ACTION_DIM):
        m = merged["masks"][:, j] > 0.5
        aj = merged["actions"][m, j]
        qs = np.quantile(aj, [0.05, 0.25, 0.5, 0.75, 0.95])
        print(f"  a{j}: active={100*m.mean():5.1f}% | q05={qs[0]:+.2f} q25={qs[1]:+.2f} q50={qs[2]:+.2f} q75={qs[3]:+.2f} q95={qs[4]:+.2f}")


if __name__ == "__main__":
    main()
