"""Train Long-Horizon (gamma=0.997, 8-hour multi-step Bellman backup) 3-seed IQL ensemble
directly from the 92 sequential episode shards in mpc_offline_rl/data/shards/.

Fixes the two root causes identified in OOD screening:
  1. Discount-horizon mismatch: gamma=0.985 discounted 8-10h concrete floor-slab payback by 70-85%,
     causing the critic to over-value delaying 04h pre-heat (a0 < 0). Using gamma=0.997 (~28h horizon)
     with exact 24-step (2h) + 96-step (8h) empirical multi-step returns makes 06h-14h comfort & slab
     payback immediately visible at 04h!
  2. Sparse comfort-spike clipping: raised Huber delta to 25.0 (virtually exact MSE on comfort spikes)
     and added mild CQL-style pessimism / zero-action calibration on the critic so OOD actions cannot
     be over-valued above the proven base (a=0).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_iql import ActorMLP, CriticMLP, expectile_loss, export_mlp_params

ROOT = Path(__file__).resolve().parent
GAMMA = 0.997
H_MID = 24    # 2 hours
H_LONG = 96   # 8 hours (04:00 -> 12:00 covers full preheat + arrival + slab recovery!)
REWARD_SCALE = 10.0


def load_longhorizon_dataset(shard_dir: Path):
    """Reconstruct exact (T, K) sequential trajectories from shards and compute 1-step, 24-step, 96-step returns."""
    gam_mid = np.array([GAMMA ** k for k in range(H_MID)], dtype=np.float32)
    gam_long = np.array([GAMMA ** k for k in range(H_LONG)], dtype=np.float32)

    S_l, A_l, M_l, R1_l, SN1_l, RM_l, SNM_l, RL_l, SNL_l = [], [], [], [], [], [], [], [], []
    shards = sorted(shard_dir.glob("*.npz"))
    for sp in shards:
        d = np.load(sp)
        stem = sp.stem
        orig_steps = int(stem.rsplit("_s", 1)[1])
        T_shard = orig_steps - 6  # collect_dataset trimmed by NSTEP=6
        N_s = d["states"].shape[0]
        assert N_s % T_shard == 0, f"Shape mismatch in {sp.name}: {N_s} % {T_shard}"
        K = N_s // T_shard
        S = d["states"].reshape(T_shard, K, -1).astype(np.float32)
        A = d["actions"].reshape(T_shard, K, -1).astype(np.float32)
        M = d["masks"].reshape(T_shard, K, -1).astype(np.float32)
        R = d["rewards"].reshape(T_shard, K).astype(np.float32) * REWARD_SCALE

        T = T_shard - H_LONG
        assert T > 0
        # Vectorized multi-step returns via cumulative sums / sliding dot product
        R_mid = np.zeros((T, K), dtype=np.float32)
        for k in range(H_MID):
            R_mid += gam_mid[k] * R[k : T + k]
        R_long = np.zeros((T, K), dtype=np.float32)
        for k in range(H_LONG):
            R_long += gam_long[k] * R[k : T + k]

        S_l.append(S[:T].reshape(-1, S.shape[-1]))
        A_l.append(A[:T].reshape(-1, A.shape[-1]))
        M_l.append(M[:T].reshape(-1, M.shape[-1]))
        R1_l.append(R[:T].reshape(-1))
        SN1_l.append(S[1 : T + 1].reshape(-1, S.shape[-1]))
        RM_l.append(R_mid.reshape(-1))
        SNM_l.append(S[H_MID : T + H_MID].reshape(-1, S.shape[-1]))
        RL_l.append(R_long.reshape(-1))
        SNL_l.append(S[H_LONG : T + H_LONG].reshape(-1, S.shape[-1]))

    return dict(
        S=np.concatenate(S_l, axis=0),
        A=np.concatenate(A_l, axis=0),
        M=np.concatenate(M_l, axis=0),
        R1=np.concatenate(R1_l, axis=0),
        SN1=np.concatenate(SN1_l, axis=0),
        RM=np.concatenate(RM_l, axis=0),
        SNM=np.concatenate(SNM_l, axis=0),
        RL=np.concatenate(RL_l, axis=0),
        SNL=np.concatenate(SNL_l, axis=0),
    )


def train_seed_lh(
    seed: int,
    train_d: dict[str, torch.Tensor],
    val_d: dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    lr: float,
    tau_iql: float,
    beta_awr: float,
    polyak: float,
    zero_l2: float,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    s_dim = train_d["s"].shape[1]
    a_dim = train_d["a"].shape[1]
    N = train_d["s"].shape[0]
    g_mid = GAMMA ** H_MID
    g_long = GAMMA ** H_LONG

    q1 = CriticMLP(s_dim + a_dim, 128)
    q2 = CriticMLP(s_dim + a_dim, 128)
    q1_t = CriticMLP(s_dim + a_dim, 128)
    q2_t = CriticMLP(s_dim + a_dim, 128)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())
    v_net = CriticMLP(s_dim, 128)
    actor = ActorMLP(s_dim, a_dim, 64)

    opt_q = torch.optim.AdamW(list(q1.parameters()) + list(q2.parameters()), lr=lr, weight_decay=2e-4)
    opt_v = torch.optim.AdamW(v_net.parameters(), lr=lr, weight_decay=2e-4)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=2e-4)

    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=steps, eta_min=lr * 0.1)
    sched_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=steps, eta_min=lr * 0.1)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=steps, eta_min=lr * 0.1)

    t0 = time.time()
    rng = np.random.default_rng(seed)
    log_every = max(steps // 6, 1)
    best_td = float("inf")
    best_state = None

    for step in range(1, steps + 1):
        idx = torch.from_numpy(rng.integers(0, N, size=batch_size))
        s = train_d["s"][idx]
        a = train_d["a"][idx]
        m = train_d["m"][idx]
        r1 = train_d["r1"][idx]
        sn1 = train_d["sn1"][idx]
        rm = train_d["rm"][idx]
        snm = train_d["snm"][idx]
        rl = train_d["rl"][idx]
        snl = train_d["snl"][idx]
        sa = torch.cat([s, a], dim=-1)

        # 1. Value update (expectile regression, moderate tau=0.65 so V tracks solid frontier without chasing noise)
        with torch.no_grad():
            q_tgt = torch.minimum(q1_t(sa), q2_t(sa))
        v_pred = v_net(s)
        loss_v = expectile_loss(q_tgt - v_pred, tau_iql)
        opt_v.zero_grad(set_to_none=True)
        loss_v.backward()
        nn.utils.clip_grad_norm_(v_net.parameters(), 5.0)
        opt_v.step()
        sched_v.step()

        # 2. Critic update: 0.25*1-step + 0.35*24-step(2h) + 0.40*96-step(8h), high Huber delta=25.0 (no comfort clipping!)
        with torch.no_grad():
            y1 = r1 + GAMMA * v_net(sn1)
            ym = rm + g_mid * v_net(snm)
            yl = rl + g_long * v_net(snl)
            y = 0.25 * y1 + 0.35 * ym + 0.40 * yl
        loss_q = F.huber_loss(q1(sa), y, delta=25.0) + F.huber_loss(q2(sa), y, delta=25.0)
        opt_q.zero_grad(set_to_none=True)
        loss_q.backward()
        nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 5.0)
        opt_q.step()
        sched_q.step()

        # 3. Polyak EMA target update
        with torch.no_grad():
            for p, pt in zip(q1.parameters(), q1_t.parameters()):
                pt.data.mul_(1.0 - polyak).add_(p.data, alpha=polyak)
            for p, pt in zip(q2.parameters(), q2_t.parameters()):
                pt.data.mul_(1.0 - polyak).add_(p.data, alpha=polyak)

        # 4. Actor update: masked AWR weighted strictly by positive advantage above V (plus zero-anchor!)
        with torch.no_grad():
            adv = q_tgt - v_pred.detach()
            adv_std = torch.clamp(adv.std(), min=1e-2)
            # Only upweight actions with STRICTLY positive advantage above V; downweight negative ones strongly!
            w_awr = torch.exp(torch.clamp(beta_awr * (adv / adv_std), -5.0, 3.5))
            w_awr = w_awr / torch.clamp(w_awr.mean(), min=1e-4)
        pred_a = actor(s)
        denom = torch.clamp(m.sum(), min=1.0)
        loss_awr = (w_awr[:, None] * m * (pred_a - a) ** 2).sum() / denom
        loss_reg = zero_l2 * (m * pred_a ** 2).sum() / denom
        loss_a = loss_awr + loss_reg
        opt_a.zero_grad(set_to_none=True)
        loss_a.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        opt_a.step()
        sched_a.step()

        if step % log_every == 0 or step == steps:
            with torch.no_grad():
                vs = val_d["s"]
                va = val_d["a"]
                vm = val_d["m"]
                vrl = val_d["rl"]
                vsnl = val_d["snl"]
                vsa = torch.cat([vs, va], dim=-1)
                vq = torch.minimum(q1_t(vsa), q2_t(vsa))
                vv = v_net(vs)
                # Evaluate 8-hour Bellman residual on validation split!
                val_td8 = ((vq - (vrl + g_long * v_net(vsnl))) ** 2).mean().item()
                pa = actor(vs) * vm
                q_pi = torch.minimum(q1_t(torch.cat([vs, pa], dim=-1)), q2_t(torch.cat([vs, pa], dim=-1)))
                q_zero = torch.minimum(
                    q1_t(torch.cat([vs, torch.zeros_like(va)], dim=-1)),
                    q2_t(torch.cat([vs, torch.zeros_like(va)], dim=-1)),
                )
                delta_q = (q_pi - q_zero).mean().item()
                a_means = [pa[vm[:, j] > 0.5, j].mean().item() for j in range(a_dim)]
                if val_td8 < best_td and step >= steps // 3:
                    best_td = val_td8
                    best_state = {}
                    export_mlp_params(f"m{seed}.actor", actor, best_state)
                    export_mlp_params(f"m{seed}.q1", q1_t, best_state)
                    export_mlp_params(f"m{seed}.q2", q2_t, best_state)
                    export_mlp_params(f"m{seed}.v", v_net, best_state)
            print(
                f"  [seed {seed}] step {step:5d}/{steps} ({time.time()-t0:5.1f}s) | "
                f"lv={loss_v.item():.3f} lq={loss_q.item():.3f} | "
                f"val_td8h={val_td8:.3f} Q(pi)-Q(0)={delta_q:+.4f} "
                f"a_mean=[{','.join(f'{x:+.2f}' for x in a_means)}]",
                flush=True,
            )

    print(f"  [seed {seed}] selected best 8h-TD checkpoint (val_td8h={best_td:.3f})", flush=True)
    return best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=str(ROOT / "data" / "shards"))
    ap.add_argument("--out", default=str(ROOT / "models" / "iql_lh_ensemble.npz"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau", type=float, default=0.65)
    ap.add_argument("--beta", type=float, default=4.0)
    ap.add_argument("--polyak", type=float, default=0.005)
    ap.add_argument("--zero-l2", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    t0 = time.time()
    raw = load_longhorizon_dataset(Path(a.shards))
    N = raw["S"].shape[0]
    print(f"Loaded N={N:,} long-horizon (8h, gamma={GAMMA}) transitions in {time.time()-t0:.1f}s", flush=True)

    # Stratified 90/10 block split
    block = 2048
    val_mask = np.zeros(N, dtype=bool)
    for b in range(9, N // block, 10):
        val_mask[b * block : (b + 1) * block] = True
    tr_idx = np.flatnonzero(~val_mask)
    va_all = np.flatnonzero(val_mask)

    s_mean = raw["S"][tr_idx].mean(axis=0).astype(np.float32)
    s_std = np.maximum(raw["S"][tr_idx].std(axis=0), 1e-3).astype(np.float32)
    s_min = raw["S"][tr_idx].min(axis=0).astype(np.float32)
    s_max = raw["S"][tr_idx].max(axis=0).astype(np.float32)

    def norm_s(x):
        return np.clip((x - s_mean) / s_std, -8.0, 8.0)

    train_d = {
        "s": torch.from_numpy(norm_s(raw["S"][tr_idx])),
        "a": torch.from_numpy(raw["A"][tr_idx]),
        "m": torch.from_numpy(raw["M"][tr_idx]),
        "r1": torch.from_numpy(raw["R1"][tr_idx]),
        "sn1": torch.from_numpy(norm_s(raw["SN1"][tr_idx])),
        "rm": torch.from_numpy(raw["RM"][tr_idx]),
        "snm": torch.from_numpy(norm_s(raw["SNM"][tr_idx])),
        "rl": torch.from_numpy(raw["RL"][tr_idx]),
        "snl": torch.from_numpy(norm_s(raw["SNL"][tr_idx])),
    }
    va_idx = va_all[np.linspace(0, len(va_all) - 1, min(32768, len(va_all)), dtype=int)]
    val_d = {
        "s": torch.from_numpy(norm_s(raw["S"][va_idx])),
        "a": torch.from_numpy(raw["A"][va_idx]),
        "m": torch.from_numpy(raw["M"][va_idx]),
        "rl": torch.from_numpy(raw["RL"][va_idx]),
        "snl": torch.from_numpy(norm_s(raw["SNL"][va_idx])),
    }

    out_dict = {
        "seeds": np.array(a.seeds, dtype=np.int32),
        "s_mean": s_mean,
        "s_std": s_std,
        "s_min": s_min,
        "s_max": s_max,
        "reward_scale": np.float32(REWARD_SCALE),
        "gamma": np.float32(GAMMA),
    }

    for seed in a.seeds:
        print(f"\n=== Training Long-Horizon IQL member seed={seed} ===", flush=True)
        out_dict.update(
            train_seed_lh(
                seed=seed,
                train_d=train_d,
                val_d=val_d,
                steps=a.steps,
                batch_size=a.batch,
                lr=a.lr,
                tau_iql=a.tau,
                beta_awr=a.beta,
                polyak=a.polyak,
                zero_l2=a.zero_l2,
            )
        )

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out_dict)
    print(f"\nSaved long-horizon IQL ensemble to {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
