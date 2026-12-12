"""Train a 3-seed Implicit Q-Learning (IQL) ensemble on the offline per-AHU-group dataset.

Algorithm (Kostrikov et al., ICLR 2022) with hybrid 1-step + 6-step (30-min) Bellman backup:
  - Value network V_psi(s): expectile regression (tau=0.75) against min(Q1_bar, Q2_bar).
  - Twin Critics Q1, Q2(s, a): Huber TD loss against 0.5*y^(1) + 0.5*y^(6), gamma=0.985 (~5.6h horizon).
  - Actor pi_phi(s) in [-1, 1]^4: masked Advantage-Weighted Regression (AWR) + tiny zero-anchor L2.
  - Exports compact pure-NumPy weights (Actor + Target Critics + normalization stats) to .npz.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
GAMMA = 0.985
NSTEP = 6
REWARD_SCALE = 10.0


class CriticMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.fc0 = nn.Linear(in_dim, hidden)
        self.ln0 = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.ln0(self.fc0(x)))
        x = F.silu(self.ln1(self.fc1(x)))
        return self.fc2(x).squeeze(-1)


class ActorMLP(nn.Module):
    def __init__(self, s_dim: int, a_dim: int, hidden: int = 64):
        super().__init__()
        self.fc0 = nn.Linear(s_dim, hidden)
        self.ln0 = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, a_dim)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.ln0(self.fc0(s)))
        x = F.silu(self.ln1(self.fc1(x)))
        return torch.tanh(self.fc2(x))


def expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
    weight = torch.where(diff > 0, tau, 1.0 - tau)
    return (weight * (diff ** 2)).mean()


def export_mlp_params(prefix: str, mod: nn.Module, out: dict):
    for name, p in mod.named_parameters():
        out[f"{prefix}.{name}"] = p.detach().cpu().numpy().astype(np.float32)


def train_one_seed(
    seed: int,
    data: dict[str, torch.Tensor],
    val_data: dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    lr: float,
    tau_iql: float,
    beta_awr: float,
    polyak: float,
    nstep_weight: float,
    zero_l2: float,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    s_dim = data["s"].shape[1]
    a_dim = data["a"].shape[1]
    N = data["s"].shape[0]
    gamma_n = GAMMA ** NSTEP

    q1 = CriticMLP(s_dim + a_dim, 128)
    q2 = CriticMLP(s_dim + a_dim, 128)
    q1_t = CriticMLP(s_dim + a_dim, 128)
    q2_t = CriticMLP(s_dim + a_dim, 128)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())
    v_net = CriticMLP(s_dim, 128)
    actor = ActorMLP(s_dim, a_dim, 64)

    opt_q = torch.optim.AdamW(list(q1.parameters()) + list(q2.parameters()), lr=lr, weight_decay=1e-4)
    opt_v = torch.optim.AdamW(v_net.parameters(), lr=lr, weight_decay=1e-4)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-4)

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
        s = data["s"][idx]
        a = data["a"][idx]
        m = data["m"][idx]
        r = data["r"][idx]
        sn = data["sn"][idx]
        rn = data["rn"][idx]
        snn = data["snn"][idx]
        sa = torch.cat([s, a], dim=-1)

        # 1. Value update (expectile regression against twin target critics)
        with torch.no_grad():
            q_tgt = torch.minimum(q1_t(sa), q2_t(sa))
        v_pred = v_net(s)
        loss_v = expectile_loss(q_tgt - v_pred, tau_iql)
        opt_v.zero_grad(set_to_none=True)
        loss_v.backward()
        nn.utils.clip_grad_norm_(v_net.parameters(), 5.0)
        opt_v.step()
        sched_v.step()

        # 2. Twin Critic update (hybrid 1-step + n-step Bellman target, Huber delta=2.0 on 10x reward scale)
        with torch.no_grad():
            y1 = r + GAMMA * v_net(sn)
            yn = rn + gamma_n * v_net(snn)
            y = (1.0 - nstep_weight) * y1 + nstep_weight * yn
        loss_q = F.huber_loss(q1(sa), y, delta=2.0) + F.huber_loss(q2(sa), y, delta=2.0)
        opt_q.zero_grad(set_to_none=True)
        loss_q.backward()
        nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 5.0)
        opt_q.step()
        sched_q.step()

        # 3. Polyak target update
        with torch.no_grad():
            for p, pt in zip(q1.parameters(), q1_t.parameters()):
                pt.data.mul_(1.0 - polyak).add_(p.data, alpha=polyak)
            for p, pt in zip(q2.parameters(), q2_t.parameters()):
                pt.data.mul_(1.0 - polyak).add_(p.data, alpha=polyak)

        # 4. Actor update (masked AWR + tiny zero-anchor L2)
        with torch.no_grad():
            adv = q_tgt - v_pred.detach()
            adv_std = torch.clamp(adv.std(), min=1e-2)
            # Center & scale advantage so top-advantage in-dataset actions dominate cleanly
            z_adv = (adv - adv.mean()) / adv_std
            w_awr = torch.exp(torch.clamp(beta_awr * z_adv, -4.0, 4.0))
            w_awr = w_awr / torch.clamp(w_awr.mean(), min=1e-4)
        pred_a = actor(s)
        sq_err = (pred_a - a) ** 2
        denom = torch.clamp(m.sum(), min=1.0)
        loss_awr = (w_awr[:, None] * m * sq_err).sum() / denom
        loss_reg = zero_l2 * (m * (pred_a ** 2)).sum() / denom
        loss_a = loss_awr + loss_reg
        opt_a.zero_grad(set_to_none=True)
        loss_a.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
        opt_a.step()
        sched_a.step()

        if step % log_every == 0 or step == steps:
            with torch.no_grad():
                vs = val_data["s"]
                va = val_data["a"]
                vm = val_data["m"]
                vr = val_data["r"]
                vsn = val_data["sn"]
                vsa = torch.cat([vs, va], dim=-1)
                vq = torch.minimum(q1_t(vsa), q2_t(vsa))
                vv = v_net(vs)
                val_q_mse = ((vq - (vr + GAMMA * v_net(vsn))) ** 2).mean().item()
                val_adv_mean = (vq - vv).mean().item()
                pa = actor(vs)
                pa_m = pa * vm
                q_pi = torch.minimum(q1_t(torch.cat([vs, pa_m], dim=-1)), q2_t(torch.cat([vs, pa_m], dim=-1)))
                q_zero = torch.minimum(
                    q1_t(torch.cat([vs, torch.zeros_like(va)], dim=-1)),
                    q2_t(torch.cat([vs, torch.zeros_like(va)], dim=-1)),
                )
                delta_q = (q_pi - q_zero).mean().item()
                a_abs = pa_m[vm > 0.5].abs().mean().item() if (vm > 0.5).any() else 0.0
                if val_q_mse < best_td and step >= steps // 3:
                    best_td = val_q_mse
                    best_state = {}
                    export_mlp_params(f"m{seed}.actor", actor, best_state)
                    export_mlp_params(f"m{seed}.q1", q1_t, best_state)
                    export_mlp_params(f"m{seed}.q2", q2_t, best_state)
                    export_mlp_params(f"m{seed}.v", v_net, best_state)
            print(
                f"  [seed {seed}] step {step:6d}/{steps} ({time.time()-t0:5.1f}s) | "
                f"lv={loss_v.item():.4f} lq={loss_q.item():.4f} la={loss_a.item():.4f} | "
                f"val_td={val_q_mse:.4f} Q(pi)-Q(0)={delta_q:+.4f} |a|={a_abs:.3f} adv={val_adv_mean:+.3f}",
                flush=True,
            )

    if best_state is not None:
        print(f"  [seed {seed}] selected best-val-TD checkpoint (val_td={best_td:.4f})", flush=True)
        return best_state
    params = {}
    export_mlp_params(f"m{seed}.actor", actor, params)
    export_mlp_params(f"m{seed}.q1", q1_t, params)
    export_mlp_params(f"m{seed}.q2", q2_t, params)
    export_mlp_params(f"m{seed}.v", v_net, params)
    return params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "offline_dataset.npz"))
    ap.add_argument("--out", default=str(ROOT / "models" / "iql_ensemble.npz"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    ap.add_argument("--steps", type=int, default=45000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau", type=float, default=0.75)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--polyak", type=float, default=0.005)
    ap.add_argument("--nstep-weight", type=float, default=0.5)
    ap.add_argument("--zero-l2", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    print(f"Loading {a.data}...", flush=True)
    raw = np.load(a.data)
    S = raw["states"].astype(np.float32)
    A = raw["actions"].astype(np.float32)
    M = raw["masks"].astype(np.float32)
    R = raw["rewards"].astype(np.float32) * REWARD_SCALE
    SN = raw["next_states"].astype(np.float32)
    RN = raw["nstep_returns"].astype(np.float32) * REWARD_SCALE
    SNN = raw["nstep_next_states"].astype(np.float32)

    N = S.shape[0]
    print(f"Dataset N={N:,}, s_dim={S.shape[1]}, a_dim={A.shape[1]}", flush=True)

    # Stratified 90/10 block split across all merged shards so train/val both span all climates
    block = 2048
    n_blocks = N // block
    block_ids = np.arange(n_blocks)
    val_mask = np.zeros(N, dtype=bool)
    for b in block_ids[9::10]:
        val_mask[b * block : (b + 1) * block] = True
    tr_idx = np.flatnonzero(~val_mask)
    va_idx_all = np.flatnonzero(val_mask)

    s_mean = S[tr_idx].mean(axis=0).astype(np.float32)
    s_std = np.maximum(S[tr_idx].std(axis=0), 1e-3).astype(np.float32)
    s_min = S[tr_idx].min(axis=0).astype(np.float32)
    s_max = S[tr_idx].max(axis=0).astype(np.float32)

    def norm_s(x):
        return np.clip((x - s_mean) / s_std, -8.0, 8.0)

    train_d = {
        "s": torch.from_numpy(norm_s(S[tr_idx])),
        "a": torch.from_numpy(A[tr_idx]),
        "m": torch.from_numpy(M[tr_idx]),
        "r": torch.from_numpy(R[tr_idx]),
        "sn": torch.from_numpy(norm_s(SN[tr_idx])),
        "rn": torch.from_numpy(RN[tr_idx]),
        "snn": torch.from_numpy(norm_s(SNN[tr_idx])),
    }
    # Subsample up to 32k stratified val transitions for fast monitoring
    val_idx = va_idx_all[np.linspace(0, len(va_idx_all) - 1, min(32768, len(va_idx_all)), dtype=int)]
    val_d = {
        "s": torch.from_numpy(norm_s(S[val_idx])),
        "a": torch.from_numpy(A[val_idx]),
        "m": torch.from_numpy(M[val_idx]),
        "r": torch.from_numpy(R[val_idx]),
        "sn": torch.from_numpy(norm_s(SN[val_idx])),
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
        print(f"\n=== Training IQL member seed={seed} ===", flush=True)
        mp = train_one_seed(
            seed=seed,
            data=train_d,
            val_data=val_d,
            steps=a.steps,
            batch_size=a.batch,
            lr=a.lr,
            tau_iql=a.tau,
            beta_awr=a.beta,
            polyak=a.polyak,
            nstep_weight=a.nstep_weight,
            zero_l2=a.zero_l2,
        )
        out_dict.update(mp)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out_dict)
    print(f"\nSaved pure-NumPy IQL ensemble to {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
