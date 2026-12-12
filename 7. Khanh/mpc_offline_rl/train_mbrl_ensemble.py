"""Train a 3-seed Value-Aware 2-Step Unrolled Dynamics + Gain + Uncertainty Ensemble
for Model-Based Offline RL (VA-MBRL / MOPO-MPC).

Features:
  - Uses Beta-NLL (Seitzer et al., ICLR 2022, beta=0.5) weighted by Value-Aware reward sensitivity
    so mean predictions are razor-sharp AND heteroscedastic uncertainty sigma(x) is well calibrated.
  - Trains jointly on Call 1 (delayed observer), Call 2 (direct planner), and 2-step unrolled
    observer->planner consistency through the exact implicit zone heat equation.
  - Supports Leave-One-Building-Out CV (`--holdout-bldg 4`) for zero-leakage architecture selection
    AND full 3-building training (`--holdout-bldg 0`, strictly buildings 2, 4, 5 — NEVER 1, 7, 8!).
  - Exports compact pure-NumPy float32 weights (.npz) for <0.4 ms/step CPU inference.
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


class DynamicsResidualMLP(nn.Module):
    def __init__(self, in_dim: int = 35, hidden: int = 96):
        super().__init__()
        self.fc0 = nn.Linear(in_dim, hidden)
        self.ln0 = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, 3)
        # Initialize output layer small so model starts right at the mpc zero-anchor!
        nn.init.zeros_(self.fc2.bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=1e-3)
        # Init log_sigma bias around log(0.08) = -2.5
        with torch.no_grad():
            self.fc2.bias[2] = -2.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln0(self.fc0(x)))
        h = F.silu(self.ln1(self.fc1(h)))
        return self.fc2(h)


def beta_nll_loss(err: torch.Tensor, log_sigma: torch.Tensor, weight: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    # Robust Huber-clamped squared error inside Beta-NLL so rare sensor glitches never blow up gradients
    var = torch.exp(2.0 * log_sigma)
    abs_e = err.abs()
    sq_e = torch.where(abs_e <= 1.5, err ** 2, 3.0 * abs_e - 2.25)
    nll = 0.5 * (sq_e / var + 2.0 * log_sigma)
    if beta > 0.0:
        nll = nll * (var.detach() ** beta)
    return (weight * nll).sum() / torch.clamp(weight.sum(), min=1.0)


def export_params(prefix: str, mod: nn.Module, out: dict):
    for name, p in mod.named_parameters():
        out[f"{prefix}.{name}"] = p.detach().cpu().numpy().astype(np.float32)


def load_shards(shard_dir: Path):
    shards = sorted(shard_dir.glob("building_train_*.npz"))
    assert len(shards) > 0, f"No shards found in {shard_dir}"
    keys = [
        "x1", "obs_t", "base_d1", "wu_c1", "u1_G", "u1_Tsa", "u1_Qrh",
        "x2", "temp_est", "drift2_base", "g_base", "u2_G", "u2_Tsa", "u2_Qrh",
        "t_true_1", "t_true_2", "val_w", "bldg_id",
    ]
    buf = {k: [] for k in keys}
    for sp in shards:
        assert not any(h in sp.name for h in ("building_train_1", "building_train_7", "building_train_8"))
        d = np.load(sp)
        assert int(d["failures"]) == 0
        for k in keys:
            buf[k].append(d[k])
    data = {k: np.concatenate(buf[k], axis=0) for k in keys}
    return data, len(shards)


def train_one_seed(
    seed: int,
    tr: dict[str, torch.Tensor],
    va: dict[str, torch.Tensor],
    steps: int,
    batch_size: int,
    lr: float,
    d_limit: float,
    g_limit: float,
    reg_l2: float,
    hidden: int,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    N = tr["x2"].shape[0]
    net = DynamicsResidualMLP(tr["x2"].shape[1], hidden=hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    def predict_batch(d, idx=None):
        x1 = d["x1"] if idx is None else d["x1"][idx]
        x2 = d["x2"] if idx is None else d["x2"][idx]
        obs_t = d["obs_t"] if idx is None else d["obs_t"][idx]
        bd1 = d["base_d1"] if idx is None else d["base_d1"][idx]
        wu1 = d["wu_c1"] if idx is None else d["wu_c1"][idx]
        u1G = d["u1_G"] if idx is None else d["u1_G"][idx]
        u1T = d["u1_Tsa"] if idx is None else d["u1_Tsa"][idx]
        u1Q = d["u1_Qrh"] if idx is None else d["u1_Qrh"][idx]

        te = d["temp_est"] if idx is None else d["temp_est"][idx]
        d2b = d["drift2_base"] if idx is None else d["drift2_base"][idx]
        gb = d["g_base"] if idx is None else d["g_base"][idx]
        u2G = d["u2_G"] if idx is None else d["u2_G"][idx]
        u2T = d["u2_Tsa"] if idx is None else d["u2_Tsa"][idx]
        u2Q = d["u2_Qrh"] if idx is None else d["u2_Qrh"][idx]

        o1 = net(x1)
        dd1 = d_limit * torch.tanh(o1[:, 0] / d_limit)
        dg1 = g_limit * torch.tanh(o1[:, 1] / g_limit)
        ls1 = torch.clamp(o1[:, 2], -4.5, 0.5)
        drift1 = torch.clamp(bd1 + wu1 + dd1, -8.0, 5.0)
        g1 = gb * torch.exp(dg1)
        t_hat_1 = (obs_t + drift1 + g1 * (u1G * u1T + u1Q)) / (1.0 + g1 * u1G)

        o2 = net(x2)
        dd2 = d_limit * torch.tanh(o2[:, 0] / d_limit)
        dg2 = g_limit * torch.tanh(o2[:, 1] / g_limit)
        ls2 = torch.clamp(o2[:, 2], -4.5, 0.5)
        drift2 = torch.clamp(d2b + dd2, -8.0, 5.0)
        g2 = gb * torch.exp(dg2)
        t_hat_2_dir = (te + drift2 + g2 * (u2G * u2T + u2Q)) / (1.0 + g2 * u2G)
        t_hat_2_unr = (t_hat_1 + drift2 + g2 * (u2G * u2T + u2Q)) / (1.0 + g2 * u2G)
        return t_hat_1, ls1, dd1, dg1, t_hat_2_dir, t_hat_2_unr, ls2, dd2, dg2

    # Compute baseline mpc errors on val set once
    with torch.no_grad():
        va_e1_base = va["t_true_1"] - va["temp_est"]
        va_pred2_base = (va["temp_est"] + va["drift2_base"] + va["g_base"] * (va["u2_G"] * va["u2_Tsa"] + va["u2_Qrh"])) / (
            1.0 + va["g_base"] * va["u2_G"]
        )
        va_e2_base = va["t_true_2"] - va_pred2_base
        occ_m = va["val_w"] >= 5.0
        b_rmse1 = float(torch.sqrt((va_e1_base ** 2).mean()))
        b_rmse2 = float(torch.sqrt((va_e2_base ** 2).mean()))
        b_occ2 = float(torch.sqrt((va_e2_base[occ_m] ** 2).mean())) if occ_m.any() else b_rmse2
        print(f"  [val baseline mpc] rmse1={b_rmse1:.4f} K | rmse2={b_rmse2:.4f} K | occ_rmse2={b_occ2:.4f} K", flush=True)

    t0 = time.time()
    log_every = max(steps // 6, 1)
    best_score = float("inf")
    best_state = None

    for step in range(1, steps + 1):
        idx = torch.from_numpy(rng.integers(0, N, size=batch_size))
        w = tr["val_w"][idx]
        t1 = tr["t_true_1"][idx]
        t2 = tr["t_true_2"][idx]
        th1, ls1, dd1, dg1, th2d, th2u, ls2, dd2, dg2 = predict_batch(tr, idx)

        l1 = beta_nll_loss(t1 - th1, ls1, w, beta=0.5)
        l2d = beta_nll_loss(t2 - th2d, ls2, w, beta=0.5)
        l2u = beta_nll_loss(t2 - th2u, ls2, w, beta=0.5)
        l_reg = reg_l2 * ((dd1 ** 2).mean() + (dd2 ** 2).mean() + 2.0 * (dg1 ** 2).mean() + 2.0 * (dg2 ** 2).mean())
        loss = 0.35 * l1 + 0.35 * l2d + 0.30 * l2u + l_reg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()

        if step % log_every == 0 or step == steps:
            with torch.no_grad():
                th1, ls1, dd1, dg1, th2d, th2u, ls2, dd2, dg2 = predict_batch(va)
                e1 = va["t_true_1"] - th1
                e2d = va["t_true_2"] - th2d
                e2u = va["t_true_2"] - th2u
                r1 = float(torch.sqrt((e1 ** 2).mean()))
                r2d = float(torch.sqrt((e2d ** 2).mean()))
                r2u = float(torch.sqrt((e2u ** 2).mean()))
                o2d = float(torch.sqrt((e2d[occ_m] ** 2).mean())) if occ_m.any() else r2d
                o2u = float(torch.sqrt((e2u[occ_m] ** 2).mean())) if occ_m.any() else r2u
                sig2 = torch.exp(ls2)
                cal = float((e2u.abs() / torch.clamp(sig2, min=1e-3)).mean())  # ~0.80 for well-calibrated Gaussian!
                score = 0.5 * o2u + 0.5 * o2d
                if score < best_score and step >= steps // 3:
                    best_score = score
                    best_state = {}
                    export_params(f"m{seed}", net, best_state)
            print(
                f"  [seed {seed}] step {step:5d}/{steps} ({time.time()-t0:5.1f}s) | "
                f"r1={r1:.4f} r2d={r2d:.4f} r2u={r2u:.4f} | occ2d={o2d:.4f} occ2u={o2u:.4f} | "
                f"|dd|={dd2.abs().mean():.3f} |dg|={dg2.abs().mean():.3f} cal={cal:.2f}",
                flush=True,
            )

    if best_state is None:
        best_state = {}
        export_params(f"m{seed}", net, best_state)
    print(f"  [seed {seed}] selected best checkpoint (occ_score={best_score:.4f} K vs base {b_occ2:.4f} K)", flush=True)
    return best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=str(ROOT / "data" / "mbrl_shards"))
    ap.add_argument("--out", default=str(ROOT / "models" / "mbrl_ensemble.npz"))
    ap.add_argument("--holdout-bldg", type=int, default=0, help="4 for LOBO CV on building_train_4; 0 for all 3 train bldgs (2,4,5)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    ap.add_argument("--steps", type=int, default=14000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--d-limit", type=float, default=0.60)
    ap.add_argument("--g-limit", type=float, default=0.35)
    ap.add_argument("--reg-l2", type=float, default=3e-4)
    ap.add_argument("--threads", type=int, default=10)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    data, n_sh = load_shards(Path(a.shards))
    N = data["x2"].shape[0]
    print(f"Loaded {n_sh} training shards: N={N:,} zone-step pairs (feat_dim={data['x2'].shape[1]})", flush=True)

    if a.holdout_bldg > 0:
        val_mask = data["bldg_id"] == a.holdout_bldg
        tr_idx = np.flatnonzero(~val_mask)
        va_idx_all = np.flatnonzero(val_mask)
        print(f"LOBO CV split: train={len(tr_idx):,} (excl bldg {a.holdout_bldg}), val={len(va_idx_all):,} (UNSEEN bldg {a.holdout_bldg})", flush=True)
    else:
        block = 4096
        n_blocks = N // block
        val_mask = np.zeros(N, dtype=bool)
        for b in range(9, n_blocks, 10):
            val_mask[b * block : (b + 1) * block] = True
        tr_idx = np.flatnonzero(~val_mask)
        va_idx_all = np.flatnonzero(val_mask)
        print(f"Full 3-bldg split (bldgs 2,4,5): train={len(tr_idx):,}, val={len(va_idx_all):,}", flush=True)

    # Fit normalization stats strictly on train split (joint over x1 and x2!)
    x_cat = np.concatenate([data["x1"][tr_idx[::4]], data["x2"][tr_idx[::4]]], axis=0)
    x_mean = x_cat.mean(axis=0).astype(np.float32)
    x_std = np.maximum(x_cat.std(axis=0), 1e-2).astype(np.float32)

    def prep(idxs):
        out = {}
        for k in data:
            if k == "bldg_id":
                continue
            arr = data[k][idxs]
            if k in ("x1", "x2"):
                arr = np.clip((arr - x_mean) / x_std, -8.0, 8.0).astype(np.float32)
            out[k] = torch.from_numpy(arr.astype(np.float32))
        return out

    tr_t = prep(tr_idx)
    va_sub = va_idx_all[np.linspace(0, len(va_idx_all) - 1, min(65536, len(va_idx_all)), dtype=int)]
    va_t = prep(va_sub)

    out_dict = {
        "seeds": np.array(a.seeds, dtype=np.int32),
        "x_mean": x_mean,
        "x_std": x_std,
        "d_limit": np.float32(a.d_limit),
        "g_limit": np.float32(a.g_limit),
    }
    for seed in a.seeds:
        print(f"\n=== Training VA-MBRL member seed={seed} ===", flush=True)
        mp_dict = train_one_seed(
            seed=seed, tr=tr_t, va=va_t,
            steps=a.steps, batch_size=a.batch, lr=a.lr,
            d_limit=a.d_limit, g_limit=a.g_limit, reg_l2=a.reg_l2, hidden=a.hidden,
        )
        out_dict.update(mp_dict)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out_dict)
    print(f"\nSaved VA-MBRL ensemble to {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
