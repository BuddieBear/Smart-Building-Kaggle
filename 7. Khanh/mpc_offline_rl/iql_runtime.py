"""Pure-NumPy Inference Runtime for the Offline RL (IQL) Supervisory Ensemble.

Zero PyTorch dependency — designed to run at < 0.2 ms/step on Kaggle CPU and embed cleanly
into the final self-contained submission notebook.

Supports three conservative inference modes:
  - "actor_raw":  ensemble actor mean * alpha, gated by OOD z-score & actor disagreement guard.
  - "actor_lcb":  ensemble actor gated by Pessimistic Lower-Confidence-Bound Q-filter:
                  applies action smoothly only where LCB(Q(s, a)) > UCB(Q(s, 0)) + margin.
  - "qopt_lcb":   direct LCB Q-guided selection over structured candidates
                  {0, 0.25a, 0.5a, 0.75a, 1.0a, single-axis masked proposals, conservative energy points},
                  picking the candidate maximizing LCB(Q(s, c)) strictly above UCB(Q(s, 0)) + margin.
"""
from __future__ import annotations

import numpy as np


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def _mlp_forward(x: np.ndarray, p: dict, prefix: str, final_tanh: bool = False) -> np.ndarray:
    h = x @ p[f"{prefix}.fc0.weight"].T + p[f"{prefix}.fc0.bias"]
    h = _silu(_layer_norm(h, p[f"{prefix}.ln0.weight"], p[f"{prefix}.ln0.bias"]))
    h = h @ p[f"{prefix}.fc1.weight"].T + p[f"{prefix}.fc1.bias"]
    h = _silu(_layer_norm(h, p[f"{prefix}.ln1.weight"], p[f"{prefix}.ln1.bias"]))
    out = h @ p[f"{prefix}.fc2.weight"].T + p[f"{prefix}.fc2.bias"]
    return np.tanh(out) if final_tanh else out


class IQLSupervisor:
    """Pure-NumPy IQL ensemble supervisor with OOD + Pessimistic LCB Q-gating."""

    def __init__(
        self,
        weights,
        mode: str = "actor_lcb",
        alpha: float = 1.0,
        lcb_k: float = 1.0,
        margin: float = 0.0,
        gate_scale: float = 0.05,
        z_limit: float = 6.5,
        spread_limit: float = 0.45,
        ema_smooth: float = 0.0,
        active_dims: tuple[int, ...] = (0, 1, 2, 3),
        probe_grid: bool = False,
    ):
        if isinstance(weights, (str, bytes)) or hasattr(weights, "__fspath__"):
            raw = np.load(weights)
            self.w = {k: np.asarray(raw[k], dtype=np.float32) for k in raw.files}
        else:
            self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}

        self.seeds = [int(s) for s in self.w["seeds"].tolist()]
        self.s_mean = self.w["s_mean"]
        self.s_std = self.w["s_std"]
        self.mode = str(mode)
        self.alpha = float(alpha)
        self.lcb_k = float(lcb_k)
        self.margin = float(margin)
        self.gate_scale = max(float(gate_scale), 1e-4)
        self.z_limit = float(z_limit)
        self.spread_limit = float(spread_limit)
        self.ema_smooth = float(np.clip(ema_smooth, 0.0, 0.95))
        self.dim_mask = np.zeros(4, dtype=np.float32)
        for d in active_dims:
            self.dim_mask[int(d)] = 1.0
        self.probe_grid = bool(probe_grid)
        self._prev_a = None
        self.stats = {"steps": 0, "gated_on": 0, "ood_blocked": 0}

    def reset(self, K: int, n_zones: int):
        self._prev_a = np.zeros((K, 4), dtype=np.float64)
        self.stats = {"steps": 0, "gated_on": 0, "ood_blocked": 0}

    def _eval_critics(self, z: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate all 2*M critics on (z, a). Returns (q_mean, q_std) of shape (B,)."""
        sa = np.concatenate([z, a.astype(np.float32)], axis=-1)
        qs = []
        for s in self.seeds:
            qs.append(_mlp_forward(sa, self.w, f"m{s}.q1", final_tanh=False)[:, 0])
            qs.append(_mlp_forward(sa, self.w, f"m{s}.q2", final_tanh=False)[:, 0])
        stack = np.stack(qs, axis=0)  # (2*M, B)
        return stack.mean(axis=0), stack.std(axis=0)

    def _eval_critics_minmax(self, z: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_mean, q_std, q_min) across all 2*M critics."""
        sa = np.concatenate([z, a.astype(np.float32)], axis=-1)
        qs = []
        for s in self.seeds:
            qs.append(_mlp_forward(sa, self.w, f"m{s}.q1", final_tanh=False)[:, 0])
            qs.append(_mlp_forward(sa, self.w, f"m{s}.q2", final_tanh=False)[:, 0])
        stack = np.stack(qs, axis=0)
        return stack.mean(axis=0), stack.std(axis=0), stack.min(axis=0)

    def act(self, states: np.ndarray, masks: np.ndarray, step: int, info: dict) -> np.ndarray:
        K = states.shape[0]
        if not np.any(masks > 0.5):
            if self._prev_a is not None:
                self._prev_a[:] = 0.0
            return np.zeros((K, 4), dtype=np.float64)

        self.stats["steps"] += K
        s = np.asarray(states, dtype=np.float32)
        m = np.asarray(masks, dtype=np.float32) * self.dim_mask[None, :]
        if not np.any(m > 0.5):
            if self._prev_a is not None:
                self._prev_a[:] = 0.0
            return np.zeros((K, 4), dtype=np.float64)
        finite = np.isfinite(s).all(axis=1)
        z_raw = (np.nan_to_num(s) - self.s_mean) / self.s_std
        ood_ok = finite & (np.abs(z_raw) <= self.z_limit).all(axis=1)
        z = np.clip(z_raw, -8.0, 8.0)

        # Actor ensemble forward
        preds = np.stack(
            [_mlp_forward(z, self.w, f"m{s_id}.actor", final_tanh=True) for s_id in self.seeds],
            axis=0,
        )  # (M, K, 4)
        a_mean = preds.mean(axis=0) * m
        a_std = preds.std(axis=0) * m
        spread_ok = np.max(a_std, axis=1) <= self.spread_limit
        valid = ood_ok & spread_ok
        self.stats["ood_blocked"] += int(np.sum(~valid))

        if self.mode == "actor_raw":
            out = np.where(valid[:, None], self.alpha * a_mean, 0.0)
            self.stats["gated_on"] += int(np.sum(valid))
        elif self.mode == "actor_lcb":
            zeros = np.zeros_like(a_mean)
            q_rl_m, q_rl_s = self._eval_critics(z, a_mean)
            q_0_m, q_0_s = self._eval_critics(z, zeros)
            adv_lcb = (q_rl_m - self.lcb_k * q_rl_s) - (q_0_m + self.lcb_k * q_0_s) - self.margin
            gate = np.clip(adv_lcb / self.gate_scale, 0.0, 1.0)
            gate = np.where(valid, gate, 0.0)
            out = self.alpha * gate[:, None] * a_mean
            self.stats["gated_on"] += int(np.sum(gate > 0.05))
        elif self.mode == "qopt_lcb":
            # Structured candidate set per group (batched in one fast matmul!)
            # Candidates: 0, 0.25a, 0.5a, 0.75a, 1.0a, plus 4 single-axis masked proposals of a_mean
            cands = [
                np.zeros_like(a_mean),
                0.25 * a_mean,
                0.50 * a_mean,
                0.75 * a_mean,
                a_mean,
            ]
            for j in range(4):
                single = np.zeros_like(a_mean)
                single[:, j] = a_mean[:, j]
                cands.append(single)
            # Also include a1+a2+a3 (occupied only)
            occ3 = a_mean.copy()
            occ3[:, 0] = 0.0
            cands.append(occ3)
            if self.probe_grid:
                # Symmetric in-support single-axis probes so critic is unbiased by AWR prior skew
                for j in range(4):
                    if self.dim_mask[j] <= 0.5:
                        continue
                    for val in (-0.35, -0.15, 0.15, 0.35):
                        probe = np.zeros_like(a_mean)
                        probe[:, j] = val * m[:, j]
                        cands.append(probe)

            C = len(cands)
            c_arr = np.stack(cands, axis=1)  # (K, C, 4)
            z_rep = np.repeat(z[:, None, :], C, axis=1).reshape(K * C, -1)
            a_rep = c_arr.reshape(K * C, 4)
            qm, qs = self._eval_critics(z_rep, a_rep)
            qm = qm.reshape(K, C)
            qs = qs.reshape(K, C)
            q_lcb = qm - self.lcb_k * qs
            q0_ucb = qm[:, 0] + self.lcb_k * qs[:, 0] + self.margin
            # Candidate 0 always has score q0_ucb so non-zero candidate must strictly beat q0_ucb!
            scores = q_lcb.copy()
            scores[:, 0] = q0_ucb
            best_idx = np.argmax(scores, axis=1)
            chosen = c_arr[np.arange(K), best_idx]
            out = np.where(valid[:, None], self.alpha * chosen, 0.0)
            self.stats["gated_on"] += int(np.sum(valid & (best_idx > 0)))
        else:
            raise ValueError(f"Unknown IQLSupervisor mode: {self.mode}")

        out = np.clip(out, -1.0, 1.0) * m
        if self.ema_smooth > 0.0 and self._prev_a is not None:
            # Smooth only occupied coordinates (a1, a2, a3); keep a0 crisp
            out[:, 1:4] = self.ema_smooth * self._prev_a[:, 1:4] + (1.0 - self.ema_smooth) * out[:, 1:4]
            out = out * m
        if self._prev_a is not None:
            self._prev_a = out.copy()
        return out.astype(np.float64)
