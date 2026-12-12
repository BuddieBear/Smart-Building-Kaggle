"""Pickle-friendly policy factories for evaluating Offline RL IQL variants via eval_runner.py."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "models" / "iql_ensemble.npz"
LH_WEIGHTS = ROOT / "models" / "iql_lh_ensemble.npz"
REAL_WEIGHTS = ROOT / "models" / "iql_real_v1.npz"


def _make(
    mode,
    alpha=1.0,
    lcb_k=1.0,
    margin=0.0,
    gate_scale=0.01,
    spread_limit=0.45,
    ema_smooth=0.0,
    active_dims=(0, 1, 2, 3),
    probe_grid=False,
    weights=None,
):
    import supervisory_policy as sp
    from iql_runtime import IQLSupervisor

    wpath = str(weights or DEFAULT_WEIGHTS)
    return sp.make_submission_class(
        lambda: IQLSupervisor(
            wpath,
            mode=mode,
            alpha=alpha,
            lcb_k=lcb_k,
            margin=margin,
            gate_scale=gate_scale,
            spread_limit=spread_limit,
            ema_smooth=ema_smooth,
            active_dims=active_dims,
            probe_grid=probe_grid,
        )
    )


# --- V1 (gamma=0.985) ---
def iql_actor_raw():
    return _make("actor_raw", alpha=1.0)


def iql_actor_lcb_a05():
    return _make("actor_lcb", alpha=0.5, lcb_k=0.5, margin=0.0, gate_scale=0.01)


def iql_actor_lcb_a10():
    return _make("actor_lcb", alpha=1.0, lcb_k=0.5, margin=0.0, gate_scale=0.01)


def iql_qopt_lcb():
    return _make("qopt_lcb", alpha=1.0, lcb_k=0.5, margin=0.0)


def iql_qopt_lcb_strict():
    return _make("qopt_lcb", alpha=1.0, lcb_k=1.0, margin=0.002)


def v1_occ_qopt_lcb():
    return _make("qopt_lcb", alpha=1.0, lcb_k=0.5, margin=0.0, active_dims=(1, 2, 3))


def v1_band_qopt_lcb():
    return _make("qopt_lcb", alpha=1.0, lcb_k=0.5, margin=0.0, active_dims=(1, 2))


def v1_hi_qopt_lcb():
    return _make("qopt_lcb", alpha=1.0, lcb_k=0.5, margin=0.0, active_dims=(2,))


def v1_occ_qopt_k075():
    return _make("qopt_lcb", alpha=1.0, lcb_k=0.75, margin=0.001, active_dims=(1, 2, 3))


def v1_occ_actor_lcb():
    return _make("actor_lcb", alpha=1.0, lcb_k=0.5, margin=0.0, gate_scale=0.01, active_dims=(1, 2, 3))


# --- Long-Horizon (gamma=0.997, 8h multi-step Bellman backup) ---
def lh_actor_lcb():
    return _make("actor_lcb", alpha=1.0, lcb_k=0.5, margin=0.0, gate_scale=0.02, weights=LH_WEIGHTS)


def lh_qopt_lcb():
    return _make("qopt_lcb", alpha=1.0, lcb_k=0.5, margin=0.0, weights=LH_WEIGHTS)


def lh_qopt_probe():
    return _make("qopt_lcb", alpha=1.0, lcb_k=1.0, margin=0.005, probe_grid=True, weights=LH_WEIGHTS)


def lh_occ_qopt_lcb():
    return _make("qopt_lcb", alpha=1.0, lcb_k=0.5, margin=0.0, active_dims=(1, 2, 3), weights=LH_WEIGHTS)


def lh_occ_probe():
    return _make("qopt_lcb", alpha=1.0, lcb_k=1.0, margin=0.005, active_dims=(1, 2, 3), probe_grid=True, weights=LH_WEIGHTS)


# --- Real V/K=9-10 Domain-Matched IQL (trained exclusively on building_train_2, 4, 5) ---
def real_occ_qopt_lcb():
    return _make("qopt_lcb", alpha=1.0, lcb_k=0.5, margin=0.0, active_dims=(1, 2, 3), weights=REAL_WEIGHTS)


def real_occ_qopt_strict():
    return _make("qopt_lcb", alpha=1.0, lcb_k=1.0, margin=0.002, active_dims=(1, 2, 3), weights=REAL_WEIGHTS)


def real_hi_qopt_lcb():
    return _make("qopt_lcb", alpha=1.0, lcb_k=0.5, margin=0.0, active_dims=(2,), weights=REAL_WEIGHTS)


def real_occ_actor_lcb():
    return _make("actor_lcb", alpha=1.0, lcb_k=0.5, margin=0.0, gate_scale=0.01, active_dims=(1, 2, 3), weights=REAL_WEIGHTS)


def real_all_qopt_strict():
    return _make("qopt_lcb", alpha=1.0, lcb_k=1.0, margin=0.002, active_dims=(0, 1, 2, 3), weights=REAL_WEIGHTS)


def real_occ_probe():
    return _make("qopt_lcb", alpha=1.0, lcb_k=1.0, margin=0.002, active_dims=(1, 2, 3), probe_grid=True, weights=REAL_WEIGHTS)
