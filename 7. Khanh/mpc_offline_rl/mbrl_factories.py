"""Pickle-friendly policy factories for ExactAhu + Value-Aware MBRL + MOPO ablations."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOBO_W = ROOT / "models" / "mbrl_lobo_b4.npz"
PROD_W = ROOT / "models" / "mbrl_ensemble.npz"


def _make(**kwargs):
    import mbrl_policy as mp
    return mp.make_mbrl_submission_class(**kwargs)


# --- Pure physics baseline refinement (L4_exact_ahu_2iter) ---
def exact_ahu_only():
    return _make(exact_ahu=True, weights_path=None)


# --- Leave-One-Building-Out CV models (trained on b2+b5 ONLY, tested on unseen b4) ---
def lobo_d2():
    return _make(exact_ahu=True, weights_path=str(LOBO_W), alpha_d2=0.75)


def lobo_d12():
    return _make(exact_ahu=True, weights_path=str(LOBO_W), alpha_d1=0.60, alpha_d2=0.75)


def lobo_dg():
    return _make(exact_ahu=True, weights_path=str(LOBO_W), alpha_d1=0.60, alpha_g1=0.50, alpha_d2=0.75, alpha_g2=0.50)


def lobo_dg_soft():
    return _make(exact_ahu=True, weights_path=str(LOBO_W), alpha_d1=0.50, alpha_g1=0.35, alpha_d2=0.65, alpha_g2=0.35)


def lobo_mopo_k07():
    return _make(
        exact_ahu=True, weights_path=str(LOBO_W),
        alpha_d1=0.60, alpha_g1=0.50, alpha_d2=0.75, alpha_g2=0.50,
        mopo_margin_k=0.70, mopo_margin_cap=0.04,
    )


def lobo_mopo_k10():
    return _make(
        exact_ahu=True, weights_path=str(LOBO_W),
        alpha_d1=0.60, alpha_g1=0.50, alpha_d2=0.75, alpha_g2=0.50,
        mopo_margin_k=1.00, mopo_margin_cap=0.04,
    )


# --- Production 3-building VA-MBRL Ensemble (trained on b2+b4+b5 ONLY; b1/b7/b8 100% UNSEEN!) ---
def prod_d2():
    return _make(exact_ahu=True, weights_path=str(PROD_W), alpha_d2=0.75)


def prod_d12():
    return _make(exact_ahu=True, weights_path=str(PROD_W), alpha_d1=0.60, alpha_d2=0.75)


def prod_dg():
    return _make(exact_ahu=True, weights_path=str(PROD_W), alpha_d1=0.60, alpha_g1=0.50, alpha_d2=0.75, alpha_g2=0.50)


def prod_dg_full():
    return _make(exact_ahu=True, weights_path=str(PROD_W), alpha_d1=0.75, alpha_g1=0.65, alpha_d2=0.85, alpha_g2=0.65)


def prod_dg_soft():
    return _make(exact_ahu=True, weights_path=str(PROD_W), alpha_d1=0.50, alpha_g1=0.35, alpha_d2=0.65, alpha_g2=0.35)


def prod_mopo_k07_sat():
    return _make(
        exact_ahu=True, weights_path=str(PROD_W),
        alpha_d1=0.60, alpha_g1=0.50, alpha_d2=0.75, alpha_g2=0.50,
        sat_gain_guard=True,
        mopo_margin_k=0.70, mopo_margin_cap=0.04,
    )


def prod_mopo_k07():
    return _make(
        exact_ahu=True, weights_path=str(PROD_W),
        alpha_d1=0.60, alpha_g1=0.50, alpha_d2=0.75, alpha_g2=0.50,
        mopo_margin_k=0.70, mopo_margin_cap=0.04,
    )


def prod_mopo_k10():
    return _make(
        exact_ahu=True, weights_path=str(PROD_W),
        alpha_d1=0.60, alpha_g1=0.50, alpha_d2=0.75, alpha_g2=0.50,
        mopo_margin_k=1.00, mopo_margin_cap=0.04,
    )


def prod_mopo_k13():
    return _make(
        exact_ahu=True, weights_path=str(PROD_W),
        alpha_d1=0.60, alpha_g1=0.50, alpha_d2=0.75, alpha_g2=0.50,
        mopo_margin_k=1.30, mopo_margin_cap=0.04,
    )


def prod_mopo_k07_d0():
    return _make(
        exact_ahu=True, weights_path=str(PROD_W),
        alpha_d1=0.0, alpha_g1=0.0, alpha_d2=0.75, alpha_g2=0.55,
        mopo_margin_k=0.70, mopo_margin_cap=0.05,
    )


def prod_mopo_k05_c06():
    return _make(
        exact_ahu=True, weights_path=str(PROD_W),
        alpha_d1=0.0, alpha_g1=0.0, alpha_d2=0.75, alpha_g2=0.55,
        mopo_margin_k=0.55, mopo_margin_cap=0.06,
    )


def prod_mopo_k05_full():
    return _make(
        exact_ahu=True, weights_path=str(PROD_W),
        alpha_d1=0.50, alpha_g1=0.45, alpha_d2=0.75, alpha_g2=0.55,
        mopo_margin_k=0.55, mopo_margin_cap=0.06,
    )
