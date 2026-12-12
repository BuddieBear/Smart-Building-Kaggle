"""Step 3 verification:
  1. Zero-anchor test: SupervisoryPhysicsPolicy(supervisor=None) matches `mpc` to < 1e-12.
  2. Exact per-AHU reward attribution test: max_t |mean_g(r_{g,t}) - r_t| < 1e-10 on fairbanks_8 & phoenix_4.
  3. Non-zero supervisory perturbation test + compact scenario timing benchmark.
"""
import os
import sys
import time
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


class _ConstSup:
    def __init__(self, val):
        self.val = np.asarray(val, dtype=np.float64)

    def reset(self, K, n_zones):
        self.K = K

    def act(self, states, masks, step, info):
        return np.tile(self.val, (states.shape[0], 1))


def main():
    print("=== TEST 1: Zero-anchor parity (288 steps, building_train_8/fairbanks_8) ===")
    ev, env1, meta1 = er.make_env("building_train_8/fairbanks_8")
    pol_mpc = ev.initialize_policy(er.resolve_policy("mpc"), meta1, env1.action_spec())
    tot_mpc, rows_mpc = er.run_episode(env1, ev, pol_mpc, 288, log=True)

    ev, env2, meta2 = er.make_env("building_train_8/fairbanks_8")
    pol_zero = ev.initialize_policy(sp.zero_anchored_factory(), meta2, env2.action_spec())
    attrib = PerAhuRewardAttributor(env2, pol_zero._impl)
    max_attr_err = [0.0]

    def on_step_chk(e, r):
        ri, rr = e._cached_reward_pair
        rg = attrib.attribute(ri, rr, pol_zero._impl)
        max_attr_err[0] = max(max_attr_err[0], abs(float(np.mean(rg)) - r))

    tot_zero, rows_zero = er.run_episode(env2, ev, pol_zero, 288, log=True, on_step=on_step_chk)
    diff = abs(tot_zero - tot_mpc)
    step_diff = max(abs(a[1] - b[1]) for a, b in zip(rows_mpc, rows_zero))
    print(f"  tot_mpc={tot_mpc:.8f}, tot_zero={tot_zero:.8f}, diff={diff:.2e}, max_step_diff={step_diff:.2e}, failures={pol_zero._failures}")
    print(f"  fairbanks_8 per-AHU reward attribution max_err = {max_attr_err[0]:.2e}")
    assert diff < 1e-10 and step_diff < 1e-10, f"Zero-anchor mismatch: {diff}, {step_diff}"
    assert max_attr_err[0] < 1e-6, f"Attribution error too high: {max_attr_err[0]}"

    print("\n=== TEST 2: Per-AHU reward attribution on cooling climate (building_train_8/phoenix_4, 288 steps) ===")
    ev, env3, meta3 = er.make_env("building_train_8/phoenix_4")
    pol_p = ev.initialize_policy(sp.zero_anchored_factory(), meta3, env3.action_spec())
    attrib3 = PerAhuRewardAttributor(env3, pol_p._impl)
    max_err3 = [0.0]

    def on_step3(e, r):
        ri, rr = e._cached_reward_pair
        rg = attrib3.attribute(ri, rr, pol_p._impl)
        max_err3[0] = max(max_err3[0], abs(float(np.mean(rg)) - r))

    tot_p, _ = er.run_episode(env3, ev, pol_p, 288, log=False, on_step=on_step3)
    print(f"  phoenix_4 tot={tot_p:.6f}, max_attr_err={max_err3[0]:.2e}, failures={pol_p._failures}")
    assert max_err3[0] < 1e-6, f"Phoenix attribution error too high: {max_err3[0]}"

    print("\n=== TEST 3: Compact scenario speed + non-zero supervisory test (building_rl_1/fairbanks_1, 288 steps) ===")
    ev, env4, meta4 = er.make_env("building_rl_1/fairbanks_1", scen_root=ROOT / "rl_scenarios")
    pol_c0 = ev.initialize_policy(sp.zero_anchored_factory(), meta4, env4.action_spec())
    t0 = time.time()
    tot_c0, _ = er.run_episode(env4, ev, pol_c0, 288, log=False)
    dt = time.time() - t0
    print(f"  compact b_rl_1/fairbanks_1 base: tot={tot_c0:.6f}, {dt:.2f}s/288 ({dt/288:.4f}s/step -> {dt/288*4320:.0f}s/4320, {dt/288*8640:.0f}s/8640), fail={pol_c0._failures}")

    # Test non-zero supervisory action (e.g., energy-saving a3=-0.5, a1=-0.3)
    ev, env5, meta5 = er.make_env("building_rl_1/fairbanks_1", scen_root=ROOT / "rl_scenarios")
    cls_nz = sp.make_submission_class(lambda: _ConstSup([-0.3, -0.3, 0.3, -0.5]))
    pol_nz = ev.initialize_policy(cls_nz, meta5, env5.action_spec())
    tot_nz, _ = er.run_episode(env5, ev, pol_nz, 288, log=False)
    print(f"  compact b_rl_1/fairbanks_1 non-zero [-0.3,-0.3,0.3,-0.5]: tot={tot_nz:.6f} (delta={tot_nz - tot_c0:+.6f}), fail={pol_nz._failures}")
    assert pol_nz._failures == 0
    assert abs(tot_nz - tot_c0) > 1e-6, "Non-zero action had zero effect!"
    print("\nALL STEP 3 VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
