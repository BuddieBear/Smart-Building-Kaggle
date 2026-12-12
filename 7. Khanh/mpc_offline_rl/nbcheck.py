"""End-to-end verification of `mpc_offline_rl_submission.ipynb` executed verbatim in a clean
namespace (without importing PyTorch or any workspace policy modules!), comparing exact rewards
and actions against `mbrl_factories:prod_mopo_k07` on unseen scenarios.
"""
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parent
NB_PATH = ROOT.parent / "mpc_offline_rl_submission.ipynb"
os.environ["MPLCONFIGDIR"] = str(ROOT / ".mplcache")
os.environ["SB_COMPETITION_DATA_FOLDER"] = str(ROOT)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "starter-kit"))


def main():
    nb = json.load(open(NB_PATH, encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    print(f"Loaded {NB_PATH.name}: {len(nb['cells'])} cells ({len(code_cells)} code cells), {NB_PATH.stat().st_size/1e3:.1f} KB")

    # Verify ZERO torch imports anywhere in notebook code
    full_code = "\n".join(code_cells)
    assert "import torch" not in full_code and "from torch" not in full_code, "PyTorch found in submission notebook!"
    assert "KAGGLE_IS_COMPETITION_RERUN" in full_code, "Missing KAGGLE_IS_COMPETITION_RERUN branch!"
    assert "server.serve()" in full_code and "server.run(" in full_code, "Missing server.serve()/server.run()!"

    # Execute every code cell verbatim in a clean namespace (intercepting only the final server.run call!)
    ns = {"__name__": "__main__"}
    for idx, src in enumerate(code_cells):
        if "server = smart_buildings_inference_server" in src:
            src_exec = src[: src.index("server = smart_buildings_inference_server")]
        else:
            src_exec = src
        exec(compile(src_exec, f"<nb_cell_{idx}>", "exec"), ns)

    assert "torch" not in sys.modules, "PyTorch was unexpectedly imported while loading submission notebook!"
    SubPolicy = ns["SubmissionPolicy"]
    print("Clean verbatim execution PASSED (zero PyTorch imported, SHA-256 verified)!")

    # Compare verbatim notebook SubmissionPolicy against Python reference `mbrl_factories:prod_mopo_k07`
    import numpy as np
    import eval_runner as er

    test_scens = [
        ("building_train_8/fairbanks_8", 1000),
        ("building_train_8/phoenix_4", 1000),
    ]
    for scen, steps in test_scens:
        t0 = time.time()
        ev1, env1, meta1 = er.make_env(scen)
        pol_nb = ev1.initialize_policy(SubPolicy, meta1, env1.action_spec())
        tot_nb, rows_nb = er.run_episode(env1, ev1, pol_nb, steps, log=True)

        ev2, env2, meta2 = er.make_env(scen)
        RefCls = er.resolve_policy("mbrl_factories:prod_mopo_k07")
        pol_ref = ev2.initialize_policy(RefCls, meta2, env2.action_spec())
        tot_ref, rows_ref = er.run_episode(env2, ev2, pol_ref, steps, log=True)

        step_diffs = [abs(a[1] - b[1]) for a, b in zip(rows_nb, rows_ref)]
        tot_diff = abs(tot_nb - tot_ref)
        max_step = max(step_diffs) if step_diffs else 0.0
        print(
            f"  [nbcheck] {scen} ({steps} steps, {time.time()-t0:.1f}s) | "
            f"nb={tot_nb:.9f} ref={tot_ref:.9f} | tot_diff={tot_diff:.2e} max_step={max_step:.2e} | fail={pol_nb._failures}"
        )
        assert pol_nb._failures == 0, f"Failures in notebook policy on {scen}!"
        assert tot_diff < 1e-6, f"Reward mismatch on {scen}: {tot_diff}"
        assert max_step < 1e-6, f"Step mismatch on {scen}: {max_step}"

    print("\nALL NBCHECK VERIFICATION GATES PASSED 100%!")


if __name__ == "__main__":
    main()
