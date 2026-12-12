"""Wave 2C: 10-day (2880-step) fairbanks_1 comparison + mpc component ablations (mpc_ret, mpc_fb)."""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
ROOT = Path(__file__).resolve().parent
os.environ["MPLCONFIGDIR"] = str(ROOT / ".mplcache")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))
import eval_runner as er


def main():
    jobs = [
        ("earlier", "building_train_1/fairbanks_1", 2880, str(ROOT / "results" / "wave2c_earlier"), None),
        ("mpc",     "building_train_1/fairbanks_1", 2880, str(ROOT / "results" / "wave2c_mpc"),     None),
        ("mpc_ret", "building_train_8/fairbanks_8", 2880, str(ROOT / "results" / "wave2c_mpc_ret"), None),
        ("mpc_fb",  "building_train_8/fairbanks_8", 2880, str(ROOT / "results" / "wave2c_mpc_fb"),  None),
        ("mpc_ret", "building_train_7/atlanta_8",   2880, str(ROOT / "results" / "wave2c_mpc_ret"), None),
        ("mpc_fb",  "building_train_7/atlanta_8",   2880, str(ROOT / "results" / "wave2c_mpc_fb"),  None),
    ]
    with Pool(6) as p:
        res = p.map(er.run_one, jobs)
    print("\n=== WAVE 2C SUMMARY (2880 steps = 10 days) ===")
    for r in res:
        print(
            f"  {r['policy']:8s} | {r['scen']:30s} | mean_loss={r['mean_loss']:.6f} "
            f"| tot={r['total_reward']:.4f} | fail={r['failures']} | {r['sec']:.0f}s"
        )


if __name__ == "__main__":
    main()
