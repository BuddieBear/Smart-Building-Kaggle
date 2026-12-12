"""Full 30-day (8,640-step, seed 42) validation of P06_RegimeHBD_Full and P06_RegimeHBD_ObsOnly
across 6-OOD + 2-Fairbanks (16 jobs), comparing against P06_Base saved in p06_winners_30day.json.
"""
import json
import sys
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import run_p06_16batch_and_30d as m30
import run_p06_regime_5day as mr

if __name__ == "__main__":
    base_rows = [
        r for r in json.loads((OUT_DIR / "p06_winners_30day.json").read_text(encoding="utf-8"))
        if r["arm"] == "P06_Base"
    ]
    arms = ["P06_RegimeHBD_Full", "P06_RegimeHBD_ObsOnly"]
    tasks = [(c, p, cwd, a, 8640, 42) for a in arms for c, p, cwd in m30.ALL8_CASES]

    rows_new = []
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import time
    t_all = time.perf_counter()
    print(f"=== 30-DAY REGIMEHBD ON PREHEAT06: {len(tasks)} jobs (workers=6) ===", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(mr.run_job, t): t for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            rows_new.append(r)
            (OUT_DIR / "p06_regimehbd_30d_partial.json").write_text(json.dumps(rows_new, indent=2), encoding="utf-8")
            print(
                f"[{len(rows_new):2d}/{len(tasks)}] {r['arm']:22s} | {r['case']:12s} | "
                f"score={r['score']:.6f} | reg={r['regret_sum']:7.3f} | "
                f"cold={r['cold_steps']:4d} sw={r['switches']} | G={r['guarded']} | "
                f"{r['wall_s']}s (total {(time.perf_counter()-t_all)/60:.1f}m)",
                flush=True,
            )

    (OUT_DIR / "p06_regimehbd_30d.json").write_text(json.dumps(rows_new, indent=2), encoding="utf-8")
    all_rows = base_rows + rows_new
    all_arms = ["P06_Base"] + arms
    m30.summarize(all_rows, m30.OOD6_CASES, all_arms)
    m30.summarize(all_rows, m30.ALL8_CASES[-2:], all_arms)
    m30.summarize(all_rows, m30.ALL8_CASES, all_arms)
