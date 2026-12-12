"""30-day (8,640-step, seed 42) 4-case validation for Combo_ALL3,
comparing directly against P06_Base and the other combos on the same 4 cases.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import run_p06_16batch_and_30d as m16
import run_p06_combos_5day as mc
import run_p06_combos_rem2_30d as mr2

if __name__ == "__main__":
    base_rows = [
        r for r in json.loads((OUT_DIR / "p06_winners_30day.json").read_text(encoding="utf-8"))
        if r["arm"] == "P06_Base" and r["case"] in {c for c, _, _ in mr2.CASES4}
    ]
    base_map = {r["case"]: r for r in base_rows}
    tasks = [(c, p, cwd, "Combo_ALL3", 8640, 42) for c, p, cwd in mr2.CASES4]

    rows_new = []
    t_all = time.perf_counter()
    print(f"=== 30-DAY 4-CASE CHECK (Combo_ALL3): {len(tasks)} jobs (workers=4) ===", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(mc.run_job, t): t for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            rows_new.append(r)
            b = base_map[r["case"]]
            dp = 100.0 * (r["score"] - b["score"]) / b["score"]
            print(
                f"[{len(rows_new)}/{len(tasks)}] {r['arm']:12s} | {r['case']:12s} | "
                f"{r['score']:.6f} vs {b['score']:.6f} ({dp:+.3f}%) | "
                f"reg={r['regret_sum']:.3f} vs {b['regret_sum']:.3f} | G={r['guarded']} | "
                f"{r['wall_s']}s (total {(time.perf_counter()-t_all)/60:.1f}m)",
                flush=True,
            )

    (OUT_DIR / "p06_all3_30d.json").write_text(json.dumps(rows_new, indent=2), encoding="utf-8")
    m16.summarize(base_rows + rows_new, mr2.CASES4, ["P06_Base", "Combo_ALL3"])
