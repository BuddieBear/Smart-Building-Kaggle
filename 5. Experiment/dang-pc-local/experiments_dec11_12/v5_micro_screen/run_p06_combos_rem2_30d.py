"""30-day (8,640-step, seed 42) 4-case validation for the remaining 2 combos:
  1. Combo_MM040_GR0025
  2. Combo_GR0025_RegimeObs
4 fast representative cases: 973300_minn, 972800_minn, 973200_sg, fairbanks_8
(all 4 finish in ~7-8 min in Wave 1 on 6 workers).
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

CASES4 = [
    ("973300_minn", str(m16.DATA_VAL / "building_973300/minneapolis_blend/config.gin"), m16.EXP_CWD),
    ("972800_minn", str(m16.DATA_VAL / "building_972800/minneapolis_blend/config.gin"), m16.EXP_CWD),
    ("973200_sg",   str(m16.DATA_VAL / "building_973200/singapore_blend/config.gin"), m16.EXP_CWD),
    ("fairbanks_8", str(m16.TS_DIR / "building_train_8/fairbanks_8/config.gin"), str(m16.KIT)),
]

ARMS = ["Combo_MM040_GR0025", "Combo_GR0025_RegimeObs"]

if __name__ == "__main__":
    base_rows = [
        r for r in json.loads((OUT_DIR / "p06_winners_30day.json").read_text(encoding="utf-8"))
        if r["arm"] == "P06_Base" and r["case"] in {c for c, _, _ in CASES4}
    ]
    base_map = {r["case"]: r for r in base_rows}
    tasks = [(c, p, cwd, a, 8640, 42) for a in ARMS for c, p, cwd in CASES4]

    rows_new = []
    t_all = time.perf_counter()
    print(f"=== 30-DAY 4-CASE CHECK: {len(tasks)} jobs (workers=6) ===", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(mc.run_job, t): t for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            rows_new.append(r)
            (OUT_DIR / "p06_combos_rem2_30d_partial.json").write_text(json.dumps(rows_new, indent=2), encoding="utf-8")
            b = base_map[r["case"]]
            dp = 100.0 * (r["score"] - b["score"]) / b["score"]
            print(
                f"[{len(rows_new)}/{len(tasks)}] {r['arm']:22s} | {r['case']:12s} | "
                f"{r['score']:.6f} vs {b['score']:.6f} ({dp:+.3f}%) | "
                f"reg={r['regret_sum']:.3f} vs {b['regret_sum']:.3f} | G={r['guarded']} | "
                f"{r['wall_s']}s (total {(time.perf_counter()-t_all)/60:.1f}m)",
                flush=True,
            )

    (OUT_DIR / "p06_combos_rem2_30d.json").write_text(json.dumps(rows_new, indent=2), encoding="utf-8")
    m16.summarize(base_rows + rows_new, CASES4, ["P06_Base"] + ARMS)
