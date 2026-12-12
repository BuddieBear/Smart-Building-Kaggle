"""Run full 30-day (8,640-step) validation on 6-OOD + 2-Fairbanks for the remaining
4 Stage-1 passers (D01, D07, D09, D12) that were cut off by the top-5 cap,
comparing against P06_Base already saved in p06_winners_30day.json.
"""
import json
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p06_16batch_and_30d as m

REMAINING_ARMS = [
    "D01_GainClamp_070_220",
    "D09_GainRate_0025",
    "D07_Preheat_085_S25",
    "D12_MaxMargin_040",
]

if __name__ == "__main__":
    out_dir = m.OUT_DIR
    base_rows = [
        r for r in json.loads((out_dir / "p06_winners_30day.json").read_text(encoding="utf-8"))
        if r["arm"] == "P06_Base"
    ]
    tasks = [(c, p, cwd, a, 8640, 42) for a in REMAINING_ARMS for c, p, cwd in m.ALL8_CASES]
    rows_new = m.run_stage(
        tasks, 6,
        out_dir / "p06_winners_30day_rest.json",
        out_dir / "p06_winners_30day_rest_partial.json",
        "STAGE 2B (30-day 6-OOD + 2-Fairbanks for D01/D09/D07/D12)",
    )
    all_rows = base_rows + rows_new
    arms = ["P06_Base"] + REMAINING_ARMS
    m.summarize(all_rows, m.OOD6_CASES, arms)
    m.summarize(all_rows, m.ALL8_CASES[-2:], arms)
    m.summarize(all_rows, m.ALL8_CASES, arms)
