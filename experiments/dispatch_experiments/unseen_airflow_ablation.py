"""Isolate the StableCooling airflow refinement on the two Miami cases."""
from concurrent.futures import ProcessPoolExecutor
import json

from unseen_feb_sep import ROOT, STEPS, panel
from superv4c_weather_replay import load_controller


def run(case):
    base, digest = load_controller("StableCoolingEconomizer")
    credit = next(cls for cls in base.__mro__ if cls.__name__ == "CoolingCreditEconomizer")
    trace = panel.DailyTrace()
    row = panel.ce.run_case(str(ROOT/case), credit, STEPS, trace)
    assert row["guarded"] == 0 and row["steps"] == STEPS
    row.update(occupancy_sha256=trace.occupancy.hexdigest(), parent_sha256=digest)
    panel.write_json(ROOT/"airflow_ablation"/case/"CoolingCreditEconomizer.json", row)


if __name__ == "__main__":
    cases = json.loads((ROOT/"design.json").read_bytes())["cases"]
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, [c for c in cases if "miami" in c and not (ROOT/"airflow_ablation"/c/"CoolingCreditEconomizer.json").exists()]))
