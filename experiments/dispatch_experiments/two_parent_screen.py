"""Matched two-day screens for direct StableCooling and GuardedDeparture variants."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import fresh_panel_dec09 as panel
from superv4c_weather_replay import DailyTrace

STABLE = "StableCoolingEconomizer"
GUARDED = "GuardedDepartureEconomizer"
OUT = panel.ce.EXP_DIR / "two_parent_results"


def run(job):
    parent, weather, building, split, variant = job
    directory = panel.ROOT / split / "cases" / building / weather
    source = panel.notebook(parent)
    import json
    scope = {}
    for cell in json.loads(source.read_bytes())["cells"]:
        code = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class " in code and "class SubmissionPolicy(" not in code:
            exec(compile(code, str(source), "exec"), scope)
    base = scope[parent]

    class QuarterDegreeCooling(base):
        COOLING_SUPPLY_TARGETS = np.arange(285.0, 299.01, 0.25)

    class GuardedColdEdge(base):
        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and engaged and self.leaving and not self.day_off and not self.sense_dead:
                cap = self._capacity()
                extra = self.heating_release & (self.confirmed_leaves >= cap) & (self.fused_leaves < cap) & ~self.released
                cold = extra & (estimate <= self.comfort[0])
                self.stats["cold_edge_steps"] = self.stats.get("cold_edge_steps", 0) + int(cold.sum())
                low = np.where(cold, np.maximum(low, self.comfort[0] - 1.0), low)
            return low, high, now, engaged

    policy = (QuarterDegreeCooling if parent == STABLE else GuardedColdEdge) if variant else base
    trace = DailyTrace()
    row = panel.ce.run_case(str(directory), policy, 576, trace)
    assert row["steps"] == 576 and row["guarded"] == 0
    row.update(occupancy_sha256=trace.occupancy.hexdigest(), parent_sha256=panel.digest(source),
               cold_edge_steps=trace.policy.stats.get("cold_edge_steps", 0),
               airflow_refinements=trace.policy.stats.get("airflow_refinements", 0))
    panel.write_json(OUT / split / building / weather / (policy.__name__ + ".json"), row)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    pairs = [(STABLE, "denver_blend"), (GUARDED, "minneapolis_blend")] if args.validation else [
        (STABLE, "atlanta_blend"), (GUARDED, "fairbanks_blend")]
    split, building = ("validation", "building_972800") if args.validation else ("training", "building_961700")
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, [(p, w, building, split, v) for p, w in pairs for v in (False, True)]))
    for base, candidate in zip(rows[::2], rows[1::2]):
        assert base["occupancy_sha256"] == candidate["occupancy_sha256"] and base["person_hours"] > 0
        print(base["policy"], candidate["policy"], 100*(candidate["score"]/base["score"]-1), flush=True)
