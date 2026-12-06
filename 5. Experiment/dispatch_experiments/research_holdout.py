"""Evaluate on a fixed, newly generated floor plan and a reserved recorded weather strip."""
import argparse
import json
import os
from pathlib import Path
from research_dispatch import (FlowPreservingReset, HeatBalanceDispatchPolicy, HeatingEconomy,
                               OriginalHeatReset, WaterTrimRespond, ZoneStartWaterReset)
from run import RESULTS, run
from smart_buildings.smart_control.utils.scenario_generator import (
    generate_scenario_from_config, load_scenario_from_parts)


if __name__ == "__main__":
    choices = {v.__name__: v for v in (HeatingEconomy, WaterTrimRespond, FlowPreservingReset,
                                        HeatBalanceDispatchPolicy, OriginalHeatReset, ZoneStartWaterReset)}
    parser = argparse.ArgumentParser()
    parser.add_argument("policies", nargs="+", choices=choices)
    args = parser.parse_args()
    base = RESULTS / "research_results" / "generated"
    scenario = base / "seed_31415" / "fairbanks_3"
    gin = scenario / "config.gin"
    if not gin.exists() or gin.stat().st_size == 0:
        config = load_scenario_from_parts("smart_buildings/buildings/building_train_1.yaml",
                                          "smart_buildings/weather/fairbanks_3.yaml", os.path.relpath(base))
        config.name = "seed_31415/fairbanks_3"
        config.seed = 31415
        config.floor_plan.width, config.floor_plan.height = 246, 178
        config.floor_plan.building_shape = "rectangle"
        generate_scenario_from_config(config)
        # Gin parses string escapes; preserve Windows paths in generated literals.
        gin.write_text(gin.read_text().replace("\\", "/"))
    for name in args.policies:
        row = run(str(scenario.resolve()), choices[name], 8640)
        assert row["steps"] == 8640 and row["guarded"] == 0 and row["components"] is not None
        row["scenario"] = "seed_31415/fairbanks_3"
        (scenario / (name + ".json")).write_text(json.dumps(row, indent=2))
        print(name, row["reward"], row["outside_person_hours"], row["person_degree_hours"], flush=True)
