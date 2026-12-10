"""Frozen four-case audit of two leaderboard leaders and two distinct challengers."""
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fresh_panel_dec09 as panel
import yaml

ROOT = panel.ce.KAGGLE_ROOT / "6. Data/unseen_feb_sep"
WEATHER = {"boston": "2023-02-20", "miami": "2023-09-18"}
POLICIES = ("StableCoolingEconomizer", "GuardedDepartureEconomizer", "OverlapEconomizer", "GuardedLikelyOccupant")
STEPS = 864


def prepare(root=ROOT, weather_dates=WEATHER, seeds=(811241, 811541), capacities=None):
    panel.ce._setup_kit()
    from smart_buildings.run_floor_generator import DEFAULT_RANGES, generate_config, draw_materials
    from smart_buildings.smart_control.utils.scenario_generator import (
        load_scenario_from_parts, generate_scenario_from_config, check_zone_floor_areas, scenario_config_from_dict)
    root.mkdir(parents=True, exist_ok=True)
    cases = []
    for idx, seed0 in enumerate(seeds):
        material = draw_materials(random.Random(seed0), 1)[0]
        for seed in range(seed0, seed0 + 100):
            name = f"building_{seed}"
            ranges = dict(DEFAULT_RANGES, width=(230,315), height=(170,230), num_floors=2,
                          min_room_size=(26,38), num_ahus=(2,4))
            cfg = generate_config(name=name, seed=seed, building_shape="composite", **ranges)
            cfg["materials"] = material
            try:
                check_zone_floor_areas(scenario_config_from_dict(cfg))
                break
            except ValueError:
                continue
        else:
            raise ValueError("No valid layout")
        if capacities is not None:
            cfg["simulation"]["occupants_per_zone"] = capacities[idx]
        building = root / (name + ".yaml")
        building.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        for station,date in weather_dates.items():
            ref = panel.ce.KAGGLE_ROOT / "6. Data/observed_weather_2023/presets" / (station+"_winter.yaml")
            # Preserve the same station CSV and convection coefficient.
            preset = yaml.safe_load(ref.read_bytes())
            preset.update(name=station+"_"+date, start_timestamp=date+" 06:00")
            weather = root / (preset["name"]+".yaml")
            weather.write_text(yaml.safe_dump(preset), encoding="utf-8")
            directory = root / "cases" / name / preset["name"]
            if not (directory / "config.gin").exists():
                cfg_case = load_scenario_from_parts(str(building), str(weather), Path(os.path.relpath(root/"cases", panel.ce.KIT)).as_posix())
                assert Path(generate_scenario_from_config(cfg_case)["output_dir"]).resolve() == directory
                gin = directory/"config.gin"
                gin.write_text(gin.read_text(encoding="utf-8").replace(chr(92), "/"), encoding="utf-8")
            cases.append(directory.relative_to(root).as_posix())
    return cases


def run(job):
    panel.ROOT = ROOT
    panel.STEPS = STEPS
    return panel.run(job)


if __name__ == "__main__":
    cases = prepare()
    frozen = {name:panel.digest(panel.notebook(name)) for name in POLICIES}
    panel.write_json(ROOT/"design.json", dict(cases=cases, notebooks=frozen, steps=STEPS, seed=42))
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run, [(c,n,frozen[n]) for c in cases for n in POLICIES]))
    for c in cases:
        assert len({r["occupancy_sha256"] for r in rows if r["scenario"] == c}) == 1

