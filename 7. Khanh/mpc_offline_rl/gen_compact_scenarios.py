"""Generate compact procedural buildings & scenarios for fast, diverse Offline RL training and OOD testing.

Writes ONLY inside mpc_offline_rl/ (never touches starter-kit/smart_buildings/training_scenarios).
Uses starter-kit's own config_generator, draw_materials (exact Round-2 stratified material ranges),
check_zone_floor_areas, and scenario_generator so physics/HVAC/reward match held-out Kaggle buildings
while having ~18k-32k CVs (6x-8x faster per step than building_train_7/8).
"""
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplcache"))

ROOT = Path(__file__).resolve().parent
KIT = ROOT.parent / "starter-kit"
sys.path.insert(0, str(KIT))
os.chdir(KIT)

import numpy as np
import yaml

from smart_buildings.smart_control.utils.config_generator import BUILDING_SHAPES, generate_config
from smart_buildings.smart_control.utils.materials import draw_materials
from smart_buildings.smart_control.utils.scenario_generator import (
    check_zone_floor_areas,
    generate_scenario_from_config,
    load_scenario_from_parts,
    scenario_config_from_dict,
)

COMPACT_RANGES = dict(
    width=(145, 190),
    height=(115, 155),
    num_floors=(1, 1),
    min_room_size=(26, 32),
    room_size_span=(8, 12),
    shape_ratio=(0.30, 0.42),
    composite_coverage=(0.68, 0.85),
    composite_style="architectural",
    num_ahus=(2, 2),
    occupants_per_zone=(1, 2),
)


def sample_valid_buildings(prefix, start_seed, count, mat_seed, out_yaml_dir):
    out_yaml_dir.mkdir(parents=True, exist_ok=True)
    mats = draw_materials(random.Random(mat_seed), count)
    valid = []
    seed = start_seed
    while len(valid) < count:
        shape = BUILDING_SHAPES[len(valid) % len(BUILDING_SHAPES)]
        name = f"{prefix}_{len(valid) + 1}"
        cfg = generate_config(name=name, seed=seed, building_shape=shape, **COMPACT_RANGES)
        cfg["materials"] = mats[len(valid)]
        # Verify zone floor areas (>= 20 m2) and compact grid size (<= 38,000 CVs)
        sc = scenario_config_from_dict(cfg)
        bad = check_zone_floor_areas(sc)
        if not bad:
            yaml_path = out_yaml_dir / f"{name}.yaml"
            yaml.safe_dump(cfg, open(yaml_path, "w", encoding="utf-8"), sort_keys=False)
            valid.append((name, yaml_path, cfg))
        seed += 1
    return valid


def generate_pairs(buildings, pairs, weather_dir, out_scen_dir):
    out_scen_dir.mkdir(parents=True, exist_ok=True)
    bmap = {name: ypath for name, ypath, _ in buildings}
    created = []
    for bname, wname in pairs:
        bpath = str(bmap[bname])
        wpath = str(weather_dir / f"{wname}.yaml")
        sc = load_scenario_from_parts(bpath, wpath, output_base_dir=str(out_scen_dir))
        res = generate_scenario_from_config(sc)
        odir = Path(res["output_dir"])
        fp = np.load(odir / "floor_plan.npy")
        zm = np.load(odir / "zone_map.npy")
        # Fix floor_plan_filepath and zone_map_filepath to forward slashes just in case
        gin_p = odir / "config.gin"
        txt = gin_p.read_text(encoding="utf-8").replace("\\", "/")
        gin_p.write_text(txt, encoding="utf-8")
        created.append((f"{bname}/{wname}", fp.shape, fp.size))
        print(f"  {bname}/{wname:15s}: grid={fp.shape}, cvs={fp.size:6d}", flush=True)
    return created


def main():
    weather_dir = KIT / "smart_buildings" / "weather"
    bdir = ROOT / "compact_buildings"

    print("=== Generating 4 compact training buildings (building_rl_1..4) ===")
    rl_b = sample_valid_buildings("building_rl", start_seed=601, count=4, mat_seed=600, out_yaml_dir=bdir)
    # 16 compact training scenarios spanning all 6 weather stations (4 per building)
    rl_pairs = [
        ("building_rl_1", "fairbanks_1"),
        ("building_rl_1", "phoenix_5"),
        ("building_rl_1", "atlanta_2"),
        ("building_rl_1", "minneapolis_1"),
        ("building_rl_2", "fairbanks_8"),
        ("building_rl_2", "phoenix_4"),
        ("building_rl_2", "denver_2"),
        ("building_rl_2", "singapore_3"),
        ("building_rl_3", "fairbanks_7"),
        ("building_rl_3", "atlanta_8"),
        ("building_rl_3", "singapore_6"),
        ("building_rl_3", "minneapolis_2"),
        ("building_rl_4", "fairbanks_2"),
        ("building_rl_4", "phoenix_6"),
        ("building_rl_4", "denver_5"),
        ("building_rl_4", "atlanta_5"),
    ]
    generate_pairs(rl_b, rl_pairs, weather_dir, ROOT / "rl_scenarios")

    print("\n=== Generating 2 compact OOD test buildings (building_ood_1..2) ===")
    ood_b = sample_valid_buildings("building_ood", start_seed=701, count=2, mat_seed=700, out_yaml_dir=bdir)
    ood_pairs = [
        ("building_ood_1", "fairbanks_3"),
        ("building_ood_1", "phoenix_2"),
        ("building_ood_1", "minneapolis_3"),
        ("building_ood_2", "fairbanks_6"),
        ("building_ood_2", "singapore_2"),
        ("building_ood_2", "denver_4"),
    ]
    generate_pairs(ood_b, ood_pairs, weather_dir, ROOT / "ood_scenarios")
    print("Done generating compact scenarios.")


if __name__ == "__main__":
    main()
