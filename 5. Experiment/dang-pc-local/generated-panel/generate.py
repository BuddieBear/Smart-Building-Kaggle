"""Generate three new starter-kit buildings crossed with six fixed weather windows."""
from __future__ import annotations

import hashlib
import json
import random
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAFF = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\staff-reference")
EXTRA_PACKAGES = Path(r"C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit\.venv\Lib\site-packages")
sys.path.append(str(EXTRA_PACKAGES))
sys.path.insert(0, str(STAFF))

# Scenario generation imports the simulator's Numba kernel, but never executes
# it. The available Python 3.14 environment cannot load its Python 3.12
# binary, so keep the generator importable without changing generated data.
numba_stub = types.ModuleType("numba")
numba_stub.njit = lambda *args, **kwargs: (lambda f: f)
sys.modules["numba"] = numba_stub

import yaml
from smart_buildings.run_floor_generator import build_config
from smart_buildings.smart_control.utils.materials import draw_materials
from smart_buildings.smart_control.utils.scenario_generator import (
    generate_scenario_from_config,
    load_scenario_from_parts,
)

SEEDS = [981101, 981102]
WEATHER = ["atlanta_2", "denver_7", "fairbanks_5", "minneapolis_4", "phoenix_2", "singapore_6"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    building_dir = HERE / "buildings"
    scenario_dir = HERE / "scenarios"
    building_dir.mkdir(parents=True, exist_ok=True)
    # Preserve the original material draw for these two buildings. The third
    # building was removed after generation, not before sampling materials.
    original_batch = [981101, 981102, 981103]
    digest = hashlib.sha256(repr(original_batch).encode()).digest()
    materials = draw_materials(random.Random(int.from_bytes(digest[:8], "big")), len(original_batch))[:2]
    records = []
    for seed, material in zip(SEEDS, materials):
        name = f"building_{seed:04d}"
        config = build_config(seed, name, "composite", material)
        path = building_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        for weather in WEATHER:
            weather_path = STAFF / "smart_buildings" / "weather" / f"{weather}.yaml"
            scenario_config = load_scenario_from_parts(str(path), str(weather_path), output_base_dir=str(scenario_dir))
            result = generate_scenario_from_config(scenario_config)
            out = Path(result["output_dir"])
            records.append({"building": name, "seed": seed, "weather": weather,
                            "config": str(out / "config.gin"),
                            "floor_plan_sha256": sha256(out / "floor_plan.npy"),
                            "zone_map_sha256": sha256(out / "zone_map.npy")})
            print(name, weather, out, flush=True)
    manifest = {"generator": str(STAFF / "smart_buildings" / "run_floor_generator.py"),
                "building_seeds": SEEDS, "weather_draw_seed": 20261209,
                "weather": WEATHER, "cases": records}
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Created {len(records)} scenarios", flush=True)


if __name__ == "__main__":
    main()
