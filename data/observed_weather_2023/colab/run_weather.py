"""Run a matched comparison on one building and weather preset."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "5. Experiment/dispatch_experiments"))
import combined_experiments as ce
from superv4c_weather_replay import DailyTrace, load_controller


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--building", required=True)
    parser.add_argument("--weather", required=True)
    parser.add_argument("--policies", nargs="+", required=True)
    parser.add_argument("--days", type=int, choices=range(1, 31), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve() / f"{args.days}d" / args.building / args.weather
    data = ROOT / "6. Data"
    building = data / "expanded_panel/validation/buildings" / (args.building + ".yaml")
    weather = data / "observed_weather_2023/presets" / (args.weather + ".yaml")
    ce._setup_kit()
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config, load_scenario_from_parts,
    )

    output.mkdir(parents=True, exist_ok=True)
    steps = args.days * 288
    occupancy = None
    directory = None
    for name in args.policies:
        policy, digest = load_controller(name)
        checkpoint = output / (name + ".json")
        if checkpoint.exists():
            row = json.loads(checkpoint.read_bytes())
        else:
            if directory is None:
                cfg = load_scenario_from_parts(str(building), str(weather), "colab_cases")
                result = generate_scenario_from_config(cfg)
                directory = Path(result["output_dir"]).resolve()
                if os.name == "nt":
                    gin = Path(result["gin_config_path"])
                    gin.write_text(gin.read_text().replace(chr(92), "/"))
            trace = DailyTrace()
            row = ce.run_case(str(directory), policy, steps, trace)
            row.update(building=args.building, scenario=args.weather, seed=42,
                       notebook_sha256=digest, occupancy_sha256=trace.occupancy.hexdigest())
        if (row["policy"] != name or row["notebook_sha256"] != digest or row["steps"] != steps
                or row["guarded"] or not math.isfinite(row["score"]) or row["seed"] != 42
                or row["building"] != args.building or row["scenario"] != args.weather):
            raise ValueError(f"Invalid rollout for {checkpoint}")
        if occupancy is not None and row["occupancy_sha256"] != occupancy:
            raise ValueError(f"Occupancy differs between policies for {args.building}/{args.weather}")
        occupancy = row["occupancy_sha256"]
        if not checkpoint.exists():
            with checkpoint.with_suffix(".tmp").open("w", encoding="utf-8") as stream:
                json.dump(row, stream, indent=2, allow_nan=False)
            checkpoint.with_suffix(".tmp").replace(checkpoint)
        print(f"{args.building} {args.weather} {name}  score {row['score']:.9f}  "
              f"occupied discomfort {row['person_degree_hours']:.4f}", flush=True)


if __name__ == "__main__":
    main()
