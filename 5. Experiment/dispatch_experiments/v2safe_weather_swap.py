"""Matched weather replay on six official buildings, with per-zone occupancy verification."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import tempfile

from combined_experiments import KIT, run_case
from triple_safe_ablation import NOTEBOOK
import numpy as np


OUT = Path(__file__).resolve().parent / "v2safe_weather_swap_results"
DATA = KIT / "smart_buildings"
START = datetime(2023, 1, 1, 6)
WINDOWS = {"ordinary_cold": "fairbanks_3", "extreme_cold": "fairbanks_1",
           "ordinary_hot": "phoenix_3", "extreme_hot": "phoenix_5"}
BUILDINGS = (1, 2, 4, 5, 7, 8)


class Occupancy:
    def initialize(self, env, policy, steps):
        self.digest = hashlib.sha256()
        self.zones = None
        self.steps = 0

    def record(self, i, env, info, action):
        if self.zones is None:
            self.zones = sorted(info.zone_reward_infos)
            self.digest.update(json.dumps(self.zones).encode())
        values = [info.zone_reward_infos[z].average_occupancy for z in self.zones]
        self.digest.update(np.asarray(values, dtype="<f8").tobytes())
        self.steps += 1


def make_weather(window, dest):
    import yaml
    preset = yaml.safe_load((DATA / "weather" / (window + ".yaml")).read_text())
    start = datetime.fromisoformat(str(preset["start_timestamp"]))
    delta = START - start
    temperatures = []
    with (DATA / "weather" / preset["weather_csv"]).open() as inp, dest.open("w", newline="") as out:
        src = csv.DictReader(inp)
        dst = csv.DictWriter(out, fieldnames=src.fieldnames)
        dst.writeheader()
        for row in src:
            timestamp = datetime.strptime(row["Time"], "%Y%m%d-%H%M")
            if start <= timestamp < start + timedelta(days=30):
                temperatures.append(float(row["TempC"]))
            if start - timedelta(days=1) <= timestamp <= start + timedelta(days=32):
                row["Time"] = (timestamp + delta).strftime("%Y%m%d-%H%M")
                dst.writerow(row)
    assert len(temperatures) == 720
    return dict(source_start=str(start), mean_C=statistics.mean(temperatures),
                min_C=min(temperatures), max_C=max(temperatures))


def run(job):
    building, condition, steps = job
    name = f"building_train_{building}"
    path = OUT / name / f"{condition}_{steps}.json"
    if path.exists():
        return
    source = DATA / "training_scenarios" / name / f"fairbanks_{building}"
    scope = {}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf8"))["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class " in src and "class SubmissionPolicy" not in src:
            exec(src, scope)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        weather = directory / "weather.csv"
        meta = make_weather(WINDOWS[condition], weather)
        config = (source / "config.gin").read_text(encoding="utf8")
        for key, value in (("start_timestamp", str(START)), ("weather_csv_path", weather.as_posix())):
            config, count = re.subn("^" + key + " = .*?$", lambda _: f"{key} = '{value}'", config, flags=re.M)
            assert count == 1
        (directory / "config.gin").write_text(config, encoding="utf8")
        for filename in ("config.yaml", "floor_plan.npy", "zone_map.npy"):
            shutil.copyfile(source / filename, directory / filename)
        trace = Occupancy()
        row = run_case(str(directory), scope["TripleCombinedV2Safe"], steps, trace)
        assert trace.steps == row["steps"] == steps and row["guarded"] == 0
    row.update(scenario=f"{name}/{condition}", weather_window=WINDOWS[condition],
               weather=meta, calendar_start=str(START), seed=42, occupancy_digest=trace.digest.hexdigest())
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(row, indent=2), encoding="utf8")
    temp.replace(path)
    print(name, condition, f"{row['score']:.8f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--buildings", type=int, nargs="+", default=list(BUILDINGS))
    args = parser.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, [(b, c, args.steps) for b in args.buildings for c in WINDOWS]))
