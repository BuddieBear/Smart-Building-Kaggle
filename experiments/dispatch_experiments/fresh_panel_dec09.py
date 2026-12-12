"""Generate fresh layouts and weather, select on training, then evaluate the locked choice."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
import yaml

import combined_experiments as ce
from superv4c_weather_replay import DailyTrace

ROOT = ce.EXP_DIR / "fresh_panel_dec09"
BASE = "V2CD_SuperV3"
POLICIES = (BASE, "GuardedDepartureEconomizer", "StableCoolingEconomizer", "V2CD_SuperV4c_C7_OverlapGuard")
STEPS = 8640
STATIONS = {"training": ("fairbanks", "atlanta", "phoenix"),
            "validation": ("minneapolis", "denver", "singapore")}
WINDOWS = (("01-03", "02-14"), ("04-02", "05-12"), ("06-15", "08-03"),
           ("06-03", "07-15"), ("08-06", "09-18"), ("01-07", "02-20"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def notebook(name):
    ALIAS = {"V2CD_SuperV3": "cd_super.ipynb", "V2CD_SuperV4c_C7_OverlapGuard": "superv4c_overlap_guard.ipynb", "StableCoolingEconomizer": "stablecoolingeconomizer.ipynb", "OverlapEconomizer": "overlap_economizer.ipynb"}
    fn = ALIAS.get(name, f"{name}.ipynb")
    p = next((ce.KAGGLE_ROOT / "submissions" / sub / fn for sub in ("selected", "milestones", "rejected") if (ce.KAGGLE_ROOT / "submissions" / sub / fn).exists()), ce.KAGGLE_ROOT / "submissions" / "milestones" / fn)
    return p if p.exists() else ce.KAGGLE_ROOT.parent / "0. HVAC" / p.name


def make_weather(split, index, station):
    # Mix two contiguous, hour-aligned 33-day periods from a single station.
    # The extra days cover timezone conversion and interpolation at episode boundaries.
    folder = ROOT / split / "weather"
    folder.mkdir(parents=True, exist_ok=True)
    source = ce.KIT / "smart_buildings/weather"
    archive = pd.read_csv(source / "csv" / (station + ".csv"))
    archive.index = pd.to_datetime(archive.Time, format="%Y%m%d-%H%M")
    first, second = [pd.Timestamp("2023-" + day) for day in WINDOWS[index]]
    seed = (961700 if split == "training" else 972800) + index
    weight = random.Random(seed).uniform(0.6, 0.8)
    periods = [pd.date_range(day, periods=33*24, freq="h") for day in (first, second)]
    cols = ["TempF", "Humidity"]
    values = [archive.loc[t, cols].to_numpy(dtype=float) for t in periods]
    mixed = weight * values[0] + (1-weight) * values[1]
    assert mixed.shape == (792, 2) and np.isfinite(mixed).all()
    assert np.all((mixed[:, 1] >= 0) & (mixed[:, 1] <= 100))
    name = station + ("_blend" if index < 3 else "_blend_2")
    csv = folder / (name + ".csv")
    pd.DataFrame(mixed, index=periods[0], columns=cols).to_csv(csv, index_label="Time")
    reference = yaml.safe_load((source / (station + "_1.yaml")).read_text())
    start = str(first + pd.Timedelta(days=1, hours=6))
    meta = dict(name=name, start_timestamp=start, convection_coefficient=reference["convection_coefficient"],
                weather_csv=Path(os.path.relpath(csv, source)).as_posix())
    preset = folder / (name + ".yaml")
    preset.write_text(yaml.safe_dump(meta), encoding="utf-8")
    return dict(name=name, station=station, first=str(first), second=str(second), first_weight=weight,
                seed=seed, start=start, csv_sha256=digest(csv), csv=str(csv.relative_to(ROOT).as_posix()),
                preset=preset.relative_to(ROOT).as_posix())


def prepare(expanded=False):
    manifest = ROOT / ("manifest_6x6.json" if expanded else "manifest.json")
    if manifest.exists():
        return json.loads(manifest.read_text())
    ce._setup_kit()
    from smart_buildings.run_floor_generator import DEFAULT_RANGES, generate_config, draw_materials
    from smart_buildings.smart_control.utils.scenario_generator import (
        load_scenario_from_parts, generate_scenario_from_config, check_zone_floor_areas, scenario_config_from_dict,
    )
    data = dict(steps=STEPS, rollout_seed=42, notebooks={p:digest(notebook(p)) for p in POLICIES},
                selection="Lowest equal-case mean training score (then lower discomfort, then policy name). "
                          "Validation compares the locked winner with SuperV3, or runner-up if SuperV3 wins.",
                splits={})
    original = prepare() if expanded else None
    if original:
        assert data["notebooks"] == original["notebooks"]
    layouts = set()
    profiles = set()
    for split, stations in STATIONS.items():
        seed0 = 961700 if split == "training" else 972800
        if expanded:
            previous = original["splits"][split]
            weathers = previous["weather"] + [make_weather(split, i+3, s) for i,s in enumerate(stations)]
        else:
            weathers = [make_weather(split, i, s) for i,s in enumerate(stations)]
        for w in weathers:
            assert w["csv_sha256"] not in profiles
            assert w["csv_sha256"] == digest(ROOT / w["csv"])
            profiles.add(w["csv_sha256"])
        materials = draw_materials(random.Random(seed0), 3)
        if expanded:
            materials += draw_materials(random.Random(seed0+300), 3)
        group = data["splits"][split] = dict(weather=weathers, buildings=[], cases=[])
        for i, material in enumerate(materials):
            seed = seed0 + 100*i
            while True:
                name = f"building_{seed}"
                ranges = dict(DEFAULT_RANGES, width=(230,315), height=(170,230), num_floors=2,
                              min_room_size=(26,38), num_ahus=(2,4))
                cfg = generate_config(name=name, seed=seed, building_shape="composite", **ranges)
                cfg["materials"] = material
                try:
                    check_zone_floor_areas(scenario_config_from_dict(cfg))
                    break
                except ValueError:
                    seed += 1
                    if seed >= seed0 + 100*(i+1):
                        raise
            bfile = ROOT / split / "buildings" / (name + ".yaml")
            bfile.parent.mkdir(parents=True, exist_ok=True)
            if bfile.exists():
                assert yaml.safe_load(bfile.read_text(encoding="utf-8")) == cfg
            else:
                bfile.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            building = dict(name=name, seed=seed, config=bfile.relative_to(ROOT).as_posix())
            group["buildings"].append(building)
            for j in (range(6) if expanded else (i,(i+1)%3)):
                w = weathers[j]
                case = ROOT / split / "cases" / name / w["name"]
                if not expanded or case.relative_to(ROOT).as_posix() not in previous["cases"]:
                    output = Path(os.path.relpath(ROOT / split / "cases", ce.KIT)).as_posix()
                    scenario = load_scenario_from_parts(str(bfile), str(ROOT / w["preset"]), output)
                    assert Path(generate_scenario_from_config(scenario)["output_dir"]).resolve() == case
                    gin = case / "config.gin"
                    gin.write_text(gin.read_text(encoding="utf-8").replace(chr(92), "/"), encoding="utf-8")
                layout = digest(case / "zone_map.npy")
                if "zone_map_sha256" in building:
                    assert layout == building["zone_map_sha256"]
                else:
                    assert layout not in layouts
                    layouts.add(layout)
                    building["zone_map_sha256"] = layout
                group["cases"].append(case.relative_to(ROOT).as_posix())
        print(split, group["cases"], flush=True)
        if expanded:
            assert len(set(group["cases"])) == 36 and set(previous["cases"]) <= set(group["cases"])
    write_json(manifest, data)
    return data


def run(job):
    case, name, expected = job
    out = ROOT / "results" / case / (name+".json")
    path = notebook(name)
    assert digest(path) == expected
    if out.exists():
        row = json.loads(out.read_text())
        assert row["notebook_sha256"] == expected and row["steps"] == STEPS and row["guarded"] == 0
        return row
    scope = {}
    for cell in json.loads(path.read_bytes())["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class " in src and "class SubmissionPolicy(" not in src:
            exec(compile(src, str(path), "exec"), scope)
    trace = DailyTrace()
    row = ce.run_case(str(ROOT / case), scope[name], STEPS, trace)
    assert row["steps"] == STEPS and row["guarded"] == 0 and row["person_hours"] > 0
    row.update(scenario=case, notebook_sha256=expected, occupancy_sha256=trace.occupancy.hexdigest())
    counters = ("economizer_steps", "airflow_refinements", "corrected_heating_zone_steps")
    row["controller_counts"] = {k:int(trace.policy.stats[k]) for k in counters if k in trace.policy.stats}
    write_json(out, row)
    print(case, name, round(row["score"],8), flush=True)
    return row


def evaluate(split, names, data, workers):
    cases = data["splits"][split]["cases"]
    jobs = [(case,p,data["notebooks"][p]) for case in cases for p in names]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run,jobs))
    for case in cases:
        assert len({r["occupancy_sha256"] for r in rows if r["scenario"] == case}) == 1
    stats = {}
    for p in names:
        subset = [r for r in rows if r["policy"] == p]
        assert len(subset) == len(cases)
        stats[p] = dict(score=sum(r["score"] for r in subset)/len(cases),
                        person_degree_hours=sum(r["person_degree_hours"] for r in subset),
                        outside_person_hours=sum(r["outside_person_hours"] for r in subset))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--expanded", action="store_true", help="Use the 6 by 6 design in each split")
    ap.add_argument("--prepare-only", action="store_true", help="Generate the cases and manifest without running policies")
    args = ap.parse_args()
    data = prepare(args.expanded)
    if args.prepare_only:
        raise SystemExit(0)
    suffix = "_6x6" if args.expanded else ""
    train = evaluate("training", POLICIES, data, args.workers)
    rank = sorted(train, key=lambda p: (train[p]["score"],train[p]["person_degree_hours"],p))
    winner = rank[0]
    comparison = BASE if winner != BASE else rank[1]
    selection = dict(winner=winner, comparison=comparison, training=train, manifest_sha256=digest(ROOT/f"manifest{suffix}.json"))
    lock = ROOT / f"training_selection{suffix}.json"
    if lock.exists():
        assert json.loads(lock.read_text()) == selection
    else:
        write_json(lock, selection)
    print("TRAINING LOCKED", selection, flush=True)
    val = evaluate("validation", (winner,comparison), data, args.workers)
    write_json(ROOT / f"validation_summary{suffix}.json", val)
    print("VALIDATION", val, flush=True)
