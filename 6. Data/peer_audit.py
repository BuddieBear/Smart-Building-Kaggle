"""Generate and evaluate a fresh 2-layout by 2-weather audit outside the development panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import sys

import pandas as pd
import numpy as np
import yaml

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA.parent / "5. Experiment" / "dispatch_experiments"))
import fresh_panel_dec09 as panel

ROOT = DATA / "peer_audit"
POLICIES = ("V2CD_SuperV3", "V2CD_SuperV4c_C7", "V2CD_SuperV4c_C7_OverlapGuard",
            "StableCoolingEconomizer", "OverlapEconomizer")
OG = POLICIES[2]


def weather(station, periods, weight, suffix="_audit"):
    src = panel.ce.KIT / "smart_buildings" / "weather"
    archive = pd.read_csv(src / "csv" / (station + ".csv"))
    archive.index = pd.to_datetime(archive.Time, format="%Y%m%d-%H%M")
    windows = [pd.date_range(day, periods=792, freq="h") for day in periods]
    a, b = [archive.loc[t, ["TempF", "Humidity"]].to_numpy() for t in windows]
    values = weight*a + (1-weight)*b
    assert np.isfinite(values).all() and np.all((values[:, 1] >= 0) & (values[:, 1] <= 100))
    folder = ROOT / "weather"
    folder.mkdir(parents=True, exist_ok=True)
    name = station + suffix
    csv = folder / (name + ".csv")
    pd.DataFrame(values, index=windows[0], columns=["TempF","Humidity"]).to_csv(csv, index_label="Time")
    cfg = yaml.safe_load((src / (station + "_1.yaml")).read_text())
    cfg.update(name=name, start_timestamp=str(windows[0][0]+pd.Timedelta(hours=30)),
               weather_csv=Path(os.path.relpath(csv,src)).as_posix())
    preset = folder / (name + ".yaml")
    preset.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return dict(station=station, name=name, source_periods=periods, weight=weight,
                sha256=panel.digest(csv), preset=preset.relative_to(ROOT).as_posix())


def prepare(*, seeds=(984207,985207), weather_specs=None, policies=POLICIES,
            weather_suffix="_audit", prior_audit=None):
    manifest = ROOT / "manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    panel.ce._setup_kit()
    from smart_buildings.run_floor_generator import DEFAULT_RANGES, generate_config, draw_materials
    from smart_buildings.smart_control.utils.scenario_generator import (
        check_zone_floor_areas, generate_scenario_from_config, load_scenario_from_parts, scenario_config_from_dict,
    )
    if weather_specs is None:
        weather_specs = [("denver", ["2023-09-01", "2023-10-18"], .64),
                         ("singapore", ["2023-03-04", "2023-11-07"], .72)]
    profiles = [weather(station,periods,weight,weather_suffix) for station,periods,weight in weather_specs]
    materials = draw_materials(random.Random(seeds[0]), len(seeds))
    data = dict(weather=profiles, buildings=[], cases=[], steps=panel.STEPS, rollout_seed=42,
                notebooks={p: panel.digest(panel.notebook(p)) for p in policies})
    expanded = json.loads((panel.ce.EXP_DIR/"fresh_panel_dec09"/"manifest_6x6.json").read_text())
    known = {b["zone_map_sha256"] for g in expanded["splits"].values() for b in g["buildings"]}
    known_weather = {w["csv_sha256"] for g in expanded["splits"].values() for w in g["weather"]}
    if prior_audit is not None:
        earlier = json.loads(prior_audit.read_bytes())
        known.update(b["zone_map_sha256"] for b in earlier["buildings"])
        known_weather.update(w["sha256"] for w in earlier["weather"])
    assert len({w["sha256"] for w in profiles}) == len(profiles)
    assert not {w["sha256"] for w in profiles}.intersection(known_weather)
    shipped = panel.ce.KIT/"smart_buildings"/"training_scenarios"
    known.update(panel.digest(p) for p in shipped.glob("*/*/zone_map.npy"))
    for seed0, shape, material in zip(seeds, ("rectangle","composite"), materials, strict=True):
        for seed in range(seed0,seed0+100):
            name = f"building_{seed}"
            ranges = dict(DEFAULT_RANGES,width=(205,240),height=(150,185),min_room_size=(29,38),
                          num_floors=2,num_ahus=(2,3))
            cfg = generate_config(name=name, seed=seed, building_shape=shape, **ranges)
            cfg["materials"] = material
            try:
                check_zone_floor_areas(scenario_config_from_dict(cfg))
                break
            except ValueError:
                continue
        else:
            raise ValueError("No valid layout")
        building = ROOT/"buildings"/(name+".yaml")
        building.parent.mkdir(parents=True,exist_ok=True)
        building.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
        layout = None
        for w in profiles:
            target = Path(os.path.relpath(ROOT/"cases",panel.ce.KIT)).as_posix()
            scenario=load_scenario_from_parts(str(building),str(ROOT/w["preset"]),target)
            case=Path(generate_scenario_from_config(scenario)["output_dir"]).resolve()
            gin=case/"config.gin"
            gin.write_text(gin.read_text(encoding="utf-8").replace(chr(92),"/"),encoding="utf-8")
            geometry=panel.digest(case/"zone_map.npy")
            assert geometry not in known and (layout is None or layout==geometry)
            layout=geometry
            data["cases"].append(case.relative_to(ROOT).as_posix())
        known.add(layout)
        data["buildings"].append(dict(name=name,seed=seed,shape=shape,zone_map_sha256=layout))
    panel.write_json(manifest,data)
    return data


def run(job):
    panel.ROOT=ROOT
    return panel.run(job)


def record_audit(manifest, cases):
    heading = "### Completed four-case OverlapGuard peer audit"
    lines = [heading, "",
             "Each row covers 8,640 five-minute actions at seed 42. All five frozen policies "
             "had identical room occupancy within each case and zero fallback actions. "
             "A positive percentage means OverlapGuard scored worse than the policy in that row.", "",
             "| Building / weather | Policy | Score | OverlapGuard difference | Occupied person-degree-hours | Outside person-hours |",
             "|---|---|---:|---:|---:|---:|"]
    assert set(cases) == set(manifest["cases"]) and len(cases) == 4
    for case, scores in cases.items():
        assert set(scores) == set(POLICIES)
        occupancy = set()
        for policy in POLICIES:
            row = json.loads((ROOT / "results" / case / (policy + ".json")).read_text())
            assert row["steps"] == 8640 and row["guarded"] == 0
            assert row["notebook_sha256"] == manifest["notebooks"][policy]
            assert row["score"] == scores[policy]["score"]
            occupancy.add(row["occupancy_sha256"])
            pct = scores[policy]["overlapguard_change_pct"]
            lines.append(f"| {case.removeprefix('cases/')} | {policy} | {row['score']:.9f} "
                         f"| {pct:+.4f}% | {row['person_degree_hours']:.4f} | {row['outside_person_hours']:.2f} |")
        assert len(occupancy) == 1
    lines += ["", "[Four-case comparison](<../6. Data/peer_audit/comparison.json>) and "
              "[monthly results with energy costs](<../6. Data/peer_audit/results/cases/>)."]
    log = DATA.parent / "5. Experiment" / "EXPERIMENT_LOG.md"
    if heading not in log.read_text(encoding="utf-8"):
        with log.open("a", encoding="utf-8") as f:
            f.write("\n\n" + "\n".join(lines) + "\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--report-only",action="store_true",help="Verify the completed audit and update the experiment log")
    args=ap.parse_args()
    manifest=prepare()
    if args.report_only:
        record_audit(manifest,json.loads((ROOT/"comparison.json").read_text()))
        raise SystemExit(0)
    jobs=[(c,p,manifest["notebooks"][p]) for c in manifest["cases"] for p in POLICIES]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(run,jobs))
    cases={}
    for case in manifest["cases"]:
        group={r["policy"]:r for r in rows if r["scenario"]==case}
        assert len(group)==len(POLICIES) and len({r["occupancy_sha256"] for r in group.values()})==1
        cases[case]={p:dict(score=r["score"],person_degree_hours=r["person_degree_hours"],
                           outside_person_hours=r["outside_person_hours"],
                           overlapguard_change_pct=100*(group[OG]["score"]/r["score"]-1))
                     for p,r in group.items()}
    panel.write_json(ROOT/"comparison.json",cases)
    record_audit(manifest,cases)
    print("Matched four complete 30-day cases",flush=True)
