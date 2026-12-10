"""Frozen supplemental heating floor comparison with offline room diagnostics."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import os
from pathlib import Path

import fresh_panel_dec09 as panel

DATA = panel.ce.KAGGLE_ROOT / "6. Data"
OUT = DATA / "guarded_departure_depth"
POLICIES = ("GuardedDepartureEconomizer", "GuardedColdEdge", "GuardedColdFloor")
ABLATION = "GuardedNoSupplementalSetback"
CASES = (("building_972800", "minneapolis_blend", 30),
         ("building_973000", "boston_winter", 7), ("building_973200", "albuquerque_winter", 7),
         ("building_972901", "seattle_winter", 7), ("building_973300", "miami_summer", 7))


def case_path(building, weather):
    if weather == "minneapolis_blend":
        return panel.ROOT / "validation/cases" / building / weather
    return OUT / "cases" / building / weather


class RoomTrace(panel.DailyTrace):
    def initialize(self, env, policy, steps):
        super().initialize(env, policy, steps)
        self.room_days = []
        self.zone = {room: i for i, z in enumerate(policy.zones)
                     for room in env.building.simulator.hvac.get_zones_for_vav(z)}
        self.mask = None
        original = policy._targets

        def trace_targets(obs, estimate, hour, day):
            result = original(obs, estimate, hour, day)
            cap = policy._capacity()
            self.mask = (result[2] and result[3] and policy.leaving and not policy.day_off
                         and not policy.sense_dead)
            self.mask = (policy.heating_release & (policy.confirmed_leaves >= cap)
                         & (policy.fused_leaves < cap) & ~policy.released
                         & (estimate <= policy.comfort[0])) if self.mask else None
            return result

        policy._targets = trace_targets

    def record(self, i, env, info, action):
        super().record(i, env, info, action)
        if i % 288 == 0:
            self.room_days.append({})
        for room in self.rooms:
            v = info.zone_reward_infos[room]
            eligible = self.mask is not None and self.mask[self.zone[room]]
            people = v.average_occupancy
            cold = max(0, v.heating_setpoint_temperature - v.zone_air_temperature)
            hot = max(0, v.zone_air_temperature - v.cooling_setpoint_temperature)
            if eligible or (people and (cold or hot)):
                r = self.room_days[-1].setdefault(room, dict(eligible=0, occupied_eligible=0, pdh=0.0))
                r["eligible"] += int(eligible)
                r["occupied_eligible"] += int(eligible and people > 0)
                r["pdh"] += people * (cold + hot) / 12


def run(job):
    building, weather, days, name = job
    path = panel.notebook(POLICIES[0] if name == ABLATION else name)
    dst = OUT / "results" / building / weather / (name + ".json")
    identity = dict(policy=name, notebook_sha256=panel.digest(path), steps=days*288, seed=42)
    if dst.exists():
        row = json.loads(dst.read_bytes())
        assert all(row[k] == v for k, v in identity.items()) and row["guarded"] == 0
        return
    scope = {}
    for cell in json.loads(path.read_bytes())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class " in source and "class SubmissionPolicy(" not in source:
            if name == ABLATION and "class GuardedDepartureEconomizer(" in source:
                action = "low = np.where(extra, np.minimum(low, self.comfort[0] - 2.0), low)"
                assert source.count(action) == 1
                source = source.replace(action, "pass  # Diagnostic: retain the pre-setback target.")
            exec(compile(source, str(path), "exec"), scope)
    trace = RoomTrace()
    cls = scope[POLICIES[0]] if name == ABLATION else scope[name]
    row = panel.ce.run_case(str(case_path(building, weather)), cls, days*288, trace)
    assert row["steps"] == days*288 and row["guarded"] == 0 and row["person_hours"] > 0
    row.update(identity, occupancy_sha256=trace.occupancy.hexdigest(), days=trace.days, rooms=trace.room_days)
    panel.write_json(dst, row)
    print(weather, name, row["score"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weather", nargs="+", choices=[c[1] for c in CASES])
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()
    selected = [c for c in CASES if not args.weather or c[1] in args.weather]
    panel.ce._setup_kit()
    from smart_buildings.smart_control.utils.scenario_generator import load_scenario_from_parts, generate_scenario_from_config
    for b, w, _ in selected:
        if w == "minneapolis_blend":
            continue
        cfg = load_scenario_from_parts(str(DATA/"expanded_panel/validation/buildings"/(b+".yaml")),
                                       str(DATA/"observed_weather_2023/presets"/(w+".yaml")),
                                       Path(os.path.relpath(OUT/"cases", panel.ce.KIT)).as_posix())
        gin = Path(generate_scenario_from_config(cfg)["gin_config_path"])
        gin.write_text(gin.read_text().replace(chr(92), "/"))
    with ProcessPoolExecutor(5) as pool:
        policies = (ABLATION,) if args.ablation else POLICIES
        futures = [pool.submit(run, (*case, policy)) for case in selected for policy in policies]
        for f in as_completed(futures):
            f.result()
