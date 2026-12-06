"""Paired rollouts and evaluator-only traces for zone recovery experiments."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Our Solutions/Heat-balance dispatch with fan-pressure reset.ipynb"
OUT = ROOT / "dispatch_experiments/fairbanks_recovery_results"


class Trace:
    def initialize(self, env, policy, steps):
        import numpy as np
        sim = env.building.simulator
        hvac = sim.hvac
        self.rooms = []
        self.ahus = []
        self.area = []
        self.coil = np.zeros(policy.nz)
        for i, vav_id in enumerate(policy.zones):
            rooms = hvac.get_zones_for_vav(vav_id)
            assert len(rooms) == 1
            room = rooms[0]
            self.rooms.append(room)
            self.ahus.append(policy.ahus[policy.zone_ahu[i]])
            self.area.append(len(sim.building.room_dict[room]) * (sim.building.cv_size_cm / 100)**2)
            vav = hvac.vavs[vav_id]
            def measure(*args, original=vav.compute_reheat_energy_rate, slot=i, **kwargs):
                value = original(*args, **kwargs)
                self.coil[slot] = value
                return value
            vav.compute_reheat_energy_rate = measure
        assert len(set(self.rooms)) == policy.nz
        self.data = {k: np.zeros((steps, policy.nz), dtype=np.float32)
                     for k in ("occupancy", "cold_K", "hot_K", "coil_W")}
        self.times = []
        self.open_hour = policy.day_start

    def record(self, i, env, info):
        # Generated episodes may use a naive wall clock that advances through a
        # civil DST gap. Keep the same clock hour as the simulator's schedule.
        stamp = env.current_simulation_timestamp
        self.times.append(str(stamp if stamp.tz is None else stamp.tz_convert(env.time_zone)))
        for j, room in enumerate(self.rooms):
            z = info.zone_reward_infos[room]
            self.data["occupancy"][i, j] = z.average_occupancy
            self.data["cold_K"][i, j] = max(0, z.heating_setpoint_temperature - z.zone_air_temperature)
            self.data["hot_K"][i, j] = max(0, z.zone_air_temperature - z.cooling_setpoint_temperature)
        self.data["coil_W"][i] = self.coil
        self.coil.fill(0)

    def save(self, path):
        import numpy as np
        np.savez_compressed(path, rooms=self.rooms, ahus=self.ahus, area=self.area, times=self.times,
                            open_hour=self.open_hour, **self.data)


def evaluate_case(job):
    from run import run
    case, method, steps, traced = job
    scope = {}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(s in src for s in (
                "class HeatBalanceDispatchPolicy:", "class GroupPolicy(", "class FlowPreservingReset(")):
            exec(src, scope)
    if method != "baseline":
        exec(Path(__file__).with_name("zone_heating_rate.py").read_text(), scope)
    policy = scope["FlowPreservingReset" if method == "baseline" else method]
    trace = Trace() if traced else None
    directory = ROOT / "dispatch_experiments/research_results" / case if case.startswith("generated/") else case
    row = run(str(directory), policy, steps, trace=trace)
    assert row["guarded"] == 0 and row["steps"] == steps and row["components"] is not None
    row.update(scenario=case, method=method)
    dest = OUT / case / str(steps)
    dest.mkdir(parents=True, exist_ok=True)
    if trace:
        trace.save(dest / (method + ".npz"))
    (dest / (method + ".json")).write_text(json.dumps(row, indent=2))
    print(case, method, row["reward"], row["person_degree_hours"], flush=True)


def generate_validation_case():
    from run import RESULTS
    from smart_buildings.smart_control.utils.scenario_generator import generate_scenario_from_config, load_scenario_from_parts
    base = RESULTS / "research_results/generated"
    case = "seed_27182/fairbanks_6"
    gin = base / case / "config.gin"
    if not gin.exists():
        config = load_scenario_from_parts("smart_buildings/buildings/building_train_1.yaml",
                                          "smart_buildings/weather/fairbanks_6.yaml", os.path.relpath(base))
        config.name, config.seed = case, 27182
        config.floor_plan.width, config.floor_plan.height = 218, 164
        config.floor_plan.building_shape = "rectangle"
        generate_scenario_from_config(config)
        gin.write_text(gin.read_text().replace("\\", "/"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--methods", nargs="+", default=["baseline"])
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--generate-validation", action="store_true")
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    if args.generate_validation:
        generate_validation_case()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate_case, [(c, m, args.steps, args.trace) for m in args.methods for c in args.cases]))
