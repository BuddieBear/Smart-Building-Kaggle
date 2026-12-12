"""Run one unchanged notebook controller and trace the fairbanks_2 episode."""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from datetime import timezone
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
KIT = PROJECT / "starter-kit"
SCENARIO = Path("smart_buildings/training_scenarios/building_train_2/fairbanks_2")
RECOVERY_NOTEBOOK = PROJECT / "Smart-Building-Kaggle/4. Submission/cd-recoveryfloor-v379520615.ipynb"
RECOVERY_SHA256 = "8c499c93da3dd3bb9a79f1cdde231a008ccff72f1ad25ed31bd5007196da439a"


def notebook_cell(filename, marker):
    notebook = json.loads((PROJECT / filename).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    (source,) = [c for c in cells if marker in c]
    return source


def load_controller(name):
    if name == "recoveryfloor":
        raw = RECOVERY_NOTEBOOK.read_bytes()
        if hashlib.sha256(raw).hexdigest() != RECOVERY_SHA256:
            raise ValueError(f"Unexpected RecoveryFloor notebook version: {RECOVERY_NOTEBOOK}")
        cells = json.loads(raw)["cells"]
        namespace = {}
        # In this pinned version the serving class only inherits the controller.
        # Load its original model definitions and omit Kaggle setup and serving.
        for i in (2, 3, 4, 5):
            exec(compile("".join(cells[i]["source"]), f"RecoveryFloor:cell{i}", "exec"), namespace)
        return namespace["CleanDriftRecoveryFloor"]
    group_nb = "int3405_group_nm_longsetback.ipynb"
    marker = "class HeatBalanceDispatchPolicy:"
    base = notebook_cell("smartbuildingbynmindui.ipynb", marker)
    if base != notebook_cell(group_nb, marker):
        raise ValueError("Notebook baseline cells differ")
    namespace = {}
    exec(compile(base, "nmindui:HeatBalanceDispatchPolicy", "exec"), namespace)
    if name == "baseline":
        return namespace["HeatBalanceDispatchPolicy"]
    group = notebook_cell(group_nb, "class GroupPolicy(")
    exec(compile(group, "LongRatio:GroupPolicy", "exec"), namespace)
    return namespace["GroupPolicy"]


class Trace:
    """Observe existing physics and reward calls, never re-evaluating occupancy."""

    def __init__(self, env, controller):
        self.sim = env.building.simulator
        self.sim_time = None
        self.zones = {}
        self.coil_watts = self.room_watts = 0.0
        self.reward_pair = None
        self.targets = None
        self.is_recovery = type(controller).__name__ == "CleanDriftRecoveryFloor"
        self.outside_min_k = None
        for vav in self.sim.hvac.vavs.values():
            self.observe_coil(vav)

        occupancy = self.sim._occupancy
        get_occupancy = occupancy.average_zone_occupancy

        def observe_occupancy(zone_id, start_time, end_time):
            people = get_occupancy(zone_id, start_time, end_time)
            if start_time == self.sim_time:
                self.zones[zone_id] = people
            return people

        occupancy.average_zone_occupancy = observe_occupancy
        get_reward = env.get_reward_info_and_response

        def observe_reward():
            self.reward_pair = get_reward()
            return self.reward_pair

        env.get_reward_info_and_response = observe_reward
        get_targets = controller._targets

        def observe_targets(*args):
            self.targets = get_targets(*args)
            if self.is_recovery:
                obs = args[0]
                self.outside_min_k = min(
                    (controller._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                     for c in controller.outside_col if c is not None), default=None)
            return self.targets

        controller._targets = observe_targets

    def observe_coil(self, vav):
        compute = vav.compute_reheat_energy_rate

        def observe(supply_air_temp, input_water_temp):
            watts = compute(supply_air_temp, input_water_temp)
            self.coil_watts += watts
            # The simulator assigns the coil's heat to its rooms only with airflow.
            if vav.damper_setting > 0 and vav.max_air_flow_rate > 0:
                self.room_watts += watts
            return watts

        vav.compute_reheat_energy_rate = observe

    def begin_step(self):
        self.sim_time = self.sim.current_timestamp
        self.zones.clear()
        self.coil_watts = self.room_watts = 0.0
        self.reward_pair = None
        self.targets = None
        self.outside_min_k = None


def reward_time(proto, clock):
    # The kit serializes the scenario's naive clock as epoch seconds. Retain
    # the native wall clock if naive, and the actual offset if timezone aware.
    stamp = proto.ToDatetime(tzinfo=timezone.utc)
    if clock.tzinfo is None:
        return stamp.replace(tzinfo=None).isoformat()
    return stamp.astimezone(clock.tzinfo).isoformat()


def row_for_step(step, trace, policy, action, reward):
    start = trace.sim_time
    end = trace.sim.current_timestamp
    seconds = (end - start).total_seconds()
    if seconds != 300 or trace.reward_pair is None or not trace.zones:
        raise ValueError(f"Incomplete five-minute trace at {start}")
    info, response = trace.reward_pair
    gas_w = sum(b.natural_gas_heating_energy_rate for b in info.boiler_reward_infos.values())
    electric_w = sum(a.blower_electrical_energy_rate + a.air_conditioning_electrical_energy_rate
                     for a in info.air_handler_reward_infos.values())
    electric_w += sum(b.pump_electrical_energy_rate for b in info.boiler_reward_infos.values())
    if not info.boiler_reward_infos or info.heat_pump_reward_infos:
        raise ValueError("Expected gas boiler in fairbanks_2")
    watts_to_kwh = seconds / 3_600_000
    zones = info.zone_reward_infos.values()
    degree_hours = 0.0
    person_hours = 0.0
    for zone in zones:
        hours = zone.average_occupancy * seconds / 3600
        miss = max(0.0, zone.heating_setpoint_temperature - zone.zone_air_temperature,
                   zone.zone_air_temperature - zone.cooling_setpoint_temperature)
        degree_hours += hours * miss
        person_hours += hours
    temps = [z.zone_air_temperature for z in zones]
    scheduled, engaged = trace.targets[2:] if trace.targets is not None else (None, None)
    discrete = action["discrete_action"]
    row = dict(
        step=step, interval_start=start.isoformat(), interval_end=end.isoformat(),
        reward_interval_start=reward_time(info.start_timestamp, start),
        reward_interval_end=reward_time(info.end_timestamp, start),
        physical_occupancy=sum(trace.zones.values()), occupancy=response.total_occupancy,
        ahu_on_count=int(sum(discrete[:policy.na])), pump_on=int(discrete[-1]),
        scheduled_comfort=None if scheduled is None else int(scheduled),
        preconditioning=None if scheduled is None else int(engaged and not scheduled),
        coil_reheat_w=trace.coil_watts, zone_reheat_w=trace.room_watts,
        zone_reheat_kwh=trace.room_watts * watts_to_kwh, boiler_gas_w=gas_w,
        boiler_gas_kwh=gas_w * watts_to_kwh, electricity_kwh=electric_w * watts_to_kwh,
        electricity_cost=response.electricity_energy_cost, gas_cost=response.natural_gas_energy_cost,
        carbon_emitted=response.carbon_emitted, normalized_comfort_regret=response.normalized_productivity_regret,
        normalized_energy_cost=response.normalized_energy_cost,
        normalized_carbon_emission=response.normalized_carbon_emission, person_degree_hours=degree_hours,
        occupied_person_hours=person_hours, temp_min_k=min(temps), temp_mean_k=sum(temps) / len(temps),
        reward=float(reward), lead_scale=policy.lead_scale, long_ratio=getattr(policy, "long_ratio", None),
    )
    if trace.is_recovery:
        row.update(
            restored_ahu_steps=policy.stats.get("restored_ahu_steps", 0),
            frozen_recovery=int(getattr(policy, "frozen_recovery", None) is not None),
            outside_min_k=trace.outside_min_k,
            ahu_on_bits="".join(str(int(v)) for v in discrete[:policy.na]),
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=["baseline", "longratio", "recoveryfloor"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=8640, choices=range(1, 8641), metavar="1..8640")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(KIT)
    sys.path.insert(0, str(KIT))
    from smart_buildings import evaluate

    random.seed(42)
    np.random.seed(42)
    env = evaluate.load_hybrid_environment(SCENARIO / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    spec = env.action_spec()
    policy = load_controller(args.policy)(evaluate.create_building_meta_data(env, SCENARIO), spec)
    obs, _ = env.reset()
    trace = Trace(env, policy)
    total = 0.0
    partial = output.with_suffix(output.suffix + ".partial")
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = None
        for step in range(1, args.steps + 1):
            trace.begin_step()
            action = evaluate.validate_action(policy.get_action(obs), spec)
            obs, reward, terminated, truncated, _ = env.step(action)
            row = row_for_step(step, trace, policy, action, reward)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            total += reward
            if step % 288 == 0:
                stream.flush()
                print(args.policy, step, row["interval_end"], flush=True)
            if (terminated or truncated) and step < args.steps:
                raise RuntimeError(f"Episode stopped at step {step}")
    partial.replace(output)
    print(f"{args.policy}: {args.steps} steps, score={-total / args.steps:.12f}", flush=True)


if __name__ == "__main__":
    main()
