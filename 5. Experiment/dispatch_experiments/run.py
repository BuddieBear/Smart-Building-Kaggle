"""Matched short rollouts against the long-setback notebook. Run with the starter-kit venv."""
import argparse
import json
import os
import random
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent
ROOT = RESULTS.parent
KIT = ROOT / "starter-kit-main" / "starter-kit-main"
os.chdir(KIT)
sys.path.insert(0, str(KIT))
import numpy as np
from smart_buildings import evaluate

cells = json.loads((ROOT / "heat-balance-dispatch-with-long-setback-memory.ipynb").read_text(encoding="utf8"))["cells"]
for cell in cells:
    source = "".join(cell["source"])
    if cell["cell_type"] == "code" and ("class HeatBalanceDispatchPolicy:" in source or "class GroupPolicy(" in source):
        exec(source)


class NarrowMargin(GroupPolicy):
    """Halve the adaptive comfort buffer inside the true band."""
    BASE_MARGIN = 0.03
    MAX_MARGIN = 0.25
    MARGIN_SIGMA = 1.25


class LaterRamp(GroupPolicy):
    """Use the full remaining recovery time instead of finishing 15 minutes early."""
    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if engaged and not now:
            steps = self._hours_to_start(hour, day) * 12
            fraction = max(1, steps - 3) / max(1, steps)
            low = np.where(estimate < low, estimate + fraction * (low - estimate), low)
            high = np.where(estimate > high, estimate + fraction * (high - estimate), high)
        return low, high, now, engaged


class NarrowAfterOpening(GroupPolicy):
    """Keep the baseline recovery margin until one hour after scheduled opening."""
    cold_reduction = 0.5
    warm_reduction = 0.5

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged and (hour - self.day_start) % 24 >= 1:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                             self.BASE_MARGIN, self.MAX_MARGIN)
            low = np.where(low > self.comfort[0], low - margin * self.cold_reduction, low)
            high = np.where(high < self.comfort[1], high + margin * self.warm_reduction, high)
        return low, high, now, engaged


class NarrowColdSide(NarrowAfterOpening):
    warm_reduction = 0.0


class QuarterColdReduction(NarrowColdSide):
    """Keep 75 percent of the original daytime heating margin."""
    cold_reduction = 0.25


class NarrowWarmSide(NarrowAfterOpening):
    cold_reduction = 0.0


class EarlierRecovery(GroupPolicy):
    """Allow twice the starting lead per degree of recovery, within the existing caps."""
    LEAD_HOURS_PER_K = 0.22


class CoolerWater(GroupPolicy):
    """Lower the normal hot-water target by 6 K, retaining the high-demand boost."""
    HOT_WATER_ACTIVE = 326.0


class NarrowDayCoolerWater(NarrowAfterOpening):
    HOT_WATER_ACTIVE = CoolerWater.HOT_WATER_ACTIVE


class HeatingEconomy(NarrowColdSide):
    """Relax only the daytime heating margin and use the lower active water target."""
    HOT_WATER_ACTIVE = CoolerWater.HOT_WATER_ACTIVE


def run(scenario, policy_class, steps, trace=None):
    random.seed(42)
    np.random.seed(42)
    directory = Path("smart_buildings/training_scenarios") / scenario
    env = evaluate.load_hybrid_environment(directory / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    policy = policy_class(evaluate.create_building_meta_data(env, directory), env.action_spec())
    obs, _ = env.reset()
    if trace is not None:
        trace.initialize(env, policy, steps)
    total = 0.0
    openings = []
    components = dict.fromkeys(("electricity_energy_cost", "natural_gas_energy_cost",
                                "normalized_productivity_regret"), 0.0)
    actual_response = env.get_reward_info_and_response
    last_response = None
    last_info = None
    person_hours = outside_hours = degree_hours = 0.0

    def observe_response():
        nonlocal last_response, last_info
        result = actual_response()
        last_info, last_response = result
        return result

    env.get_reward_info_and_response = observe_response
    previous = None
    for index in range(steps):
        now = obs[policy.now_col] > 0.5
        if previous is not None and now and not previous:
            temp = policy._zone_temperatures(obs)
            low, high = policy.comfort
            openings.append(float(max(0, np.max(low-temp), np.max(temp-high))))
        previous = now
        action = evaluate.validate_action(policy.get_action(obs), env.action_spec())
        last_response = None
        obs, reward, terminated, truncated, _ = env.step(action)
        if last_response is not None:
            if trace is not None:
                trace.record(index, env, last_info)
            for zone in last_info.zone_reward_infos.values():
                hours = zone.average_occupancy * policy.STEP_SECONDS / 3600
                miss = max(0.0, zone.heating_setpoint_temperature - zone.zone_air_temperature,
                           zone.zone_air_temperature - zone.cooling_setpoint_temperature)
                person_hours += hours
                outside_hours += hours if miss > 0 else 0
                degree_hours += hours * miss
            for field in components:
                components[field] += getattr(last_response, field)
        total += float(reward)
        if terminated or truncated:
            break
    return dict(scenario=scenario, policy=policy_class.__name__, steps=index+1, reward=total,
                opening_worst_zone_K=openings, guarded=policy.stats.get("guarded_steps", 0),
                components=components if last_response is not None else None,
                finished=bool(terminated or truncated), person_hours=person_hours,
                outside_person_hours=outside_hours, person_degree_hours=degree_hours)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenarios", nargs="+")
    parser.add_argument("--steps", type=int, default=576)
    parser.add_argument("--output", required=True)
    variants = {v.__name__: v for v in (
        GroupPolicy, LaterRamp, NarrowMargin, NarrowAfterOpening, EarlierRecovery,
        CoolerWater, NarrowDayCoolerWater, NarrowColdSide, NarrowWarmSide, HeatingEconomy,
        QuarterColdReduction)}
    parser.add_argument("--policies", nargs="+", choices=variants, default=list(variants)[:3])
    args = parser.parse_args()
    rows = []
    output = RESULTS / args.output
    for scenario in args.scenarios:
        for variant in (variants[name] for name in args.policies):
            row = run(scenario, variant, args.steps)
            rows.append(row)
            output.write_text(json.dumps(rows, indent=2), encoding="utf8")
            print(row, flush=True)
