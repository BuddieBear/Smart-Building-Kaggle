"""Run one read-only diagnostic of the notebook policy on public local data."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
from smart_buildings import evaluate as ev

notebook, scenario, out = map(Path, sys.argv[1:4])
arm = sys.argv[4]
steps = 1440 if arm == "H-020-collect" else int(sys.argv[6]) if len(sys.argv) > 6 else 600
rl_rows = []
if arm.startswith("H-020"):
    from nmindui_offline import BoostSelector
    selector = BoostSelector(arm, sys.argv[5])
source = "".join(json.loads(notebook.read_text(encoding="utf-8"))["cells"][2]["source"])
digest = hashlib.sha256(source.encode()).hexdigest()
assert digest == "43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b"
if arm.startswith("H-020"):
    needle = '        if self.water_slot:'
    assert source.count(needle) == 1
    source = source.replace(needle, """        selected_boost = boost_selector(self, obs, estimate, outside, pressure, hour, day)
        if self.water_slot:""")
    source = source.replace("target = self.HOT_WATER_BOOST if", "target = selected_boost if")
elif arm == "H-024":
    from hot_storage340 import select_water_target

    needle = '            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint"'
    assert source.count(needle) == 1
    source = source.replace(needle, """            observed = (self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", float("nan"))
                        if self.water_col is not None else float("nan"))
            self.hot_storage_charging, target, mode = select_water_target(
                getattr(self, "hot_storage_charging", True), target, pressure, observed)
            storage_rows[-1].update(water_observed_k=observed, water_target_k=target,
                                    water_pressure=pressure, storage_mode=mode)
""" + needle)
elif arm == "H-021":
    needle = "            return low, high, now, True"
    assert source.count(needle) == 1
    source = source.replace(needle, """            if elapsed >= 1.0:
                original_low = low.copy()
                low = np.where(low > self.comfort[0], low - 0.5 * margin, low)
                margin_rows.append(dict(step=self.k, hour=hour, margin=margin.tolist(),
                                        low_before=original_low.tolist(), low_after=low.tolist(),
                                        changed_zones=int(np.count_nonzero(low != original_low))))
            return low, high, now, True""")
elif arm == "H-018":
    needle = "        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())"
    assert source.count(needle) == 1
    source = source.replace(needle, """        extra_off = np.maximum(miss_off - 5.0, 0.0) ** 2 / 5.0
        cost_off = self.COMFORT_W_PER_K * float((miss_off + extra_off).sum())""")
    needle = "        air = conductance.sum(axis=1)"
    assert source.count(needle) == 1
    source = source.replace(needle, """        extra = np.maximum(miss - 5.0, 0.0) ** 2 / 5.0
        if np.any(extra > 0.0) or np.any(extra_off > 0.0):
            dispatch_rows.append(dict(step=self.k, group=group.tolist(),
                miss_off=miss_off.tolist(), extra_off=extra_off.tolist(),
                miss=miss.tolist(), extra=extra.tolist()))
        air = conductance.sum(axis=1)""")
    needle = "self.COMFORT_W_PER_K * miss.sum(axis=1)"
    assert source.count(needle) == 1
    source = source.replace(needle, "self.COMFORT_W_PER_K * (miss + extra).sum(axis=1)")
elif arm == "A":
    pass
elif arm == "H-009":
    needle = "        if wait <= lead:"
    assert source.count(needle) == 1
    source = source.replace(needle, """        if np.any(estimate > comfort_high) and np.all(estimate >= comfort_low):
            cap = 0.25
            if cap < wait <= lead:
                self.stats["cooling_cap_steps"] = self.stats.get("cooling_cap_steps", 0) + 1
            lead = min(lead, cap)
        if wait <= lead:""")
elif arm == "H-010":
    needle = "ELECTRIC_WEIGHT = 1.9"
    assert source.count(needle) == 1
    source = source.replace(needle, "ELECTRIC_WEIGHT = 2.5")
elif arm == "H-011":
    start = source.index("                low = np.where(gone,")
    end = source.index("                self.stats[\"released_zone_steps\"]", start)
    source = source[:start] + source[end:]
elif arm == "H-012":
    needle = "HOT_WATER_BOOST = 350.0"
    assert source.count(needle) == 1
    source = source.replace(needle, "HOT_WATER_BOOST = 340.0")
elif arm == "H-013":
    needle = "RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])"
    assert source.count(needle) == 1
    source = source.replace(needle, "RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0, 0.60])")
elif arm == "H-014":
    needle = "target = self.HOT_WATER_BOOST if self.k < self.boost_until else self.HOT_WATER_ACTIVE"
    assert source.count(needle) == 1
    source = source.replace(needle, """boost_target = self.HOT_WATER_BOOST if pressure > 9.0 else 340.0
                target = boost_target if self.k < self.boost_until else self.HOT_WATER_ACTIVE""")
elif arm == "H-015":
    needle = "            low, high = comfort_low.copy(), comfort_high.copy()"
    assert source.count(needle) == 1
    source = source.replace(needle, needle + """
            if np.isfinite(count) and count > 0.0 and elapsed < 1.0:
                low += 0.10
                self.stats["first_hour_margin_steps"] = self.stats.get("first_hour_margin_steps", 0) + 1""")
elif arm == "H-016":
    needle = "estimate + (comfort_low - estimate) / steps_left"
    assert source.count(needle) == 1
    source = source.replace(needle, "estimate + (comfort_low - estimate) / max(1.0, wait * 12.0 - 6.0)")
elif arm == "H-017":
    needle = "self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))"
    assert source.count(needle) == 1
    source = source.replace(needle, """self.LEAD_MIN_HOURS, 3.5 if np.any(estimate < comfort_low)
                             and np.all(estimate <= comfort_high) else self.LEAD_MAX_HOURS))""")
else:
    raise ValueError(arm)
(out / "policy.py").write_text(source, encoding="utf-8")
scope = {"__name__": "nmindui_original"}
if arm == "H-021":
    margin_rows = []
    scope["margin_rows"] = margin_rows
if arm == "H-018":
    dispatch_rows = []
    scope["dispatch_rows"] = dispatch_rows
if arm == "H-024":
    scope["select_water_target"] = select_water_target
if arm.startswith("H-020"):
    scope["boost_selector"] = selector
exec(compile(source, str(notebook), "exec"), scope)
random.seed(42)
np.random.seed(42)
scenario = Path("smart_buildings/training_scenarios") / scenario
env = ev.load_hybrid_environment(scenario / "config.gin")
env.metrics_path = None
env._occupancy_normalization_constant = 125.0
meta = ev.create_building_meta_data(env, scenario)
policy = ev.initialize_policy(scope["HeatBalanceDispatchPolicy"], meta, env.action_spec())
tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
original_targets = policy._targets
original_step = tracker.step
rows = []
if arm == "H-024":
    scope["storage_rows"] = rows


def trace_targets(obs, estimate, hour, day):
    before = policy.lead_scale
    checked = policy.morning_checked
    result = original_targets(obs, estimate, hour, day)
    departures = np.maximum(policy.comfort[0] - estimate, estimate - policy.comfort[1])
    zone = int(np.argmax(departures))
    rows.append(dict(timestamp=env.current_local_timestamp.isoformat(), hour=hour, day=day,
                     count=float(obs[policy.count_col]) if policy.count_col is not None else None,
                     checked=int(not checked and policy.morning_checked),
                     lead_before=before, lead_after=policy.lead_scale,
                     zone=policy.zones[zone], estimate_k=float(estimate[zone]),
                     comfort_low_k=policy.comfort[0], comfort_high_k=policy.comfort[1],
                     late_k=float(departures[zone]), scheduled=int(result[2]),
                     engaged=int(result[3])))
    return result


def trace_step(action):
    assert len(rows) == len(tracker.rewards) + 1
    flags = np.asarray(action["discrete_action"])
    rows[-1].update(ahu_on=int(np.count_nonzero(flags[:policy.na])), pump_on=int(flags[-1]))
    rows[-1]["boost_step"] = int(bool(policy.water_slot) and policy.heat_clock < 24
                                 and policy.k - 1 < policy.boost_until)
    values = np.asarray(action["continuous_action"])
    if policy.water_slot:
        slot = policy.water_slot[0]
        rows[-1]["boost_340_step"] = int(rows[-1]["boost_step"] and np.isclose(values[slot], policy._encode(
            "supply_water_temperature_setpoint", 340.0, 310.0, 350.0)))
    else:
        rows[-1]["boost_340_step"] = 0
    rows[-1]["recirc_60_ahu_steps"] = sum(
        bool(flags[i]) and np.isclose(values[slot], policy._encode(
            f"{policy.ahus[i]}_recirculation_percentage_command", 0.60, 0.0, 1.0))
        for i, slot in enumerate(policy.recirc_slot[:policy.na])
    )
    return original_step(action)


full_baseline = arm == "A" and steps == 8640
if full_baseline:
    # Long scans use the unwrapped evaluator so the policy's native fallback
    # can emit its action even when _targets was never reached.
    original_decide = policy._decide
    guard_errors = {}

    def observe_guard(obs):
        try:
            return original_decide(obs)
        except Exception as error:
            key = f"{type(error).__name__}: {error}"
            entry = guard_errors.setdefault(key, dict(count=0, first_step=len(tracker.rewards)))
            entry["count"] += 1
            raise

    policy._decide = observe_guard
else:
    policy._targets = trace_targets
    tracker.step = trace_step
result = ev.run_policy(env, tracker, policy, steps)
assert result["num_steps"] == steps
if full_baseline:
    result["guard_errors"] = guard_errors
else:
    assert len(rows) == steps
    assert policy.stats.get("guarded_steps", 0) == 0
if arm.startswith("H-020"):
    assert len(selector.rows) == steps
    (out / "replay.json").write_text(json.dumps([
        dict(record, day=trace["day"], applied_340=trace["boost_340_step"], reward=float(reward))
        for record, trace, reward in zip(selector.rows, rows, tracker.rewards, strict=True)
    ]))
if rows:
    with (out / "startup.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
ev.save_data(tracker, out, arm)
if arm == "H-021":
    (out / "margins.json").write_text(json.dumps(margin_rows))
if arm == "H-018":
    (out / "dispatch.json").write_text(json.dumps(dispatch_rows))
result.update(source_sha256=digest, variant_sha256=hashlib.sha256(source.encode()).hexdigest(),
              arm=arm, controller_diagnostics=policy.experiment_diagnostics(), scenario=str(scenario), seed=42,
              config_sha256=hashlib.sha256((scenario / "config.gin").read_bytes()).hexdigest())
if rows:
    result.update(boost_steps=sum(r["boost_step"] for r in rows),
                  boost_340_steps=sum(r["boost_340_step"] for r in rows),
                  recirc_60_ahu_steps=int(sum(r["recirc_60_ahu_steps"] for r in rows)))
(out / "audit.json").write_text(json.dumps(result, indent=2))
print(result, flush=True)
