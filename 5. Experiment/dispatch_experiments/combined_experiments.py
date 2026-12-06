"""Combine and benchmark five candidate lines on top of ClosingDispatch / FlowPreservingReset:

1. AirflowArrival       : Airflow-weighted return-air scoring + long-setback arrival feedback
2. ClosingComfortBand   : Relax to [comfort[0], comfort[1]] in final 5 min instead of coasting off
3. SatWaterTwoSided     : Two-sided daytime margin economy + saturation-gated water reset
4. PhysicsBoilerFineEcon: Physical coil-demand boiler reset + 8-point economizer grid
5. ZoneRecoveryClosing  : Per-zone warming-rate recovery (LongClosureRate) + ClosingDispatch
6. AllCombined          : All five lines unified cleanly (saturation gate floors boiler target)

Includes a random episode generator using the simulator's floor & scenario generators.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
KAGGLE_ROOT = EXP_DIR.parents[1]
KIT = KAGGLE_ROOT / "2. Simulator kit" / "starter-kit-main"
SUBMISSION_NB = KAGGLE_ROOT / "3. Our Solutions" / "Fan reset - Kaggle submission.ipynb"
RANDOM_DIR = EXP_DIR / "random_scenarios"
OUTPUT = EXP_DIR / "combined_results"

# Stratified 1/3 slice of the 30-scenario training_set.yaml (all 6 buildings, 2 per weather station)
TRAINING_ONE_THIRD = [
    "building_train_1/atlanta_2",
    "building_train_1/fairbanks_1",
    "building_train_2/denver_8",
    "building_train_2/singapore_1",
    "building_train_4/denver_2",
    "building_train_4/phoenix_8",
    "building_train_5/phoenix_1",
    "building_train_7/fairbanks_7",
    "building_train_8/atlanta_1",
    "building_train_8/singapore_7",
]


def _setup_kit():
    os.chdir(KIT)
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))


def generate_random_episodes(master_seed: int = 20261205, count: int = 5):
    """Generate `count` random OOD buildings (one per climate station) under RANDOM_DIR."""
    _setup_kit()
    import yaml
    from smart_buildings.run_floor_generator import build_config
    from smart_buildings.smart_control.utils.materials import draw_materials
    from smart_buildings.smart_control.utils.scenario_generator import (
        check_zone_floor_areas,
        list_recorded_weather_presets,
        load_scenario_from_parts,
        generate_scenario_from_config,
        scenario_config_from_dict,
    )

    rng = random.Random(master_seed)
    stations = ["fairbanks", "denver", "atlanta", "phoenix", "singapore"]
    presets = list_recorded_weather_presets()
    by_station = {st: [p for p in presets if p.startswith(f"{st}_")] for st in stations}

    # Draw candidate seeds >= 800 and filter sliver-zone builds cleanly
    valid_configs = []
    candidate_seeds = []
    probe = rng.randint(800, 9999)
    while len(valid_configs) < count:
        while probe in candidate_seeds:
            probe = rng.randint(800, 9999)
        candidate_seeds.append(probe)
        cfg = build_config(probe, f"building_rand_{probe:04d}", "composite", materials=None)
        try:
            check_zone_floor_areas(scenario_config_from_dict(cfg))
            valid_configs.append((probe, cfg))
        except ValueError:
            probe += 1

    kept_seeds = [s for s, _ in valid_configs]
    digest = hashlib.sha256(repr(kept_seeds).encode()).digest()
    materials = draw_materials(random.Random(int.from_bytes(digest[:8], "big")), len(kept_seeds))

    buildings_dir = RANDOM_DIR / "_buildings"
    buildings_dir.mkdir(parents=True, exist_ok=True)
    weather_dir = KIT / "smart_buildings" / "weather"
    rel_out = Path(os.path.relpath(RANDOM_DIR, KIT)).as_posix()

    manifest = []
    for (seed, cfg), mats, station in zip(valid_configs, materials, stations):
        cfg["materials"] = mats
        b_yaml = buildings_dir / f"{cfg['name']}.yaml"
        b_yaml.write_text(yaml.dump(cfg, default_flow_style=False, sort_keys=False), encoding="utf-8")
        weather = rng.choice(by_station[station])
        w_yaml = weather_dir / f"{weather}.yaml"
        sc_cfg = load_scenario_from_parts(str(b_yaml), str(w_yaml), output_base_dir=rel_out)
        result = generate_scenario_from_config(sc_cfg)
        # Ensure forward slashes in config.gin so gin does not treat \5, \b, \f as escapes on Windows
        gin_path = Path(result["output_dir"]) / "config.gin"
        gin_text = gin_path.read_text(encoding="utf-8").replace("\\", "/")
        gin_path.write_text(gin_text, encoding="utf-8")
        case = f"random/{cfg['name']}/{weather}"
        manifest.append({"case": case, "seed": seed, "station": station, "weather": weather})
        print(f"Generated random episode: {case}", flush=True)

    (RANDOM_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return [m["case"] for m in manifest]


def _load_base_classes():
    """Load HeatBalanceDispatchPolicy -> GroupPolicy -> ClosingDispatch from the submission notebook."""
    scope = {}
    for cell in json.loads(SUBMISSION_NB.read_text(encoding="utf-8"))["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and any(s in src for s in (
            "class HeatBalanceDispatchPolicy:", "class GroupPolicy(", "class ClosingDispatch("
        )):
            exec(src, scope)
    return scope


# Reward-consistent hourly gas/electricity ratio from CtrlW (mean 0.481)
GAS_RATIO_HOURLY = (
    0.50873, 0.50936, 0.50923, 0.50930, 0.50903, 0.50873, 0.48264, 0.47642,
    0.46955, 0.46689, 0.46607, 0.46554, 0.44603, 0.44493, 0.44404, 0.44327,
    0.44670, 0.45334, 0.45805, 0.50211, 0.50323, 0.50483, 0.50627, 0.50747,
)


def _solve_ahu_grid(policy, group, temp, low, high, load, mass, outside, water, max_flow,
                    p, s, r, mixed):
    """Evaluate closed-form VAV damper/coil/chiller/comfort objective on a (p, s, r, mixed) grid."""
    gain = policy.gain[group]
    tie = policy.coupling[group]
    pull = load + tie * mass
    need_low = (low - temp) / gain + tie * low - pull
    need_high = (high - temp) / gain + tie * high - pull

    supply = np.minimum(s, mixed)[:, None]
    full = policy.AIR_WK * max_flow[None, :] * np.sqrt(p / policy.DESIGN_PRESSURE)[:, None]
    least = policy.DAMPER_FLOOR * full
    hot = min(policy.DISCHARGE_LIMIT, water)
    lo, hi = low[None, :], high[None, :]
    nl, nh = need_low[None, :], need_high[None, :]

    heat = least * (supply - lo) < nl
    span = np.maximum(hot - lo, 0.5)
    water_cap = policy.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
    useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
    g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
    warm_air = supply > lo + 0.5
    g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
    g_heat = np.where(warm_air, g_warm, g_heat)
    coil = np.clip(nl + g_heat * (lo - supply), 0.0,
                   np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))

    cool = least * (supply - hi) > nh
    g_cool = np.where(supply < hi - 0.3, np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
                      np.where(supply < temp[None, :], full, least))
    conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
    coil = np.where(heat, coil, 0.0)
    after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
        1.0 + gain[None, :] * (conductance + tie[None, :]))
    miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
    air = conductance.sum(axis=1)
    fan = air / policy.AIR_WK * np.maximum(p, policy.PRESSURE_FLOOR) / policy.FAN_EFFICIENCY * (2.0 - r)
    chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / policy.COOLING_COP
    elec_w = getattr(policy, "_hour_elec_weight", policy.ELECTRIC_WEIGHT)
    gas_w = getattr(policy, "_hour_gas_weight", 1.0)
    if getattr(policy, "QUAD_COMFORT", False):
        pen = (miss + 2.0 * miss * miss).sum(axis=1)
    else:
        pen = miss.sum(axis=1)
    cost = (elec_w * (fan + chiller) + gas_w * coil.sum(axis=1)
            + policy.COMFORT_W_PER_K * pen)
    return full, supply, conductance, coil, miss, cost


def build_policies():
    """Construct all individual combination variants and the unified AllCombined class."""
    scope = _load_base_classes()
    HeatingEconomy = scope["HeatingEconomy"]
    FlowPreservingReset = scope["FlowPreservingReset"]
    ClosingDispatch = scope["ClosingDispatch"]

    # ------------------------------------------------------------------
    # Line 1: Airflow-Weighted Return Air + Arrival Feedback
    # ------------------------------------------------------------------
    class AirflowArrivalMixin:
        """Score AHU candidates using candidate airflow-weighted return air + arrival-feedback lead."""

        def reset(self):
            super().reset()
            self._arrival_offset = 0.0
            self._long_morning_open = None
            self._was_now_arrival = False

        def _targets(self, obs, estimate, hour, day):
            now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
            count = float(obs[self.count_col]) if self.count_col is not None else 1.0
            if now and not self._was_now_arrival and getattr(self, "_long", False):
                self._long_morning_open = {"arrival": None, "done": False, "steps": 0}
            if not now:
                self._long_morning_open = None
            self._was_now_arrival = now

            m = self._long_morning_open
            if m is not None and not m["done"]:
                m["steps"] += 1
                if m["arrival"] is None and np.isfinite(count) and count > 0.0:
                    m["arrival"] = m["steps"]
                ready = float(np.quantile(estimate, 0.25)) >= self.comfort[0] - 0.25
                if m["arrival"] is not None and (ready or m["steps"] >= m["arrival"] + 12):
                    # Positive error => arrived before building was ready => start earlier next time
                    err_steps = float(np.clip(m["steps"] - m["arrival"], -12, 12))
                    self._arrival_offset = float(np.clip(self._arrival_offset + 0.5 * err_steps / 12.0, -0.5, 0.5))
                    m["done"] = True
                elif m["steps"] > 48:
                    m["done"] = True

            if not now and getattr(self, "_long", False):
                saved_base = self.LEAD_BASE_HOURS
                self.LEAD_BASE_HOURS = max(0.0, saved_base + self._arrival_offset)
                try:
                    return super()._targets(obs, estimate, hour, day)
                finally:
                    self.LEAD_BASE_HOURS = saved_base
            return super()._targets(obs, estimate, hour, day)

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
            pen_off = float(np.sum(miss_off + 2.0 * miss_off * miss_off)) if getattr(self, "QUAD_COMFORT", False) else float(miss_off.sum())
            cost_off = self.COMFORT_W_PER_K * pen_off
            off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
                   "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
                   "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
            if cost_off <= 0.0 or not engaged:
                return off

            weights = self.last_flow[group]
            back0 = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
            p, s, r = self.grid_p, self.grid_s, self.grid_r
            mixed0 = r * back0 + (1.0 - r) * outside
            keep = self.previous_setpoint < mixed0
            p, s, r, mixed0 = p[keep], s[keep], r[keep], mixed0[keep]

            # Pass 1: initial candidate flows on previous-step return air
            _, _, cond1, _, _, _ = _solve_ahu_grid(
                self, group, temp, low, high, load, mass, outside, water, max_flow, p, s, r, mixed0
            )
            # Pass 2: recompute each candidate's own airflow-weighted return air & re-score
            air1 = cond1.sum(axis=1)
            back_c = np.divide(cond1 @ temp, air1, out=np.full_like(air1, back0), where=air1 > 1e-9)
            mixed = r * back_c + (1.0 - r) * outside
            full, supply, conductance, coil, miss, cost = _solve_ahu_grid(
                self, group, temp, low, high, load, mass, outside, water, max_flow, p, s, r, mixed
            )

            best = int(np.argmin(cost))
            if cost_off <= cost[best]:
                return off
            plan = {"run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                    "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                    "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                    "coil": coil[best], "miss": float(miss[best].sum())}
            # Apply FlowPreservingReset pressure reduction
            old = plan["pressure"]
            if old > self.PRESSURE_FLOOR:
                new = max(self.PRESSURE_FLOOR, old * float(np.max(plan["damper"])) ** 2)
                if old - new > 1.0:
                    plan["damper"] = np.minimum(1.0, plan["damper"] * np.sqrt(old / new))
                    plan["pressure"] = new
            return plan

    # ------------------------------------------------------------------
    # Line 2: ClosingComfortBand (replaces hard engaged=False closing coast)
    # ------------------------------------------------------------------
    class ClosingComfortBand(FlowPreservingReset):
        """Relax adaptive margins to [comfort[0], comfort[1]] during the final 5 minutes."""

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            minutes_left = (self.day_end - hour) % 24 * 60
            if now and engaged and 0 < minutes_left <= 5.01:
                low = np.minimum(low, self.comfort[0])
                high = np.maximum(high, self.comfort[1])
            return low, high, now, engaged

    # ------------------------------------------------------------------
    # Line 3: Saturation-Gated Water Reset + Two-Sided Margin Economy
    # ------------------------------------------------------------------
    class SatWaterTwoSidedMixin:
        """Two-sided daytime comfort margin + water reset gated by air-side saturation."""
        cold_reduction = 0.5
        warm_reduction = 0.5

        def reset(self):
            super().reset()
            self.water_target = self.HOT_WATER_ACTIVE
            self._sat_mean_shortfall = 0.0

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self._sat_mean_shortfall = float(np.mean(np.maximum(low - estimate, 0.0)))
            return low, high, now, engaged

        def _decide(self, obs):
            action = super()._decide(obs)
            if not self.water_slot or len(self.pressure_slot) <= self.na:
                return action
            cont = action["continuous_action"]
            max_damper = float(np.max(0.5 * (cont[self.damper_slot] + 1.0))) if len(self.damper_slot) else 0.0
            pressure = cont[self.pressure_slot[-1]]
            high_p = self._encode("differential_pressure_setpoint", 8.0, 0.0, 20.0)
            low_p = self._encode("differential_pressure_setpoint", 3.0, 0.0, 20.0)
            self._sat_active = (max_damper >= 0.85) or (self._sat_mean_shortfall >= 0.25)

            if self.heat_clock >= 24:
                self.water_target = self.HOT_WATER_IDLE
            elif pressure > high_p or (self._sat_active and self._sat_mean_shortfall >= 0.50):
                self.water_target = min(self.HOT_WATER_BOOST, self.water_target + 2.0)
            elif self._sat_active:
                # Hold at least active water temperature when air side is saturated
                self.water_target = max(self.water_target, self.HOT_WATER_ACTIVE)
            elif pressure < low_p and self.k % 3 == 0:
                self.water_target = max(self.HOT_WATER_IDLE, self.water_target - 1.0)

            cont[self.water_slot[0]] = self._encode(
                "supply_water_temperature_setpoint", self.water_target, 310.0, 350.0
            )
            return action

    # ------------------------------------------------------------------
    # Line 4: Physics-Based Boiler Reset & Finer Economizer Grid
    # ------------------------------------------------------------------
    class PhysicsBoilerFineEconMixin:
        """8-point economizer grid + analytic coil-demand boiler temperature reset."""
        RECIRCULATIONS = np.array([0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.0])

        def reset(self):
            super().reset()
            self._phys_water_target = self.HOT_WATER_ACTIVE

        def _decide(self, obs):
            action = super()._decide(obs)
            if not self.water_slot or not self.applied:
                return action
            if self.heat_clock >= 24:
                self._phys_water_target = self.HOT_WATER_IDLE
            else:
                conductance, supply, heat = self.applied[-1][:3]
                active = (heat > 1.0) & (conductance > 0.0)
                if np.any(active):
                    # Exact water temp needed for peak coil at 8 bar pump target (preserving 20 bar headroom)
                    rise = np.maximum(heat[active] / conductance[active],
                                      heat[active] / (self.COIL_WK * math.sqrt(8.0)))
                    req = float(np.clip(np.max(supply[active] + rise) + 2.0, 310.0, 350.0))
                    self._phys_water_target = 0.25 * req + 0.75 * self._phys_water_target
                else:
                    self._phys_water_target = max(self.HOT_WATER_IDLE, self._phys_water_target - 0.5)
            action["continuous_action"][self.water_slot[0]] = self._encode(
                "supply_water_temperature_setpoint", self._phys_water_target, 310.0, 350.0
            )
            return action

    # ------------------------------------------------------------------
    # Line 5: Per-Zone Recovery Rate (LongClosureRate)
    # ------------------------------------------------------------------
    class ZoneRecoveryMixin:
        """Per-zone warming-rate tracking and upper-quartile recovery scheduling after long setbacks."""

        def reset(self):
            super().reset()
            self.warming_rate = np.full(self.nz, 1.0 / self.LEAD_HOURS_PER_K)
            self.warming_samples = np.zeros(self.nz, dtype=int)

        def _observe(self, reading):
            if self.seen is not None and len(self.applied) >= 2:
                _, _, heat, occupied_mode, _ = self.applied[-2]
                if not occupied_mode:
                    active = (heat > 100.0) & (self.seen < self.comfort[0])
                    observed = np.clip(12.0 * (reading - self.seen), 0.25, 18.0)
                    self.warming_rate[active] += 0.2 * (observed[active] - self.warming_rate[active])
                    self.warming_samples[active] += 1
            super()._observe(reading)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            wait = self._hours_to_start(hour, day)
            if now or not getattr(self, "_long", False) or wait > self.LONG_LEAD_MAX_HOURS:
                return low, high, now, engaged
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise,
                             self.BASE_MARGIN, self.MAX_MARGIN)
            gap = np.maximum(self.comfort[0] + margin - estimate, 0.0)
            cool_gap = np.maximum(estimate - self.comfort[1] + margin, 0.0)
            if not np.any(gap) or cool_gap.max() > gap.max():
                return low, high, now, engaged
            scale = np.clip(self.lead_scale * self.long_ratio, 0.5, 4.0)
            group_lead = np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * gap.max()) * scale,
                                 self.LEAD_MIN_HOURS, self.LONG_LEAD_MAX_HOURS)
            recovery_time = gap / self.warming_rate
            reference = np.quantile(recovery_time[gap > 0], 0.75)
            shift = np.clip(recovery_time - reference, -0.75, 0.75)
            lead = np.clip(group_lead + shift, self.LEAD_MIN_HOURS, self.LONG_LEAD_MAX_HOURS)
            start = (gap > 0) & (wait <= lead)
            target = estimate + gap / max(1.0, wait * 12.0 - 3.0)
            low = np.where(gap > 0, np.where(start, target, self.comfort[0] - self.SETBACK_COLD), low)
            if start.any() and not engaged:
                self.morning_checked = False
            return low, high, now, bool(engaged or start.any())

    # ------------------------------------------------------------------
    # Concrete Policy Classes
    # ------------------------------------------------------------------
    class AirflowArrival(AirflowArrivalMixin, ClosingDispatch):
        pass

    class SatWaterTwoSided(SatWaterTwoSidedMixin, ClosingDispatch):
        pass

    class PhysicsBoilerFineEcon(PhysicsBoilerFineEconMixin, ClosingDispatch):
        pass

    class ZoneRecoveryClosing(ZoneRecoveryMixin, ClosingDispatch):
        pass

    class SatPhysicsWaterMixin(SatWaterTwoSidedMixin, PhysicsBoilerFineEconMixin):
        """Combine two-sided economy, 8-point economizer, physics boiler target, and saturation floor."""

        def _decide(self, obs):
            action = super()._decide(obs)
            if not self.water_slot or len(self.pressure_slot) <= self.na:
                return action
            target = self._phys_water_target if self.heat_clock < 24 else self.HOT_WATER_IDLE
            if self.heat_clock < 24 and getattr(self, "_sat_active", False):
                target = max(target, self.water_target, self.HOT_WATER_ACTIVE)
            action["continuous_action"][self.water_slot[0]] = self._encode(
                "supply_water_temperature_setpoint", target, 310.0, 350.0
            )
            return action

    class AirflowSatWater(AirflowArrivalMixin, SatWaterTwoSidedMixin, ClosingDispatch):
        pass

    class AirflowPhysicsBoiler(AirflowArrivalMixin, PhysicsBoilerFineEconMixin, ClosingDispatch):
        pass

    class SatWaterPhysicsBoiler(SatPhysicsWaterMixin, ClosingDispatch):
        pass

    class TripleCombined(AirflowArrivalMixin, SatPhysicsWaterMixin, ClosingDispatch):
        pass

    class TripleCombinedV2(AirflowArrivalMixin, SatPhysicsWaterMixin, ClosingDispatch):
        """Improved TripleCombined:
        1. Heating-only saturation gate (ignores cooling dampers so cooling never boosts boiler).
        2. Pump-aware boiler target (4 bar target + cold-weather floor below 5 C).
        3. Moderate warm-side margin relaxation (0.20 vs 0.50) to curb cooling regret.
        """
        warm_reduction = 0.20

        def reset(self):
            super().reset()
            self._last_heating_damper = 0.0
            self._last_min_outside = 290.0

        def _decide(self, obs):
            action = ClosingDispatch._decide(self, obs)
            if not self.water_slot or len(self.pressure_slot) <= self.na or not self.applied:
                return action
            cont = action["continuous_action"]
            conductance, supply, heat = self.applied[-1][:3]
            active = (heat > 1.0) & (conductance > 0.0)
            dampers = 0.5 * (cont[self.damper_slot] + 1.0) if len(self.damper_slot) else np.zeros(self.nz)
            heat_damper = float(np.max(np.where(active, dampers, 0.0))) if np.any(active) else 0.0
            pump_p = float(0.5 * (cont[self.pressure_slot[-1]] + 1.0) * 20.0)
            outside_temps = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                             for c in self.outside_col if c is not None]
            min_outside = min(outside_temps) if outside_temps else 290.0

            if self.heat_clock >= 24:
                self._phys_water_target = self.HOT_WATER_IDLE
            elif np.any(active):
                # 4-bar pump target avoids fan/pump electricity spikes in cold climates
                rise = np.maximum(heat[active] / conductance[active],
                                  heat[active] / (self.COIL_WK * 2.0))
                req = float(np.clip(np.max(supply[active] + rise) + 2.0, 310.0, 350.0))
                self._phys_water_target = 0.25 * req + 0.75 * self._phys_water_target
            else:
                self._phys_water_target = max(self.HOT_WATER_IDLE, self._phys_water_target - 0.5)

            target = self._phys_water_target
            saturated = (heat_damper >= 0.85) or (pump_p >= 8.0) or (self._sat_mean_shortfall >= 0.25)
            cold_ambient = min_outside < 278.15
            if self.heat_clock < 24 and (saturated or cold_ambient):
                target = max(target, self.HOT_WATER_ACTIVE)
                if pump_p >= 12.0 or self._sat_mean_shortfall >= 0.50:
                    target = min(self.HOT_WATER_BOOST, max(target, self.HOT_WATER_ACTIVE + 6.0))

            cont[self.water_slot[0]] = self._encode(
                "supply_water_temperature_setpoint", target, 310.0, 350.0
            )
            return action

    class TripleCombinedV2Safe(TripleCombinedV2):
        """TripleCombinedV2 keeping warm_reduction=0.0 (zero cooling-margin relaxation)."""
        warm_reduction = 0.0

    class TripleCombinedV3(TripleCombinedV2Safe):
        """TripleCombinedV2Safe + 5 orthogonal upgrades from CtrlW/CtrlX/ApexCrown:
        1. Per-zone earned margin relaxation (CtrlX #8)
        2. Hourly TOU electricity/carbon weight scaling (CtrlW)
        3. No early hot-night pre-cooling unless economizer can free-cool (CtrlX #3)
        4. Near-minimum 1.001x hydraulic pump head with float32 upward guard (ApexCrown)
        5. Zone-count-sized empty/holiday confirmation window (CtrlX #1)
        """
        EARNED_RELAX_MAX = 0.04
        EARNED_RELAX_UP = 0.0004
        EARNED_RELAX_DOWN = 0.01
        PRECOOL_FREE_MARGIN_K = 2.0
        PUMP_SAFETY_FACTOR = 1.001
        BLOCK_HOT_PRECOOL = True
        FAST_EMPTY_CONFIRM = True
        USE_TOU_WEIGHT = True
        USE_GAS_TOU_WEIGHT = False

        def reset(self):
            super().reset()
            self._relax = np.zeros(self.nz, dtype=float)
            self._hour_elec_weight = self.ELECTRIC_WEIGHT
            self._hour_gas_weight = 1.0
            if self.FAST_EMPTY_CONFIRM:
                self.EMPTY_CONFIRM_HOURS = min(1.0, math.ceil(330.0 / max(self.nz, 1)) / 12.0)

        def _targets(self, obs, estimate, hour, day):
            # Hourly TOU weight scaled around ELECTRIC_WEIGHT=1.9
            h_idx = int(hour) % 24
            if self.USE_GAS_TOU_WEIGHT:
                self._hour_elec_weight = self.ELECTRIC_WEIGHT
                self._hour_gas_weight = GAS_RATIO_HOURLY[h_idx] / 0.481
            elif self.USE_TOU_WEIGHT:
                self._hour_elec_weight = self.ELECTRIC_WEIGHT * (0.481 / GAS_RATIO_HOURLY[h_idx])
                self._hour_gas_weight = 1.0
            else:
                self._hour_elec_weight = self.ELECTRIC_WEIGHT
                self._hour_gas_weight = 1.0

            low, high, now, engaged = super()._targets(obs, estimate, hour, day)

            # CtrlX #3: Optional hot-night pre-cooling block
            if self.BLOCK_HOT_PRECOOL and not now and engaged:
                wait = self._hours_to_start(hour, day)
                if wait > 1.0:
                    outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                            for c in self.outside_col if c is not None]
                    mean_out = float(np.mean(outs)) if outs else 290.0
                    free_cool = mean_out < min(self.comfort[1] - self.PRECOOL_FREE_MARGIN_K, float(np.mean(estimate)))
                    if not free_cool:
                        high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

            # CtrlX #8: Per-zone earned margin relaxation in settled occupied hours
            if now and engaged and self.EARNED_RELAX_MAX > 0.0:
                elapsed = (hour - self.day_start) % 24.0
                if elapsed >= 1.0:
                    outside_band = (estimate > self.comfort[1]) | (estimate < self.comfort[0])
                    delta = np.where(outside_band, -self.EARNED_RELAX_DOWN, self.EARNED_RELAX_UP)
                    self._relax = np.clip(self._relax + delta, 0.0, self.EARNED_RELAX_MAX)
                    low = np.where(low > self.comfort[0], np.maximum(self.comfort[0], low - self._relax), low)
                    high = np.where(high < self.comfort[1], np.minimum(self.comfort[1], high + self._relax), high)

            self._sat_mean_shortfall = float(np.mean(np.maximum(low - estimate, 0.0)))
            return low, high, now, engaged

        def _decide(self, obs):
            action = super()._decide(obs)
            # ApexCrown: tighten 1.03x pump head safety margin to 1.001x preserving valve*sqrt(p)
            cont = action["continuous_action"]
            disc = action["discrete_action"]
            if len(self.pressure_slot) > self.na and disc[-1]:
                p_idx = self.pressure_slot[-1]
                old_p = float(0.5 * (float(cont[p_idx]) + 1.0) * 20.0)
                if old_p > 1e-4:
                    old_v = np.clip(0.5 * (cont[self.valve_slot].astype(float) + 1.0), 0.0, 1.0)
                    flow_prod = old_v * math.sqrt(old_p)
                    max_fp = float(np.max(flow_prod))
                    if max_fp > 1e-8:
                        target_p = min(old_p, max(1e-6, (max_fp ** 2) * self.PUMP_SAFETY_FACTOR))
                        if target_p < old_p:
                            enc_p = np.float32(self._encode("differential_pressure_setpoint", target_p, 0.0, 20.0))
                            if 0.5 * (float(enc_p) + 1.0) * 20.0 < target_p:
                                enc_p = np.nextafter(enc_p, np.float32(np.inf))
                            new_p = float(0.5 * (float(enc_p) + 1.0) * 20.0)
                            if 0.0 < new_p < old_p:
                                des_v = flow_prod / math.sqrt(new_p)
                                if np.all(des_v <= 1.0):
                                    enc_v = np.asarray(self._encode("reheat_valve_percentage_command", des_v, 0.0, 1.0), dtype=np.float32)
                                    dec_v = 0.5 * (enc_v.astype(float) + 1.0)
                                    enc_v = np.where(dec_v < des_v, np.nextafter(enc_v, np.float32(np.inf)), enc_v)
                                    cont[p_idx] = np.clip(enc_p, -1.0, 1.0)
                                    cont[self.valve_slot] = np.clip(enc_v, -1.0, 1.0)
            return action

    class TripleCombinedV3NoRelax(TripleCombinedV3):
        """TripleCombinedV3 without per-zone earned margin relaxation (ablation)."""
        EARNED_RELAX_MAX = 0.0

    class TripleCombinedV3Clean(TripleCombinedV3):
        """TripleCombinedV3 without hot-night precool block (keeps earned margin + TOU + 1.001x pump + holiday release)."""
        BLOCK_HOT_PRECOOL = False

    class TripleCombinedV3Safe(TripleCombinedV3):
        """TripleCombinedV3 without fast empty-building release or hot-night precool block (earned margin + TOU + 1.001x pump)."""
        BLOCK_HOT_PRECOOL = False
        FAST_EMPTY_CONFIRM = False

    class TripleCombinedV3NoTOU(TripleCombinedV3):
        """Ablation: V3Safe without hourly TOU weight scaling (earned margin + 1.001x pump only)."""
        BLOCK_HOT_PRECOOL = False
        FAST_EMPTY_CONFIRM = False
        USE_TOU_WEIGHT = False

    class TripleCombinedV3GasTOU(TripleCombinedV3):
        """Earned margin + 1.001x pump + hourly gas/elec TOU ratio applied to gas (preserves comfort/elec balance)."""
        BLOCK_HOT_PRECOOL = False
        FAST_EMPTY_CONFIRM = False
        USE_TOU_WEIGHT = False
        USE_GAS_TOU_WEIGHT = True

    class TripleCombinedV3Final(TripleCombinedV3):
        """Best clean V3 combination: earned margin relaxation + 1.001x pump head + zone-count empty confirmation."""
        BLOCK_HOT_PRECOOL = False
        FAST_EMPTY_CONFIRM = True
        USE_TOU_WEIGHT = False
        USE_GAS_TOU_WEIGHT = False

    # ------------------------------------------------------------------
    # V4 Ablations: CtrlY & ApexCrown Upgrades on top of TripleCombinedV3Final
    # ------------------------------------------------------------------
    class V4Base(TripleCombinedV3Final):
        """Configurable V4 ablation base on top of TripleCombinedV3Final."""
        FINE_GRID_ANALYTIC_P = False
        CTRLY_START = False
        QUAD_COMFORT = False
        ZERO_FLOW_PUMP_OFF = False
        RECIRC_FINE = np.array([
            0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
            0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
        ])
        Y_FORGET = 0.995
        Y_MIN_HEAT = 12
        Y_SAT_K = 0.5
        Y_SAFETY = 0.75
        Y_WINDOW_HOURS = 4.5
        Y_MAX_LEAD_HOURS = 3.5

        def reset(self):
            super().reset()
            G = len(self.members)
            self._y_gw = []
            for group in self.members:
                a = np.asarray(self.area, dtype=float)[group] if group.size else np.ones(0)
                self._y_gw.append(a / max(a.sum(), 1e-9))
            self._y_heat_w = np.tile(np.array([0.5, 0.0]), (G, 1))
            self._y_heat_P = np.tile(np.diag([1.0, 1.0]), (G, 1, 1))
            self._y_n_heat = np.zeros(G, dtype=int)
            self._y_sat_prev = np.zeros(G, dtype=bool)
            self._y_lows = []
            self._y_started = None
            self._y_t0 = None
            self._y_h = None

        @staticmethod
        def _y_rls(w, P, x, y, lam):
            Px = P @ x
            denom = lam + float(x @ Px)
            k = Px / max(denom, 1e-12)
            w = w + k * (y - float(x @ w))
            P = (P - np.outer(k, Px)) / lam
            P = 0.5 * (P + P.T)
            return w, np.clip(P, -1e3, 1e3)

        def _y_group_outside(self, obs):
            if not self.outside_col:
                return np.full(len(self.members), 280.0)
            out_ahu = np.array([
                self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                for c in self.outside_col
            ])
            return np.array([float(out_ahu[i]) if i < len(out_ahu) else 280.0 for i in range(len(self.members))])

        def _y_heat_rate(self, i, tg, to):
            h0, h1 = self._y_heat_w[i]
            return float(np.clip(h0 - max(h1, 0.0) * (tg - to) / 20.0, 0.02, 3.0))

        def _y_lead_steps(self, i, tg, to, target, cap):
            t, n = tg, 0
            while t < target and n < cap:
                t += self._y_heat_rate(i, t, to)
                n += 1
            return n if t >= target else cap

        def _observe(self, reading):
            if self.CTRLY_START and self.seen is not None and len(self.applied) >= 2 and len(self._y_lows) >= 2:
                rec = self.applied[-2]
                asked_low, _, grp_out = self._y_lows[-2]
                old = self.seen
                x_kw = (np.asarray(rec[0]) * (np.asarray(rec[1]) - old) + np.asarray(rec[2])) / 1000.0
                for i, group in enumerate(self.members):
                    if not group.size:
                        continue
                    gw = self._y_gw[i]
                    tg0 = float(np.dot(gw, old[group]))
                    tg1 = float(np.dot(gw, reading[group]))
                    to = float(grp_out[i])
                    y = float(np.clip(tg1 - tg0, -5.0, 5.0))
                    asked_g = float(np.dot(gw, asked_low[group]))
                    sat = (asked_g - tg0) >= self.Y_SAT_K and float(np.mean(x_kw[group])) > 0.5
                    if sat and self._y_sat_prev[i]:
                        u = np.array([1.0, -(tg0 - to) / 20.0])
                        self._y_heat_w[i], self._y_heat_P[i] = self._y_rls(
                            self._y_heat_w[i], self._y_heat_P[i], u, y, self.Y_FORGET
                        )
                        self._y_n_heat[i] += 1
                    self._y_sat_prev[i] = sat
            super()._observe(reading)

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if not self.CTRLY_START:
                return low, high, now, engaged

            grp_out = self._y_group_outside(obs)
            wait = self._hours_to_start(hour, day)
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            comfort_low = self.comfort[0] + margin
            comfort_high = self.comfort[1] - margin
            max_window = max(self.Y_WINDOW_HOURS, self.LONG_LEAD_MAX_HOURS if getattr(self, "_long", False) else self.Y_WINDOW_HOURS)

            if now or wait > max_window:
                self._y_started = None
            else:
                heat_gap = float(np.max(np.maximum(comfort_low - estimate, 0.0)))
                cool_gap = float(np.max(np.maximum(estimate - comfort_high, 0.0)))
                if heat_gap > 0.0 and heat_gap >= cool_gap:
                    G = len(self.members)
                    if self._y_started is None:
                        self._y_started = np.zeros(G, dtype=bool)
                        self._y_t0 = np.zeros(G, dtype=float)
                        self._y_h = np.ones(G, dtype=float)
                    max_lead = self.LONG_LEAD_MAX_HOURS if getattr(self, "_long", False) else self.Y_MAX_LEAD_HOURS
                    cap = int(max_lead * 12.0) + 1
                    idle_low = self.comfort[0] - self.SETBACK_COLD
                    new_low = low.copy()
                    any_override_engaged = False
                    all_ready = True
                    for i, group in enumerate(self.members):
                        if not group.size:
                            continue
                        if self._y_n_heat[i] < self.Y_MIN_HEAT:
                            all_ready = False
                            continue
                        tg = float(np.dot(self._y_gw[i], estimate[group]))
                        target_g = float(np.dot(self._y_gw[i], comfort_low[group]))
                        if not self._y_started[i]:
                            lead_h = self._y_lead_steps(i, tg, grp_out[i], target_g, cap) / 12.0
                            if wait <= self.Y_SAFETY * lead_h:
                                self._y_started[i] = True
                                self._y_t0[i] = tg
                                self._y_h[i] = max(wait, 1.0 / 12.0)
                        if self._y_started[i]:
                            any_override_engaged = True
                            prog = float(np.clip(1.0 - wait / self._y_h[i], 0.0, 1.0))
                            want = self._y_t0[i] + prog * (comfort_low[group] - self._y_t0[i])
                            new_low[group] = np.minimum(comfort_low[group], np.maximum(idle_low, want))
                        else:
                            new_low[group] = idle_low
                    low = new_low
                    if all_ready:
                        engaged = bool(any_override_engaged)
                    else:
                        engaged = bool(engaged or any_override_engaged)

            self._y_lows.append((low.copy(), bool(now), grp_out))
            if len(self._y_lows) > 4:
                self._y_lows.pop(0)
            self._sat_mean_shortfall = float(np.mean(np.maximum(low - estimate, 0.0)))
            return low, high, now, engaged

        def _analytic_pressure(self, group, temp, low, high, load, mass, water, max_flow, s, mixed):
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            nl = ((low - temp) / gain + tie * low - pull)[None, :]
            nh = ((high - temp) / gain + tie * high - pull)[None, :]
            supply = np.minimum(s, mixed)[:, None]
            lo, hi = low[None, :], high[None, :]
            hot = min(self.DISCHARGE_LIMIT, water)
            span = np.maximum(hot - lo, 0.5)
            water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
            # Heating required conductance
            g_h = np.maximum(0.0, nl) / span
            warm_air = supply > lo + 0.5
            g_h = np.where(warm_air, np.maximum(0.0, nl) / np.maximum(supply - lo, 0.5), g_h)
            g_h = np.minimum(g_h, water_cap / np.maximum(hot - supply, 0.5))
            # Cooling required conductance
            g_c = np.where(supply < hi - 0.3, np.maximum(0.0, -nh) / np.maximum(hi - supply, 0.3), 0.0)
            need_g = np.maximum(g_h, g_c)
            frac = np.max(need_g / np.maximum(self.AIR_WK * max_flow[None, :], 1e-9), axis=1)
            return np.clip(self.DESIGN_PRESSURE * (frac ** 2), self.PRESSURE_FLOOR, self.DESIGN_PRESSURE)

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            if not self.FINE_GRID_ANALYTIC_P:
                return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)

            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
            pen_off = float(np.sum(miss_off + 2.0 * miss_off * miss_off)) if self.QUAD_COMFORT else float(miss_off.sum())
            cost_off = self.COMFORT_W_PER_K * pen_off
            off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
                   "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
                   "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
            if cost_off <= 0.0 or not engaged:
                return off

            weights = self.last_flow[group]
            back0 = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
            targets = np.arange(285.0, 305.01, 0.5)
            targets = np.concatenate((targets, [float(np.clip(np.min(high) - 1.5, 285.0, 305.0))]))
            s = np.repeat(targets, 2)
            r = np.full_like(s, self.RECIRCULATION_CAP)
            if outside < back0 - 0.5:
                r[1::2] = np.clip((targets - outside) / max(back0 - outside, 1e-6), 0.0, self.RECIRCULATION_CAP)
                orig_mixed = r * back0 + (1.0 - r) * outside
                orig_supply = np.minimum(orig_mixed, s)
                ratios = self.RECIRC_FINE
                mixed_fc = ratios * back0 + (1.0 - ratios) * outside
                feas = (ratios >= 0.0) & (ratios < self.RECIRCULATION_CAP) & (mixed_fc >= float(np.min(orig_supply)) - 0.5) & (mixed_fc <= 305.0)
                if np.any(feas):
                    s = np.concatenate((s, np.full(int(np.sum(feas)), 305.0)))
                    r = np.concatenate((r, ratios[feas]))

            mixed0 = r * back0 + (1.0 - r) * outside
            p1 = self._analytic_pressure(group, temp, low, high, load, mass, water, max_flow, s, mixed0)
            _, _, cond1, _, _, _ = _solve_ahu_grid(
                self, group, temp, low, high, load, mass, outside, water, max_flow, p1, s, r, mixed0
            )
            # Pass 2: airflow-weighted return air + updated analytic pressure
            air1 = cond1.sum(axis=1)
            back_c = np.divide(cond1 @ temp, air1, out=np.full_like(air1, back0), where=air1 > 1e-9)
            mixed = r * back_c + (1.0 - r) * outside
            p2 = self._analytic_pressure(group, temp, low, high, load, mass, water, max_flow, s, mixed)
            full, supply, conductance, coil, miss, cost = _solve_ahu_grid(
                self, group, temp, low, high, load, mass, outside, water, max_flow, p2, s, r, mixed
            )

            best = int(np.argmin(cost))
            if cost_off <= cost[best]:
                return off
            plan = {"run": 1, "pressure": float(p2[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                    "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                    "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                    "coil": coil[best], "miss": float(miss[best].sum())}
            old = plan["pressure"]
            if old > self.PRESSURE_FLOOR:
                new = max(self.PRESSURE_FLOOR, old * float(np.max(plan["damper"])) ** 2)
                if old - new > 1.0:
                    plan["damper"] = np.minimum(1.0, plan["damper"] * np.sqrt(old / new))
                    plan["pressure"] = new
            return plan

        def _decide(self, obs):
            action = super()._decide(obs)
            if self.ZERO_FLOW_PUMP_OFF and len(self.pressure_slot) > self.na:
                cont = action["continuous_action"]
                disc = action["discrete_action"]
                if disc[-1]:
                    p_idx = self.pressure_slot[-1]
                    old_p = float(0.5 * (float(cont[p_idx]) + 1.0) * 20.0)
                    old_v = np.clip(0.5 * (cont[self.valve_slot].astype(float) + 1.0), 0.0, 1.0)
                    max_fp = float(np.max(old_v * math.sqrt(max(old_p, 0.0)))) if old_v.size else 0.0
                    if max_fp <= 1e-10:
                        cont[p_idx] = -1.0
                        cont[self.valve_slot] = -1.0
                        disc[-1] = 0
            return action

    class V4_FineGrid(V4Base):
        FINE_GRID_ANALYTIC_P = True
        ZERO_FLOW_PUMP_OFF = True

    class V4_CtrlYStart(V4Base):
        CTRLY_START = True

    class V4_DeepSetback(V4Base):
        SETBACK_COLD = 30.0

    class V4_QuadComfort(V4Base):
        QUAD_COMFORT = True
        ZERO_FLOW_PUMP_OFF = True

    class V4_All(V4Base):
        FINE_GRID_ANALYTIC_P = True
        CTRLY_START = True
        SETBACK_COLD = 30.0
        QUAD_COMFORT = True
        ZERO_FLOW_PUMP_OFF = True

    # ------------------------------------------------------------------
    # Clean HeatingEconomy Long-Setback / Pre-Heat Lead Fixes (30-day tested)
    # ------------------------------------------------------------------
    class HE_Gated6h(HeatingEconomy):
        """Only unlock the 6 h long-setback pre-heat cap after a long-setback morning
        actually arrives late (long_ratio > 1.05); otherwise keep the 3 h cap."""
        def _targets(self, obs, estimate, hour, day):
            saved_cap = self.LONG_LEAD_MAX_HOURS
            if getattr(self, "long_ratio", 1.0) <= 1.05:
                self.LONG_LEAD_MAX_HOURS = self.LEAD_MAX_HOURS
            try:
                return super()._targets(obs, estimate, hour, day)
            finally:
                self.LONG_LEAD_MAX_HOURS = saved_cap

    class HE_PerAHULead(HeatingEconomy):
        """Compute pre-occupancy lead per AHU group instead of waking all AHUs for 1 cold zone,
        with gated 6 h long-setback cap (unlocked only if long_ratio > 1.05)."""
        def _targets(self, obs, estimate, hour, day):
            saved_cap = self.LONG_LEAD_MAX_HOURS
            if getattr(self, "long_ratio", 1.0) <= 1.05:
                self.LONG_LEAD_MAX_HOURS = self.LEAD_MAX_HOURS
            try:
                low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            finally:
                self.LONG_LEAD_MAX_HOURS = saved_cap
            if now or not engaged:
                return low, high, now, engaged
            wait = self._hours_to_start(hour, day)
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            comfort_low = self.comfort[0] + margin
            comfort_high = self.comfort[1] - margin
            idle_low = self.comfort[0] - self.SETBACK_COLD
            idle_high = self.comfort[1] + self.SETBACK_WARM
            scale = float(np.clip(self.lead_scale * self.long_ratio, 0.5, 4.0)) if getattr(self, "_long", False) else self.lead_scale
            cap = (self.LONG_LEAD_MAX_HOURS if getattr(self, "long_ratio", 1.0) > 1.05 else self.LEAD_MAX_HOURS) if getattr(self, "_long", False) else self.LEAD_MAX_HOURS
            new_low, new_high = low.copy(), high.copy()
            any_on = False
            for group in self.members:
                if not group.size:
                    continue
                g_gap = float(np.max(np.maximum(comfort_low[group] - estimate[group], estimate[group] - comfort_high[group])))
                g_lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(g_gap, 0.0)) * scale,
                                       self.LEAD_MIN_HOURS, cap))
                if wait <= g_lead:
                    any_on = True
                else:
                    new_low[group] = idle_low
                    new_high[group] = idle_high
            return new_low, new_high, now, any_on

    class HE_Q90Gated(HeatingEconomy):
        """Use 90th-percentile zone gap for pre-heat lead (preventing 1 outlier corner room from
        waking the whole building at midnight) + gated 6 h long-setback cap."""
        def _targets(self, obs, estimate, hour, day):
            saved_cap = self.LONG_LEAD_MAX_HOURS
            if getattr(self, "long_ratio", 1.0) <= 1.05:
                self.LONG_LEAD_MAX_HOURS = self.LEAD_MAX_HOURS
            try:
                low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            finally:
                self.LONG_LEAD_MAX_HOURS = saved_cap
            if now or not engaged:
                return low, high, now, engaged
            wait = self._hours_to_start(hour, day)
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            comfort_low = self.comfort[0] + margin
            comfort_high = self.comfort[1] - margin
            gaps = np.maximum(comfort_low - estimate, estimate - comfort_high)
            q_gap = float(np.quantile(gaps, 0.90))
            scale = float(np.clip(self.lead_scale * self.long_ratio, 0.5, 4.0)) if getattr(self, "_long", False) else self.lead_scale
            cap = (self.LONG_LEAD_MAX_HOURS if getattr(self, "long_ratio", 1.0) > 1.05 else self.LEAD_MAX_HOURS) if getattr(self, "_long", False) else self.LEAD_MAX_HOURS
            lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(q_gap, 0.0)) * scale,
                                 self.LEAD_MIN_HOURS, cap))
            if wait > lead:
                return np.full(self.nz, self.comfort[0] - self.SETBACK_COLD), np.full(self.nz, self.comfort[1] + self.SETBACK_WARM), now, False
            return low, high, now, True

    # ------------------------------------------------------------------
    # Extreme-Condition Physics Upgrades (Built Directly on HeatingEconomy)
    # ------------------------------------------------------------------
    class Extreme_PurePhysics(HeatingEconomy):
        """Pure-physics upgrade directly on HeatingEconomy (zero margin-shaving,
        zero morning-start heuristics, zero hand-tuned boiler thresholds):
        1. Analytic continuous optimal fan pressure + 0.5 K SAT + 5% economizer grid
        2. Two-pass airflow-weighted return air
        3. Flow-preserving fan-pressure reset
        4. Near-minimum 1.001x hydraulic pump head with float32 upward guard + zero-flow shutoff
        """
        PUMP_SAFETY_FACTOR = 1.001
        RECIRC_FINE = np.array([
            0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
            0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
        ])

        def _analytic_pressure(self, group, temp, low, high, load, mass, water, max_flow, s, mixed):
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            nl = ((low - temp) / gain + tie * low - pull)[None, :]
            nh = ((high - temp) / gain + tie * high - pull)[None, :]
            supply = np.minimum(s, mixed)[:, None]
            lo, hi = low[None, :], high[None, :]
            hot = min(self.DISCHARGE_LIMIT, water)
            span = np.maximum(hot - lo, 0.5)
            water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
            g_h = np.maximum(0.0, nl) / span
            warm_air = supply > lo + 0.5
            g_h = np.where(warm_air, np.maximum(0.0, nl) / np.maximum(supply - lo, 0.5), g_h)
            g_h = np.minimum(g_h, water_cap / np.maximum(hot - supply, 0.5))
            g_c = np.where(supply < hi - 0.3, np.maximum(0.0, -nh) / np.maximum(hi - supply, 0.3), 0.0)
            need_g = np.maximum(g_h, g_c)
            frac = np.max(need_g / np.maximum(self.AIR_WK * max_flow[None, :], 1e-9), axis=1)
            return np.clip(self.DESIGN_PRESSURE * (frac ** 2), self.PRESSURE_FLOOR, self.DESIGN_PRESSURE)

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            gain = self.gain[group]
            tie = self.coupling[group]
            pull = load + tie * mass
            floating = (temp + gain * pull) / (1.0 + gain * tie)
            miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
            cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
            off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
                   "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
                   "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
            if cost_off <= 0.0 or not engaged:
                return off

            weights = self.last_flow[group]
            back0 = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
            targets = np.arange(285.0, 305.01, 0.5)
            targets = np.concatenate((targets, [float(np.clip(np.min(high) - 1.5, 285.0, 305.0))]))
            s = np.repeat(targets, 2)
            r = np.full_like(s, self.RECIRCULATION_CAP)
            if outside < back0 - 0.5:
                r[1::2] = np.clip((targets - outside) / max(back0 - outside, 1e-6), 0.0, self.RECIRCULATION_CAP)
                orig_mixed = r * back0 + (1.0 - r) * outside
                orig_supply = np.minimum(orig_mixed, s)
                ratios = self.RECIRC_FINE
                mixed_fc = ratios * back0 + (1.0 - ratios) * outside
                feas = (ratios >= 0.0) & (ratios < self.RECIRCULATION_CAP) & (mixed_fc >= float(np.min(orig_supply)) - 0.5) & (mixed_fc <= 305.0)
                if np.any(feas):
                    s = np.concatenate((s, np.full(int(np.sum(feas)), 305.0)))
                    r = np.concatenate((r, ratios[feas]))

            mixed0 = r * back0 + (1.0 - r) * outside
            p1 = self._analytic_pressure(group, temp, low, high, load, mass, water, max_flow, s, mixed0)
            _, _, cond1, _, _, _ = _solve_ahu_grid(
                self, group, temp, low, high, load, mass, outside, water, max_flow, p1, s, r, mixed0
            )
            air1 = cond1.sum(axis=1)
            back_c = np.divide(cond1 @ temp, air1, out=np.full_like(air1, back0), where=air1 > 1e-9)
            mixed = r * back_c + (1.0 - r) * outside
            p2 = self._analytic_pressure(group, temp, low, high, load, mass, water, max_flow, s, mixed)
            full, supply, conductance, coil, miss, cost = _solve_ahu_grid(
                self, group, temp, low, high, load, mass, outside, water, max_flow, p2, s, r, mixed
            )

            best = int(np.argmin(cost))
            if cost_off <= cost[best]:
                return off
            plan = {"run": 1, "pressure": float(p2[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                    "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                    "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                    "coil": coil[best], "miss": float(miss[best].sum())}
            old = plan["pressure"]
            if old > self.PRESSURE_FLOOR:
                new = max(self.PRESSURE_FLOOR, old * float(np.max(plan["damper"])) ** 2)
                if old - new > 1.0:
                    plan["damper"] = np.minimum(1.0, plan["damper"] * np.sqrt(old / new))
                    plan["pressure"] = new
            return plan

        def _decide(self, obs):
            action = super()._decide(obs)
            cont = action["continuous_action"]
            disc = action["discrete_action"]
            if len(self.pressure_slot) > self.na and disc[-1]:
                p_idx = self.pressure_slot[-1]
                old_p = float(0.5 * (float(cont[p_idx]) + 1.0) * 20.0)
                old_v = np.clip(0.5 * (cont[self.valve_slot].astype(float) + 1.0), 0.0, 1.0)
                flow_prod = old_v * math.sqrt(max(old_p, 0.0))
                max_fp = float(np.max(flow_prod)) if flow_prod.size else 0.0
                if max_fp <= 1e-10:
                    cont[p_idx] = -1.0
                    cont[self.valve_slot] = -1.0
                    disc[-1] = 0
                elif old_p > 1e-4:
                    target_p = min(old_p, max(1e-6, (max_fp ** 2) * self.PUMP_SAFETY_FACTOR))
                    if target_p < old_p:
                        enc_p = np.float32(self._encode("differential_pressure_setpoint", target_p, 0.0, 20.0))
                        if 0.5 * (float(enc_p) + 1.0) * 20.0 < target_p:
                            enc_p = np.nextafter(enc_p, np.float32(np.inf))
                        new_p = float(0.5 * (float(enc_p) + 1.0) * 20.0)
                        if 0.0 < new_p < old_p:
                            des_v = flow_prod / math.sqrt(new_p)
                            if np.all(des_v <= 1.0):
                                enc_v = np.asarray(self._encode("reheat_valve_percentage_command", des_v, 0.0, 1.0), dtype=np.float32)
                                dec_v = 0.5 * (enc_v.astype(float) + 1.0)
                                enc_v = np.where(dec_v < des_v, np.nextafter(enc_v, np.float32(np.inf)), enc_v)
                                cont[p_idx] = np.clip(enc_p, -1.0, 1.0)
                                cont[self.valve_slot] = np.clip(enc_v, -1.0, 1.0)
            return action

    class Extreme_ColdPlant(Extreme_PurePhysics):
        """Extreme_PurePhysics + proactive extreme-cold boiler boost & instant unoccupied idle:
        - Boosts hot water to 350 K when pump pressure > 4.0 bar (vs 9.0 bar, cutting pump power ~70%),
          OR when any zone has an active heating shortfall > 0.35 K (prevents rand_1457 midday regret),
          OR during sub-freezing (< 0 C) pre-heat (prevents 04h-06h pump spike & 06h regret).
        - Drops hot water immediately to 310 K when building is unoccupied & unengaged (saves standing loss).
        - Identical to Extreme_PurePhysics in mild/warm weather.
        """
        def reset(self):
            super().reset()
            self._last_now = False
            self._last_engaged = False
            self._last_max_shortfall = 0.0

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            self._last_now = bool(now)
            self._last_engaged = bool(engaged)
            self._last_max_shortfall = float(np.max(np.maximum(low - estimate, 0.0))) if engaged else 0.0
            return low, high, now, engaged

        def _decide(self, obs):
            action = super()._decide(obs)
            if not self.water_slot or len(self.pressure_slot) <= self.na:
                return action
            cont = action["continuous_action"]
            pump_p = float(0.5 * (float(cont[self.pressure_slot[-1]]) + 1.0) * 20.0)
            outs = [self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                    for c in self.outside_col if c is not None]
            min_out = min(outs) if outs else 290.0
            subfreezing_preheat = (not self._last_now) and self._last_engaged and (min_out < 273.15)
            shortfall_active = self._last_engaged and (self._last_max_shortfall > 0.35)
            if pump_p > 4.0 or shortfall_active or subfreezing_preheat:
                self.boost_until = max(self.boost_until, self.k + 24)
            if not self._last_now and not self._last_engaged and self.heat_clock >= 2:
                target = self.HOT_WATER_IDLE
            elif self.heat_clock < 24 or subfreezing_preheat:
                target = self.HOT_WATER_BOOST if self.k < self.boost_until else self.HOT_WATER_ACTIVE
            else:
                target = self.HOT_WATER_IDLE
            cont[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)
            return action

    class Extreme_ColdOcc(Extreme_ColdPlant):
        """Extreme_ColdPlant + full cold-side release (10 K, matching warm-side 10 K)
        for zones confirmed empty by HeatingEconomy's conservative departure sensor."""
        OCC_RELEASE_COLD = 10.0

    class AllCombined(
        AirflowArrivalMixin,
        ZoneRecoveryMixin,
        SatPhysicsWaterMixin,
        ClosingComfortBand,
    ):
        """All 5 lines combined; saturation gate prevents cold-weather water under-heating."""

    return {
        "HeatingEconomy": HeatingEconomy,
        "FlowPreservingReset": FlowPreservingReset,
        "ClosingDispatch": ClosingDispatch,
        "AirflowArrival": AirflowArrival,
        "ClosingComfortBand": ClosingComfortBand,
        "SatWaterTwoSided": SatWaterTwoSided,
        "PhysicsBoilerFineEcon": PhysicsBoilerFineEcon,
        "ZoneRecoveryClosing": ZoneRecoveryClosing,
        "AllCombined": AllCombined,
        "AirflowSatWater": AirflowSatWater,
        "AirflowPhysicsBoiler": AirflowPhysicsBoiler,
        "SatWaterPhysicsBoiler": SatWaterPhysicsBoiler,
        "TripleCombined": TripleCombined,
        "TripleCombinedV2": TripleCombinedV2,
        "TripleCombinedV2Safe": TripleCombinedV2Safe,
        "TripleCombinedV3": TripleCombinedV3,
        "TripleCombinedV3NoRelax": TripleCombinedV3NoRelax,
        "TripleCombinedV3Clean": TripleCombinedV3Clean,
        "TripleCombinedV3Safe": TripleCombinedV3Safe,
        "TripleCombinedV3NoTOU": TripleCombinedV3NoTOU,
        "TripleCombinedV3GasTOU": TripleCombinedV3GasTOU,
        "TripleCombinedV3Final": TripleCombinedV3Final,
        "V4_FineGrid": V4_FineGrid,
        "V4_CtrlYStart": V4_CtrlYStart,
        "V4_DeepSetback": V4_DeepSetback,
        "V4_QuadComfort": V4_QuadComfort,
        "V4_All": V4_All,
        "HE_Gated6h": HE_Gated6h,
        "HE_PerAHULead": HE_PerAHULead,
        "HE_Q90Gated": HE_Q90Gated,
        "Extreme_PurePhysics": Extreme_PurePhysics,
        "Extreme_ColdPlant": Extreme_ColdPlant,
        "Extreme_ColdOcc": Extreme_ColdOcc,
    }


def _scenario_dir(case: str) -> Path:
    if case.startswith("random/"):
        return RANDOM_DIR / case.removeprefix("random/")
    return Path("smart_buildings/training_scenarios") / case


def run_case(case: str, policy_class, steps: int, trace=None):
    _setup_kit()
    from smart_buildings import evaluate

    random.seed(42)
    np.random.seed(42)
    directory = _scenario_dir(case)
    env = evaluate.load_hybrid_environment(directory / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    policy = policy_class(evaluate.create_building_meta_data(env, directory), env.action_spec())
    obs, _ = env.reset()
    if trace is not None:
        trace.initialize(env, policy, steps)
    total = 0.0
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
    for index in range(steps):
        action = evaluate.validate_action(policy.get_action(obs), env.action_spec())
        last_response = None
        obs, reward, terminated, truncated, _ = env.step(action)
        if last_response is not None:
            if trace is not None:
                trace.record(index, env, last_info, action)
            for zone in last_info.zone_reward_infos.values():
                hours = zone.average_occupancy * policy.STEP_SECONDS / 3600.0
                miss = max(0.0, zone.heating_setpoint_temperature - zone.zone_air_temperature,
                           zone.zone_air_temperature - zone.cooling_setpoint_temperature)
                person_hours += hours
                outside_hours += hours if miss > 0 else 0.0
                degree_hours += hours * miss
            for field in components:
                components[field] += getattr(last_response, field)
        total += float(reward)
        if terminated or truncated:
            break

    return {
        "scenario": case,
        "policy": policy_class.__name__,
        "steps": index + 1,
        "reward": total,
        "score": abs(total) / (index + 1),
        "guarded": policy.stats.get("guarded_steps", 0),
        "components": components if last_response is not None else None,
        "person_hours": person_hours,
        "outside_person_hours": outside_hours,
        "person_degree_hours": degree_hours,
    }


def evaluate_job(job):
    case, steps, policy_name = job
    dest = OUTPUT / case / str(steps) / f"{policy_name}.json"
    if dest.exists():
        existing = json.loads(dest.read_text(encoding="utf-8"))
        if existing.get("steps") == steps and existing.get("guarded") == 0:
            return existing
    policies = build_policies()
    row = run_case(case, policies[policy_name], steps)
    assert row["steps"] == steps and row["guarded"] == 0 and row["components"] is not None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(f"{case} | {policy_name} | reward={row['reward']:.4f} | pdh={row['person_degree_hours']:.4f}", flush=True)
    return row


if __name__ == "__main__":
    all_policies = (
        "HeatingEconomy",
        "FlowPreservingReset",
        "ClosingDispatch",
        "AirflowArrival",
        "ClosingComfortBand",
        "SatWaterTwoSided",
        "PhysicsBoilerFineEcon",
        "ZoneRecoveryClosing",
        "AllCombined",
        "AirflowSatWater",
        "AirflowPhysicsBoiler",
        "SatWaterPhysicsBoiler",
        "TripleCombined",
        "TripleCombinedV2",
        "TripleCombinedV2Safe",
        "TripleCombinedV3",
        "TripleCombinedV3NoRelax",
        "TripleCombinedV3Clean",
        "TripleCombinedV3Safe",
        "TripleCombinedV3NoTOU",
        "TripleCombinedV3GasTOU",
        "TripleCombinedV3Final",
        "V4_FineGrid",
        "V4_CtrlYStart",
        "V4_DeepSetback",
        "V4_QuadComfort",
        "V4_All",
        "HE_Gated6h",
        "HE_PerAHULead",
        "HE_Q90Gated",
        "Extreme_PurePhysics",
        "Extreme_ColdPlant",
        "Extreme_ColdOcc",
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate-random", action="store_true")
    parser.add_argument("--random-count", type=int, default=5)
    parser.add_argument("--steps", type=int, default=864)
    parser.add_argument("--policies", nargs="+", choices=all_policies, default=list(all_policies))
    parser.add_argument("--cases", nargs="*", default=None)
    parser.add_argument("--include-random", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

    if args.generate_random:
        generate_random_episodes(count=args.random_count)

    cases = list(args.cases) if args.cases is not None else list(TRAINING_ONE_THIRD)
    if args.include_random:
        manifest_path = RANDOM_DIR / "manifest.json"
        if not manifest_path.exists():
            cases.extend(generate_random_episodes(count=args.random_count))
        else:
            cases.extend(m["case"] for m in json.loads(manifest_path.read_text(encoding="utf-8")))

    if cases and not (args.generate_random and args.cases == []):
        jobs = [(c, args.steps, p) for p in args.policies for c in cases]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(evaluate_job, jobs))
