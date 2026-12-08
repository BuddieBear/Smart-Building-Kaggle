"""Evaluate staged recovery and late-day heat drawdown on matched simulator episodes."""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from cleandrift_a5d_month import ComfortTrace
from cold_shoulder_experiments import build_cold_policies
from combined_experiments import KIT, RANDOM_DIR, run_case


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "staged_cleandrift_results"


class CaptureRecoveryMixin:
    """Keep native pre-opening targets before the per-handler delay edits them."""

    LONG_CLOSURE_ONLY = True

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self.frozen_recovery = None
        if not now and engaged and (self._long or not self.LONG_CLOSURE_ONLY):
            cold = any(self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) <= 258.15
                       for c in self.outside_col if c is not None)
            if cold:
                self.frozen_recovery = low.copy(), high.copy()
        return low, high, now, engaged


class RestoreRecoveryMixin:
    """Restore baseline warm-up for cold handlers after a long, very cold closure."""

    def _restore_handler(self, index):
        return True

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if self.frozen_recovery is not None:
            original_low, original_high = self.frozen_recovery
            for a, group in enumerate(self.members):
                if (group.size and self._restore_handler(a) and np.min(estimate[group]) < self.comfort[0] - 2.0
                        and np.any(low[group] != original_low[group])):
                    low[group] = original_low[group]
                    high[group] = original_high[group]
                    engaged = True
                    self.stats["restored_ahu_steps"] = self.stats.get("restored_ahu_steps", 0) + 1
                    if not self._long:
                        self.stats["ordinary_restored_ahu_steps"] = self.stats.get("ordinary_restored_ahu_steps", 0) + 1
        return low, high, now, engaged


class OpeningMissMixin:
    """Remember which handlers missed the comfort band during the last occupied opening."""

    def reset(self):
        super().reset()
        self.last_opening_miss = np.zeros(self.na, dtype=bool)
        self.current_opening_miss = np.zeros(self.na, dtype=bool)
        self.sampled_opening = False

    def _restore_handler(self, index):
        return self._long or self.last_opening_miss[index]

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        elapsed = (hour - self.day_start + 0.0001) % 24.0
        if now and not self._long and elapsed <= 0.2502:
            if self.count_col is not None and obs[self.count_col] > 0 and self.seen is not None:
                self.sampled_opening = True
                for a, group in enumerate(self.members):
                    if group.size and np.min(self.seen[group]) < self.comfort[0] - 0.5:
                        self.current_opening_miss[a] = True
        elif self.sampled_opening:
            self.last_opening_miss[:] = self.current_opening_miss
            self.current_opening_miss.fill(False)
            self.sampled_opening = False
        return low, high, now, engaged


class ColdStartSelector:
    """Choose the winter policy before its first action using the existing 5 C cold threshold."""

    def __init__(self, building_meta_data, action_spec=None):
        self.meta = building_meta_data
        self.spec = action_spec
        self.policy = self.mild_policy(building_meta_data, action_spec)
        self.selected = None
        self.initial_outside = None

    def __getattr__(self, key):
        return getattr(self.policy, key)

    def reset(self):
        self.policy = self.mild_policy(self.meta, self.spec)
        self.selected = None
        self.initial_outside = None

    def _choose_policy(self, outside):
        return self.winter_policy if outside is not None and outside < 278.15 else self.mild_policy

    def get_action(self, obs):
        if self.selected is None:
            values = [self.policy._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                      for c in self.policy.outside_col if c is not None and np.isfinite(obs[c])]
            self.initial_outside = float(np.median(values)) if values else None
            chosen = self._choose_policy(self.initial_outside)
            if type(self.policy) is not chosen:
                self.policy = chosen(self.meta, self.spec)
            self.selected = type(self.policy).__name__
        return self.policy.get_action(obs)


class ReturnAirResidualMixin:
    """Use the subsequently observed room temperatures to reconstruct delivered heat."""

    def reset(self):
        super().reset()
        self.mixing_history = []
        self.heat_correction_total = 0.0
        self.heat_correction_samples = 0

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        if plan["run"] and plan["recirc"] > 0.0:
            self.mixing_now.append((group, outside, water, plan["recirc"], plan["setpoint"]))
        return plan

    def _decide(self, obs):
        self.mixing_now = []
        action = super()._decide(obs)
        cont = action["continuous_action"]
        # The gateway uses [-1, 1] for both the 0..20 bar pump and 0..1 valves.
        pressure = 10.0 * (1.0 + float(cont[self.pressure_slot[-1]])) if len(self.pressure_slot) > self.na else 0.0
        valves = 0.5 * (1.0 + cont[self.valve_slot].astype(float))
        water_conductance = self.COIL_WK * np.sqrt(max(0.0, pressure)) * valves
        self.mixing_history = (self.mixing_history + [(self.mixing_now, water_conductance)])[-2:]
        return action

    def _observe(self, reading):
        start = self.seen
        super()._observe(reading)
        if start is None or self.cd_q_cur is None or len(self.mixing_history) < 2:
            return
        mix, water_g = self.mixing_history[-2]
        airflow, predicted_supply, predicted_coil = self.applied[-2][:3]
        for group, outside, water, recirc, setpoint in mix:
            g = airflow[group]
            if g.sum() <= 0:
                continue
            return_temp = float(g @ start[group] / g.sum())
            supply = min(setpoint, recirc * return_temp + (1.0 - recirc) * outside)
            coil = np.minimum(water_g[group] * max(water - supply, 0.0),
                              g * max(min(water, self.DISCHARGE_LIMIT) - supply, 0.0))
            difference = g * (supply - predicted_supply[group]) + coil - predicted_coil[group]
            # Keep the dispatch predictor and the original event-quality mask fixed.
            self.cd_q_cur[group] -= difference
            self.heat_correction_total += float(np.sum(np.abs(difference)))
            self.heat_correction_samples += len(group)


class ArrivalBoundsMixin:
    """Limit a room's probable occupancy using the measured morning arrival events."""

    def reset(self):
        super().reset()
        self.arrival_upper = np.zeros(self.nz, dtype=int)
        # A partial first day has unknown initial occupancy.
        self.arrivals_complete = False

    def _sense(self, obs):
        previous, older = self.count_1, self.count_2
        prior_load = self.cd_q_prev
        super()._sense(obs)
        if self.sense_dead or self.count_1 is None:
            self.arrivals_complete = False
            return
        if previous == 0 and self.count_1 == 0:
            self.arrival_upper.fill(0)
            self.arrivals_complete = True
            return
        if older is None or previous is None or previous <= older or not self.arrivals_complete:
            return
        moved = int(previous - older)
        possible = np.ones(self.nz, dtype=bool)
        if (prior_load is not None and self.cd_q_cur is not None and self.cd_mode_cur
                and len(self.samples) >= 5):
            clean = self.cd_has_drift & ~self.cd_disturbed
            if clean.sum() >= 4:
                expected = prior_load + np.where(self.cd_has_drift, self.cd_drift, 0.0)
                raw = (self.cd_q_cur - expected) / (self.PERSON_W * np.median(self.samples))
                change = self._ahu_demean_clean(raw, clean)
                if np.median(np.abs(change[clean])) < 0.10:
                    # Only exclude a room if observed heating barely changed and
                    # the morning event can be accounted for elsewhere.
                    plausible = np.maximum(0, np.rint(change[clean])).sum()
                    if plausible >= moved:
                        possible &= ~(clean & (np.abs(change) < 0.25))
        self.arrival_upper += moved * possible
        if self.arrival_upper.sum() < previous:
            self.arrivals_complete = False

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged and self.arrivals_complete and self.leaving and not self.day_off and not self.sense_dead:
            # Require a confirmed departure in this room. A missing morning
            # event alone cannot authorize conditioning changes.
            empty = ((self.departures > 0) & (self.departures >= self.arrival_upper)
                     & ~self.released)
            low[empty] = self.comfort[0] - 1.0
            high[empty] = self.comfort[1] + 1.0
            self.stats["partial_room_steps"] = self.stats.get("partial_room_steps", 0) + int(empty.sum())
        return low, high, now, engaged


class DepartureReferenceMixin:
    """Diagnostic only. The evaluation trace supplies previous-interval room counts."""

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged and self.leaving and not self.day_off and hasattr(self, "room_counts"):
            empty = self.room_counts == 0
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            # Restore occupied rooms falsely released by the parent.
            low = np.where(empty, self.comfort[0] - 8.0, self.comfort[0] + margin * 0.5)
            high = np.where(empty, self.comfort[1] + 10.0, self.comfort[1] - margin)
        return low, high, now, engaged


class LearnedDepartureMixin:
    """Learn how valve and airflow changes affect room-temperature increments."""

    def reset(self):
        super().reset()
        self.thermal_coef = np.zeros((self.nz, 5))
        self.thermal_coef[:, 0] = 0.85
        self.thermal_cov = np.tile(np.eye(5)[None, :, :] * 0.1, (self.nz, 1, 1))
        self.thermal_history = []
        self.thermal_errors = np.ones(self.nz)
        self.thermal_samples = []
        self.fused_leaves = np.zeros(self.nz, dtype=int)
        self.thermal_event = None

    def _observe(self, reading):
        old = self.seen
        super()._observe(reading)
        self.thermal_event = None
        if old is None or len(self.applied) < 2:
            return
        flow, supply, coil, mode = self.applied[-2][:4]
        air = flow * (supply - reading)
        velocity = (reading - old) / self.gain0
        h = self.thermal_history
        if len(h) == 2 and h[0][3] == h[1][3] == mode:
            v1, air1, coil1, _ = h[1]
            v2, air2, coil2, _ = h[0]
            change = ((air - air1) + (coil - coil1)) / self.PERSON_W
            previous = ((air1 - air2) + (coil1 - coil2)) / self.PERSON_W
            x = np.stack((change, (coil - coil1) / self.PERSON_W, previous,
                          (v1 - v2) / self.PERSON_W, v1 / self.PERSON_W), axis=1)
            actual = (velocity - v1) / self.PERSON_W
            error = actual - np.sum(self.thermal_coef * x, axis=1)
            self.thermal_event = x, error
        self.thermal_history = (h + [(velocity, air, coil.copy(), mode)])[-2:]

    def _sense(self, obs):
        previous, older = self.count_1, self.count_2
        original = self.departures.copy()
        super()._sense(obs)
        if self.sense_dead or self.count_1 is None:
            return
        if self.count_1 == previous == 0:
            self.fused_leaves.fill(0)
        if older is None or previous is None or self.thermal_event is None:
            return
        x, error = self.thermal_event
        delta = int(previous - older)
        if delta == 0:
            # Recursive least squares. Clip outliers at controller transitions.
            px = np.einsum("zij,zj->zi", self.thermal_cov, x)
            denom = 0.997 + np.sum(x * px, axis=1)
            gain = px / denom[:, None]
            self.thermal_coef += gain * np.clip(error, -3.0, 3.0)[:, None]
            self.thermal_cov = (self.thermal_cov - gain[:, :, None] * px[:, None, :]) / 0.997
            # Bound the covariance of unexcited channels on long off periods.
            peak = np.maximum(1.0, self.thermal_cov.diagonal(axis1=1, axis2=2).max(axis=1) / 4.0)
            self.thermal_cov /= peak[:, None, None]
            self.thermal_errors = 0.9 * self.thermal_errors + 0.1 * np.minimum(np.abs(error), 2.0)
            return
        if not self.cd_mode_cur or self.day_off:
            return
        trusted = (self.thermal_errors < 0.16) & (np.max(np.abs(x[:, :3]), axis=1) < 3.0)
        if trusted.sum() < 4:
            return
        signal = self._ahu_demean_clean(error * np.sign(delta), trusted)
        noise = 1.4826 * np.median(np.abs(signal[trusted]))
        ordered = np.sort(signal[trusted])
        if abs(delta) == 1 and 0.45 < ordered[-1] < 1.30 and ordered[-1] > max(7 * noise, 3 * ordered[-2]):
            self.thermal_samples = (self.thermal_samples + [ordered[-1]])[-160:]
        if delta >= 0:
            return
        parent_credit = np.maximum(0, self.departures - original)
        credit = parent_credit
        if len(self.thermal_samples) >= 5 and noise < 0.12:
            people = signal / np.median(self.thermal_samples)
            extra = (trusted & (np.abs(people - 1.0) < 0.18) & (signal > 7 * noise)).astype(int)
            union = np.maximum(parent_credit, extra)
            if union.sum() <= -delta:
                credit = union
        self.fused_leaves = np.maximum(self.departures, self.fused_leaves + credit)

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged and self.leaving and not self.day_off and not self.sense_dead:
            extra = (self.fused_leaves >= self._capacity()) & ~self.released
            low[extra] = self.comfort[0] - 1.0
            high[extra] = self.comfort[1] + 1.0
            self.stats["partial_room_steps"] = self.stats.get("partial_room_steps", 0) + int(extra.sum())
        return low, high, now, engaged


class EconomizerStorageMixin:
    """Use an already-running low-pressure economizer to cool near-limit rooms a little further."""

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        if (not plan["run"] or plan["pressure"] > self.PRESSURE_FLOOR + 1 or plan["recirc"] > 0.15
                or np.max(plan["coil"]) > 1.0):
            return plan
        mix = plan["recirc"] * max(temp) + (1.0 - plan["recirc"]) * outside
        if plan["setpoint"] < mix or self.comfort[1] - mix < 3.0:
            return plan
        target = high - 0.35
        coupling = self.coupling[group]
        heat = load + coupling * (mass - target)
        eligible = ((high <= self.comfort[1]) & (temp >= target) & (heat > 0)
                    & (target > low + 1.0) & (target - mix >= 3.0))
        if not eligible.any():
            return plan
        full = self.AIR_WK * max_flow * np.sqrt(plan["pressure"] / self.DESIGN_PRESSURE)
        need = ((temp - target) / self.gain[group] + heat) / np.maximum(target - mix, 1.0)
        old = plan["conductance"]
        new = np.where(eligible, np.clip(need, old, np.minimum(full, old + 0.25 * full)), old)
        if np.any(new > old + 0.01):
            plan["conductance"] = new
            plan["damper"] = np.clip(new / np.maximum(full, 1e-9), self.DAMPER_FLOOR, 1.0)
            ret = np.average(temp, weights=new)
            plan["supply"] = np.full(len(group), plan["recirc"] * ret + (1.0 - plan["recirc"]) * outside)
            self.stats["economizer_zone_steps"] = self.stats.get("economizer_zone_steps", 0) + int((new > old + 0.01).sum())
        return plan


class DepartureProbabilityMixin:
    """Estimate remaining room occupancy after departures from building headcount and heat signals."""

    EMPTY_PROBABILITY = 0.975
    PROBABILITY_SETBACK_K = 1.0

    def reset(self):
        super().reset()
        self.people_prob = None
        self.prob_capacity = None
        self.prob_extra = np.zeros(self.nz, dtype=bool)

    def _sense(self, obs):
        previous, older = self.count_1, self.count_2
        prior_load = self.cd_q_prev
        super()._sense(obs)
        if self.sense_dead or self.day_off or not self.leaving or self.count_1 == 0:
            self.people_prob = None
            return
        if older is None or previous is None or previous >= older:
            return
        moved = int(older - previous)
        cap = self._capacity()
        if not 1 <= cap <= 8 or older > self.nz * cap:
            self.people_prob = None
            return
        levels = np.arange(cap + 1)
        if self.people_prob is None or cap != self.prob_capacity:
            fraction = older / (self.nz * cap)
            prior = np.array([math.comb(cap, n) * fraction**n * (1 - fraction)**(cap-n) for n in levels])
            self.people_prob = np.tile(prior, (self.nz, 1))
            self.prob_capacity = cap

        # For each zone consider n people present and k departing. Choose one
        # shared odds multiplier so the expected sum of departures matches the
        # measured building-wide change. A disturbed room keeps its prior.
        leaving = levels[:min(cap, moved) + 1]
        choose = np.array([[math.comb(n, k) if n >= k else 0 for k in leaving] for n in levels])
        evidence = np.ones((self.nz, len(leaving)))
        if self.cd_q_cur is not None and prior_load is not None and self.cd_mode_cur and len(self.samples) >= 5:
            trusted = self.cd_has_drift & ~self.cd_disturbed & ~self.released
            if trusted.sum() >= 4:
                residual = (prior_load + self.cd_drift - self.cd_q_cur) / (self.PERSON_W * np.median(self.samples))
                signal = self._ahu_demean_clean(residual, trusted)
                noise = max(0.20, 1.4826 * np.median(np.abs(signal[trusted])))
                # A small outlier component keeps a wrong thermal reading from
                # forcing a person's location. Integer headcount remains primary.
                evidence[trusted] = 0.04 + 0.96 * np.exp(-0.5 * ((signal[trusted, None] - leaving) / noise)**2)
        fraction = np.clip(moved / older, 1e-5, 1 - 1e-5)
        base = (self.people_prob * (1 - fraction)**levels)[:, :, None] * choose * evidence[:, None, :]
        counts = base.sum(axis=1)
        left, right = -18., 18.
        for _ in range(16):
            log_odds = (left + right) / 2
            weights = np.exp(log_odds * leaving)
            probs = counts * weights
            expected = ((probs @ leaving) / np.maximum(probs.sum(axis=1), 1e-100)).sum()
            if expected < moved:
                left = log_odds
            else:
                right = log_odds
        joint = base * np.exp((left + right) / 2 * leaving)
        sums = joint.sum(axis=(1, 2))
        if not np.all(np.isfinite(sums) & (sums > 0)):
            self.people_prob = None
            return
        joint /= sums[:, None, None]
        posterior = np.zeros_like(self.people_prob)
        for k in leaving:
            posterior[:, :cap + 1 - k] += joint[:, k:, k]
        self.people_prob = posterior

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self.prob_extra.fill(False)
        if (now and engaged and self.people_prob is not None and not self.sense_dead and not self.day_off
                and self.leaving and self.count_1 <= self.peak * 0.5):
            self.prob_extra = (self.people_prob[:, 0] >= self.EMPTY_PROBABILITY) & ~self.released
            low[self.prob_extra] = self.comfort[0] - self.PROBABILITY_SETBACK_K
            high[self.prob_extra] = self.comfort[1] + self.PROBABILITY_SETBACK_K
            self.stats["partial_room_steps"] = self.stats.get("partial_room_steps", 0) + int(self.prob_extra.sum())
        return low, high, now, engaged


def policies():
    cold = build_cold_policies()

    class CleanDriftStaged(cold["V2CD_DeepRelease"], cold["V2CD_PerAHULead"]):
        """Independent AHU starts, winter departure sensing and late boiler drawdown."""

    deep = cold["V2CD_DeepRelease"].__bases__[0]
    lead = cold["V2CD_PerAHULead"].__bases__[0]

    class CleanDriftRecoveryFloor(deep, RestoreRecoveryMixin, lead, CaptureRecoveryMixin, cold["V2CD_WinterSense"]):
        """Staged recovery with an outdoor- and room-temperature safeguard after long closures."""

    class CleanDriftReturnAir(ReturnAirResidualMixin, CleanDriftRecoveryFloor):
        """Apply retrospective mixing-box heat correction only to departure sensing."""

    class CleanDriftFrozenStarts(CleanDriftRecoveryFloor):
        """Check the coldest rooms on ordinary as well as post-closure mornings."""
        LONG_CLOSURE_ONLY = False

    class CleanDriftOpeningMiss(OpeningMissMixin, CleanDriftFrozenStarts):
        """Select ordinary-morning warm-up using each handler's last observed opening."""

    class CleanDriftHotStart(ColdStartSelector):
        """Use HotCD for an episode that starts above its occupied cooling limit."""
        mild_policy = CleanDriftRecoveryFloor
        hot_policy = cold["V2Safe_HotCD_Final"]

        def _choose_policy(self, outside):
            return self.hot_policy if outside is not None and outside > self.policy.comfort[1] else self.mild_policy

    class CleanDriftArrivalBound(ArrivalBoundsMixin, CleanDriftStaged):
        """Also use evidence of morning arrivals to limit afternoon conditioning."""

    class CleanDriftDepartureReference(DepartureReferenceMixin, cold["V2Safe_CleanDrift"]):
        """Measured occupancy for diagnostic comparison only."""

    class CleanDriftLearnedDeparture(LearnedDepartureMixin, cold["V2Safe_CleanDrift"]):
        """Learn per-room HVAC response and cross-check departure evidence."""

    class CleanDriftColdStart(ColdStartSelector):
        mild_policy = cold["V2Safe_CleanDrift"]
        winter_policy = CleanDriftStaged

    class CleanDriftEconomizerStorage(EconomizerStorageMixin, cold["V2Safe_CleanDrift"]):
        """Opportunistic sensible cooling during existing economizer operation."""

    class CleanDriftDepartureProbability(DepartureProbabilityMixin, cold["V2Safe_CleanDrift"]):
        """Marginal room counts, constrained by measured building departures."""

    class CleanDriftSoftProbability(CleanDriftDepartureProbability):
        EMPTY_PROBABILITY = 0.80
        PROBABILITY_SETBACK_K = 0.5

    return {**cold, "CleanDriftStaged": CleanDriftStaged, "CleanDriftArrivalBound": CleanDriftArrivalBound,
            "CleanDriftDepartureReference": CleanDriftDepartureReference,
            "CleanDriftLearnedDeparture": CleanDriftLearnedDeparture, "CleanDriftColdStart": CleanDriftColdStart,
            "CleanDriftEconomizerStorage": CleanDriftEconomizerStorage, "CleanDriftRecoveryFloor": CleanDriftRecoveryFloor,
            "CleanDriftDepartureProbability": CleanDriftDepartureProbability, "CleanDriftSoftProbability": CleanDriftSoftProbability,
            "CleanDriftFrozenStarts": CleanDriftFrozenStarts, "CleanDriftOpeningMiss": CleanDriftOpeningMiss,
            "CleanDriftHotStart": CleanDriftHotStart, "CleanDriftReturnAir": CleanDriftReturnAir}


def cases_for(panel):
    if panel == "validation":
        return [s["case"] for s in json.loads((RANDOM_DIR / "manifest_validation.json").read_text())]
    manifest = yaml.safe_load((KIT / "smart_buildings/training_set.yaml").read_text())
    return [s["building"] + "/" + s["weather"] for s in manifest["scenarios"]]


def evaluate(job):
    case, name, steps = job
    path = OUT / case / str(steps) / (name + ".json")
    if path.exists():
        r = json.loads(path.read_text())
        if r["scenario"] == case and r["policy"] == name and r["steps"] == steps and r["guarded"] == 0:
            return case, name, r["score"]
    class PolicyTrace(ComfortTrace):
        def initialize(self, env, policy, steps):
            super().initialize(env, policy, steps)
            self.policy = policy
            if name in ("CleanDriftDepartureReference", "CleanDriftDepartureProbability", "CleanDriftSoftProbability"):
                hvac = env.building.simulator.hvac
                self.room_groups = [list(hvac.get_zones_for_vav(z)) for z in policy.zones]
                assert all(self.room_groups)
                self.false_extra = 0

        def record(self, i, env, info, action):
            super().record(i, env, info, action)
            if name == "CleanDriftDepartureReference":
                self.policy.room_counts = np.array([
                    sum(info.zone_reward_infos[r].average_occupancy for r in rooms)
                    for rooms in self.room_groups])
            elif name in ("CleanDriftDepartureProbability", "CleanDriftSoftProbability"):
                for z in np.flatnonzero(self.policy.prob_extra):
                    self.false_extra += int(any(info.zone_reward_infos[r].average_occupancy > 0 for r in self.room_groups[z]))

    trace = PolicyTrace()
    row = run_case(case, policies()[name], steps, trace)
    assert row["steps"] == trace.n == steps and row["guarded"] == 0 and row["components"] is not None
    assert not trace.policy.sense_dead
    row.update(worst=trace.worst, occupancy_digest=trace.digest.hexdigest(),
               partial_room_steps=trace.policy.stats.get("partial_room_steps", 0),
               economizer_zone_steps=trace.policy.stats.get("economizer_zone_steps", 0),
               restored_ahu_steps=trace.policy.stats.get("restored_ahu_steps", 0),
               ordinary_restored_ahu_steps=trace.policy.stats.get("ordinary_restored_ahu_steps", 0))
    if name in ("CleanDriftColdStart", "CleanDriftHotStart"):
        row.update(selected=trace.policy.selected, initial_outside_K=trace.policy.initial_outside)
    if name in ("CleanDriftDepartureProbability", "CleanDriftSoftProbability"):
        row["occupied_extra_room_steps"] = trace.false_extra
    if name == "CleanDriftReturnAir":
        count = trace.policy.heat_correction_samples
        row.update(corrected_zone_steps=count,
                   mean_absolute_heat_correction_W=trace.policy.heat_correction_total / count if count else 0.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2), encoding="utf-8")
    tmp.replace(path)
    return case, name, row["score"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", nargs="+", default=["CleanDriftStaged"])
    parser.add_argument("--panel", choices=["training", "validation"], default="training")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    cases = args.cases or cases_for(args.panel)
    jobs = [(c, n, args.steps) for c in cases for n in args.policies]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(evaluate, job) for job in jobs]
        for future in as_completed(futures):
            print(*future.result(), flush=True)
