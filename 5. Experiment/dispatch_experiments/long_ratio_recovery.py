"""Compare two long-closure learning rules against frozen RecoveryFloor."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from cleandrift_a5d_month import ComfortTrace
from combined_experiments import run_case
from compare_staged_cleandrift import reference, weather_floor
from staged_cleandrift import policies, cases_for

ROOT = Path(__file__).resolve().parent / "long_ratio_results"
BASE = "CleanDriftRecoveryFloor"
LEARNERS = (BASE, "FirstArrivalRatio", "IndependentClosureRatio")
NAMES = LEARNERS + ("ColdSeventhHour",)


def controllers():
    parent = policies()[BASE]

    class FirstArrivalRatio(parent):
        """Grade the long ratio once, at the first observed arrival in the first hour."""
        def reset(self):
            super().reset()
            self.arrival_graded = False

        def _targets(self, obs, estimate, hour, day):
            prior = self.long_ratio
            result = super()._targets(obs, estimate, hour, day)
            if not result[2]:
                self.arrival_graded = False
            elif self._long and self.count_col is not None:
                self.long_ratio = prior
                count = obs[self.count_col]
                if not self.arrival_graded and count > 0 and (hour-self.day_start) % 24 < 1:
                    miss = np.max(np.maximum(self.comfort[0]-estimate, estimate-self.comfort[1]))
                    effective = np.clip(self.lead_scale * prior, 0.5, 4.0)
                    adjusted = np.clip(effective * (1.3 if miss > 0.25 else 0.96), 0.5, 4.0)
                    self.long_ratio = float(np.clip(prior * adjusted / effective, 0.25, 8.0))
                    self.arrival_graded = True
            return result

    class IndependentClosureRatio(parent):
        """Use the long ratio on its own for the building-wide long-closure lead."""
        def _targets(self, obs, estimate, hour, day):
            now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else self.day_start <= hour < self.day_end
            count = obs[self.count_col] if self.count_col is not None else 1.0
            is_long = self._long if now else (not (np.isfinite(count) and count > 0)
                                               and self.k-self._last_occ > self.LONG_SETBACK_STEPS)
            if not is_long:
                return super()._targets(obs, estimate, hour, day)
            ordinary = self.lead_scale
            self.lead_scale = 1.0
            try:
                return super()._targets(obs, estimate, hour, day)
            finally:
                self.lead_scale = ordinary

    class ColdSeventhHour(parent):
        """Give the existing lead calculation another hour when cold-risk limits bind."""
        def reset(self):
            super().reset()
            self.extended_window = False

        def _targets(self, obs, estimate, hour, day):
            cap = self.LONG_LEAD_MAX_HOURS
            wait = self._hours_to_start(hour, day)
            if cap < wait <= cap + 1.0:
                if not self.extended_window and np.min(estimate) < self.comfort[0] - 2.0:
                    self.extended_window = any(
                        self._kelvin(obs[c], "outside_air_temperature_sensor", 290.) <= 258.15
                        for c in self.outside_col if c is not None)
            else:
                self.extended_window = False
            if not self.extended_window:
                return super()._targets(obs, estimate, hour, day)
            self.LONG_LEAD_MAX_HOURS = cap + 1.0
            try:
                return super()._targets(obs, estimate, hour, day)
            finally:
                self.LONG_LEAD_MAX_HOURS = cap

    return {c.__name__: c for c in (parent, FirstArrivalRatio, IndependentClosureRatio, ColdSeventhHour)}


class OpeningTrace(ComfortTrace):
    def initialize(self, env, policy, steps):
        super().initialize(env, policy, steps)
        self.events = []
        self.prelead = 0.
        self.opening = False
        targets = policy._targets

        def measured(obs, estimate, hour, day):
            result = targets(obs, estimate, hour, day)
            now, engaged = result[2:]
            if not now and policy._long and engaged:
                self.prelead = max(self.prelead, policy._hours_to_start(hour, day) * 60)
            active = now and policy._long and (hour-policy.day_start) % 24 < 2
            if active and not self.opening:
                self.events.append(dict(time=str(env.current_simulation_timestamp), requested_lead_minutes=self.prelead,
                                        arrival_minutes=None, ratio=policy.long_ratio, pdh=0., outside=0., peak=0.))
            if now:
                self.prelead = 0.
            self.opening = active
            if active:
                event = self.events[-1]
                event["ratio"] = policy.long_ratio
                if event["arrival_minutes"] is None and policy.count_col is not None and obs[policy.count_col] > 0:
                    event["arrival_minutes"] = round((hour-policy.day_start) % 24 * 60)
            return result
        policy._targets = measured

    def record(self, i, env, info, action):
        super().record(i, env, info, action)
        if self.opening:
            event = self.events[-1]
            for z in info.zone_reward_infos.values():
                if z.average_occupancy > 0:
                    miss = max(0., z.heating_setpoint_temperature-z.zone_air_temperature,
                               z.zone_air_temperature-z.cooling_setpoint_temperature)
                    event["pdh"] += z.average_occupancy * miss / 12
                    event["outside"] += z.average_occupancy / 12 if miss > 0 else 0
                    event["peak"] = max(event["peak"], miss)


def run(job):
    case, name, steps = job
    dest = ROOT / case / str(steps) / (name+".json")
    if dest.exists():
        return
    trace = OpeningTrace()
    row = run_case(case, controllers()[name], steps, trace)
    assert row["guarded"] == 0 and row["steps"] == trace.n == steps
    row.update(occupancy_digest=trace.digest.hexdigest(), worst=trace.worst, long_openings=trace.events)
    if steps == 8640:
        baseline = reference(case, steps, BASE)
        if baseline:
            assert baseline["occupancy_digest"] == row["occupancy_digest"]
            if name == BASE:
                assert abs(row["score"] - baseline["score"]) < 1e-10
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(row,indent=2),encoding="utf-8")
    tmp.replace(dest)
    print(case, name, row["score"], row["person_degree_hours"], flush=True)


def summarize(cases, names, steps):
    out = {}
    for case in cases:
        raw = {name: json.loads((ROOT/case/str(steps)/(name+".json")).read_text()) for name in names}
        base = raw[BASE]
        assert all(r["occupancy_digest"] == base["occupancy_digest"] for r in raw.values())
        for name, row in raw.items():
            events = row["long_openings"]
            values = dict(score=row["score"], pdh=row["person_degree_hours"], outside=row["outside_person_hours"],
                          worst_K=row["worst"]["excursion_K"], opening_pdh=sum(e["pdh"] for e in events),
                          opening_outside=sum(e["outside"] for e in events), n_openings=len(events),
                          electricity=row["components"]["electricity_energy_cost"],
                          gas=row["components"]["natural_gas_energy_cost"])
            out.setdefault(case, {})[name] = values
    print(json.dumps(out, indent=2))
    return out


def seventh_summary(panel):
    cases = {}
    for case in cases_for(panel):
        old = reference(case, 8640, BASE)
        coldest = weather_floor(case, 8640)
        if coldest > -15.0:
            new = old
        else:
            path = ROOT / case / "8640" / "ColdSeventhHour.json"
            new = json.loads(path.read_text())
            assert new["occupancy_digest"] == old["occupancy_digest"]
        fields = ("score", "person_degree_hours", "outside_person_hours")
        cases[case] = dict(minimum_weather_bound_C=coldest, replayed=coldest<=-15.,
                           baseline={k:old[k] for k in fields}, candidate={k:new[k] for k in fields})
    overall = {}
    for side in ("baseline","candidate"):
        overall[side] = {k:sum(r[side][k] for r in cases.values()) for k in fields}
        overall[side]["score"] /= len(cases)
    result = dict(panel=panel, cases=cases, overall=overall)
    (ROOT / f"ColdSeventhHour_{panel}_comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(overall, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["building_train_1/fairbanks_1", "building_train_7/atlanta_8"])
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--policies", nargs="+", choices=NAMES, default=LEARNERS)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--seventh-summary", choices=("training","validation"))
    args = parser.parse_args()
    if args.seventh_summary:
        seventh_summary(args.seventh_summary)
    elif args.summarize:
        summarize(args.cases, args.policies, args.steps)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run, [(c,p,args.steps) for c in args.cases for p in args.policies]))
