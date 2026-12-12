"""Replay the submitted controllers on a shipped layout and a recorded weather strip."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

import combined_experiments as ce


def prepare_case(building, weather):
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config, load_scenario_from_parts,
    )

    shipped = ce.KIT / "smart_buildings" / "training_scenarios" / building
    directory = shipped / weather
    if (directory / "config.gin").exists():
        return directory
    source = ce.KIT / "smart_buildings" / "buildings" / f"{building}.yaml"
    directory = ce.RANDOM_DIR / building / weather
    if not (directory / "config.gin").exists():
        cfg = load_scenario_from_parts(
            str(source),
            f"smart_buildings/weather/{weather}.yaml",
            Path(os.path.relpath(ce.RANDOM_DIR, ce.KIT)).as_posix(),
        )
        actual = Path(generate_scenario_from_config(cfg)["output_dir"]).resolve()
        assert actual == directory
        gin = directory / "config.gin"
        gin.write_text(gin.read_text(encoding="utf-8").replace("\\", "/"), encoding="utf-8")
    reference = next(shipped.glob("*/zone_map.npy")).parent
    for asset in ("floor_plan.npy", "zone_map.npy"):
        assert np.array_equal(np.load(reference / asset), np.load(directory / asset))
    return directory


def load_controller(name):
    filename = f"{name} - Kaggle submission.ipynb"
    ALIAS = {"V2CD_SuperV4c_C7_OverlapGuard - Kaggle submission.ipynb": "superv4c_overlap_guard.ipynb", "V2CD_SuperV3 - Kaggle submission.ipynb": "cd_super.ipynb", "StableCoolingEconomizer - Kaggle submission.ipynb": "stablecoolingeconomizer.ipynb"}
    fn = ALIAS.get(filename, filename)
    path = next((ce.KAGGLE_ROOT / "submissions" / sub / fn for sub in ("selected", "milestones", "rejected") if (ce.KAGGLE_ROOT / "submissions" / sub / fn).exists()), ce.KAGGLE_ROOT / "submissions" / "rejected" / fn)
    if not path.exists():
        path = ce.EXP_DIR / "superv4c_weather_results" / "trial_notebooks" / filename
    raw = path.read_bytes()
    scope = {}
    for cell in json.loads(raw)["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class " in source and "class SubmissionPolicy(" not in source:
            exec(compile(source, str(path), "exec"), scope)
    return scope[name], sha256(raw).hexdigest()


class DailyTrace:
    def initialize(self, env, policy, steps):
        self.days = []
        self.policy = policy
        self.previous_credits = 0
        self.occupancy = sha256()
        self.rooms = sorted({r for z in policy.zones for r in env.building.simulator.hvac.get_zones_for_vav(z)})
        get_response = env.get_reward_info_and_response

        def observe():
            info, self.response = get_response()
            return info, self.response

        env.get_reward_info_and_response = observe

    def record(self, i, env, info, action):
        if i % 288 == 0:
            self.days.append(dict(reward=0.0, electricity=0.0, gas=0.0, regret=0.0,
                                  retrospective_credits=0, extra_preheat_latched_steps=0))
        d = self.days[-1]
        d["reward"] += self.response.agent_reward_value
        d["electricity"] += self.response.electricity_energy_cost
        d["gas"] += self.response.natural_gas_energy_cost
        d["regret"] += self.response.normalized_productivity_regret
        credits = getattr(self.policy, "_ms_stats_cred", 0)
        d["retrospective_credits"] += credits - self.previous_credits
        self.previous_credits = credits
        d["extra_preheat_latched_steps"] += int(getattr(self.policy, "_cold7_latched", False))
        people = [info.zone_reward_infos[r].average_occupancy for r in self.rooms]
        self.occupancy.update(np.asarray(people, dtype="<f8").tobytes())


class DepartureTrace(DailyTrace):
    """Capture individual afternoon decisions for diagnosing a completed score pair."""

    def initialize(self, env, policy, steps):
        super().initialize(env, policy, steps)
        self.events = []
        self.last_state = None

    def record(self, i, env, info, action):
        prev_credits = self.previous_credits
        super().record(i, env, info, action)
        p = self.policy
        rls_only = (p.fused_leaves >= p._capacity()) & ~p.released
        state = (p.count_1, tuple(np.flatnonzero(p.released)), tuple(np.flatnonzero(rls_only)))
        if p.leaving and (state != self.last_state or self.previous_credits != prev_credits):
            self.events.append(dict(step=i + 1, day=i // 288 + 1, count=p.count_1,
                                    released=list(map(int, state[1])), inferred=list(map(int, state[2])),
                                    retrospective=self.previous_credits-prev_credits,
                                    heating=bool(getattr(p, "_ms_heating_regime", False))))
        self.last_state = state


def run(job):
    directory, name, steps, audit = job
    case = "/".join(directory.parts[-2:])
    policy, digest = load_controller(name)
    filename = f"{name}_audit.json" if audit else f"{name}.json"
    dest = ce.EXP_DIR / "superv4c_weather_results" / case / str(steps) / filename
    if dest.exists():
        saved = json.loads(dest.read_text(encoding="utf-8"))
        if saved["notebook_sha256"] == digest and saved["steps"] == steps and saved["guarded"] == 0:
            return
        raise ValueError(f"Existing result differs from requested notebook or horizon: {dest}")
    trace = DepartureTrace() if audit else DailyTrace()
    row = ce.run_case(str(directory), policy, steps, trace)
    assert row["steps"] == steps and row["guarded"] == 0
    assert np.isclose(sum(d["reward"] for d in trace.days), row["reward"], rtol=1e-7)
    row.update(scenario=case, seed=42, notebook_sha256=digest, days=trace.days,
               occupancy_sha256=trace.occupancy.hexdigest())
    if audit:
        row["departure_events"] = trace.events
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2), encoding="utf-8")
    tmp.replace(dest)
    print(f"{case} {name} {steps} steps: {row['score']:.9f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--building", required=True)
    parser.add_argument("--weather", nargs="+", required=True)
    parser.add_argument("--policies", nargs="+", default=["V2CD_SuperV3", "V2CD_SuperV4c_C7"])
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    ce._setup_kit()
    dirs = [prepare_case(args.building, w) for w in args.weather]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, [(d, p, args.steps, args.audit) for d in dirs for p in args.policies]))
