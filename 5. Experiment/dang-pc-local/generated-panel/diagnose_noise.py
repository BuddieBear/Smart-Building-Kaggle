"""Record SuperV3 features and offline occupancy labels without altering actions."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

root = Path(__file__).resolve().parent
kit = root.parent / "2026-11-29/https-docs-google-com-document-d/work/starter-kit"
commit = subprocess.check_output(
    ["git", "-c", f"safe.directory={kit.as_posix()}", "-C", str(kit), "rev-parse", "HEAD"],
    text=True,
).strip()
if commit != "1fb75606d12e016463fbc63de704967c5b2bf9d5":
    raise SystemExit(f"Unexpected simulator: {commit}")
sys.path[:0] = [str(kit), str(kit / ".venv/Lib/site-packages"),
                r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments"]
import numpy as np
import combined_experiments as ce
from superv4c_weather_replay import DailyTrace, load_controller

case, steps_arg, output, *options = sys.argv[1:]
trace_hvac = "--hvac" in options
steps = int(steps_arg)
out = Path(output)
out.mkdir(parents=True, exist_ok=False)
ce.KIT = kit
baseline, digest = load_controller("V2CD_SuperV3")
start = time.perf_counter()


class ObservedSuperV3(baseline):
    def _targets(self, *args, **kwargs):
        targets = super()._targets(*args, **kwargs)
        if trace_hvac:
            low, high, now, engaged = targets
            self.audit_targets = dict(low=np.asarray(low).tolist(), high=np.asarray(high).tolist(),
                                      comfort_active=bool(now), engaged=bool(engaged))
        return targets

    def _sense(self, obs):
        previous, older = self.count_1, self.count_2
        current, prior = self.cd_q_cur, self.cd_q_prev
        before = self.departures.copy()
        released = self.released.copy()
        clean = ~self.cd_disturbed & ~released
        residual = None
        if current is not None and prior is not None:
            residual = (current - prior - np.where(self.cd_has_drift, self.cd_drift, 0)) / self.PERSON_W
        super()._sense(obs)
        self.audit = {
            "change": None if previous is None or older is None else previous - older,
            "residual": None if residual is None else [float(v) if np.isfinite(v) else None for v in residual],
            "clean": clean.tolist(), "count": self.count_1,
            "credits_delta": (self.departures - before).tolist(),
            "released_before": released.tolist(), "released_after": self.released.tolist(),
        }


def progress(done, status, rate=None):
    data = dict(case=case, pid=os.getpid(), completed_steps=done, target_steps=steps,
                elapsed_seconds=time.perf_counter()-start, status=status,
                recent_steps_per_second=rate, eta_seconds=(steps-done)/rate if rate else None)
    temp = out / "progress.tmp"
    temp.write_text(json.dumps(data))
    temp.replace(out / "progress.json")


class Trace(DailyTrace):
    def initialize(self, env, policy, steps):
        super().initialize(env, policy, steps)
        hvac = env.building.simulator.hvac
        self.groups = [tuple(hvac.get_zones_for_vav(zone)) for zone in policy.zones]
        if trace_hvac:
            self.vavs = [hvac.vavs[zone] for zone in policy.zones]
            (out / "rooms.json").write_text(json.dumps(self.groups))
        self.last_time = time.perf_counter()
        self.completed = 0

    def record(self, i, env, info, action):
        super().record(i, env, info, action)
        occupancy = [sum(info.zone_reward_infos[r].average_occupancy for r in group) for group in self.groups]
        row = dict(step=i+1, occupancy=occupancy, **getattr(self.policy, "audit", {}))
        if trace_hvac:
            row.update(getattr(self.policy, "audit_targets", {}))
            row.update(timestamp=env.building.current_timestamp.isoformat(),
                       flow=[v.flow_rate_demand for v in self.vavs],
                       damper=[v.damper_command for v in self.vavs],
                       valve=[v.reheat_valve_command for v in self.vavs],
                       valve_actual=[v.reheat_valve_setting for v in self.vavs],
                       supply_k=[v.air_handler.supply_air_temperature_sensor for v in self.vavs],
                       room_k=[v.zone_air_temperature for v in self.vavs])
        trace_file.write(json.dumps(row) + "\n")
        self.completed = i+1
        if self.completed % 288 == 0:
            now = time.perf_counter()
            progress(self.completed, "running", 288/(now-self.last_time))
            self.last_time = now
            trace_file.flush()


trace = Trace()
trace.completed = 0
progress(0, "running")
try:
    with (out / "trace.jsonl").open("w", encoding="utf-8") as trace_file:
        result = ce.run_case(case, ObservedSuperV3, steps, trace)
    if result["steps"] != steps or result["guarded"]:
        raise RuntimeError(result)
    result.update(simulator=commit, notebook_sha256=digest, seed=42,
                  occupancy_sha256=trace.occupancy.hexdigest())
    (out / "summary.json").write_text(json.dumps(result, indent=2))
except Exception:
    progress(trace.completed, "failed")
    raise
progress(steps, "complete")
