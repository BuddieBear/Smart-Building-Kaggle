"""Short paired replay through the January 9 Fairbanks reopening."""
import hashlib
import json
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor

from long_ratio_recovery import OpeningTrace, ROOT, controllers, np, run_case

CASE = "building_train_1/fairbanks_1"
STEPS = 2328  # January 1 06:00 to January 9 08:00
NAMES = ("ColdSeventhHour", "MeasuredHandlerSeventhHour")


def select_policy(name):
    parent = controllers()[NAMES[0]]
    if name == NAMES[0]:
        return parent

    class MeasuredHandlerSeventhHour(parent):
        """Defer a handler if its rooms can recover within the usual six hours."""
        def reset(self):
            super().reset()
            self.rate_samples = np.zeros(self.nz, dtype=int)
            self.warming_rate = np.zeros(self.nz)
            self.history = deque(maxlen=6)
            self.handler_decisions = []

        def _observe(self, reading):
            last_reading = self.seen
            record = self.applied[-2] if len(self.applied) >= 2 else None
            super()._observe(reading)
            if record is None or last_reading is None:
                return
            # The temperature sensor lags by one step. Align the heat command
            # with its reading and require 30 consecutive minutes of recovery.
            heating = (record[2] > 0) & (last_reading < self.comfort[0]) & ~np.bool_(record[3])
            self.history.append((last_reading.copy(), heating))
            if len(self.history) == 6 and self.k % 6 == 0:
                valid = np.logical_and.reduce([h for _, h in self.history])
                rate = (reading - self.history[0][0]) * 2.0
                first = self.rate_samples == 0
                self.warming_rate[valid] = np.where(first, rate, .75*self.warming_rate+.25*rate)[valid]
                self.rate_samples += valid

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now or not engaged or not self._long or not self.extended_window:
                return low, high, now, engaged
            idle_low = self.comfort[0] - self.SETBACK_COLD
            idle_high = self.comfort[1] + self.SETBACK_WARM
            for a, group in enumerate(self.members):
                if not group.size or not (np.any(low[group] != idle_low) or np.any(high[group] != idle_high)):
                    continue
                gap = self.comfort[0] - estimate[group]
                # Keep the parent's early start when a cold room has limited
                # history, had no net warming, or needs all six hours.
                risk = (gap > 0) & ((self.rate_samples[group] < 2) |
                                      (gap >= 6.0 * self.warming_rate[group]))
                # Preserve cooling requests in mixed heating/cooling handlers.
                defer = not np.any(risk) and not np.any(estimate[group] > self.comfort[1])
                self.handler_decisions.append((self.k, a, bool(defer),
                                               int(np.sum((gap>0) & (self.rate_samples[group]<2)))))
                if defer:
                    low[group], high[group] = idle_low, idle_high
            active = np.any(low != idle_low) or np.any(high != idle_high)
            return low, high, now, bool(active)

    return MeasuredHandlerSeventhHour


class CommandTrace(OpeningTrace):
    def initialize(self, env, policy, steps):
        super().initialize(env, policy, steps)
        self.policy = policy
        self.commands = []

    def record(self, i, env, info, action):
        super().record(i, env, info, action)
        digest = hashlib.sha256()
        for key in sorted(action):
            digest.update(np.asarray(action[key]).tobytes())
        self.commands.append(digest.digest())


def run(name):
    trace = CommandTrace()
    row = run_case(CASE, select_policy(name), STEPS, trace)
    assert row["steps"] == trace.n == STEPS and row["guarded"] == 0
    row.update(worst=trace.worst, openings=trace.events, occupancy_digest=trace.digest.hexdigest(),
               handler_decisions=getattr(trace.policy, "handler_decisions", []))
    return row, trace.commands


def building_eight():
    """Use the stored parent rollout; bound local compute for the late-month peak."""
    case = "building_train_8/fairbanks_8"
    output = ROOT / case / "8640"
    base = json.loads((output / "ColdSeventhHour.json").read_text())
    assert base["steps"] == 8640 and base["guarded"] == 0 and base["policy"] == NAMES[0]
    started = time.monotonic()

    class TimedTrace(OpeningTrace):
        def initialize(self, env, policy, steps):
            super().initialize(env, policy, steps)
            self.policy = policy

        def record(self, i, env, info, action):
            super().record(i, env, info, action)
            if i % 24 == 0 and time.monotonic()-started >= 300:
                raise TimeoutError("Building 8 reached its five-minute replay budget")

    trace = TimedTrace()
    try:
        row = run_case(case, select_policy(NAMES[1]), 8640, trace)
    except TimeoutError:
        row = dict(scenario=case, policy=NAMES[1], completed=False, steps=trace.n)
    else:
        assert row["steps"] == trace.n == 8640 and row["guarded"] == 0
        assert trace.digest.hexdigest() == base["occupancy_digest"]
        row["completed"] = True
    row.update(openings=trace.events, worst=trace.worst, handler_decisions=trace.policy.handler_decisions,
               seconds=time.monotonic()-started, occupancy_digest=trace.digest.hexdigest())
    path = output / ("MeasuredHandlerSeventhHour.json" if row["completed"] else "measured_handler_partial.json")
    path.write_text(json.dumps(row,indent=2),encoding="utf8")
    print("Building 8", row["steps"], row.get("score"), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--building-eight"]:
        building_eight()
        sys.exit()
    with ProcessPoolExecutor(2) as pool:
        (base, before), (candidate, after) = list(pool.map(run, NAMES))
    assert base["occupancy_digest"] == candidate["occupancy_digest"]
    result = dict(seed=42, baseline=base, candidate=candidate,
                  changed_command_steps=[i for i,(a,b) in enumerate(zip(before,after),1) if a != b])
    dest = ROOT / CASE / str(STEPS) / "measured_handler_pair.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result,indent=2), encoding="utf8")
    print("Score:",base["score"],candidate["score"],"changed steps:",len(result["changed_command_steps"]))
