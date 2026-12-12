"""Fixed 30-minute decisions for the offline boost experiment."""
import json
from pathlib import Path
import sys

import numpy as np


class BoostSelector:
    def __init__(self, arm, argument):
        self.arm = arm
        self.rng = np.random.default_rng(int(argument)) if arm == "H-020-collect" else None
        self.rows = []
        self.action = 1
        self.previous_cold = None
        if arm == "H-020":
            self.model = json.loads(Path(argument).read_text())

    def __call__(self, policy, obs, estimate, outside, pressure, hour, day):
        cold = float(max(0.0, (policy.comfort[0] - estimate).max()))
        slope = 0.0 if self.previous_cold is None else cold - self.previous_cold
        self.previous_cold = cold
        count = float(obs[policy.count_col]) if policy.count_col is not None else 0.0
        eligible = bool(policy.water_slot) and policy.heat_clock < 24 and policy.k < policy.boost_until
        state = [float(np.mean(outside)), cold, slope, float(policy._hours_to_start(hour, day)),
                 count, float(pressure), float(eligible)]
        probability = 1.0
        if policy.k % 6 == 0:
            self.action = 1
            if eligible and self.arm == "H-020-collect":
                self.action = int(self.rng.integers(2))
                probability = 0.5
            elif eligible:
                m = self.model
                z = (np.array(state) - m["mean"]) / m["scale"]
                supported = all(np.min(np.linalg.norm(np.asarray(points) - z, axis=1)) <= 3.0
                                for points in m["support"])
                if supported and np.r_[1., np.clip(z, -6., 6.)] @ m["actor"] < 0:
                    self.action = 0
        self.rows.append(dict(state=state, eligible=eligible, action=self.action, probability=probability))
        return (340.0, 350.0)[self.action]


def train(root):
    from scipy.optimize import minimize
    from scipy.special import expit

    states, actions, returns, future, alive = [], [], [], [], []
    supports = [[], []]
    counts = {}
    gamma = .95
    paths = sorted((root / "collect").glob("*/replay.json"))
    assert len(paths) == 4
    for path in paths:
        building = path.parent.name.split("-")[0]
        counts.setdefault(building, [0, 0])
        rows = json.loads(path.read_text())
        assert len(rows) == 1440
        for i in range(0, len(rows), 6):
            row = rows[i]
            a = row["action"]
            done = i + 6 == len(rows)
            states.append(row["state"])
            actions.append(a)
            returns.append(sum(x["reward"] for x in rows[i:i+6]))
            future.append(rows[i if done else i+6]["state"])
            alive.append(not done)
            if row["eligible"]:
                assert row["probability"] == .5
                applied = any(x["applied_340"] for x in rows[i:i+6]) if a == 0 else row["eligible"]
                if applied:
                    counts[building][a] += 1
                    supports[a].append(row["state"])
    covered = len(counts) == 2 and all(min(c) > 0 for c in counts.values()) and min(map(len, supports)) >= 20
    coverage = dict(by_building=counts, total=list(map(len, supports)), passed=covered)
    (root/"coverage.json").write_text(json.dumps(coverage, indent=2))
    print(coverage, flush=True)
    if not covered:
        return

    # Linear IQL: expectile value fit, fitted Q backup, weighted discrete actor.
    mean = np.mean(states, axis=0)
    scale = np.maximum(np.std(states, axis=0), .001)

    def features(values):
        z = np.clip((np.asarray(values) - mean)/scale, -6., 6.)
        return np.column_stack([np.ones(len(z)), z])

    x, nx = features(states), features(future)
    a, r, mask = map(np.asarray, (actions, returns, alive))
    q = np.zeros(len(x))
    v = np.zeros(x.shape[1])
    ridge = .01 * np.eye(x.shape[1])
    for _ in range(75):
        for _ in range(5):
            weight = np.where(q >= x @ v, .7, .3)
            v = np.linalg.solve(x.T @ (weight[:, None]*x) + ridge, x.T @ (weight*q))
        y = r + gamma * mask * (nx @ v)
        for action in (0, 1):
            idx = a == action
            xa = x[idx]
            w = np.linalg.solve(xa.T @ xa + ridge, xa.T @ y[idx])
            q[idx] = xa @ w
    eligible = np.asarray(states)[:, -1] > 0
    weights = np.exp(np.clip(3*(q-x @ v), -5, 5))[eligible]
    xe, ae = x[eligible], a[eligible]

    def loss(w):
        z = xe @ w
        return (float(np.mean(weights * (np.logaddexp(0, z) - ae*z)) + .001*(w@w)),
                xe.T @ (weights * (expit(z)-ae))/len(z) + .002*w)

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="BFGS")
    assert fit.success and np.isfinite(fit.x).all(), fit.message
    model = dict(mean=mean.tolist(), scale=scale.tolist(), actor=fit.x.tolist(),
                 support=[((np.array(p)-mean)/scale).tolist() for p in supports],
                 gamma=gamma, expectile=.7)
    (root/"model.json").write_text(json.dumps(model, indent=2))


if __name__ == "__main__":
    train(Path(sys.argv[1]))
