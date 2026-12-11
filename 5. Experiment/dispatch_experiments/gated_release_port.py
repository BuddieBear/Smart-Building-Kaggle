"""Port of cpu-b Layer 5 (LeaveTracker + 250-tree GBDT GatedRelease) onto SCE_ArrivalCap_DualZero_S0."""

from __future__ import annotations

import base64
import gzip
import json
import pathlib
import re
import numpy as np

import breakthrough_experiments as be
import competitor_ports as cp


SCE_ArrivalCap_DualZero_S0 = be.build_policies()["SCE_ArrivalCap_DualZero_S0"]
Port_SafeStack = cp.build_policies()["Port_SafeStack"]

CPUB_NB = pathlib.Path(__file__).resolve().parents[2] / "1. Baselines" / "smart-buildings-cpu-b-occupancy-explained.ipynb"


def _load_gate(text: str) -> dict:
    m = json.loads(text)
    for t in m["trees"]:
        for k in ("feature", "left", "right"):
            t[k] = np.asarray(t[k], dtype=int)
        for k in ("threshold", "value"):
            t[k] = np.asarray(t[k], dtype=float)
        for k in ("leaf", "nan_left"):
            t[k] = np.asarray(t[k], dtype=bool)
    m["medians"] = np.asarray(m["medians"], dtype=float)
    return m


def _gate_predict(m: dict, X) -> np.ndarray:
    X = np.asarray(X, dtype=float).reshape(-1, len(m["features"]))
    X = np.where(np.isnan(X), m["medians"], X)
    raw = np.full(len(X), m["baseline"], dtype=float)
    rows = np.arange(len(X))
    for t in m["trees"]:
        idx = np.zeros(len(X), dtype=int)
        for _ in range(16):
            leaf = t["leaf"][idx]
            if leaf.all():
                break
            go_left = X[rows, t["feature"][idx]] <= t["threshold"][idx]
            idx = np.where(leaf, idx, np.where(go_left, t["left"][idx], t["right"][idx]))
        raw += t["value"][idx]
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -40.0, 40.0)))


def _extract_cpub_gate() -> dict:
    nb = json.loads(CPUB_NB.read_bytes())
    src16 = "".join(nb["cells"][16]["source"])
    m = re.search(r"base64\.b64decode\('([^']+)'\)", src16)
    if not m:
        raise RuntimeError("Could not locate base64 GATE payload in cpu-b notebook.")
    raw = gzip.decompress(base64.b64decode(m.group(1))).decode("utf-8")
    return _load_gate(raw)


GATE = _extract_cpub_gate()


class LeaveTracker:
    """cpu-b Layer 4 departure tracker with dual-error scoring and runner-up gap."""

    def __init__(self, n: int, threshold: float, gap: float, noise_rate: float = 0.01):
        self.cap = np.full(n, 2.0)
        self.threshold, self.gap, self.noise_rate = float(threshold), float(gap), float(noise_rate)
        self.noise, self.noise2 = np.full(n, np.nan), np.full(n, np.nan)
        self.left = np.zeros(n)
        self.empty = np.zeros(n, dtype=bool)
        self.prev_err = self.prev_err2 = self.prev_count = self.pending = None
        self.on_departure = None

    def _assign(self, err, k, base, cand, err2, base2):
        if len(cand) <= k:
            return []
        score = -(err[cand] - base[cand]) / np.maximum(self.noise[cand] * 1.25, 1e-6)
        if err2 is not None and base2 is not None:
            score2 = -(err2[cand] - base2[cand]) / np.maximum(self.noise2[cand] * 1.25, 1e-6)
            score = (score + score2) / np.sqrt(2.0)
        order = np.argsort(-score)
        picks = [(cand[order[j]], score[order[j]], score[order[j]] - score[order[k]]) for j in range(k)]
        picks = [x for x in picks if x[1] >= self.threshold and x[2] >= self.gap]
        if self.on_departure is not None:
            self.on_departure(self, err, k, base, cand, err2, base2, picks)
        return picks

    def update(self, err, count, now, err2):
        if self.prev_err is not None and now:
            change = np.abs(err - self.prev_err)
            self.noise = np.where(
                np.isnan(self.noise), change, (1.0 - self.noise_rate) * self.noise + self.noise_rate * change
            )
            if self.prev_err2 is not None:
                change2 = np.abs(err2 - self.prev_err2)
                self.noise2 = np.where(
                    np.isnan(self.noise2), change2, (1.0 - self.noise_rate) * self.noise2 + self.noise_rate * change2
                )
        if self.pending is not None and now:
            k, base, sign, base2 = self.pending
            if sign < 0:
                for z, _, _ in self._assign(err, k, base, np.flatnonzero(~self.empty), err2, base2):
                    self.left[z] += 1
                    self.empty[z] = self.left[z] >= self.cap[z]
        self.pending = None
        if not now:
            self.left[:], self.empty[:] = 0, False
        elif self.prev_count is not None and self.prev_err is not None and abs(count - self.prev_count) > 0.5:
            self.pending = (
                int(round(abs(count - self.prev_count))),
                0.5 * (self.prev_err + err),
                1 if count > self.prev_count else -1,
                None if self.prev_err2 is None else 0.5 * (self.prev_err2 + err2),
            )
        self.prev_err, self.prev_count, self.prev_err2 = err, count, err2
        return self.empty


class CpuBGatedReleaseMixin:
    """Port of cpu-b Layer 5 calibrated 250-tree GBDT departure confidence gate."""

    COOL_P = 0.987
    HEAT_P = 0.93
    HEAT_K = 1.0
    COOL_K = 10.0
    GATE_THRESH = 2.0
    GATE_GAP = 0.5

    def reset(self):
        super().reset()
        self._gr_tracker = LeaveTracker(self.nz, self.GATE_THRESH, self.GATE_GAP)
        self._gr_tracker.on_departure = self._gr_on_departure
        self._gr_p = np.zeros(self.nz, dtype=float)
        self._gr_onset = np.full(self.nz, -10 ** 6, dtype=int)
        self._gr_prev_flags = np.zeros(self.nz, dtype=bool)
        self._gr_t = 0
        self._gr_count = 0.0
        self._gr_max_count = 0.0
        self._gr_now = False
        self._gr_hour = np.nan
        self._gr_outside = np.nan
        self._gr_T = None
        self._gr_zone_watts = np.zeros(self.nz, dtype=float)
        self.gr_gate_errors = 0
        self.gr_cool_steps = 0
        self.gr_heat_steps = 0

    def _decide(self, obs):
        arr = np.asarray(obs, dtype=float).reshape(-1)
        hour, _ = self._clock(obs)
        self._gr_hour = float(hour)
        self._gr_now = (
            bool(arr[self.now_col] > 0.5)
            if self.now_col is not None
            else (self.day_start <= hour < self.day_end)
        )
        if self.count_col is not None and np.isfinite(arr[self.count_col]):
            self._gr_count = float(arr[self.count_col])
            self._gr_max_count = max(self._gr_max_count, self._gr_count)
        if self._gr_max_count > 0.0:
            self._gr_tracker.cap[:] = max(1.0, float(np.ceil(self._gr_max_count / self.nz - 0.3)))
        if not self._gr_now:
            self._gr_p.fill(0.0)
        temps = [
            self._kelvin(arr[c], "outside_air_temperature_sensor", np.nan)
            for c in self.outside_col if c is not None
        ]
        temps = [t for t in temps if np.isfinite(t)]
        self._gr_outside = float(np.mean(temps)) if temps else np.nan

        action = super()._decide(obs)
        flags = self._gr_tracker.empty.copy()
        self._gr_onset[flags & ~self._gr_prev_flags] = self._gr_t
        self._gr_prev_flags = flags
        self._gr_t += 1
        return action

    def _observe(self, reading):
        T_obs = np.asarray(reading, dtype=float)
        self._gr_T = T_obs.copy()
        if self.seen is not None and len(self.applied) > 0:
            rec = self.applied[-1]
            pred = self._step_model(self.seen, rec, self._mode_load(rec[3]))
            err = T_obs - pred
            err2 = T_obs - self.seen
            cond = rec[0]
            sup = rec[1]
            out = self._gr_outside if np.isfinite(self._gr_outside) else 293.15
            flow = cond / self.AIR_WK
            for group in self.members:
                f_g = flow[group]
                if f_g.sum() > 0:
                    inside = float(np.average(T_obs[group], weights=self.area[group]))
                    mixed = 0.5 * inside + 0.5 * out
                    fan = float(f_g.sum()) * 400.0 * 1.5 / self.FAN_EFFICIENCY
                    chiller = float(f_g.sum()) * self.AIR_WK * max(mixed - float(np.mean(sup[group])), 0.0) / self.COOLING_COP
                    self._gr_zone_watts[group] = (fan + chiller) * (f_g / f_g.sum())
                else:
                    self._gr_zone_watts[group] = 0.0
        else:
            err = np.zeros(self.nz, dtype=float)
            err2 = np.zeros(self.nz, dtype=float)

        self._gr_tracker.update(err, self._gr_count, self._gr_now, err2)
        super()._observe(reading)

    def _gr_on_departure(self, tr, err, k, base, cand, err2, base2, picks):
        if self._gr_T is None:
            return
        try:
            rows = self._gr_features_at_departure(tr, err, k, base, cand, err2, base2)
        except Exception:
            self.gr_gate_errors += 1
            return
        by_zone = {r["zone"]: r for r in rows}
        for z, _, _ in picks:
            z = int(z)
            if tr.left[z] + 1 >= tr.cap[z] and z in by_zone:
                r = dict(by_zone[z])
                r["share_present"] = r["count"] / max(r["max_count"], 1.0)
                self._gr_p[z] = float(_gate_predict(GATE, [[r[f] for f in GATE["features"]]])[0])

    def _gr_features_at_departure(self, tr, err, k, base, cand, err2, base2):
        s1 = -(err[cand] - base[cand]) / np.maximum(tr.noise[cand] * 1.25, 1e-6)
        s2 = np.full(len(cand), np.nan)
        score = s1
        if err2 is not None and base2 is not None:
            s2 = -(err2[cand] - base2[cand]) / np.maximum(tr.noise2[cand] * 1.25, 1e-6)
            score = (s1 + s2) / np.sqrt(2.0)
        order = np.argsort(-score)
        ref = score[order[k]]
        ahu = np.asarray(self.zone_ahu)
        T = self._gr_T
        lo_c, hi_c = float(self.comfort[0]), float(self.comfort[1])
        last = self.applied[-1] if len(self.applied) > 0 else None
        t = self._gr_t
        new3 = (t - self._gr_onset) <= 3
        out = self._gr_outside
        rows = []
        for j in range(min(len(cand), max(3, k + 2))):
            i = order[j]
            z = int(cand[i])
            same = (ahu == ahu[z]) & (np.arange(self.nz) != z)
            rows.append(
                dict(
                    zone=z,
                    hour=self._gr_hour,
                    k=int(k),
                    rank=j,
                    score=float(score[i]),
                    s_err=float(s1[i]),
                    s_dT=float(s2[i]),
                    lead=float(score[i] - ref),
                    left=float(tr.left[z]),
                    cap=float(tr.cap[z]),
                    n_cand=int(len(cand)),
                    d_hi=float(T[z] - hi_c),
                    d_lo=float(T[z] - lo_c),
                    reheat_w=float(last[2][z]) if last is not None else np.nan,
                    cond=float(last[0][z]) if last is not None else np.nan,
                    zone_w=float(self._gr_zone_watts[z]),
                    noise=float(tr.noise[z]),
                    noise2=float(tr.noise2[z]),
                    ahu_flagged=int(tr.empty[same].sum()),
                    ahu_new3=int((new3 & same).sum()),
                    bld_new3=int(new3.sum()),
                    since_ahu=int(min(t - self._gr_onset[same].max(), 10 ** 4)) if same.any() else 10 ** 4,
                    count=float(self._gr_count),
                    max_count=float(self._gr_max_count),
                    outside=out,
                )
            )
        return rows

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if now and engaged and not getattr(self, "day_off", False) and self._gr_tracker.empty.any():
            unrel = (~self.released) & (~getattr(self, "_az_rel", np.zeros(self.nz, dtype=bool)))
            p = np.where(self._gr_tracker.empty & unrel, self._gr_p, 0.0)
            cool_m = p >= self.COOL_P
            heat_m = p >= self.HEAT_P
            if np.any(cool_m):
                self.gr_cool_steps += int(np.sum(cool_m))
                high = np.where(cool_m, np.maximum(high, self.comfort[1] + self.COOL_K), high)
            if np.any(heat_m):
                self.gr_heat_steps += int(np.sum(heat_m))
                low = np.where(heat_m, np.minimum(low, low - self.HEAT_K), low)
        return low, high, now, engaged


class SCE_GatedRelease(CpuBGatedReleaseMixin, SCE_ArrivalCap_DualZero_S0):
    COOL_P = 0.987
    HEAT_P = 0.93
    HEAT_K = 1.0


class SCE_GatedRelease_Strict(CpuBGatedReleaseMixin, SCE_ArrivalCap_DualZero_S0):
    COOL_P = 0.992
    HEAT_P = 0.96
    HEAT_K = 1.0


class SCE_GatedRelease_Heat2K(CpuBGatedReleaseMixin, SCE_ArrivalCap_DualZero_S0):
    COOL_P = 0.987
    HEAT_P = 0.95
    HEAT_K = 2.0


class SafeStack_GatedRelease(CpuBGatedReleaseMixin, Port_SafeStack):
    COOL_P = 0.987
    HEAT_P = 0.93
    HEAT_K = 1.0


def build_policies() -> dict[str, type]:
    return {
        "SCE_GatedRelease": SCE_GatedRelease,
        "SCE_GatedRelease_Strict": SCE_GatedRelease_Strict,
        "SCE_GatedRelease_Heat2K": SCE_GatedRelease_Heat2K,
        "SafeStack_GatedRelease": SafeStack_GatedRelease,
    }
