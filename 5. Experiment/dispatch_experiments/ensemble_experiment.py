"""Small-set 30-day (8640-step) benchmark & ensemble test: CtrlY / ApexCrown + TripleCombinedV2Safe."""
from __future__ import annotations

import argparse
import ast
import base64
import json
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
KAGGLE_ROOT = EXP_DIR.parents[1]
MPC_NB = KAGGLE_ROOT / "1. Baselines" / "MPC_Residual Ensemble.ipynb"
MOD_CACHE = EXP_DIR / "_apexcrown_modules"

if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import combined_experiments as ce  # noqa: E402

SMALL_4_CASES = [
    "building_train_1/fairbanks_1",
    "building_train_1/atlanta_2",
    "building_train_4/phoenix_8",
    "building_train_7/atlanta_8",
]


def ensure_apexcrown_modules() -> Path:
    """Unpack CtrlW/X/Y + wu_core + ApexCrownPolicy from MPC_Residual Ensemble.ipynb once."""
    if not (MOD_CACHE / "ctrl_y.py").exists() or not (MOD_CACHE / "apex_crown.py").exists():
        MOD_CACHE.mkdir(parents=True, exist_ok=True)
        nb = json.loads(MPC_NB.read_text(encoding="utf-8"))
        cell1 = "".join(nb["cells"][1]["source"])
        cell3 = "".join(nb["cells"][3]["source"])
        tree = ast.parse(cell1)
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "MODULE_SOURCES":
                        ms = ast.literal_eval(node.value)
                        for name, val in ms.items():
                            b64 = val[0] if isinstance(val, tuple) else val
                            raw = zlib.decompress(base64.b64decode(b64)).decode("utf-8")
                            (MOD_CACHE / f"{name}.py").write_text(raw, encoding="utf-8")
        # Strip kaggle_evaluation import so apex_crown.py imports cleanly in local simulator
        cell3_clean = cell3.replace(
            "from kaggle_evaluation import smart_buildings_inference_server",
            "# kaggle_evaluation omitted for local simulation",
        )
        (MOD_CACHE / "apex_crown.py").write_text(cell3_clean, encoding="utf-8")
    if str(MOD_CACHE) not in sys.path:
        sys.path.insert(0, str(MOD_CACHE))
    return MOD_CACHE


def build_ensemble_policies():
    ensure_apexcrown_modules()
    from ctrl_y import CtrlY
    from apex_crown import ApexCrownPolicy

    base = ce.build_policies()
    TripleCombinedV2Safe = base["TripleCombinedV2Safe"]

    class WrappedPolicy:
        """Thin adapter so CtrlY / ApexCrownPolicy match run_case's .stats & STEP_SECONDS interface."""
        _inner_cls = None
        STEP_SECONDS = 300.0

        def __init__(self, building_meta_data, action_spec=None):
            self._inner = self._inner_cls(building_meta_data, action_spec)
            self.stats = {"guarded_steps": 0}
            c_spec = action_spec["continuous_action"]
            d_spec = action_spec["discrete_action"]
            self._c_lo = np.asarray(c_spec.low, dtype=np.float64)
            self._c_hi = np.asarray(c_spec.high, dtype=np.float64)
            self._d_lo = np.asarray(d_spec.low, dtype=np.float64)
            self._d_hi = np.asarray(d_spec.high, dtype=np.float64)

        def get_action(self, obs):
            act = self._inner.get_action(obs)
            c = np.clip(np.nan_to_num(np.asarray(act["continuous_action"], dtype=np.float64), nan=0.0), self._c_lo, self._c_hi).astype(np.float32)
            d = np.clip(np.rint(np.nan_to_num(np.asarray(act["discrete_action"], dtype=np.float64), nan=1.0)), self._d_lo, self._d_hi).astype(np.int32)
            return {"continuous_action": c, "discrete_action": d}

    class CtrlYPolicy(WrappedPolicy):
        _inner_cls = CtrlY

    class ApexCrownLocal(WrappedPolicy):
        _inner_cls = ApexCrownPolicy

    class _ApexEarlierStartInner(ApexCrownPolicy):
        """Exact GroupPolicy(ApexCrownPolicy) from Beginner Friendly _ earlier start.ipynb."""
        LONG_MAX_LEAD_H = 6.0
        LONG_SAFETY = 1.0

        def reset(self):
            super().reset()
            self._ll_on = False

        def _long_setback_band(self, obs, low, temperature):
            saved = (self.y_max_lead_hours, self.y_window_hours, self.y_safety)
            self.y_max_lead_hours = max(self.y_max_lead_hours, self.LONG_MAX_LEAD_H)
            self.y_window_hours = max(self.y_window_hours, self.LONG_MAX_LEAD_H)
            self.y_safety = max(self.y_safety, self.LONG_SAFETY)
            try:
                return super()._lead_band(obs, low, temperature)
            finally:
                self.y_max_lead_hours, self.y_window_hours, self.y_safety = saved

        def _lead_band(self, obs, low, temperature):
            long_setback = self.step_count - self._last_occupied_step > self.night_lift_long_steps
            remaining = (self.start_hour - self._hour(obs)) % 24.0
            if not long_setback or remaining > self.LONG_MAX_LEAD_H or not self._comfort_day(obs, False):
                self._ll_on = False
                return super()._lead_band(obs, low, temperature)
            if not self._ll_on:
                out = self._group_outside(obs)
                target = self.comfort_band[0] + float(self.parameters["comfort_margin"]) + self.y_target_margin_K
                cap_old = int(self.y_max_lead_hours * 12.0) + 1
                for i, group in enumerate(self.groups):
                    if not group.size or not self._ready(i):
                        continue
                    if self._y_started is not None and self._y_started[i]:
                        continue
                    if self._lead_steps(i, self._gmean(temperature, i), out[i], target, cap_old) >= cap_old:
                        self._ll_on = True
                        break
            if self._ll_on:
                return self._long_setback_band(obs, low, temperature)
            return super()._lead_band(obs, low, temperature)

    class ApexEarlierStart(WrappedPolicy):
        _inner_cls = _ApexEarlierStartInner

    class EpisodeSelectorV2Safe:
        """One-decision contextual-bandit ensemble:
        outdoor_K <= 276.0 K -> ApexEarlierStart, else -> TripleCombinedV2Safe.
        """
        STEP_SECONDS = 300.0
        THRESHOLD_K = 276.0

        def __init__(self, building_meta_data, action_spec=None):
            self._meta = building_meta_data
            self._spec = action_spec
            self._cold = ApexEarlierStart(building_meta_data, action_spec)
            self._controller = None
            self.selected = None
            self.stats = {"guarded_steps": 0}

        def get_action(self, obs):
            if self._controller is None:
                flat = np.asarray(obs, dtype=float).reshape(-1)
                inner = self._cold._inner
                temps = [
                    inner._temperature(flat, idx, "outside_air_temperature_sensor", np.nan)
                    for idx in inner.outside_obs if idx is not None and np.isfinite(flat[idx])
                ]
                outdoor_k = float(np.median(temps)) if temps else np.nan
                if not np.isfinite(outdoor_k) or outdoor_k <= self.THRESHOLD_K:
                    self.selected = "earlier"
                    self._controller = self._cold
                else:
                    self.selected = "v2safe"
                    self._controller = TripleCombinedV2Safe(self._meta, self._spec)
            act = self._controller.get_action(obs)
            self.stats["guarded_steps"] = self._controller.stats.get("guarded_steps", 0)
            return act

    class Ensemble_PredBlend(TripleCombinedV2Safe):
        """Model-level thermal prediction ensemble:
        Blends TripleCombinedV2Safe's online heat-balance free-drift with CtrlY/wu_core's
        geometry + 2-member residual MLP free-drift using per-zone online inverse-MSE weights,
        while keeping V2Safe's unified physically-consistent MPC dispatch.
        """

        def __init__(self, building_meta_data, action_spec=None):
            self._wu = CtrlY(building_meta_data, action_spec)
            super().__init__(building_meta_data, action_spec)

        def reset(self):
            super().reset()
            self._wu.reset()
            self._ema_err_v2 = np.full(self.nz, 0.05, dtype=float)
            self._ema_err_wu = np.full(self.nz, 0.05, dtype=float)
            self._prev_pred_v2 = None
            self._prev_pred_wu = None
            self._wu_free_now = np.zeros(self.nz, dtype=float)
            self._w_wu = np.zeros(self.nz, dtype=float)
            self._ens_obs = None

        def _decide(self, obs):
            self._ens_obs = np.asarray(obs, dtype=float).reshape(-1)
            observed = self._zone_temperatures(self._ens_obs)
            # Update online prediction MSE from 1-step-delayed predictions
            if self._prev_pred_v2 is not None and self._prev_pred_wu is not None:
                e_v2 = np.minimum((observed - self._prev_pred_v2) ** 2, 4.0)
                e_wu = np.minimum((observed - self._prev_pred_wu) ** 2, 4.0)
                self._ema_err_v2 = 0.95 * self._ema_err_v2 + 0.05 * e_v2
                self._ema_err_wu = 0.95 * self._ema_err_wu + 0.05 * e_wu
                if self.k >= 12:
                    self._w_wu = np.clip(
                        self._ema_err_v2 / (self._ema_err_wu + self._ema_err_v2 + 1e-6),
                        0.0,
                        0.50,
                    )

            # Keep shadow CtrlY/wu_core thermal learner synced with actual observations
            wu = self._wu
            wu._r2_obs = self._ens_obs
            if wu.slow_temperature is None:
                wu.slow_temperature = observed.copy()
            wu._learn(observed)
            out_ahu = np.array([
                self._kelvin(self._ens_obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                for c in self.outside_col
            ])
            outside_z = out_ahu[self.zone_ahu] if len(out_ahu) else np.full(self.nz, 290.0)
            mode = bool(self._ens_obs[self.now_col] > 0.5) if self.now_col is not None else True

            # Estimate current 1-step-ahead temperature for wu_core free-drift
            temp_est = observed.copy()
            if wu.history:
                last = wu.history[-1]
                d_prev = wu._free_drift(observed, last["outside"], last["mode"])
                g_wu = wu.theta[:, 5] / 1000.0
                temp_est = (observed + d_prev + g_wu * (last["conductance"] * last["supply"] + last["reheat"])) / (
                    1.0 + g_wu * last["conductance"]
                )
                temp_est = np.clip(temp_est, observed - 8.0, observed + 8.0)
            self._wu_free_now = np.clip(wu._free_drift(temp_est, outside_z, mode), -4.0, 4.0)

            action = super()._decide(obs)

            # Record executed plant action into shadow wu_core history & store 1-step predictions
            if self.applied:
                rec = self.applied[-1]
                cond, sup, heat, rec_mode = np.asarray(rec[0]), np.asarray(rec[1]), np.asarray(rec[2]), bool(rec[3])
                wu.history.append({
                    "conductance": cond.copy(),
                    "supply": sup.copy(),
                    "reheat": heat.copy(),
                    "outside": outside_z.copy(),
                    "mode": rec_mode,
                })
                if len(wu.history) > 8:
                    wu.history.popleft()
                wu.step_count += 1
                # Store next-step predictions from observed (matching 1-step delay)
                g_wu = wu.theta[:, 5] / 1000.0
                d_wu = wu._free_drift(observed, outside_z, rec_mode)
                self._prev_pred_wu = (observed + d_wu + g_wu * (cond * sup + heat)) / (1.0 + g_wu * cond)
                self._prev_pred_v2 = self._step_model(observed, rec, self._mode_load(rec_mode))
            return action

        def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
            gain = self.gain[group]
            tie = self.coupling[group]
            v2_float = (temp + gain * (load + tie * mass)) / (1.0 + gain * tie)
            v2_free = v2_float - temp
            wu_free = self._wu_free_now[group]
            w = self._w_wu[group]
            # Convert blended free-drift back into equivalent load term
            delta_free = np.clip(wu_free - v2_free, -1.5, 1.5)
            load_ens = load + w * delta_free * (1.0 + gain * tie) / np.maximum(gain, 1e-9)
            return super()._dispatch(group, temp, low, high, load_ens, mass, outside, water, max_flow, engaged)

    return {
        "HeatingEconomy": base["HeatingEconomy"],
        "TripleCombinedV2Safe": TripleCombinedV2Safe,
        "CtrlYPolicy": CtrlYPolicy,
        "ApexCrownLocal": ApexCrownLocal,
        "ApexEarlierStart": ApexEarlierStart,
        "EpisodeSelectorV2Safe": EpisodeSelectorV2Safe,
        "Ensemble_PredBlend": Ensemble_PredBlend,
    }


def evaluate_job(job):
    case, steps, policy_name = job
    dest = ce.OUTPUT / case / str(steps) / f"{policy_name}.json"
    if dest.exists():
        existing = json.loads(dest.read_text(encoding="utf-8"))
        if existing.get("steps") == steps and existing.get("guarded") == 0:
            return existing
    policies = build_ensemble_policies()
    row = ce.run_case(case, policies[policy_name], steps)
    assert row["steps"] == steps and row["guarded"] == 0 and row["components"] is not None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(f"{case} | {policy_name} | reward={row['reward']:.4f} | pdh={row['person_degree_hours']:.4f}", flush=True)
    return row


def summarize(cases, policies, steps):
    rows = {}
    for c in cases:
        for p in policies:
            f = ce.OUTPUT / c / str(steps) / f"{p}.json"
            if f.exists():
                rows[(c, p)] = json.loads(f.read_text(encoding="utf-8"))
    he_sc = mean(rows[(c, "HeatingEconomy")]["score"] for c in cases)
    print(f"\n=== SUMMARY ({len(cases)} scenarios, {steps} steps) ===")
    for p in policies:
        if not all((c, p) in rows for c in cases):
            continue
        rs = [rows[(c, p)] for c in cases]
        sc = mean(r["score"] for r in rs)
        rew = sum(r["reward"] for r in rs)
        pdh = sum(r["person_degree_hours"] for r in rs)
        reg = sum(r["components"]["normalized_productivity_regret"] for r in rs)
        elec = sum(r["components"]["electricity_energy_cost"] for r in rs)
        gas = sum(r["components"]["natural_gas_energy_cost"] for r in rs)
        print(f"  {p:24s} | rew={rew:9.4f} | sc={sc:.6f} | vs_HE={(1-sc/he_sc)*100:+.3f}% | PDH={pdh:6.2f} | elec={elec:7.2f} | gas={gas:8.2f} | reg={reg:8.4f}")
    print("\n=== PER-SCENARIO REWARDS ===")
    for c in cases:
        parts = [f"{p}={rows[(c,p)]['reward']:.4f}" for p in policies if (c, p) in rows]
        print(f"  {c:32s} | " + " | ".join(parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--policies", nargs="+", default=["CtrlYPolicy", "ApexCrownLocal"])
    parser.add_argument("--cases", nargs="+", default=SMALL_4_CASES)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

    ensure_apexcrown_modules()
    if not args.summary_only:
        jobs = [(c, args.steps, p) for p in args.policies for c in args.cases]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(evaluate_job, jobs))
    summarize(args.cases, ["HeatingEconomy", "TripleCombinedV2Safe"] + args.policies, args.steps)
