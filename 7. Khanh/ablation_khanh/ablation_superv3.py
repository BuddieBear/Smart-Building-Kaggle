"""Ablation of V2CD_SuperV3 (CD_Super, public LB 0.00923) on a fixed subset of Dang's 288-case set.

Each variant removes exactly ONE mixin from V2CD_SuperV3; reference policies show where the
lineage started. Every (case, policy) result is cached as JSON, so the run can be stopped and
resumed: finished runs are skipped.

Usage (from any folder, with the mpc_offline_rl venv python):
  python ablation_superv3.py --smoke            # 300 steps x 2 cases x all policies (checks code)
  python -X utf8 ablation_superv3.py                 # tonight: 8640 steps x 12 cases x 7 policies, 4 workers
  python -X utf8 ablation_superv3.py --set sub36     # later: the other 24 cases (finished ones are skipped)
  python ablation_superv3.py --summary          # print the summary table from cached results
"""
import argparse
import numpy as np
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
BTL = HERE.parent
EXP = BTL / "SBK-DungPC" / "5. Experiment" / "dispatch_experiments"
L288 = BTL / "local-test-288" / "local-test-288"
OUT = HERE / "results"

BUILDINGS = ["building_train_1", "building_train_2", "building_train_4",
             "building_train_5", "building_train_7", "building_train_8"]
WEATHERS = ["atlanta", "denver", "fairbanks", "minneapolis", "phoenix", "singapore"]


def subset36():
    """6 buildings x 6 climates, one 30-day window each; windows rotate so all 8 are used."""
    cases = []
    for bi, b in enumerate(BUILDINGS):
        for wi, w in enumerate(WEATHERS):
            k = (bi * len(WEATHERS) + wi) % 8 + 1
            cases.append(f"l288/{b}/{w}_{k}")
    return cases


def subset12():
    """Balanced 12-case slice of subset36: every building twice, every climate twice."""
    s36 = subset36()
    return [s36[bi * 6 + (2 * bi + j) % 6] for bi in range(6) for j in range(2)]


def fresh_panel(split):
    """Dung's 6x6 fresh panel (new generated buildings): split = training or validation.
    validation = 6 unseen buildings x {minneapolis, denver, singapore} blends."""
    m = json.loads((EXP / "fresh_panel_dec09" / "manifest_6x6.json").read_text(encoding="utf-8"))
    return [f"fp/{c}" for c in m["splits"][split]["cases"]]


def fix_l288_paths():
    """config.gin in the 288 set holds absolute paths of whoever generated it; point them here."""
    import re
    root = L288.as_posix()
    pat = re.compile(r'^((?:floor_plan_filepath|zone_map_filepath|metrics_path) = ")[^"]*?local-test-288/local-test-288/', re.M)
    n = 0
    for g in L288.glob("*/*/config.gin"):
        s = g.read_text(encoding="utf-8").replace("\\", "/")
        new = pat.sub(lambda m: m.group(1) + root + "/", s)
        if new != s:
            g.write_text(new, encoding="utf-8")
            n += 1
    return n


def all288():
    return [f"l288/{b}/{w}_{k}" for b in BUILDINGS for w in WEATHERS for k in range(1, 9)]


# Order matters for the summary table.
MIXINS = {
    "no_FlowResetIdleFix": "FlowResetIdleFixMixin",          # fix: 05:55 premature AHU shutoff
    "no_LearnedDeparture": "SafeLearnedDepCleanCoilMixin",    # learned departure/arrival signature
    "no_DeepTank": "DeepTankFullWarmMixin",                   # deeper empty setback + tank cooldown
    "no_PerAHULead": "PerAHULeadHotV3Mixin",                  # per-AHU morning lead + hot tuning
    "no_CleanMax": "CleanMaxWideGainMixin",                   # CleanDrift occupancy sensing family
}
REFERENCES = ["V2Safe_CleanDrift", "TripleCombinedV2Safe", "HeatBalance_nmindui"]


def _imports():
    if str(EXP) not in sys.path:
        sys.path.insert(0, str(EXP))
    import combined_experiments as ce
    import cold_shoulder_experiments as cse

    original = ce._scenario_dir

    def scenario_dir(case):
        if case.startswith("l288/"):
            return L288 / case.removeprefix("l288/")
        if case.startswith("fp/"):
            return EXP / "fresh_panel_dec09" / case.removeprefix("fp/")
        return original(case)

    ce._scenario_dir = scenario_dir
    return ce, cse


class AdaptiveLeadCapMixin:
    """Khanh 10/12. Diagnosis of the worst cold cases (973200 Minneapolis, train_2 Fairbanks):
    at opening the reheat valves, dampers and boiler water are all at maximum, yet rooms stay cold until
    noon; heating restarts only ~3 h before opening because weekday preheat is capped at LEAD_MAX_HOURS = 3.
    Here the cap adapts per building: each morning, 15 min after opening, if some zone is still more than
    MISS_K below the heating comfort bound, the cap grows by CAP_STEP (up to CAP_MAX); on mornings with no
    miss it decays back toward the original 3 h. Exact no-op for buildings that never miss by MISS_K."""
    CAP_MIN = 3.0
    CAP_MAX = 6.0
    CAP_STEP = 0.5
    CAP_DECAY = 0.1
    MISS_K = 0.5

    def reset(self):
        super().reset()
        self.LEAD_MAX_HOURS = self.CAP_MIN
        self._cap_checked = False
        self._cap_was_now = False

    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        if now and not self._cap_was_now:
            self._cap_checked = False
        self._cap_was_now = now
        if now and not self._cap_checked and (hour - self.day_start) % 24.0 >= 0.25:
            self._cap_checked = True
            miss = float(np.max(self.comfort[0] - estimate))
            if miss > self.MISS_K:
                self.LEAD_MAX_HOURS = min(self.CAP_MAX, self.LEAD_MAX_HOURS + self.CAP_STEP)
            elif miss <= 0.0:
                self.LEAD_MAX_HOURS = max(self.CAP_MIN, self.LEAD_MAX_HOURS - self.CAP_DECAY)
            self.stats["lead_cap_max"] = max(self.stats.get("lead_cap_max", 0.0), self.LEAD_MAX_HOURS)
        return super()._targets(obs, estimate, hour, day)


def build_policies():
    ce, cse = _imports()
    cold = cse.build_cold_policies()
    hot = cse.hce.build_hot_policies()
    full = cold["V2CD_SuperV3"]
    pols = {"Full_SuperV3": full}
    for label, mixin_name in MIXINS.items():
        bases = tuple(b for b in full.__bases__ if b.__name__ != mixin_name)
        assert len(bases) == len(full.__bases__) - 1, (label, [b.__name__ for b in full.__bases__])
        pols[label] = type(f"SuperV3_{label}", bases, {})
    pols["Full_AdaptiveCap"] = type("SuperV3_AdaptiveCap", (AdaptiveLeadCapMixin, full), {})
    pols["V2Safe_CleanDrift"] = hot["V2Safe_CleanDrift"]
    pols["TripleCombinedV2Safe"] = hot["TripleCombinedV2Safe"]
    pols["HeatBalance_nmindui"] = ce._load_base_classes()["HeatBalanceDispatchPolicy"]
    return pols


class DailyComfort:
    """Per-day occupied person-degree-hours, to locate when a policy goes wrong."""
    def initialize(self, env, policy, steps):
        self.step_h = policy.STEP_SECONDS / 3600.0
        self.days = [0.0] * (steps // 288 + 1)

    def record(self, index, env, info, action):
        for zone in info.zone_reward_infos.values():
            miss = max(0.0, zone.heating_setpoint_temperature - zone.zone_air_temperature,
                       zone.zone_air_temperature - zone.cooling_setpoint_temperature)
            self.days[index // 288] += zone.average_occupancy * self.step_h * miss


def run_job(case, steps, name, out=None):
    global OUT
    if out:
        OUT = Path(out)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    dest = OUT / case / str(steps) / f"{name}.json"
    if dest.exists():
        return json.loads(dest.read_text(encoding="utf-8"))
    ce, _ = _imports()
    pols = build_policies()
    t0 = time.time()
    trace = DailyComfort()
    row = ce.run_case(case, pols[name], steps, trace=trace)
    row["daily_pdh"] = [round(x, 4) for x in trace.days]
    row["policy_label"] = name
    row["seconds"] = round(time.time() - t0, 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def summary(cases, steps, names):
    rows = {}
    for c in cases:
        for n in names:
            f = OUT / c / str(steps) / f"{n}.json"
            if f.exists():
                rows[(c, n)] = json.loads(f.read_text(encoding="utf-8"))
    full = "Full_SuperV3"
    done = [c for c in cases if all((c, n) in rows for n in names)]
    print(f"\n{len(done)}/{len(cases)} cases complete for all {len(names)} policies ({steps} steps)")
    if not done:
        return
    print(f"{'policy':24s} {'mean score':>11s} {'vs Full':>8s} {'Full wins':>9s} {'PDH':>8s} {'elec':>9s} {'gas':>9s} {'guard':>5s}")
    for n in names:
        sc = sum(rows[(c, n)]["score"] for c in done) / len(done)
        fs = sum(rows[(c, full)]["score"] for c in done) / len(done)
        wins = sum(rows[(c, full)]["score"] < rows[(c, n)]["score"] for c in done)
        pdh = sum(rows[(c, n)]["person_degree_hours"] for c in done)
        el = sum(rows[(c, n)]["components"]["electricity_energy_cost"] for c in done)
        gas = sum(rows[(c, n)]["components"]["natural_gas_energy_cost"] for c in done)
        g = sum(rows[(c, n)]["guarded"] for c in done)
        print(f"{n:24s} {sc:11.8f} {100 * (sc - fs) / fs:+7.2f}% {wins:4d}/{len(done):<4d} {pdh:8.2f} {el:9.1f} {gas:9.1f} {g:5d}")
    print("(vs Full > 0 means removing/replacing makes the score WORSE, i.e. the piece helps)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=4, help="0 = auto (CPU count, about 1 GB RAM each)")
    ap.add_argument("--set", choices=["sub12", "sub36", "all288", "val36", "tr36"], default="sub12")
    ap.add_argument("--policies", nargs="+")
    ap.add_argument("--cases", nargs="+", help="explicit case list, e.g. l288/building_train_7/minneapolis_4")
    ap.add_argument("--out", help="results folder (default: results)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()

    names = args.policies or (["Full_SuperV3"] + list(MIXINS) + ["HeatBalance_nmindui"])
    cases = {"sub12": subset12, "sub36": subset36, "all288": all288,
             "val36": lambda: fresh_panel("validation"), "tr36": lambda: fresh_panel("training")}[args.set]()
    if args.cases:
        cases = args.cases
    global OUT
    if args.out:
        OUT = Path(args.out).resolve()
    if args.smoke:
        args.steps = 300
        cases = ["l288/building_train_1/fairbanks_1", "l288/building_train_7/phoenix_3"]
    if args.summary:
        summary(cases, args.steps, names)
        return

    if args.workers <= 0:
        try:
            mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        except (ValueError, AttributeError, OSError):
            mem_gb = 16
        args.workers = max(1, min(os.cpu_count() or 1, int(mem_gb / 1.0) - 2))
    if L288.exists() and any(c.startswith("l288/") for c in cases):
        print("fixed gin paths:", fix_l288_paths(), flush=True)

    # Case by case, so that if the night ends early every finished case has all policies.
    jobs = [(c, args.steps, n) for c in cases for n in names]
    todo = [j for j in jobs if not (OUT / j[0] / str(j[1]) / f"{j[2]}.json").exists()]
    print(f"{len(jobs)} jobs, {len(todo)} to run, {args.workers} workers", flush=True)
    os.environ["PYTHONUTF8"] = "1"  # gin files contain the Vietnamese folder path; workers inherit this
    os.environ["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_job, *j, str(OUT)): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            c, s, n = futs[f]
            try:
                r = f.result()
                print(f"[{i}/{len(todo)} {(time.time() - t0) / 60:6.1f} min] {c:36s} {n:22s} "
                      f"score={r['score']:.8f} pdh={r['person_degree_hours']:7.2f} guard={r['guarded']} "
                      f"({r.get('seconds', 0):.0f}s)", flush=True)
            except Exception as e:  # keep going; a failed variant is itself a finding
                print(f"[{i}/{len(todo)}] FAILED {c} {n}: {type(e).__name__}: {e}", flush=True)
    summary(cases, args.steps, names)


if __name__ == "__main__":
    main()
