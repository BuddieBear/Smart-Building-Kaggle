"""Parallel full-episode evaluator that mirrors the Kaggle / evaluate.py contract.

Policy specs:  rb | earlier | mpc | mpc_ret | mpc_fb      (notebook variants)
               module:Factory                              (custom; Factory() -> Policy class)

Usage:
  python eval_runner.py --policy earlier --scens building_train_1/atlanta_2 --out results/earlier
  python eval_runner.py --policy mpc --all --out results/mpc --procs 6
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplcache"))

import argparse
import importlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KIT = ROOT.parent / "starter-kit"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baselines"))
sys.path.insert(0, str(KIT))

VARIANTS = ("rb", "earlier", "mpc", "mpc_ret", "mpc_fb")


def all_scenarios():
    import yaml
    d = yaml.safe_load(open(KIT / "smart_buildings" / "training_set.yaml", encoding="utf-8"))
    return [f"{s['building']}/{s['weather']}" for s in d["scenarios"]]


def resolve_policy(spec):
    if spec in VARIANTS:
        import loader
        return loader.submission_class(spec)
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)()


def make_env(scen, scen_root=None):
    os.chdir(KIT)
    from smart_buildings import evaluate as ev
    base = Path(scen_root) if scen_root else (KIT / "smart_buildings" / "training_scenarios")
    d = base / scen
    env = ev.load_hybrid_environment(d / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = ev.create_building_meta_data(env, d)
    return ev, env, meta


def install_reward_cache(env):
    """Cache the (reward_info, reward_response) pair computed inside env.step so that logging
    does not recompute it. Pure memoisation of the last call: no physics or reward change."""
    orig = env.get_reward_info_and_response

    def cached():
        pair = orig()
        env._cached_reward_pair = pair
        return pair

    env.get_reward_info_and_response = cached
    env._cached_reward_pair = None


def run_episode(env, ev, policy, steps, log=True, on_step=None):
    """Lean version of evaluate.run_policy + SimulationTracker: identical env.step sequence."""
    install_reward_cache(env)
    obs, _ = env.reset()
    rows = []
    total = 0.0
    spec = env.action_spec()
    for _ in range(steps):
        action = ev.validate_action(ev.get_policy_action(policy, obs), spec)
        obs, reward, terminated, truncated, _ = env.step(action)
        reward = float(reward)
        total += reward
        if on_step is not None:
            on_step(env, reward)
        if log:
            rr = env._cached_reward_pair[1]
            rows.append((env.building.current_timestamp.isoformat(), reward, float(rr.total_occupancy),
                         rr.normalized_productivity_regret, rr.normalized_energy_cost,
                         rr.normalized_carbon_emission, rr.electricity_energy_cost, rr.natural_gas_energy_cost))
        if terminated or truncated:
            break
    return total, rows


COLS = ["timestamp", "reward", "occ", "normalized_productivity_regret", "normalized_energy_cost",
        "normalized_carbon_emission", "electricity_energy_cost", "natural_gas_energy_cost"]


def run_one(args):
    spec, scen, steps, outdir, scen_root = args
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    stem = scen.replace("/", "__")
    summ = out / f"{stem}.json"
    if summ.exists():
        return json.load(open(summ))
    t0 = time.time()
    ev, env, meta = make_env(scen, scen_root=scen_root)
    Policy = resolve_policy(spec)
    pol = ev.initialize_policy(Policy, meta, env.action_spec())
    total, rows = run_episode(env, ev, pol, steps)
    n = len(rows)
    pd.DataFrame(rows, columns=COLS).to_csv(out / f"{stem}.csv", index=False)
    res = dict(policy=spec, scen=scen, steps=n, total_reward=total, mean_reward=total / max(n, 1),
               mean_loss=abs(total) / max(n, 1), score=abs(total) / 8640.0,
               failures=int(getattr(pol, "_failures", 0)), sec=time.time() - t0)
    json.dump(res, open(summ, "w"), indent=1)
    print(json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--scens", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--scen-root", default=None)
    a = ap.parse_args()
    scens = all_scenarios() if a.all else a.scens
    out = str(Path(a.out).resolve())
    scen_root = str(Path(a.scen_root).resolve()) if a.scen_root else None
    jobs = [(a.policy, s, a.steps, out, scen_root) for s in scens]
    with Pool(min(a.procs, len(jobs))) as p:
        res = list(p.imap_unordered(run_one, jobs, chunksize=1))
    mean_loss = float(np.mean([r["mean_loss"] for r in res]))
    score = float(np.mean([r["score"] for r in res]))
    print(f"MEAN_LOSS {a.policy}: {mean_loss:.6f} (score_8640={score:.6f}) over {len(res)} scenarios (steps={a.steps})")


if __name__ == "__main__":
    main()
