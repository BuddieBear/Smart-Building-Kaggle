"""Resumable parallel benchmark runner for SuperNova V5 policies.

Works identically on local Windows and Colab Linux (`/content/work/supernova_khanh`).
Only touches files inside `supernova_khanh/` (and `--out` when specified).
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KIT = ROOT / "SBK-DungPC" / "2. Simulator kit" / "starter-kit-main"
FP = ROOT / "SBK-DungPC" / "5. Experiment" / "dispatch_experiments" / "fresh_panel_dec09"
L288 = ROOT / "local-test-288" / "local-test-288"
DEFAULT_OUT = HERE / "results"

BUILDINGS = [
    "building_train_1",
    "building_train_2",
    "building_train_4",
    "building_train_5",
    "building_train_7",
    "building_train_8",
]
WEATHERS = ["atlanta", "denver", "fairbanks", "minneapolis", "phoenix", "singapore"]


def subset36():
    cases = []
    for bi, b in enumerate(BUILDINGS):
        for wi, w in enumerate(WEATHERS):
            k = (bi * len(WEATHERS) + wi) % 8 + 1
            cases.append(f"l288/{b}/{w}_{k}")
    return cases


def subset12():
    s36 = subset36()
    return [s36[bi * 6 + (2 * bi + j) % 6] for bi in range(6) for j in range(2)]


def fresh_panel(split):
    manifest = json.loads((FP / "manifest_6x6.json").read_text(encoding="utf-8"))
    return [f"fp/{c}" for c in manifest["splits"][split]["cases"]]


def resolve_cases(case_set):
    if case_set == "tr36":
        return fresh_panel("training")
    if case_set == "val36":
        return fresh_panel("validation")
    if case_set == "cold6":
        return [c for c in fresh_panel("training") if c.endswith("/fairbanks_blend")]
    if case_set == "hot6":
        return [c for c in fresh_panel("training") if c.endswith("/phoenix_blend")]
    if case_set == "mild6":
        return [c for c in fresh_panel("training") if c.endswith("/atlanta_blend")]
    if case_set == "sub12":
        return subset12()
    if case_set == "sub36":
        return subset36()
    raise ValueError(f"Unknown case set: {case_set}")


def fix_l288_paths():
    root = L288.as_posix()
    pat = re.compile(
        r'^((?:floor_plan_filepath|zone_map_filepath|metrics_path) = ")[^"]*?local-test-288/local-test-288/',
        re.M,
    )
    changed = 0
    for g in L288.glob("*/*/config.gin"):
        txt = g.read_text(encoding="utf-8").replace("\\", "/")
        new_txt = pat.sub(lambda m: m.group(1) + root + "/", txt)
        if new_txt != txt:
            g.write_text(new_txt, encoding="utf-8")
            changed += 1
    return changed


def scenario_dir(case):
    if case.startswith("fp/"):
        return FP / case.removeprefix("fp/")
    if case.startswith("l288/"):
        return L288 / case.removeprefix("l288/")
    return KIT / "smart_buildings" / "training_scenarios" / case


def run_case(case, policy_name, steps):
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    os.chdir(KIT)

    from smart_buildings import evaluate
    from supernova_policies import POLICIES

    policy_class = POLICIES[policy_name]
    random.seed(42)
    np.random.seed(42)

    cdir = scenario_dir(case)
    env = evaluate.load_hybrid_environment(cdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = evaluate.create_building_meta_data(env, cdir)
    policy = policy_class(meta, env.action_spec())

    obs, _ = env.reset()
    total = 0.0
    components = {
        "electricity_energy_cost": 0.0,
        "natural_gas_energy_cost": 0.0,
        "normalized_productivity_regret": 0.0,
    }
    actual_response = env.get_reward_info_and_response
    last_info = None
    last_response = None

    def observe_response():
        nonlocal last_info, last_response
        res = actual_response()
        last_info, last_response = res
        return res

    env.get_reward_info_and_response = observe_response

    person_hours = 0.0
    outside_hours = 0.0
    degree_hours = 0.0
    daily_pdh = [0.0] * (steps // 288 + 1)
    occ_hasher = hashlib.sha256()
    step_h = float(policy.STEP_SECONDS) / 3600.0
    idx = -1

    for idx in range(steps):
        action = evaluate.validate_action(policy.get_action(obs), env.action_spec())
        last_info = None
        last_response = None
        obs, reward, terminated, truncated, _ = env.step(action)
        if last_info is not None:
            parts = []
            for zid in sorted(last_info.zone_reward_infos):
                z = last_info.zone_reward_infos[zid]
                occ = float(z.average_occupancy)
                parts.append(f"{zid}:{occ:.6f};")
                hours = occ * step_h
                miss = max(
                    0.0,
                    float(z.heating_setpoint_temperature - z.zone_air_temperature),
                    float(z.zone_air_temperature - z.cooling_setpoint_temperature),
                )
                person_hours += hours
                if miss > 0.0:
                    outside_hours += hours
                pdh_step = hours * miss
                degree_hours += pdh_step
                daily_pdh[idx // 288] += pdh_step
            occ_hasher.update("".join(parts).encode("utf-8"))
        if last_response is not None:
            for field in components:
                components[field] += float(getattr(last_response, field))
        total += float(reward)
        if terminated or truncated:
            break

    ran_steps = idx + 1
    return {
        "scenario": case,
        "policy": policy_class.__name__,
        "policy_label": policy_name,
        "steps": ran_steps,
        "reward": float(total),
        "score": abs(float(total)) / max(1, ran_steps),
        "guarded": int(policy.stats.get("guarded_steps", 0)),
        "components": components if last_response is not None else None,
        "person_hours": float(person_hours),
        "outside_person_hours": float(outside_hours),
        "person_degree_hours": float(degree_hours),
        "daily_pdh": [round(x, 4) for x in daily_pdh],
        "occupancy_sha256": occ_hasher.hexdigest(),
    }


def run_job(case, steps, policy_name, out_dir):
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    out = Path(out_dir)
    dest = out / case / str(steps) / f"{policy_name}.json"
    if dest.exists():
        try:
            existing = json.loads(dest.read_text(encoding="utf-8"))
            if existing.get("steps") == steps and existing.get("guarded") == 0:
                return existing
        except Exception:
            pass
    t0 = time.time()
    row = run_case(case, policy_name, steps)
    row["seconds"] = round(time.time() - t0, 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(row, indent=2), encoding="utf-8")
    os.replace(tmp, dest)
    return row


def _climate_key(case):
    tail = case.rstrip("/").split("/")[-1]
    return re.sub(r"_\d+$", "", tail)


def _check_occupancy_parity(rows, done_cases, names):
    mismatches = []
    for c in done_cases:
        hashes = {rows[(c, n)].get("occupancy_sha256") for n in names if rows[(c, n)].get("occupancy_sha256")}
        if len(hashes) != 1:
            mismatches.append(c)
    return mismatches


def print_summary(out_dir, cases, steps, names):
    out = Path(out_dir)
    rows = {}
    for c in cases:
        for n in names:
            f = out / c / str(steps) / f"{n}.json"
            if f.exists():
                rows[(c, n)] = json.loads(f.read_text(encoding="utf-8"))

    done = [c for c in cases if all((c, n) in rows for n in names)]
    print(f"\n{len(done)}/{len(cases)} cases complete for all {len(names)} policies ({steps} steps)")
    if not done:
        return None

    mismatches = _check_occupancy_parity(rows, done, names)
    print(f"occupancy_sha256 parity: {'OK' if not mismatches else f'MISMATCH ({len(mismatches)} cases)'}")

    ref_fa = "Base_FanAware" if "Base_FanAware" in names else names[0]
    ref_v3 = "Base_SuperV3" if "Base_SuperV3" in names else None
    fa_mean = sum(rows[(c, ref_fa)]["score"] for c in done) / len(done)
    v3_mean = sum(rows[(c, ref_v3)]["score"] for c in done) / len(done) if ref_v3 else None

    hdr_v3 = f" {'vs V3':>8s}" if ref_v3 else ""
    print(
        f"{'policy':22s} {'mean score':>11s} {'vs FA':>8s}{hdr_v3} "
        f"{'wins>FA':>8s} {'mean PDH':>9s} {'elec':>9s} {'gas':>9s} {'guard':>5s}"
    )

    stats_by_policy = {}
    for n in names:
        sc = sum(rows[(c, n)]["score"] for c in done) / len(done)
        vs_fa = 100.0 * (sc - fa_mean) / max(fa_mean, 1e-12)
        vs_v3_str = f" {100.0 * (sc - v3_mean) / max(v3_mean, 1e-12):+7.2f}%" if v3_mean else ""
        wins = sum(rows[(c, n)]["score"] < rows[(c, ref_fa)]["score"] for c in done)
        pdh = sum(rows[(c, n)]["person_degree_hours"] for c in done) / len(done)
        el = sum((rows[(c, n)].get("components") or {}).get("electricity_energy_cost", 0.0) for c in done)
        gas = sum((rows[(c, n)].get("components") or {}).get("natural_gas_energy_cost", 0.0) for c in done)
        g = sum(rows[(c, n)]["guarded"] for c in done)
        print(
            f"{n:22s} {sc:11.8f} {vs_fa:+7.2f}%{vs_v3_str} "
            f"{wins:3d}/{len(done):<4d} {pdh:9.3f} {el:9.1f} {gas:9.1f} {g:5d}"
        )
        stats_by_policy[n] = {
            "mean_score": sc,
            "pct_vs_Base_FanAware": vs_fa,
            "pct_vs_Base_SuperV3": (100.0 * (sc - v3_mean) / max(v3_mean, 1e-12)) if v3_mean else None,
            "wins_vs_Base_FanAware": wins,
            "total_cases": len(done),
            "mean_pdh": pdh,
            "total_elec": el,
            "total_gas": gas,
            "guarded": g,
        }

    # Per-climate breakdown
    climates = sorted({_climate_key(c) for c in done})
    if len(climates) > 1:
        print("\nPer-climate mean score (% vs FanAware):")
        for cl in climates:
            sub = [c for c in done if _climate_key(c) == cl]
            fa_c = sum(rows[(c, ref_fa)]["score"] for c in sub) / len(sub)
            parts = []
            for n in names:
                sc_c = sum(rows[(c, n)]["score"] for c in sub) / len(sub)
                pct_c = 100.0 * (sc_c - fa_c) / max(fa_c, 1e-12)
                parts.append(f"{n}={sc_c:.6f}({pct_c:+.2f}%)")
            print(f"  {cl:20s} (n={len(sub)}): " + " | ".join(parts))

    return {
        "done": done,
        "all_complete": len(done) == len(cases),
        "occupancy_parity_ok": not mismatches,
        "occupancy_mismatches": mismatches,
        "stats_by_policy": stats_by_policy,
    }


def lock_winner(summary_info, names, dest_path, steps):
    if summary_info is None or not summary_info["all_complete"]:
        raise RuntimeError("Cannot lock winner before all cases are complete.")
    if not summary_info["occupancy_parity_ok"]:
        raise RuntimeError(f"Occupancy parity mismatch: {summary_info['occupancy_mismatches']}")
    eligible = [
        (st["mean_score"], st["mean_pdh"], name, st)
        for name, st in summary_info["stats_by_policy"].items()
        if st["guarded"] == 0
    ]
    if not eligible:
        raise RuntimeError("No eligible policy with guarded == 0.")
    eligible.sort(key=lambda x: (x[0], x[1], x[2]))
    _, _, winner_name, winner_stats = eligible[0]
    payload = {
        "winner": winner_name,
        "steps": steps,
        "cases": len(summary_info["done"]),
        "occupancy_parity_ok": summary_info["occupancy_parity_ok"],
        "winner_stats": winner_stats,
        "ranking": [
            {"policy": name, **st} for _, _, name, st in eligible
        ],
    }
    p = Path(dest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nLOCKED WINNER -> {winner_name} (mean_score={winner_stats['mean_score']:.8f}, written to {p})")
    return payload


def main():
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from supernova_policies import POLICIES

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=2, help="0 = auto CPU/RAM (for Colab Pro)")
    ap.add_argument(
        "--set",
        choices=["tr36", "val36", "cold6", "hot6", "mild6", "sub12", "sub36"],
        default="tr36",
    )
    ap.add_argument("--policies", nargs="+")
    ap.add_argument("--cases", nargs="+", help="Explicit case list (e.g. fp/training/cases/...)")
    ap.add_argument("--out", help="Results directory (default: supernova_khanh/results)")
    ap.add_argument("--smoke", action="store_true", help="Fast 50-step check across 2 tr36 cases & all policies")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--lock-winner", help="Write locked winner JSON if all cases pass")
    args = ap.parse_args()

    names = args.policies or list(POLICIES.keys())
    for n in names:
        if n not in POLICIES:
            raise KeyError(f"Unknown policy '{n}'. Available: {list(POLICIES.keys())}")

    cases = args.cases or resolve_cases(args.set)
    out_dir = Path(args.out).resolve() if args.out else DEFAULT_OUT

    if args.smoke:
        args.steps = 50
        cases = [
            "fp/training/cases/building_962000/fairbanks_blend",
            "fp/training/cases/building_961800/phoenix_blend",
        ]

    if args.summary:
        info = print_summary(out_dir, cases, args.steps, names)
        if args.lock_winner:
            lock_winner(info, names, args.lock_winner, args.steps)
        return

    if args.workers <= 0:
        try:
            mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (2**30)
        except (ValueError, AttributeError, OSError):
            mem_gb = 16.0
        args.workers = max(1, min(os.cpu_count() or 1, max(1, int(mem_gb / 1.0) - 2)))

    if L288.exists() and any(c.startswith("l288/") for c in cases):
        print("Fixed l288 gin paths:", fix_l288_paths(), flush=True)

    jobs = [(c, args.steps, n) for c in cases for n in names]
    todo = []
    for c, s, n in jobs:
        f = out_dir / c / str(s) / f"{n}.json"
        done_ok = False
        if f.exists():
            try:
                ex = json.loads(f.read_text(encoding="utf-8"))
                done_ok = (ex.get("steps") == s and ex.get("guarded") == 0)
            except Exception:
                done_ok = False
        if not done_ok:
            todo.append((c, s, n))

    print(f"{len(jobs)} jobs total, {len(todo)} to run, {args.workers} workers -> {out_dir}", flush=True)
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_job, *j, str(out_dir)): j for j in todo}
            for i, f in enumerate(as_completed(futs), 1):
                c, s, n = futs[f]
                r = f.result()
                print(
                    f"[{i}/{len(todo)} {(time.time() - t0) / 60:5.1f}m] {c:44s} {n:20s} "
                    f"score={r['score']:.8f} pdh={r['person_degree_hours']:6.2f} "
                    f"g={r['guarded']} ({r.get('seconds', 0):.1f}s)",
                    flush=True,
                )

    info = print_summary(out_dir, cases, args.steps, names)
    if args.lock_winner:
        lock_winner(info, names, args.lock_winner, args.steps)


if __name__ == "__main__":
    main()
