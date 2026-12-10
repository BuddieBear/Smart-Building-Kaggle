"""Measure local HVAC rollout throughput and compare two benchmark reports."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import distributions
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = Path("smart_buildings/training_scenarios")
THREAD_LIMITS = dict.fromkeys(
    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
     "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"),
    "1",
)
warm_barrier = None


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


def scenario_path(scenario):
    return SCENARIO_DIR.joinpath(*scenario.split("/"))


def init_worker(barrier):
    global warm_barrier
    warm_barrier = barrier


def rollout(scenario, policy_key, seed, steps):
    start = perf_counter()
    # The parent sets the working directory and native thread limits before spawn.
    import numpy as np
    from smart_buildings import evaluate

    if Path(evaluate.__file__).resolve() != Path("smart_buildings/evaluate.py").resolve():
        raise RuntimeError("Evaluator was imported from a different checkout.")
    random.seed(seed)
    np.random.seed(seed)
    input_dir = scenario_path(scenario)
    env = evaluate.load_hybrid_environment(input_dir / "config.gin")
    # Match evaluate_policy_for_config, omitting its artifact generation.
    tracker = evaluate.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    metadata = evaluate.create_building_meta_data(env, input_dir)
    policy = evaluate.initialize_policy(evaluate.POLICY_MAP[policy_key], metadata, env.action_spec())
    result = evaluate.run_policy(env, tracker, policy, steps)
    if result["num_steps"] != steps or not math.isfinite(result["total_reward"]):
        raise RuntimeError(f"{scenario} returned invalid metrics: {result}")
    return {"scenario": scenario, "job_seconds": perf_counter() - start, **result}


def warm_worker(scenario, policy, seed):
    rollout(scenario, policy, seed, 8)
    # Blocking here ensures each warm-up ran in a distinct process.
    warm_barrier.wait()


def read_inputs(args, config):
    repo = args.starter_kit.resolve()
    commit = git(repo, "rev-parse", "HEAD")
    if commit != args.commit or git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Use a clean starter-kit checkout at the exact --commit SHA.")
    if Path(git(repo, "rev-parse", "--show-toplevel")).resolve() != repo:
        raise ValueError("--starter-kit must point to the Git checkout root.")

    scenario_hashes = {}
    for scenario in config["scenarios"]:
        path = scenario_path(scenario)
        required = [path / f for f in ("config.gin", "floor_plan.npy", "zone_map.npy")]
        for relative in required:
            git(repo, "ls-files", "--error-unmatch", "--", relative.as_posix())
        # Git's tracked blob IDs are stable across CRLF/LF checkouts.
        scenario_hashes[scenario] = git(repo, "ls-tree", "HEAD", str(path.as_posix())).split()[2]
    return repo, scenario_hashes


def verify_rewards(rows, expected):
    for row in rows:
        scenario = row["scenario"]
        value = row["total_reward"]
        reference = expected.setdefault(scenario, value)
        if not math.isclose(value, reference, rel_tol=1e-8, abs_tol=1e-8):
            raise RuntimeError(f"Reward differs for {scenario}: {value} vs {reference}")


def run_benchmark(args):
    config = read_json(args.config)
    repo, scenario_hashes = read_inputs(args, config)
    workers = config["workers"][args.machine]
    scenarios = config["scenarios"] * config["copies_per_scenario"]
    steps, rounds = config["steps"], config["rounds"]
    if args.smoke:
        workers, scenarios, steps, rounds = [1], scenarios[:1], 8, 1
    if max(workers) > len(scenarios) or min(steps, rounds, *workers) < 1:
        raise ValueError("Need positive steps and rounds, with at least one job per worker.")

    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = f"{args.machine}-{now}-"
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=output_root))
    print(f"Output: {output}", flush=True)
    manifest = {
        "machine": args.machine,
        "host": platform.node(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "smoke": args.smoke,
        "workers": workers,
        "command": [sys.executable, *sys.argv],
        "workload": {
            "experiment_id": config["experiment_id"],
            "starter_kit_commit": args.commit,
            "benchmark_sha256": sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "scenario_trees": scenario_hashes,
            "job_order": scenarios,
            "policy": config["policy"],
            "seed": config["seed"],
            "steps": steps,
            "rounds": rounds,
            "python": platform.python_version(),
            "packages": sorted((d.metadata["Name"], d.version) for d in distributions()),
            "thread_limits": THREAD_LIMITS,
        },
    }
    write_json(output / "manifest.json", manifest)
    os.environ.update(THREAD_LIMITS)
    os.environ.update(
        PYTHONHASHSEED=str(config["seed"]),
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(output / "matplotlib"),
        NUMBA_CACHE_DIR=str(output / "numba-cache"),
    )
    # Every spawned interpreter resolves repository-relative Gin paths identically.
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    context = multiprocessing.get_context("spawn")
    expected_rewards = {}
    measurements = {}
    policy, seed = config["policy"], config["seed"]
    for count in workers:
        barrier = context.Barrier(count, timeout=180)
        with ProcessPoolExecutor(
            max_workers=count, mp_context=context, initializer=init_worker, initargs=(barrier,)
        ) as pool:
            warmup_start = perf_counter()
            warmups = [pool.submit(warm_worker, scenarios[0], policy, seed) for _ in range(count)]
            for future in warmups:
                future.result()
            warmup_seconds = perf_counter() - warmup_start
            rates = []
            for round_index in range(1, rounds + 1):
                start = perf_counter()
                jobs = [pool.submit(rollout, scenario, policy, seed, steps) for scenario in scenarios]
                rows = [future.result() for future in jobs]
                elapsed = perf_counter() - start
                rate = sum(row["num_steps"] for row in rows) / elapsed
                record = {
                    "workers": count, "round": round_index, "wall_seconds": elapsed,
                    "steps_per_second": rate, "jobs": rows,
                }
                write_json(output / f"workers-{count}-round-{round_index}.json", record)
                verify_rewards(rows, expected_rewards)
                rates.append(rate)
                print(f"{count} workers | round {round_index} | {rate:.2f} steps/s", flush=True)
            measurements[count] = {
                "median_steps_per_second": median(rates),
                "min_steps_per_second": min(rates),
                "max_steps_per_second": max(rates),
                "warmup_seconds": warmup_seconds,
            }
    write_json(output / "summary.json", {
        **manifest, "measurements": measurements, "scenario_rewards": expected_rewards,
    })


def compare_benchmarks(args):
    desktop, laptop = read_json(args.desktop), read_json(args.laptop)
    if (desktop["machine"], laptop["machine"]) != ("desktop", "laptop"):
        raise ValueError("Pass desktop summary first and laptop summary second.")
    if desktop["smoke"] or laptop["smoke"] or desktop["workload"] != laptop["workload"]:
        raise ValueError("Comparison requires two full runs with identical workload and environment.")
    scenarios = desktop["workload"]["scenario_trees"]
    verify_rewards(
        [{"scenario": name, "total_reward": laptop["scenario_rewards"][name]} for name in scenarios],
        desktop["scenario_rewards"].copy(),
    )
    rates = []
    for report in (desktop, laptop):
        print(f"\n{report['machine']}")
        measurements = report["measurements"]
        best = max(measurements, key=lambda n: (measurements[n]["median_steps_per_second"], -int(n)))
        for count, stats in measurements.items():
            rate = stats["median_steps_per_second"]
            print(
                f"  {count:>2} workers: {rate:.2f} steps/s "
                f"[{stats['min_steps_per_second']:.2f}, {stats['max_steps_per_second']:.2f}] "
                f"({rate / measurements['1']['median_steps_per_second']:.2f}x vs 1 worker)"
            )
        print(f"  Best measured median: {best} workers")
        rates.append(measurements[best]["median_steps_per_second"])
    share = rates[0] / sum(rates)
    print(f"\nTarget share of equivalent work: Desktop {share:.1%} | Laptop {1 - share:.1%}")
    print(f"Approximate combined throughput on this workload: {sum(rates):.2f} steps/s")
    if args.jobs is not None:
        desktop_jobs = round(args.jobs * share)
        print(f"For {args.jobs} similar jobs: Desktop {desktop_jobs} | Laptop {args.jobs - desktop_jobs}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run on one machine")
    run.add_argument("machine", choices=["desktop", "laptop"])
    run.add_argument("--starter-kit", required=True, type=Path)
    run.add_argument("--commit", required=True)
    run.add_argument("--config", type=Path, default=ROOT / "configs/benchmark_hvac.json")
    run.add_argument("--output", type=Path, default=ROOT / "results/benchmark_hvac")
    run.add_argument("--smoke", action="store_true")
    compare = commands.add_parser("compare", help="Compare two complete summary.json files")
    compare.add_argument("desktop", type=Path)
    compare.add_argument("laptop", type=Path)
    compare.add_argument("--jobs", type=int)
    args = parser.parse_args()
    if args.command == "compare" and args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        (run_benchmark if args.command == "run" else compare_benchmarks)(args)
    except (ValueError, OSError, subprocess.CalledProcessError, RuntimeError) as error:
        parser.exit(1, f"Benchmark error: {error}\n")


if __name__ == "__main__":
    main()
