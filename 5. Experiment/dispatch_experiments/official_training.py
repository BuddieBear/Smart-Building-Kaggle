"""Run or resume both policies on the shipped 30-scenario training manifest."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "official_8640"


def run_pair(scenario):
    from run import GroupPolicy, HeatingEconomy, run
    for policy in (GroupPolicy, HeatingEconomy):
        path = OUTPUT / scenario / policy.__name__ / "summary.json"
        if path.exists():
            row = json.loads(path.read_text())
            if row["total_steps"] == 8640 and row["scenario"] == scenario and row["policy"] == policy.__name__:
                continue
        row = run(scenario, policy, 8640)
        if row["steps"] != 8640 or row["components"] is None:
            raise ValueError(f"Incomplete episode or missing reward data: {scenario}, {policy.__name__}")
        row.update(total_reward=row["reward"], total_steps=row["steps"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(row, indent=2))
        temp.replace(path)
        print(scenario, policy.__name__, row["reward"], flush=True)


if __name__ == "__main__":
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    manifest = ROOT.parent / "starter-kit-main/starter-kit-main/smart_buildings/training_set.yaml"
    cases = [f"{s['building']}/{s['weather']}" for s in yaml.safe_load(manifest.read_text())["scenarios"]]
    assert len(set(cases)) == len(cases) == 30
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run_pair, cases))
