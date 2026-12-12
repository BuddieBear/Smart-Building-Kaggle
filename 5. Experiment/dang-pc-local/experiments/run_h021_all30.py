"""Run the approved H-021 screen and compare against the verified 1440-step A."""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid



base = Path(__file__).resolve().parents[3]
sim = base / "work/starter-kit"
results = Path(__file__).resolve().parents[1] / "results"
reference = json.loads((results / "nmindui-scan30-268e2b67/manifest.json").read_text())
root = results / ("H-021-all30-" + uuid.uuid4().hex[:8])
notebook = Path.home() / "Downloads/smartbuildingbynmindui.ipynb"
previous = results / "H-021-adfccf7d"
old_manifest = json.loads((previous / "manifest.json").read_text())
assert old_manifest["commit"] == reference["commit"]
scenarios = sorted(reference["records"])
assert len(scenarios) == 30
frozen_policy = (previous / "building_train_1-fairbanks_1/policy.py").read_bytes()
expected_b = hashlib.sha256(frozen_policy.decode("utf-8").replace("\r\n", "\n").encode("utf-8")).hexdigest()
assert all((previous / name.replace("/", "-") / "policy.py").read_bytes() == frozen_policy for name in old_manifest["scenarios"])

env = dict(os.environ, PYTHONPATH=f"{sim};{sim / '.venv/Lib/site-packages'}",
           PYTHONHASHSEED="42", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
env.update({key: "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
commit = subprocess.check_output(["git", "-c", "safe.directory=" + sim.as_posix(), "rev-parse", "HEAD"],
                                 cwd=sim, text=True).strip()
assert commit == reference["commit"] and commit.startswith("1fb7560")
assert reference["steps"] == 1440 and reference["seed"] == 42



def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def validate(scenario, folder, arm):
    audit = json.loads((folder / "audit.json").read_text())
    config = sim / "smart_buildings/training_scenarios" / scenario / "config.gin"
    assert audit["config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert Path(audit["scenario"]) == config.parent.relative_to(sim)
    assert audit["source_sha256"] == reference["policy_sha256"]
    if arm == "H-021":
        assert audit["variant_sha256"] == expected_b
        assert (folder / "policy.py").read_bytes() == frozen_policy
    if arm == "A":
        assert audit["variant_sha256"] == audit["source_sha256"]
    assert audit["num_steps"] == 1440 and audit["seed"] == 42 and audit["arm"] == arm
    rewards = read_csv(folder / arm / "reward_components.csv")
    assert len(rewards) == 1440
    assert all(math.isfinite(float(value)) for row in rewards for key, value in row.items() if key != "timestamp")
    assert math.isclose(math.fsum(float(row["agent_reward"]) for row in rewards) / 1440, audit["mean_reward"], abs_tol=1e-12)
    return audit, rewards


baseline = {name: Path(reference["records"][name]["folder"]) for name in scenarios}
validated = {name: validate(name, path, "A") for name, path in baseline.items()}
for name in old_manifest["scenarios"]:
    audit, rewards = validate(name, previous / name.replace("/", "-"), "H-021")
    assert [row["timestamp"] for row in rewards] == [row["timestamp"] for row in validated[name][1]]
print("VERIFIED 30 A and 7 existing B; running only 23 missing B", flush=True)
root.mkdir()
print(root, flush=True)
(root / "manifest.json").write_text(json.dumps(dict(commit=commit, seed=42, steps=1440, scenarios=scenarios,
    baseline={name: str(path) for name, path in baseline.items()}, previous=str(previous), policy_b_sha256=expected_b, laptop="PC queue selected for this screen", pc_limit=4), indent=2))


def run(scenario):
    reused = scenario in old_manifest["scenarios"]
    folder = (previous if reused else root) / scenario.replace("/", "-")
    if not reused:
        folder.mkdir()
    if not reused:
        command = [sys.executable, "-u", str(Path(__file__).with_name("trace_nmindui_ab.py")),
                   str(notebook), scenario, str(folder), "H-021", "unused", "1440"]
        (folder / "command.json").write_text(json.dumps(command))
        start = time.perf_counter()
        with (folder / "evaluator.log").open("w") as log:
            subprocess.run(command, cwd=sim, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    audit, rewards = validate(scenario, folder, "H-021")
    audit_a, rewards_a = validated[scenario]
    assert [(row["timestamp"], row["total_occupancy"]) for row in rewards] == [
        (row["timestamp"], row["total_occupancy"]) for row in rewards_a]
    trace = read_csv(folder / "startup.csv")
    assert len(trace) == 1440
    assert len(read_csv(folder / "H-021/timeseries.csv")) == 1440
    result = dict(scenario=scenario, seconds=0.0 if reused else time.perf_counter() - start, reused=reused,
                  changed_zone_steps=sum(row["changed_zones"] for row in json.loads((folder / "margins.json").read_text())),
                  rewards_exact=rewards == rewards_a,
                  score_a=-audit_a["mean_reward"], score_b=-audit["mean_reward"])
    result["score_delta_pct"] = 100 * (result["score_b"] - result["score_a"]) / result["score_a"]
    for label, rows in (("a", rewards_a), ("b", rewards)):
        for metric, key in (("gas", "natural_gas_energy_cost"), ("electricity", "electricity_energy_cost"),
                            ("carbon", "normalized_carbon_emission"), ("energy", "normalized_energy_cost")):
            result[f"{metric}_{label}"] = math.fsum(float(row[key]) for row in rows)
        result[f"comfort_{label}"] = -math.fsum(float(row["normalized_productivity_regret"])
                                              for row in rows if float(row["total_occupancy"]) > 0)
    result["comfort_delta"] = result["comfort_b"] - result["comfort_a"]
    (root / (scenario.replace("/", "-") + "-comparison.json")).write_text(json.dumps(result, indent=2))
    print(f'{scenario}: {result["score_delta_pct"]:+.5f}% verified', flush=True)
    return result


started = time.perf_counter()
with ThreadPoolExecutor(max_workers=4) as pool:
    rows = list(pool.map(run, scenarios))
with (root / "comparison.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
mean_a = math.fsum(row["score_a"] for row in rows) / len(rows)
mean_b = math.fsum(row["score_b"] for row in rows) / len(rows)
summary = dict(mean_a=mean_a, mean_b=mean_b, improvement_pct=100 * (mean_a - mean_b) / mean_a,
               worst_score_delta_pct=max(row["score_delta_pct"] for row in rows),
               worst_comfort_delta=max(row["comfort_delta"] for row in rows),
               seconds=time.perf_counter() - started,
               better=sum(row["score_b"] < row["score_a"] for row in rows),
               worse=sum(row["score_b"] > row["score_a"] for row in rows),
               tied=sum(row["score_b"] == row["score_a"] for row in rows),
               comfort_violations=sum(row["comfort_delta"] > .001 for row in rows),
               reused=sum(row["reused"] for row in rows))
(root / "summary.json").write_text(json.dumps(summary, indent=2))
print(summary, flush=True)



