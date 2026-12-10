"""Run the original 30-scenario baseline scan at the full evaluation horizon."""
import csv
import hashlib
import json
import math
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

base = Path(__file__).resolve().parents[3]
repo = base / "work/starter-kit"
runner = Path(__file__).with_name("trace_nmindui_ab.py")
python = Path.home() / "AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
notebook = Path.home() / "Downloads/smartbuildingbynmindui.ipynb"
results = base / "outputs/ML-Competition/results"
reference = results / "nmindui-scan30-268e2b67"
root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else results / ("nmindui-full30-" + uuid.uuid4().hex[:8])
root.mkdir(exist_ok=True)
lock = (root / "scan.lock").open("a+b")
msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
steps = 8640
expected = "43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b"
commit = subprocess.check_output(
    ["git", "-c", "safe.directory=" + repo.as_posix(), "rev-parse", "HEAD"], cwd=repo, text=True
).strip()
assert commit == "1fb75606d12e016463fbc63de704967c5b2bf9d5"
env = dict(os.environ, PYTHONPATH=f"{repo};{repo / '.venv/Lib/site-packages'}",
           PYTHONHASHSEED="42", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
env.update({key: "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
scenarios = {
    config.parent.relative_to(repo / "smart_buildings/training_scenarios").as_posix(): config
    for config in sorted((repo / "smart_buildings/training_scenarios").glob("*/*/config.gin"))
}
ref = json.loads((reference / "manifest.json").read_text())
assert set(scenarios) == set(ref["records"]) and len(scenarios) == 30
assert expected == hashlib.sha256("".join(json.loads(notebook.read_text(encoding="utf-8"))["cells"][2]["source"]).encode()).hexdigest()


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def verify(name, folder):
    config = scenarios[name]
    audit = json.loads((folder / "audit.json").read_text())
    summary = json.loads((folder / "A/summary.json").read_text())
    assert audit["num_steps"] == summary["total_steps"] == steps and audit["seed"] == 42
    assert audit["arm"] == "A" and audit["source_sha256"] == audit["variant_sha256"] == expected
    assert audit["config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert Path(audit["scenario"]) == config.parent.relative_to(repo)
    guarded_steps = audit["controller_diagnostics"].get("occupancy_guarded_steps", 0)
    assert guarded_steps == sum(error["count"] for error in audit.get("guard_errors", {}).values())
    rewards = read_csv(folder / "A/reward_components.csv")
    assert len(rewards) == len(read_csv(folder / "A/timeseries.csv")) == steps
    assert all(math.isfinite(float(value)) for row in rewards for key, value in row.items() if key != "timestamp")
    assert math.isclose(math.fsum(float(row["agent_reward"]) for row in rewards), audit["total_reward"], abs_tol=1e-10)
    assert math.isclose(audit["total_reward"] / steps, audit["mean_reward"], abs_tol=1e-12)
    assert summary["avg_reward"] == audit["mean_reward"] and summary["total_reward"] == audit["total_reward"]
    old = read_csv(Path(ref["records"][name]["folder"]) / "A/reward_components.csv")
    assert len(old) == 1440
    return dict(folder=str(folder), score=-audit["mean_reward"], reward=audit["total_reward"],
                comfort=-summary["total_normalized_productivity_regret"],
                energy=summary["total_normalized_energy_cost"], carbon=summary["total_normalized_carbon_emission"],
                prefix_1440_matches=old == rewards[:1440], guarded_steps=guarded_steps)


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


progress = root / "progress.json"
previous = json.loads(progress.read_text()) if progress.exists() else {}
metadata = dict(commit=commit, policy_sha256=expected, steps=steps, seed=42,
                laptop="SSH banner exchange: Connection refused; PC fallback", max_pc_jobs=4)
if previous:
    assert all(previous[key] == value for key, value in metadata.items())
started = time.perf_counter()
prior_seconds = previous.get("elapsed", 0.0)
records, running, failures = {}, {}, {}
pending = list(scenarios)
for name, record in previous.get("records", {}).items():
    records[name] = dict(verify(name, Path(record["folder"])), seconds=record["seconds"])
    pending.remove(name)
for name, attempt in previous.get("active", {}).items():
    # A worker can outlive the scheduler. Wait for it before starting another job.
    pid = str(attempt["pid"])
    tasks = subprocess.check_output(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], text=True, errors="replace"
    )
    if any(len(row) > 1 and row[1] == pid for row in csv.reader(tasks.splitlines())):
        sys.exit(f"Worker PID {pid} may still be active for {name}; resume once it exits.")
    folder = Path(attempt["folder"])
    if (folder / "audit.json").is_file():
        records[name] = dict(verify(name, folder), seconds=None)
        pending.remove(name)
for name, attempt in previous.get("failures", {}).items():
    folder = Path(attempt["folder"])
    if (folder / "audit.json").is_file():
        try:
            records[name] = dict(verify(name, folder), seconds=None)
        except (AssertionError, OSError, ValueError, KeyError):
            continue
        pending.remove(name)


def checkpoint():
    state = dict(metadata, records=records, failures=failures, pending=pending,
                 active={name: dict(pid=job[0].pid, folder=str(job[2])) for name, job in running.items()},
                 elapsed=prior_seconds + time.perf_counter() - started)
    save_json(progress, state)
    return state


print(root, flush=True)
checkpoint()
while pending or running:
    for name, (job, log, folder, start) in list(running.items()):
        code = job.poll()
        if code is None:
            continue
        log.close()
        del running[name]
        try:
            if code:
                raise RuntimeError(f"exit {code}")
            records[name] = dict(verify(name, folder), seconds=time.perf_counter() - start)
        except (AssertionError, OSError, ValueError, KeyError, RuntimeError) as error:
            failures[name] = dict(folder=str(folder), error=repr(error))
        print(f"{name}: {len(records)}/30 verified, {len(failures)} failed", flush=True)
        checkpoint()
    while pending and len(running) < 4:
        name = pending.pop(0)
        folder = root / (name.replace("/", "-") + "-" + uuid.uuid4().hex[:8])
        folder.mkdir()
        command = [str(python), "-u", str(runner), str(notebook), name, str(folder), "A", "unused", str(steps)]
        save_json(folder / "command.json", command)
        log = (folder / "evaluator.log").open("w", encoding="utf-8")
        start = time.perf_counter()
        job = subprocess.Popen(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
        running[name] = (job, log, folder, start)
        checkpoint()
    if running:
        time.sleep(2)
        checkpoint()

final = checkpoint()
if failures or len(records) != 30:
    sys.exit("Scan incomplete; inspect progress.json and per-case logs before resuming.")
rows = [dict(scenario=name, **record) for name, record in sorted(records.items())]
rows.append(dict(scenario="MEAN", score=math.fsum(row["score"] for row in rows) / len(rows),
                 seconds=final["elapsed"]))
with (root / "scores.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
save_json(root / "manifest.json", final)
print(f"VERIFIED 30/30 in {final['elapsed']:.2f} seconds; mean score {rows[-1]['score']:.12g}", flush=True)
