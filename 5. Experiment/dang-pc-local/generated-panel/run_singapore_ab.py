import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import time
from datetime import datetime, timezone

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

here = Path(__file__).resolve().parent
work = here.parent / "2026-11-29/https-docs-google-com-document-d/work"
kit = work / "starter-kit"
expected_commit = "1fb75606d12e016463fbc63de704967c5b2bf9d5"
sim_commit = subprocess.check_output(
    ["git", "-c", f"safe.directory={kit.as_posix()}", "-C", str(kit), "rev-parse", "HEAD"],
    text=True,
).strip()
if sim_commit != expected_commit:
    raise SystemExit(f"Expected simulator {expected_commit}, found {sim_commit}")
sys.path.insert(0, str(work / "starter-kit/.venv/Lib/site-packages"))
sys.path.insert(0, r"D:\chatbot\Smart-Building-Kaggle\5. Experiment\dispatch_experiments")
import combined_experiments as ce
from fresh_panel_dec09 import notebook
from superv4c_weather_replay import DailyTrace

building, model, result_dir = sys.argv[1:]
out = Path(result_dir) / building / model
out.mkdir(parents=True, exist_ok=False)
source = here / "scenarios" / building / "singapore_6"
for name in ("floor_plan.npy", "zone_map.npy", "config.yaml"):
    (out / name).write_bytes((source / name).read_bytes())
config = (source / "config.gin").read_text()
(out / "config.gin").write_text(config.replace(chr(92), "/"))
ce.KIT = kit
ce._scenario_dir = lambda _: out
path = notebook(model)
scope = {}
for cell in json.loads(path.read_bytes())["cells"]:
    code = "".join(cell["source"])
    if cell["cell_type"] == "code" and "class " in code and "class SubmissionPolicy(" not in code:
        exec(compile(code, str(path), "exec"), scope)
trace = DailyTrace()
original_record = trace.record
start = time.perf_counter()
last_steps = 0
last_elapsed = 0.0

def write_progress(steps, status):
    global last_steps, last_elapsed
    elapsed = time.perf_counter() - start
    rate = (steps - last_steps) / (elapsed - last_elapsed)
    data = {
        "scenario": f"{building}/singapore_6", "policy": model, "pid": os.getpid(),
        "simulator": sim_commit, "completed_steps": steps, "target_steps": 8640,
        "elapsed_wall_seconds": elapsed, "recent_steps_per_second": rate,
        "eta_seconds": (8640 - steps) / rate if status == "running" and rate > 0 else None,
        "updated_utc": datetime.now(timezone.utc).isoformat(), "status": status,
    }
    pending = out / "progress.tmp"
    pending.write_text(json.dumps(data, indent=2))
    pending.replace(out / "progress.json")
    last_steps, last_elapsed = steps, elapsed

def record_progress(index, env, info, action):
    original_record(index, env, info, action)
    if (index + 1) % 288 == 0:
        write_progress(index + 1, "running")
        print(f"{building} {model}: {index + 1}/8640", flush=True)
trace.record = record_progress
write_progress(0, "running")
try:
    row = ce.run_case(f"{building}/singapore_6", scope[model], 8640, trace)
    if row["steps"] != 8640 or row["guarded"] != 0:
        raise RuntimeError(f"Incomplete or guarded run: {row}")
    row.update(seconds=time.perf_counter()-start, occupancy_sha256=trace.occupancy.hexdigest(),
               notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seed=42,
               simulator=sim_commit)
    (out / "summary.json").write_text(json.dumps(row, indent=2))
except Exception:
    write_progress(last_steps, "failed")
    raise
write_progress(row["steps"], "complete")
print(row, flush=True)
