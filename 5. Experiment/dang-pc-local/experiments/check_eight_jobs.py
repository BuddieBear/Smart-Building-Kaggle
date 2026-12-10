"""Eight 1440-step jobs, concurrency four first then three."""
import csv
import argparse
import hashlib
import statistics
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

import psutil

parser = argparse.ArgumentParser()
parser.add_argument("--limits", nargs=2, type=int, required=True)
args = parser.parse_args()
assert args.limits in ([3,4],[4,5])
base = Path(__file__).resolve().parents[3]
repo = base / "work/starter-kit"
python = Path.home() / "AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
packages = repo / ".venv/Lib/site-packages"
root = base / "outputs/ML-Competition/results" / ("BENCH-8J-CHECK-" + uuid.uuid4().hex[:10])
root.mkdir(parents=True)
jobs = {
    "A": ("building_train_1", "fairbanks_1"),
    "B": ("building_train_2", "phoenix_6"),
    "C": ("building_train_4", "denver_2"),
    "D": ("building_train_8", "singapore_7"),
    "E": ("building_train_1", "atlanta_2"),
    "F": ("building_train_2", "fairbanks_2"),
    "G": ("building_train_5", "phoenix_1"),
    "H": ("building_train_7", "denver_5"),
}
wrapper = f"import site,random,runpy; site.addsitedir({str(packages)!r}); import numpy as np; random.seed(42); np.random.seed(42); runpy.run_module('smart_buildings.evaluate',run_name='__main__')"
env = dict(os.environ, PYTHONHASHSEED="42", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
env.update({k:"1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
manifest = {"jobs":jobs, "steps":1440, "policy":"pid_water", "seed":42, "python":str(python), "env":{k:env[k] for k in ("PYTHONHASHSEED","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}}
manifest["python_version"] = subprocess.check_output([str(python), "--version"],text=True).strip()
manifest["commit"] = subprocess.check_output(["git","-c","safe.directory=*","rev-parse","HEAD"],cwd=repo,text=True).strip()
assert manifest["commit"] == "1fb75606d12e016463fbc63de704967c5b2bf9d5"
(root/"manifest.json").write_text(json.dumps(manifest,indent=2))
print(root,flush=True)
measurements = {}
# Hash tracked code and scenario configuration without changing the checkout.
tracked = subprocess.check_output(["git","-c","safe.directory=*","ls-files"],cwd=repo,text=True).splitlines()
fingerprints = {f:hashlib.sha256((repo/f).read_bytes()).hexdigest() for f in tracked if (repo/f).is_file()}
manifest["tracked_files_sha256"] = fingerprints
old_root = base / "outputs/ML-Competition/results/BENCH-8J-f97dd41d0f"
old_manifest = json.loads((old_root/"manifest.json").read_text())
assert json.loads(json.dumps(manifest["jobs"])) == old_manifest["jobs"]
assert fingerprints == old_manifest["tracked_files_sha256"]
assert manifest["python_version"] == old_manifest["python_version"]
manifest["order"] = args.limits
manifest["machine"] = {"host":os.environ.get("COMPUTERNAME"),"logical_cpus":psutil.cpu_count(),"ram_bytes":psutil.virtual_memory().total}
manifest["env"]["NUMEXPR_NUM_THREADS"] = env["NUMEXPR_NUM_THREADS"]
(root/"manifest.json").write_text(json.dumps(manifest,indent=2))
for limit in args.limits:
    mode = f"limit-{limit}"
    assert all(hashlib.sha256((repo/f).read_bytes()).hexdigest()==h for f,h in fingerprints.items())
    folder = root / mode
    folder.mkdir()
    pending = list(jobs)
    running = {}
    records = {}
    samples = []
    psutil.cpu_percent()
    start = time.perf_counter()
    while pending or running:
        while pending and len(running) < limit:
            name = pending.pop(0)
            target = folder / name
            target.mkdir()
            building, weather = jobs[name]
            command = [str(python),"-u","-c",wrapper,"--policies","pid_water","--buildings",building,"--weathers",weather,"--steps","1440","--results-dir",str(target)]
            log = (target/"evaluator.log").open("w",encoding="utf-8")
            t = time.perf_counter()
            proc = subprocess.Popen(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
            running[name]=(proc,log,t)
            records[name]={"command":command,"start_offset":t-start}
        for name,(proc,log,t) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                records[name].update(seconds=time.perf_counter()-t,exit_code=rc)
                log.close()
                del running[name]
                print(mode,name,records[name]["seconds"],rc,flush=True)
        rss = 0
        for proc,_,_ in running.values():
            try:
                rss += psutil.Process(proc.pid).memory_info().rss
            except psutil.Error:
                pass
        samples.append({"elapsed":time.perf_counter()-start,"cpu_system_pct":psutil.cpu_percent(),"ram_system_used":psutil.virtual_memory().used,"jobs_rss":rss})
        if running:
            time.sleep(.25)
    elapsed = time.perf_counter()-start
    measurements[mode]={"seconds":elapsed,"jobs":records,"samples":samples}
    (folder/"timings.json").write_text(json.dumps(measurements[mode],indent=2))
    assert len(records)==8
    if any(r["exit_code"] for r in records.values()):
        raise RuntimeError(f"Failed {mode}, see logs in {folder}")
    for name in jobs:
        summary = next((folder/name).rglob("summary.json"))
        result = json.loads(summary.read_text())
        timeline = list(csv.DictReader((summary.parent/"reward_components.csv").open()))
        assert len(timeline)==1440 and result["total_steps"]==1440, (name,len(timeline))
        records[name].update(reward=result["total_reward"],score=-result["total_reward"]/1440,steps=len(timeline))
        records[name]["reward_components"]=timeline
        records[name]["timeseries"]=list(csv.DictReader((summary.parent/"timeseries.csv").open()))
    (folder/"timings.json").write_text(json.dumps(measurements[mode],indent=2))
for mode,z in measurements.items():
    for name,v in z["jobs"].items():
        old_summary = next((old_root/"limit-4"/name).rglob("summary.json"))
        reference = json.loads(old_summary.read_text())
        assert v["reward"] == reference["total_reward"]
        assert v["score"] == -reference["total_reward"]/1440
        for key, filename in [("reward_components","reward_components.csv"),("timeseries","timeseries.csv")]:
            expected = list(csv.DictReader((old_summary.parent/filename).open()))
            assert v[key] == expected, (mode,name,filename)
            del v[key]
manifest["verified_against"] = str(old_root)
(root/"manifest.json").write_text(json.dumps(manifest,indent=2))
(root/"comparison.json").write_text(json.dumps(measurements,indent=2))
rows=[]
overview=[]
for mode,z in measurements.items():
    samples=z["samples"]
    overview.append(dict(mode=mode,seconds=z["seconds"],
                         cpu_avg=statistics.mean(q["cpu_system_pct"] for q in samples),
                         ram_system_peak_gib=max(q["ram_system_used"] for q in samples)/2**30,
                         jobs_rss_peak_gib=max(q["jobs_rss"] for q in samples)/2**30))
    for name,v in z["jobs"].items():
        rows.append(dict(mode=mode,job=name,scenario="/".join(jobs[name]),
                         seconds=v["seconds"],start_offset=v["start_offset"],steps=v["steps"],reward=v["reward"],score=v["score"]))
for filename,table in [("comparison.csv",rows),("overview.csv",overview)]:
    with (root/filename).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
assert all(hashlib.sha256((repo/f).read_bytes()).hexdigest()==h for f,h in fingerprints.items())
print(json.dumps(overview,indent=2),flush=True)
print("VERIFIED",root,flush=True)
