"""Two 288-step official CLI jobs, parallel first, then sequential."""
import csv
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

import psutil

base = Path(__file__).resolve().parents[3]
repo = base / "work/starter-kit"
python = Path.home() / "AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
packages = repo / ".venv/Lib/site-packages"
root = base / "outputs/ML-Competition/results" / ("BENCH-2J-" + uuid.uuid4().hex[:10])
root.mkdir(parents=True)
jobs = {"A": ("building_train_1", "fairbanks_1"), "B": ("building_train_2", "phoenix_6")}
wrapper = f"import site,random,runpy; site.addsitedir({str(packages)!r}); import numpy as np; random.seed(42); np.random.seed(42); runpy.run_module('smart_buildings.evaluate',run_name='__main__')"
env = dict(os.environ, PYTHONHASHSEED="42", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
env.update({k:"1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
manifest = {"jobs":jobs, "steps":288, "policy":"pid_water", "seed":42, "python":str(python), "env":{k:env[k] for k in ("PYTHONHASHSEED","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}}
manifest["commit"] = subprocess.check_output(["git","-c","safe.directory=*","rev-parse","HEAD"],cwd=repo,text=True).strip()
(root/"manifest.json").write_text(json.dumps(manifest,indent=2))
print(root,flush=True)
measurements = {}
for mode in ("parallel", "sequential"):
    folder = root / mode
    folder.mkdir()
    pending = list(jobs)
    running = {}
    records = {}
    samples = []
    psutil.cpu_percent()
    start = time.perf_counter()
    while pending or running:
        while pending and (mode == "parallel" or not running):
            name = pending.pop(0)
            target = folder / name
            target.mkdir()
            building, weather = jobs[name]
            command = [str(python),"-u","-c",wrapper,"--policies","pid_water","--buildings",building,"--weathers",weather,"--steps","288","--results-dir",str(target)]
            log = (target/"evaluator.log").open("w",encoding="utf-8")
            t = time.perf_counter()
            proc = subprocess.Popen(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
            running[name]=(proc,log,t)
            records[name]={"command":command}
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
    if any(r["exit_code"] for r in records.values()):
        raise RuntimeError(f"Failed {mode}, see logs in {folder}")
    for name in jobs:
        summary = next((folder/name).rglob("summary.json"))
        result = json.loads(summary.read_text())
        timeline = list(csv.DictReader((summary.parent/"reward_components.csv").open()))
        assert len(timeline)==288, (name,len(timeline))
        records[name].update(reward=result["total_reward"],score=-result["total_reward"]/288,steps=len(timeline))
        records[name]["reward_components"]=timeline
    (folder/"timings.json").write_text(json.dumps(measurements[mode],indent=2))
for name in jobs:
    a,b = [measurements[m]["jobs"][name] for m in ("parallel","sequential")]
    assert a["reward"]==b["reward"]
    assert a["reward_components"]==b["reward_components"]
    del a["reward_components"],b["reward_components"]
(root/"comparison.json").write_text(json.dumps(measurements,indent=2))
print("VERIFIED",root,flush=True)
