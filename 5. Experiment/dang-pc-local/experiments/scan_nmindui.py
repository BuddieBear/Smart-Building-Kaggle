"""Approved 30-case, 1440-step baseline scan. PC fallback when SSH unavailable."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

base = Path(__file__).resolve().parents[3]
repo = base / "work/starter-kit"
runner = Path(__file__).with_name("trace_nmindui_ab.py")
python = Path.home() / "AppData/Roaming/uv/python/cpython-3.12-windows-x86_64-none/python.exe"
notebook = Path.home() / "Downloads/smartbuildingbynmindui.ipynb"
root = base / "outputs/ML-Competition/results" / ("nmindui-scan30-" + uuid.uuid4().hex[:8])
root.mkdir()
scenarios = sorted((repo/"smart_buildings/training_scenarios").glob("*/*/config.gin"))
assert len(scenarios) == 30
commit = subprocess.check_output(["git","-c","safe.directory=*","rev-parse","HEAD"],cwd=repo,text=True).strip()
assert commit == "1fb75606d12e016463fbc63de704967c5b2bf9d5"
env = dict(os.environ, PYTHONPATH=str(repo)+";"+str(repo/".venv/Lib/site-packages"),
           PYTHONHASHSEED="42", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
env.update({k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")})
expected = "43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b"


def verify(folder, config):
    audit = json.loads((folder/"audit.json").read_text())
    assert audit["num_steps"] == 1440 and audit["seed"] == 42
    assert audit["source_sha256"] == audit["variant_sha256"] == expected
    assert audit["config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert Path(audit["scenario"]) == config.parent.relative_to(repo)
    for filename in ("reward_components.csv","timeseries.csv"):
        with (folder/"A"/filename).open() as f:
            assert len(list(csv.DictReader(f))) == 1440
    assert audit["controller_diagnostics"].get("occupancy_guarded_steps",0)==0
    return audit


pending, records, running = [], {}, {}
for config in scenarios:
    scenario = config.parent.relative_to(repo/"smart_buildings/training_scenarios").as_posix()
    old = base/"outputs/ML-Competition/results/H-020-eval1440-261c291a/A"/scenario.replace("/","-")
    if (old/"audit.json").exists():
        verify(old,config)
        records[scenario] = dict(folder=str(old), reused=True, machine="PC")
    else:
        pending.append((scenario,config))
started = time.perf_counter()
manifest = dict(commit=commit, policy_sha256=expected, steps=1440, seed=42,
                queue=[str(c.parent.relative_to(repo/"smart_buildings/training_scenarios")) for c in scenarios],
                laptop="SSH timeout 192.168.120.12:22, PC fallback", records=records)
(root/"manifest.json").write_text(json.dumps(manifest,indent=2))
print(root,flush=True)
while pending or running:
    for name,(process,log,start,config,folder) in list(running.items()):
        code = process.poll()
        if code is None:
            continue
        log.close()
        if code:
            raise RuntimeError(f"Job failed {name}, exit {code}, log {folder}")
        verify(folder,config)
        records[name] = dict(folder=str(folder),reused=False,machine="PC",seconds=time.perf_counter()-start)
        del running[name]
        print(f"Completed {len(records)}/30 {name}",flush=True)
    while pending and len(running)<4:
        name,config = pending.pop(0)
        folder = root/name.replace("/","-")
        folder.mkdir()
        log = (folder/"evaluator.log").open("w",encoding="utf-8")
        command = [str(python),"-u",str(runner),str(notebook),name,str(folder),"A","unused","1440"]
        (folder/"command.json").write_text(json.dumps(command))
        start = time.perf_counter()
        process = subprocess.Popen(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
        running[name]=(process,log,start,config,folder)
    manifest.update(records=records, active=list(running),pending=len(pending),elapsed=time.perf_counter()-started)
    (root/"progress.json").write_text(json.dumps(manifest,indent=2))
    if running:
        time.sleep(1)
assert len(records)==30
manifest.update(active=[],pending=0,elapsed=time.perf_counter()-started)
(root/"manifest.json").write_text(json.dumps(manifest,indent=2))
rows=[]
for name,record in sorted(records.items()):
    folder = Path(record["folder"])
    summary=json.loads((folder/"A/summary.json").read_text())
    audit=json.loads((folder/"audit.json").read_text())
    rows.append(dict(scenario=name,score=-audit["mean_reward"],reward=audit["total_reward"],
                     comfort=-summary["total_normalized_productivity_regret"],
                     energy=summary["total_normalized_energy_cost"],
                     carbon=summary["total_normalized_carbon_emission"],**record))
with (root/"scores.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
print("VERIFIED 30/30",manifest["elapsed"],flush=True)
