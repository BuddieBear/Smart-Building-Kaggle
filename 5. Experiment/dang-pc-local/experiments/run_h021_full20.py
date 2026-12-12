"""Approved, fixed twenty-scenario full-horizon H-021 comparison."""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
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
repo = base/"outputs/ML-Competition"
sim = base/"work/starter-kit"
results = repo/"results"
root = results/("H-021-full20-"+uuid.uuid4().hex[:8])
root.mkdir()
remote_base = "C:/Users/Personal/Documents/Codex/2026-12-05/c-i-link-x20"
remote_sim = remote_base+"/starter-kit"
remote_root = remote_base+"/outputs/"+root.name
pairs = [
"building_train_1/atlanta_2","building_train_1/denver_7","building_train_1/fairbanks_1","building_train_1/phoenix_5",
"building_train_2/atlanta_3","building_train_2/denver_8","building_train_2/fairbanks_2","building_train_2/singapore_1",
"building_train_4/denver_2","building_train_4/singapore_3","building_train_4/phoenix_8",
"building_train_5/atlanta_6","building_train_5/phoenix_1","building_train_5/singapore_4",
"building_train_7/atlanta_8","building_train_7/fairbanks_7","building_train_7/singapore_6",
"building_train_8/denver_6","building_train_8/phoenix_4","building_train_8/fairbanks_8"]
laptop = set(pairs[8:14])
reference = json.loads((results/"nmindui-full30-6ef9f365/manifest.json").read_text())
short_root = results/"H-021-all30-877f9bbd"
short_manifest = json.loads((short_root/"manifest.json").read_text())
old = results/"H-021-adfccf7d"
frozen = old/"building_train_1-fairbanks_1/policy.py"
policy_hash = hashlib.sha256(frozen.read_text().encode()).hexdigest()
(root/"policy.py").write_bytes(frozen.read_bytes())
runner = Path(__file__).with_name("run_h021_frozen_full.py")
(root/runner.name).write_bytes(runner.read_bytes())
assert len(pairs)==len(set(pairs))==20
def read(path):
    with path.open(newline="") as f: return list(csv.DictReader(f))
for name in pairs:
    folder=Path(reference["records"][name]["folder"])
    a=json.loads((folder/"audit.json").read_text())
    config=sim/"smart_buildings/training_scenarios"/name/"config.gin"
    assert a["num_steps"]==8640 and a["seed"]==42
    assert a["source_sha256"]==a["variant_sha256"]==reference["policy_sha256"]
    assert Path(a["scenario"]).as_posix().replace("\\","/").endswith(name)
    assert a["config_sha256"]==hashlib.sha256(config.read_bytes()).hexdigest()
assert reference["commit"]=="1fb75606d12e016463fbc63de704967c5b2bf9d5"
manifest=dict(steps=8640,seed=42,simulator_commit=reference["commit"],policy_b_sha256=policy_hash,
    fixed_scenarios=pairs, selection="4 cases per weather; building counts 4/4/3/3/3/3; improving, tied and high comfort-cost cases",
    baseline={name:reference["records"][name]["folder"] for name in pairs},
    machines={name:"laptop" if name in laptop else "PC" for name in pairs}, pc_limit=4,laptop_limit=3)
(root/"manifest.json").write_text(json.dumps(manifest,indent=2))
(root/"fixed-scenarios.txt").write_text("\n".join(pairs))
print(root,flush=True)
def remote_ps(script):
    encoded=base64.b64encode(script.encode("utf-16le")).decode()
    return subprocess.check_output(["ssh","-o","BatchMode=yes","smart-laptop","powershell -NoProfile -EncodedCommand "+encoded],text=True,stderr=subprocess.STDOUT)
setup=f"""
$ProgressPreference='SilentlyContinue'
$ErrorActionPreference='Stop'
if((hostname) -ne 'DESKTOP-IUOGKBS'){{throw 'hostname mismatch'}}
Set-Location '{remote_sim}'
if((git -c safe.directory=* rev-parse HEAD) -ne '{reference["commit"]}'){{throw 'simulator mismatch'}}
& ./.venv/Scripts/python.exe --version
New-Item -ItemType Directory -Path '{remote_root}' | Out-Null
"""
print(remote_ps(setup),flush=True)
for path in (root/"policy.py",root/runner.name):
    subprocess.run(["scp",str(path),"smart-laptop:"+remote_root+"/"],check=True)
# Validate remote source, config and weather data without initializing simulations.
check=f"""
import hashlib,json,pathlib,sys
s=pathlib.Path({remote_sim!r})
sys.path.insert(0,str(s))
from smart_buildings import evaluate
policy=pathlib.Path({(remote_root+'/policy.py')!r}).read_text()
assert hashlib.sha256(policy.encode()).hexdigest()=={policy_hash!r}
expected={ {name:hashlib.sha256((sim/'smart_buildings/training_scenarios'/name/'config.gin').read_text().encode()).hexdigest() for name in laptop}!r}
for name,digest in expected.items():
 p=s/'smart_buildings/training_scenarios'/name
 assert hashlib.sha256((p/'config.gin').read_text().encode()).hexdigest()==digest
 assert (p/'floor_plan.npy').is_file() and (p/'zone_map.npy').is_file()
print('LAPTOP ENV AND CONFIG VERIFIED')
"""
(root/"verify_remote.py").write_text(check)
subprocess.run(["scp",str(root/"verify_remote.py"),"smart-laptop:"+remote_root+"/"],check=True)
print(remote_ps(f"& '{remote_sim}/.venv/Scripts/python.exe' '{remote_root}/verify_remote.py'"),flush=True)
env=dict(os.environ,PYTHONPATH=f"{sim};{sim/'.venv/Lib/site-packages'}",PYTHONHASHSEED="42",MPLBACKEND="Agg",PYTHONIOENCODING="utf-8")
env.update({k:"1" for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS")})
started=time.perf_counter()
def execute(name):
    slug=name.replace("/","-")
    folder=root/slug
    if name in laptop:
        remote_folder=remote_root+"/"+slug
        script=f"""
$ProgressPreference='SilentlyContinue'
$env:PYTHONHASHSEED='42';$env:MPLBACKEND='Agg';$env:PYTHONIOENCODING='utf-8'
$env:OMP_NUM_THREADS='1';$env:MKL_NUM_THREADS='1';$env:OPENBLAS_NUM_THREADS='1';$env:NUMEXPR_NUM_THREADS='1'
& '{remote_sim}/.venv/Scripts/python.exe' -u '{remote_root}/{runner.name}' '{remote_root}/policy.py' '{name}' '{remote_folder}' '{remote_sim}'
exit $LASTEXITCODE
"""
        command=["ssh","-o","BatchMode=yes","smart-laptop","powershell -NoProfile -EncodedCommand "+base64.b64encode(script.encode("utf-16le")).decode()]
    else:
        command=[sys.executable,"-u",str(root/runner.name),str(root/"policy.py"),name,str(folder),str(sim)]
    (root/(slug+"-command.json")).write_text(json.dumps(command))
    with (root/(slug+"-evaluator.log")).open("w") as log:
        subprocess.run(command,env=env,cwd=sim,stdout=log,stderr=subprocess.STDOUT,check=True)
    if name in laptop:
        subprocess.run(["scp","-r","smart-laptop:"+remote_folder,str(root)],check=True)
    audit=json.loads((folder/"audit.json").read_text())
    assert audit["num_steps"]==8640 and audit["seed"]==42 and audit["policy_sha256"]==policy_hash
    assert audit["simulator_commit"]==reference["commit"] and audit["scenario"]==name
    config=sim/"smart_buildings/training_scenarios"/name/"config.gin"
    assert audit["config_canonical_sha256"]==hashlib.sha256(config.read_text().encode()).hexdigest()
    a=read(Path(reference["records"][name]["folder"])/"A/reward_components.csv")
    b=read(folder/"H-021/reward_components.csv")
    assert len(a)==len(b)==len(read(folder/"H-021/timeseries.csv"))==8640
    assert all(math.isfinite(float(v)) for row in b for k,v in row.items() if k!="timestamp")
    assert [(r["timestamp"],r["total_occupancy"]) for r in a]==[(r["timestamp"],r["total_occupancy"]) for r in b]
    short_folder=(old if (old/slug/"audit.json").exists() else short_root)/slug
    short=read(short_folder/"H-021/reward_components.csv")
    prefix_matches=short==b[:1440]
    rows=[]
    for segment,begin,end in (("full",0,8640),("first1440",0,1440),("remaining7200",1440,8640)):
        row=dict(scenario=name,segment=segment,machine=manifest["machines"][name],prefix_matches=prefix_matches)
        for arm,data in (("a",a[begin:end]),("b",b[begin:end])):
            row["score_"+arm]=-math.fsum(float(r["agent_reward"]) for r in data)/len(data)
            row["comfort_"+arm]=-math.fsum(float(r["normalized_productivity_regret"]) for r in data if float(r["total_occupancy"])>0)
            for metric,key in (("energy","normalized_energy_cost"),("carbon","normalized_carbon_emission")):
                row[metric+"_"+arm]=math.fsum(float(r[key]) for r in data)
        row["score_delta_pct"]=100*(row["score_b"]/row["score_a"]-1) if row["score_a"] else None
        for metric in ("comfort","energy","carbon"):row[metric+"_delta"]=row[metric+"_b"]-row[metric+"_a"]
        rows.append(row)
    (folder/"comparison.json").write_text(json.dumps(rows,indent=2))
    print(name,"VERIFIED",rows[0]["score_delta_pct"],"prefix",prefix_matches,flush=True)
    return rows

completed=[]
with ThreadPoolExecutor(max_workers=4) as pc,ThreadPoolExecutor(max_workers=3) as lap:
    futures=[(lap if name in laptop else pc).submit(execute,name) for name in pairs]
    for future in as_completed(futures):
        completed.extend(future.result())
        (root/"progress.json").write_text(json.dumps(dict(completed_cases=len(completed)//3,elapsed=time.perf_counter()-started),indent=2))
completed.sort(key=lambda r:(r["scenario"],r["segment"]))
with (root/"comparison.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,completed[0]);writer.writeheader();writer.writerows(completed)
summary={}
for segment in ("full","first1440","remaining7200"):
    rows=[r for r in completed if r["segment"]==segment]
    assert len(rows)==20
    mean_a=math.fsum(r["score_a"] for r in rows)/20
    mean_b=math.fsum(r["score_b"] for r in rows)/20
    summary[segment]=dict(mean_a=mean_a,mean_b=mean_b,improvement_pct=100*(1-mean_b/mean_a),
      better=sum(r["score_b"]<r["score_a"] for r in rows),worse=sum(r["score_b"]>r["score_a"] for r in rows),
      tied=sum(r["score_b"]==r["score_a"] for r in rows),comfort_violations=sum(r["comfort_delta"]>.001 for r in rows),
      worst=max(rows,key=lambda r:r["score_delta_pct"] if r["score_delta_pct"] is not None else -math.inf),
      mean_comfort_delta=math.fsum(r["comfort_delta"] for r in rows)/20,
      mean_energy_delta=math.fsum(r["energy_delta"] for r in rows)/20,
      mean_carbon_delta=math.fsum(r["carbon_delta"] for r in rows)/20)
summary["seconds"]=time.perf_counter()-started
(root/"summary.json").write_text(json.dumps(summary,indent=2))
print("VERIFIED 20/20",json.dumps(summary),flush=True)
