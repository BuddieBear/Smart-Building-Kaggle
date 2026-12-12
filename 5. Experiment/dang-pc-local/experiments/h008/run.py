"""Reproduce the paired H-008 CPU experiment in a NEW result directory."""
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
kit, root = [Path(x).resolve() for x in sys.argv[1:]]
root.mkdir(parents=True,exist_ok=False)
train = ["building_train_1/atlanta_2","building_train_4/phoenix_8"]
test = ["building_train_8/fairbanks_8","building_train_7/singapore_6"]
env = dict(os.environ,PYTHONHASHSEED="42",MPLBACKEND="Agg",OMP_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
def job(spec):
    mode,scenario,arm,steps = spec
    log = root / ("-".join([mode,scenario.replace("/","-"),arm])+".log")
    with log.open("x") as stream:
        subprocess.run([sys.executable,str(here/"job.py"),str(kit),str(root),mode,scenario,arm,str(steps)],
                       stdout=stream,stderr=subprocess.STDOUT,env=env,check=True)
    print(mode,scenario,arm,flush=True)
stages = [[("geometry",s,"map",0) for s in train+test],
          [("record",s,"teacher",864) for s in train],
          [("train","paired",a,1000) for a in ("base","thermal")]]
for mode,steps in [("smoke",288),("full",8640)]:
    stages.append([(mode,s,a,steps) for s in test for a in ("base","thermal")])
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    for stage in stages:
        list(pool.map(job,stage))
from compare import summarize
summarize(root)
