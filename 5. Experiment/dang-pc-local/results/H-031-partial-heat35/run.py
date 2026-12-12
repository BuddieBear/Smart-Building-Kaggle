"""Pinned SuperV3 paired evaluation. Run: python run.py batch"""
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent
KIT = ROOT.parents[3] / "work/starter-kit"
BASE = RESULTS / "superv3-minneapolis2/source.ipynb"
CASES = ["building_train_1/fairbanks_1", "building_train_2/fairbanks_2",
         "building_train_8/fairbanks_8", "building_train_1/denver_7",
         "building_train_2/atlanta_3", "building_train_1/phoenix_5",
         "building_train_1/singapore_8", "building_train_8/minneapolis_2"]
HASH = "1280cd1a8ff73f223605add25968b3d0bd234bd1db925d7a26855614c74e44bc"
digest = lambda data: hashlib.sha256(data).hexdigest()
if not BASE.is_file() and "SMART_BUILDINGS_GROUP_REPO" in os.environ:
    BASE = Path(os.environ["SMART_BUILDINGS_GROUP_REPO"]) / "3. Our Solutions/V2CD_SuperV3 - Kaggle submission.ipynb"
source = "\n\n".join("".join(c["source"]) for c in json.loads(BASE.read_bytes())["cells"][2:5])
assert digest(source.encode()) == HASH
anchor = "        return low, high, now, engaged\n\n    def _dispatch"
offset = source.rindex(anchor)
change = """        if now and engaged and hour >= 13 and self.leaving and not self.sense_dead and not self.day_off:
            cap = self._capacity()
            partial = (self.departures > 0) & (self.fused_leaves < cap) & (~self.released)
            lower = self.comfort[0] - 0.35
            changed = partial & (low > lower)
            self.partial_zone_steps = getattr(self, "partial_zone_steps", 0) + int(changed.sum())
            low = np.where(changed, lower, low)

"""
variant = source[:offset] + change + source[offset:]
def cfg(case):
    fixtures = RESULTS / "recoveryfloor-minneapolis-fixtures" if "minneapolis" in case else KIT / "smart_buildings/training_scenarios"
    return fixtures / case / "config.gin"

def worker(case, arm):
    import numpy as np
    from smart_buildings import evaluate as ev
    path = ROOT / case.replace("/", "-") / arm
    path.mkdir(parents=True, exist_ok=False)
    random.seed(42)
    np.random.seed(42)
    code = source if arm == "A" else variant
    scope = {"__name__": "h031"}
    exec(compile(code, arm, "exec"), scope)
    config = cfg(case)
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    meta = ev.create_building_meta_data(env, config.parent)
    policy = ev.initialize_policy(scope["V2CD_SuperV3"], meta, env.action_spec())
    tracker = ev.SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    tracker.reset()
    obs = tracker.last_obs
    start = time.perf_counter()
    with (path / "actions.jsonl").open("x") as actions:
        for step in range(1,8641):
            action = ev.validate_action(ev.get_policy_action(policy,obs),env.action_spec())
            actions.write(json.dumps({k:v.tolist() for k,v in action.items()}, separators=(",",":"))+"\n")
            obs, reward, terminated, truncated, _ = tracker.step(action)
            if step % 720 == 0:
                print(case,arm,step,flush=True)
            if terminated or truncated:
                break
    assert len(tracker.rewards)==8640 and np.isfinite(tracker.rewards).all()
    ev.save_data(tracker,path,arm)
    info=dict(case=case,arm=arm,steps=step,seed=42,score=-float(np.mean(tracker.rewards)),
              config=digest(config.read_bytes()),policy=digest(code.encode()),
              partial_zone_steps=getattr(policy,"partial_zone_steps",0),
              seconds=time.perf_counter()-start)
    (path/"result.json").write_text(json.dumps(info,indent=2))

def task(job):
    case,arm=job
    log=ROOT/(case.replace("/","-")+"-"+arm+".log")
    with log.open("x") as f:
        subprocess.run([sys.executable,__file__,case,arm],stdout=f,stderr=subprocess.STDOUT,check=True)
    print(case,arm,"complete",flush=True)

if __name__ == "__main__":
    os.chdir(KIT)
    sys.path[:0]=[str(KIT),str(KIT/".venv/Lib/site-packages")]
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
    if sys.argv[1]=="batch":
        revision=subprocess.check_output(["git","-c",f"safe.directory={KIT.as_posix()}","-C",str(KIT),"rev-parse","HEAD"],text=True).strip()
        assert revision=="1fb75606d12e016463fbc63de704967c5b2bf9d5"
        old=json.loads((RESULTS/"superv3-minneapolis2/B/audit.json").read_bytes())
        m=old["manifest"]
        assert old["num_steps"]==8640 and m["policy_sha256"]["B"]==HASH and m["seed"]==42 and m["simulator"]==revision and m["scenario"]==CASES[-1] and m["config_sha256"]==digest(cfg(CASES[-1]).read_bytes())
        manifest=dict(cases=CASES,seed=42,steps=8640,simulator=revision,A=HASH,B=digest(variant.encode()),native_threads=1,workers=4,
                      config={c:digest(cfg(c).read_bytes()) for c in CASES}, reused_A="superv3-minneapolis2/B")
        (ROOT/"manifest.json").write_text(json.dumps(manifest,indent=2))
        jobs=[(c,a) for c in CASES for a in ("A","B") if (c,a)!=(CASES[-1],"A")]
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(task,jobs))
    else:
        if (ROOT/"pause-after-first-four").exists() and sys.argv[1] not in CASES[:2]:
            print("Deferred before simulator initialization at user request.", flush=True)
        else:
            worker(*sys.argv[1:])

