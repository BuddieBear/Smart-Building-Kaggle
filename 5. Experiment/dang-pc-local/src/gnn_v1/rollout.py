import os, sys, time, json, random, platform
from pathlib import Path
kit, dest, steps = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3])
if os.environ.get("TORCH_LIB_ROOT"):
    sys.path.append(os.environ["TORCH_LIB_ROOT"])
os.chdir(kit)
sys.path.insert(0,str(kit))
import numpy as np
import torch
from smart_buildings import evaluate as ev
from controller import Controller, GNN, PPO

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
scenario = kit/"smart_buildings/training_scenarios/building_train_1/fairbanks_1"
t = time.perf_counter()
env = ev.load_hybrid_environment(scenario/"config.gin")
tracker = ev.SimulationTracker(env,vmin=280,vmax=310,capture_snapshots=False)
env.metrics_path = None
env._occupancy_normalization_constant = 125.0
policy = Controller(ev.create_building_meta_data(env,scenario),env.action_spec())
r = ev.run_policy(env,tracker,policy,steps)
runtime = time.perf_counter()-t
if r["num_steps"] != steps or policy.calls == 0:
    raise RuntimeError(f"steps={r['num_steps']}, GNN calls={policy.calls}")
dest.mkdir(parents=True,exist_ok=True)
summary = ev.save_data(tracker,dest,"gnn")
report = dict(scenario=scenario.parent.name+"/"+scenario.name,requested=steps,seed=42,
              torch=torch.__version__,python=platform.python_version(),numpy=np.__version__,
              device="cpu",gnn_sha256=GNN,ppo_sha256=PPO,forward_calls=policy.calls,
              cfg=policy.net.cfg,hold=policy.net.hold,supervisor=False,wall_seconds=runtime,
              scenario_score=abs(r["mean_reward"]) if steps==8640 else None,**summary)
(dest/"audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
print(report,flush=True)
