"""One CPU job. Called by run.py in separate processes to isolate Gin and RNG."""
import json
import os
import sys
import random
from pathlib import Path

here = Path(__file__).resolve().parent
src = here.parents[1] / "src/gnn_v1"
kit, root = map(lambda s: Path(s).resolve(), sys.argv[1:3])
mode, scenario_name, arm, length = sys.argv[3:]
steps = int(length)
sys.path[:0] = [str(src), str(kit)]
os.chdir(kit)
import numpy as np
import torch
import gnn_net
import thermal_net
from skynet.features import BuildingIndex
from skynet.nets import FlatNets
from skynet.policy import SkynetPolicy
from smart_buildings import evaluate as ev
from walls import shared_walls, save_graph
from controller import PPO, GNN
from hashlib import sha256

def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(42)
random.seed(42)
np.random.seed(42)
original = src/"gnn_weights_v1.pt"
teacher = src/"skynet/skynet.pt"
assert digest(original) == GNN and digest(teacher) == PPO
cfg = torch.load(original,weights_only=True,map_location="cpu")["cfg"]
dest = root/mode/arm/scenario_name
dest.mkdir(parents=True, exist_ok=False)
cls = gnn_net.GraphNets if arm == "base" else thermal_net.GraphNets

if mode == "train":
    files = sorted((root/"record"/"teacher").glob("*/*/samples.npz"))
    assert len(files) == 2
    episodes = [{k:torch.from_numpy(v) for k,v in np.load(f).items()} for f in files]
    net = cls(**cfg)
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00005)
    rng = np.random.default_rng(42)
    history = []
    for step in range(steps):
        ep = episodes[rng.integers(len(episodes))]
        idx = rng.integers(len(ep["z"]),size=32)
        z,a,p = (ep[k][idx] for k in ("z","a","p"))
        zm,am = torch.ones(z.shape[:2]),torch.ones(a.shape[:2])
        if arm == "thermal":
            net.set_walls(ep["adj"])
        predictions = net.propagate(z,zm,a,am,p,ep["zone_ahu"].expand(len(idx),-1))
        loss = sum(torch.nn.functional.mse_loss(x,ep[k][idx]) for x,k in zip(predictions,("mz","ma","mp")))
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1)
        opt.step()
        scheduler.step()
        history.append(loss.item())
    torch.save(dict(cfg=cfg,state=net.state_dict()),dest/"weights.pt")
    save_json(dest/"training.json",dict(seed=42,updates=steps,batch=32,cfg=cfg,
              data={str(f.relative_to(root)):digest(f) for f in files},loss=history))
    sys.exit()

scenario = kit/"smart_buildings/training_scenarios"/scenario_name
env = ev.load_hybrid_environment(scenario/"config.gin")
env.metrics_path = None
env._occupancy_normalization_constant = 125.
meta = ev.create_building_meta_data(env,scenario)
ix = BuildingIndex(meta)
graph = shared_walls(meta,ix.zone_vav)
if mode == "geometry":
    save_graph(graph,dest)
    print(scenario_name,len(graph[1]),len(graph[2]))
    sys.exit()
ck = torch.load(teacher,map_location="cpu",weights_only=True)
if mode == "record":
    net = gnn_net.Recorder(FlatNets.from_checkpoint(ck))
    net.hold = ck["args"].get("hold",1)
else:
    weights = root/"train"/arm/"paired"/"weights.pt"
    net = cls(**cfg)
    net.load_state_dict(torch.load(weights,weights_only=True)["state"])
    net.eval()
    net.hold = ck["args"].get("hold",1)
    if arm == "thermal":
        net.set_walls(graph[0])
net.set_graph(ix.zone_ahu,ix.K)
policy = SkynetPolicy(meta,env.action_spec(),net,ck["params"],ck["args"]["scale"],
                      ev.PIDWaterResetPolicy,ev.validate_action,ck["args"].get("latch",1))
tracker = ev.SimulationTracker(env,vmin=280,vmax=310,capture_snapshots=False)
summary = ev.run_policy(env,tracker,policy,steps)
assert summary["num_steps"] == steps and np.isfinite(tracker.rewards).all()
if mode == "record":
    assert len(net.z) == steps
    np.savez_compressed(dest/"samples.npz",z=net.z,a=net.a,p=net.p,mz=net.mz,ma=net.ma,
                        mp=net.mp,adj=graph[0],zone_ahu=ix.zone_ahu)
else:
    data = ev.save_data(tracker,dest,arm)
    assert np.isclose(data["total_reward"], .6*data["total_normalized_productivity_regret"]
                      -.2*data["total_normalized_energy_cost"]-.2*data["total_normalized_carbon_emission"],rtol=1e-6)
    summary.update(data,checkpoint=digest(weights),score=abs(summary["mean_reward"]))
save_json(dest/"audit.json",summary)
