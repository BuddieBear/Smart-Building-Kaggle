import hashlib
from pathlib import Path
import torch
from gnn_net import GraphNets, load_safe
from skynet.policy import SkynetPolicy
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy
from smart_buildings.evaluate import validate_action

ROOT = Path(__file__).resolve().parent
GNN = "e5483721a48a99d50e1684d28c9dff48da00fe5894908a214b0ceaf70c7e4c51"
PPO = "8b1b4d0a4ff045760be670fbae2d559e02e63494439029bc3feb33af9bbb3e66"

class Controller:
    def __init__(self, building_meta_data, action_spec):
        torch.set_num_threads(1)
        for path, expected in [(ROOT/"gnn_weights_v1.pt", GNN), (ROOT/"skynet/skynet.pt", PPO)]:
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checkpoint integrity failed: {path.name}")
        ck = torch.load(ROOT/"skynet/skynet.pt", map_location="cpu", weights_only=True)
        self.net = load_safe(ROOT/"gnn_weights_v1.pt")
        self.net.hold = ck["args"].get("hold", 1)
        self.policy = SkynetPolicy(building_meta_data, action_spec, self.net, ck["params"],
                                   ck["args"]["scale"], PIDWaterResetPolicy, validate_action, ck["args"].get("latch",1))
        self.net.set_graph(self.policy.ix.zone_ahu,self.policy.ix.K)
        self.calls = 0
        self.net.register_forward_hook(self.count_forward)

    def count_forward(self, module, inputs, outputs):
        self.calls += 1

    def get_action(self, obs):
        if self.policy.net is not self.net or type(self.net) is not GraphNets:
            raise RuntimeError("Residual network changed")
        return self.policy.get_action(obs)
