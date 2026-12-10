"""Replay topology and equal-parameter controls without running the simulator."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/"src/gnn_v1"))
import gnn_net
import thermal_net
from walls import shared_walls

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("result",type=Path)
root = parser.parse_args().result
torch.set_num_threads(1)

# Three isolated rooms in ID-scanning order, deliberately different GNN order.
zmap = np.ones((9,15),dtype=int)
zmap[[0,-1],:] = 2
zmap[:,[0,-1]] = 2
for col in [2,6,10]:
    zmap[2:7,col:col+3] = 0
floor = zmap.copy()
floor[2:7,9] = 0  # logical partition with no physical wall
meta = dict(floor_plan=floor,zone_map=zmap)
adj,ids,contacts,*_ = shared_walls(meta,["VAV_3","VAV_1","VAV_2"])
assert list(contacts)==[(1,2)] and len(contacts[1,2])==5
assert adj[1,2]==adj[2,1]==1 and adj.sum()==2

torch.manual_seed(42)
a = gnn_net.GraphNets()
torch.manual_seed(42)
b = thermal_net.GraphNets()
assert all(torch.equal(p,q) for p,q in zip(a.parameters(),b.parameters(),strict=True))
with np.load(sorted((root/"record").rglob("samples.npz"))[0]) as r:
    z,ahu,plant = (torch.from_numpy(r[k][:3]) for k in ("z","a","p"))
    args = (z,torch.ones(z.shape[:2]),ahu,torch.ones(ahu.shape[:2]),plant,
            torch.from_numpy(r["zone_ahu"]).expand(3,-1))
    with torch.no_grad():
        b.set_walls(np.zeros_like(r["adj"]))
        y = a.propagate(*args)
        assert all(torch.equal(i,j) for i,j in zip(y,b.propagate(*args)))
        b.set_walls(r["adj"])
        sums = b.wall_mean.sum(1)[r["adj"].sum(1)>0]
        assert torch.allclose(sums,torch.ones_like(sums))
        delta = (b.propagate(*args)[0]-y[0]).abs().max().item()
        assert delta>0
print(json.dumps(dict(parameters=sum(v.numel() for v in a.parameters()),
                      zero_edge_exact=True, identical_initialization=True,
                      physically_open_partition_excluded=True,gnn_order_verified=True,
                      normalized_wall_mean=True, max_zone_output_difference=delta)))
