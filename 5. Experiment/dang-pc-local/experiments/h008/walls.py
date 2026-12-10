"""Extract one unweighted edge for rooms on opposite faces of a wall cell."""
import json
from collections import defaultdict

import numpy as np
from smart_buildings.smart_control.simulator import building_utils as bu


def shared_walls(meta, vavs):
    floor, _ = bu.guarantee_air_padding_in_frame(meta["floor_plan"])
    zones, _ = bu.guarantee_air_padding_in_frame(meta["zone_map"])
    labels = bu.process_and_run_connected_components(zones)
    ids = [int(name.removeprefix("VAV_")) for name in vavs]
    if (floor.shape != labels.shape or len(set(ids)) != len(ids)
            or set(ids) != set(np.unique(labels[labels > 0]))):
        raise ValueError("Cannot map component IDs bijectively to GNN nodes")
    contacts = defaultdict(list)
    for axis in (0, 1):
        rooms = np.moveaxis(labels, axis, 0)
        walls = np.moveaxis(floor, axis, 0)[1:-1] == 1
        a, b = rooms[:-2], rooms[2:]
        for i, j in np.argwhere(walls & (a > 0) & (b > 0) & (a != b)):
            key = tuple(sorted((int(a[i,j]), int(b[i,j]))))
            contacts[key].append((int(i+1), int(j)) if axis == 0 else (int(j), int(i+1)))
    if not contacts:
        raise ValueError("No verified wall contacts")
    adj = np.zeros((len(ids), len(ids)), np.float32)
    for a, b in contacts:
        u, v = ids.index(a), ids.index(b)
        adj[u,v] = adj[v,u] = 1
    return adj, ids, contacts, labels, floor


def save_graph(graph, path):
    import matplotlib.pyplot as plt
    adj, ids, contacts, labels, floor = graph
    centers = {i:np.argwhere(labels == i).mean(axis=0)[::-1] for i in ids}
    edges = []
    fig, ax = plt.subplots(figsize=(8, 12), layout="constrained")
    ax.imshow(np.where(floor == 1, 0.2, np.where(floor == 2, .8, 1)), cmap="gray", vmin=0, vmax=1)
    for (a,b), cells in sorted(contacts.items()):
        y,x = cells[len(cells)//2]
        points = np.array([centers[a], [x,y], centers[b]])
        ax.plot(*points.T, color="#237862", linewidth=1)
        ax.plot(x,y,'.',color="#ed7000")
        edges.append(dict(rooms=[a,b], wall_cells=cells))
    for i,(x,y) in centers.items():
        ax.text(x,y,str(i),ha="center",va="center",fontsize=7,bbox=dict(facecolor="white",edgecolor="none",pad=.5))
    ax.set_title(path.name+" · shared walls (orange) / room IDs")
    ax.axis("off")
    fig.savefig(path/"graph.png",dpi=150)
    plt.close(fig)
    (path/"edges.json").write_text(json.dumps(dict(node_order=ids,edges=edges)))
