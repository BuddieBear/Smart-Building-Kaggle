"""Summarize time-aligned occupied temperature excursions and actual coil response."""
from datetime import datetime
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "v2safe_fairbanks_results"


def describe(path):
    row = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as tr:
        times = [datetime.fromisoformat(t) for t in tr["times"]]
        hour = np.array([t.hour for t in times])
        days = np.array([str(t.date()) for t in times])
        occ, cold, hot, watts, valve, cmd = [tr[k].astype(float) for k in
                                             ("occupancy", "cold_K", "hot_K", "coil_W", "valve", "command")]
        rooms, ahus = tr["rooms"].astype(str), tr["ahus"].astype(str)
        opening = float(tr["open_hour"])
        pump, water = tr["pump_bar"], tr["water_target_K"]
        released = tr["released"] if "released" in tr else None
    c, h = cold * occ / 12, hot * occ / 12
    total = c + h
    assert abs(total.sum() - row["person_degree_hours"]) < 1e-5
    assert abs(np.where(total > 0, occ / 12, 0).sum() - row["outside_person_hours"]) < 1e-5
    # Inclusive current step versus previous 12 completed steps.
    heating = watts > 1
    cumulative = np.vstack([np.zeros((1, len(rooms))), np.cumsum(heating, axis=0)])
    ix = np.arange(len(times))
    prior = cumulative[ix] - cumulative[np.maximum(0, ix - 12)]
    def cold_share(mask):
        return float((c * mask).sum() / c.sum()) if c.sum() else None
    by_room = sorted([dict(zone=z, ahu=ahus[j], cold_pdh=c[:, j].sum(), hot_pdh=h[:, j].sum())
                      for j, z in enumerate(rooms)], key=lambda d: -(d["cold_pdh"] + d["hot_pdh"]))
    if released is not None:
        for item in by_room:
            j = list(rooms).index(item["zone"])
            item["cold_pdh_while_marked_empty"] = float((c[:, j] * released[:, j]).sum())
    i, j = np.unravel_index(total.argmax(), total.shape)
    events = []
    for day in np.unique(days):
        within = np.flatnonzero(days == day)
        for z in range(len(rooms)):
            arrived = within[occ[within, z] > 0]
            if not len(arrived):
                continue
            a = arrived[0]
            loss = c[a:a + 12, z].sum()
            if loss == 0:
                continue
            pre = np.arange(max(0, a-72), a)
            before = pre[heating[pre,z]]
            events.append(dict(zone=rooms[z], arrival=str(times[a]), first_hour_cold_pdh=float(loss),
                               heating_minutes_in_previous_hour=int(5 * prior[a,z]),
                               first_heat_minutes_before_arrival_in_6h=int(5*(a-before[0])) if len(before) else None,
                               max_valve_prior_hour=float(valve[max(0,a-12):a,z].max()) if a else None))
    return dict(opening=opening, cold_pdh=c.sum(), hot_pdh=h.sum(),
                per_hour={str(t):float(total[hour==t].sum()) for t in range(24)},
                per_day={d:float(total[days==d].sum()) for d in np.unique(days)},
                zones=by_room, arrival_events=sorted(events,key=lambda e:-e["first_hour_cold_pdh"]),
                cold_pdh_fraction=dict(actual_valve_ge_95=cold_share(valve>=.95), command_ge_95=cold_share(cmd>=.95),
                                       actual_coil_on=cold_share(heating), prior_hour_no_heat=cold_share(prior==0),
                                       prior_hour_heat_at_least_45min=cold_share(prior>=9),
                                       valve_ge_95_and_pump_ge_19=cold_share((valve>=.95)&(pump[:,None]>=19)),
                                       commanded_water_ge_345=cold_share(water[:,None]>=345)),
                worst_interval=dict(time=str(times[i]),zone=rooms[j],ahu=ahus[j],people=occ[i,j],
                                    cold_K=cold[i,j],hot_K=hot[i,j],actual_valve=valve[i,j],
                                    reheat_W=watts[i,j],prior_hour_heat_minutes=int(5*prior[i,j])))


if __name__ == "__main__":
    for path in ROOT.glob("*/*/*.npz"):
        result = describe(path)
        path.with_suffix(".diagnosis.json").write_text(json.dumps(result, indent=2))
        print(path.parent.name, path.stem, result["cold_pdh"], result["hot_pdh"], result["cold_pdh_fraction"],
              result["zones"][:3], result["arrival_events"][:1], result["worst_interval"])
