"""Describe actual occupied shortfalls and matched room pairs; compare paired rollouts."""
import json
import math
from datetime import datetime
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fairbanks_recovery_results"


def describe(path, row):
    with np.load(path) as trace:
        rooms, ahus, areas = trace["rooms"], trace["ahus"], trace["area"]
        occ, cold, hot, coil = (trace[k].astype(float) for k in ("occupancy", "cold_K", "hot_K", "coil_W"))
        dates = [datetime.fromisoformat(t) for t in trace["times"]]
        opening = int(trace["open_hour"])
    hours = np.array([t.hour for t in dates])
    cold_degree = occ * cold / 12
    hot_degree = occ * hot / 12
    degree = cold_degree + hot_degree
    assert math.isclose(float(degree.sum()), row["person_degree_hours"], abs_tol=1e-5)
    hourly = {str(h): float(degree[hours == h].sum()) for h in range(24)}
    by_day = {}
    for t, value in zip(dates, degree.sum(axis=1)):
        day = str(t.date())
        by_day[day] = by_day.get(day, 0) + float(value)
    arrival_degree = 0.0
    days = np.asarray([t.date().toordinal() for t in dates])
    for day in np.unique(days):
        indices = np.flatnonzero(days == day)
        for z in range(len(rooms)):
            present = indices[occ[indices, z] > 0]
            if present.size:
                start = present[0]
                arrival_degree += float(degree[start:min(start+12,indices[-1]+1), z].sum())
    i, z = np.unravel_index(np.argmax(degree), degree.shape)
    peak = dict(time=str(dates[i]), room=rooms[z], people=float(occ[i,z]), cold_K=cold[i,z], hot_K=hot[i,z])
    zone_rows = [dict(room=z, ahu=ahus[i], area_m2=float(areas[i]),
                      person_hours=float(occ[:, i].sum()/12), degree_hours=float(degree[:, i].sum()),
                      cold_degree_hours=float(cold_degree[:, i].sum()), hot_degree_hours=float(hot_degree[:, i].sum()),
                      reheat_kwh=float(coil[:, i].sum()/12000),
                      peak_hour=int(np.argmax([degree[hours == h, i].sum() for h in range(24)])))
                 for i, z in enumerate(rooms)]
    pairs = []
    for a, b in combinations(np.argsort(areas), 2):
        if ahus[a] != ahus[b] or areas[b] < 1.25 * areas[a]:
            continue
        mask = (occ[:, a] > 0) & (occ[:, a] == occ[:, b])
        if mask.any():
            pairs.append(dict(small=rooms[a], large=rooms[b], intervals=int(mask.sum()),
                              matched_person_hours=float(occ[mask, a].sum()/12),
                              small_sum_w=float(coil[mask, a].sum()), large_sum_w=float(coil[mask, b].sum()),
                              small_degree_hours=float(degree[mask, a].sum()), large_degree_hours=float(degree[mask, b].sum())))
    matched = sum(p["intervals"] for p in pairs)
    matched_hours = sum(p["matched_person_hours"] for p in pairs)
    area_comparison = {"pairs": len(pairs), "pair_intervals": matched}
    if matched:
        for side in ("small", "large"):
            area_comparison[side + "_mean_reheat_kw"] = sum(p[side+"_sum_w"] for p in pairs) / matched / 1000
            area_comparison[side + "_degree_hours_per_100_person_hours"] = (
                100 * sum(p[side+"_degree_hours"] for p in pairs) / matched_hours)
    return dict(opening=opening, first_timestamp=str(dates[0]), last_timestamp=str(dates[-1]),
                degree_hours_by_hour=hourly, degree_hours_by_day=by_day,
                first_two_hours=sum(hourly[str((opening+i)%24)] for i in range(2)),
                first_hour_from_room_arrival=arrival_degree, worst_interval=peak,
                zones=sorted(zone_rows, key=lambda r: -r["degree_hours"]), area_comparison=area_comparison,
                matched_pairs=pairs)


def read(path):
    return json.loads(path.read_text())


def main():
    base = {r["scenario"]: read(ROOT / r["candidate_path"]) for r in
            read(ROOT / "zone_margin_results/comparison.json")["scenarios"] if r["variant"] == "fan"}
    traces, candidate_traces, paired = {}, {}, {}
    for path in sorted(OUT.glob("**/8640/*.json")):
        row = read(path)
        ref = base.get(row["scenario"])
        if ref is None:
            reference_path = path.with_name("baseline.json")
            if not reference_path.exists():
                continue
            ref = read(reference_path)
        assert ref["steps"] == row["steps"] == 8640 and row["guarded"] == ref["guarded"] == 0
        assert math.isclose(row["person_hours"], ref["person_hours"], abs_tol=1e-5)
        if row["method"] == "baseline":
            assert math.isclose(row["reward"], ref["reward"], rel_tol=1e-9)
            if path.with_suffix(".npz").exists():
                traces[row["scenario"]] = describe(path.with_suffix(".npz"), row)
            continue
        if path.with_suffix(".npz").exists():
            candidate_traces[row["scenario"] + "/" + row["method"]] = describe(path.with_suffix(".npz"), row)
        def metrics(r):
            return dict(score=abs(r["reward"])/8640, degree_hours=r["person_degree_hours"],
                        outside_hours=r["outside_person_hours"], **r["components"])
        paired.setdefault(row["method"], []).append(dict(case=row["scenario"], base=metrics(ref), new=metrics(row)))
    report = dict(traces=traces, candidate_traces=candidate_traces, comparisons=paired, aggregates={})
    for method, rows in paired.items():
        for split in ("training", "generated"):
            group = [r for r in rows if r["case"].startswith("generated/") == (split=="generated")]
            if not group:
                continue
            totals = {arm: {k: (mean if k=="score" else sum)(r[arm][k] for r in group)
                            for k in group[0][arm]} for arm in ("base", "new")}
            report["aggregates"][f"{method}/{split}"] = dict(n=len(group), **totals)
    (OUT / "findings.json").write_text(json.dumps(report, indent=2))
    for case, t in traces.items():
        total = sum(t["degree_hours_by_hour"].values())
        print(case, round(total,3), "first 2h", round(t["first_two_hours"],3),
              [(z["room"], round(z["degree_hours"],2)) for z in t["zones"][:3]])
    for method, v in report["aggregates"].items():
        print(method, v["n"],100*(1-v["new"]["score"]/v["base"]["score"]),
              v["base"]["degree_hours"],v["new"]["degree_hours"])


if __name__ == "__main__":
    main()
