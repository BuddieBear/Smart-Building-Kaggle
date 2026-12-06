"""Summarize matched full episodes written by run.py as full_*.json."""
import json
from pathlib import Path
from statistics import mean


def comfort(row):
    return 100 * row["outside_person_hours"] / row["person_hours"]


def summarize(directory):
    pairs = []
    for path in sorted(directory.glob("full_*.json")):
        rows = {r["policy"]: r for r in json.loads(path.read_text())}
        if "HeatingEconomy" not in rows:
            continue
        base, candidate = rows["GroupPolicy"], rows["HeatingEconomy"]
        assert base["finished"] and candidate["finished"]
        assert base["steps"] == candidate["steps"]
        assert base["scenario"] == candidate["scenario"]
        assert base["guarded"] == candidate["guarded"] == 0
        assert abs(base["person_hours"] - candidate["person_hours"]) < 1e-5
        pairs.append((base, candidate))
        print(base["scenario"], json.dumps({
            "baseline_reward": base["reward"], "candidate_reward": candidate["reward"],
            "delta_reward": candidate["reward"] - base["reward"],
            "baseline_outside_pct": comfort(base), "candidate_outside_pct": comfort(candidate),
            "delta_person_degree_hours": candidate["person_degree_hours"] - base["person_degree_hours"],
            "delta_mean_opening_miss_K": mean(candidate["opening_worst_zone_K"]) - mean(base["opening_worst_zone_K"]),
        }))
    if pairs:
        for group in zip(*pairs):
            totals = {k: sum(r[k] for r in group) for k in
                      ("reward", "steps", "person_hours", "outside_person_hours", "person_degree_hours")}
            totals["outside_pct"] = comfort(totals)
            totals["mean_occupied_miss_K"] = totals["person_degree_hours"] / totals["person_hours"]
            totals["mean_opening_miss_K"] = mean(v for r in group for v in r["opening_worst_zone_K"])
            totals["components"] = {k: sum(r["components"][k] for r in group) for k in group[0]["components"]}
            print(group[0]["policy"], json.dumps(totals))


if __name__ == "__main__":
    summarize(Path(__file__).resolve().parent)
