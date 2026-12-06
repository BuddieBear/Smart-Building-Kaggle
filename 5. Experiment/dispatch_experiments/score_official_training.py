"""Verify all matched episodes and save official scorer output and comfort totals."""
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent / "official_8640"
kit = root.parents[1] / "starter-kit-main/starter-kit-main"
manifest = (kit / "smart_buildings/training_set.yaml").read_text()
cases = [f"{b}/{w}" for b, w in re.findall(r"- building: (\S+)\s+weather: (\S+)", manifest)]
assert len(set(cases)) == len(cases) == 30
policies = ("GroupPolicy", "HeatingEconomy")
report = {"policies": {}, "scenario_deltas": {}}
rows = {}
for name in policies:
    data = {s: json.loads((root / s / name / "summary.json").read_text()) for s in cases}
    rows[name] = data
    assert all(r["total_steps"] == 8640 and r["scenario"] == s and r["policy"] == name
               and r["person_hours"] > 0 and r["components"] is not None for s, r in data.items())
    result = subprocess.run([sys.executable, str(kit / "score_leaderboard.py"), str(root),
                             "--policy", name, "--expect", "30"], capture_output=True, text=True, check=True)
    assert "over 30 scenarios" in result.stdout
    (root / f"{name}_score.txt").write_text(result.stdout)
    total = {k: sum(r[k] for r in data.values()) for k in
             ("total_steps", "person_hours", "outside_person_hours", "person_degree_hours", "guarded")}
    total["score"] = mean(abs(r["total_reward"]) / 8640 for r in data.values())
    assert f"{total['score']:.5f}" in result.stdout.split("over 30 scenarios")[0]
    total["outside_percent"] = 100 * total["outside_person_hours"] / total["person_hours"]
    total["components"] = {k: sum(r["components"][k] for r in data.values())
                           for k in next(iter(data.values()))["components"]}
    total["mean_worst_zone_at_opening_K"] = mean(v for r in data.values() for v in r["opening_worst_zone_K"])
    report["policies"][name] = total
for s in cases:
    a, b = (rows[name][s] for name in policies)
    assert math.isclose(a["person_hours"], b["person_hours"], rel_tol=0, abs_tol=1e-5)
    report["scenario_deltas"][s] = {k: b[k] - a[k] for k in
                                     ("total_reward", "outside_person_hours", "person_degree_hours")}
(root / "comparison.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
