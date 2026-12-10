import csv
import json
import math
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
baseline = Path(manifest["baseline"])
result = []

for scenario in (sys.argv[1:] or manifest["scenarios"]):
    name = scenario.replace("/", "-")
    def rewards(folder):
        with (folder / "V2Safe/reward_components.csv").open(newline="") as handle:
            return list(csv.DictReader(handle))
    a, b = rewards(baseline / name), rewards(root / name)
    with (root / name / "actions.jsonl").open() as handle:
        actions = [json.loads(line) for line in handle]
    assert len(a) == len(b) == len(actions) == 8640
    assert all(x["timestamp"] == y["timestamp"] and
               float(x["total_occupancy"]) == float(y["total_occupancy"])
               for x,y in zip(a,b,strict=True))
    assert all(row["zone_occupancy"] is not None and
               abs(sum(row["zone_occupancy"])-float(y["total_occupancy"])) < 1e-4
               for row,y in zip(actions,b,strict=True))
    audit=json.loads((root / name / "audit.json").read_text())
    assert not audit["diagnostics"].get("occupancy_guarded_steps",0)
    def stats(rows):
        def total(key):
            return math.fsum(float(x[key]) for x in rows)
        return dict(score=-total("agent_reward")/8640,
                    comfort=-total("normalized_productivity_regret"),
                    gas=total("natural_gas_energy_cost"), electricity=total("electricity_energy_cost"),
                    carbon=total("carbon_emitted"))
    ma, mb = stats(a), stats(b)
    first = next((i for i,x in enumerate(actions) if x["blocked_zones"]),8640)
    assert all(float(x["agent_reward"]) == float(y["agent_reward"])
               for x,y in zip(a[:first],b[:first],strict=True))
    result.append(dict(scenario=scenario, baseline=ma, diagnostic=mb,
                       score_reduction_pct=100*(1-mb["score"]/ma["score"]),
                       blocked_steps=sum(bool(x["blocked_zones"]) for x in actions),
                       blocked_room_steps=sum(len(x["blocked_zones"]) for x in actions),
                       first_block=b[first]["timestamp"] if first<8640 else None))
if not sys.argv[1:]:
    (root / "comparison.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))

