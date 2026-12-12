"""Compare H-027 against the matching prefixes of the frozen CleanDrift run."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
STEPS = MANIFEST["steps"]

def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))

def actions(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]

def metrics(rows):
    def total(key):
        return math.fsum(float(row[key]) for row in rows)
    return {
        "score": -total("agent_reward") / STEPS,
        "comfort": -total("normalized_productivity_regret"),
        "gas_cost": total("natural_gas_energy_cost"),
        "electricity_cost": total("electricity_energy_cost"),
        "carbon": total("carbon_emitted"),
    }

def main():
    summaries = []
    for name in MANIFEST["scenarios"]:
        folder = name.replace("/", "-")
        old = Path(MANIFEST["baseline"]) / folder
        new = ROOT / folder
        a = read_csv(old / "V2Safe/reward_components.csv")[:STEPS]
        b = read_csv(new / "V2Safe/reward_components.csv")
        aa = actions(old / "actions.jsonl")[:STEPS]
        ab = actions(new / "actions.jsonl")
        audit_a = json.loads((old / "audit.json").read_text())
        audit_b = json.loads((new / "audit.json").read_text())
        assert len(a) == len(b) == len(aa) == len(ab) == STEPS
        assert audit_b["num_steps"] == STEPS and audit_b["scenario"] == name
        assert audit_a["config_sha256"] == audit_b["config_sha256"]
        assert audit_b["policy_sha256"] == MANIFEST["policy_sha256"]
        assert not audit_b["diagnostics"].get("occupancy_guarded_steps", 0)
        assert all(math.isfinite(float(row["agent_reward"])) for row in b)
        assert math.isclose(metrics(b)["score"], -audit_b["mean_reward"], abs_tol=1e-12)
        assert [row["timestamp"] for row in a] == [row["timestamp"] for row in b]
        assert [float(row["total_occupancy"]) for row in a] == [float(row["total_occupancy"]) for row in b]
        changes = []
        triggers = []
        for index, (before, after) in enumerate(zip(aa, ab, strict=True)):
            assert before["step"] == after["step"] == index
            if after["h027_zones"]:
                triggers.append(index)
            if before["discrete"] != after["discrete"] or before["continuous"] != after["continuous"]:
                changes.append(index)
        if changes:
            assert triggers and changes[0] >= triggers[0]
        else:
            assert all(float(x["agent_reward"]) == float(y["agent_reward"]) for x,y in zip(a,b,strict=True))
        ma,mb = metrics(a),metrics(b)
        row = dict(scenario=name, seconds=audit_b["seconds"], trigger_steps=len(triggers),
                   changed_action_steps=len(changes), first_trigger=b[triggers[0]]["timestamp"] if triggers else "",
                   first_changed=b[changes[0]]["timestamp"] if changes else "")
        for key in ma:
            row[key+"_a"] = ma[key]
            row[key+"_b"] = mb[key]
        row["improvement_pct"] = 100*(ma["score"]-mb["score"])/ma["score"]
        summaries.append(row)
    with (ROOT/"comparison.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    print(json.dumps(summaries,indent=2))

if __name__ == "__main__":
    main()
