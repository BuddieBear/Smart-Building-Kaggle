"""Decompose ClosingComfort score regressions using matched step logs."""
import csv
from collections import defaultdict
import json
from pathlib import Path

root = Path(__file__).resolve().parent
latest = root / "closing-gated-20261210-014136"
singapore = root / "closing-singapore-20261210-022240"
old = root.parent / "2026-11-29/https-docs-google-com-document-d/outputs/ML-Competition/results/recoveryfloor-closing-check-20261209"
metrics = ("agent_reward", "normalized_productivity_regret", "normalized_energy_cost",
           "normalized_carbon_emission", "electricity_energy_cost", "natural_gas_energy_cost")
reports = {}
for case, base, arm_a, arm_b in (("Singapore 4", latest, "singapore4-A", "singapore4-B"),
                                ("Singapore 1", singapore, "singapore1-A", "singapore1-B"),
                                ("Singapore 7", singapore, "singapore7-A", "singapore7-B"),
                                ("Phoenix 5", latest, "phoenix5-A", "phoenix5-B"),
                                ("Atlanta 8", latest, "atlanta8-A", "atlanta8-B"),
                                ("Phoenix 6", latest, "phoenix6-A", "phoenix6-B"),
                                ("Phoenix 8", old, "phoenix8-A", "phoenix8-B")):
    a, b = base / arm_a, base / arm_b
    assert json.loads((a / "manifest.json").read_text())["policy_sha256"].startswith("5ff9b451")
    assert json.loads((b / "manifest.json").read_text())["policy_sha256"].startswith("eb9ac36a")
    with (a / "RecoveryFloor/reward_components.csv").open() as fa, (b / "RecoveryFloor/reward_components.csv").open() as fb:
        rows = list(zip(csv.DictReader(fa), csv.DictReader(fb), strict=True))
    assert len(rows) == 8640
    daily = defaultdict(lambda: defaultdict(float))
    by_hour = defaultdict(float)
    total = defaultdict(float)
    action_hours = defaultdict(int)
    with (a / "actions.jsonl").open() as fa, (b / "actions.jsonl").open() as fb:
        actions = [x != y for x, y in zip(fa, fb, strict=True)]
    assert len(actions) == len(rows)
    first_actions = []
    closing = 0.0
    closing_components = defaultdict(float)
    closing_steps = []
    for (x, y), changed in zip(rows, actions, strict=True):
        stamp = x["timestamp"]
        assert stamp == y["timestamp"] and x["total_occupancy"] == y["total_occupancy"]
        for field in metrics:
            delta = float(y[field]) - float(x[field])
            if field in ("agent_reward", "normalized_productivity_regret"):
                delta = -delta
            daily[stamp[:10]][field] += delta
            total[field] += delta
            if stamp[11:16] == "19:00":
                closing_components[field] += delta
        delta = float(x["agent_reward"]) - float(y["agent_reward"])
        by_hour[stamp[11:13]] += delta
        if stamp[11:16] == "19:00":
            closing += delta
            closing_steps.append((delta, stamp, float(x["total_occupancy"]),
                                  float(y["electricity_energy_cost"])-float(x["electricity_energy_cost"])))
        if changed:
            action_hours[stamp[11:13]] += 1
            if len(first_actions) < 4:
                first_actions.append(stamp)
    summary = json.loads((a / "RecoveryFloor/summary.json").read_text())
    weights = {key: summary[f"{key}_weight"] for key in ("productivity", "energy", "carbon")}
    weighted = dict(zip(weights, (
        weights["productivity"] * total[metrics[1]] / len(rows),
        weights["energy"] * total[metrics[2]] / len(rows),
        weights["carbon"] * total[metrics[3]] / len(rows),
    )))
    top_days = sorted(daily.items(), key=lambda pair: pair[1]["agent_reward"], reverse=True)[:3]
    with (a / "RecoveryFloor/ahu_log.csv").open() as fa, (b / "RecoveryFloor/ahu_log.csv").open() as fb:
        ahu = {x["timestamp"].replace(" ", "T"): (x, y) for x, y in zip(csv.DictReader(fa), csv.DictReader(fb), strict=True)
               if "19:00:00" in x["timestamp"]}
    worst = []
    for delta, stamp, occupancy, electricity in sorted(closing_steps, reverse=True)[:3]:
        x, y = ahu[stamp]
        worst.append(dict(timestamp=stamp, delta_reward_loss=delta, occupancy=occupancy, electricity_delta=electricity,
                          ahu_on=[sum(int(row[k]) for k in row if k.startswith("ahu_run_cmds_")) for row in (x, y)]))
    reports[case] = dict(weighted=weighted, delta_score=total["agent_reward"]/len(rows),
                         total=dict(total), action_hours=dict(action_hours), first_actions=first_actions,
                         closing_reward_loss=closing, top_days=top_days,
                         closing_components=dict(closing_components),
                         worst_closing_steps=worst,
                         closing_harm_count=sum(d[0] > 1e-9 for d in closing_steps),
                         hours=sorted(by_hour.items(), key=lambda t: -t[1])[:5])
(latest / "closing_loss_audit.json").write_text(json.dumps(reports, indent=2))
print(json.dumps(reports, indent=2))
