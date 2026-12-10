"""Summarize both stages of X-18, keeping weather groups fixed before launch."""
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
m = json.loads((root / "manifest.json").read_text())
earlier = json.loads((Path(m["earlier_two"]) / "comparison.json").read_text())
expanded = json.loads((root / "comparison.json").read_text())
groups = {scenario: group for group, cases in m["scenario_groups"].items() for scenario in cases}
groups.update({"building_train_2/fairbanks_2": "extreme_cold", "building_train_2/phoenix_6": "extreme_hot"})

def summary(rows):
    a = mean(row["baseline"]["score"] for row in rows)
    b = mean(row["diagnostic"]["score"] for row in rows)
    return dict(cases=len(rows), score_a=a, score_b=b, reduction_pct=100*(a-b)/a,
                better=sum(row["diagnostic"]["score"]<row["baseline"]["score"] for row in rows),
                worse=sum(row["diagnostic"]["score"]>row["baseline"]["score"] for row in rows),
                ties=sum(row["diagnostic"]["score"]==row["baseline"]["score"] for row in rows))

assert len(expanded)==16 and len(earlier)==2
all_rows = earlier+expanded
result=dict(expanded=summary(expanded), all=summary(all_rows),
            by_weather={g:summary([r for r in all_rows if groups[r["scenario"]]==g])
                        for g in m["scenario_groups"]})
(root / "summary.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
