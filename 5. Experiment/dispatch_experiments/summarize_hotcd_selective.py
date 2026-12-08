"""Compare equal-weighted case scores and summed occupancy-weighted comfort."""
import json
import sys
from pathlib import Path
from statistics import mean
root=Path(__file__).resolve().parent
out=root/"hotcd_selective_results"
def read(f):
    return json.loads(f.read_text())
arm_name="coolnight" if "--coolnight" in sys.argv else "selective"
rows={}
for f in out.glob("*/*/"+arm_name+".json"):
    s=read(f)
    c=s["scenario"]
    control=f.with_name("control.json")
    h=read(control if control.exists() else root/"combined_results"/c/"8640/V2Safe_HotCD_Final.json")
    d=read(root/"cleandrift_a5d_month"/c/"V2Safe_CleanDrift.json")
    assert all(r["scenario"]==c and r["steps"]==8640 and not r["guarded"] and abs(r["person_hours"]-s["person_hours"])<1e-6 for r in (h,d,s))
    rows[c]=(s,h,d)
assert len(rows)==30
def metrics(group):
    return [mean(x["score"] for x in group),sum(x["outside_person_hours"] for x in group),sum(x["person_degree_hours"] for x in group)]
lines=["## "+arm_name+" HotCD release veto across all 30 official cases","",
       "Trigger frozen before runs: HotCD's disturbed upper-side release veto applies only if outdoor temperature is at or below the occupied upper limit and headcount is positive and at most 25% of observed peak. Matched 8640-step runs, seed 42, matching occupied person-hours. Positive change means worse. Percentages compare weather-group means for score and totals for comfort.","",
       "| Weather | Score vs HotCD | Outside hours vs HotCD | PDH vs HotCD | Score vs CleanDrift | Outside hours vs CleanDrift | PDH vs CleanDrift |","|---|---:|---:|---:|---:|---:|---:|"]
if arm_name=="coolnight":
    lines[2]="Frozen alternative after Denver/Phoenix screen: permit the broad veto only if outdoor air was at least 3 K below the lower occupied comfort limit at least once in the last 288 five-minute readings. No headcount fraction gate. Percent changes compare station mean score and summed comfort. One 8640-step run per official case; matching occupied person-hours."
for city in ["Atlanta","Denver","Fairbanks","Phoenix","Singapore","All"]:
    g=[v for c,v in rows.items() if city=="All" or "/"+city.lower()+"_" in c]
    assert len(g)==(30 if city=="All" else 6)
    s,h,d=map(metrics,zip(*g))
    changes=[100*(a/b-1) for ref in (h,d) for a,b in zip(s,ref)]
    lines.append("| "+city+" | "+" | ".join(f"{x:+.3f}%" for x in changes)+" |")
lines.append(f"\nOverall score / outside person-hours / person-degree-hours (selective, HotCD, CleanDrift): {s}; {h}; {d}.")
active=[c for c,(s,_,_) in rows.items() if sum(s["proposed_broad_denied"][2])]
lines.append("\nActive scenarios: "+str(active))
for c in ("building_train_7/denver_5","building_train_1/phoenix_5"):
    for arm in ("control","broad",arm_name):
        r=read(out/c/(arm+".json"))
        lines.append(f"\n{c} {arm}: score {r['score']:.8f}; peak {r['worst']:.3f} K; proposed / broad-eligible / actually denied five-minute room intervals [empty, occupied]: {r['proposed_broad_denied']}; energy and regret {r['components']}.")
lines.append("\n[Case results](dispatch_experiments/hotcd_selective_results) and [runner](dispatch_experiments/hotcd_selective.py).")
report="\n".join(lines)
print(report)
log=root.parent/"EXPERIMENT_LOG.md"
if lines[0] not in log.read_text(encoding="utf8"):
    with log.open("a",encoding="utf8") as f:f.write("\n"+report+"\n")

