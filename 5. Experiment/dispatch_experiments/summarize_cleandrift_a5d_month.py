"""Validate and log the 30-day paired comparison."""
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
ROOT=HERE/"cleandrift_a5d_month"
names=["V2Safe_CleanDrift","CleanDriftA5DMargin"]
files=sorted(ROOT.glob("*/*/V2Safe_CleanDrift.json"))
assert len(files)==30
rows=[]
for f in files:
    a,b=[json.loads(f.with_name(name+".json").read_text()) for name in names]
    assert a["scenario"]==b["scenario"] and a["occupancy_digest"]==b["occupancy_digest"]
    assert a["person_hours"]==b["person_hours"] and all(r["steps"]==8640 and r["guarded"]==0 for r in (a,b))
    rows.append((a,b))

def fmt(rs):
    return [mean(r["score"] for r in rs),sum(r["outside_person_hours"] for r in rs),
            sum(r["person_degree_hours"] for r in rs),max(r["worst"]["excursion_K"] for r in rs)]
def weather(pair):
    return pair[0]["scenario"].split("/")[1].split("_")[0]
lines=["## Full-month CleanDrift with A5D cooling margin",
       "", "Compared the original V2Safe_CleanDrift and CleanDriftA5DMargin on the 30 official building/weather pairs. Each controller ran 8,640 steps per case with zero guarded steps and identical room occupancy traces within each pair. All values below are original → hybrid. Score is an equal-case mean, comfort measures are totals, and the peak is the largest occupied-room excursion beyond the active band.", "",
       "| Weather | Mean score | Outside person-hours | Person-degree-hours | Peak °C |",
       "|---|---:|---:|---:|---:|"]
for station in sorted(set(map(weather,rows)))+["All"]:
    subset=[pair for pair in rows if station=="All" or weather(pair)==station]
    a,b=[fmt(group) for group in zip(*subset)]
    lines.append("| "+station+" | "+" | ".join(f"{x:.{n}f} → {y:.{n}f}" for x,y,n in zip(a,b,[8,2,3,3]))+" |")
for i, name in enumerate(names):
    r=max((p[i] for p in rows),key=lambda r:r["worst"]["excursion_K"])
    lines.append("\n"+name+" worst case: "+r["scenario"]+" "+json.dumps(r["worst"]))
lines.append("\nHybrid score wins/losses/ties: "+str([sum(f(b["score"]-a["score"]) for a,b in rows) for f in (lambda x:x < -1e-12,lambda x:x>1e-12,lambda x:abs(x)<=1e-12)]))
lines.append("\n[All 60 simulator results](dispatch_experiments/cleandrift_a5d_month).")
report="\n".join(lines)+"\n"
print(report)
log=HERE.parent/"EXPERIMENT_LOG.md"
if lines[0] not in log.read_text(encoding="utf8"):
    with log.open("a",encoding="utf8") as out:
        out.write("\n"+report)
