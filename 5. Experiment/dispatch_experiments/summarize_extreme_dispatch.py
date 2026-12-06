"""Compare each 30-day candidate only with its same-scenario V2Safe reference."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "extreme_dispatch_results"
BASE = "TripleCombinedV2Safe.json"

def summarize():
    rows = []
    for p in sorted(OUT.rglob("*.json")):
        if p.name == BASE:
            continue
        record = json.loads(p.read_text())
        ref_path = p.with_name(BASE)
        if not ref_path.exists():
            ref_path = HERE / "combined_results" / p.relative_to(OUT).parent / BASE
        if not ref_path.exists():
            continue
        ref = json.loads(ref_path.read_text())
        assert ref["scenario"] == record["scenario"]
        assert ref["steps"] == record["steps"] == 8640
        assert ref["guarded"] == record["guarded"] == 0
        assert abs(ref["person_hours"] - record["person_hours"]) < 1e-6
        row = dict(scenario=record["scenario"], candidate=record["policy"],
                   baseline_score=ref["score"], score=record["score"],
                   baseline_pdh=ref["person_degree_hours"], pdh=record["person_degree_hours"],
                   baseline_regret=ref["components"]["normalized_productivity_regret"],
                   regret=record["components"]["normalized_productivity_regret"])
        for name in ["electricity_energy_cost","natural_gas_energy_cost"]:
            row[name+"_difference"] = record["components"][name] - ref["components"][name]
        rows.append(row)
    if rows:
        with (OUT/"paired.csv").open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        for name in sorted({r["candidate"] for r in rows}):
            group = [r for r in rows if r["candidate"] == name]
            base, value, pdh0, pdh = [sum(r[k] for r in group) for k in ("baseline_score","score","baseline_pdh","pdh")]
            print(name,len(group),round(100*(1-value/base),4),round(pdh0,4),round(pdh,4))

if __name__=="__main__":
    summarize()
