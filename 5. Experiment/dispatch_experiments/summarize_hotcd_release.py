from pathlib import Path
from statistics import mean
import json
root=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
lines=["## HotCD Final release safeguards, five full weather months","", "Original CleanDrift and HotCD Final from matched archives. Gates applied directly to HotCD Final. Gate vetoes disturbed, upper-side releases. Recheck revokes a release after three consecutive five-minute estimated temperatures >0.5 K above occupied upper band; revocation lasts through that release. Seed 42, 8640 steps per case, one case per station. Percent change in score relative to HotCD; lower is better.","","| Case | CleanDrift | HotCD | Gate vs HotCD | Recheck vs HotCD | Outside person-hours (CD / HotCD / gate / recheck) | Person-degree-hours (same order) | Gate / recheck veto zone-steps |","|---|---:|---:|---:|---:|---:|---:|---:|"]
groups=[]
for f in sorted((root/"hotcd_release_results").glob("*/*/gate.json")):
    c=f.parent.relative_to(root/"hotcd_release_results")
    rows=[read(root/"cleandrift_a5d_month"/c/"V2Safe_CleanDrift.json"),read(root/"combined_results"/c/"8640/V2Safe_HotCD_Final.json"),read(f),read(f.with_name("recheck.json"))]
    assert all(r["steps"]==8640 and r["guarded"]==0 and abs(r["person_hours"]-rows[0]["person_hours"])<1e-5 for r in rows)
    groups.append(rows)
    a,b,g,v=rows
    lines.append("| "+" | ".join([str(c),f"{a['score']:.8f}",f"{b['score']:.8f}",*[f"{100*(x['score']/b['score']-1):+.3f}%" for x in (g,v)],*[" / ".join(f"{r[k]:.2f}" for r in rows) for k in ("outside_person_hours","person_degree_hours")],f"{g['veto_zone_steps']} / {v['veto_zone_steps']}"])+" |")
assert len(groups)==5
for col in zip(*groups):
    lines.append(f"\n{col[0].get('arm',col[0]['policy'])}: mean score {mean(r['score'] for r in col):.9f}, total outside hours {sum(r['outside_person_hours'] for r in col):.2f}, total PDH {sum(r['person_degree_hours'] for r in col):.3f}.")
lines.append("\n[Runner](dispatch_experiments/hotcd_release.py) and [case files](dispatch_experiments/hotcd_release_results).")
s="\n".join(lines)
print(s)
with (root.parent/"EXPERIMENT_LOG.md").open("a",encoding="utf8") as f:f.write("\n"+s+"\n")
