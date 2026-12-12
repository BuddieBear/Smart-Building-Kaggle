"""Verify paired full traces and aggregate score from individual rewards."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from itertools import zip_longest
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
manifest = json.loads((root/"manifest.json").read_bytes())
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def summary(data):
    score_a = mean(r["score_A"] for r in data)
    score_b = mean(r["score_B"] for r in data)
    return dict(n=len(data),score_A=score_a,score_B=score_b,delta_pct=100*(score_b/score_a-1))

weights = dict(normalized_productivity_regret=-.6,normalized_energy_cost=.2,normalized_carbon_emission=.2)
metrics = [*weights, "electricity_energy_cost","natural_gas_energy_cost","carbon_emitted"]
rows=[]
checkpoint = "--first-four" in sys.argv
output = root/"first-four" if checkpoint else root
output.mkdir(exist_ok=True)
cases = manifest["cases"][:2] if checkpoint else manifest["cases"]
for case in cases:
    results={}
    logs={}
    ahus={}
    acts={}
    for arm in ("A","B"):
        folder=root/case.replace("/","-")/arm
        if arm=="A" and case.endswith("minneapolis_2"):
            folder=root.parent/manifest["reused_A"]
            report=json.loads((folder/"audit.json").read_bytes())
            assert report["manifest"]["policy_sha256"]["B"]==manifest["A"]
            result=dict(score=-report["mean_reward"],seconds=report["wall_seconds"])
            trace=folder/"RecoveryFloor"
        else:
            result=json.loads((folder/"result.json").read_bytes())
            assert (result["arm"],result["steps"],result["seed"],result["case"],result["config"],result["policy"])==(arm,8640,42,case,manifest["config"][case],manifest[arm])
            trace=folder/arm
        results[arm]=result
        log=read(trace/"reward_components.csv")
        assert len(log)==8640
        rewards=[float(r["agent_reward"]) for r in log]
        assert math.isclose(-mean(rewards),result["score"],abs_tol=1e-10)
        for r in log:
            assert abs(float(r["agent_reward"])+sum(w*float(r[k]) for k,w in weights.items()))<1e-7
        acts[arm]=folder/"actions.jsonl"
        ahus[arm]=read(trace/"ahu_log.csv")
        logs[arm]=log
    assert len(ahus["A"])==len(ahus["B"])==8640
    previous=None
    for a,b,x,y in zip(logs["A"],logs["B"],ahus["A"],ahus["B"]):
        t=datetime.fromisoformat(a["timestamp"])
        assert t==datetime.fromisoformat(b["timestamp"])==datetime.fromisoformat(x["timestamp"])==datetime.fromisoformat(y["timestamp"])
        assert previous is None or t-previous==timedelta(minutes=5)
        previous=t
        assert float(a["total_occupancy"])==float(b["total_occupancy"])
        assert abs(float(x["outside_air"])-float(y["outside_air"]))<1e-8
    different=0;first=None
    with acts["A"].open() as fa, acts["B"].open() as fb:
        for idx,(a,b) in enumerate(zip_longest(fa,fb),start=1):
            assert a and b
            if a!=b and json.loads(a)!=json.loads(b):
                different+=1
                if first is None:first=idx
        assert idx==8640
    av,bv=(results[k]["score"] for k in ("A","B"))
    row=dict(case=case,region=case.split("/")[1].split("_")[0],score_A=av,score_B=bv,
             delta_pct=100*(bv/av-1),changed_actions=different,first_action_step=first,
             changed_zone_steps=results["B"]["partial_zone_steps"],seconds_A=results["A"]["seconds"],seconds_B=results["B"]["seconds"])
    for k in metrics:
        for arm in ("A","B"):
            row[k+"_"+arm]=math.fsum(float(r[k]) for r in logs[arm])
    rows.append(row)
with (output/"scores.csv").open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
groups=defaultdict(list)
for r in rows:groups[r["region"]].append(r)
regions={k:summary(v) for k,v in groups.items()}
best=min(rows,key=lambda r:r["score_B"]-r["score_A"])
totals=dict(overall=summary(rows),regions=regions,equal_regions=summary(list(regions.values())),
            omitted=best["case"],without_largest_gain=summary([r for r in rows if r is not best]))
(output/"summary.json").write_text(json.dumps(totals,indent=2))
print(json.dumps(totals))

