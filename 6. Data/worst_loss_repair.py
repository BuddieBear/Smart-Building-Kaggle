"""Rank both peer gaps on the full validation set, then test a locked repair on fresh cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import peer_audit as audit
from peer_audit import panel

DATA = Path(__file__).resolve().parent
ROOT = DATA / "worst_loss_repair"
FAN = "FanAwareEconomizer"
PEERS = (audit.OG, "StableCoolingEconomizer")
PANEL = panel.ROOT
PROFILES = (
    ("minneapolis", ["2023-02-05","2023-03-17"], .68),
    ("denver", ["2023-05-03","2023-07-22"], .63),
    ("singapore", ["2023-01-11","2023-07-02"], .75),
)


def read(path):
    return json.loads(path.read_bytes())


def prepare():
    audit.ROOT = ROOT
    return audit.prepare(seeds=(995411,996411), weather_specs=PROFILES,
                         policies=(FAN,*PEERS), weather_suffix="_repair_test",
                         prior_audit=DATA/"peer_audit/manifest.json")


def rank():
    complete = read(DATA/"economizer_diagnosis/fan_aware_validation.json")
    assert len(complete["cases"]) == 36
    losses=[]
    margins=[]
    for case in complete["cases"]:
        folder=PANEL/"results"/case
        fan=read(folder/(FAN+".json"))
        assert fan["notebook_sha256"] == complete["notebook_sha256"]
        for p in PEERS:
            peer=read(folder/(p+".json"))
            assert fan["steps"] == peer["steps"] == 8640 and fan["guarded"] == peer["guarded"] == 0
            assert fan["occupancy_sha256"] == peer["occupancy_sha256"]
            difference=fan["score"]-peer["score"]
            row=dict(case=case,peer=p,fan_score=fan["score"],peer_score=peer["score"],
                     delta=difference,change_pct=100*difference/peer["score"],
                     fan_pdh=fan["person_degree_hours"],peer_pdh=peer["person_degree_hours"],
                     electricity_cost_delta=fan["components"]["electricity_energy_cost"]-peer["components"]["electricity_energy_cost"],
                     gas_cost_delta=fan["components"]["natural_gas_energy_cost"]-peer["components"]["natural_gas_energy_cost"])
            margins.append(row)
            if difference>0:
                losses.append(row)
    losses.sort(key=lambda r:r["delta"],reverse=True)
    result=dict(pairs=margins,losses=losses,unique_losing_cases=len({r["case"] for r in losses}),
                largest_absolute=losses[0],largest_relative=max(losses,key=lambda r:r["change_pct"]))
    panel.write_json(ROOT/"validation_peer_gaps.json",result)
    heading="### All validation losses for FanAwareEconomizer against either peer"
    lines=[heading,"",f"{len(losses)} positive score differences across {result['unique_losing_cases']} "
           "distinct months. The order uses absolute score excess to reflect its contribution to the "
           "equal-case mean. All comparisons use 8,640 steps at seed 42 with matched room occupancy.","",
           "| Building / weather | Better peer | FanAware | Peer score | Difference | Relative | Occupied person-degree-hours (FanAware / peer) |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for r in losses:
        label="/".join(r["case"].split("/")[-2:])
        lines.append(f"| {label} | {r['peer']} | {r['fan_score']:.9f} | {r['peer_score']:.9f} "
                     f"| +{r['delta']:.9f} | +{r['change_pct']:.5f}% | {r['fan_pdh']:.4f} / {r['peer_pdh']:.4f} |")
    lines += ["","[Every paired score including ties and wins](<../6. Data/worst_loss_repair/validation_peer_gaps.json>)."]
    log=DATA.parent/"5. Experiment/EXPERIMENT_LOG.md"
    if heading not in log.read_text(encoding="utf-8"):
        with log.open("a",encoding="utf-8") as f:
            f.write("\n\n"+"\n".join(lines)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("pairs","losses")},indent=2))
    return result


def evaluate(job):
    case,name,digest=job
    panel.ROOT=ROOT
    return panel.run((case,name,digest))


def evaluate_fresh(manifest,policies,workers):
    jobs=[(case,p,digest) for case in manifest["cases"] for p,digest in policies.items()]
    with ProcessPoolExecutor(workers) as pool:
        for _ in pool.map(evaluate,jobs):
            pass


def inspect_repair(lock):
    ranking=read(ROOT/"validation_peer_gaps.json")
    target=ranking["largest_absolute"]["case"]
    assert lock["case"]==target
    name=lock["name"]
    row=panel.run((target,name,lock["sha256"]))
    assert row["occupancy_sha256"]==read(PANEL/"results"/target/(FAN+".json"))["occupancy_sha256"]
    return row


def report(manifest,lock):
    name=lock["name"]
    target=lock["case"]
    result={"diagnostic":{},"fresh":{},"means":{},"comparison":{}}
    heading="### Frozen repair of the largest FanAware validation loss"
    lines=[heading,"","Each row is a complete matched-occupancy month at seed 42 with 8,640 steps and zero "
           "fallback actions. The first month was used to design the repair. Six cases on two new layouts "
           "were reserved to test transfer. The notebook was fixed before evaluating it on those six cases.","",
           "| Case | Policy | Score | Occupied person-degree-hours | Outside person-hours | Electricity cost | Gas cost |",
           "|---|---|---:|---:|---:|---:|---:|"]
    policies=(name,FAN,*PEERS)
    for case in [target,*manifest["cases"]]:
        diagnostic=case==target
        directory=PANEL/"results"/case if diagnostic else ROOT/"results"/case
        scores={}
        occupancy=set()
        for policy in policies:
            row=read(directory/(policy+".json"))
            assert row["guarded"]==0 and row["steps"]==8640 and row["policy"]==policy
            expected=lock["sha256"] if policy==name else manifest["notebooks"][policy]
            assert row["notebook_sha256"]==expected
            occupancy.add(row["occupancy_sha256"])
            value=scores[policy]={k:row[k] for k in ("score","person_degree_hours","outside_person_hours")}
            value.update(row["components"])
            label="/".join(case.split("/")[-2:])
            lines.append(f"| {label} | {policy} | {value['score']:.9f} | {value['person_degree_hours']:.4f} "
                         f"| {value['outside_person_hours']:.2f} | {value['electricity_energy_cost']:.3f} "
                         f"| {value['natural_gas_energy_cost']:.3f} |")
        assert len(occupancy)==1
        result["diagnostic" if diagnostic else "fresh"][case]=scores
    fresh=result["fresh"].values()
    for p in policies:
        result["means"][p]=dict(score=sum(s[p]["score"] for s in fresh)/len(fresh),
                                person_degree_hours=sum(s[p]["person_degree_hours"] for s in fresh),
                                outside_person_hours=sum(s[p]["outside_person_hours"] for s in fresh))
    for p in policies[1:]:
        differences=[s[name]["score"]-s[p]["score"] for s in fresh]
        pct=100*(result["means"][name]["score"]/result["means"][p]["score"]-1)
        stats=result["comparison"][p]=dict(wins=sum(d<0 for d in differences),ties=differences.count(0),
                                           losses=sum(d>0 for d in differences),score_change_pct=pct)
        lines.append(f"\nFresh mean score versus {p} changed {pct:+.4f}% across {stats['wins']} wins, "
                     f"{stats['ties']} ties and {stats['losses']} losses.")
    lines+=["","[Repair, comparison and fresh case scores](<../6. Data/worst_loss_repair/repair_comparison.json>) "
            "and [new scenario definitions](<../6. Data/worst_loss_repair/manifest.json>)."]
    panel.write_json(ROOT/"repair_comparison.json",result)
    log=DATA.parent/"5. Experiment/EXPERIMENT_LOG.md"
    if heading not in log.read_text(encoding="utf-8"):
        with log.open("a",encoding="utf-8") as f:
            f.write("\n\n"+"\n".join(lines)+"\n")
    print(json.dumps({k:result[k] for k in ("means","comparison")},indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("prepare","rank","baselines","repair","diagnostic","report"))
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--policy")
    args=ap.parse_args()
    manifest=prepare()
    if args.action=="rank":
        rank()
    elif args.action=="baselines":
        evaluate_fresh(manifest,manifest["notebooks"],args.workers)
    elif args.action in ("repair","diagnostic","report"):
        locked=read(ROOT/"repair_lock.json")
        assert args.policy==locked["name"] and panel.digest(panel.notebook(args.policy))==locked["sha256"]
        if args.action=="diagnostic":
            inspect_repair(locked)
        elif args.action=="repair":
            evaluate_fresh(manifest,{args.policy:locked["sha256"]},args.workers)
        else:
            report(manifest,locked)
