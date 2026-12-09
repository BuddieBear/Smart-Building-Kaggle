"""Evaluate the frozen fan-aware storage patch over the complete 36-case validation panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import fresh_panel_dec09 as panel
from summarize_combined_economizer import compare

NAME = "FanAwareEconomizer"
COMBINED = "OverlapEconomizer"
GUARD = "V2CD_SuperV4c_C7_OverlapGuard"
STABLE = "StableCoolingEconomizer"
DATA = panel.ce.KAGGLE_ROOT / "6. Data"
ALL = (NAME, COMBINED, GUARD, STABLE)
TRACED = {
    "validation/cases/building_973103/denver_blend": "denver_cold",
    "validation/cases/building_973300/denver_blend": "holdout_denver",
    "validation/cases/building_973300/denver_blend_2": "holdout_denver_2",
}


def read(path):
    return json.loads(path.read_bytes())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--report-only",action="store_true")
    args = ap.parse_args()
    selection = read(DATA/"economizer_diagnosis/fan_aware_validation_lock.json")
    manifest_path = panel.ROOT/"manifest_6x6.json"
    manifest = read(manifest_path)
    cases = manifest["splits"]["validation"]["cases"]
    digest = selection["notebook_sha256"]
    assert panel.digest(panel.notebook(NAME)) == digest
    assert panel.digest(manifest_path) == selection["manifest_sha256"] and len(set(cases)) == 36
    if not args.report_only:
        jobs = [(c, NAME, digest) for c in cases if c not in TRACED]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(panel.run, jobs))
    rows = {}
    for case in cases:
        folder = panel.ROOT/"results"/case
        if case in TRACED:
            # Reuse the exact phase-matched full-month diagnostic trajectory.
            row = read(DATA/"economizer_diagnosis"/TRACED[case]/(NAME+".json"))
            assert row["scenario"] == TRACED[case] and row["notebook_sha256"] == digest
            row = row.copy()
            last = row.pop("days")[-1]
            row.update(scenario=case,controller_counts={k:last[k+"_cumulative"] for k in
                       ("economizer_steps","airflow_refinements","storage_vetoes")})
            panel.write_json(folder/(NAME+".json"),row)
        for p in ALL:
            r = rows[case,p] = read(folder/(p+".json"))
            assert r["steps"] == 8640 and r["guarded"] == 0 and r["policy"] == p and r["scenario"] == case
        assert rows[case,NAME]["notebook_sha256"] == digest
        assert len({rows[case,p]["occupancy_sha256"] for p in ALL}) == 1
    results = {"notebook_sha256":digest,"cases":cases,"means":{},"comparisons":{}}
    heading = "### FanAwareEconomizer across all 36 validation months"
    lines = [heading,"","All 36 months had matched room occupancy, identical weather, seed 42, "
             "8,640 steps and zero fallback actions. Building 973103 Denver blend was used for diagnosis. "
             "The other 35 cases exclude that tuning case. Six cases had previously been studied on older policies.",
             "","| Policy | Mean score | Occupied person-degree-hours | Outside person-hours |","|---|---:|---:|---:|"]
    for p in ALL:
        stats = results["means"][p] = {k:sum(rows[c,p][k] for c in cases) for k in
                                        ("score","person_degree_hours","outside_person_hours")}
        stats["score"] /= len(cases)
        lines.append(f"| {p} | {stats['score']:.9f} | {stats['person_degree_hours']:.3f} | {stats['outside_person_hours']:.2f} |")
    remaining = [c for c in cases if TRACED.get(c) != "denver_cold"]
    for p in ALL[1:]:
        results["comparisons"][p] = {label:compare(cs, rows, p, candidate=NAME) for label,cs in
                                      (("all_36",cases),("excluding_diagnostic_35",remaining))}
        v = results["comparisons"][p]["all_36"]
        lines.append(f"\nAgainst {p}, mean score changed {v['score_change_pct']:+.4f}% with "
                     f"{v['wins']} wins, {v['ties']} ties and {v['losses']} losses. "
                     f"The largest loss was {v['worst_case']} at {v['worst_score_change_pct']:+.4f}%.")
    lines += ["","Each cell gives the score / occupied person-degree-hours.","",
              "| Building / weather | FanAware | OverlapEconomizer | OverlapGuard | StableCooling |","|---|---:|---:|---:|---:|"]
    for case in cases:
        label = "/".join(case.split("/")[-2:])
        vals = [f"{rows[case,p]['score']:.9f} / {rows[case,p]['person_degree_hours']:.3f}" for p in ALL]
        lines.append("| " + label + " | " + " | ".join(vals) + " |")
    lines += ["","[Full validation comparison](<../6. Data/economizer_diagnosis/fan_aware_validation.json>) "
              "and [per-case scores, comfort and component costs](<../6. Data/expanded_panel/results/validation/cases/>)."]
    panel.write_json(DATA/"economizer_diagnosis/fan_aware_validation.json",results)
    log = panel.ROOT.parents[1]/"EXPERIMENT_LOG.md"
    if heading not in log.read_text(encoding="utf-8"):
        with log.open("a",encoding="utf-8") as f:
            f.write("\n\n"+"\n".join(lines)+"\n")
    print(json.dumps(results["means"],indent=2),flush=True)


if __name__ == "__main__":
    main()
