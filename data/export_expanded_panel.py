"""Copy the 72-case panel and completed scores into 6. Data and audit matched peer results."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

DATA = Path(__file__).resolve().parent
SOURCE = DATA.parent / "5. Experiment/dispatch_experiments/fresh_panel_dec09"
TARGET = DATA / "expanded_panel"
ORIGINAL = "V2CD_SuperV4c_C7_OverlapGuard"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export(path):
    dest = TARGET / path.relative_to(SOURCE)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix in (".yaml", ".gin"):
        src = path.read_text(encoding="utf-8")
        dest.write_text(src.replace("5. Experiment/dispatch_experiments/fresh_panel_dec09/",
                                    "6. Data/expanded_panel/"), encoding="utf-8")
    else:
        shutil.copy2(path, dest)
    return dest


def main():
    manifest = read(export(SOURCE / "manifest_6x6.json"))
    seen = []
    for split, group in manifest["splits"].items():
        for b in group["buildings"]:
            export(SOURCE / b["config"])
        for w in group["weather"]:
            export(SOURCE / w["preset"])
            profile = export(SOURCE / w["csv"])
            assert hashlib.sha256(profile.read_bytes()).hexdigest() == w["csv_sha256"]
        assert len(set(group["cases"])) == 36
        for case in group["cases"]:
            for filename in ("config.gin","config.yaml","floor_plan.npy","zone_map.npy"):
                export(SOURCE / case / filename)
            directory = SOURCE / "results" / case
            rows = {p.stem:read(export(p)) for p in directory.glob("*.json")}
            if ORIGINAL not in rows:
                continue
            og=rows[ORIGINAL]
            for name, peer in rows.items():
                if name == ORIGINAL:
                    continue
                assert og["steps"] == peer["steps"] == 8640 and og["guarded"] == peer["guarded"] == 0
                assert peer["occupancy_sha256"] == og["occupancy_sha256"]
                seen.append(dict(split=split,case=case,peer=name,overlapguard_score=og["score"],
                                 peer_score=peer["score"],overlapguard_change_pct=100*(og["score"]/peer["score"]-1),
                                 overlapguard_pdh=og["person_degree_hours"],peer_pdh=peer["person_degree_hours"]))
    for path in (SOURCE/"combined_economizer").glob("*.json"):
        export(path)
    with (TARGET/"overlapguard_peer_comparisons.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(seen[0]))
        writer.writeheader()
        writer.writerows(seen)
    print(f"Exported 72 cases and {len(seen)} matched peer comparisons.")


if __name__ == "__main__":
    main()
