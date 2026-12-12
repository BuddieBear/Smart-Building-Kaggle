"""Select a combined economizer on training, then compare with both parents on validation."""
import argparse
import json
from pathlib import Path

import fresh_panel_dec09 as panel


PARENTS = ("V2CD_SuperV4c_C7_OverlapGuard", "StableCoolingEconomizer")
CANDIDATES = ("OverlapEconomizer", "ComfortAwareEconomizer")
OUT = panel.ROOT / "combined_economizer"


def lock(path, record):
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError(f"Previously locked selection differs: {path}")
    panel.write_json(path, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("screen", "training", "validation"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    data = panel.prepare(expanded=args.phase != "screen")
    data["notebooks"].update({n:panel.digest(panel.notebook(n)) for n in CANDIDATES})
    if args.phase == "screen":
        scores = panel.evaluate("training", PARENTS + CANDIDATES, data, args.workers)
        best = scores[CANDIDATES[0]]
        correction = scores[CANDIDATES[1]]
        # Accept a small score tradeoff (0.02%) only if pooled discomfort improves.
        prefer_correction = (correction["score"] < best["score"] or
                             (correction["score"] <= 1.0002 * best["score"] and
                              correction["person_degree_hours"] < best["person_degree_hours"]))
        selected = CANDIDATES[int(prefer_correction)]
        lock(OUT / "screen.json", dict(selected=selected, scores=scores, digest=data["notebooks"][selected]))
    else:
        choice = json.loads((OUT / "screen.json").read_text())
        selected = choice["selected"]
        assert data["notebooks"][selected] == choice["digest"]
        if args.phase == "validation":
            train = json.loads((OUT / "training.json").read_text())
            assert train["digest"] == choice["digest"] and train["selected"] == selected
        scores = panel.evaluate(args.phase, PARENTS + (selected,), data, args.workers)
        lock(OUT / (args.phase + ".json"), dict(selected=selected, scores=scores, digest=choice["digest"],
                                                manifest=panel.digest(panel.ROOT/"manifest_6x6.json")))
    print(json.dumps(dict(phase=args.phase, selected=selected, scores=scores), indent=2), flush=True)
