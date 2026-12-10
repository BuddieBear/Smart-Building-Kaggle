"""Compare room rankings on matched single-person departure events."""
from collections import deque
import json
from pathlib import Path
import sys

import numpy as np

for folder in sorted(p for p in Path(sys.argv[1]).glob("building_*") if p.is_dir()):
    rows = [json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()]
    summary = json.loads((folder / "summary.json").read_text())
    assert len(rows) == summary["steps"] == 1440 and summary["guarded"] == 0
    diff = np.diff(np.asarray([row["occupancy"] for row in rows]), axis=0,
                   prepend=np.zeros((1, len(rows[0]["occupancy"]))))
    events = [i for i in range(6, len(rows)-6) if rows[i].get("change")]
    alignment = {lag: sum(bool(np.isclose(diff[i+lag].sum(), rows[i]["change"])) for i in events)
                 for lag in range(-6, 7)}
    lag = max(alignment, key=alignment.get)
    if not events or alignment[lag] < 0.9*len(events) or list(alignment.values()).count(alignment[lag]) != 1:
        print(folder.name, "ambiguous alignment", len(events), alignment)
        continue
    history = [deque(maxlen=144) for _ in diff[0]]
    old_hits = new_hits = usable = fixes = breaks = total = actual_hit = actual_wrong = actual_abstain = 0
    examples = []
    for i, row in enumerate(rows):
        if row.get("residual") is None:
            continue
        signal = np.asarray(row["residual"], dtype=float)
        valid = np.asarray(row["clean"]) & np.isfinite(signal)
        if row["change"] == 0:
            for j in np.flatnonzero(valid):
                history[j].append(signal[j])
            continue
        if row["change"] != -1 or not 6 <= i < len(rows)-6:
            continue
        truth = diff[i+lag]
        targets = np.flatnonzero(np.isclose(truth, -1))
        if len(targets) != 1 or not np.isclose(np.abs(truth).sum(), 1):
            continue
        total += 1
        target = targets[0]
        credits = np.asarray(row["credits_delta"])
        if np.any(credits > 0):
            actual_hit += int(credits[target] > 0)
            actual_wrong += int(np.any(np.delete(credits, target) > 0))
        else:
            actual_abstain += 1
        candidates = np.flatnonzero(valid)
        if target not in candidates or len(candidates) < 2 or not all(len(history[j]) >= 24 for j in candidates):
            continue
        scales = []
        for j in candidates:
            samples = np.asarray(history[j])
            scales.append(1.4826*np.median(np.abs(samples-np.median(samples))))
        # Floor by the current event's pooled dispersion to avoid boosting tiny noise.
        signed_signal = -signal[candidates]
        floor = max(0.05, 1.4826*np.median(np.abs(signed_signal-np.median(signed_signal))))
        old = candidates[np.argmax(signed_signal)]
        new = candidates[np.argmax(signed_signal/np.maximum(floor, scales))]
        usable += 1
        old_hits += int(old == target)
        new_hits += int(new == target)
        fixes += int(old != target and new == target)
        breaks += int(old == target and new != target)
        if old != new:
            examples.append(dict(step=i+1, measured_room_index=int(target),
                                 raw_rank_first=int(old), noise_rank_first=int(new)))
    result = dict(lag=lag, alignment=alignment, aligned_events=alignment[lag], events=len(events),
                  single_departures=total, usable=usable, old_hits=old_hits, new_hits=new_hits,
                  fixes=fixes, breaks=breaks, actual_hit=actual_hit, actual_wrong=actual_wrong,
                  actual_abstain=actual_abstain, examples=examples)
    (folder / "noise_comparison.json").write_text(json.dumps(result, indent=2))
    print(folder.name, {k: v for k, v in result.items() if k not in ("alignment", "examples")})
