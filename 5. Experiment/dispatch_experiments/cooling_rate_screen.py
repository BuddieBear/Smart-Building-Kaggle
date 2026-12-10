"""Compare a one-step cooling-rate forecast with GuardedColdMargin."""
from concurrent.futures import ProcessPoolExecutor
import json

from cold_margin_hold import DATA, PARENT, panel

NAME = "GuardedCoolingRate"
OUT = DATA / "cooling_rate_screen"
CASES = [
    ("building_972800", "minneapolis_blend", "short_heat_screen"),
    ("building_972800", "minneapolis_blend_2", "cold_margin_hold"),
    ("building_973200", "minneapolis_blend", "cooling_rate_screen"),
]


def run(job):
    building, weather, name = job
    scope = {}
    path = panel.notebook(PARENT)
    for cell in json.loads(path.read_bytes())["cells"]:
        code = "".join(cell["source"])
        if cell["cell_type"] != "code" or "class " not in code or "class SubmissionPolicy(" in code:
            continue
        if name == NAME and f"class {PARENT}(" in code:
            for old, new in [
                (f"class {PARENT}(", f"class {NAME}("),
                ("self.daily_peak_count = 0\n        self.last_protected", "self.previous_estimate = None\n        self.early_room_steps = 0\n        self.daily_peak_count = 0\n        self.last_protected"),
                ("self.last_protected.fill(False)", """previous = self.previous_estimate
        self.previous_estimate = estimate.copy()
        drop = 0.0 if previous is None else np.clip(previous - estimate, 0, 0.20)
        self.last_protected.fill(False)"""),
                ("(estimate <= self.comfort[0] - 0.20)", "(estimate - drop <= self.comfort[0] - 0.20)"),
                ("low = np.where(self.last_protected", "self.early_room_steps += int(np.count_nonzero(self.last_protected & (estimate > self.comfort[0] - 0.20)))\n            low = np.where(self.last_protected"),
            ]:
                assert code.count(old) == 1
                code = code.replace(old, new)
        exec(compile(code, str(path), "exec"), scope)
    case = panel.ROOT / "validation/cases" / building / weather
    trace = panel.DailyTrace()
    row = panel.ce.run_case(str(case), scope[name], 864, trace)
    assert row["steps"] == 864 and row["guarded"] == 0
    row.update(occupancy_sha256=trace.occupancy.hexdigest(), parent_sha256=panel.digest(path),
               early_room_steps=getattr(trace.policy, "early_room_steps", 0))
    panel.write_json(OUT / building / weather / (name + ".json"), row)


if __name__ == "__main__":
    jobs = [(b, w, name) for b, w, cache in CASES for name in (NAME, PARENT)
            if not ((OUT if name == NAME else DATA / cache) / b / w / (name + ".json")).exists()]
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, jobs))
    for b, w, cache in CASES:
        parent = json.loads((DATA / cache / b / w / (PARENT + ".json")).read_bytes())
        candidate = json.loads((OUT / b / w / (NAME + ".json")).read_bytes())
        assert parent["occupancy_sha256"] == candidate["occupancy_sha256"]
        assert parent["steps"] == candidate["steps"] and parent["guarded"] == 0
        print(b, w, parent["score"], candidate["score"], candidate["early_room_steps"])
