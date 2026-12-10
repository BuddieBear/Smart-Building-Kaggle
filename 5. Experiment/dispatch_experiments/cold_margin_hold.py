"""Paired three-day cold-floor release test on two Minneapolis weather windows."""
import json
from concurrent.futures import ProcessPoolExecutor

import fresh_panel_dec09 as panel


PARENT = "GuardedColdMargin"
NAME = "GuardedColdMarginHold"
BUILDING = "building_972800"
DATA = panel.ce.KAGGLE_ROOT / "6. Data"
OUT = DATA / "cold_margin_hold"


def run(job):
    weather, name = job
    path = panel.notebook(PARENT)
    scope = {}
    for cell in json.loads(path.read_bytes())["cells"]:
        code = "".join(cell["source"])
        if cell["cell_type"] != "code" or "class " not in code or "class SubmissionPolicy(" in code:
            continue
        if name == NAME and f"class {PARENT}(" in code:
            assert code.count("self.last_protected.fill(False)") == 1
            assert code.count("self.comfort[0] - 0.20") == 1
            code = code.replace(f"class {PARENT}(", f"class {NAME}(").replace(
                "self.last_protected.fill(False)", "previous = self.last_protected.copy()\n        self.last_protected.fill(False)"
            ).replace("self.comfort[0] - 0.20", "self.comfort[0] - np.where(previous, 0.0, 0.20)")
        exec(compile(code, str(path), "exec"), scope)
    folder = panel.ROOT / "validation/cases" / BUILDING / weather
    trace = panel.DailyTrace()
    row = panel.ce.run_case(str(folder), scope[name], 864, trace)
    assert row["steps"] == 864 and row["guarded"] == 0
    row.update(occupancy_sha256=trace.occupancy.hexdigest(), 
               parent_sha256=panel.digest(path))
    panel.write_json(OUT / BUILDING / weather / (name + ".json"), row)


if __name__ == "__main__":
    jobs = []
    for weather in ("minneapolis_blend", "minneapolis_blend_2"):
        for name in (PARENT, NAME):
            cached = DATA / "short_heat_screen" / BUILDING / weather / (name + ".json")
            dest = OUT / BUILDING / weather / (name + ".json")
            if not cached.exists() and not dest.exists():
                jobs.append((weather, name))
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run, jobs))

