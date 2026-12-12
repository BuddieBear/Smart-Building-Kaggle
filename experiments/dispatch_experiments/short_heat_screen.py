"""Screen two heat-restoration refinements and export their exact notebook code."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import test_remaining_occupant as test

PARENT = "GuardedLikelyOccupant"
OUT = test.depth.DATA / "short_heat_screen"
TRIALS = {
    "GuardedColdMargin": ("estimate <= self.comfort[0]", "estimate <= self.comfort[0] - 0.20"),
    "GuardedDepartureTaper": (
        "low = np.where(self.last_protected, np.maximum(low, self.comfort[0]), low)",
        """# Ease the extra heating as the remaining building headcount falls.
            fraction_present = min(1.0, self.count_1 / max(self.daily_peak_count, 1))
            floor = self.comfort[0] - (1.0 - fraction_present)
            low = np.where(self.last_protected, np.maximum(low, floor), low)"""),
}


def notebook(name):
    nb = json.loads(test.panel.notebook(PARENT).read_bytes())
    if name != PARENT:
        old, new = TRIALS[name]
        cell = nb["cells"][-2]
        code = "".join(cell["source"])
        assert code.count(old) == 1
        cell["source"] = code.replace(PARENT, name).replace(old, new).splitlines(True)
        nb["cells"][0]["source"] = ["# " + name + "\n"]
        final = nb["cells"][-1]
        final["source"] = "".join(final["source"]).replace("SubmissionPolicy("+PARENT, "SubmissionPolicy("+name).splitlines(True)
    return nb


def run(job):
    weather, name = job
    building, _, _, _, folder = next(c for c in test.CASES if c[1] == weather)
    scope = {}
    for cell in notebook(name)["cells"]:
        code = "".join(cell["source"])
        if cell["cell_type"]=="code" and "class " in code and "class SubmissionPolicy(" not in code:
            exec(compile(code,name,"exec"),scope)
    trace = test.ProtectionTrace()
    row = test.panel.ce.run_case(str(folder),scope[name],864,trace)
    assert row["steps"] == 864 and row["guarded"] == 0 and row["person_hours"] > 0
    row.update(occupancy_sha256=trace.occupancy.hexdigest(),protected=trace.protected,
               occupied_protected=trace.occupied_protected)
    test.panel.write_json(OUT/building/weather/(name+".json"),row)
    print(weather,name,row["score"],row["person_degree_hours"],flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weather", nargs="+", required=True)
    ap.add_argument("--policies", nargs="+", choices=[PARENT,*TRIALS], default=[PARENT,*TRIALS])
    args = ap.parse_args()
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,[(w,p) for w in args.weather for p in args.policies]))
