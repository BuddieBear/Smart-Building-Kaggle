"""Test an occupancy-gated heating override against matched, cached parent runs."""
import json
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import guarded_depth as depth
from diagnose_guarded_holdout import REPORTED

panel = depth.panel
OUT = depth.DATA / "remaining_occupant"
NAME = "GuardedRemainingOccupant"
PARENT = depth.POLICIES[0]
HOLDOUT = depth.DATA / "guarded_holdout_diagnosis"
CASES = [(b,w,d,depth.OUT,depth.case_path(b,w)) for b,w,d in depth.CASES]
CASES += [("building_973103",w,30,HOLDOUT,HOLDOUT/"cases/building_973103"/w) for w in REPORTED]


class ProtectionTrace(depth.RoomTrace):
    def initialize(self, env, policy, steps):
        super().initialize(env, policy, steps)
        self.protected = self.occupied_protected = 0

    def record(self, index, env, info, action):
        super().record(index, env, info, action)
        for room in self.rooms:
            if self.policy.last_protected[self.zone[room]]:
                self.protected += 1
                self.occupied_protected += int(info.zone_reward_infos[room].average_occupancy > 0)


def run(case):
    building, weather, days, archive, directory = case
    base = json.loads((archive/"results"/building/weather/(PARENT+".json")).read_bytes())
    cold_path = archive/"results"/building/weather/"GuardedColdFloor.json"
    cold = json.loads(cold_path.read_bytes()) if cold_path.exists() else None
    path = panel.notebook(NAME)
    dst = OUT/building/weather/(NAME+".json")
    if dst.exists():
        row = json.loads(dst.read_bytes())
    else:
        scope = {}
        for cell in json.loads(path.read_bytes())["cells"]:
            code = "".join(cell["source"])
            if cell["cell_type"] == "code" and "class " in code and "class SubmissionPolicy(" not in code:
                exec(compile(code,str(path),"exec"),scope)
        trace = ProtectionTrace()
        row = panel.ce.run_case(str(directory),scope[NAME],days*288,trace)
        row.update(notebook_sha256=panel.digest(path), occupancy_sha256=trace.occupancy.hexdigest(),
                   protected=trace.protected, occupied_protected=trace.occupied_protected, days=trace.days)
        panel.write_json(dst,row)
    assert row["notebook_sha256"] == panel.digest(path)
    assert base["notebook_sha256"] == panel.digest(panel.notebook(PARENT))
    assert all(r["steps"]==288*days and r["guarded"]==0 and r["occupancy_sha256"]==base["occupancy_sha256"]
               for r in (base,row))
    if cold:
        assert cold["steps"] == row["steps"] and cold["occupancy_sha256"] == row["occupancy_sha256"]
    result = dict(building=building,weather=weather,days=days, parent=base["score"],cold=cold["score"] if cold else None,
                  candidate=row["score"],change_pct=100*(row["score"]/base["score"]-1),
                  parent_pdh=base["person_degree_hours"], candidate_pdh=row["person_degree_hours"],
                  parent_outside=base["outside_person_hours"], candidate_outside=row["outside_person_hours"],
                  protected=row["protected"],occupied_protected=row["occupied_protected"])
    print(weather, result["change_pct"], row["protected"], flush=True)
    return result


def evaluate(job):
    global NAME
    NAME, case = job
    return run(case)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", choices=(NAME,"GuardedLikelyOccupant"),default=NAME)
    args = parser.parse_args()
    with ProcessPoolExecutor(6) as pool:
        results = [f.result() for f in as_completed([pool.submit(evaluate,(args.candidate,c)) for c in CASES])]
    filename = "comparison.json" if args.candidate == NAME else args.candidate+"_comparison.json"
    panel.write_json(OUT/filename, sorted(results,key=lambda r:(r["building"],r["weather"])))
