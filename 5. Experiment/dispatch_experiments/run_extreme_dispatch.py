"""Run paired 30-day extreme-weather comparisons with the submission notebook."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import tempfile

import combined_experiments as bench

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parents[1]/"4. Submission"/"TripleCombinedV2Safe.ipynb"
OUT = HERE/"extreme_dispatch_results"

def job(args):
    kit, case, name, steps = args
    bench.KIT = Path(kit)
    dest = OUT/case/str(steps)/(name+".json")
    if dest.exists():
        return str(dest)
    ns = {}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"][2:5]:
        exec("".join(cell["source"]), ns)
    if name == "ExtremePressureDispatch":
        notebook = HERE.parents[1]/"3. Our Solutions"/"V2Safe - extreme pressure dispatch.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        for cell in cells[2:-1]:
            exec("".join(cell["source"]), ns)
    else:
        exec((HERE/"extreme_dispatch_policies.py").read_text(encoding="utf-8"), ns)
    if case.startswith("random/"):
        # Generated gin files reference the original checkout's sibling kit.
        # Give the simulator equivalent absolute paths in a private case copy.
        original_dir = bench.RANDOM_DIR / case.removeprefix("random/")
        resolve_case = bench._scenario_dir
        with tempfile.TemporaryDirectory() as scratch:
            case_dir = Path(scratch) / original_dir.name
            shutil.copytree(original_dir, case_dir)
            config = case_dir / "config.gin"
            prefix = "../../5. Experiment/dispatch_experiments/random_scenarios/" + case.removeprefix("random/")
            content = config.read_text()
            assert prefix in content
            config.write_text(content.replace(prefix, case_dir.as_posix()))
            bench._scenario_dir = lambda _: case_dir
            try:
                row = bench.run_case(case, ns[name], steps)
            finally:
                bench._scenario_dir = resolve_case
    else:
        row = bench.run_case(case, ns[name], steps)
    assert row["steps"] == steps and row["guarded"] == 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2))
    tmp.replace(dest)
    print(case,name,row["score"],row["person_degree_hours"],flush=True)
    return str(dest)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--kit",required=True)
    parser.add_argument("--cases",nargs="+",required=True)
    parser.add_argument("--policies",nargs="+",required=True)
    parser.add_argument("--steps",type=int,default=8640)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--missing-references",action="store_true")
    opt=parser.parse_args()
    jobs=[(str(Path(opt.kit).resolve()),case,name,opt.steps) for case in opt.cases for name in opt.policies]
    if opt.missing_references:
        for case in opt.cases:
            suffix = Path(case)/str(opt.steps)/"TripleCombinedV2Safe.json"
            if not any((d/suffix).exists() for d in (OUT,HERE/"combined_results")):
                jobs.append((str(Path(opt.kit).resolve()),case,"TripleCombinedV2Safe",opt.steps))
    with ProcessPoolExecutor(max_workers=opt.workers,max_tasks_per_child=1) as pool:
        list(pool.map(job,jobs))
