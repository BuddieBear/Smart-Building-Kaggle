"""Isolate A5D's occupied-zone cooling margin on the original CleanDrift."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import numpy as np
from hot_cleandrift_experiments import build_hot_policies
from combined_experiments import run_case

OUT = Path(__file__).resolve().parent / "cleandrift_a5d_results"

def build_pair():

    parent = build_hot_policies()["V2Safe_CleanDrift"]
    class CleanDriftA5DMargin(parent):
        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and engaged:
                old = np.clip(self.BASE_MARGIN+self.MARGIN_SIGMA*self.noise,self.BASE_MARGIN,self.MAX_MARGIN)
                new = np.clip(.025+3*self.noise,.025,self.MAX_MARGIN)
                high = np.where(abs(high-(self.comfort[1]-old))<1e-6,self.comfort[1]-new,high)
            return low, high, now, engaged
    return parent, CleanDriftA5DMargin

def run(job):
    case, hybrid = job
    result = run_case(case, build_pair()[hybrid],864)
    assert result["steps"] == 864 and not result["guarded"]
    dest = OUT / case
    dest.mkdir(parents=True,exist_ok=True)
    (dest/(result["policy"]+".json")).write_text(json.dumps(result,indent=2))
    print(case,result["policy"],result["score"],flush=True)

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,[(f"building_train_{b}/phoenix_{w}",h) for b,w in ((1,5),(2,6),(8,4)) for h in (False,True)]))

