import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from combined_experiments import run_case

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "a5d_hot_results"
def run(job):
    case, candidate = job
    scope = {}
    notebook = ROOT.parents[1] / "4. Submission/heat-economy-a5d.ipynb"
    for cell in json.loads(notebook.read_text(encoding="utf8"))["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "class " in src and "class SubmissionPolicy" not in src:
            exec(src,scope)
    parent = scope["DeepOccupancyA5D"]
    class HotDirectionalMargin(parent):
        def _observe(self,reading):
            result=super()._observe(reading)
            if self.innovation is not None:
                self.hot_noise=.95*getattr(self,"hot_noise",np.full(self.nz,.03))+.05*np.clip(self.innovation,0,1)*2
            return result
        def _targets(self,obs,estimate,hour,day):
            low,high,now,engaged=super()._targets(obs,estimate,hour,day)
            outdoor=[self._kelvin(obs[c],"outside_air_temperature_sensor",290) for c in self.outside_col if c is not None]
            if now and engaged and outdoor and min(outdoor)>=300.15 and hasattr(self,"hot_noise"):
                margin=np.clip(.025+3*self.noise,.025,self.MAX_MARGIN)
                new=np.clip(.025+3*self.hot_noise,.025,self.MAX_MARGIN)
                high=np.where(np.abs(high-(self.comfort[1]-margin))<1e-6,self.comfort[1]-new,high)
            return low,high,now,engaged
    r=run_case(case,HotDirectionalMargin if candidate else parent,864)
    assert r["steps"]==864 and r["guarded"]==0
    dest=OUT/case
    dest.mkdir(exist_ok=True,parents=True)
    (dest/(r["policy"]+".json")).write_text(json.dumps(r,indent=2))
    print(case,r["policy"],r["score"],flush=True)
if __name__=="__main__":
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[k]="1"
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,[(f"building_train_{b}/phoenix_{w}",a) for b,w in [(1,5),(8,4),(2,6)] for a in (False,True)]))
