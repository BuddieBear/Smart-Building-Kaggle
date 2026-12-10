"""Run the two approved cases on PC, one native thread per job."""
import concurrent.futures,json,os,subprocess,sys,time
from pathlib import Path
from run import CASES,ROOT,SIM

phase=sys.argv[1]
assert phase in {'smoke','full'}
steps=600 if phase=='smoke' else 8640
names=sorted(CASES)
for name in names:
    assert not (ROOT/phase/name.replace('/','-')).exists(),name
env=dict(os.environ,PYTHONPATH=f"{SIM};{SIM/'.venv/Lib/site-packages'}",PYTHONHASHSEED='42')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    env[key]='1'
def launch(name):
    log_path=ROOT/phase/(name.replace('/','-')+'.log')
    log_path.parent.mkdir(parents=True,exist_ok=True)
    with log_path.open('x',encoding='utf-8') as log:
        code=subprocess.call([sys.executable,str(ROOT/'run.py'),name,'--steps',str(steps),'--phase',phase],cwd=SIM,env=env,stdout=log,stderr=subprocess.STDOUT)
    return name,code,str(log_path)
start=time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    results=list(pool.map(launch,names))
record={'phase':phase,'steps':steps,'cases':results,'wall_seconds':time.perf_counter()-start}
(ROOT/phase/'batch.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps(record,indent=2),flush=True)
raise SystemExit(int(any(code for _,code,_ in results)))
