"""Launch only explicitly selected, previously unstarted cases."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
from run import SIM

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
names = sys.argv[1:]
assert 1 <= len(names) == len(set(names)) <= 4
assert set(names) <= set(manifest["scenarios"])
for name in names:
    assert not (root / name.replace("/", "-")).exists(), name

env = dict(os.environ, PYTHONPATH=f"{SIM};{SIM / '.venv/Lib/site-packages'}",
           PYTHONHASHSEED="42", MPLBACKEND="Agg")
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    env[key] = "1"

def launch(name):
    with (root / (name.replace("/", "-") + ".log")).open("x") as log:
        code = subprocess.call([sys.executable, str(root / "run.py"), "worker", str(root), name],
                               cwd=SIM, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(name, code, flush=True)
    return code

with concurrent.futures.ThreadPoolExecutor(max_workers=len(names)) as pool:
    results = list(pool.map(launch, names))
raise SystemExit(int(any(results)))
