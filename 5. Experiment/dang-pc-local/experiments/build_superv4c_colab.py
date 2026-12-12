"""Package exact team notebook controller cells into a four-job Colab replay."""
import hashlib
import json
from pathlib import Path

ROOT = Path(r"D:\chatbot\Smart-Building-Kaggle\3. Our Solutions")
OUT = Path(__file__).resolve().parents[1] / "results" / "SuperV4c-C7-924-Four-Jobs-Colab.ipynb"
NAMES = ("V2CD_SuperV3", "V2CD_SuperV4c_C7")

def cell(source, typ="code"):
    item = dict(cell_type=typ, metadata={}, source=source.splitlines(keepends=True))
    if typ == "code":
        item.update(execution_count=None, outputs=[])
    return item

def main():
    bundles = {}
    digests = {}
    for name in NAMES:
        path = ROOT / f"{name} - Kaggle submission.ipynb"
        raw = path.read_bytes()
        digests[name] = hashlib.sha256(raw).hexdigest()
        notebook = json.loads(raw)
        bundles[name] = ["".join(notebook["cells"][i]["source"]) for i in (2, 3, 4)]
    intro = """# Kiểm tra bản 0,00924 trên 2 ca mới (4 job)

So sánh **A = V2CD_SuperV3** (public score nhóm báo 0,00923) và **B = V2CD_SuperV4c_C7** (0,00924). Mỗi ca chạy cả A/B đủ 8.640 bước, seed 42, cùng config. Score thấp hơn là tốt hơn. Đây là local evaluation, không phải nộp Kaggle.

Hai ca đã chốt trước khi chạy: `building_train_7/singapore_2` (cùng layout có hai cửa sổ Singapore khác từng làm V4 xấu đi) và `building_train_4/phoenix_5` (nắng nóng trên layout đã kiểm tra với Phoenix 8). Cả hai nằm trong 258 cặp ngoài 30 training gốc của `local-test-288.zip`; đây vẫn là các layout và weather có liên hệ với tập public, **không phải holdout độc lập**. Không chọn theo score của chính hai ca này.

Notebook chứa nguyên code policy lấy từ notebook nhóm trên nhánh Dung-PC commit `d14ee9994422265f09fb9821cde52280e82b3306`. Cần upload file `local-test-288.zip` bạn đang có. Runtime CPU là đủ; dùng tối đa 4 process nếu RAM cho phép. Mỗi process lưu manifest, reward từng bước, action từng bước và summary vào thư mục riêng. Ở cuối tạo ZIP để tải.
"""
    setup = """import os, sys, subprocess, pathlib
KIT = pathlib.Path('/content/starter-kit')
if not KIT.exists():
    subprocess.run(['git','clone','https://github.com/smart-buildings-2026/starter-kit.git',str(KIT)],check=True)
subprocess.run(['git','-C',str(KIT),'checkout','1fb75606d12e016463fbc63de704967c5b2bf9d5'],check=True)
subprocess.run([sys.executable,'-m','pip','install','-q','-e',str(KIT)],check=True)
print('Simulator:',subprocess.check_output(['git','-C',str(KIT),'rev-parse','HEAD'],text=True).strip())
"""
    data = """import hashlib, json, re, zipfile, pathlib
from google.colab import files
zips = files.upload()
assert 'local-test-288.zip' in zips, 'Hãy upload đúng local-test-288.zip'
archive = pathlib.Path('/content/local-test-288.zip')
if not archive.exists(): archive.write_bytes(zips['local-test-288.zip'])
DATA = pathlib.Path('/content/local-test-288')
CASES = ['building_train_7/singapore_2', 'building_train_4/phoenix_5']
with zipfile.ZipFile(archive) as z:
    for case in CASES:
        for suffix in ('config.gin','floor_plan.npy','zone_map.npy'):
            member = f'local-test-288/{case}/{suffix}'
            assert member in z.namelist(), member
            z.extract(member, '/content')
for case in CASES:
    path = DATA/case/'config.gin'
    text = path.read_text()
    (DATA/case/'metrics').mkdir(exist_ok=True)
    for label, filename in [('floor_plan_filepath','floor_plan.npy'),('zone_map_filepath','zone_map.npy'),('metrics_path','metrics')]:
        text, count = re.subn(r'(?m)^'+label+r'\\s*=.*$',label+' = "'+str((DATA/case/filename).resolve())+'"',text)
        assert count == 1, (case,label,count)
    path.write_text(text)
    print(case,'config',hashlib.sha256(path.read_bytes()).hexdigest())
"""
    policy = "POLICY_CELLS = " + repr(bundles) + "\nNOTEBOOK_SHA256 = " + repr(digests) + "\nprint(NOTEBOOK_SHA256)\n"
    runner = """import multiprocessing as mp, os, sys, json, time, random, hashlib, pathlib, math
import numpy as np
from smart_buildings import evaluate as ev
OUT = pathlib.Path('/content/results_924')
OUT.mkdir(exist_ok=True)

def run_job(job):
    case, name = job
    for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    os.chdir(KIT)
    config = DATA/case/'config.gin'
    dest = OUT/case.replace('/','__')/name
    dest.mkdir(parents=True,exist_ok=False)
    scope = {}
    for source in POLICY_CELLS[name]:
        exec(compile(source, name, 'exec'), scope)
    policy_type = scope[name]
    random.seed(42); np.random.seed(42)
    env = ev.load_hybrid_environment(config)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.
    meta = ev.create_building_meta_data(env, config.parent)
    policy = ev.initialize_policy(policy_type,meta,env.action_spec())
    tracker = ev.SimulationTracker(env,vmin=280,vmax=310,capture_snapshots=False)
    original = policy.get_action
    manifest = dict(case=case,policy=name,notebook_sha256=NOTEBOOK_SHA256[name],
                    config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                    simulator='1fb75606d12e016463fbc63de704967c5b2bf9d5',seed=42,steps=8640)
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    start = time.perf_counter()
    with (dest/'actions.jsonl').open('x') as f:
        def traced(obs):
            action = original(obs)
            f.write(json.dumps({k:np.asarray(v).tolist() for k,v in action.items()})+'\\n')
            return action
        policy.get_action = traced
        result = ev.run_policy(env,tracker,policy,8640)
    assert result['num_steps']==8640 and np.isfinite(tracker.rewards).all()
    ev.save_data(tracker,dest,'Replay')
    summary = dict(**manifest,score=-float(result['mean_reward']),reward=float(result['total_reward']),
                   wall_seconds=time.perf_counter()-start)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    return summary

JOBS = [(case,name) for case in CASES for name in ('V2CD_SuperV3','V2CD_SuperV4c_C7')]
with mp.get_context('fork').Pool(processes=min(4,len(JOBS),os.cpu_count() or 2)) as pool:
    rows = pool.map(run_job,JOBS)
assert len(rows)==4
for case in CASES:
    pair = {r['policy']:r for r in rows if r['case']==case}
    a,b = pair['V2CD_SuperV3'],pair['V2CD_SuperV4c_C7']
    print(case, 'A',a['score'],'B',b['score'],'delta %',100*(b['score']/a['score']-1))
(OUT/'comparison.json').write_text(json.dumps(rows,indent=2))
"""
    download = """import shutil
from google.colab import files
archive = shutil.make_archive('/content/SuperV4c-C7-924-four-jobs','zip',OUT)
files.download(archive)
"""
    nb = dict(cells=[cell(intro,"markdown"),cell(setup),cell(data),cell(policy),cell(runner),cell(download)],
              metadata=dict(kernelspec=dict(display_name="Python 3",language="python",name="python3"),colab=dict(provenance=[])),
              nbformat=4,nbformat_minor=5)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf-8")
    print(OUT, OUT.stat().st_size)

if __name__ == '__main__': main()
