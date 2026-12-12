"""Chạy notebook nộp (nền nmindui) như Kaggle, trừ dòng khởi động server."""
import os, json
nb = json.load(open(os.environ['NB_PATH'])); g = globals()
for c in nb['cells']:
    if c['cell_type'] != 'code': continue
    s = ''.join(c['source'])
    if 'DATA_ROOT' in s and 'candidates' in s:
        s = "import sys\nfrom pathlib import Path\nDATA_ROOT = Path('/home/user/sb/nmwork')\nsys.path.insert(0, str(DATA_ROOT))\n"
    if 'SmartBuildingsInferenceServer(SubmissionPolicy).run' in s:
        s = s[:s.index('smart_buildings_inference_server.SmartBuildingsInferenceServer')]
    exec(compile(s, 'nbcell', 'exec'), g)
