"""Nạp notebook nộp như Kaggle sẽ chạy (trừ dòng khởi động server) để kiểm tra trên simulator local."""
import os, sys, json, re
NB = os.environ['NB_PATH']
os.environ['SB_COMPETITION_DATA_FOLDER'] = '/home/user/sb/rbwork/'
os.environ['SB_MODULE_DIR'] = '/tmp/nbcheck_modules'
nb = json.load(open(NB))
g = globals()
for c in nb['cells']:
    if c['cell_type'] != 'code': continue
    s = ''.join(c['source'])
    if 'SmartBuildingsInferenceServer(SubmissionPolicy).run' in s:
        s = s[:s.index('smart_buildings_inference_server.SmartBuildingsInferenceServer')]
    exec(compile(s, 'nbcell', 'exec'), g)
