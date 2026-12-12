#!/bin/bash
# Chờ drun xong, rồi chạy base cho các kịch bản có kích hoạt (triggers > 0) mà chưa có base.
cd /home/user/sb/rbwork
while pgrep -f "drun.py full/LLcap" > /dev/null; do sleep 20; done
/home/user/sb/starter-kit/.venv/bin/python -I - <<'PY' > jobs4.txt
import json, os
for l in open('q3.log'):
    if not l.startswith('{'): continue
    r = json.loads(l)
    f = 'full/Base/' + r['scen'].replace('/', '__') + '.csv'
    if r['triggers'] > 0 and not os.path.exists(f):
        print('rb_policy:SubmissionPolicy', r['scen'], 'full/Base')
PY
/home/user/sb/starter-kit/.venv/bin/python qrunner.py jobs4.txt > q4.log 2>&1
