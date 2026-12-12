"""Hàng đợi job (policy, kịch bản, thư mục) chạy trên 2 nhân; bỏ qua job đã có kết quả."""
import sys, json
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, '/home/user/sb/rbwork')
from runner import run_one
if __name__ == '__main__':
    jobs = [l.split() for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
    todo = []
    for pol, scen, out in jobs:
        out = str(Path(out).resolve()); Path(out).mkdir(parents=True, exist_ok=True)
        if (Path(out) / (scen.replace('/', '__') + '.csv')).exists(): continue
        todo.append((pol, scen, 8640, out))
    print('jobs:', len(todo), flush=True)
    with Pool(2) as p:
        for r in p.imap(run_one, todo, chunksize=1): pass
