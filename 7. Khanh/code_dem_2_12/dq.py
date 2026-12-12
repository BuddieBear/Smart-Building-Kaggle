"""Hàng đợi động: mỗi worker đọc lại file job mỗi lần cần việc mới (có thể nối thêm job khi đang chạy).
Job đã có CSV kết quả thì bỏ qua; job đang chạy được đánh dấu bằng file claim."""
import sys, os, time, json
from pathlib import Path
from multiprocessing import Process
sys.path.insert(0, '/home/user/sb/nmwork')
JOBS, NW = str(Path(sys.argv[1]).resolve()), int(sys.argv[2]) if len(sys.argv) > 2 else 2
CLAIMS = Path('/home/user/sb/nmwork/claims'); CLAIMS.mkdir(exist_ok=True)
def next_job():
    for l in open(JOBS):
        if not l.strip() or l.startswith('#'): continue
        pol, scen, out = l.split()
        out = str(Path(out).resolve()); csv = Path(out) / (scen.replace('/', '__') + '.csv')
        if csv.exists(): continue
        claim = CLAIMS / (Path(out).name + '__' + scen.replace('/', '__'))
        try:
            os.close(os.open(str(claim), os.O_CREAT | os.O_EXCL)); return pol, scen, out
        except FileExistsError:
            continue
    return None
def worker():
    from runner import run_one
    while True:
        j = next_job()
        if j is None:
            time.sleep(30)
            if next_job_peek() is None: return
            continue
        pol, scen, out = j; Path(out).mkdir(parents=True, exist_ok=True)
        try: run_one((pol, scen, 8640, out))
        except Exception as e: print(json.dumps({'error': str(e), 'scen': scen, 'out': out}), flush=True)
def next_job_peek():
    for l in open(JOBS):
        if not l.strip() or l.startswith('#'): continue
        pol, scen, out = l.split(); out = str(Path(out).resolve())
        if (Path(out) / (scen.replace('/', '__') + '.csv')).exists(): continue
        if (CLAIMS / (Path(out).name + '__' + scen.replace('/', '__'))).exists(): continue
        return True
    return None
if __name__ == '__main__':
    ps = [Process(target=worker) for _ in range(NW)]
    for p in ps: p.start()
    for p in ps: p.join()
