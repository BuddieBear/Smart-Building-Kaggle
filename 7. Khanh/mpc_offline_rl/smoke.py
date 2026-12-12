import os, sys, time
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
KIT = r"g:\Ôn thi\Học máy\Bài tập lớn\starter-kit"
sys.path.insert(0, KIT)
os.chdir(KIT)
import numpy as np
from smart_buildings import evaluate as ev
t0 = time.time()
d = os.path.join(KIT, "smart_buildings", "training_scenarios", "building_train_1", "atlanta_2")
from pathlib import Path
d = Path(d)
env = ev.load_hybrid_environment(d / "config.gin")
env.metrics_path = None
env._occupancy_normalization_constant = 125.0
meta = ev.create_building_meta_data(env, d)
print("load sec", round(time.time() - t0, 1))
pol = ev.initialize_policy(ev.AllOffPolicy, meta, env.action_spec())
obs, _ = env.reset()
t0 = time.time()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 288
tot = 0
for i in range(N):
    a = ev.validate_action(pol.get_action(obs), env.action_spec())
    obs, r, te, tr, _ = env.step(a)
    tot += float(r)
dt = time.time() - t0
print(f"{N} steps in {dt:.1f}s -> {dt/N*8640:.0f}s per 8640 steps; total reward {tot:.4f}")
