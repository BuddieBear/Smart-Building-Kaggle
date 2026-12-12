"""Ghi trạng thái nội bộ nmindui từng bước: lead_scale, có đang sưởi trước không, nhiệt độ ước lượng."""
import sys, os, importlib, argparse
from pathlib import Path
import numpy as np, pandas as pd
KIT = Path('/home/user/sb/starter-kit'); sys.path.insert(0, str(KIT)); sys.path.insert(0, '/home/user/sb/nmwork')
ap = argparse.ArgumentParser(); ap.add_argument('--policy', default='nm_policy:SubmissionPolicy')
ap.add_argument('--scen', required=True); ap.add_argument('--steps', type=int, default=8640); ap.add_argument('--out', required=True)
a = ap.parse_args(); out = Path(a.out).resolve(); os.chdir(KIT)
from smart_buildings import evaluate as ev
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
mod, cls = a.policy.split(':'); Policy = getattr(importlib.import_module(mod), cls)
d = KIT/'smart_buildings/training_scenarios'/a.scen
env = ev.load_hybrid_environment(d/'config.gin'); tr = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
env.metrics_path=None; env._occupancy_normalization_constant=125.0
meta = ev.create_building_meta_data(env, d); pol = ev.initialize_policy(Policy, meta, env.action_spec())
rows = []; orig = pol._decide
def wrapped(obs):
    act = orig(obs); est, low, high, reading = pol.debug
    rows.append(dict(k=pol.k, scale=pol.lead_scale, Tmean=float(np.average(est, weights=pol.area)), Tmin=float(est.min()),
                     low=float(np.mean(low)), run=int(np.sum(act['discrete_action'][:pol.na])), released=int(pol.released.sum())))
    return act
pol._decide = wrapped
ev.run_policy(env, tr, pol, a.steps)
df = pd.DataFrame(rows); rc = pd.DataFrame(tr.reward_components).reset_index(drop=True)
n = min(len(df), len(rc)); df = pd.concat([df.iloc[:n].reset_index(drop=True), rc.iloc[:n]], axis=1)
df.to_csv(out, index=False); print('saved', out, len(df))
