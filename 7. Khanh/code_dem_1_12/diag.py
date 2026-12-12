"""Chạy 1 kịch bản và ghi trạng thái nội bộ của policy theo từng bước (để chẩn đoán)."""
import sys, os, time, importlib, argparse
from pathlib import Path
import numpy as np, pandas as pd
KIT = Path('/home/user/sb/starter-kit'); sys.path.insert(0, str(KIT)); sys.path.insert(0, '/home/user/sb/rbwork')
ap = argparse.ArgumentParser(); ap.add_argument('--policy', default='rb_policy:SubmissionPolicy')
ap.add_argument('--scen', required=True); ap.add_argument('--steps', type=int, default=8640); ap.add_argument('--out', required=True)
a = ap.parse_args(); out = Path(a.out).resolve(); os.chdir(KIT)
from smart_buildings import evaluate as ev
from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
mod, cls = a.policy.split(':'); Policy = getattr(importlib.import_module(mod), cls)
d = KIT/'smart_buildings/training_scenarios'/a.scen
env = ev.load_hybrid_environment(d/'config.gin'); tr = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
env.metrics_path=None; env._occupancy_normalization_constant=125.0
meta = ev.create_building_meta_data(env, d); pol = ev.initialize_policy(Policy, meta, env.action_spec())
impl = getattr(pol, '_impl', pol); rows = []
orig = impl.get_action
def wrapped(obs):
    act = orig(obs); o = np.asarray(obs, float).reshape(-1)
    h = impl.history[-1] if impl.history else None
    low = getattr(impl, '_last_low', None)
    T = impl._zone_temperatures(o)
    rows.append(dict(step=impl.step_count, hour=impl._hour(o), occ=float(o[impl.occupancy_index]),
        Tmean=float(np.average(T, weights=impl.zone_area)), Tmin=float(T.min()),
        low=float(np.mean(low)) if low is not None else np.nan,
        run=int(np.sum(act['discrete_action'][:impl.num_ahus])), pump=int(act['discrete_action'][-1]),
        flow=float(np.sum(h['conductance'])/impl.AIR_CAPACITY) if h else 0.0,
        reheat=float(np.sum(h['reheat'])) if h else 0.0,
        out=float(np.mean(h['outside'])) if h else np.nan,
        water=float(impl._temperature(o, impl.water_sensor, 'supply_water_temperature_sensor', 340.0))))
    return act
impl.get_action = wrapped
if impl is not pol:
    pass
ev.run_policy(env, tr, pol, a.steps)
df = pd.DataFrame(rows)
rc = pd.DataFrame(tr.reward_components).reset_index(drop=True)
n = min(len(df), len(rc)); df = pd.concat([df.iloc[:n].reset_index(drop=True), rc.iloc[:n]], axis=1)
df.to_csv(out, index=False); print('saved', out, len(df))
