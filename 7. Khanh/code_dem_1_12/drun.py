"""Chạy LL6s10D trên các kịch bản ấm, in số lần phân kỳ (0 = trùng hệt bản gốc)."""
import sys, os, json, time
from pathlib import Path
from multiprocessing import Pool
KIT = Path('/home/user/sb/starter-kit'); sys.path.insert(0, str(KIT)); sys.path.insert(0, '/home/user/sb/rbwork')
def one(args):
    scen, outdir = args
    os.chdir(KIT)
    from smart_buildings import evaluate as ev
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
    import pandas as pd
    import variants as V; Sub = getattr(V, os.environ.get('VCLS', 'Sub_LLcap'))
    d = KIT/'smart_buildings/training_scenarios'/scen
    env = ev.load_hybrid_environment(d/'config.gin'); tr = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path=None; env._occupancy_normalization_constant=125.0
    meta = ev.create_building_meta_data(env, d); pol = ev.initialize_policy(Sub, meta, env.action_spec())
    t0 = time.time(); s = ev.run_policy(env, tr, pol, 8640)
    df = pd.DataFrame({'ts': [x.isoformat() for x in tr.timestamps], 'reward': tr.rewards, 'occ': tr.occupancy})
    rc = pd.DataFrame(tr.reward_components); df = pd.concat([df, rc.reset_index(drop=True)], axis=1)
    out = Path(outdir)/scen.replace('/', '__'); out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(str(out)+'.csv', index=False)
    r = dict(scen=scen, mean_reward=s['mean_reward'], triggers=getattr(pol._impl, 'll_triggers', -1), failures=pol._failures, sec=time.time()-t0)
    print(json.dumps(r), flush=True); return r
if __name__ == '__main__':
    out = str(Path(sys.argv[1]).resolve()); scens = sys.argv[2:]
    with Pool(2) as p: list(p.imap(one, [(s, out) for s in scens], chunksize=1))
