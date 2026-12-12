from pathlib import Path
import csv,json,os,sys
r=Path.cwd(); d=Path(__file__).resolve().parent
kit=(r/'../../work/starter-kit').resolve()
sys.path[:0]=[str(kit),str(kit/'.venv/Lib/site-packages')]
os.chdir(kit)
import numpy as np
import pandas as pd
from smart_buildings import evaluate as ev
cfg=kit/'smart_buildings/training_scenarios/building_train_2/fairbanks_2/config.gin'
env=ev.load_hybrid_environment(cfg)
m=ev.create_building_meta_data(env,cfg.parent)
nb=json.loads((r/'results/superv3-minneapolis2/source.ipynb').read_bytes())
ns={'__name__':'area_audit'}
exec('\n\n'.join(''.join(c['source']) for c in nb['cells'][2:5]),ns)
p=ev.initialize_policy(ns['V2CD_SuperV3'],m,env.action_spec())
old=r/'results/H-031-partial-heat35/building_train_2-fairbanks_2/A'
with (old/'actions.jsonl').open() as f:
 from itertools import islice
 a=np.array([json.loads(l)['continuous_action'] for l in islice(f,1440)])
h=pd.read_csv(old/'A/ahu_log.csv',nrows=1440)
x=pd.read_csv(d/'predictions.csv')
z=x.zone.map({n:i for i,n in enumerate(p.zones)}).to_numpy()
s=x.step.to_numpy()-1
assert (pd.to_datetime(x.timestamp)==pd.to_datetime(h.timestamp.iloc[s]).reset_index(drop=True)).all()
ahu=p.zone_ahu[z]
sup=h[[k for k in h if k.startswith('ahu_supply_temps_')]].to_numpy()[s,ahu]
on=h[[k for k in h if k.startswith('ahu_run_cmds_')]].to_numpy()[s,ahu]>0
cool=on & (a[s,p.valve_slot[z]]<-0.999999) & (sup<x.target_K.to_numpy()-1)
cuts=np.quantile(p.area,[1/3,2/3])
assert len(np.unique(p.area))>3
x['area']=p.area[z]
x['size']=np.searchsorted(cuts,x.area)
x['error']=x.superv3_K-x.target_K
x['abs_error']=x.error.abs()
x['cooling_air_proxy']=cool
out=x.groupby(['cooling_air_proxy','size']).agg(rows=('error','size'),rooms=('zone','nunique'),min_m2=('area','min'),max_m2=('area','max'),bias_K=('error','mean'),mae_K=('abs_error','mean'))
out.to_csv(d/'area-audit.csv')
print(out.to_string())

