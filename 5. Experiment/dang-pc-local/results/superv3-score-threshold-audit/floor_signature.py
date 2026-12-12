from pathlib import Path
import os,sys,json,csv

r=Path.cwd(); kit=(r/'../../work/starter-kit').resolve()
sys.path[:0]=[str(kit),str(kit/'.venv/Lib/site-packages')]; os.chdir(kit)
import numpy as np
from smart_buildings import evaluate as ev
import pandas as pd
d=r/'results'; rows=[]
for p in [*sorted((d/'H-031-partial-heat35').glob('building*/A/A')),*sorted(d.glob('superv3-minneapolis[23]/B/RecoveryFloor'))]:
    sc=p.parts[-3]; cfg=kit/'smart_buildings/training_scenarios'/sc.replace('-','/')/'config.gin' if sc.startswith('building') else d/'recoveryfloor-minneapolis-fixtures/building_train_8'/('minneapolis_'+sc[-1])/'config.gin'
    env=ev.load_hybrid_environment(cfg); m=ev.create_building_meta_data(env,cfg.parent)
    with (p.parent/'actions.jsonl').open() as f: a=np.array([json.loads(l)['continuous_action'] for l in f])
    h=pd.read_csv(p/'ahu_log.csv'); v=pd.read_csv(p/'reward_components.csv'); assert len(a)==len(h)==len(v)==8640 and (pd.to_datetime(h.timestamp)==pd.to_datetime(v.timestamp)).all()
    active=np.zeros(8640,bool); counts=0; flow=0; allflow=0; ex=0; at=0; window=np.zeros(8640,bool); maybe=0
    for i,(ahu,zones) in enumerate(sorted(m['ahu_zone_assignments'].items())):
        group=[m['zone_action_indices'][z.replace('room_','VAV_')] for z in zones]
        dam=(1+a[:,[z['supply_air_damper_percentage_command'] for z in group]])/2
        valve=(1+a[:,[z['reheat_valve_percentage_command'] for z in group]])/2
        pressure=(a[:,m['pressure_indices'][i]]+1)*1000
        on=h[f'ahu_run_cmds_{i}'].values>0
        floor=on & (abs(pressure-200)<.01);at+=int(floor.sum())
        window|=floor & ((dam>.1001)&(valve<1e-6)).any(axis=1)
        match=np.zeros(dam.shape,bool)
        for old in (260,340,450,600,800,1100,1500,2000):
            y=np.isclose(dam,.1*np.sqrt(old/200),atol=1e-6,rtol=0)
            match|=y & (y.sum(axis=1)>=2)[:,None]
        match &=floor[:,None] & (valve<1e-6)
        counts+=int(match.sum()); active|=match.any(axis=1)
        q=h[f'ahu_flow_rates_{i}'].values;allflow+=q.sum()
        frac=np.sum(np.where(match,dam-.1,0),axis=1)/np.maximum(dam.sum(axis=1),1e-8)
        flow+=float((frac*q).sum())
    score=-v.agent_reward.to_numpy()
    rows.append(dict(case=sc,floor_ahu_steps=at,screen_steps=int(window.sum()),signature_steps=int(active.sum()),zone_steps=counts,flow_pct=100*flow/allflow,step_score_pct=100*score[active].sum()/score.sum(),first=str(v.timestamp[active].iloc[0]) if active.any() else ''))
    print(rows[-1],flush=True)
out=r/'results/superv3-score-threshold-audit/floor-signature.csv'
with out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


