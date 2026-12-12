"""Tách score theo kịch bản: comfort / năng lượng; năng lượng theo khung giờ; gas vs điện."""
import sys, glob, numpy as np, pandas as pd
pd.set_option('display.width', 250); pd.set_option('display.float_format', '{:.6f}'.format); pd.set_option('display.max_rows', 100)
def one(f):
    df = pd.read_csv(f); n = len(df)
    ts = pd.to_datetime(df.timestamp); h = ts.dt.hour.values
    comfort = -0.6*df.normalized_productivity_regret/n
    energy = (0.2*df.normalized_energy_cost + 0.2*df.normalized_carbon_emission)/n
    day = ts.dt.normalize(); occ_day = df.groupby(day).occ.max() > 0
    iod = day.map(occ_day).values.astype(bool)
    occ = df.occ.values > 0
    gas = df.natural_gas_energy_cost.sum(); el = df.electricity_energy_cost.sum()
    return dict(scen=f.split('/')[-1][:-4], score=comfort.sum()+energy.sum(), comfort=comfort.sum(),
                E_occ=energy[occ].sum(), E_workday_pre=energy[iod & ~occ & (h < 12)].sum(),
                E_workday_post=energy[iod & ~occ & (h >= 12)].sum(), E_offday=energy[~iod].sum(),
                gas_share=gas/(gas+el+1e-12))
if __name__ == '__main__':
    rows = [one(f) for d in sys.argv[1:] for f in sorted(glob.glob(f'{d}/*.csv'))]
    t = pd.DataFrame(rows).set_index('scen')
    t['clim'] = [s.split('__')[1].split('_')[0] for s in t.index]
    print(t.sort_values('score', ascending=False))
    print('\nTrung bình theo khí hậu:'); print(t.groupby('clim').mean(numeric_only=True))
    tot = t.mean(numeric_only=True); print('\nTỔNG (trung bình 30):'); print(tot)
    for c in ['comfort','E_occ','E_workday_pre','E_workday_post','E_offday']: print(f'  {c:15s} {tot[c]/tot.score:6.1%}')
