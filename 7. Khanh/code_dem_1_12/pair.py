"""So sánh cặp Base vs biến thể theo kịch bản: score, comfort, năng lượng; tách theo ngày trong tuần."""
import sys, glob, numpy as np, pandas as pd
pd.set_option('display.width', 250)
A, B = sys.argv[1], sys.argv[2]
rows = []
for fb in sorted(glob.glob(f'{B}/*.csv')):
    s = fb.split('/')[-1]; fa = f'{A}/{s}'
    try: a = pd.read_csv(fa); b = pd.read_csv(fb)
    except FileNotFoundError: continue
    n = len(a); r = {'scen': s[:-4]}
    for k, df in (('A', a), ('B', b)):
        c = -0.6*df.normalized_productivity_regret/n; e = (0.2*df.normalized_energy_cost+0.2*df.normalized_carbon_emission)/n
        r[k+'_score'] = c.sum()+e.sum(); r[k+'_c'] = c.sum(); r[k+'_e'] = e.sum()
        ts = pd.to_datetime(df.timestamp); dow = ts.dt.dayofweek.values
        r[k+'_mon'] = (c+e)[dow == 0].sum()
    r['d%'] = 100*(r['B_score']/r['A_score']-1)
    rows.append(r)
t = pd.DataFrame(rows).set_index('scen')
print(t.round(6).to_string())
print('mean A %.6f  B %.6f  d%% %.3f' % (t.A_score.mean(), t.B_score.mean(), 100*(t.B_score.mean()/t.A_score.mean()-1)))
