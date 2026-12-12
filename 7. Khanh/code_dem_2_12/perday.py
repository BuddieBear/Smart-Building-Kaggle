import sys, pandas as pd
A, B, s = sys.argv[1], sys.argv[2], sys.argv[3]
out = {}
for k, d in (('A', A), ('B', B)):
    df = pd.read_csv(f'{d}/{s}.csv'); n = len(df); ts = pd.to_datetime(df.timestamp)
    day = ts.dt.strftime('%a %m-%d')
    c = -0.6*df.normalized_productivity_regret/n; e = (0.2*df.normalized_energy_cost+0.2*df.normalized_carbon_emission)/n
    g = pd.DataFrame({'day': day, 'c': c, 'e': e}).groupby('day', sort=False).sum()
    out[k+'_c'] = g.c*1e6; out[k+'_e'] = g.e*1e6
t = pd.DataFrame(out); t['dc'] = t.B_c - t.A_c; t['de'] = t.B_e - t.A_e; t['d'] = t.dc + t.de
print(t.round(1).to_string()); print(t.sum().round(1).to_string())
