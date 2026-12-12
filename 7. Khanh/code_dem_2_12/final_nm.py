import glob, os, json, pandas as pd
def scores(d):
    return {os.path.basename(f)[:-4]: -pd.read_csv(f, usecols=['reward']).reward.mean() for f in glob.glob(f'{d}/*.csv')}
ll = {}
for l in open('/home/user/sb/rbwork/q3.log').readlines() + open('/home/user/sb/rbwork/q5.log').readlines():
    if l.startswith('{'): r = json.loads(l); ll[r['scen'].replace('/', '__')] = -r['mean_reward']
rb = {**ll, **scores('/home/user/sb/rbwork/full/Base')}
t = pd.DataFrame({'RB': pd.Series(rb), 'RBLL': pd.Series(ll), 'NM': pd.Series(scores('full/NM')), 'NMLR': pd.Series(scores('full/NMLR'))})
t['clim'] = [s.split('__')[1].split('_')[0] for s in t.index]
t['NMvsRB'] = 100*(t.NM/t.RB-1); t['LRvsNM'] = 100*(t.NMLR/t.NM-1); t['LRvsRB'] = 100*(t.NMLR/t.RB-1)
t = t.sort_values(['clim', 'NMvsRB'])
pd.set_option('display.float_format', '{:.6f}'.format); pd.set_option('display.width', 220); print(t.to_string())
a = t.dropna(subset=['NM']); print('NM có n=%d: RB %.7f RBLL %.7f NM %.7f  NM vs RB %+.2f%%' % (len(a), a.RB.mean(), a.RBLL.mean(), a.NM.mean(), 100*(a.NM.mean()/a.RB.mean()-1)))
b = t.dropna(subset=['NM', 'NMLR']); print('NM&NMLR n=%d: NM %.7f NMLR %.7f (%+.2f%%)  RB %.7f (%+.2f%% NMLR vs RB)  RBLL %.7f' % (len(b), b.NM.mean(), b.NMLR.mean(), 100*(b.NMLR.mean()/b.NM.mean()-1), b.RB.mean(), 100*(b.NMLR.mean()/b.RB.mean()-1), b.RBLL.mean()))
c = t.copy(); c['NMLRf'] = c.NMLR.fillna(c.NM.where(c.clim == 'singapore')); c = c.dropna(subset=['NM', 'NMLRf'])
print('Singapore NMLR=NM giả định, n=%d: NM %.7f NMLR %.7f (%+.2f%%) RB %.7f RBLL %.7f' % (len(c), c.NM.mean(), c.NMLRf.mean(), 100*(c.NMLRf.mean()/c.NM.mean()-1), c.RB.mean(), c.RBLL.mean()))
print('identical NMLR==NM:', list(b[b.NMLR == b.NM].index))
t.to_csv('final_table.csv')
