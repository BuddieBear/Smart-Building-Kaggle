"""Read-only analysis of paired reward traces; no simulator calls."""
import csv, json, math, statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
OUT=R/'ab-horizon-review-20261207'
OUT.mkdir(exist_ok=True)
MILESTONES=[600,1440,2880,4320,6480,8640]

def j(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def trace(path):
    with open(path,encoding='utf-8',newline='') as f: return list(csv.DictReader(f))
def write(name,rows):
    if not rows:return
    with open(OUT/name,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def firstfile(base,glob):
    x=list(Path(base).glob(glob));return x[0] if len(x)==1 else None
def add(label,scenario,a,b,expected):
    if a and b and a.exists() and b.exists(): pairs.append((label,scenario,a,b,expected))

pairs=[]
a30=j(R/'nmindui-full30-6ef9f365/manifest.json')['records']
h21=j(R/'H-021-final20-revised/manifest.json')
for sc,folder in h21['sources'].items():
    add('H-021',sc,Path(a30[sc]['folder'])/'A/reward_components.csv',Path(folder)/'H-021/reward_components.csv',8640)
h25=j(R/'H-025-empty30-d8af5309/manifest.json')
for sc,folder in h25['jobs'].items():
    add('H-025',sc,Path(a30[sc]['folder'])/'A/reward_components.csv',Path(folder)/'H-025/reward_components.csv',8640)
v2=R/'v2safe-full20-20261207-valid'
for sc in j(R/'X-18-two-cases/manifest.json')['scenarios']:
    key=sc.replace('/','-')
    add('X-18',sc,v2/key/'V2Safe/reward_components.csv',R/'X-18-two-cases'/key/'V2Safe/reward_components.csv',8640)
for sc in j(R/'X-18-expanded16/manifest.json')['scenarios']:
    key=sc.replace('/','-')
    add('X-18',sc,v2/key/'V2Safe/reward_components.csv',R/'X-18-expanded16'/key/'V2Safe/reward_components.csv',8640)
# Preserve one completed run per scenario/mechanism. Interrupted jobs are rejected below.
seen=set(); unique=[]
for x in pairs:
    k=x[:2]
    if k not in seen:seen.add(k);unique.append(x)
pairs=unique
for label,run in [('H-027','H-027-screen'),('H-023','H-023-683266d9'),('H-024','H-024-893a7632')]:
    for b in (R/run).glob('building_train_*-*/*/reward_components.csv'):
        key=b.parent.parent.name
        for sc in a30:
            if sc.replace('/','-')==key:
                a=(v2/key/'V2Safe/reward_components.csv') if label=='H-027' else firstfile(R/'nmindui-scan30-268e2b67',key+'*/A/reward_components.csv')
                add(label,sc,a,b,1440)

rows=[]; curves=[]; daily=[]; invalid=[]
for label,sc,ap,bp,n in pairs:
    A=trace(ap); B=trace(bp)
    if len(A)<n or len(B)!=n or any(A[i]['timestamp']!=B[i]['timestamp'] for i in range(n)):
        invalid.append({'mechanism':label,'scenario':sc,'a_steps':len(A),'b_steps':len(B),'reason':'step count or timestamp mismatch'});continue
    d=[]
    for a,b in zip(A[:n],B):
        x=float(a['agent_reward'])-float(b['agent_reward'])
        if not math.isfinite(x):break
        d.append(x)
    if len(d)!=n:
        invalid.append({'mechanism':label,'scenario':sc,'a_steps':len(A),'b_steps':len(B),'reason':'nonfinite reward'});continue
    aa=-sum(float(x['agent_reward']) for x in A[:n])/n
    # Difference smaller than 0.1% of A full score or 1e-6 absolute is a practical tie.
    tol=max(1e-6,0.001*aa)
    s=0.; cum=[]; first_nonzero=None; first_meaningful=None
    for i,x in enumerate(d,1):
        s+=x;v=s/i;cum.append(v)
        if first_nonzero is None and abs(x)>1e-10:first_nonzero=i
        if first_meaningful is None and abs(v)>tol:first_meaningful=i
        curves.append({'mechanism':label,'scenario':sc,'step':i,'timestamp':A[i-1]['timestamp'],'delta_step':x,'delta_cumulative':v,'delta_cumulative_pct_a':100*v/aa if aa else 0})
    def decision(v):return 'better' if v < -tol else ('worse' if v > tol else 'tie')
    final=decision(cum[-1]); marks={m:decision(cum[m-1]) for m in MILESTONES if m<=n}
    daily_dec=[]; daily_mean=[]
    # 288 simulation steps per complete day; the first partial calendar day is kept as a 288-step block.
    for end in range(288,n+1,288):
        st=end-288; dd=sum(d[st:end])/288
        daily.append({'mechanism':label,'scenario':sc,'block':end//288,'first_step':st+1,'last_step':end,'start_timestamp':A[st]['timestamp'],'end_timestamp':A[end-1]['timestamp'],'delta_daily_mean':dd,'delta_daily_sum':sum(d[st:end]),'delta_cumulative':cum[end-1]})
        daily_dec.append(decision(cum[end-1]));daily_mean.append(cum[end-1])
    reversals=[]; last=None
    for idx,v in enumerate(daily_dec):
        if v!='tie':
            if last is not None and v!=last:reversals.append((idx+1)*288)
            last=v
    stable=None
    if n==8640 and final!='tie':
        for idx,v in enumerate(daily_dec):
            if v==final and all(z==final for z in daily_dec[idx:]):stable=(idx+1)*288;break
    elif n==8640 and final=='tie':
        for idx,v in enumerate(daily_dec):
            if all(z=='tie' for z in daily_dec[idx:]):stable=(idx+1)*288;break
    weather=sc.split('/')[1].split('_')[0]
    row={'mechanism':label,'scenario':sc,'weather':weather,'steps':n,'a_score':aa,'b_score':aa+cum[-1],'delta_final':cum[-1],'delta_pct_a':100*cum[-1]/aa if aa else 0,'tolerance':tol,'final':final,'first_reward_divergence_step':first_nonzero,'first_meaningful_step':first_meaningful,'daily_reversals':';'.join(map(str,reversals)),'stable_day_end_step':stable,'a_path':str(ap),'b_path':str(bp)}
    for m in MILESTONES:
        row[f'decision_{m}']=marks.get(m,'unobserved')
        row[f'delta_{m}']=cum[m-1] if m<=n else ''
    rows.append(row)
write('pairs.csv',rows);write('daily.csv',daily);write('curve.csv',curves);write('invalid.csv',invalid)
full=[x for x in rows if x['steps']==8640]
summary=[]
for subset,label in [(full,'all')]+[(list(filter(lambda x:x['mechanism']==k,full)),k) for k in sorted(set(x['mechanism'] for x in full))]:
    for m in MILESTONES:
        if not subset:continue
        wrong=sum(x[f'decision_{m}']!=x['final'] for x in subset)
        true_change=[x for x in subset if x['final']!='tie']
        miss=sum(x[f'decision_{m}']!=x['final'] for x in true_change)
        summary.append({'group':label,'step':m,'n_all':len(subset),'wrong_all':wrong,'wrong_all_pct':100*wrong/len(subset),'n_change':len(true_change),'wrong_change':miss,'wrong_change_pct':100*miss/len(true_change) if true_change else ''})
write('milestone_errors.csv',summary)
with open(OUT/'summary.json','w',encoding='utf-8') as f:
    json.dump({'pair_count':len(rows),'full_count':len(full),'short_count':len(rows)-len(full),'invalid':invalid,'full_by_mechanism':dict(Counter(x['mechanism'] for x in full)),'stable_median_steps':statistics.median(x['stable_day_end_step'] for x in full if x['stable_day_end_step']) if full else None,'stable_range_steps':[min(x['stable_day_end_step'] for x in full if x['stable_day_end_step']),max(x['stable_day_end_step'] for x in full if x['stable_day_end_step'])] if full else None},f,ensure_ascii=False,indent=2)
print(json.dumps(j(OUT/'summary.json'),ensure_ascii=False));print('milestones',summary)
