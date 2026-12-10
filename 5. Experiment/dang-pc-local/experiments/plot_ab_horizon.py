"""Render cumulative A/B differences from the read-only horizon analysis."""
import csv, html
from collections import defaultdict
from pathlib import Path

root=Path(__file__).resolve().parents[1]/'results/ab-horizon-review-20261207'
with (root/'pairs.csv').open(encoding='utf-8') as f:pairs=list(csv.DictReader(f))
chosen={('H-024','building_train_1/fairbanks_1'),('H-021','building_train_7/fairbanks_7'),('H-025','building_train_8/fairbanks_8'),('X-18','building_train_8/phoenix_4')}
data=defaultdict(list)
with (root/'curve.csv').open(encoding='utf-8') as f:
    for r in csv.DictReader(f):
        k=(r['mechanism'],r['scenario']); step=int(r['step'])
        if step==1 or step%48==0 or step in (600,1440,2880,4320,6480,8640):
            data[k].append((step,float(r['delta_cumulative_pct_a'])))
width,height=1200,900
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
'<rect width="100%" height="100%" fill="white"/><style>text{font-family:Arial,sans-serif;fill:#263238}.small{font-size:12px}.title{font-size:20px;font-weight:bold}</style>',
'<text x="50" y="36" class="title">Δ score tích lũy: B − A (% score A); âm là tốt hơn</text>']
panels=[('H-021',0,0,8640),('H-025',1,0,8640),('X-18',0,1,8640),('H-024 · sàng lọc 1.440 bước',1,1,1440)]
for label,col,row,n in panels:
    x0=65+col*590;y0=80+row*400; w=510;h=315
    subset=[p for p in pairs if p['mechanism']==label.split(' ')[0] and int(p['steps'])==n]
    vals=[v for p in subset for s,v in data[(p['mechanism'],p['scenario'])]]
    lo=min(vals+[0]);hi=max(vals+[0]);pad=max(0.05,(hi-lo)*0.12);lo-=pad;hi+=pad
    def X(s):return x0+w*s/n
    def Y(v):return y0+h-(v-lo)*h/(hi-lo)
    parts += [f'<text x="{x0}" y="{y0-13}" font-size="16" font-weight="bold">{html.escape(label)} ({len(subset)} cặp)</text>',f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#fbfcfd" stroke="#b0bec5"/>',f'<line x1="{x0}" x2="{x0+w}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#777" stroke-width="1"/>']
    for m in (600,1440,2880,4320,6480,8640):
        if m<=n:
            xx=X(m);parts.append(f'<line x1="{xx:.1f}" x2="{xx:.1f}" y1="{y0}" y2="{y0+h}" stroke="#d6dce0" stroke-dasharray="4,4"/>');parts.append(f'<text x="{xx:.1f}" y="{y0+h+17}" text-anchor="middle" class="small">{m}</text>')
    for p in subset:
        k=(p['mechanism'],p['scenario']); points=' '.join(f'{X(s):.1f},{Y(v):.1f}' for s,v in data[k]);mark=k in chosen
        color=('#c62828' if p['mechanism']=='H-024' else '#0068b5') if mark else '#aab7c4'
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{3 if mark else 1}" opacity="{1 if mark else .65}"/>')
        if mark:
            for rev in (p['daily_reversals'] or '').split(';'):
                if rev:
                    s=int(rev);v=min(data[k],key=lambda q:abs(q[0]-s))[1]
                    parts.append(f'<circle cx="{X(s):.1f}" cy="{Y(v):.1f}" r="5" fill="#e65100"/>')
            parts.append(f'<text x="{x0+w-5}" y="{Y(float(p["delta_pct_a"]))-5:.1f}" text-anchor="end" class="small">{html.escape(p["scenario"].split("/")[1])}</text>')
    parts.append(f'<text x="{x0+5}" y="{y0+16}" class="small">{hi:.2f}%</text><text x="{x0+5}" y="{y0+h-5}" class="small">{lo:.2f}%</text>')
parts.append('<text x="50" y="877" class="small">Đường xám: các cặp khác. Chấm cam: đảo chiều tốt/xấu đáng kể tại cuối khối 288 bước. Mốc xám: 600, 1.440, 2.880, 4.320, 6.480, 8.640.</text></svg>')
(root/'cumulative-delta.svg').write_text('\n'.join(parts),encoding='utf-8')
print(root/'cumulative-delta.svg')
