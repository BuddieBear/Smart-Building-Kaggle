# Dán vào 1 ô Colab (đã mount Drive). Xuất 36 ca val36 của 4 bản Preheat06 ra 1 file CSV trên Drive.
import json, glob, os, csv
R = '/content/drive/MyDrive/sb_ablation/results_nb'
labels = ['Preheat06', 'Preheat06_GainClamp', 'Preheat06_GainFloor050', 'Preheat06_GainClampOutsidePreheat']
rows = []
for f in sorted(glob.glob(f'{R}/**/8640/Preheat06.json', recursive=True)):
    d = os.path.dirname(f)
    case = os.path.relpath(os.path.dirname(d), R).replace('fp/validation/cases/', '')
    row = {'case': case}
    for L in labels:
        p = f'{d}/{L}.json'
        if os.path.exists(p):
            j = json.load(open(p))
            row[f'{L}_score'] = j['score']; row[f'{L}_pdh'] = j['person_degree_hours']
    rows.append(row)
out = f'{R}/val36_preheat06_4ban.csv'
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['case'] + [f'{L}_{k}' for L in labels for k in ('score', 'pdh')])
    w.writeheader(); w.writerows(rows)
print(len(rows), 'ca ->', out)
