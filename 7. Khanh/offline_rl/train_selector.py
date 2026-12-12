"""Build the episode-level offline policy and reproduce its held-out comparison."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from episode_selector import choose_expert, episode_features
from experiment import HERE, KIT, load_submission


def initial_observations(notebook, path):
    os.chdir(KIT)
    sys.path.insert(0, str(KIT))
    from smart_buildings import evaluate as ev
    configs = sorted((KIT / 'smart_buildings/training_scenarios').glob('*/*/config.gin'))
    with tempfile.TemporaryDirectory() as tmp, path.open('w',newline='',encoding='utf-8') as f:
        cls = load_submission(notebook, tmp, False)
        writer = csv.DictWriter(f, fieldnames=('scenario','outdoor_K','zones_per_ahu'))
        writer.writeheader()
        for config in configs:
            env = ev.load_hybrid_environment(config)
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            metadata = ev.create_building_meta_data(env, config.parent)
            base = cls(metadata, env.action_spec())._impl
            observation, _ = env.reset()
            features = episode_features(base,observation)
            scenario = '/'.join(config.parts[-3:-1])
            writer.writerow(dict(scenario=scenario, **features))
            print(scenario,features,flush=True)
            env.close()


def fit_tree(rows):
    # Maximize historical undiscounted episode reward, equal weight per scenario.
    # Keep a coarse split: each side needs five scenarios from at least two buildings.
    def loss(model):
        return sum(r[choose_expert(r, model)] for r in rows)
    best = {}
    for key in ('outdoor_K','zones_per_ahu'):
        values = sorted({r[key] for r in rows if np.isfinite(r[key])})
        for lo,hi in zip(values, values[1:]):
            threshold = (lo+hi)/2
            sides = [[r for r in rows if np.isfinite(r[key]) and (r[key]<=threshold)==side]
                     for side in (True,False)]
            if any(len(side)<5 or len({r['building'] for r in side})<2 for side in sides):
                continue
            for left,right in [('earlier','heat_balance'),('heat_balance','earlier')]:
                model = dict(feature=key,threshold=threshold,left=left,right=right)
                if loss(model) < loss(best)-1e-12:
                    best = model
    return best


def train(notebook, directory):
    with (directory/'initial_states.csv').open(encoding='utf-8') as f:
        states = {r.pop('scenario'):{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)}
    archive = HERE.parent/'code_dem_2_12/final_table.csv'
    with archive.open(encoding='utf-8') as f:
        rows = []
        for row in csv.DictReader(f):
            scenario = row[''].replace('__','/')
            rows.append(dict(scenario=scenario,building=scenario.split('/')[0],**states[scenario],
                             earlier=float(row['RBLL']),heat_balance=float(row['NM'])))
    train_rows = [r for r in rows if r['building'] in {f'building_train_{i}' for i in (1,2,4,5)}]
    test_rows = [r for r in rows if r['building'] in {'building_train_7','building_train_8'}]
    assert len(train_rows)==20 and len(test_rows)==10 and len(states)==30
    model = fit_tree(train_rows)
    development = []
    for building in sorted({r['building'] for r in train_rows}):
        fold_model = fit_tree([r for r in train_rows if r['building'] != building])
        for r in train_rows:
            if r['building'] == building:
                development.append((r['earlier'],r[choose_expert(r,fold_model)]))
    records = []
    for row in test_rows:
        arm = choose_expert(row,model)
        records.append(dict(**row,expert=arm,selected_cost=row[arm]))
    with (directory/'heldout_episodes.csv').open('w',newline='',encoding='utf-8') as f:
        w = csv.DictWriter(f,fieldnames=records[0]); w.writeheader(); w.writerows(records)
    results = dict(model=model,train_scenarios=len(train_rows),test_scenarios=len(records),
                   test_means={k:float(np.mean([r[k] for r in records])) for k in
                               ('earlier','heat_balance','selected_cost')},
                   training_buildings=sorted({r['building'] for r in train_rows}),
                   leave_one_training_building_out={
                       'earlier':float(np.mean([r[0] for r in development])),
                       'selector':float(np.mean([r[1] for r in development]))})
    print(json.dumps(results,indent=2))
    (directory/'episode_model.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    nb=json.loads(notebook.read_text(encoding='utf-8'))
    nm=json.loads((HERE.parent/'smartbuildingbynmindui.ipynb').read_text(encoding='utf-8'))
    nm_code=''.join(nm['cells'][2]['source'])
    if not hashlib.sha256(nm_code.encode()).hexdigest().startswith('43c20dde'):
        raise RuntimeError('Heat-balance source differs from the archived experiment')
    switch=(HERE/'episode_selector.py').read_text('utf-8').replace('MODEL = {}','MODEL = '+repr(model))
    cells=nb['cells']
    pos=next(i for i,c in enumerate(cells) if 'class SubmissionPolicy(' in ''.join(c['source']))
    for name,source in [('heat-balance-expert',nm_code),('offline-selector',switch)]:
        cells.insert(pos,dict(cell_type='code',id=name,metadata={},source=source.splitlines(True),
                              outputs=[],execution_count=None))
        pos+=1
    server=''.join(cells[pos]['source'])
    assert server.count('self._impl = GroupPolicy(')==1
    cells[pos]['source']=server.replace('self._impl = GroupPolicy(', 'self._impl = EpisodeSelector(').splitlines(True)
    intro = ('# Earlier start với bộ chọn điều khiển học offline\n\n'
             'Bộ chọn học từ các cặp điểm phạt 30 ngày của Earlier start (nhóm, trên nền '
             'Rishabh Bafna v15) và HeatBalanceDispatchPolicy (nmindui). Tại quan sát đầu '
             'tiên, bộ chọn quyết định dùng một trong hai cho toàn bộ kịch bản. Đây là '
             'contextual bandit một quyết định. Reward là âm của điểm phạt trung bình cả tháng. '
             'Huấn luyện chọn một ngưỡng để tối đa hóa reward trên 20 kịch bản thuộc các tòa '
             '1, 2, 4, 5. Mỗi nhánh cần ít nhất 5 kịch bản và 2 tòa. Khi cảm biến cần dùng '
             'thiếu dữ liệu, hệ thống chọn Earlier start.\n\n'
             'Các tòa 7 và 8 được giữ riêng để đánh giá. Toàn bộ mô hình đã được nhúng. '
             'Trên Kaggle, gắn dữ liệu cuộc thi NeurIPS 2026 Smart Buildings rồi chạy các '
             'cell theo thứ tự. Phần thuyết minh về Earlier start và nguồn Rishabh ở dưới.\n')
    cells.insert(0,dict(cell_type='markdown',id='offline-overview',metadata={},source=intro.splitlines(True)))
    for c in cells:
        if c['cell_type']=='code':
            c.update(outputs=[],execution_count=None)
    (directory/'earlier-start-offline-rl.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['states','fit'])
    parser.add_argument('--notebook',required=True,type=Path)
    args=parser.parse_args()
    nb=args.notebook.resolve()
    if args.mode=='states':
        initial_observations(nb,HERE/'initial_states.csv')
    else:
        train(nb,HERE)
