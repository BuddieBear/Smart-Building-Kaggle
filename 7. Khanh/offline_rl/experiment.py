"""Collect fixed replay, fit the residual policy offline, or run paired evaluations."""

import argparse
import ast
import csv
import hashlib
import json
import os
import random
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / 'starter-kit'
BLOCK = 6
GAMMA = 0.9  # discount per half-hour


def load_submission(path, directory, add_residual):
    """Run the controller definitions from the actual notebook, without the gateway."""
    stub_root = HERE.parent / 'code_dem_1_12'
    os.environ['SB_COMPETITION_DATA_FOLDER'] = str(stub_root)
    os.environ['SB_MODULE_DIR'] = directory
    cells = json.loads(path.read_text(encoding='utf-8'))['cells']
    namespace = {'__name__': 'submission'}
    for cell in cells:
        if cell['cell_type'] != 'code':
            continue
        code = ''.join(cell['source'])
        if 'class SubmissionPolicy(' in code:
            if add_residual:
                exec((HERE / 'residual_policy.py').read_text('utf-8'), namespace)
                code = code.replace('self._impl = GroupPolicy(', 'self._impl = ResidualPolicy(')
            tree = ast.parse(code)
            tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom,
                                                                 ast.FunctionDef, ast.ClassDef))]
            code = tree
        exec(compile(code, path.name, 'exec'), namespace)
    return namespace['SubmissionPolicy']


def rollout(args):
    # Each worker uses one policy module set, one gin environment and one RNG seed.
    mode, notebook, output, scenario, steps, seed, phase = args
    digest = hashlib.sha256(notebook.read_bytes()).hexdigest()
    if mode == 'evaluate' and output.exists():
        completed = json.loads(output.read_text(encoding='utf-8'))
        if (completed.get('notebook_sha256') == digest and completed['steps'] == steps
                and completed['scenario'] == scenario and completed['seed'] == seed):
            return
    os.chdir(KIT)
    sys.path.insert(0, str(KIT))
    from smart_buildings import evaluate as ev
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as tmp:
        cls = load_submission(notebook, tmp, mode == 'collect')
        location = KIT / 'smart_buildings' / 'training_scenarios' / scenario
        env = ev.load_hybrid_environment(location / 'config.gin')
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        policy = cls(ev.create_building_meta_data(env, location), env.action_spec())
        impl = policy._impl
        if mode == 'collect':
            impl.behavior = lambda state: (int(rng.integers(3)) + phase) % 3
        from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
        tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
        tracker.reset()
        obs = tracker.last_obs
        replay, total, block_reward = [], 0., 0.
        actions = Counter()
        for index in range(steps):
            act = policy.get_action(obs)
            if policy._failures:
                raise RuntimeError(f'Unexpected fallback in {scenario} at step {index}')
            if hasattr(impl, 'margin_action') and index % BLOCK == 0:
                actions[impl.margin_action] += 1
            obs, reward, terminated, truncated, _ = tracker.step(ev.validate_action(act, env.action_spec()))
            reward = float(reward)
            if not np.isfinite(reward):
                raise ValueError('Invalid simulator reward')
            total += reward
            block_reward += reward
            if (index + 1) % BLOCK == 0 and mode == 'collect':
                # A time limit in this experiment still has a valid bootstrap state.
                replay.append((scenario, seed, index + 1 - BLOCK, impl.last_context,
                               impl.margin_action, block_reward / BLOCK, impl.context(obs),
                               int(terminated or truncated)))
                block_reward = 0.
            if terminated or truncated:
                break
        result = dict(scenario=scenario, seed=seed, steps=index + 1, cost=-total / (index + 1),
                      notebook_sha256=digest,
                      fallback=policy._failures, decision_counts=dict(actions))
        if hasattr(impl,'selected'):
            result['selected_expert'] = impl.selected
        components = tracker.reward_components
        for name, column, weight in [('comfort','normalized_productivity_regret',-0.6),
                                     ('energy','normalized_energy_cost',0.2),
                                     ('carbon','normalized_carbon_emission',0.2)]:
            result[name] = weight * float(np.mean([r[column] for r in components]))
        if mode == 'collect':
            with output.with_suffix('.csv').open('w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(['scenario','seed','step','s','a','r','next','done'])
                writer.writerows(replay)
        output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result), flush=True)


def fit(replays):
    """Support-constrained tabular fitted Q iteration on a fixed batch."""
    rows = []
    for path in sorted(replays.glob('*.csv')):
        with path.open(encoding='utf-8') as file:
            trajectory = list(csv.DictReader(file))
        # Use the very same state encoder as the exported controller.
        module = {'GroupPolicy': object}
        exec((HERE/'residual_policy.py').read_text('utf-8'), module)
        stage = module['occupancy_stage']
        occupied = 0
        for i,r in enumerate(trajectory):
            if i and trajectory[i-1]['raw_next'] != r['s']:
                raise ValueError('Broken replay transition')
            r['raw_next'] = r['next']
            occupied = 0 if r['s'] == 'idle' else occupied + 1
            r['s'] = stage(r['s'], occupied)
            r['next'] = stage(r['next'], 0 if r['next'] == 'idle' else occupied + 1)
        rows.extend(trajectory)
    if not rows:
        raise ValueError('Empty replay dataset')
    # Common weather and occupancy generate large predictable changes in cost.
    # Subtract the same reference at each scenario/time across the three
    # counterbalanced trajectories. The reference never depends on the action
    # being evaluated and is unnecessary at inference.
    paired = defaultdict(list)
    for r in rows:
        paired[r['scenario'],r['seed'],r['step']].append(r)
    if any(len(block) != 3 for block in paired.values()):
        raise ValueError('Fit requires exactly three counterbalanced trajectories per scenario/seed')
    for block in paired.values():
        actions = {int(r['a']) for r in block}
        if actions != {0,1,2} and not all(r['s']=='idle' and r['a']=='0' for r in block):
            raise ValueError('Action rotation mismatch at a paired decision')
        reference = np.mean([float(r['r']) for r in block])
        for r in block:
            r['r'] = float(r['r']) - reference
    groups = defaultdict(list)
    for row in rows:
        groups[row['s'], int(row['a'])].append(row)
    states = sorted({r['s'] for r in rows} | {r['next'] for r in rows})
    support = {s: [a for a in range(3) if a == 0 or
                    (len(groups[s,a]) >= 12 and
                     len({r['scenario'].split('/')[0] for r in groups[s,a]}) >= 2)]
               for s in states}
    q = {(s, a): 0.0 for s in states for a in support[s]}
    for _ in range(200):
        v = {s: max(q[s,a] for a in support[s]) for s in states}
        targets = {(s,a): np.array([float(r['r']) + GAMMA * (1-int(r['done'])) * v[r['next']]
                                    for r in group]) for (s,a), group in groups.items()
                   if a in support[s] and group}
        update = {k: float(targets[k].mean()) if k in targets else 0.0 for k in q}
        if max(abs(q[k] - update[k]) for k in q) < 1e-9:
            q = update
            break
        q = update
    policy = {}
    for s in states:
        if s == 'idle' or len(groups[s,0]) < 12:
            continue
        # Shrink noisy switches toward the base; this is a heuristic, not a CI.
        base = targets[s,0]
        best = 0
        gain = 0.
        for a in support[s]:
            if a == 0:
                continue
            values = targets[s,a]
            noise = np.sqrt(base.var()/len(base) + values.var()/len(values))
            improvement = q[s,a] - q[s,0] - 0.5 * noise
            if improvement > gain:
                best, gain = a, improvement
        if best:
            policy[s] = best
    return {'policy':policy, 'blocks':len(rows), 'gamma':GAMMA,
            'scenarios':sorted({r['scenario'] for r in rows}),
            'counts':{f'{s}:{a}':len(g) for (s,a),g in sorted(groups.items()) if g},
            'q':{f'{s}:{a}':v for (s,a),v in sorted(q.items())}}


def package(base, fit_result, target):
    notebook = json.loads(base.read_text(encoding='utf-8'))
    model = (HERE / 'residual_policy.py').read_text(encoding='utf-8')
    model = model.replace('POLICY = {}', 'POLICY = ' + repr(fit_result['policy']))
    cells = notebook['cells']
    cells[0]['source'] = (
        '# Earlier start + offline residual Q-learning\n\n'
        'Bản nền là Earlier start after long setbacks của nhóm, phát triển từ '
        'Smart Buildings Competition | Beginner Friendly v15 của Rishabh Bafna '
        '(Apache-2.0). Các thành phần kế thừa của Daniel Wu, MorS1337/sbx, '
        'jazivxt và penguin069 được ghi công trong các cell bên dưới. Sau hơn '
        '24 giờ vắng người, bộ điều khiển có thể nâng trần thời gian sưởi sớm '
        'từ 3,5 lên 6 giờ nếu mô hình phục hồi nhiệt chạm trần cũ.\n\n'
        '### Quyết định học offline\n\n'
        'Mỗi 6 bước (30 phút), bảng Q chọn giữ nguyên, nới hoặc thu hẹp dải nhiệt '
        'mục tiêu 0,15 K ở mỗi phía. Ngưỡng tiện nghi dùng để chấm điểm vẫn do '
        'simulator quy định. Trạng thái dùng số người hiện tại, nhiệt độ ngoài '
        'trời so với cận dưới tiện nghi và độ lệch nhiệt trung bình của các vùng. '
        'Chỉ áp dụng điều chỉnh trong giờ tiện nghi khi cảm biến ghi nhận có người. '
        'Các trạng thái chưa đủ dữ liệu dùng hành động gốc.\n\n'
        f'Tập huấn luyện cố định gồm {fit_result["blocks"]:,} chuyển tiếp 30 phút '
        f'từ {len(fit_result["scenarios"])} kịch bản. Mỗi lượt ghi trạng thái, hành động, '
        'reward trung bình 6 bước và trạng thái kế. Ba lượt đối chứng luân phiên các '
        'hành động ở cùng thời điểm. Khi fit, trừ reward tham chiếu chung của ba lượt '
        'rồi cập nhật Q với hệ số chiết khấu 0,9. Mỗi hành động bổ sung cần ít nhất '
        '12 mẫu từ hai tòa nhà. Bảng hành động đã học nằm trong lớp ResidualPolicy.\n\n'
        '### Chạy notebook\n\n'
        'Trên Kaggle, gắn dữ liệu cuộc thi NeurIPS 2026 Smart Buildings và chạy '
        'các cell theo thứ tự. Các mô-đun và bảng hành động đã học được nhúng sẵn. '
        'Có thể tái lập việc fit từ thư mục replay bằng experiment.py trong cùng dự án.'
    ).splitlines(True)
    pos = next(i for i,c in enumerate(cells) if 'class SubmissionPolicy(' in ''.join(c['source']))
    cells.insert(pos, dict(cell_type='code', id='offline-residual', metadata={}, source=model.splitlines(True),
                           outputs=[], execution_count=None))
    cell = cells[pos+1]
    src = ''.join(cell['source'])
    assert src.count('self._impl = GroupPolicy(') == 1
    cell['source'] = src.replace('self._impl = GroupPolicy(', 'self._impl = ResidualPolicy(').splitlines(True)
    for c in cells:
        if c['cell_type'] == 'code':
            c.update(outputs=[], execution_count=None)
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['collect','evaluate','fit'])
    parser.add_argument('--notebook', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--scenarios', nargs='+', default=[])
    parser.add_argument('--steps', type=int, default=576)
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--phase', type=int, choices=(0,1,2), default=0)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    notebook, directory = args.notebook.resolve(), args.out.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if args.mode == 'fit':
        result = fit(args.replay.resolve())
        (directory/'fit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        package(notebook, result, directory/'earlier-start-margin-ablation.ipynb')
        print(json.dumps(result,indent=2))
    else:
        import multiprocessing as mp
        if not args.scenarios or args.steps < BLOCK or args.steps % BLOCK:
            parser.error('Supply scenarios and a positive number of complete six-step blocks')
        suffix = f'_{args.seed}' + (f'_p{args.phase}' if args.phase else '')
        jobs = [(args.mode, notebook, directory/(s.replace('/','__')+suffix+'.json'),
                 s,args.steps,args.seed,args.phase) for s in args.scenarios]
        with mp.Pool(args.workers, maxtasksperchild=1) as pool:
            pool.map(rollout,jobs,chunksize=1)
