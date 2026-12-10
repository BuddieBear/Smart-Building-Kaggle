"""Export the exact evaluated observation-only source as a Kaggle notebook."""
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SOURCE=(ROOT/'policy.py').read_text(encoding='utf-8')
SHA=hashlib.sha256(SOURCE.encode('utf-8')).hexdigest()
REPORT=ROOT/'comparison.json'
lines=[
    '# CleanDrift ObservationGuard · X-18 · bản submission',
    '',
    'Bản này dùng **chỉ observation hiện tại, lịch sử observation và metadata** được giao cho `get_action`. ',
    'Không đọc `get_reward_info_and_response()`, `zone_reward_infos` hay occupancy thật từng phòng.',
    '',
    'Nguồn controller gốc: V2Safe_CleanDrift trong notebook của nhóm. Nhóm bổ sung một bộ chặn bảo thủ: ',
    'chỉ công nhận phòng trống sau khi tín hiệu nhiệt giải thích được **toàn bộ** lượt người rời tòa; ',
    'nếu CleanDrift chỉ gán được một phần thì không cộng các lượt đó vào bộ đếm phòng trống. ',
    'Đây là một cơ chế mới dùng được ở inference, **khác** bản OracleGuard chẩn đoán bằng occupancy thật.',
    '',
    f'Mã băm SHA-256 của policy đã đánh giá local: `{SHA}`.',
    'Notebook tự kiểm lại hash trước khi mở gateway. Score local và public leaderboard là hai kết quả khác nhau.',
]
if REPORT.exists():
    result=json.loads(REPORT.read_text(encoding='utf-8'))
    lines += ['', '## Kiểm chứng local trước khi xuất', '', '| Ca | A gốc | B observation | Δ B−A | Bản oracle tham khảo |', '|---|---:|---:|---:|---:|']
    for row in result:
        o=row['oracle_diagnostic']['score'] if row['oracle_diagnostic'] else float('nan')
        lines.append(f"| {row['scenario']} | {row['a']['score']:.9f} | {row['b_observation_guard']['score']:.9f} | {row['delta_score_pct_a']:+.3f}% | {o:.9f} |")
    lines += ['', 'Δ âm nghĩa là score giảm, tốt hơn. Hai ca được chọn đích danh vì bản oracle từng giảm nhiều nhất trên chúng; chưa chứng minh tổng quát hóa.']
else:
    lines += ['', '**Kiểm chứng 2 ca đủ kỳ còn đang chạy; chưa có kết luận A/B cuối cùng.**']
lines += ['', '## Cách chạy', '',
          'Gắn **Competition Data** của `neurips-2026-smart-buildings` trong Kaggle Notebook; bật CPU và tắt Internet. ',
          'Chạy các cell từ trên xuống. Cell cuối chạy `SmartBuildingsInferenceServer`; xem output gateway trong `/kaggle/working`. ',
          'Chỉ gửi phiên bản để chấm public leaderboard sau khi gateway hoàn tất thành công.']

def cell(kind,source):
    result={'cell_type':kind,'metadata':{},'source':source.splitlines(keepends=True)}
    if kind=='code':result.update(execution_count=None,outputs=[])
    return result

setup='''import sys
from pathlib import Path

candidates = [Path('/kaggle/input/competitions/neurips-2026-smart-buildings'),
              Path('/kaggle/input/neurips-2026-smart-buildings')]
DATA_ROOT = next((p for p in candidates if (p/'smart_buildings').is_dir() and (p/'kaggle_evaluation').is_dir()), None)
if DATA_ROOT is None:
    raise FileNotFoundError('Hãy gắn Competition Data neurips-2026-smart-buildings; thiếu smart_buildings hoặc kaggle_evaluation.')
sys.path.insert(0, str(DATA_ROOT))
sys.path.insert(0, str(DATA_ROOT/'kaggle_evaluation'))
print('Competition data:', DATA_ROOT)
'''
policy=f'''import hashlib
POLICY_SOURCE = {SOURCE!r}
EXPECTED_SHA256 = {SHA!r}
actual_sha256 = hashlib.sha256(POLICY_SOURCE.encode('utf-8')).hexdigest()
if actual_sha256 != EXPECTED_SHA256:
    raise ValueError(f'Policy hash changed: {{actual_sha256}}')
exec(compile(POLICY_SOURCE, 'x18_observation_guard_evaluated.py', 'exec'))
print('Policy SHA-256:', actual_sha256)
'''
gateway='''from time import perf_counter
from kaggle_evaluation import smart_buildings_inference_server

class SubmissionPolicy(V2Safe_ObservationGuard, smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec=None):
        names = set(building_meta_data['observation_field_names'])
        if 'num_occupants' not in names or not any(name.endswith('_zone_air_temperature_sensor') for name in names):
            raise ValueError('Thiếu num_occupants hoặc nhiệt độ phòng trong observation.')
        super().__init__(building_meta_data, action_spec)

started = perf_counter()
smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=str(DATA_ROOT)
)
print(f'Gateway runtime seconds: {perf_counter()-started:.2f}', flush=True)
print('Working outputs:', sorted(str(p) for p in Path('/kaggle/working').iterdir()), flush=True)
'''
book={'cells':[cell('markdown','\n'.join(lines)+'\n'),cell('code',setup),cell('code',policy),cell('code',gateway)],
      'metadata':{'kaggle':{'dataSources':[{'sourceType':'competition','sourceId':157303}],
                            'isInternetEnabled':False,'language':'python','sourceType':'notebook','isGpuEnabled':False},
                  'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                  'title':'CleanDrift ObservationGuard X18'},'nbformat':4,'nbformat_minor':5}
out=ROOT/'CleanDrift_ObservationGuard_X18_Submission.ipynb'
out.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
for c in book['cells']:
    if c['cell_type']=='code':compile(''.join(c['source']),'cell','exec')
assert SOURCE==eval(policy.split('POLICY_SOURCE = ',1)[1].split('\nEXPECTED_SHA256',1)[0])
print(out,SHA,out.stat().st_size)
