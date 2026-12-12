# Code thí nghiệm đêm 1/12/2026 — cải tiến notebook rishabh

Mục đích: tái lập điểm của notebook *Smart Buildings Competition | Beginner Friendly* (rishabh, public 0.00963)
trên simulator Round 2 của starter kit, kiểm chứng giả thuyết "sáng sau kỳ vắng dài bị sưởi quá muộn",
và đóng gói notebook nộp `int3405_group_longsetback.ipynb`.

Đường dẫn trong code đang trỏ tới máy chạy thí nghiệm (`/home/user/sb/...`). Muốn chạy lại trên máy khác:
sửa `KIT` trong `runner.py`, `drun.py`, `diag.py` (thư mục starter kit, commit `1fb7560`, Python 3.12) và `RB` trong `rb_policy.py`
(thư mục chứa `cell3.py`, `cell4.py`, `mods/` giải nén từ notebook gốc).

## File

| File | Làm gì |
| --- | --- |
| `rb_policy.py` | Nạp nguyên văn `ApexCrownPolicy` (cell 3) và wrapper `SubmissionPolicy` (cell 4, bỏ dòng chạy server) |
| `kaggle_evaluation/` | Stub: chỉ có lớp `Policy` rỗng để notebook import được khi chạy local |
| `variants.py` | Các biến thể của nhóm. `LongLead` (+ `LL6s10`, `LL6s15`, `LL6s075`, `LL5s10`): nới tham số ở mọi sáng sau kỳ vắng dài. `LLcap`: chỉ nới khi mô hình của controller báo trần 3.5 h đang chặn — **bản được chọn** |
| `runner.py` | Chạy 1 policy trên nhiều kịch bản song song, lưu phạt theo từng bước ra CSV |
| `qrunner.py` | Hàng đợi job (policy, kịch bản, thư mục), bỏ qua job đã có kết quả |
| `drun.py` | Chạy `LLcap`, in số lần kích hoạt (`triggers`) và số lần controller lỗi phải dùng hành động dự phòng (`failures`) |
| `diag.py` | Ghi trạng thái nội bộ của controller từng bước (nhiệt độ trung bình/thấp nhất, cận dưới band, số AHU chạy, lưu lượng, reheat, nước nóng) |
| `breakdown.py`, `ceiling.py` | Tách điểm phạt theo comfort / năng lượng, theo khung giờ, theo khí hậu |
| `pair.py`, `perday.py` | So sánh cặp base và biến thể theo kịch bản và theo từng ngày |
| `build_nb.py` | Tạo notebook nộp: giữ nguyên các cell của rishabh, chèn cell `GroupPolicy`, đổi 1 dòng ở cell server |
| `nbcheck_mod.py` | Chạy chính notebook nộp trên simulator local (đã khớp `LLcap` đến từng chữ số trên 10 ngày fairbanks_1) |
| `jobs*.txt`, `chain*.sh` | Thứ tự các lần chạy trong đêm |

## Ví dụ

```bash
python runner.py --policy rb_policy:SubmissionPolicy --scens building_train_1/fairbanks_1 --out full/Base
python drun.py full/LLcap building_train_1/fairbanks_1
python pair.py full/Base full/LLcap
python perday.py full/Base full/LLcap building_train_1__fairbanks_1
```
