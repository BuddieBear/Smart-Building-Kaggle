# Code thí nghiệm đêm 2/12/2026 — nmindui hay rishabh, và cải tiến trên nền nmindui

Đường dẫn trong code trỏ tới máy chạy thí nghiệm (`/home/user/sb/...`): sửa `KIT` (starter kit, commit `1fb7560`, Python 3.12)
và đường dẫn tới `nm_src.py` (cell 2 của notebook nmindui, SHA-256 `43c20dde…`) trước khi chạy lại.

| File | Làm gì |
| --- | --- |
| `nm_policy.py` | Nạp nguyên văn `HeatBalanceDispatchPolicy` của nmindui |
| `nm_variants.py` | Các biến thể đã thử. `LongRatio` là **bản chọn**: sáng thường chỉ học từ sáng thường; sáng sau kỳ vắng dài (> 24 h không ai) dùng thêm hệ số riêng và trần 6 h. Các bản khác: `LongSetbackStart` (hai trí nhớ độc lập, bắt đầu 1.0), `LongSetbackStart2` (bắt đầu 2.0), `QuickEmpty` (nhả ngày trống sau 30 phút) |
| `runner.py`, `qrunner.py`, `dq.py` | Chạy policy trên các kịch bản; `dq.py` là hàng đợi động đọc lại file job mỗi lần |
| `nmdiag.py` | Ghi `lead_scale`, giờ bắt đầu sưởi, nhiệt độ ước lượng từng bước (dùng để tìm chỗ hở) |
| `perday.py`, `pair.py`, `breakdown.py` | So sánh theo ngày / theo kịch bản, tách comfort và năng lượng |
| `final_nm.py`, `final_table.csv` | Bảng cuối: rishabh, rishabh + nhóm, nmindui, nmindui + nhóm trên 30 kịch bản |
| `mkchart.py` | Sinh dữ liệu biểu đồ nmindui so với rishabh |
| `build_nb_nm.py`, `nbcheck_nm.py` | Tạo notebook nộp và chạy lại chính notebook đó trên simulator local |

Ghi chú: singapore_1, _3, _4 chưa chạy bản `LongRatio` (hết giờ); 3 kịch bản Singapore còn lại đều trùng hệt nmindui gốc.
