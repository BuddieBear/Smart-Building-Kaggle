# Ý tưởng cải tiến cho Khánh (12/12): sửa GainClamp để chạy được trên Preheat06

Đưa cho Antigravity đọc. LLM của Khánh chỉ soạn, **chưa chạy thử bản nào** (container thiếu thư viện mô phỏng; mới kiểm notebook nạp được class).

## Vấn đề
- GainClamp ([0,8; 1,8]×gain0, cải tiến của Khánh) giúp trên LB 2/2 lần: CD_Super 0.00923 → 0.00920, DualZero 0.00920 → 0.00919.
- Trên Preheat06 (LB 0.00916) thì **tệ hơn +0,34% trên val36** (25/36 ca tốt hơn nhưng PDH 495 → 626; 973300 hỏng: singapore_2 PDH 0,01 → 10,3; Minneapolis PDH 12,6 → 73,3).
- Giả thuyết: `_dispatch` tính nhiệt cần = (target − T) / gain. Gain học được trôi xuống (Minneapolis trung vị 0,38–0,59×gain0), một phần là thật (khối nhiệt). Kẹp lên 0,8 → dispatch cấp thiếu nhiệt. Preheat06 dồn sưởi vào cú nước rút ngắn cuối (21 phút) nên thiếu nhiệt lúc đó làm phòng trễ giờ mở cửa.

## Hai arm, mỗi arm 1 thay đổi trên Preheat06 (notebook đã đóng gói trong thư mục này)
1. **GainFloor050**: chỉ chặn dưới `gain >= 0,5×gain0`, bỏ chặn trên (gain không bao giờ trôi lên 1,8 nên chặn trên vốn không có tác dụng). Giữ phần chống sụp về sàn 0,35 (ca b7/minneapolis_4), không ép các phòng lạnh 0,5–0,8.
2. **GainClampOutsidePreheat**: giữ kẹp [0,8; 1,8] nhưng tắt kẹp khi đang preheat (`engaged and not now`), bật lại khi vào giờ tiện nghi.

## Cách thử (theo quy tắc chốt trước)
- Base = Preheat06, đã có kết quả val36 trên Drive `sb_ablation/results_nb` (nhãn `Preheat06`), nên chỉ cần chạy 2 arm: 72 lần chạy, khoảng 2 tiếng trên Colab 8 nhân. Dùng `nb_panel.py` như `preheat06_gainclamp_colab.ipynb`, thay 2 notebook.
- Đáng nộp khi: ≥ 1% tốt hơn Preheat06 trên val36, ≥ 27/36 ca, không ca nào tệ hơn > 1%, Minneapolis không tệ hơn. Lợi < 1% thì LB không đoán được.
- Nếu V7Preheat06 của Dũng ra LB tốt hơn 0.00916, arm thắng nên ghép lên V7Preheat06 thay vì Preheat06.
- Nộp bằng tài khoản team (whysoez), 5 lượt mới từ 7h 12/12, chọn bài final trước 21h.
