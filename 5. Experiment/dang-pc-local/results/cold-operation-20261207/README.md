# Soi vận hành cực lạnh · 7/12/2026

Chỉ đọc sáu log A/H-021 Fairbanks 1/2/8, 8.640 bước/log. Script experiments/review_cold_operation.ps1 kiểm số dòng, timestamp reward/AHU và tổng ba thành phần có trọng số khớp -agent_reward. Nguồn theo hai manifest full30 A và final20 H-021. Không chạy simulator hoặc sửa controller.

## Phát hiện chính: chờ xác nhận tòa trống tới một giờ

Cả ba ca có ít nhất một ngày occupancy reward bằng 0 cả ngày nhưng AHU chạy buổi sáng. Fairbanks 1: 2/1 và 16/1; Fairbanks 2: 20/2; Fairbanks 8: 10/11. Đây là bốn ngày hoàn chỉnh nằm trong kỳ; chưa dùng lịch ngày lễ để giải thích hay điều khiển. daily.csv lưu hai arm. Log AHU run_cmds lấy trạng thái ahu.run_command sau bước, theo scenario_generator.py tại simulator đã lưu; không phải bảng các phương án controller đã cân nhắc.

H-021: tổng mất score 06:05–07:00 là 5,323335707 (Fairbanks 1, hai ngày), 1,281095110 (Fairbanks 2), 1,438941203 (Fairbanks 8). Tổng 8,043372020, bằng 1,2765% tổng mất score B của ba ca (630,128277865). Đây là phần phạt ghi nhận ở cửa sổ, không phải mức tiết kiệm dự báo. Riêng 06:35–07:00 tổng 3,764203265, khoảng 0,5974% tổng ba ca. Không bao gồm chi phí preheat trước 06:00.

Code policy.py: EMPTY_CONFIRM_HOURS=1.0; _targets chỉ trả engaged=False khi count=0 và elapsed >= ngưỡng đó trong giờ lịch. Đọc occupancy quan sát có thể trễ so với reward; log B không lưu đầy đủ input count mỗi bước nên chưa khẳng định chính xác từng quyết định dựa trên số đo nào. _sense.day_off không phải bộ nhận biết ngày nghỉ: nó được gán theo biến động occupancy và đặt lại khi hai count liên tiếp bằng 0. Không thể dùng tên biến để suy đã nhận ra ngày nghỉ.

Đối chứng: 62 ngày có người quan sát được trong ba log B, giờ đầu có người trong reward là 06:00 (53), 06:05 (8), 06:10 (1). Bao gồm ngày biên có log một phần; chưa phải xác minh phân bố mọi ngày hoặc mọi scenario. Cần rà đủ 30 ca và độ trễ count trước khi rút ngắn ngưỡng. Tắt sớm có thể gây lạnh khi có người đến muộn. Không dùng knowledge ngày trống cả ngày làm input policy.

## Loại bớt một hướng ít ảnh hưởng

Khi mọi AHU đều off, tổng mất score B chỉ khoảng 0,06 / 0,03 / 0,12 ở ba ca, dưới 0,1% từng ca. Không ưu tiên tối ưu riêng giữ nước nóng khi mọi AHU tắt trên các log này. Phần chi phí lúc trống chủ yếu trùng lúc ít nhất một AHU đang chạy, không phải toàn bộ là lãng phí. buckets.csv và off-ahu-gas-episodes.csv lưu số liệu.

## Cơ chế đáng kiểm tra tiếp

Ứng viên là giảm riêng EMPTY_CONFIRM_HOURS từ 1,0 xuống 0,5 giờ, không chỉnh lead/preheat, boost, margin hoặc dispatch. Đây là giá trị nhóm đề xuất để thử, chưa có ablation public chứng minh. Cần phân tích input occupancy hiện có trên 30 ca trước khi chốt H và ca đối chứng đến muộn. Chưa triển khai, chưa trình như cải tiến đã được chứng minh. So sánh A/B phải tính cả ngày và cả kỳ vì nhiệt tồn lại ảnh hưởng về sau.
