# Phân tích ba ca cực lạnh · 7/12/2026

Giả định ưu tiên: tập chấm có nhiều ca cực lạnh hơn; chưa xác minh phân bố đó. Phân tích A nmindui và B H-021 đã có, Fairbanks 1/2/8, mỗi arm 8.640 bước. Không chạy simulator. Script: experiments/review_cold.ps1; đầu vào lần theo manifest nmindui-full30-6ef9f365 và H-021-final20-revised. Script xác nhận số dòng và timestamp reward/timeseries. Các điều kiện policy/config đã kiểm trong hồ sơ đối chứng cũ, không kiểm hash lại trong lượt này.

## Phương pháp

Tổng mức mất score = -sum(agent_reward); score ca = tổng đó / 8640. Đóng góp tiện nghi = -0,6 × normalized_productivity_regret; năng lượng = 0,2 × normalized_energy_cost; carbon = 0,2 × normalized_carbon_emission. normalized_* chưa chứa trọng số objective này. Xác nhận tổng ba thành phần khớp -agent_reward từng dòng với sai số <1e-7. Đây sửa lại lời giải thích sai trước trong chat rằng normalized_* đã chứa trọng số.

Phân kỳ theo occupancy reward: trống, 60 phút từ bước có người đầu tiên mỗi ngày, và thời gian còn lại có người. Khác giờ lịch trong policy. Reward/timeseries là sau bước; không ghép ngược trực tiếp thành estimate trước action. Lệch sâu: occupancy toàn tòa >0 và có ít nhất một nhiệt độ zone ngoài 294–297 K quá 5 K, không chứng minh chính zone đó có người.

## 1. Năng lượng/carbon là trọng tâm score cực lạnh

Ở B, hai thành phần chiếm 98,28% / 99,53% / 99,79% mức mất score lần lượt Fairbanks 1/2/8; cộng ba ca là 98,88%. Fairbanks 1 đóng góp 365,1695 / 630,1283 = 57,95% tổng phạt ba ca. Đây là cơ sở ưu tiên chi phí vận hành sưởi, không phải bằng chứng hệ đang đun thừa. Gas_cost và electric_cost trong periods.csv là chi phí thô, không cộng thêm vào score.

## 2. Hiệu ứng truyền sang ngoài giờ làm giảm lợi ích H-021

H-021 giảm phạt sau giờ đầu có người ở cả ba ca: 1,79098 / 0,30070 / 0,92324 đơn vị có trọng số. Phần trống và giờ đầu tăng, bù mất 29,04% / 19,60% / 31,98% khoản đó. Không được suy rằng tắt nhiệt lúc trống sẽ tiết kiệm các khoản này: trạng thái nhiệt ảnh hưởng hôm sau, và phần trống gồm cả preheat cần thiết. Xem periods.csv để tái lập.

## 3. Lệch sâu đáng kiểm tra nhưng chưa phải hướng tiết kiệm lớn nhất

15 bước Fairbanks 1 A có tổng mất score 7,60 so với 366,44 cả ca (~2,07%). Tiện nghi riêng 15 bước chiếm 26,51% tiện nghi cả ca, không phải 26,51% score. Fairbanks 2/8 không có bước qua bộ lọc này. Vì thế không ưu tiên tối ưu score toàn nhóm chỉ từ lệch sâu. Phải bảo vệ tiện nghi và kiểm tra zone occupancy trước khi giải thích nguyên nhân.

## Bước tiếp theo

Ưu tiên soi quyết định vận hành sưởi ở Fairbanks 1, đối chiếu 2/8; rà chi phí gas và pha preheat/giữ nhiệt, cùng quyết định AHU/áp suất. H-012, H-020, H-023 cho thấy hạ nhiệt nước hoặc thoát boost đơn giản có thể xấu score, không lặp lại thiếu đối chứng. Log hiện chưa có cost/dự báo của từng phương án dispatch và occupancy từng zone, nên chưa chọn được một sửa đổi duy nhất có cơ sở chắc. Chưa tạo H mới hoặc xin chạy B từ các tỷ trọng chi phí này.
