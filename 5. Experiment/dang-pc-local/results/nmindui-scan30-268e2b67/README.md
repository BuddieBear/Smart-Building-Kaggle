# Baseline nmindui 30 ca

Chạy 28 ca mới và tái dùng 2 ca đủ điều kiện, mỗi ca 1.440 bước từ thời điểm bắt đầu chính thức. Đây là 5 ngày mô phỏng đầu. Seed 42, simulator 1fb7560, source policy hash trong manifest. Checkpoint hoặc biến thể không tham gia lô này.

Lệnh chạy từ workspace:

    py outputs/ML-Competition/experiments/scan_nmindui.py
    py outputs/ML-Competition/experiments/analyze_scan.py outputs/ML-Competition/results/nmindui-scan30-268e2b67

Script scan dùng evaluator và runner hiện có. AI viết hàng đợi và script phân tích. Source nmindui nguyên bản trong notebook local đã xác minh. Laptop 192.168.120.12:22 timeout, toàn bộ job mới chạy PC tối đa bốn cùng lúc. Hai A cũ ở H-020-eval1440-261c291a được tái dùng sau khi kiểm arm A, variant/source hash, seed, config, scenario và số bước. Manifest records chỉ rõ thư mục gốc của mỗi log dùng lại.

Tổng wall time hàng đợi 1.758,28 giây gồm chạy và kiểm tra output, chưa cộng thời gian chuẩn bị hay phân tích sau. Score từng ca là -total_reward/1440. scores.csv chứa phạt tiện nghi, năng lượng và carbon chuẩn hóa tích lũy trong từng ca. Số trung bình là trung bình đều 30 ca. Với comfort, đổi dấu normalized_productivity_regret thành độ lớn phạt dương.

observations.json và observations.csv ghi cả ca có và không có hiện tượng. Giờ đầu có người là 60 phút từ timestamp reward có total_occupancy>0 đầu tiên mỗi ngày. Nhóm early_comfort_pattern gồm các ca ít nhất 50% phạt tiện nghi trong các cửa sổ đó, không đồng nghĩa mọi ngày đều lặp. Nhóm empty_energy_pattern gồm ca ít nhất 20% phạt năng lượng tích lũy ở total_occupancy=0. Đây có thể là chi phí chuẩn bị cần thiết.

Trace startup.csv ghi observation lúc ra quyết định, reward_components.csv ghi kết quả bước mô phỏng tiếp theo. lead_scale tăng lúc count=0 chưa đủ chứng minh cập nhật sai vì occupancy trong reward bước sau có thể đã dương. Fairbanks 2 có ví dụ 2023-02-13T06:00:00-08:00, lead 1→1,3, lệch 2,867 K, observation count=0. Fairbanks 1 có ví dụ 2023-01-05T06:00:00-08:00, lead 0,884736→1,1501568, lệch 0,619 K. Hai ca trên có sự kiện, 28 ca khác không có.

Đã đối chiếu cùng chỉ số bước: cả bốn sự kiện tăng trên có total_occupancy dương trong reward bước tiếp theo (Fairbanks 1 là 4 người; Fairbanks 2 lần lượt 13, 8, 13 người). Vì vậy ưu tiên kiểm tra lệch thời điểm quan sát và phân bố lỗi đầu giờ trước khi đề xuất chặn cập nhật theo count=0.

Ca đối chứng cho phân tích đầu giờ là Fairbanks 7 có tỷ trọng 42,88%, thấp hơn ngưỡng 50%; ca có hiện tượng là Fairbanks 2 có 99,07%, ví dụ reward 2023-02-14T06:00:00. Đối với năng lượng khi trống, Denver 8 có 31,58%, ví dụ 2023-11-06T05:45:00; Fairbanks 5 chỉ 1,88%. Tất cả là quan sát baseline để chọn phép thử, chưa có kết luận hiệu quả biến thể.
