# H-021 · Đối chứng đủ 30 ca × 1.440 bước

Giữ đúng B của E-021, kiểm hash nguồn và mã thực thi từng ca. Đã kiểm 30 A và 7 B cũ theo scenario, policy, seed 42, simulator 1fb7560, config và số bước. Từng cặp khớp timestamp và occupancy trong reward. Tái dùng 7 B, chạy mới 23 B trên PC tối đa 4 job, một native thread/job. Mã B mới được đối chiếu byte với policy.py cũ; audit hash được kiểm sau chuẩn hóa xuống dòng như pipeline gốc. Thời gian lượt bổ sung 1.443,05 giây.

Score trung bình đều A 0,006701650148283652, B 0,006683776958438169, tốt hơn 0,266698%. Có 17 ca score tốt hơn, 13 ca trùng, 0 ca xấu hơn. Mức tăng tiện nghi cao nhất 0,07293447. Có 11 ca tăng tổng phạt tiện nghi có người trên 0,001. Phạt này là âm của tổng normalized_productivity_regret trên các bước total_occupancy > 0. Cột comfort_delta = B - A; dương là tăng phạt. Score_delta_pct âm là tốt hơn.

Theo tiêu chí cũ, chưa đạt giảm score >=1% và vượt bảo vệ tiện nghi ở 11 ca. Theo mục tiêu tối ưu score, B có cải thiện nhỏ trên trung bình toàn bộ 30 cửa sổ, không có ca xấu score, đi kèm đánh đổi tiện nghi. Giữ trạng thái chờ quyết định người dùng, chưa tự loại H. Phạm vi là 5 ngày đầu mỗi ca training, chưa đánh giá 30 ngày hoặc generalization.

[Chi tiết 30 ca](comparison.csv) · [Tổng hợp](summary.json) · [Đường dẫn A và B dùng lại](manifest.json).
