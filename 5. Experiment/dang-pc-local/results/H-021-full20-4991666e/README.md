# H-021 · 20 ca đủ kỳ đã chốt trước khi chạy

Danh sách trong manifest.json và fixed-scenarios.txt được ghi trước khi khởi chạy B. Mỗi vùng thời tiết bốn ca, số ca theo tòa 1/2/4/5/7/8 là 4/4/3/3/3/3. Chọn ca có cải thiện ngắn hạn, ca trùng và ca tăng phạt tiện nghi mạnh; không đổi danh sách sau khi thấy kết quả đủ kỳ.

A tái dùng từ nmindui-full30-6ef9f365. B lấy trực tiếp policy.py của H-021-adfccf7d, giữ hash nguồn. Seed 42, simulator 1fb7560, 8.640 bước. Config PC kiểm raw hash; laptop kiểm thêm canonical hash để xử lý CRLF. Nhiệt độ và occupancy ghi sau bước theo tracker gốc. Full evaluator bỏ hook trace ngắn từng làm gián đoạn fallback, giữ nguyên get_action của controller. Runtime diagnostics ghi số fallback nếu có.

PC tối đa 4 job, 14 ca. Laptop tối đa 3 job, 6 ca, được xác minh qua alias smart-laptop, hostname, user, Python, simulator commit, policy, config và dữ liệu mặt bằng. Python laptop trong venv 3.12.14. Log laptop kéo về cùng thư mục này trên PC. Các lệnh thực thi và stdout lưu ở file tên ca-command.json và ca-evaluator.log.

comparison.csv chia từng ca thành full, first1440 và remaining7200. Score là âm reward trung bình trong mỗi đoạn. Phạt tiện nghi là âm tổng normalized_productivity_regret ở bước reward có người; năng lượng/carbon là tổng thành phần chuẩn hóa. Phần tổng và trung bình giữa hai đoạn có độ dài khác nhau cần đọc cùng số bước. So prefix B với log B ngắn đã lưu để kiểm độ tương đương pipeline.

## Dừng ba ca laptop theo quyết định mới

Người dùng yêu cầu dừng ba ca tòa 5 trên laptop và chỉ hoàn tất ba ca PC bổ sung đang chạy. Đã dừng ba worker Python cùng ba tiến trình wrapper đúng đường dẫn và scenario, thu thư mục và stopped-jobs.json về PC. Các ca dừng không có audit/reward hoàn tất và được loại khỏi tập đủ kỳ. Thư mục từng ca còn trống; mã policy/runner chung và lệnh khởi chạy đã được lưu ở thư mục lô. Bộ đánh giá cuối theo quyết định mới gồm 17 ca đã đủ kỳ và ba ca PC bổ sung. Danh sách 20 gốc được giữ trong manifest, không ghi đè; phải đọc kết quả cuối là danh sách điều chỉnh sau khi một số kết quả đã biết.

