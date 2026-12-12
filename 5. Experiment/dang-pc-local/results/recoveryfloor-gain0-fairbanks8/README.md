# RecoveryFloor · gain0 chỉ trong ước lượng người rời phòng

A là CleanDriftRecoveryFloor gốc. B chỉ thay gain thích ứng đã chặn biên bằng gain0 trong ước lượng tải nhiệt của bộ nhận diện người rời phòng. Điều khiển HVAC giữ gain thích ứng. Hai arm dùng chung bộ ghi action và bộ đếm số lần chạy qua phép gán. Mã băm trong manifest tính trên policy trước khi thêm đo đạc.

Fairbanks 8 được chọn đích danh theo yêu cầu mở rộng lên bốn job PC, để đo trên một tòa khác cùng vùng Fairbanks. Cả hai arm chạy đủ 8.640 bước, seed 42, simulator 1fb75606. Hai chiều dùng cùng config và timestamp. Điểm càng thấp càng tốt.

Score A 0,020116431 → B 0,020152984, tăng 0,1817%. Gas, carbon và phạt tiện nghi tăng, điện giảm nhẹ. Số người rời được bộ suy luận ghi nhận giảm 445 → 281, khác action lần đầu ở bước 962. Cả hai đi qua phép gán 8.638 lần. Các con số ghi nhận rời phòng là đầu ra của bộ suy luận, chưa đánh giá độ chính xác với occupancy từng phòng.

[Bảng đối chứng](comparison.json) · [Cấu hình](manifest.json). Dùng run.py A, run.py B rồi compare.py bằng Python local. Reward, action và audit riêng ở A/ và B/ trên PC.
