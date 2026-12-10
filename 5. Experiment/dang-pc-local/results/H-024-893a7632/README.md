# H-024 · Hot Storage340 trên nmindui

Nguồn là notebook local smart-buildings-hot-storage340-nov14.ipynb, SHA-256 40f5c84427becb78e9fa4cd0784c6c3c08788373ec8b51dc65770f9646b458bf. Cell 2 (đếm từ 0) chứa WideHotStorageReservePolicy, HotStorageReservePolicy._water_target và StorageDispatchPolicy.DISPATCH_RELEASE_COMMAND_K. Tài liệu nguồn của repo ghi revision Kaggle 369451896. Bản tải local được nhận diện bằng hash. [Notebook Kaggle](https://www.kaggle.com/code/penguin069/smart-buildings-hot-storage340-nov14?scriptVersionId=369451896)

Nguồn áp dụng khi có số đo và dispatch_reheat_w > 10 W. B dùng ngưỡng của nguồn và trạng thái đun ban đầu, nhưng chỉ can thiệp khi nmindui đặt boost 350 K và tính áp suất bơm sưởi > 0. B giải mã số đo bằng hàm nmindui với giá trị thiếu NaN, dùng lệnh gốc khi ngoài phạm vi hoặc thiếu số đo hợp lệ, và giữ trạng thái đun qua các bước đó. AI ghép cơ chế vào đúng đầu ra setpoint nước. B không mang theo lớp dispatch, các hành động HVAC và bookkeeping của nguồn.

Test trước khi chạy kiểm cả hai nhánh tại 340 K, chuyển sang xả tại 350 K, đun lại dưới 340 K và fallback. charge_steps và release_steps đếm số bước phát lệnh 350 K và 310 K trong phạm vi cơ chế. Các số này mô tả lệnh, không đo trực tiếp thời gian boiler thực sự đốt gas.

Tái lập từ workspace bằng Python đã dùng cho lượt quét trước và script experiments/run_hot_storage340.py. Mỗi ca có command.json, audit.json, startup.csv và reward_components.csv. A kiểm theo manifest 1.440 bước cũ. Gas và điện là tổng chi phí thô; carbon và tiện nghi là tổng thành phần chuẩn hóa. Tiện nghi chỉ tính bước có người theo reward.

Kết quả bảy ca đủ 1.440 bước. Score trung bình A 0,01491581068, B 0,01507325445, xấu hơn 1,05555%. Tiện nghi có người tăng tối đa 1,52809, vượt ngưỡng 0,001. Đề xuất loại cấu hình thử này. Thời gian 370,34 giây. [Bảng gas, điện, carbon, tiện nghi, score và số bước](comparison.csv).
