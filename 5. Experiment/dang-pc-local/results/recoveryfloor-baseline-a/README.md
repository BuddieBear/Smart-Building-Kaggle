# RecoveryFloor · kiểm định biên sưởi cho phòng lạnh sâu

Hai ca được chọn trước khi chạy là building_train_1/fairbanks_1 và building_train_8/minneapolis_1, mỗi ca hai job A/B, 8.640 bước. Cùng seed 42 và simulator 1fb75606d12e016463fbc63de704967c5b2bf9d5.

A lấy code controller từ cd-recoveryfloor.ipynb, hash 8c499c93da3dd3bb9a79f1cdde231a008ccff72f1ad25ed31bd5007196da439a. B chỉ bỏ giảm 50% biên sưởi với các phòng có nhiệt độ ước tính thấp hơn sàn tiện nghi trên 2 K. Dùng estimate sẵn có tại inference.

Minneapolis 1 chưa chạy vì thiếu thư mục scenario đúng phiên bản trong starter kit local. Kết quả cũ của các controller khác không dùng làm đối chứng. Trace từng bước lưu local cạnh kết quả của từng arm; dùng run.py để tái lập và compare.py để xác minh.
Fairbanks 1 A/B đủ kỳ. Cả hai có score 0,04135246480632304, reward từng bước khớp trong 1e-10. Nhánh B đếm 52 lượt phòng-bước đủ điều kiện.
