# E-018 · Sàng lọc ưu tiên sai lệch sâu

A nmindui gốc, policy hash và simulator/config được xác minh bởi run_h018.py. B chỉ đổi hai biểu thức chi phí tiện nghi trong _dispatch theo kế hoạch vòng rà log 6/12. Phần bổ sung max(miss-5,0)^2/5 tính trên từng phòng ở cả phương án tắt và lưới phương án bật. Nguồn X-15 và H-018 cũ đã ghi trong hồ sơ rà log; công thức do nhóm đề xuất, AI triển khai.

Bảy ca B đủ 1.440 bước, dùng lại bảy A, seed 42, simulator 1fb7560, một native thread/job. Chọn PC tối đa 4 job cho lượt này. Thời gian 319,18 giây. Reward từng bước trùng A cả bảy ca. Timeseries và ahu_log cũng trùng từng byte. Score trung bình A và B cùng 0,014327436035875421. Gas, điện, carbon, phạt tiện nghi đều trùng.

Có phần phạt bổ sung ở 15 lượt AHU-bước Fairbanks 1, 382 Fairbanks 2, 44 Fairbanks 8 và 37 Denver 8. Ba ca còn lại bằng 0. affected_dispatches đếm lần có phần phạt bổ sung trong phương án bất kỳ, chưa đồng nghĩa phương án được chọn thay đổi. dispatch.json lưu đầy đủ miss và phần phạt từng phương án tại những lượt này. Chưa lưu chỉ số phương án chọn và toàn bộ action, nên bằng chứng hành vi dựa trên AHU/state/reward đã ghi.

Không đạt mục tiêu giảm score ít nhất 1%. Đề xuất tạm gác vì chưa thấy tác động ở đầu ra quan sát. Hiện tượng Fairbanks 1 ngày 9/1 nằm ngoài cửa sổ này. Chờ người dùng quyết định trước khi mở rộng. Không suy kết quả toàn cuộc thi.

[So sánh đầy đủ](comparison.csv) · [Manifest và A dùng lại](manifest.json) · [Kết quả tổng](summary.json)
