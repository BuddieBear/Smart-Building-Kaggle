
## H-027 | Hoãn làm mát sớm khi cùng AHU có phòng cần sưởi

CleanDrift A dùng lại 1.440 bước đầu từ lô đã xác minh. B chỉ nới ngưỡng trên cho phòng đang vượt mục tiêu trên cùng AHU với phòng dưới mục tiêu sưởi, khi tòa trống, trước lịch tiện nghi hơn một giờ và ngoài trời dưới 0°C. Seed 42, simulator 1fb75606, 7 ca đích danh, 1.440 bước mỗi ca, 7 B mới. Đối chiếu khớp config, timestamp và tổng người. 421 giây, 7/7 thành công.

Score trung bình 0,0157820076 → 0,0157827365, xấu hơn khoảng 0,00462%. Fairbanks 2 kích hoạt 54 bước, score gần như giữ nguyên, gas tăng 0,00056 USD. Denver 8 kích hoạt 17 bước, score xấu hơn 0,0822%, gas tăng 0,14208 USD và phạt tiện nghi chuẩn hóa tăng 0,0000314. Fairbanks 1/8 và Phoenix 4/5/6 trùng action và reward. Không đạt tiêu chí sàng lọc. File comparison.csv lưu score, tiện nghi, điện, gas, carbon từng ca. Dùng run.py và compare.py để tái lập.
