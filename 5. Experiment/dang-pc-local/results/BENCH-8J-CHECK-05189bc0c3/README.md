# Kiểm chứng mức song song trên i3-10100

Script check_eight_jobs.py tái dùng compare_eight_jobs.py. Thay đổi của AI chỉ ở tham số thứ tự/mức song song, mã băm kiểm chứng với manifest cũ và đối chiếu từng output với BENCH-8J-f97dd41d0f. Mô hình, controller và simulator được tái sử dụng nguyên bản.

Lệnh từ workspace:

    py outputs/ML-Competition/experiments/check_eight_jobs.py --limits 3 4
    py outputs/ML-Competition/experiments/check_eight_jobs.py --limits 4 5

Lệnh thứ hai chỉ chạy sau khi kết quả lệnh đầu được kiểm tra đạt điều kiện người dùng duyệt. Tiêu chí quyết định công bố trước đo là 4 thắng cả hai cặp và mức tiết kiệm trung bình vượt dao động giữa hai lần của từng mức. Đây là tiêu chí thực dụng, không phải kiểm định thống kê. Cặp 3 → 4 ở thư mục BENCH-8J-CHECK-00e5e25a39. Cặp 4 → 5 ở thư mục này. Cặp gốc ở BENCH-8J-f97dd41d0f.

Cùng 8 job, thứ tự A–H, seed 42, pid_water, 1.440 bước/job, 1 native thread/job. Manifest mỗi cặp chứa code/config hashes và đối chiếu với manifest gốc. Mỗi lượt 8/8 thành công, total_steps và dòng reward đều 1440. Tổng reward, score, reward_components.csv và timeseries.csv của mỗi job đều trùng chính xác với lượt cũ.

Thời gian end-to-end có import, khởi tạo, mô phỏng, vẽ và xuất file. CPU toàn hệ thống lấy mẫu khoảng 0,25 giây. RAM toàn máy là psutil.virtual_memory().used, gồm ứng dụng nền. Thời gian từng job và độ lệch bắt đầu được ghi trong comparison.csv, lệnh gốc và log trong thư mục riêng theo mode/job.

Trung bình cặp cũ và cặp đảo thứ tự, giới hạn 3 mất 421,1972 giây, 4 mất 377,5757 giây. Mức 4 nhanh hơn 43,6215 giây, 10,36%. Chênh cùng mức giữa hai lần là 6,9078 giây cho 3 và 22,0502 giây cho 4.

Cặp mới 4 → 5 cho 370,7178 và 352,8826 giây, chênh 17,8352 giây (4,81%). Mức 5 mới đo một lần, lợi thế sơ bộ và nhỏ hơn dao động đã thấy ở mức 4. Đề xuất mặc định 4; chỉ cân nhắc 5 theo nhu cầu và thêm chứng cứ khi được duyệt.

all_pairs.csv tổng hợp cả ba cặp. comparison.csv ghi từng job cặp 4 → 5; overview.csv ghi CPU/RAM. Có đủ log/output của từng lượt để đối chiếu. Hai cặp được duyệt đã hoàn tất.
