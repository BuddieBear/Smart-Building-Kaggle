# Benchmark giới hạn 2 và 3 job

Chạy từ workspace bằng py outputs/ML-Competition/experiments/compare_three_jobs.py.

Tái sử dụng command của compare_two_jobs.py, evaluator chính thức và cấu hình scenario. AI sửa phần điều phối, số bước, kiểm chứng và ghi nhận. Controller nguyên bản. Manifest ghi commit 1fb75606d12e016463fbc63de704967c5b2bf9d5, Python 3.12.16 và package môi trường simulator cũ. OMP, OpenBLAS, MKL, NumExpr đều giới hạn 1 thread. Mỗi job seed Python/NumPy và PYTHONHASHSEED bằng 42.

A building_train_1/fairbanks_1; B building_train_2/phoenix_6; C building_train_4/denver_2. C được chọn từ configs/benchmark_hvac.json. Mỗi job 1.440 bước.

Giới hạn 2 khởi chạy A và B rồi C lúc 111,99 giây sau khi A xong ở 111,74 giây. Độ trễ tối đa do polling khoảng 0,25 giây. Giới hạn 3 khởi chạy cả ba trong khoảng 0,032 giây. Cả sáu job exit code 0, có total_steps 1440 và đủ dòng reward_components.csv. Total reward và mọi dòng reward_components.csv, timeseries.csv trùng chính xác giữa hai chế độ.

Score đoạn đo là -total_reward/1440. Thời gian end-to-end gồm import, khởi tạo, mô phỏng, biểu đồ và xuất file. CPU là toàn máy được lấy mẫu mỗi khoảng 0,25 giây, gồm tải nền. RAM job là tổng RSS các tiến trình evaluator, có thể đếm trùng trang chia sẻ. RAM hệ thống là psutil.virtual_memory().used. Giới hạn một lượt đo mỗi chế độ, thứ tự cố định giới hạn 2 trước giới hạn 3, có thể chịu tác động cache/tải nền.

Kết quả trong comparison.csv, comparison.json, từng thư mục limit-2 và limit-3 chứa log/output riêng. Giới hạn 3 tiết kiệm 45,38 giây (17,64%) cho lô 3 job này. Không suy rộng mức cải thiện sang các controller hoặc độ dài chưa đo.
