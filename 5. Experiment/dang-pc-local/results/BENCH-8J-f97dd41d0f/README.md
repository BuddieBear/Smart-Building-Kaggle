# Benchmark lô 8 job, giới hạn 4 rồi 3

Lệnh từ workspace là py outputs/ML-Competition/experiments/compare_eight_jobs.py.

Hàng đợi cố định cho cả hai lượt:

- A building_train_1/fairbanks_1
- B building_train_2/phoenix_6
- C building_train_4/denver_2
- D building_train_8/singapore_7
- E building_train_1/atlanta_2
- F building_train_2/fairbanks_2
- G building_train_5/phoenix_1
- H building_train_7/denver_5

A–D từ cấu hình benchmark_hvac.json; E–H dùng config.gin hiện có trong training_scenarios của simulator. Tất cả dùng pid_water nguyên bản, seed 42, 1.440 bước, native thread OMP/OpenBLAS/MKL/NumExpr bằng 1.

Giữ simulator commit 1fb75606d12e016463fbc63de704967c5b2bf9d5, Python 3.12.16 và package môi trường BENCH-3J. Manifest ghi hàng đợi, môi trường, host, RAM, commit và SHA256 các file được Git theo dõi. Hash được kiểm tra trước mỗi lượt và sau cả hai lượt. Mỗi job có log và output riêng, job tiếp theo khởi chạy sau khi phát hiện một tiến trình kết thúc. Polling khoảng 0,25 giây.

Thời gian từng job và toàn lô gồm import, khởi tạo, mô phỏng, biểu đồ và xuất file. CPU toàn máy được lấy mẫu khoảng 0,25 giây; có tải ứng dụng nền. RAM toàn máy là psutil.virtual_memory().used, RAM job là tổng RSS, có thể đếm trùng trang chia sẻ.

Hai lượt đều 8/8 exit code 0, mỗi summary total_steps 1440 và reward_components.csv có 1440 dòng. Score đoạn đo -total_reward/1440, tổng reward và toàn bộ reward_components.csv cùng timeseries.csv của chính job đó trùng chính xác giữa hai lượt.

Giới hạn 4 mất 388,6008 giây; giới hạn 3 mất 424,6511 giây. Tiết kiệm 36,0503 giây, 8,49%. Mỗi mức một lượt, thứ tự cố định, chưa định lượng biến thiên do cache hoặc tải nền. Đề xuất đo đảo thứ tự trước khi tăng lên 5. Hai lượt được duyệt đã hoàn tất.

Tái sử dụng evaluator, controller và script compare_three_jobs.py. AI bổ sung hàng đợi 8 job, mức song song, mã băm và CSV tổng hợp. Kết quả và log được bảo toàn trong thư mục riêng.
