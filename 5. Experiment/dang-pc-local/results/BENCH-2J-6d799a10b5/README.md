# Benchmark hai job CPU

Lệnh tái lập từ workspace là py outputs/ML-Competition/experiments/compare_two_jobs.py. Script gọi evaluator CLI chính thức pid_water, 288 bước, seed 42. Mỗi job có log riêng. Thời gian end-to-end gồm import, khởi tạo, mô phỏng, vẽ và xuất artifact. Độ phân giải polling hoàn tất 0,25 giây.

Chạy parallel trước, sequential sau, giữ nguyên cả hai scenario và controller. Python 3.12.16 được khôi phục vì interpreter 3.12.14 gốc đã bị xóa theo cập nhật ứng dụng; tái dùng package .venv của starter kit. Giới hạn OMP/OpenBLAS/MKL/NumExpr một thread mỗi job, theo benchmark_hvac.py có sẵn. Manifest ghi command và commit.

Score cửa sổ là -total_reward/288. Đây là score đoạn 288 bước, không quy đổi thành kết quả 30 ngày. Bốn job exit code 0, có đúng 288 dòng reward_components.csv. Giữa hai chế độ, total_reward và mọi dòng thành phần reward khớp chính xác.

CPU lấy mẫu 0,25 giây, là toàn hệ thống gồm ứng dụng nền. RAM job là tổng RSS hai tiến trình được lấy mẫu; có thể đếm trùng trang chia sẻ. RAM hệ thống lấy từ psutil.virtual_memory().used. Giới hạn một cặp đo mỗi chế độ, thứ tự cố định, chưa tách tác động cache và tải nền.

Tái dùng toàn bộ controller/evaluator có sẵn. AI chỉ viết script điều phối, ghi số đo, xác minh và báo cáo.
