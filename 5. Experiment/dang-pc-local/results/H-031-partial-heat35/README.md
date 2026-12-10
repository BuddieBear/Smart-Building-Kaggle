# H-031 · Giảm sưởi khi đã nhận diện một phần số người rời phòng

Sau 13:00, SuperV3 đôi khi đã gán ít nhất một lượt rời phòng nhưng chưa đạt ngưỡng để xác nhận phòng trống. B cho phép mục tiêu sưởi xuống 0,35 K dưới ngưỡng tiện nghi ở các phòng này. Đây là tham số nhóm chọn. B đọc lịch, departures, fused_leaves, released, trạng thái nhận diện và ngưỡng sức chứa do A ước tính trong get_action. Điều kiện cần gồm chế độ tiện nghi, đang điều khiển và đang trong giai đoạn người rời tòa. Không dùng số người thật theo phòng.

Nguồn là [log van sưởi X-18](../afternoon-departure-crosscase/oracle-valve-30min.csv), một bộ chẩn đoán đời trước. Ba ca Fairbanks có 276/729, 498/1672 và 265/592 lượt duy trì van mở + AHU chạy 30 phút sau khi phòng hết người. Phần có thể tiết kiệm chưa biết. Cơ chế PartialDeparture ở Dang-PC/Dung-PC chỉ áp dụng khi tổng lượt được ghi nhận đạt ngưỡng sức chứa. H-031 dùng tín hiệu hiện có dưới ngưỡng và chỉ nới phía sưởi. Nó cũng khác H-030 xác nhận thêm lượt rời bằng hai mẫu. Code và tham số H-031 được nhóm thử với hỗ trợ AI.

Nguồn A là các cell 2–4 (đếm từ 0) trong source.ipynb tại superv3-minneapolis2 của repo. Hàm V2CD_SuperV3._targets thêm đúng một nhánh sau quyết định của A, kèm bộ đếm số bước-phòng mục tiêu bị đổi. [Runner, đoạn đổi và điều kiện chính xác](run.py). Cả A/B dùng cùng Python, simulator, seed, 1 native thread mỗi job và cùng 8.640 bước. [Manifest cố định trước khi chạy](manifest.json). Log hành động và reward đầy đủ lưu tại máy chạy.

Danh sách gốc gồm tám ca phủ sáu vùng. Người dùng yêu cầu dừng sau bốn job đầu để duyệt lại. Dấu pause-after-first-four chặn các worker còn lại trước khi khởi tạo simulator. Lệnh `python compare.py --first-four` kiểm tra từng cặp và xuất bảng hai ca. So cặp bằng timestamp, occupancy, thời tiết, số bước và tái tính score từ reward; tính chi tiết từ ba thành phần từng bước. Ngưỡng toàn lô là giảm ít nhất 0,3% theo tỷ lệ trung bình score gốc và không vùng nào tăng. Hai ca đầu chỉ thuộc Fairbanks.


## Quyết định của nhóm

Đã bỏ H-031 sau khi B tăng score 3,402% tại Fairbanks 1 và 6,246% tại Fairbanks 2. Trung bình tăng 3,953%, phần lớn do phạt tiện nghi. Dừng sáu ca còn lại. [Bảng đối chứng](first-four/scores.csv).
