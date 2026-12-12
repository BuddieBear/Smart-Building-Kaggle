# E-005 · Thermal-aware GNN V1

## Câu hỏi và phép so sánh

Đối chứng là kiến trúc GraphNets V1 gốc được huấn luyện lại từ đầu. Variant khởi tạo cùng trọng số, 64 chiều và hai vòng truyền tin. Ở mỗi vòng, phòng có hàng xóm lấy trung bình trạng thái ẩn của các phòng chung tường. Thông tin đưa vào bộ cập nhật là trung bình của hai nguồn: trạng thái AHU và thông điệp hàng xóm. Phòng không có hàng xóm vẫn chỉ đọc AHU. Mọi cạnh phòng–phòng có cùng trọng số trước khi chia cho số hàng xóm. Phép thử đo tác động toàn bộ cách kết hợp này, kể cả việc giảm trọng số tương đối của AHU. Không thêm tham số. Giữ nguyên đầu ra, hàm thưởng, Teacher PPO và controller nền.

## Kiểm chứng mặt bằng

Dùng hai mảng metadata công khai. Trên zone_map, mở cửa được đánh dấu thành biên để tách phòng; dùng đúng hàm gán nhãn liên thông bốn hướng của simulator. Trên floor_plan, cửa mở là ô sàn. Một cạnh đòi hỏi hai phòng khác nhau ở hai phía đối diện của cùng một ô tường thật, theo hàng hoặc cột. Loại góc chéo, cửa chỉ có ranh giới ảo và khoảng không giữa các tầng. Mặt bằng ở đây dùng vách dày một ô. Không ước tính hệ số truyền nhiệt. Đổi ID phòng sang chỉ số GNN theo đúng thứ tự VAV của BuildingIndex. Dừng khi không khớp tập ID. Mỗi thư mục geometry lưu PNG và edges.json gồm thứ tự node và các ô tường làm chứng cho từng cạnh.

## Dữ liệu và ngân sách

Teacher gốc phát lệnh trên Atlanta 2 (tòa 1) và Phoenix 8 (tòa 4), mỗi ca 864 bước. Hai mô hình dùng chung file ghi đặc trưng và đầu ra trung bình của teacher. Seed 42, 1.000 lần cập nhật Adam, batch 32, cosine learning rate từ 0,001 đến 0,00005; cùng thứ tự batch, cùng loss MSE cho zone, AHU và plant. Đây là đối chứng huấn luyện lại với ngân sách local. Hai tòa đánh giá giữ riêng khỏi tập huấn luyện của hai học sinh trong phép thử này. Chưa xác nhận chúng mới đối với Teacher PPO công khai. Cặp đánh giá đã chọn trước khi chạy: Fairbanks 8 (tòa 8) và Singapore 6 (tòa 7). Smoke 288 bước cho cả hai mô hình trên cả hai scenario trước khi chạy 8.640 bước. CPU, không dùng thông số vật liệu hay dữ liệu tương lai tại inference.

## Tái lập

Từ ML-Competition, dùng Python của starter kit commit 1fb75606d12e016463fbc63de704967c5b2bf9d5 với PyTorch 2.5.1 CPU. Thư mục kết quả mới phải chưa tồn tại.

    python experiments/h008/run.py <starter-kit> results/E-005-repeat

Script lưu loss, hash dữ liệu và checkpoint trong train, dữ liệu teacher trong record, reward từng bước, nhiệt độ, occupancy và lệnh AHU trong smoke và full. Các file log cấp ngoài giữ stdout và stderr từng job. Tham chiếu [mã GNN và giấy phép](../../src/gnn_v1/THIRD_PARTY.md). Tái sử dụng GNN, feature, policy, teacher, controller nền và evaluator. AI hỗ trợ bộ trích cạnh, sửa bước truyền tin, thiết kế và chạy phép so sánh, tổng hợp bằng chứng.

## Mở dữ liệu

| Vai trò | Tòa / thời tiết | Đồ thị | Cặp phòng và tọa độ tường |
| --- | --- | --- | --- |
| Train | 1 / Atlanta | [39 phòng](geometry/map/building_train_1/atlanta_2/graph.png) | [74 cạnh](geometry/map/building_train_1/atlanta_2/edges.json) |
| Train | 4 / Phoenix | [54 phòng](geometry/map/building_train_4/phoenix_8/graph.png) | [105 cạnh](geometry/map/building_train_4/phoenix_8/edges.json) |
| Test | 8 / Fairbanks | [30 phòng](geometry/map/building_train_8/fairbanks_8/graph.png) | [58 cạnh](geometry/map/building_train_8/fairbanks_8/edges.json) |
| Test | 7 / Singapore | [36 phòng](geometry/map/building_train_7/singapore_6/graph.png) | [78 cạnh](geometry/map/building_train_7/singapore_6/edges.json) |

[Diff kiến trúc](thermal.diff) · [Hàm trích cạnh](../../experiments/h008/walls.py) · [Script tái lập](../../experiments/h008/run.py) · [Phiên bản và SHA](versions.json) · [Kiểm tra phép gộp](../../experiments/h008/check.py).

| Mô hình | Checkpoint | Dữ liệu và loss từng lần cập nhật | CSV gốc theo scenario |
| --- | --- | --- | --- |
| GNN V1 huấn luyện lại | [weights.pt](train/base/paired/weights.pt) | [training.json](train/base/paired/training.json) | [Fairbanks](full/base/building_train_8/fairbanks_8/base/) · [Singapore](full/base/building_train_7/singapore_6/base/) |
| Thermal-aware | [weights.pt](train/thermal/paired/weights.pt) | [training.json](train/thermal/paired/training.json) | [Fairbanks](full/thermal/building_train_8/fairbanks_8/thermal/) · [Singapore](full/thermal/building_train_7/singapore_6/thermal/) |

## Kết quả

Cả bốn lượt 8.640 bước đều có 288 hàng reward component đầu trùng từng giá trị với smoke tương ứng. Kiểm tra SHA xác nhận hai mô hình dùng cùng dữ liệu teacher; cả hai có 75.146 tham số, khởi tạo giống nhau. Khi bỏ mọi cạnh phòng–phòng, đầu ra khởi tạo trùng hoàn toàn.

[Score và ba thành phần phạt từng cặp](comparison.csv). Tại Fairbanks, score tăng từ 0,024577 lên 0,024927. Tại Singapore, score tăng từ 0,009746 lên 0,010263. Trung bình đều hai scenario, chi phí năng lượng và carbon giảm nhẹ nhưng phạt tiện nghi tăng nhiều hơn. Giữ baseline trong phép so sánh này. Hai kịch bản và một seed chưa đủ tách ảnh hưởng của địa hình, khí hậu hay cách gộp thông điệp. Mọi suy đoán về cơ chế vật lý còn cần log đối chiếu ở cấp phòng.

Để kiểm tra lại từ raw log, chạy compare.py với thư mục kết quả. check.py nhận cùng đối số để kiểm tra loại cửa mở, ánh xạ thứ tự node và trường hợp GNN không có cạnh mới.
