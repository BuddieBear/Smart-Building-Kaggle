# Vòng rà log ngày 6/12/2026

Đọc 30 manifest/audit A đủ 8.640 bước. Kiểm policy hash, seed 42, scenario, config hash và số dòng. Reward và timeseries cùng timestamp kết thúc bước, ahu_log cùng thời điểm sau khi đổi định dạng chuỗi. Cột zone là thứ tự dict VAV, không phải số trong tên phòng. Chỉ dùng min/max toàn bộ phòng nên không cần gán tên phòng. Chưa có occupancy từng phòng hoặc estimate toàn kỳ. Hai script review_full_logs.py và review_deep_gaps.py chỉ đọc dữ liệu. Không chạy simulator.

## I-025 · Phạt đầu ngày

28/30 ca có ít nhất 50% tổng phạt tiện nghi trong 60 phút kể từ bước đầu tiên có người mỗi ngày. Đây là phép chia theo occupancy reward thực tế, không đồng nghĩa giờ lịch mở cửa. Bao gồm cả ca phạt rất nhỏ. Fairbanks 2 là ví dụ có ảnh hưởng đáng xét, 0,615945/0,621945 tương đương 99,04%, đỉnh 14/2 06:00. Phoenix 5 là 98,72%, đỉnh 2/8 06:05. Đối chứng Denver 8 chỉ 12,42%, Denver 5 chỉ 12,09%. Cần xem cơ chế sưởi/làm mát riêng trước khi chỉnh giờ bật. H-015/H-016 đã xấu hơn trên cửa sổ cũ nên không tái đề xuất tăng biên hoặc dự phòng chung.

## I-026 · Phòng lệch sâu và phạt có điều kiện

Fairbanks 1 có 15 bước mà tòa có người, ít nhất một phòng lệch khỏi dải 294–297 K quá 5 K. Phạt tiện nghi cộng ở các bước đó 2,729562, tương đương 26,51% tổng tiện nghi của ca. Ví dụ 9/1 06:10, min 286,920 K, gap 7,080 K, phạt 0,255101. Phoenix 3 có 28 bước tương tự nhưng phạt bằng 0; ví dụ 3/5 16:40. 28 ca còn lại không có bước đáp ứng bộ lọc. Đây là đồng thời giữa trạng thái sau bước và reward bước đó, chưa chứng minh phòng lệch sâu có người hoặc là nguyên nhân toàn bộ phạt. X-15 và H-018 liên quan trực tiếp tới hàm phạt dispatch tuyến tính hiện tại.

## H-018 · Đề xuất phạm vi mới để duyệt

A là nmindui gốc hash 43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b. B chỉ thay hàm tính mức thiếu tiện nghi trong _dispatch từ tổng miss thành tổng miss + max(miss-5,0)^2/5, áp dụng đối xứng cả phương án tắt và từng phương án bật. Ghi miss dự báo, phần phạt thêm, phương án được chọn và số bước có tác động. Tái dùng logic dispatch, hệ số do nhóm đề xuất trước đây. X-15 là đầu mối từ notebook Reward Anatomy and a CPU Harness đã ghi trong insights.md; chưa xác minh ablation public riêng cho cơ chế này. Bằng chứng mới là I-026, không phải điểm public.

Sàng lọc bảy B 1.440 bước trên Fairbanks 1/2/8, Denver 8/5, Phoenix 3/5; dùng A 1.440 bước theo manifest scan30. Seed, simulator, config, cách chấm giữ như A. PC tối đa 4, laptop tối đa 3 sau xác minh ssh smart-laptop và môi trường. Tổng bảy job, chưa chạy.

Giữ để thử thêm nếu score trung bình đều giảm >=1%, từng ca xấu <=1% và tổng phạt tiện nghi có người tăng <=0,001 mỗi ca, đồng thời cơ chế có tác động. Nếu không tác động hoặc tốt hơn dưới ngưỡng, ghi chưa đủ bằng chứng. Nếu trung bình xấu hoặc vượt bảo vệ, đề xuất loại. Điểm quyết định quan trọng là 15 bước sâu Fairbanks 1 nằm sau cửa sổ 5 ngày, nên bảy ca ngắn kiểm tra hoạt động và tác dụng phụ trước; vượt qua sàng lọc vẫn cần xin mở rộng tới ngày 9/1 để kiểm tra đúng hiện tượng. Kỳ vọng giảm lệch sâu là giả thuyết. Chờ duyệt H-018.

## Lựa chọn tiếp theo · H-021

Rà thêm 30 ca bằng review_warm_heating.py. Lọc sau 07:00, reward có người, mọi nhiệt độ trạng thái VAV trong dải 294–297 K và gas cost > 0. Ghép reward/timeseries cùng timestamp sau bước. Có 28/30 ca có bước đủ điều kiện; đây là đồng thời trong log, chưa chứng minh đun thừa. Fairbanks 1 có 1.707 bước, Fairbanks 2 2.117, Fairbanks 8 2.040. Phoenix 5 không có bước nào. Các ca nóng có thể dùng reheat; chưa có log van từng phòng để quy nguyên nhân. Chi phí energy/carbon trong các bước có thể gồm cả làm mát và quạt, nên không gọi đó là mức tiết kiệm khả dụng. [Bảng theo ca](warm-heating.csv).

Chọn H-021 từ danh sách tạm hoãn. Nmindui đặt biên sưởi cao hơn giới hạn tiện nghi 0,06–0,50 K. B chỉ giảm một nửa biên sưởi sau một giờ mở cửa khi now và engaged, chỉ tại phòng mà low > comfort_low. Ngưỡng tiện nghi gốc vẫn được dùng. Nguồn notebook HeatingEconomy local hash 4797aba4a65e7ec517f48eaffd260cc8a89025b1a0786fed87ad13cdc2647d71, cell 4, NarrowColdSide kế thừa NarrowAfterOpening._targets. Revision public chưa xác minh. Nguồn gộp thêm cơ chế khác trong HeatingEconomy; H-021 chỉ lấy nhánh cold_reduction=0.5, warm_reduction=0. Nguồn chưa có ablation riêng đã xác minh. AI đối chiếu code và phân tích log, chưa triển khai B.

Bảy ca đề xuất Fairbanks 1/2/7/8, Denver 8, Atlanta 8 và Phoenix 5, mỗi ca 1.440 bước. Sáu ca đầu có lần lượt 313/362/417/398/333/485 bước đủ bộ lọc ngay trong cửa sổ ngắn; Phoenix 5 bằng 0. Tái dùng A theo manifest scan30, seed 42, simulator 1fb7560, config và score gốc. PC tối đa 4, laptop tối đa 3 sau xác minh alias/môi trường. Ghi margin, low trước/sau, số zone-bước áp dụng và reward. Giữ để thử tiếp nếu score trung bình giảm >=1%, từng ca xấu <=1%, tổng tiện nghi có người tăng <=0,001 mỗi ca, cơ chế có tác động. Trung bình xấu hoặc vượt bảo vệ thì đề xuất loại. Hiệu ứng dưới ngưỡng hoặc không tác động thì tạm gác. Chưa có bằng chứng để dự đoán phần trăm cải thiện. Chờ duyệt H-021.
