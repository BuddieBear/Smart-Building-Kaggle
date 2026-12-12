# Rà 30 log A và 20 cặp H-021 đủ kỳ

Đọc 30 log baseline A và 20 cặp thuộc danh sách H-021 đã điều chỉnh, mỗi log 8.640 bước. Xác minh audit số bước, seed và policy, cùng simulator B, và config/timestamp/occupancy cho từng cặp. Reward và VAV lấy cùng timestamp kết thúc bước. Giờ đầu tính trong 60 phút từ reward có người đầu tiên mỗi ngày, theo giờ log, khác khái niệm giờ lịch mà H-021 dùng. Đổi reward về đơn vị tổng phạt có trọng số bằng 0,6 × phạt tiện nghi + 0,2 × năng lượng + 0,2 × carbon. Delta là B trừ A. Chia tổng phạt cho số bước khi tính score.

## I-032 · Lợi ích tập trung sau giờ đầu

Trên 30 A, năng lượng + carbon chiếm 99,46% tổng phạt có trọng số. Fairbanks 1 là ca đóng phạt năng lượng/carbon cao nhất. Trên 20 cặp, phần sau giờ đầu khi có người cải thiện ở 15 ca, trùng ở 5, giảm 5,96995 đơn vị phạt. Phần tòa trống tăng 1,17004, giờ đầu có người tăng 0,24032, bù mất 23,62% khoản cải thiện sau giờ đầu. Tổng giảm 4,55960. Các số chỉ là phân rã kết quả thực nghiệm. Không thể lấy việc bỏ chi phí của một nhóm bước làm dự đoán trực tiếp cho bản B mới vì trạng thái truyền qua các bước. Phoenix 5 là đối chứng reward/score trùng A.

## I-033 · Có phạt tăng trước khi B giảm biên trong bước đó

Fairbanks 1 ngày 10/1 06:00, phạt tiện nghi có trọng số tăng 0,015822 và tổng phạt bước tăng 0,010974 dù H-021 không giảm biên ở bước này. Atlanta 1 ngày 13/2 06:05 có mẫu tương tự. Có 10/20 ca tăng phạt tiện nghi trong giờ đầu. Mức thấp nhất toàn tòa ở Fairbanks 1 còn cao hơn A tại ví dụ 06:00, nên min nhiệt độ toàn tòa không thay cho nhiệt độ phòng có người. Giờ đầu là nhóm cần kiểm tra lịch sử sưởi ngày trước và giờ vào thực tế, chưa đủ để quy cho một cơ chế cụ thể.

## I-034 · Khi B đang giảm biên, có phòng rơi dưới đáy dải

Fairbanks 8 có 706 bước tăng phạt tiện nghi, 685 bước trùng lần B đổi biên, và 553 bước có ít nhất một phòng từ >=294 K ở A xuống <294 K ở B. Atlanta 8 có 346/336/260 bước theo cùng ba phép đếm. Hai số sau là hai bộ lọc độc lập trên các bước tăng phạt. Phoenix 5 có 0 bước tăng phạt. Từng cột zone được so theo cùng vị trí trong cùng scenario và qua hai arm, không gán ID phòng từ hậu tố cột. Chỉ có occupancy toàn tòa và nhiệt trạng thái sau bước, nên chưa biết phòng vượt ngưỡng có người hay controller dự báo được việc đó trước action.

Hướng ưu tiên là kiểm tra khả năng nhận ra phòng sắp lạnh bằng estimate trước action, sau đó mới quyết định có đáng thử bảo vệ biên theo phòng hay không. I-029 đã chỉ ra đánh đổi tiện nghi; H-018 từng thêm phạt sai lệch sâu nhưng không đổi đầu ra quan sát, nên bằng chứng mới tập trung vào các lần đi qua giới hạn dưới sát 294 K. Các ghi nhận giờ đầu là đầu mối riêng, không dùng để chứng minh bảo vệ biên trong một bước sẽ sửa được hiệu ứng sang hôm sau.

[Phạt A trên 30 ca](baseline-weighted.csv) · [Phân rã 20 cặp](paired-attribution.csv) · [Timestamp phạt tăng mạnh](comfort-peaks.csv) · [Tổng hợp](summary.json) · [Script chỉ đọc](../../experiments/review_h021_full_logs.py)
