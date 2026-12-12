# Giả thuyết

## H-029 · Xác nhận lệch nhiệt trước khi tăng thời gian chạy sớm · Chờ duyệt

SuperV3 tăng hệ số chạy sớm theo một mẫu. Nhóm đề xuất chỉ tăng nếu cùng phòng lệch cùng phía trên 0,25 K ở cả hai mẫu cách nhau 5 phút. Kỳ vọng giảm chi phí trước mở cửa. [I-046, nguồn và tiêu chí](results/superv3-opening-grade-audit/README.md)

## H-028 · Chặn xác nhận phòng trống thiếu bằng chứng · Đã bỏ

CleanDrift có thể nới mục tiêu nhiệt khi chỉ suy ra được một phần người rời tòa. B chỉ chặn lượt xác nhận đó bằng observation có tại `get_action`, kỳ vọng giảm score. Trong bốn ca cực đoan, một ca giảm rõ, một ca giảm nhẹ và hai ca tăng nhẹ; nhóm quyết định dừng hướng này. [Đối chứng và code](results/X-18-observation-next-two/README.md).


## H-023 · Thoát boost sớm · Đã thử, đề xuất giữ A

Log chẩn đoán Fairbanks 1 cho thấy boost kéo dài sau khi áp suất giảm. Thử hạ về 332 K khi phòng đã ổn định sau giờ đầu để giảm chi phí, nhưng score xấu hơn ở cả hai ca. [E-023 và nguồn chẩn đoán](results/H-023-683266d9/README.md)

## H-021 · Giảm biên sưởi sau giờ đầu · Chờ quyết định

Đủ kỳ trên 20 ca theo danh sách điều chỉnh, score trung bình tốt hơn 0.342%; 15 ca tốt hơn, 5 trùng. Có 13 ca vượt ngưỡng tiện nghi cũ. Danh sách thay đổi theo yêu cầu sau một phần kết quả. [Chi tiết và nguồn](results/H-021-final20-revised/README.md).

## H-022 · Hạ nhiệt nước nóng active · Tạm hoãn

Nguồn HeatingEconomy cell 4, CoolerWater.HOT_WATER_ACTIVE=326 K, revision chưa xác minh. Lấy nguyên 326 K cho active, giữ boost 350 K của nmindui để tránh lặp thất bại H-012. Hiệu quả riêng chưa được nguồn chứng minh. [Kế hoạch](research.md#lô-từ-heatingeconomy--h-021-và-h-022)

## Đối chiếu nguồn gốc đã ghi

Các mục dưới bổ sung nguồn và phần nhóm tự sửa, bảo toàn mô tả và kết quả trước đây. Revision chưa xác minh được ghi tại hồ sơ nguồn. [Rà chi tiết](experiments/provenance-audit.md)

| H | Nguồn ban đầu và phần nhóm đề xuất |
|---|---|
| H-001 | Suy luận nhóm từ pid_water và E-001. Nhóm thử chặn lệnh nước nóng lúc tòa trống. |
| H-002 | I-002, E-002 pid_water trên Fairbanks 8/Singapore 7. Nhóm đề xuất đổi phép tổng hợp sai lệch zone. |
| H-003 | Suy luận nhóm trong hồ sơ H-003 về tốc độ phục hồi nhiệt. Chưa xác minh nguồn notebook hoặc ablation riêng. |
| H-004 | Nhóm mở rộng H-003 thành MLP trong hồ sơ H-004. Cấu hình là lựa chọn nhóm. |
| H-005 | S3 trong references.md, ablation học online của tác giả trên mô hình rút gọn. RLS và bộ chọn lệnh là thiết kế nhóm. |
| H-006 | Đọc pid_water._recirculation và config chuẩn hóa tại 1fb7560. Nhóm đề xuất sửa đơn vị. |
| H-007 | Notebook GNN của Panoras theo E-004; revision chưa xác minh trong lượt này. Nhóm tích hợp checkpoint/evaluator. |
| H-008 | H-007 và suy luận nhóm về phòng chung tường. Cạnh Zone–Zone do nhóm thêm, đối chứng riêng trong E-005. |
| H-009 | Log A Singapore 7 và X-19 trên sub04 của tác giả khác. Nhóm chọn 15 phút trong nmindui._targets. |
| H-010 | Log A và hệ số 1,9 trong nmindui._dispatch. Giá trị 2,5 do nhóm chọn, chưa xác minh nguồn public cho giá trị này. |
| H-011 | nmindui._sense/_targets và diagnostic H-010. Nhóm tắt áp dụng nới dải; diagnostic 30 zone-bước thuộc H-010. |
| H-012 | Suy luận nhóm từ gas A Fairbanks 8 và cell 2, _decide. 340 K do nhóm chọn. [Quy tắc và bằng chứng](experiments/provenance-audit.md#h-012) |
| H-013 | Lưới RECIRCULATIONS cell 2. Mức 0,60 là lựa chọn nhóm, chưa có nguồn public đã xác minh cho mức này. |
| H-014 | Kết quả H-012 và ngưỡng pressure > 9 trong _decide. Nhóm ghép quy tắc 340/350 K theo áp suất. |
| H-015 | Log A Fairbanks 2 về phạt đầu giờ. Nhóm chọn thêm 0,10 K trong _targets. |
| H-016 | H-015 và log A Fairbanks 2. Nhóm đổi dự phòng lộ trình sưởi từ 3 lên 6 bước. |
| H-017 | Log giờ bật 03:00 và trần 3 giờ của A. Nhóm chọn trần 3,5 giờ. |
| H-018 | X-15 về reward và log A Fairbanks 2. Nhóm đề xuất phần phạt dự báo vượt 5 K trong dispatch. |
| H-019 | PRESSURES trong cell 2 nmindui. Nhóm chọn thêm 1.300 Pa giữa 1.100 và 1.500. |
| H-020 | H-012/H-014 và yêu cầu thử offline RL. IQL cung cấp ý tưởng thuật toán; boost nhị phân và mô hình tuyến tính do nhóm thiết kế. [Chi tiết](experiments/provenance-audit.md#h-020) |

## H-020 · Offline RL chọn nhiệt độ boost · Đã thử, đề xuất tạm gác

Giảm boost cố định từ 350 xuống 340 K tốt hơn ở hai ca nhưng làm xấu tiện nghi ở Fairbanks 2. Một policy học từ reward trong log có thể chọn 340 hoặc 350 K theo trạng thái tòa và giảm score. Kiểm tra trên hai tòa giữ riêng, so với nmindui gốc. [Thiết kế](research.md#h-020--offline-rl-chọn-nhiệt-độ-boost)

## H-018 · Ưu tiên zone lệch sâu · Đã duyệt tạm gác

Thêm phạt phi tuyến cho sai lệch dự báo vượt 5 K nhằm ưu tiên phòng khó điều khiển. Bảy ca ngắn có reward và trạng thái trùng A dù phạt bổ sung xuất hiện ở bốn ca. Chưa kiểm tra đỉnh ngày 9/1. [Kết quả và nguồn](results/H-018-070122b5/README.md)
## H-019 · Thêm mức áp suất 1.300 Pa · Chờ duyệt

Lưới dispatch nhảy từ 1.100 lên 1.500 Pa. Thêm 1.300 Pa có thể giúp chọn mức gió phù hợp hơn khi cần sưởi mạnh, nếu phương án mới thực sự được dùng. [Kế hoạch](research.md#vòng-tiếp-theo--dispatch--chờ-duyệt-h-018-và-h-019)

## H-016 · Tăng tốc sưởi trước giờ mở cửa · Đã duyệt loại

Fairbanks 2 còn phòng lạnh lúc 06:00 và phát sinh phạt đầu giờ. Tăng thời gian dự phòng của lộ trình nâng nhiệt từ 15 lên 30 phút có thể giảm phạt. [Kế hoạch](research.md#vòng-tiếp-theo--h-016-và-h-017)

## H-017 · Nới giới hạn bắt đầu sưởi sớm · Đã duyệt tạm gác

Fairbanks 2 từng bật AHU lúc 03:00 cho lịch 06:00 nhưng vẫn còn phòng lạnh đầu giờ. Nới trần bật sớm từ 3 lên 3,5 giờ có thể hữu ích khi nhu cầu sưởi chạm giới hạn cũ. [Kế hoạch](research.md#vòng-tiếp-theo--h-016-và-h-017)

## H-014 · Hạ nhiệt ở cuối đợt boost · Đã duyệt tạm gác

Fairbanks 2 mất tiện nghi khi giảm nhiệt suốt đợt boost. Giữ 350 K lúc áp suất yêu cầu còn cao và chỉ hạ xuống 340 K lúc áp suất đã dịu có thể giảm gas mà vẫn giữ khả năng phục hồi nhiệt. [Kế hoạch](research.md#vòng-tiếp-theo--lô-h-014-và-h-015)

## H-015 · Tăng biên tiện nghi đầu giờ · Đã duyệt loại

Fairbanks 2 còn phạt tiện nghi trong giờ đầu có người với baseline gốc. Tăng riêng biên nhiệt phía lạnh thêm 0,10 K khi có người trong giờ đầu lịch tiện nghi có thể giảm phạt này. [Kế hoạch](research.md#vòng-tiếp-theo--lô-h-014-và-h-015)

## H-012 · Hạ mức tăng nhiệt nước nóng · Đã duyệt loại

Hạ nhiệt độ boost từ 350 xuống 340 K nhằm tiết kiệm gas mà vẫn giữ tiện nghi. Người dùng đã duyệt loại vì score trung bình ba ca xấu hơn và Fairbanks 2 vượt ngưỡng phạt tiện nghi. [Kết quả ba ca](results/nmindui-H012-8adc96fd6b/comparison-three.json)

## H-013 · Thêm mức khí hồi 60% · Đã thử, đề xuất tạm gác

Lưới dispatch nhảy từ 50% lên 70% khí hồi. Thêm đúng mức 60% có thể giúp chọn phương án ít tốn năng lượng hơn khi hai mức cũ quá xa nhau. [Phương án](research.md#vòng-3--nmindui--lô-4-job-chờ-duyệt)

## H-011 · Kiểm tra tác dụng của nhả zone · Đã thử, đề xuất giữ A

Nmindui nới dải tiện nghi khi suy ra một zone đã hết người. Tắt riêng việc nới dải trên Singapore 7 để đo phần đóng góp vào tiện nghi và score. Một lượt cùng ca đã ghi nhận cơ chế nhả zone hoạt động. [Bằng chứng và kế hoạch](research.md#vòng-3--nmindui--chờ-duyệt-h-011)

## H-009 · Làm mát sát giờ mở cửa · Đã duyệt bỏ

Singapore 7 đã dùng điện làm mát trước giờ tiện nghi. Giới hạn cửa sổ bật sớm còn 15 phút khi chỉ cần làm mát có thể giảm chi phí mà vẫn giữ tiện nghi đầu giờ. [Log A](results/nmindui-A-cb9bff4076/building_train_8-singapore_7/A/reward_components.csv)

## H-010 · Tăng trọng số điện trong dispatch · Đã duyệt bỏ

Nmindui dùng một trọng số điện cố định để chọn cách vận hành. Tăng trọng số từ 1,9 lên 2,5 có thể giảm chi phí điện của quạt và máy lạnh mà vẫn giữ tiện nghi. Kiểm tra cả Singapore dùng điện và Fairbanks dùng nhiều gas. [Log A](results/nmindui-A-cb9bff4076)

## H-008 · Phòng chung tường — đã thử, chưa ủng hộ

GNN gốc không trao đổi thông tin trực tiếp giữa hai phòng chung tường. Cho mỗi phòng đọc trạng thái trung bình của các phòng sát vách có thể giúp phối hợp sưởi và làm mát, từ đó giảm điểm phạt ở tòa nhà mới. [Thiết kế E-005](results/E-005/README.md)

## H-007 · Tái lập GNN — đã duyệt chạy local

Cần biết mô hình mạng đồ thị (GNN) công khai có chạy đúng trên máy nhóm hay không. Dùng nguyên mô hình và trọng số của tác giả để tái lập lệnh điều khiển trên một kịch bản. [Thiết kế](experiments/ho-so-nghien-cuu.md#H-007)

## H-005 · Học tốc độ đổi nhiệt từng phòng — chờ duyệt

Hai phòng cùng nhiệt độ có thể phản ứng khác nhau với cùng lệnh sưởi. Đề xuất học từ phản ứng của từng phòng để chọn mức gió và sưởi, với kỳ vọng giảm điểm phạt trên tòa nhà mới. [Thiết kế](experiments/ho-so-nghien-cuu.md#H-005)

## H-006 · Chọn lúc lấy gió ngoài — chờ duyệt

Bộ điều khiển đang so nhiệt độ ngoài trời và trong phòng ở hai thang đo khác nhau. Đưa chúng về cùng đơn vị có thể giúp tận dụng gió mát khi chi phí chạy quạt thấp hơn phần điện làm lạnh tiết kiệm được. [Thiết kế](experiments/ho-so-nghien-cuu.md#H-006)

## H-002 · Ưu tiên phòng lệch nhiệt — chờ duyệt

Một số phòng quá nóng hoặc quá lạnh dù nhiệt độ trung bình của cụm vẫn dễ chịu. Điều khiển theo nhóm phòng lệch nhiều nhất có thể giảm số lần lệch nặng và giảm điểm phạt chung. [Thiết kế](experiments/ho-so-nghien-cuu.md#H-002)

## H-003 · Chọn giờ bật sưởi — chờ duyệt

Bật sưởi theo giờ cố định có thể quá sớm ở tòa này và quá muộn ở tòa khác. Dùng tốc độ ấm lên đã đo để chọn giờ bật, với kỳ vọng phòng đủ ấm khi có người và tổng điểm phạt giảm. [Thiết kế](experiments/ho-so-nghien-cuu.md#H-003)

## H-004 · Dự báo nhiệt bằng mạng nơ-ron — xét sau mô hình tuyến tính

Nếu mô hình tuyến tính dự báo sai nhiệt độ đầu giờ, thử mạng nơ-ron nhỏ để quyết định khi nào bật sưởi. Kỳ vọng giảm điểm phạt trên tòa nhà mới so với cả mô hình tuyến tính và lịch bật cố định. [Thiết kế](experiments/ho-so-nghien-cuu.md#H-004)

## H-001 · Tắt hệ nước nóng lúc tòa trống — đã dừng

Hệ nước nóng đôi khi nhận lệnh bật lúc tòa trống. Nhóm đã thử chặn lệnh khi còn lâu mới có người, với kỳ vọng giảm chi phí mà vẫn giữ phòng đủ ấm đầu giờ. [Thiết kế](experiments/ho-so-nghien-cuu.md#H-001)






## H-025 · Xác nhận tòa trống sớm hơn · Tạm gác theo người dùng

Từ I-038, nhóm thử giảm thời gian xác nhận trống từ 60 xuống 30 phút trên nmindui gốc. Ba ca cực lạnh đủ kỳ đều tốt hơn A, trung bình 0,236%; tiện nghi Fairbanks 1 tăng. B riêng chưa tốt bằng H-021 riêng, chưa chạy kết hợp. [Nguồn và kết quả](results/H-025-empty30-d8af5309/README.md).

## H-026 · Giảm biên dự phòng làm mát · Đã loại

Đề xuất giảm nửa biên làm mát sau giờ đầu trùng hướng D1 trong heat-economy-a5d đã được người dùng thử, dù khác công thức. Nhóm loại H-026 để tránh thử lặp. Biến thể B chưa chạy. Hai notebook CleanDrift tác động nhận biết phòng trống, không cùng cơ chế trực tiếp. [Đối chiếu code](results/hot-notebook-audit-20261207/README.md).

## H-027 · Ưu tiên sưởi trước giờ mở cửa ở AHU có nhu cầu trái chiều · Đã thử, không đạt

Fairbanks 2 có phòng lạnh và nóng cùng AHU trước giờ mở cửa. Đề xuất giữ ngưỡng nóng của lúc trống tới một giờ trước lịch tiện nghi, chỉ ở AHU có cả hai nhu cầu và ngoài trời lạnh. Kỳ vọng giảm gió/gas, chưa đo hiệu quả. Sàng lọc 7 ca đích danh ×1.440 bước, so CleanDrift. [Bằng chứng](results/v2safe-full20-20261207-valid/preheat-zones-dispatch.csv).

## H-030 · Xác nhận lượt rời phòng sau 5 phút · Chờ duyệt

Sau 13:00, nếu cả tòa giảm một người mà SuperV3 chưa xác định phòng, B giữ ứng viên đến mẫu tiếp theo. Chỉ ghi nhận khi tải nhiệt phòng vẫn thấp và thiết bị ổn định. Kỳ vọng giảm điện/gas ở phòng đã trống, tránh nới mục tiêu nhầm phòng. [Nguồn và phép thử](experiments/H-030-delayed-departure/README.md).

## H-031 · Nới sưởi khi mới có một phần người rời phòng · Đã bỏ

Hai ca Fairbanks đủ kỳ đều xấu hơn do phạt tiện nghi. Nhóm dừng hướng này. [Hồ sơ](results/H-031-partial-heat35/README.md).
