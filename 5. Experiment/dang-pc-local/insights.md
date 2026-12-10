# Phát hiện

## I-046 · Một số phòng chỉ vượt ngưỡng đúng mẫu chấm đầu giờ

Trong hai ca Minneapolis của SuperV3, 5/11 buổi có phòng lệch trên 0,25 K lúc 06:15 chỉ vượt ngưỡng thoáng qua. Đây là nhiệt độ trạng thái. Cần đối chiếu nhiệt độ ước tính và lệnh thực tế để biết máy có chạy sớm hơn hôm sau. [Log từng buổi](results/superv3-opening-grade-audit/morning.csv)

## I-045 · Bộ chặn phòng trống chỉ hiệu quả rõ ở một ca

ObservationGuard dùng được tại inference giảm score rõ ở Phoenix 4, nhưng trên ba ca cực đoan khác chỉ đổi rất nhẹ, trong đó hai ca xấu hơn. Nó chưa thay thế được lợi ích của bản oracle dùng occupancy thật. Bước tiếp theo là phân tích điều kiện khiến Phoenix 4 khác các ca còn lại trước khi mở rộng. [Bốn ca và log](results/X-18-observation-next-two/README.md).

## I-023 · Giảm số bước boost chưa giúp giảm score

Qua hai ca Fairbanks, thoát boost sớm giảm số bước ở 350 K nhưng chi phí điện tăng và score xấu hơn. Nếu xét lại hướng này, cần kiểm tra thiết bị nào tiêu thụ thêm điện sau khi hạ nhiệt nước. [E-023](results/H-023-683266d9/README.md)

## I-008 · Phòng chung tường và tiện nghi

Thêm cạnh giữa các phòng chung tường làm điểm phạt trung bình tăng 2,53% trên hai tòa giữ riêng. Cả hai nơi đều tiết kiệm nhẹ chi phí năng lượng và carbon, nhưng mất tiện nghi nhiều hơn. Trước khi thử tiếp, nên xem phòng nào bị lệch nhiệt khi nhận thông tin từ hàng xóm. [Bằng chứng E-005](results/E-005/comparison.csv)

## I-007 · GNN đã chạy đủ kỳ trên máy nhóm

Log Fairbanks xác nhận GNN tham gia điều khiển suốt lượt chạy, và notebook tái lập được kết quả chạy ngắn. Nhóm đã kiểm tra được cách chạy trên máy mình. Bước tiếp theo là kiểm tra notebook trên Kaggle khi được duyệt. [Bằng chứng E-004](results/E-004/verification.json)

## I-002 · Nhiệt độ trung bình bỏ sót phòng lạnh

Trong hai cửa sổ đầu ngày của cùng một tòa, có phòng lạnh hơn ngưỡng tới 3,85°C dù nhiệt độ trung bình của cụm vẫn trong dải tiện nghi. Chỉ nhìn trung bình có thể bỏ sót nhu cầu sưởi. Khi xét H-002, cần đo cả tiện nghi lẫn chi phí phục vụ các phòng đó. [Bằng chứng E-002](experiments/ho-so-nghien-cuu.md#I-002)

## I-001 · Chi phí tăng trong lần thử tắt sưởi

Trong một ngày tòa trống ở Fairbanks, chặn lệnh chạy hệ nước nóng làm chi phí năng lượng tăng. Hai đỉnh lúc hệ bật lại cho thấy muốn đánh giá tiết kiệm phải tính cả giai đoạn sau khi tắt. Nhóm dừng H-001 ở lần thử này. [Bằng chứng E-001](experiments/ho-so-nghien-cuu.md#I-001)


## External Insights

Các kết quả dưới đây do tác giả bên ngoài công bố. Ưu tiên bằng chứng ảnh hưởng đến tính đúng của phép đo, sau đó cân nhắc đối chứng, độ lớn tác động và mức phù hợp với nhóm. Các tỷ lệ dùng những mốc so sánh khác nhau.

### X-00 · Đổi vòng thi làm đổi mốc điểm

Chilton giữ nguyên trọng số PPO: score public từ 0,01053 ở vòng 1 thành 0,01109 ở vòng 2. Ban tổ chức xác nhận đã sửa simulator và xóa bảng cũ. Ghi vòng thi trước khi chọn đối chứng. [Notebook v34](https://www.kaggle.com/code/alexchilton/yes-rl-can-run-a-building-residual-ppo)

### X-01 · Tracker có thể đổi kết quả

Ở Fairbanks 1, tracker cũ tạo thêm người giả khi ghi log, làm 207/600 reward khác lượt chạy trực tiếp. Với tracker đã sửa, người kiểm tra thấy cả 600 reward trùng khớp. Khi đối chiếu kết quả cũ, hãy kiểm tra phiên bản tracker trước. [PR và phép kiểm](https://github.com/smart-buildings-2026/starter-kit/pull/1)

### X-13 · Học tại tòa mới

Tắt học online khiến loss của Zonal tăng 2,68 lần trên 12 tòa mới cỡ đầy đủ. Với mô hình học nhiệt từng phòng, cần so bản cập nhật trong lúc chạy với bản khóa hệ số trên cùng tòa. [Zonal](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/759140)

### X-02 · Mặt bằng và học online

Shieh và Fu bỏ cả thông tin riêng từ mặt bằng lẫn cập nhật online: score tăng 42% trên tập giữ riêng của mô hình rút gọn. Giữ một trong hai đã lấy lại phần lớn lợi ích; khi xét H-005, nên đo riêng từng nguồn thông tin. [Ablation §6](https://arxiv.org/html/2611.33656v1#S6)

### X-03 · Tăng gió quá mạnh có thể làm score xấu đi

Trong vòng tinh chỉnh đầu, nhóm Doing Less Transfers nhân đôi độ nhạy cửa gió và thấy score xấu hơn 34%. Khi phòng lệch nhiệt, nên kiểm tra cả mức phản ứng của controller trước khi thêm cơ chế mới. [Phân tích của tác giả](https://shrinetech.io/posts/2026-11-09-doing-less-transfers-smart-buildings-paper)

### X-19 · Làm mát sớm có thể phản tác dụng

Với controller sub04 của Plarmuseau, làm mát trước buổi chiều khiến score xấu đi 11–23% trong các lượt local 30 ngày. Khi thử tích lạnh, cộng chi phí của cả kỳ để biết khoản điện trả trước có được bù lại. [Notebook §5.2](https://www.kaggle.com/code/plarmuseau/sb-missed-opportunities)

### X-14 · Chỉnh hằng số trên thời tiết giữ riêng

Tác giả K07 tinh chỉnh hằng số trên tòa sinh mới, giữ riêng các trạm thời tiết để đánh giá. Điểm public vòng 1 giảm 16,1% khi dùng cùng notebook. Nên có đối chứng chỉnh tham số trước khi tăng độ phức tạp. [Discussion](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/752324)

### X-04 · Sai số ở phòng lớn

Trên lưới thời tiết khắc nghiệt, Rudra và cộng sự thấy bộ lập kế hoạch tệ nhất ở phòng lớn vì ước tính quá cao tác dụng của gió. Public score ban đầu cao hơn gấp đôi điểm giữ riêng. Nên báo lỗi riêng theo kích thước phòng. [Phân tích chuyển tòa](https://arxiv.org/abs/2611.35718)

### X-05 · Giữ nhiệt trong bồn có thể tạo lợi ích giả

Morev thêm chế độ giữ nhiệt vào CtrlX: trên 30 ca công khai, score giảm từ 0,0069712 xuống 0,0068269 ở simulator cũ nhưng tăng nhẹ ở bản đã sửa. Trước khi giữ một thay đổi về nước nóng, đối chiếu cả hai phiên bản. [Bảng dev30](https://github.com/MorS1337/sb26-stop-heating#stop-heating-an-empty-building)

### X-15 · Phòng lệch xa chịu phạt nhanh hơn

Mahore đối chiếu mã reward: ngoài dải tiện nghi hơn 5 K, mức phạt tăng theo bình phương. Khi đọc score, hãy đếm riêng các phòng có người lệch sâu; nhiệt độ trung bình tòa dễ che chi phí này. [Notebook](https://www.kaggle.com/code/vaibhavmahore/smart-buildings-reward-anatomy-and-a-cpu-harness)

### X-06 · Trọng số tiện nghi

Trong bộ điều khiển dự báo MPC, trọng số phạt tiện nghi chỉnh ở tập train cho score tệ hơn 3,9% so với áp giới hạn tiện nghi trực tiếp trên 48 tòa chưa gặp. Nên so hai cách giữ tiện nghi trên cùng tòa giữ riêng. [Nghiên cứu MPC](https://arxiv.org/abs/2611.33946)

### X-07 · Lịch vận hành thích ứng

Trên simulator đã sửa, CtrlX giảm score 3,65% so với CtrlW5-278 và thắng cả 49 kịch bản giữ riêng của Morev. CtrlX gộp nhiều thay đổi về ngày nghỉ, giờ bật và biên tiện nghi; cần tách từng thay đổi trước khi áp dụng. [Đối chứng 49 kịch bản](https://github.com/MorS1337/sb26-stop-heating)

### X-08 · GNN có thể thắng trung bình nhưng thua một tòa

Panoras và Tsiakalos thêm lớp chỉnh giờ bật và áp suất lên GNN bắt chước PPO: score gộp giảm 3,55%, nhưng một kiến trúc tòa xấu đi 1,17% và trượt tiêu chí đã đăng ký. Khi chọn V-best, xem cả tòa tệ nhất. [Phụ lục thực nghiệm](https://github.com/AsteriosPanoras/supervisory-layer-hvac/blob/e960fa387f2275c30ee3bb1e41e223aa937e9943/paper/appendices.tex#L30)

### X-18 · Thiếu thông tin nào thực sự tốn điểm?

Trong phép thử của Morev, biết số người từng phòng có giá trị khoảng 3%, còn biết hoàn hảo thời tiết 12 giờ tới không đem lại lợi ích. Dùng phép thử thông tin lý tưởng để chọn bài toán dự báo. [Discussion](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/759104)

### X-09 · Áp suất trong PPO

Trên Residual PPO, Panoras và Tsiakalos tách riêng cách chỉnh áp suất gió: score gộp giảm 2,99%, cả mười kiến trúc so sánh đều tốt lên. Hai ca thua của lớp đầy đủ xuất hiện khi thêm phần chọn giờ bật. Nên giữ đối chứng chỉ chỉnh áp suất. [Ablation từng cơ chế](https://github.com/AsteriosPanoras/supervisory-layer-hvac/blob/e960fa387f2275c30ee3bb1e41e223aa937e9943/paper/appendices.tex#L31)

### X-16 · Trộn khí hồi làm đổi kết quả

Trên 30 ca, một controller của nhóm kiểm tra xấu đi 0,5% sau khi thêm bản sửa khí hồi theo lưu lượng vào simulator đã sửa bồn nước. Khi xét tác dụng của cửa gió, ghép cặp trên cùng phiên bản trộn khí. [PR 3](https://github.com/smart-buildings-2026/starter-kit/pull/3#issuecomment-6703977495)

### X-10 · Sưởi sớm khi lạnh sâu

Arsen123 kéo dài cửa sổ sưởi cho cụm phòng quá lạnh. So với v4, v6 giảm score trung bình khoảng 0,28% trên năm cặp, nhưng ba ca tệ hơn; hai cặp mới cho kết quả y hệt. Hãy kiểm tra riêng theo mức lạnh trước giờ mở cửa. [Notebook của tác giả](https://www.kaggle.com/code/arsen123/smart-buildings-causal-adaptive-hvac)

### X-11 · Điểm tốt có thể che rủi ro ngoài giờ

Trong ca lạnh nhất của mô hình rút gọn, Shieh và Fu thấy 19% lượt phòng–bước xuống dưới 0°C. Phạt tiện nghi bằng 0 khi tòa trống, nên cần xem nhiệt độ thấp nhất bên cạnh score khi đánh giá lịch tắt sưởi. [Phân tích chống đóng băng](https://arxiv.org/html/2611.33656v1#S7)

### X-20 · Ngưỡng theo khí hậu chọn nhầm ngày

Trong phân tích của Huq, nhiệt độ ngoài trời trung bình trượt ở Atlanta tháng Một chỉ 279 K, dưới ngưỡng kích hoạt chế độ lạnh. Quy tắc dành cho Fairbanks vì vậy cũng chạy ở Atlanta. Kiểm tra lúc quy tắc thực sự bật theo mùa. [Notebook](https://www.kaggle.com/code/masumhuq/sb-metric-audit-paper)

### X-17 · Đồng hồ thời tiết có thể lệch lịch người đến

Người đăng đối chiếu cùng một ngày hè ở Fairbanks: hai cách hiểu múi giờ làm nhiệt độ ngoài trời lệch tuyệt đối trung bình 4,29 K. Kiểm tra timestamp trước khi ghép thời tiết với lịch sưởi. Tác động lên score chưa được đo. [Discussion](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/750976)

### X-12 · Cảm biến phòng trễ một bước

Nhiệt độ phòng mà controller nhận được trễ một bước mô phỏng. Khi đọc log hoặc tạo nhãn dự báo, hãy căn lại thời điểm đo và thời điểm phát lệnh trước khi quy dao động cho controller. [Discussion 749945](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/749945)

## I-025 · Phạt đầu ngày trên log đầy đủ

28/30 ca có ít nhất nửa phạt tiện nghi trong giờ đầu có người mỗi ngày, gồm cả ca phạt rất nhỏ. Fairbanks 2 tập trung rõ, còn Denver 8 và Denver 5 chủ yếu phạt muộn hơn. Cần chọn cơ chế theo từng loại lỗi. [Phép tính và giới hạn](results/log-review-20261206/README.md)

## I-026 · Lệch sâu cần xét cùng occupancy

Fairbanks 1 có 15 bước vừa lệch sâu vừa phạt cao; Phoenix 3 có lệch sâu nhưng phạt bằng 0. Occupancy toàn tòa chưa cho biết phòng lệch có người. Nên kiểm tra cách dispatch đánh đổi sai lệch sâu trước khi đổi điều khiển. [Bằng chứng](results/log-review-20261206/README.md)

## I-027 · Phạt thêm chưa tạo khác biệt quan sát

H-018 có phạt bổ sung ở bốn trong bảy ca, nhưng AHU, trạng thái và reward trùng A. Cần xác minh khả năng thay đổi phương án dispatch trước khi dành thêm compute cho cơ chế này. [E-018](results/H-018-070122b5/README.md)

## I-028 · Có dư địa kiểm tra biên sưởi

28/30 ca có bước sau 07:00 vừa trong dải nhiệt, có người, vừa tiêu thụ gas. Chưa biết phần nhiệt cần để duy trì tiện nghi. Nên thử giảm biên dự phòng thay vì suy mức tiết kiệm từ chi phí đồng thời. [Bảng và giới hạn](results/log-review-20261206/README.md#lựa-chọn-tiếp-theo--h-021)

## I-029 · Biên sưởi giúp bảo vệ tiện nghi

H-021 làm score tốt hơn ở sáu ca và trùng ở Phoenix 5, nhưng có ca tăng phạt tiện nghi vượt ngưỡng nhóm chấp nhận. Nếu xét lại, cần tìm điều kiện bảo vệ phòng trước khi giảm biên. [E-021](results/H-021-adfccf7d/README.md)

## I-030 · H-021 tốt hơn về score trên lô ngắn

Đối chứng đủ 30 ca có 17 ca score tốt hơn và 13 ca trùng. Cải thiện trung bình 0,267% đi kèm 11 ca vượt ngưỡng phạt tiện nghi cũ. Cần nhóm cân nhắc đánh đổi trước khi mở rộng thời gian. [Kết quả](results/H-021-all30-877f9bbd/README.md)


## I-031 · H-021 còn lợi ích ở phần sau kỳ

Lô 20 ca điều chỉnh có score đủ kỳ tốt hơn 0.342%, phần sau tốt hơn 0.346%. Tiện nghi có đánh đổi; kết luận giới hạn theo danh sách đã đổi sau một phần kết quả. [Bằng chứng](results/H-021-final20-revised/README.md).

## I-032 · H-021 tiết kiệm chủ yếu sau giờ đầu

Ở 15/20 ca, tổng phạt sau giờ đầu có người giảm. Phạt lúc trống và giờ đầu bù mất 23,62% khoản đó. Nên xét hiệu quả theo cả ngày khi kiểm tra biến thể biên sưởi. [Đối chứng](results/h021-log-review/README.md)

## I-033 · Giờ đầu vẫn có đánh đổi

Fairbanks 1 và Atlanta 1 có bước đầu ngày tăng phạt dù B không giảm biên ở chính bước đó. Cần kiểm tra trạng thái nhiệt và lịch sưởi trước khi có người để giải thích phần tăng này. [Timestamp](results/h021-log-review/README.md)

## I-034 · Một số phòng qua đáy dải sau khi giảm biên

Fairbanks 8 có 553 bước tăng phạt mà ít nhất một phòng tụt dưới 294 K ở B trong khi A đạt ngưỡng. Phoenix 5 không tăng phạt. Cần đối chiếu estimate trước action và occupancy từng phòng để kiểm tra cơ chế bảo vệ. [Dữ liệu](results/h021-log-review/README.md)

## I-035 · Score cực lạnh chủ yếu đến từ chi phí vận hành

Trên H-021 Fairbanks 1/2/8, năng lượng và carbon chiếm 98,88% tổng phạt có trọng số. Nên ưu tiên tìm chi phí sưởi có thể tránh; tỷ trọng cao chưa chứng minh đun thừa. [Phân rã](results/cold-review-20261207/README.md).

## I-036 · Lợi ích giữ nhiệt bị bù một phần ngoài giờ

Ở cả ba ca cực lạnh, H-021 giảm phạt sau giờ đầu có người nhưng tăng phần trống và giờ đầu. Phần tăng bù mất khoảng 20–32% lợi ích. Cần xem cả chu kỳ ngày trước khi đổi cách vận hành sưởi. [Đối chứng](results/cold-review-20261207/README.md).

## I-037 · Lệch sâu không chi phối score cực lạnh

15 bước lệch sâu Fairbanks 1 A chiếm 2,07% tổng mất score của ca, dù chiếm 26,51% phạt tiện nghi. Fairbanks 2/8 không có bước qua cùng bộ lọc. Nên kiểm tra nguyên nhân, đồng thời ưu tiên phần chi phí lớn hơn. [Số liệu](results/cold-review-20261207/README.md).

## I-038 · Chờ tòa trống kéo dài sưởi ở ngày không có người

Ba ca cực lạnh đều có ngày không có người cả ngày nhưng AHU chạy tới 07:00. Phạt H-021 từ 06:05–07:00 của bốn ngày chiếm 1,28% tổng ba ca. _targets chờ một giờ mới xác nhận trống; nên kiểm tra rút ngắn, bảo vệ người đến muộn. [Log và giới hạn](results/cold-operation-20261207/README.md).

## I-039 · Khi mọi AHU tắt, chi phí còn lại nhỏ

Ở ba ca cực lạnh H-021, phần mất score khi mọi AHU tắt dưới 0,1% từng ca. Chưa nên ưu tiên giữ nước nóng lúc AHU tắt; cần soi pha sưởi đang hoạt động. [Phân rã](results/cold-operation-20261207/README.md).

## I-040 · Xác nhận trống sớm giúp score ở ba ca cực lạnh

H-025 giảm thời gian chờ từ 60 xuống 30 phút, score đủ kỳ tốt hơn nmindui gốc ở cả ba ca, trung bình 0,236%. Khoảng 52% khoản giảm tại ngày trống bị bù ở các ngày khác; tiện nghi Fairbanks 1 tăng. Cần duyệt thử ghép H-021 trước khi mở rộng. [Bằng chứng](results/H-025-empty30-d8af5309/README.md).

## I-041 · Cực lạnh đóng góp lớn qua nhiều cửa sổ baseline

Trên 30 A, nhóm cực lạnh đóng góp score cao nhất ở cả 600 bước đầu, 1.440 và 8.640 bước. Hai nhóm extreme cộng lại chiếm khoảng 47–52% score, dù chỉ có 20% số ca. Nên ưu tiên cực lạnh; chưa suy cho mọi biến thể hoặc phân bố tập chấm. [Bảng](results/weather-window-review/baseline-windows.csv).

## I-042 · Cực nóng tốn score chủ yếu trong giờ làm việc

Ở Phoenix 5/6/4, năng lượng và carbon chiếm trên 99,7% tổng phạt; phần sau giờ đầu có người chiếm khoảng 79–84%. Gas gần bằng 0, nên ưu tiên điện làm mát/quạt. CSV chưa tách hai thiết bị; cần kiểm tra biên phía làm mát bằng đối chứng. [Bằng chứng](results/extreme-hot-review-20261207/README.md).

## I-043 · Giảm biên làm mát đã có trong A5D

Đọc code xác nhận DeepOccupancyA5D._targets đã dùng biên làm mát theo noise; H-026 trùng hướng này dù khác công thức. Hai bản CleanDrift dùng nhận biết phòng trống và giữ warm_reduction=0. Người dùng đã thử ba notebook; cần tránh lặp, chưa gán hiệu quả riêng từ score toàn gói. [Đối chiếu](results/hot-notebook-audit-20261207/README.md).

## I-044 · Chi phí tập trung khi AHU đang chạy

V2Safe_CleanDrift trên 20 ca đủ kỳ có 78,23% mất score lúc tòa có người và AHU chạy; 21,58% lúc trống nhưng AHU chạy. Cần phân rã hai chế độ này trước khi chọn cơ chế sửa, vì làm mát/sưởi trước giờ mở cửa có thể cần thiết. [Bảng từng ca và giới hạn](results/v2safe-full20-20261207-valid/README.md).
