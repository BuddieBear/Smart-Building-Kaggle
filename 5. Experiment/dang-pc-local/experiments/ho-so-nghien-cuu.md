# Hồ sơ thực nghiệm và thiết kế kiểm chứng

Với mỗi đề xuất, ghi ID, quan sát và đường dẫn log, dự đoán, đối chứng, thay đổi duy nhất, tiêu chí bác bỏ, người duyệt và trạng thái.

## Đề xuất để nhóm duyệt ngày 29/11

Ưu tiên thiết kế H-005 làm hướng ML chính, H-006 là phép kiểm tra rẻ nhất và H-002 là đối chứng về cách phản ứng với zone lệch nhiệt. H-003 là phương pháp sưởi sớm đơn giản để so sánh nếu thử điều khiển trước giờ vào làm. H-004 để sau khi có kết quả của mô hình tuyến tính. H-001 đã dừng. Các đề xuất dưới đây chờ người dùng duyệt.

<a id="H-005"></a>

### H-005 · Học đáp ứng nhiệt của từng zone để chọn mức điều khiển

Hai phòng có cùng nhiệt độ hiện tại có thể cần mức gió hoặc sưởi khác nhau do tốc độ mất nhiệt và đáp ứng với lệnh trước đó khác nhau. Đề xuất dùng mô hình nhiệt tuyến tính bậc nhất với hệ số khởi tạo chung. Sau từng bước, cập nhật hệ số bằng bình phương tối thiểu đệ quy (RLS) từ nhiệt độ zone, nhiệt độ ngoài trời và lệnh đã thực hiện. Chỉ dùng lịch sử trong episode, đặt lại khi đổi scenario. Mỗi 5 phút dự báo 30 phút dưới một số mức điều khiển hợp lệ quanh lệnh baseline, chọn mức dự kiến giữ tiện nghi với ít năng lượng nhất. Khi chưa đủ dữ liệu hoặc tín hiệu điều khiển ít biến thiên, quay về lệnh baseline.

Căn cứ S3 là kết quả của tác giả khác trên cùng bài thi. Trong phép tháo riêng cập nhật online trên mô hình mô phỏng rút gọn của họ, score xấu đi 4.4% trên tập validation, 8.1% trên tập thời tiết khó và 1.9% trên holdout. Tác giả dùng cả bộ lập kế hoạch và ánh xạ lệnh riêng. Mức lợi ích khi ghép với controller của nhóm vẫn cần đo. Baseline công khai của ban tổ chức cho thấy 12/30 scenario Fairbanks và Phoenix đóng góp 57.85% tổng trị tuyệt đối reward trung bình từng scenario của pid_water. Con số này gợi ý chọn cả nóng và lạnh khi kiểm thử, chưa chỉ ra nguyên nhân.

Đối chứng gồm pid_water, bộ chọn lệnh với hệ số nhiệt cố định và chính bộ chọn đó với hệ số cập nhật online. Giữ cùng đầu vào, tập lệnh ứng viên, horizon và hàm chọn lệnh giữa hai biến thể sau. Trên máy CPU, trước hết kiểm tra theo thứ tự thời gian trên log phát triển có cả sưởi và làm mát, so sai số dự báo 30 phút với giữ nguyên nhiệt độ và mô hình hệ số cố định. Log quan sát chỉ kiểm tra được hành động đã xảy ra. Phải chạy vòng kín mới quyết định có giữ controller. Tiêu chí đề xuất là score trung bình trên các tòa giữ riêng thấp hơn cả hai đối chứng điều khiển, báo chênh lệch từng scenario, ba thành phần reward và ca xấu nhất.

<a id="H-006"></a>

### H-006 · Đưa hai nhiệt độ về cùng đơn vị khi lấy gió ngoài để làm mát

Ở commit starter kit dùng trong E-002, cả 30 config chuẩn hóa cảm biến nhiệt ngoài trời với trung bình 295 K và phương sai 100 K². Hàm _recirculation của pid_water đọc trực tiếp giá trị quan sát ấy rồi so với nhiệt độ trong phòng đã đổi về kelvin. S2 cũng chỉ ra điểm này nhưng chỉ chạy mock. Dự đoán khi ngoài trời đủ mát và AHU đang làm lạnh, đổi cả hai về kelvin sẽ giúp chọn tỷ lệ gió ngoài phù hợp hơn và có thể giảm tổng chi phí quạt lẫn làm lạnh. Lợi ích tùy số bước economizer thực sự có quyền đổi lệnh và giới hạn cơ cấu chấp hành.

Đối chứng là pid_water nguyên bản. Thay duy nhất phép đổi đơn vị. Phép thử đầu đối chiếu nhiệt ngoài trời với cảm biến gốc và đếm số bước mà lệnh thực tế sau giới hạn khác giữa hai cách tính. Nếu không đổi lệnh trên cửa sổ có cơ hội thì dừng ở chẩn đoán. Chỉ giữ sửa đổi như một cải tiến hiệu năng nếu score trung bình vòng kín giảm trên tòa giữ riêng. Báo cả chi phí quạt, làm lạnh, carbon và tiện nghi.

## Trạng thái và tiêu chí · 29/11/2026

Các giả thuyết bắt đầu từ nguồn công khai. Bằng chứng thực nghiệm được ghi theo từng mục. Mỗi thử nghiệm chỉ thay đổi một cơ chế của pid_water. Chốt các cặp tòa nhà–thời tiết trước khi tinh chỉnh, giữ riêng tòa để đánh giá cuối. So từng cặp trên cùng phiên bản simulator và điều kiện khởi tạo. Dùng 288 bước để kiểm tra pipeline. Khi được duyệt chạy dài, so score trên 8.640 bước và lấy trung bình đều giữa các kịch bản. Chênh lệch score âm có lợi.

<a id="H-001"></a>

### H-001 · Tắt sưởi khi tòa trống

**Loại khỏi ưu tiên theo quyết định của người dùng ngày 29/11/2026.** E-001 quan sát 2 lệnh bật đủ điều kiện trên 276 bước của baseline. Biến thể làm tổng chi phí chuẩn hóa tăng từ 0.043414 lên 0.530590 và carbon từ 0.029564 lên 0.645059. Lệnh sửa là lệnh chạy chung của hệ nước nóng, tác động đến cả bơm và nguồn nhiệt. Kiểm tra hai đỉnh khớp lại reward cũ và xác nhận có chi phí gas và điện ở cả hai bước. Dữ liệu giới hạn ở 288 bước trên một scenario Fairbanks, với occupancy bằng 0, nên chưa đánh giá được tiện nghi đầu giờ hoặc kết quả trên các điều kiện khác. Dừng ở E-001, không chạy đủ 30 ngày. [Phân tích I-001](#I-001).

Nguồn S1 có tín hiệu số người và lịch sử dụng. S2 đã thử kết hợp tắt ngoài giờ với các cải tiến khác. Câu hỏi của nhóm là riêng việc ngắt bơm nước nóng khi tòa trống và chưa sắp vào giờ sử dụng có đủ giảm score không? Kiểm tra trước xem baseline có bật bơm trong các khoảng đó. So với pid_water nguyên bản. Theo dõi thời gian bơm chạy, chi phí, carbon và comfort trong giờ đầu có người. Bác bỏ lợi ích nếu score trung bình không giảm. Nếu bơm vốn tắt thì bỏ hướng này.

<a id="H-002"></a>

### H-002 · Điều chỉnh theo các zone lệch nhiệt nhiều nhất

**Có bằng chứng về cơ chế che khuất sai lệch, chờ duyệt triển khai.** E-002 tìm thấy 50 lượt AHU-bước mà trung bình nằm trong dải nhưng có zone lệch nhiệt trên hai cửa sổ đầu ngày. Mức lệch lớn nhất trong các lượt bị che là 3.85 K. Cả 33 lượt AHU-bước có zone lệch trên 5 K đều có sai số AHU khác 0. Bằng chứng ủng hộ việc thử thay phép tổng hợp, lợi ích của nhóm 25% và tác động đến score vẫn cần A/B. [Phân tích I-002](#I-002).

Một cụm xử lý không khí phục vụ nhiều zone, trong khi phạt comfort tăng nhanh khi lệch xa dải tiện nghi. S2 đã thử ưu tiên zone tệ nhất. Nhóm có thể kiểm tra liệu dùng trung bình của 25% zone lệch nhiều nhất theo từng chiều nóng/lạnh để tính nhu cầu của cụm có giảm các ca lệch cực đoan mà vẫn tiết kiệm năng lượng. So ba cách tổng hợp trên cùng bộ điều khiển: cách gốc, zone tệ nhất và nhóm 25%. Kiểm tra cách tổng hợp gốc trước khi sửa. Ghi số zone-bước lệch trên 5 K trong giờ sử dụng và score toàn kỳ. Nếu biến thể 25% không giảm cả hai so với bản gốc, cơ chế đề xuất chưa được ủng hộ.

<a id="H-003"></a>

### H-003 · Chọn thời điểm sưởi sớm theo tốc độ ấm lên

S1 cho biết các tòa khác nhau về vật liệu và có quan sát nhiệt độ theo thời gian. Dự đoán thời gian cần sưởi bằng độ thiếu nhiệt chia cho tốc độ tăng nhiệt ước tính từ các lần sưởi đã quan sát, dùng thời gian cố định khi chưa đủ lịch sử. So với bật sớm cố định đã chỉnh trên tập phát triển, cùng bộ điều khiển sau khi bật. Chỉ dùng lịch và quan sát có sẵn đến thời điểm ra quyết định. Đo comfort giờ đầu, năng lượng trước giờ mở cửa và score toàn kỳ. Bác bỏ lợi ích tổng thể nếu score trên tập giữ riêng không giảm.

<a id="H-004"></a>

### H-004 · MLP dự báo nhiệt độ cho bộ điều khiển

**Chờ duyệt tiêu chí kiểm chứng.** Cụ thể hóa H-003 bằng học có giám sát. Một MLP dùng chung cho mọi zone, với hai lớp ẩn 32 và 16 nút, dự báo độ thay đổi nhiệt độ trong 30 phút dưới chế độ ngoài giờ của controller. Đầu vào gồm nhiệt độ zone, mức lệch dải tiện nghi, nhiệt độ ngoài trời, độ dốc nhiệt độ của zone và thời gian đến giờ có người. Nhãn là chênh lệch nhiệt độ thực sau sáu bước trên log ngoài giờ của simulator. Tách dữ liệu theo tòa trước khi tạo cửa sổ và chuẩn hóa.

Controller dùng dự báo trong 30 phút trước giờ mở cửa để quyết định bật sớm, rồi dùng các lệnh điều khiển hiện có. Dùng CPU để train và infer. Đối chứng bật sớm cố định và mô hình tuyến tính cùng feature, horizon và quy tắc kích hoạt. Tiêu chí đề xuất là score trung bình closed-loop trên các tòa giữ riêng thấp hơn cả hai đối chứng, đồng thời báo riêng comfort giờ đầu, năng lượng trước giờ mở cửa và ca xấu nhất. Nếu MLP không thắng đối chứng tuyến tính thì chưa có bằng chứng về lợi ích riêng của NN.

<a id="H-007"></a>

### H-007 · Tái lập GNN v1

Người dùng duyệt chạy E-004 trên một scenario. Tiêu chí kỹ thuật đạt ở local gồm đúng SHA, forward thực của GraphNets, action hợp lệ và 8.640 bước. Mục tiêu đánh giá hosted và Public Score còn mở. Không đặt giả thuyết vượt V0 từ một scenario.


# Insight

Mỗi insight cần liên kết giả thuyết, mã lần chạy, bằng chứng, ngoại lệ và phạm vi áp dụng.

<a id="I-001"></a>

### I-001 · Chi phí tăng khi thay lệnh chạy hệ nước nóng

Liên quan H-001 và [E-001 (manifest local tại `results/E-001/20261129T075517Z-b8dk2_gf/manifest.json`). Baseline yêu cầu bật bơm ở 2 trong 276 bước đủ điều kiện. Biến thể ghi đè 4 lệnh và có tổng chi phí năng lượng chuẩn hóa 0.530590 so với 0.043414, carbon chuẩn hóa 0.645059 so với 0.029564. Hai đỉnh chi phí lớn nhất của biến thể xuất hiện lúc 05:05 và 05:10 theo timestamp mô phỏng. Cả hai rollout có occupancy và phạt comfort bằng 0. Quan sát chỉ áp dụng cho cửa sổ 288 bước này. H-001 đã rời danh sách ưu tiên và dừng ở smoke test 288 bước, không chạy đủ 30 ngày. Cửa sổ toàn bộ không có người nên chưa đánh giá được comfort đầu giờ. Phạm vi bằng chứng là một scenario.

Tái lập đúng 288 bước của biến thể cho tổng reward `-0.23512967079295777`, trùng lần chạy gốc. Sai lệch lớn nhất khi tính lại reward bước từ ba thành phần là `2.98e-9`. Kiểm tra ánh xạ xác nhận lệnh nhị phân đi vào `hws/supervisor_run_command`. Lệnh này điều khiển cả bơm và nguồn nhiệt, nên E-001 đo tác động của thay đổi lệnh hệ nước nóng. Tại 05:05 và 05:10 hệ nhận lệnh bật lại sau bốn bước ghi đè. Chi phí gas lần lượt là 0.594 và 0.583, chi phí điện là 0.469 và 0.470 theo đơn vị giá của simulator. Công suất bơm ghi từ mô hình khoảng 3.41 và 3.44 kW. Hai bước chiếm khoảng 63% tổng chi phí năng lượng chuẩn hóa của biến thể. Phép đối chiếu xác nhận các đỉnh xuất hiện trong thành phần chi phí của simulator. Việc bật lại trùng thời điểm với các đỉnh, còn cơ chế nhân quả bên trong mô hình nguồn nhiệt chưa được cô lập. [Log tại hai đỉnh](../results/E-001/peaks-20261129T083313Z-c79561e2.json)

<a id="I-002"></a>

### I-002 · Trung bình AHU che khuất sai lệch zone

E-002 chỉ quan sát `pid_water` nguyên bản trên hai scenario của `building_train_8`. Mỗi rollout dài 336 bước từ 06:00 Chủ nhật đến 10:00 Thứ hai. Mỗi scenario có 47 bước mà tòa có người theo observation và đang trong giờ tiện nghi. Mỗi AHU ở một bước là một quan sát. `pid_water` tính sai số từ nhiệt độ trung bình của các zone rồi tắt AHU khi sai số bằng 0.

| Scenario | Lượt AHU-bước | Trung bình trong dải nhưng có zone lệch | Lệch ẩn lớn nhất | Có zone lệch trên 5 K | Lệch trên 5 K bị che |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fairbanks 8 | 141 | 27 | 2.99 K | 1 | 0 |
| Singapore 7 | 141 | 23 | 3.85 K | 32 | 0 |

Singapore lúc 07:00 có AHU 2 tắt dù một zone lạnh hơn ngưỡng 3.85 K và một zone nóng hơn ngưỡng 0.09 K. Mỗi scenario cũng có 9 lượt AHU-bước với zone lạnh và zone nóng cùng lúc. Thiếu nhãn occupancy từng zone trong phép đếm này, nên số lượt lệch là bằng chứng về tín hiệu điều khiển. Hai mẫu dùng cùng một tòa và khoảng đầu giờ. Chưa có điểm hay bằng chứng rằng dùng top 25% làm giảm lỗi nặng hoặc chi phí. [Log E-002](../results/E-002/baseline-20261129T083321Z-2ffaad6a.json)

<a id="I-007"></a>

### I-007 · Đường residual GNN trong E-004

H-007. Trên building_train_1/fairbanks_1, cả 288 bước smoke và 8.640 bước dài đều gọi GNN, hold=1. Payload notebook tái tạo từng hàng reward component của smoke. Tổng phạt comfort chuẩn hóa -15.195914, chi phí điện và gas 4175.5457 USD, carbon 21153.0453 kg. Kết quả giới hạn ở scenario công khai này. [Log](../results/E-004/verification.json).
