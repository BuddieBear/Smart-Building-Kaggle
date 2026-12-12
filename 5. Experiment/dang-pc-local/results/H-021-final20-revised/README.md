# H-021 · 20 ca đủ kỳ theo danh sách điều chỉnh

Người dùng dừng ba ca tòa 5 trên laptop và dùng ba ca PC bổ sung. Danh sách cuối gồm 17 ca từ lô cố định ban đầu và ba ca bổ sung đã duyệt. Một số kết quả đã biết khi điều chỉnh, cần giữ giới hạn này khi diễn giải. Không thay mã B hoặc controller mặc định.

Đủ 20/20 ca × 8.640 bước; 20 tiền tố B khớp từng dòng với log B ngắn. PC 17 ca và laptop 3 ca. Các log đủ kỳ laptop đã kéo về PC. Ba ca dừng không có reward/timeseries hoàn tất vì runner ghi cuối lượt. Hồ sơ dừng và lệnh gốc được bảo toàn ở lô đầu.

[Score, tiện nghi, năng lượng, carbon theo ca và đoạn](comparison.csv) · [Thời gian từng ca theo máy](timings.csv) · [Manifest cuối và nguồn log](manifest.json)

full: A 0.007711463148, B 0.007685076583, score tốt hơn 0.342173%. Có 15 tốt hơn, 5 trùng, 0 xấu. Trung bình phạt tiện nghi 0.701807918 → 0.756800584; năng lượng 149.658382121 → 149.286677047; carbon 181.371402172 → 180.438229627.

first1440: A 0.007595271898, B 0.007570607537, score tốt hơn 0.324733%. Có 14 tốt hơn, 6 trùng, 0 xấu. Trung bình phạt tiện nghi 0.024961047 → 0.034472205; năng lượng 24.967474241 → 24.907506296; carbon 29.643600243 → 29.497451367.

remaining7200: A 0.007734701398, B 0.007707970392, score tốt hơn 0.345598%. Có 15 tốt hơn, 5 trùng, 0 xấu. Trung bình phạt tiện nghi 0.676846871 → 0.722328380; năng lượng 124.690907880 → 124.379170751; carbon 151.727801929 → 150.940778260.

Theo tiêu chí cũ, cần giảm score ít nhất 1%, từng ca xấu tối đa 1%, tiện nghi tăng tối đa 0,001. Có 13 ca vượt ngưỡng tiện nghi cũ. Theo mục tiêu score, đánh giá mức giảm tổng hợp cùng số ca xấu và đánh đổi tiện nghi; chờ người dùng quyết định, không tự loại H.

Phân phối ban đầu chạy đồng thời từ 14:44:46. Gán cố định sáu ca cho laptop làm PC hoàn tất phần việc trước, khiến lịch chưa tối ưu. Tòa 4 laptop mỗi ca khoảng 55,6 phút, trong khi A cùng tòa trước đó trên PC khoảng 18 phút; khác controller/tải nên chưa phải benchmark. Chưa có lượt đối chứng toàn lô chỉ PC để tính chính xác thời gian tiết kiệm. Từ lượt sau mặc định chỉ PC theo yêu cầu mới.

|Ca|Máy|Score A|Score B|Delta score %|Tiện nghi A|Tiện nghi B|Delta energy|Delta carbon|
|---|---|---:|---:|---:|---:|---:|---:|---:|

|building_train_1/atlanta_2|PC|0.002696989|0.002681684|-0.5675|0.037857|0.044890|-0.200620|-0.481651|

|building_train_1/denver_7|PC|0.001548033|0.001525746|-1.4397|0.071963|0.110944|-0.324241|-0.755514|

|building_train_1/fairbanks_1|PC|0.042412085|0.042264992|-0.3468|10.296177|10.455864|-2.153340|-4.680118|

|building_train_1/phoenix_5|PC|0.014112973|0.014112973|+0.0000|0.446409|0.446409|+0.000000|+0.000000|

|building_train_2/atlanta_3|PC|0.002748546|0.002747356|-0.0433|0.002750|0.002733|-0.013406|-0.037956|

|building_train_2/denver_8|PC|0.003660905|0.003634535|-0.7203|1.050569|1.096706|-0.368589|-0.908987|

|building_train_2/fairbanks_2|PC|0.010240593|0.010212611|-0.2732|0.621945|0.691619|-0.400463|-1.017382|

|building_train_2/singapore_1|PC|0.004614933|0.004614933|+0.0000|0.003493|0.003493|+0.000000|+0.000000|

|building_train_4/denver_2|laptop|0.004636482|0.004606300|-0.6510|0.036963|0.041674|-0.355665|-0.962297|

|building_train_4/phoenix_8|laptop|0.001193742|0.001187817|-0.4963|0.022577|0.029035|-0.054858|-0.220473|

|building_train_4/singapore_3|laptop|0.006459862|0.006459862|+0.0000|0.018965|0.018965|+0.000000|+0.000000|

|building_train_5/denver_3|PC|0.003372649|0.003337389|-1.0455|0.378951|0.449823|-0.494548|-1.241300|

|building_train_5/fairbanks_5|PC|0.001343435|0.001341535|-0.1414|0.014922|0.016540|-0.019744|-0.067157|

|building_train_7/atlanta_8|PC|0.005843599|0.005785316|-0.9974|0.185600|0.424321|-0.899080|-2.334928|

|building_train_7/fairbanks_7|PC|0.007080752|0.007032192|-0.6858|0.050475|0.197602|-0.631011|-1.908142|

|building_train_7/singapore_6|PC|0.005367203|0.005367203|+0.0000|0.080168|0.080168|+0.000000|+0.000000|

|building_train_8/atlanta_1|PC|0.004028822|0.003995714|-0.8218|0.080261|0.142593|-0.465766|-1.151530|

|building_train_8/denver_6|PC|0.002979283|0.002977677|-0.0539|0.003740|0.003838|-0.035761|-0.033909|

|building_train_8/fairbanks_8|PC|0.020526592|0.020453911|-0.3541|0.384320|0.630744|-1.017008|-2.862108|

|building_train_8/phoenix_4|PC|0.009361785|0.009361785|+0.0000|0.248054|0.248054|+0.000000|+0.000000|