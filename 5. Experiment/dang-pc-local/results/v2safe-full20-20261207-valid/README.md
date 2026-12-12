# Baseline V2Safe CleanDrift — 20 ca cố định

Nguồn v2safe-cleandrift.ipynb từ Downloads, snapshot và hash trong manifest.json. Trích nguyên code cell 2–5, khởi tạo V2Safe_CleanDrift tương đương SubmissionPolicy. Không dùng cell cài đặt/Kaggle server. Nhóm/AI thêm runner và logger, không đổi controller. Seed 42, simulator 1fb7560, 8640 bước, PC tối đa 4 job và 1 native thread/job. Sáu ca có nhiệt trung bình cực đoan được chọn hết, 14 ca còn lại bao phủ sáu tòa. Bộ 20 thiên về extreme theo yêu cầu, không đại diện tỷ lệ cuộc thi.

actions.jsonl ghi action chuẩn hóa nguyên bản và debug gồm estimate, low, high, reading theo thứ tự policy.zones ở metadata.json. Timestamp là simulation trước action. AHU/timeseries/reward có timestamp cuối bước. Occupancy chỉ có tổng tòa. audit.json lưu config hash, policy hash, thời gian và diagnostics. Đối chứng A cũ được dẫn bởi manifest.

Chế độ thống kê là tổ hợp occupancy tòa >0, có ít nhất một AHU chạy và gas >1e-8. Các nhóm không chồng lấn, dùng mọi bước. Gas là mức tiêu thụ quan sát, không chứng minh chỉ có sưởi hoặc không có làm mát đồng thời. Tỷ trọng tổng score là tổng mất reward của nhóm chia toàn bộ mất reward; các ca cùng 8640 bước. Trọng số .6/.2/.2 áp một lần. Chi phí của nhóm chưa phải tiết kiệm khả thi.

Lượt đầu lỗi lớp logger thiếu return được giữ ở ../v2safe-full20-20261207 và loại khỏi đánh giá. Runner đã sửa return, chạy mới toàn bộ ca trong thư mục này.

## Kết quả đã xác minh

20/20 ca, mỗi ca 8640 bước, tổng 172800. Action, AHU, reward và nhiệt độ đủ dòng; reward và nhiệt hữu hạn; config và seed khớp A. Không có occupancy_guarded_steps trong diagnostics. Lô hợp lệ mất 4506,52 giây (75,11 phút), chưa gồm lượt logger lỗi và phân tích.

Score trung bình 0,007811529641 so với A 0,007935840804, giảm 1,56645%; 18 tốt hơn, 2 xấu hơn. Hai ca xấu là Fairbanks 2 và Phoenix 4. Lô này thiên về extreme theo yêu cầu, không suy ra leaderboard.

| Ca | Score | Giảm so A % | Có người, AHU chạy % score | Trống, AHU chạy % score |
|---|---:|---:|---:|---:|
| building_train_1/fairbanks_1 | 0.041670 | +1.751 | 68.44 | 31.55 |
| building_train_1/phoenix_5 | 0.013822 | +2.059 | 95.03 | 4.97 |
| building_train_2/fairbanks_2 | 0.010369 | -1.258 | 55.57 | 44.41 |
| building_train_2/phoenix_6 | 0.007013 | +0.461 | 90.36 | 9.63 |
| building_train_8/fairbanks_8 | 0.020160 | +1.785 | 67.09 | 32.84 |
| building_train_8/phoenix_4 | 0.009445 | -0.891 | 91.22 | 8.78 |
| building_train_1/denver_7 | 0.001452 | +6.194 | 84.17 | 14.52 |
| building_train_1/singapore_8 | 0.006050 | +0.935 | 95.25 | 4.66 |
| building_train_2/atlanta_3 | 0.002659 | +3.275 | 98.01 | 1.74 |
| building_train_2/denver_8 | 0.003570 | +2.488 | 70.14 | 29.26 |
| building_train_4/atlanta_5 | 0.006059 | +2.266 | 96.43 | 3.51 |
| building_train_4/denver_2 | 0.004544 | +1.987 | 73.56 | 25.47 |
| building_train_5/atlanta_6 | 0.003990 | +0.825 | 97.32 | 2.59 |
| building_train_5/denver_3 | 0.003273 | +2.945 | 86.25 | 13.04 |
| building_train_7/atlanta_8 | 0.005701 | +2.447 | 70.43 | 29.16 |
| building_train_7/denver_5 | 0.003999 | +3.804 | 98.48 | 1.35 |
| building_train_8/atlanta_1 | 0.003939 | +2.222 | 63.30 | 34.58 |
| building_train_8/denver_6 | 0.002893 | +2.889 | 98.34 | 1.16 |
| building_train_4/fairbanks_4 | 0.001037 | +5.504 | 74.68 | 24.25 |
| building_train_2/singapore_1 | 0.004585 | +0.652 | 93.26 | 6.70 |

Toàn lô: có người + AHU chạy 78,2328% tổng mất score; trống + AHU chạy 21,5837%; trống + AHU tắt còn gas 0,1835%. Các mode còn lại có mất score bằng 0. Gas hiện diện không đồng nghĩa gas chi phối chi phí: Phoenix 6 tổng gas cost chỉ 0,12444 so với điện 3638,10182, nên nhóm no_gas/gas chỉ mô tả tiêu thụ quan sát.

Đây là phân bổ chi phí thực tế. Cửa sổ trống có thể bao gồm preheat/precooling cần thiết. Chưa xác định phần nào tiết kiệm được. Bước phân tích kế tiếp cần phân rã toàn kỳ trong hai mode lớn và đối chiếu trạng thái nhiệt/targets/action, chưa chọn timestamp riêng hay đề xuất B.

## Tái lập

Chạy experiments/v2safe_scan.py với thư mục mới có manifest và policy.py snapshot. Phân tích bằng experiments/summarize_v2safe_scan.py <root>. Mỗi job một tiến trình, 1 native thread. Metadata ghi thứ tự zone/AHU; action theo vector chuẩn hóa của simulator, debug = estimate/low/high/reading. Occupancy CSV chỉ là tổng tòa, không có số người từng zone.

Fairbanks 2, VAV_7: 0/8640 action có mục tiêu sưởi 291 K (atol mặc định numpy.isclose). Hai trace V2Safe gốc và BusyReleaseFloor khớp occupancy từng phòng; tổng tòa và timestamp khớp CleanDrift 8640/8640. CleanDrift chỉ ghi tổng người, chưa đối chứng độc lập occupancy từng phòng. Phạt tiện nghi cùng bước với mục tiêu 291 K bằng 0. Đóng nhánh tái hiện dấu hiệu này ở phòng 7.
