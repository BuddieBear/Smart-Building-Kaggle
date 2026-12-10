# Chuyển ưu tiên sang cực nóng

Người dùng tạm gác H-025. Chỉ đọc ba ca A có nhiệt độ trung bình đủ kỳ >30°C: building_train_1/phoenix_5, building_train_2/phoenix_6, building_train_8/phoenix_4. Dùng manifest nmindui-full30-6ef9f365. Script experiments/review_extreme_hot.py kiểm 8640 dòng, timestamp reward/timeseries/AHU và tổng reward có trọng số. periods.csv và temperature-summary.csv lưu số liệu. Không chạy simulator.

## Bằng chứng để chọn hướng

Năng lượng/carbon chiếm >99,7% tổng mất score từng ca. Sau giờ đầu occupancy reward, tổng mất score chiếm khoảng 79–84%. Occupancy sau 07:00 với phạt tiện nghi gần 0 (<1e-10) chiếm 83,62% / 79,31% / 79,16% tổng mất score ba ca lần lượt. Đây là tỷ trọng chi phí đã xảy ra, không phải mức có thể tiết kiệm. Điện là nguồn chi phí vận hành áp đảo; gas gần bằng 0. Chưa có tách điện quạt và chiller trong CSV.

Trung vị theo bước của trung vị nhiệt độ các zone sau 07:00 khi có người khoảng 23,78°C ở cả ba ca, gần ngưỡng trên 23,85°C. Có nhiều zone >297 K nhưng chưa có occupancy từng zone; không kết luận zone đó đang gây phạt. Bộ lọc chặt mọi zone <=296,5 K không tìm được bước đủ điều kiện, nên không có bằng chứng tòa được làm mát dư xa dải tiện nghi. Phần dự phòng có thể khai thác nhỏ và phải bảo vệ tiện nghi.

H-009 đã thử giới hạn pre-cooling 15 phút trên Singapore 7, score xấu hơn. H-010 đổi trọng số điện 1,9→2,5 không đổi reward Singapore 7. Không dùng chúng làm bằng chứng hiệu quả trên Phoenix. H-021 đổi phía sưởi không tác động reward Phoenix 5/4 đủ kỳ; Phoenix 6 đã khớp reward cửa sổ 1440, không suy khớp đủ kỳ khi chưa có B.

## H-026 đề xuất · Giảm biên dự phòng phía làm mát

A = nmindui nguyên bản. B chỉ tăng high thêm 0,5×margin sau giờ đầu lịch tiện nghi khi now và engaged và high<comfort_high; giới hạn tiện nghi vẫn 297 K. Không thay low, preheat/pre-cooling, boost, lưới dispatch hoặc observer. Kỳ vọng giảm nhu cầu làm mát/điện trong giờ làm việc; chưa có mức ảnh hưởng đo được, biên thực tế nhỏ có thể không đổi action.

Nguồn cơ chế: Downloads/heat-balance-dispatch-heating-economy.ipynb, cell 4 zero-based, NarrowAfterOpening._targets, warm_reduction=0.5. Source dùng cả cold_reduction=0.5 và warm_reduction=0.5 trên GroupPolicy; NarrowColdSide đặt warm_reduction=0 và HeatingEconomy kế thừa NarrowColdSide. Nhóm chỉ lấy nhánh high để đặt trên nmindui; không lấy cold_reduction, GroupPolicy hay CoolerWater. Revision public chưa xác minh, chưa có ablation riêng chứng minh nhánh warm cải thiện. Nguồn số liệu local là phân rã log trong lượt này, không dùng public score toàn notebook làm bằng chứng.

Phạm vi đề xuất: ba B 1440 bước Phoenix 5/6/4, seed 42, simulator/config như A, tối đa 3 job PC và 1 native thread/job. Tái sử dụng 3 A scan30 sau kiểm manifest/hash. Ghi high trước/sau, margin, tác động action, điện/gas, ba thành phần reward, score. Đầu vào observation như A; B chỉ đổi upper target; đầu ra action theo baseline. Chưa chạy; ước tính khoảng 5–10 phút dựa các lượt scan1440 cũ, phải báo thời gian thực tế sau chạy.

Đo chính: score trung bình đều ba ca và từng ca. Điện là metric kiểm tra cơ chế; tiện nghi và giờ đầu là đánh đổi cần báo. Nếu score giảm có thực chất, không có ca xấu rõ và action có thay đổi thì trình thử dài hơn; nếu score không giảm/không đổi action thì chưa mở rộng; nếu tiện nghi tăng làm score xấu thì đề xuất bỏ. Không tự áp dụng lại ngưỡng tiện nghi 0,001 cũ để loại một bản score tốt hơn. Ba ca là sàng lọc cùng vùng, chưa phải generalization. Chờ duyệt H-026, không tự chạy B.
