# Rà log 8/12 — gió qua phòng không sưởi và lớp reset quạt

Nguồn mới đọc từ origin/Dung-PC, commit 9ed9228, bằng git archive, giữ nguyên checkout của nhóm.

## Dữ kiện

Code RecoveryFloor FlowPreservingReset nhân toàn bộ damper với sqrt(old/new) khi giảm áp suất quạt. Phòng có damper ở sàn 0,10 cũng được nhân. Đây là hành vi bảo toàn lưu lượng của code, chưa chứng minh lãng phí.

Trong log RecoveryFloor dùng closing comfort trên building_train_8/minneapolis_2 và 3, lần lượt 1.390 và 2.000 bước có ít nhất một phòng van sưởi đóng, damper >0,1001 và <0,9999, AHU thực sự chạy. Phép lọc ghép action i với trạng thái/reward sau action i. Tổng reward tại các bước đó chiếm 26,97% và 26,04% mất score ca, KHÔNG phải tỷ lệ có thể tiết kiệm. Phòng có thể cần làm mát. Bản đồ action dùng cùng building_train_8, đã so floor_plan/zone_map bằng nhau với fixture Minneapolis.

Nhánh Dung-PC có FlowResetIdleFixMixin trong cold_shoulder_experiments.py: tính nhiệt độ free-float, chỉ ghim damper về 0,10 khi dự báo nằm trong mục tiêu và coil không cần nhiệt. RecoveryFloor chưa chứa lớp này. Nó là một phần của V2CD_SuperV3 cùng nhiều cơ chế khác.

## Đối chứng đủ kỳ trực tiếp

direct-pairs.json lưu 4 cặp có đúng nhãn CleanDriftRecoveryFloor và V2CD_SuperV3, đều thuộc Fairbanks. B giảm score 0,0481% / 0,1501% / 0,0361% / 0,3432%. Chưa gán hiệu quả cho riêng FlowResetIdleFix. Chưa đủ 5 vùng và chưa có Minneapolis cho cặp này.

EXPERIMENT_LOG của nhánh mới báo V2CD_SuperV3 thắng RecoveryFloor 15/15, nhưng archive đã rà chỉ có 4 kết quả đơn lẻ ghi đúng policy RecoveryFloor; các ca khác có CleanDriftStaged. Cần đối chiếu baseline của từng ca trước khi trình bảng 10 cặp. Không dùng nhận định gộp trong log làm thay thế cho xác minh này.

## Bước tiếp theo

Đối chiếu free-float và trạng thái van trên cửa sổ đã chọn để phân biệt nhu cầu làm mát với việc nâng damper của phòng nhàn. Chỉ đề xuất ablation riêng khi có đủ bằng chứng và bảng đối chứng đáp ứng quy tắc repo. Không chạy simulator trong lượt rà này.
