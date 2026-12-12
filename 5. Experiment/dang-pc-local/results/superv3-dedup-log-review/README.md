# Rà trùng trên SuperV3 và sửa đối chứng Minneapolis

## Phiên bản

`cd-super.ipynb`, `V2CD_SuperV3_Kaggle.ipynb` và [notebook nguồn của Dung-PC tại 9ed9228](https://github.com/BuddieBear/Smart-Building-Kaggle/blob/9ed9228cc84ad6c6646e97c2eb3232f0667fe0eb/3.%20Our%20Solutions/V2CD_SuperV3%20-%20Kaggle%20submission.ipynb) có 5 cell code trùng từng byte sau chuẩn hóa xuống dòng, kể cả gateway. SHA-256 controller là `1280cd1a8ff73f223605add25968b3d0bd234bd1db925d7a26855614c74e44bc`. `RecoveryFloor_ClosingComfort_Kaggle.ipynb` và `v2safe-clean-h021 (1).ipynb` có code và controller khác. ClosingComfort giữ ngưỡng tiện nghi trong 5 phút cuối, còn RecoveryFloor gốc nhả yêu cầu điều hòa trong đoạn này.

## Kho đã rà

Quét JSON được Git lưu trong `5. Experiment` trên [Dang-PC cfeb378](https://github.com/BuddieBear/Smart-Building-Kaggle/tree/cfeb378/5.%20Experiment) và [Dung-PC 9ed9228](https://github.com/BuddieBear/Smart-Building-Kaggle/tree/9ed9228cc84ad6c6646e97c2eb3232f0667fe0eb/5.%20Experiment). Lọc bản ghi JSON có scenario, policy, score hữu hạn và trường `steps=8640`. Có 236 file trên Dang-PC và 577 trên Dung-PC, còn 573 bản ghi theo nội dung sau khi bỏ bản sao. Dung-PC có 15 kết quả SuperV3 theo bộ lọc này, Dang-PC chưa có bản ghi mang đúng nhãn đó. Bộ lọc không đếm các tệp báo cáo có schema khác hoặc kết quả local ngoài Git. Các bản ghi chung scenario vẫn cần kiểm tra cấu hình trước khi tính A/B.

[Phần task 2514/2527/2537 trên Dung-PC](https://github.com/BuddieBear/Smart-Building-Kaggle/blob/9ed9228cc84ad6c6646e97c2eb3232f0667fe0eb/5.%20Experiment/EXPERIMENT_LOG.md#L1402) đã thử 10 hướng trên SuperV3, 6 ca × 1.440 bước, thuộc 4 vùng Fairbanks, Denver, Phoenix, Singapore. Chưa thấy log gốc của các hướng này trong hai cây Git. Các số dưới đây là số sàng lọc được ghi trong sổ thí nghiệm, quy về B−A.

| Hướng | Kết quả đã ghi |
|---|---|
| D1, dùng occupancy thật để nhả phòng buổi chiều | Score tổng tăng 0,63%; Fairbanks 8 tăng 7,82%. Đây là chẩn đoán dùng trạng thái thật. |
| D6, so lại chi phí khi làm mát và sưởi bù | Score tổng giảm khoảng 0,02%; Denver 3 giảm 0,35%. |
| D5, đổi giờ xả bồn theo điều kiện | Gần hòa; bản xả sớm D5B làm score tăng khoảng 0,14%. |
| D4, đổi cách tăng sưởi cuối cửa sổ chuẩn bị | Score tổng tăng khoảng 0,02%; Denver 3 giảm 0,33%. |
| D3, bật tắt gió theo nhịp ngắn | Score tăng ở 6/6 ca. |

SuperV3 đã có FlowResetIdleFix và các điều chỉnh làm mát Hot_WarmMargin/Hot_LatePreCool. Kho Dang-PC cũng có H-027 hoãn làm mát trước giờ sưởi và X-18 ObservationGuard đã thử. Không trình lại các hướng này như ý tưởng mới. Chưa tìm được thay đổi riêng có cặp đúng trên SuperV3 đủ sáu vùng và đạt mức giảm 0,3%.

## Đối chứng đã xác minh từ mã chạy

Runner lưu RecoveryFloor nguyên bản vào closing arm B trước khi sửa arm A. SHA-256 của source cell đã thực thi lần lượt là `5ff9b451…` (RecoveryFloor), `eb9ac36a…` (ClosingComfort) và `1280cd1a…` (SuperV3). Bảng ghi 16/17 và ví dụ bật sớm 10 phút ở Minneapolis 2 trước đây đã so với ClosingComfort ở hai ca Minneapolis.

| Vùng | Ca thắng / tổng | Score giảm so với RecoveryFloor |
|---|---:|---:|
| Fairbanks | 4/4 | 0,1370% |
| Denver | 2/2 | 0,9087% |
| Atlanta | 2/2 | 0,3381% |
| Phoenix | 5/5 | 0,5193% |
| Singapore | 2/2 | 0,3676% |
| Minneapolis | 2/2 | 0,1335% |

SuperV3 giảm score từ 0,01109875 xuống 0,01106850, tương đương 0,272518% trên 17 ca. Nếu mỗi vùng cùng trọng số, mức giảm là 0,284992%; bỏ ca đóng góp tuyệt đối lớn nhất còn 0,224471%. Trong 15 ca ở GitHub có 11 A tái sử dụng Staged theo điều kiện tương đương đã kiểm. Minneapolis 2 giảm 0,0700%, Minneapolis 3 giảm 0,2902%. [15 ca](../log-review-20261208/superv3-provenance.json) · [Minneapolis 2](../superv3-minneapolis2/comparison.json) · [Minneapolis 3](../superv3-minneapolis3/comparison.json) · [Script kiểm tra](verify_comparison.py).

## Trần lưu lượng gió

Đếm một bước nếu có ít nhất một AHU đạt 20 m³/s (dung sai 0,000001). Hai ca SuperV3 Minneapolis có 0/17.280 bước chạm trần, đỉnh lần lượt 11,529 và 8,660 m³/s. CleanDrift trên 20 ca thuộc năm vùng chính cũng có 0/172.800 bước. Từng dòng AHU khớp timestamp reward. Gác hướng xử lý lưu lượng bị cắt tại trần trên các log này. [Bảng theo ca](ahu-cap.csv).
