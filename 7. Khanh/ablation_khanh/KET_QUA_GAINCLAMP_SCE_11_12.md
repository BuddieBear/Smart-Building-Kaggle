# SCE_ArrivalCap_DualZero ± GainClamp trên val36 (11/12)

**Thiết lập.** Colab Pro 8 vCPU, `gainclamp_colab.ipynb`, chạy nguyên văn notebook nộp qua `nb_panel.py`. 36 ca tòa mới (972800–973300 × Minneapolis/Denver/Singapore × 2 mùa), 8.640 bước, seed 42, 0 guarded. Log: Drive `sb_ablation/log_nb.txt`, JSON: `sb_ablation/results_nb/`.

**Kiểm tra tái lập.** SCE chạy qua `nb_panel.py` khớp đúng số Dũng lưu trong repo (commit 496e008): 972800/minneapolis_blend 0.01427989, 973000/denver_blend 0.00563357.

## Kết quả
| | SCE (LB 0.00920) | SCE + GainClamp |
|---|---|---|
| TB điểm 36 ca | 0.00855874 | **0.00845966 (−1,16%)** |
| Thắng / hòa / thua | | 27 / 1 / 8 |
| TB % theo ca, trung vị | | −0,28%, −0,13% |
| Tổng PDH | 486,6 | 429,1 |
| Minneapolis (12 ca) | | −1,61%, thắng 9/12 |
| Denver (12 ca) | | −1,75%, thắng 9/12 |
| Singapore (12 ca) | | **+0,51%**, thắng 9/12 |
| Bỏ ca 973200/minneapolis | | −0,83% |

- Lợi tập trung ở vài ca lạnh: 973200/minneapolis đóng góp 42% tổng lợi, 973300/minneapolis và 973000/minneapolis mỗi ca 21%, 973300/denver 11%.
- Hai ca tệ đi rõ, đều là sự cố tiện nghi chứ không phải năng lượng:
  - 973300/singapore_blend_2: **+8,11%**, PDH 0,01 → 10,33, regret −0,0009 → −7,11 (điện gần như không đổi: 728,9 → 728,1).
  - 973103/minneapolis_blend_2: **+3,96%**, PDH 0,07 → 4,65.
- So với GainClamp trên SuperV3 (dynamics 11/12): lợi trung bình gần như y hệt (−1,15% so với −1,16%), tức lợi **cộng thêm được** lên SCE. Nhưng ca tệ nhất trên SuperV3 chỉ +0,34%, trên SCE là +8,11% → có tương tác mới với phần làm mát của SCE (giả thuyết, chưa kiểm: `CoolingAirflowMixin` dùng `stiff = 1/gain + tie`; kẹp gain lên làm phòng "có vẻ" dễ làm mát hơn → thiếu gió lạnh ở khí hậu nóng ẩm).

## Đối chiếu quy tắc chốt trước (11/12 trưa)
| Tiêu chí | Kết quả | Đạt? |
|---|---|---|
| Tốt hơn SCE ≥ 1% | −1,16% | Đạt |
| Thắng ≥ 27/36 | 27/36 | Đạt (vừa chạm ngưỡng) |
| Không ca nào tệ hơn > 1% | +8,11% và +3,96% | **Không đạt** |
| Minneapolis không tệ đi | −1,61% | Đạt |

→ Theo quy tắc: **chưa đủ điều kiện "đáng nộp"**, xếp vào nhóm "thử, Khánh quyết".

## Bảng từng ca (sắp theo % thay đổi)
```
973300/denver_blend           -6.18%  pdh  12.33 ->   0.09
973200/minneapolis_blend      -2.54%  pdh 420.33 -> 357.67
973000/minneapolis_blend      -2.35%  pdh   7.14 ->  10.85
973200/denver_blend           -2.34%  pdh   8.03 ->   7.56
973300/minneapolis_blend      -2.00%  pdh  11.90 ->   5.30
973000/denver_blend           -1.37%  pdh   1.75 ->   1.62
972901/minneapolis_blend      -0.82%  pdh   4.84 ->   9.23
972901/denver_blend           -0.79%  pdh   6.31 ->   4.36
973200/singapore_blend_2      -0.63%  pdh   0.51 ->   0.63
973200/singapore_blend        -0.58%  pdh   0.38 ->   0.62
973000/minneapolis_blend_2    -0.56%  pdh   0.07 ->   0.08
973103/denver_blend           -0.53%  pdh   0.34 ->   0.31
973200/minneapolis_blend_2    -0.51%  pdh   0.48 ->   0.55
972800/denver_blend           -0.47%  pdh   0.21 ->   0.12
973103/minneapolis_blend      -0.30%  pdh   0.91 ->   0.99
973300/singapore_blend        -0.28%  pdh   0.01 ->   0.01
973103/singapore_blend        -0.15%  pdh   0.49 ->   0.08
973000/singapore_blend        -0.14%  pdh   0.03 ->   0.04
973000/denver_blend_2         -0.12%  pdh   0.35 ->   0.38
972800/minneapolis_blend_2    -0.11%  pdh   2.73 ->   2.72
973200/denver_blend_2         -0.07%  pdh   0.92 ->   1.01
972901/singapore_blend_2      -0.06%  pdh   0.87 ->   0.99
972901/minneapolis_blend_2    -0.05%  pdh   0.66 ->   0.60
972800/singapore_blend_2      -0.03%  pdh   0.22 ->   0.23
973000/singapore_blend_2      -0.02%  pdh   0.05 ->   0.06
973103/singapore_blend_2      -0.00%  pdh   0.46 ->   0.47
972901/denver_blend_2         -0.00%  pdh   0.94 ->   0.88
973103/denver_blend_2         +0.00%  pdh   0.05 ->   0.05
973300/minneapolis_blend_2    +0.00%  pdh   0.02 ->   0.01
972800/singapore_blend        +0.01%  pdh   0.11 ->   0.13
972901/singapore_blend        +0.10%  pdh   0.47 ->   0.61
972800/denver_blend_2         +0.14%  pdh   0.01 ->   0.01
973300/denver_blend_2         +0.16%  pdh   0.01 ->   0.01
972800/minneapolis_blend      +0.31%  pdh   2.59 ->   5.84
973103/minneapolis_blend_2    +3.96%  pdh   0.07 ->   4.65
973300/singapore_blend_2      +8.11%  pdh   0.01 ->  10.33
```
