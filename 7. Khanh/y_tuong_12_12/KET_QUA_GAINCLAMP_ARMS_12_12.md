# Kết quả thử nghiệm 2 nhánh sửa GainClamp trên Preheat06 (val36, 12/12)

**Thiết lập.** Colab Pro (`High-RAM`, 8 vCPU), chạy nguyên văn qua `colab_bundle/preheat06_gainclamp_arms_colab.ipynb` và `nb_panel.py` trên tập **val36** (6 tòa mới × 6 thời tiết = 36 ca, 8.640 bước, seed 42). Hoàn tất lúc **02:58 ngày 12/12/2026**, toàn bộ `36/36` ca mỗi nhánh (`0` lỗi, `guarded = 0` trên cả 4 bản = 144 lượt chạy). Toàn bộ file JSON kết quả đã lưu trong Google Drive `/content/drive/MyDrive/sb_ablation/results_nb/`. *(Ghi chú giao diện Colab: tab notebook có cảnh báo `Automatic saving failed` lúc 2:58 AM do mở đồng thời, nhưng không ảnh hưởng dữ liệu kết quả trên Drive; toàn bộ output của ô 10 đã được sao lưu nguyên văn ở Phụ lục bên dưới.)*

---

## 1. Tóm tắt điều hành & Đối chiếu 4 tiêu chí chốt trước

| Nhánh | Mean `val36` | % vs `Preheat06` | Thắng / Hòa / Thua | Trung vị ca | Tổng PDH | Minneapolis (12 ca) | Denver (12 ca) | Singapore (12 ca) | Ca tệ nhất | Guarded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `Preheat06` (base, LB 0.00916) | `0.00850392` | `0.00%` | — | `0.00%` | `495.48` | — | — | — | — | `0` |
| `Preheat06_GainClamp` | `0.00853318` | `+0.34%` | `25 / 0 / 11` | `-0.06%` | `625.87` | `+0.35%` (`8/12`) | `+0.04%` (`8/12`) | `+0.51%` (`9/12`) | `+8.11%` (`973300/singapore_blend_2`) | `0` |
| **`Preheat06_GainFloor050`** | **`0.00848606`** | **`-0.21%`** | `23 / 11 / 2` | `-0.01%` | `530.38` | `-0.15%` (`8/12`) | **`-0.72%`** (`9/12`) | `-0.04%` (`6/12`) | `+1.21%` (`973300/minneapolis_blend`) | `0` |
| **`Preheat06_GainClampOutsidePreheat`** | `0.00849101` | `-0.15%` | **`26 / 0 / 10`** | **`-0.07%`** | `577.74` | **`-0.17%`** (`8/12`) | `+0.03%` (`8/12`) | **`-0.22%`** (`10/12`) | `+5.31%` (`973300/denver_blend`) | `0` |

### Chấm theo 4 tiêu chí chốt trước (`Y_TUONG_GAINCLAMP_PREHEAT.md`)

| Tiêu chí | Ngưỡng đạt | `Preheat06_GainClamp` | `Preheat06_GainFloor050` | `Preheat06_GainClampOutsidePreheat` |
|---|---|---|---|---|
| 1. Mean `val36` ≤ `-1.00%` vs `Preheat06` | ≤ `-1.00%` | `+0.34%` (**FAIL**) | `-0.21%` (**FAIL**) | `-0.15%` (**FAIL**) |
| 2. Số ca thắng ≥ `27/36` | ≥ `27/36` | `25/36` (**FAIL**) | `23/36` (**FAIL**) | `26/36` (**FAIL**) |
| 3. Không ca nào tệ hơn `> +1.00%` | ≤ `+1.00%` | `+8.11%` (**FAIL**) | `+1.21%` (**FAIL**) | `+5.31%` (**FAIL**) |
| 4. Minneapolis không tệ đi (`<= 0.00%`) | ≤ `0.00%` | `+0.35%` (**FAIL**) | `-0.15%` (**PASS**) | `-0.17%` (**PASS**) |
| **Kết luận** | Đạt cả 4/4 | **KHÔNG NỘP** | **KHÔNG NỘP (1/4 PASS)** | **KHÔNG NỘP (1/4 PASS)** |

**Kết luận nộp bài:** Cả 2 nhánh đều **không đạt quy tắc chốt trước**. Mức cải thiện trung bình tối đa chỉ đạt `-0.21%` (`GainFloor050`) và `-0.15%` (`GainClampOutsidePreheat`), nhỏ hơn rất nhiều so với ngưỡng `>= 1.00%` để có thể dự đoán ổn định chiều tăng/giảm trên Leaderboard → **không nên nộp lên tài khoản team (`whysoez`)**.

---

## 2. Bảng 5 ca theo dõi trọng yếu

| Ca theo dõi | `Preheat06` (score / PDH) | `Preheat06_GainClamp` | `Preheat06_GainFloor050` | `Preheat06_GainClampOutsidePreheat` |
|---|---|---|---|---|
| `973300/singapore_blend_2` | `0.006005` (`0.01`) | `+8.11%` (`10.33`) | **`-0.01%` (`0.01`)** | **`-0.06%` (`0.01`)** |
| `973300/minneapolis_blend` | `0.037235` (`12.58`) | `+3.77%` (`73.31`) | `+1.21%` (`45.45`) | `+1.29%` (`39.10`) |
| `973300/denver_blend` | `0.006177` (`0.27`) | `+5.31%` (`12.17`) | **`-0.53%` (`0.08`)** | `+5.31%` (`12.17`) |
| `973000/minneapolis_blend` | `0.031406` (`8.23`) | `+0.42%` (`50.38`) | **`-1.13%` (`7.46`)** | `+0.24%` (`47.21`) |
| `973200/minneapolis_blend` | `0.058458` (`424.68`) | `-1.10%` (`431.09`) | `-0.27%` (`434.76`) | **`-1.15%` (`430.69`)** |

---

## 3. Phân tích cơ chế & Phát hiện khoa học (tài liệu cho báo cáo)

1. **Phát hiện bất ngờ ở `973300/singapore_blend_2` (`+8.11%`, PDH `0.01 -> 10.33`):**
   - Trước khi chạy thí nghiệm, giả thuyết ban đầu là kẹp `now = True` ban ngày làm hỏng phần làm mát của `973300/singapore_blend_2`.
   - Tuy nhiên, cả **`GainFloor050`** (`-0.01%`, PDH `0.01`) lẫn **`GainClampOutsidePreheat`** (`-0.06%`, PDH `0.01`) đều **chữa sạch hoàn toàn** ca này!
   - Vì `GainClampOutsidePreheat` vẫn giữ nguyên kẹp `[0.80, 1.80]` trong toàn bộ giờ tiện nghi ban ngày (`now = True`) và chỉ tắt kẹp khi `engaged and not now`, kết quả này chứng minh sự cố trên `973300/singapore_blend_2` thực chất xảy ra trong **giai đoạn tiền điều hòa trước giờ mở cửa (`engaged and not now`, pre-cooling)** khi `gain` bị ép lên `0.80 × gain0`.

2. **Vì sao `GainFloor050` sạch hơn nhưng trần lợi ích nhỏ (`-0.21%`):**
   - Hạ sàn từ `0.80` xuống `0.50 × gain0` (và bỏ chặn trên) đã triệt tiêu 4/5 ca nổ nặng của `GainClamp`: `973300/singapore_blend_2` (`+8.11% → -0.01%`), `973300/denver_blend` (`+5.31% → -0.53%`), `973103/minneapolis_blend_2` (`+3.96% → 0.00%`), và `973000/minneapolis_blend` (`+0.42% → -1.13%`, PDH giảm từ `50.38` xuống `7.46`). Chỉ còn duy nhất `973300/minneapolis_blend` dương `+1.21%` (PDH `12.58 → 45.45`).
   - Đổi lại, việc nới sàn xuống `0.50` khiến 11 ca trở thành trùng khớp (`0.00%`) với `Preheat06` và làm mất phần lớn mức tiết kiệm ở tòa nóng/lạnh chủ lực `973200/minneapolis_blend` (`-1.10% → -0.27%`).

3. **Vì sao `GainClampOutsidePreheat` vẫn nổ ở `973300/denver_blend` (`+5.31%`) và `973103/minneapolis_blend_2` (`+3.96%`):**
   - Tắt kẹp trong lúc preheat giữ nguyên được mức tiết kiệm tốt trên `973200/minneapolis_blend` (`-1.15%`) và giảm nhẹ thiệt hại ở `973300/minneapolis_blend` (`+3.77% → +1.29%`, PDH `73.31 → 39.10`).
   - Nhưng ngay khi bước vào giờ tiện nghi (`now = True`), việc bật lại kẹp `[0.80, 1.80] × gain0` vẫn khiến `dispatch` đánh giá quá cao độ nhạy nhiệt của các phòng có khối nhiệt thực sự chậm → thiếu công suất sưởi/giữ nhiệt trong giờ có người ở `973300/denver_blend` (`+5.31%`, PDH `0.27 → 12.17`) và `973103/minneapolis_blend_2` (`+3.96%`, PDH `0.07 → 4.65`).

4. **Bài học cốt lõi về tương tác `GainClamp × Preheat06`:**
   - Trên `V2CD_SuperV3` (`-1.15%`) và `SCE_ArrivalCap_DualZero` (`-1.16%`), `GainClamp` phát huy tác dụng chủ yếu nhờ kìm bớt việc sưởi quá mạnh từ sớm vào buổi sáng.
   - `Preheat06` (Pontryagin back-loaded preheat) đã tự hạ đường mục tiêu đầu sáng và dồn sưởi về 21 phút cuối, qua đó **tự thu hồi phần lãng phí buổi sáng này** (giảm `val36` của `SCE_ArrivalCap_DualZero` từ `0.00855874` xuống `0.00850392`, LB `0.00920 → 0.00916`).
   - Do không còn nhiều phần dư sưởi sớm để cắt, khi ghép thêm `GainClamp` (hoặc các biến thể nới lỏng `GainFloor050` / `GainClampOutsidePreheat`) lên `Preheat06`, trần lợi ích còn lại chỉ quanh `-0.2%`, không đủ bù cho rủi ro thiếu công suất ở các tòa có khối nhiệt lớn như `973300` và `973103`.

---

## 4. Khuyến nghị hành động cho sáng 12/12

1. **Không nộp** `Preheat06_GainFloor050` hay `Preheat06_GainClampOutsidePreheat` lên tài khoản team (`whysoez`).
2. **Giữ toàn bộ 5 lượt nộp mới sau 7h sáng 12/12** cho những hướng đã/đang chứng minh được lợi thế rõ ràng hơn `Preheat06` (`0.00916`): trước mắt kiểm tra kết quả LB của **`V7Preheat06`** (đã nộp 23:11 ngày 11/12) và đối chiếu nếu cần kiểm chứng trên `val36`.
3. **Đưa phát hiện vào báo cáo (`sec5ii` / `sec7`):** chuỗi thí nghiệm `GainClamp → GainFloor050 / GainClampOutsidePreheat` trên `Preheat06` là một ablation âm rất đẹp để giải thích vì sao `GainClamp` cộng tốt lên `SuperV3` (`-1.15%`) và `SCE` (`-1.16%`) nhưng bão hòa khi gặp `Preheat06`.

---

## Phụ lục: Output nguyên văn của Cell 10 trên Colab

```text
36/36 cases complete for ['Preheat06', 'Preheat06_GainClamp', 'Preheat06_GainFloor050', 'Preheat06_GainClampOutsidePreheat'] (8640 steps)
Preheat06                          mean 0.00850392   +0.00% vs Preheat06; per-case mean  +0.00% median  +0.00%; better in 0/36; PDH   495.48; guarded 0
Preheat06_GainClamp                mean 0.00853318   +0.34% vs Preheat06; per-case mean  +0.33% median  -0.06%; better in 25/36; PDH   625.87; guarded 0
Preheat06_GainFloor050             mean 0.00848606   -0.21% vs Preheat06; per-case mean  -0.19% median  -0.01%; better in 23/36; PDH   530.38; guarded 0
Preheat06_GainClampOutsidePreheat  mean 0.00849101   -0.15% vs Preheat06; per-case mean  +0.01% median  -0.07%; better in 26/36; PDH   577.74; guarded 0
Loaded results from /content/drive/MyDrive/sb_ablation/results_nb (val36, 8640 steps): Preheat06=36/36

==============================================================================
Preheat06_GainClamp vs Preheat06  (36/36 cases)
==============================================================================
Mean score: Preheat06=0.00850392 -> Preheat06_GainClamp=0.00853318 (+0.34%)
Per-case %: mean +0.33%, median -0.06%
Win / Tie / Loss: 25 / 0 / 11 (out of 36)
Total PDH: Preheat06=495.48 -> Preheat06_GainClamp=625.87 (+130.40)
Total guarded: Preheat06=0 -> Preheat06_GainClamp=0

Climate breakdown:
  minneapolis  (12 cases):  +0.35% mean, wins 8/12
  denver       (12 cases):  +0.04% mean, wins 8/12
  singapore    (12 cases):  +0.51% mean, wins 9/12

Top 5 best cases:
  973200/denver_blend             -1.90%  pdh  11.56 ->   9.14
  973200/minneapolis_blend        -1.10%  pdh 424.68 -> 431.09
  972901/minneapolis_blend        -1.05%  pdh  12.28 ->   9.40
  973000/denver_blend             -1.02%  pdh   1.91 ->   1.62
  972901/denver_blend             -0.94%  pdh   6.58 ->   4.48

Top 5 worst cases:
  973300/singapore_blend_2        +8.11%  pdh   0.01 ->  10.33
  973300/denver_blend             +5.31%  pdh   0.27 ->  12.17
  973103/minneapolis_blend_2      +3.96%  pdh   0.07 ->   4.65
  973300/minneapolis_blend        +3.77%  pdh  12.58 ->  73.31
  973000/minneapolis_blend        +0.42%  pdh   8.23 ->  50.38

4 Locked Submission Criteria (Y_TUONG_GAINCLAMP_PREHEAT.md):
  1. val36 mean <= -1.00%    :   +0.34%  -> FAIL
  2. wins >= 27/36           : 25/36     -> FAIL
  3. worst case <= +1.00%    :   +8.11% (973300/singapore_blend_2) -> FAIL
  4. minneapolis <= 0.00%    :  +0.35%  -> FAIL
  OVERALL VERDICT            : FAIL (do not submit)

All cases (sorted by % change):
  973200/denver_blend              -1.90%  score 0.01034293 -> 0.01014679  pdh  11.56 ->   9.14
  973200/minneapolis_blend         -1.10%  score 0.05845770 -> 0.05781255  pdh 424.68 -> 431.09
  972901/minneapolis_blend         -1.05%  score 0.02402985 -> 0.02377803  pdh  12.28 ->   9.40
  973000/denver_blend              -1.02%  score 0.00560175 -> 0.00554461  pdh   1.91 ->   1.62
  972901/denver_blend              -0.94%  score 0.00438600 -> 0.00434475  pdh   6.58 ->   4.48
  973200/singapore_blend_2         -0.63%  score 0.00765726 -> 0.00760920  pdh   0.51 ->   0.63
  973200/singapore_blend           -0.58%  score 0.00899859 -> 0.00894668  pdh   0.38 ->   0.62
  973000/minneapolis_blend_2       -0.56%  score 0.00324743 -> 0.00322940  pdh   0.07 ->   0.07
  973200/minneapolis_blend_2       -0.50%  score 0.00403541 -> 0.00401523  pdh   0.49 ->   0.56
  972800/denver_blend              -0.45%  score 0.00136571 -> 0.00135957  pdh   0.16 ->   0.13
  973103/minneapolis_blend         -0.33%  score 0.01098407 -> 0.01094801  pdh   0.92 ->   1.01
  973300/singapore_blend           -0.28%  score 0.00712499 -> 0.00710509  pdh   0.01 ->   0.01
  973200/denver_blend_2            -0.27%  score 0.00387104 -> 0.00386068  pdh   0.93 ->   1.01
  973103/denver_blend              -0.23%  score 0.00130893 -> 0.00130596  pdh   0.32 ->   0.30
  973103/singapore_blend           -0.15%  score 0.00432933 -> 0.00432265  pdh   0.49 ->   0.08
  973000/singapore_blend           -0.14%  score 0.00680351 -> 0.00679421  pdh   0.03 ->   0.04
  972800/minneapolis_blend_2       -0.11%  score 0.00261834 -> 0.00261533  pdh   2.73 ->   2.72
  972901/singapore_blend_2         -0.06%  score 0.00409101 -> 0.00408865  pdh   0.87 ->   0.99
  972901/minneapolis_blend_2       -0.06%  score 0.00218218 -> 0.00218096  pdh   0.66 ->   0.60
  973000/denver_blend_2            -0.05%  score 0.00295359 -> 0.00295225  pdh   0.35 ->   0.37
  973300/minneapolis_blend_2       -0.04%  score 0.00288351 -> 0.00288245  pdh   0.02 ->   0.01
  972800/singapore_blend_2         -0.03%  score 0.00431136 -> 0.00431021  pdh   0.22 ->   0.23
  973000/singapore_blend_2         -0.02%  score 0.00589942 -> 0.00589834  pdh   0.05 ->   0.06
  973103/singapore_blend_2         -0.00%  score 0.00383577 -> 0.00383560  pdh   0.46 ->   0.47
  973103/denver_blend_2            -0.00%  score 0.00181565 -> 0.00181564  pdh   0.05 ->   0.05
  972800/singapore_blend           +0.01%  score 0.00493203 -> 0.00493247  pdh   0.11 ->   0.13
  972901/denver_blend_2            +0.05%  score 0.00183219 -> 0.00183311  pdh   0.96 ->   0.86
  972901/singapore_blend           +0.10%  score 0.00473878 -> 0.00474362  pdh   0.47 ->   0.61
  973300/denver_blend_2            +0.11%  score 0.00213887 -> 0.00214124  pdh   0.01 ->   0.01
  972800/denver_blend_2            +0.14%  score 0.00188764 -> 0.00189025  pdh   0.01 ->   0.01
  972800/minneapolis_blend         +0.23%  score 0.01432792 -> 0.01436109  pdh   6.02 ->   7.72
  973000/minneapolis_blend         +0.42%  score 0.03140605 -> 0.03153683  pdh   8.23 ->  50.38
  973300/minneapolis_blend         +3.77%  score 0.03723475 -> 0.03863812  pdh  12.58 ->  73.31
  973103/minneapolis_blend_2       +3.96%  score 0.00232553 -> 0.00241752  pdh   0.07 ->   4.65
  973300/denver_blend              +5.31%  score 0.00617744 -> 0.00650554  pdh   0.27 ->  12.17
  973300/singapore_blend_2         +8.11%  score 0.00600454 -> 0.00649170  pdh   0.01 ->  10.33

==============================================================================
Preheat06_GainFloor050 vs Preheat06  (36/36 cases)
==============================================================================
Mean score: Preheat06=0.00850392 -> Preheat06_GainFloor050=0.00848606 (-0.21%)
Per-case %: mean -0.19%, median -0.01%
Win / Tie / Loss: 23 / 11 / 2 (out of 36)
Total PDH: Preheat06=495.48 -> Preheat06_GainFloor050=530.38 (+34.90)
Total guarded: Preheat06=0 -> Preheat06_GainFloor050=0

Climate breakdown:
  minneapolis  (12 cases):  -0.15% mean, wins 8/12
  denver       (12 cases):  -0.72% mean, wins 9/12
  singapore    (12 cases):  -0.04% mean, wins 6/12

Top 5 best cases:
  973200/denver_blend             -1.65%  pdh  11.56 ->  10.34
  973000/minneapolis_blend        -1.13%  pdh   8.23 ->   7.46
  972901/denver_blend             -0.92%  pdh   6.58 ->   5.57
  973000/denver_blend             -0.81%  pdh   1.91 ->   3.01
  972901/minneapolis_blend        -0.72%  pdh  12.28 ->   7.31

Top 5 worst cases:
  973300/minneapolis_blend        +1.21%  pdh  12.58 ->  45.45
  973000/minneapolis_blend_2      +0.00%  pdh   0.07 ->   0.07
  973300/denver_blend_2           +0.00%  pdh   0.01 ->   0.01
  973103/singapore_blend_2        +0.00%  pdh   0.46 ->   0.46
  973103/denver_blend_2           +0.00%  pdh   0.05 ->   0.05

4 Locked Submission Criteria (Y_TUONG_GAINCLAMP_PREHEAT.md):
  1. val36 mean <= -1.00%    :   -0.21%  -> FAIL
  2. wins >= 27/36           : 23/36     -> FAIL
  3. worst case <= +1.00%    :   +1.21% (973300/minneapolis_blend) -> FAIL
  4. minneapolis <= 0.00%    :  -0.15%  -> PASS
  OVERALL VERDICT            : FAIL (do not submit)

All cases (sorted by % change):
  973200/denver_blend              -1.65%  score 0.01034293 -> 0.01017247  pdh  11.56 ->  10.34
  973000/minneapolis_blend         -1.13%  score 0.03140605 -> 0.03105203  pdh   8.23 ->   7.46
  972901/denver_blend              -0.92%  score 0.00438600 -> 0.00434575  pdh   6.58 ->   5.57
  973000/denver_blend              -0.81%  score 0.00560175 -> 0.00555635  pdh   1.91 ->   3.01
  972901/minneapolis_blend         -0.72%  score 0.02402985 -> 0.02385766  pdh  12.28 ->   7.31
  973300/denver_blend              -0.53%  score 0.00617744 -> 0.00614495  pdh   0.27 ->   0.08
  973200/denver_blend_2            -0.42%  score 0.00387104 -> 0.00385490  pdh   0.93 ->   0.83
  973200/minneapolis_blend_2       -0.39%  score 0.00403541 -> 0.00401952  pdh   0.49 ->   0.38
  972800/denver_blend              -0.27%  score 0.00136571 -> 0.00136196  pdh   0.16 ->   0.15
  973200/minneapolis_blend         -0.27%  score 0.05845770 -> 0.05829797  pdh 424.68 -> 434.76
  972800/minneapolis_blend         -0.25%  score 0.01432792 -> 0.01429200  pdh   6.02 ->   5.30
  973200/singapore_blend_2         -0.18%  score 0.00765726 -> 0.00764324  pdh   0.51 ->   0.55
  973000/denver_blend_2            -0.15%  score 0.00295359 -> 0.00294913  pdh   0.35 ->   0.38
  973200/singapore_blend           -0.13%  score 0.00899859 -> 0.00898698  pdh   0.38 ->   0.42
  973103/minneapolis_blend         -0.11%  score 0.01098407 -> 0.01097217  pdh   0.92 ->   0.78
  973103/denver_blend              -0.06%  score 0.00130893 -> 0.00130812  pdh   0.32 ->   0.31
  973300/singapore_blend           -0.06%  score 0.00712499 -> 0.00712077  pdh   0.01 ->   0.00
  972901/denver_blend_2            -0.01%  score 0.00183219 -> 0.00183203  pdh   0.96 ->   0.95
  973300/singapore_blend_2         -0.01%  score 0.00600454 -> 0.00600414  pdh   0.01 ->   0.01
  972901/minneapolis_blend_2       -0.00%  score 0.00218218 -> 0.00218211  pdh   0.66 ->   0.66
  972901/singapore_blend_2         -0.00%  score 0.00409101 -> 0.00409092  pdh   0.87 ->   0.87
  972901/singapore_blend           -0.00%  score 0.00473878 -> 0.00473868  pdh   0.47 ->   0.48
  973300/minneapolis_blend_2       -0.00%  score 0.00288351 -> 0.00288351  pdh   0.02 ->   0.02
  972800/singapore_blend           +0.00%  score 0.00493203 -> 0.00493203  pdh   0.11 ->   0.11
  972800/minneapolis_blend_2       +0.00%  score 0.00261834 -> 0.00261834  pdh   2.73 ->   2.73
  972800/denver_blend_2            +0.00%  score 0.00188764 -> 0.00188764  pdh   0.01 ->   0.01
  972800/singapore_blend_2         +0.00%  score 0.00431136 -> 0.00431136  pdh   0.22 ->   0.22
  973000/singapore_blend           +0.00%  score 0.00680351 -> 0.00680351  pdh   0.03 ->   0.03
  973000/singapore_blend_2         +0.00%  score 0.00589942 -> 0.00589942  pdh   0.05 ->   0.05
  973103/singapore_blend           +0.00%  score 0.00432933 -> 0.00432933  pdh   0.49 ->   0.49
  973103/minneapolis_blend_2       +0.00%  score 0.00232553 -> 0.00232553  pdh   0.07 ->   0.07
  973103/denver_blend_2            +0.00%  score 0.00181565 -> 0.00181565  pdh   0.05 ->   0.05
  973103/singapore_blend_2         +0.00%  score 0.00383577 -> 0.00383577  pdh   0.46 ->   0.46
  973300/denver_blend_2            +0.00%  score 0.00213887 -> 0.00213887  pdh   0.01 ->   0.01
  973000/minneapolis_blend_2       +0.00%  score 0.00324743 -> 0.00324743  pdh   0.07 ->   0.07
  973300/minneapolis_blend         +1.21%  score 0.03723475 -> 0.03768598  pdh  12.58 ->  45.45

==============================================================================
Preheat06_GainClampOutsidePreheat vs Preheat06  (36/36 cases)
==============================================================================
Mean score: Preheat06=0.00850392 -> Preheat06_GainClampOutsidePreheat=0.00849101 (-0.15%)
Per-case %: mean +0.01%, median -0.07%
Win / Tie / Loss: 26 / 0 / 10 (out of 36)
Total PDH: Preheat06=495.48 -> Preheat06_GainClampOutsidePreheat=577.74 (+82.26)
Total guarded: Preheat06=0 -> Preheat06_GainClampOutsidePreheat=0

Climate breakdown:
  minneapolis  (12 cases):  -0.17% mean, wins 8/12
  denver       (12 cases):  +0.03% mean, wins 8/12
  singapore    (12 cases):  -0.22% mean, wins 10/12

Top 5 best cases:
  973200/denver_blend             -1.89%  pdh  11.56 ->   9.19
  973200/minneapolis_blend        -1.15%  pdh 424.68 -> 430.69
  972901/minneapolis_blend        -1.06%  pdh  12.28 ->   9.38
  973000/denver_blend             -1.03%  pdh   1.91 ->   1.62
  972901/denver_blend             -1.00%  pdh   6.58 ->   4.47

Top 5 worst cases:
  973300/denver_blend             +5.31%  pdh   0.27 ->  12.17
  973103/minneapolis_blend_2      +3.96%  pdh   0.07 ->   4.65
  973300/minneapolis_blend        +1.29%  pdh  12.58 ->  39.10
  973000/minneapolis_blend        +0.24%  pdh   8.23 ->  47.21
  972800/minneapolis_blend        +0.22%  pdh   6.02 ->   7.72

4 Locked Submission Criteria (Y_TUONG_GAINCLAMP_PREHEAT.md):
  1. val36 mean <= -1.00%    :   -0.15%  -> FAIL
  2. wins >= 27/36           : 26/36     -> FAIL
  3. worst case <= +1.00%    :   +5.31% (973300/denver_blend) -> FAIL
  4. minneapolis <= 0.00%    :  -0.17%  -> PASS
  OVERALL VERDICT            : FAIL (do not submit)

All cases (sorted by % change):
  973200/denver_blend              -1.89%  score 0.01034293 -> 0.01014790  pdh  11.56 ->   9.19
  973200/minneapolis_blend         -1.15%  score 0.05845770 -> 0.05778371  pdh 424.68 -> 430.69
  972901/minneapolis_blend         -1.06%  score 0.02402985 -> 0.02377517  pdh  12.28 ->   9.38
  973000/denver_blend              -1.03%  score 0.00560175 -> 0.00554382  pdh   1.91 ->   1.62
  972901/denver_blend              -1.00%  score 0.00438600 -> 0.00434195  pdh   6.58 ->   4.47
  973200/singapore_blend_2         -0.67%  score 0.00765726 -> 0.00760600  pdh   0.51 ->   0.64
  973200/singapore_blend           -0.60%  score 0.00899859 -> 0.00894424  pdh   0.38 ->   0.61
  973000/minneapolis_blend_2       -0.56%  score 0.00324743 -> 0.00322940  pdh   0.07 ->   0.07
  973200/minneapolis_blend_2       -0.50%  score 0.00403541 -> 0.00401521  pdh   0.49 ->   0.56
  972800/denver_blend              -0.47%  score 0.00136571 -> 0.00135936  pdh   0.16 ->   0.12
  973103/minneapolis_blend         -0.34%  score 0.01098407 -> 0.01094718  pdh   0.92 ->   1.01
  973200/denver_blend_2            -0.32%  score 0.00387104 -> 0.00385880  pdh   0.93 ->   1.01
  973300/singapore_blend           -0.28%  score 0.00712499 -> 0.00710512  pdh   0.01 ->   0.01
  973103/denver_blend              -0.26%  score 0.00130893 -> 0.00130559  pdh   0.32 ->   0.30
  973000/singapore_blend           -0.17%  score 0.00680351 -> 0.00679207  pdh   0.03 ->   0.04
  973103/singapore_blend           -0.15%  score 0.00432933 -> 0.00432265  pdh   0.49 ->   0.08
  972800/minneapolis_blend_2       -0.11%  score 0.00261834 -> 0.00261533  pdh   2.73 ->   2.72
  972901/singapore_blend_2         -0.07%  score 0.00409101 -> 0.00408831  pdh   0.87 ->   0.99
  973300/singapore_blend_2         -0.06%  score 0.00600454 -> 0.00600070  pdh   0.01 ->   0.01
  973000/singapore_blend_2         -0.06%  score 0.00589942 -> 0.00589587  pdh   0.05 ->   0.06
  972901/minneapolis_blend_2       -0.06%  score 0.00218218 -> 0.00218094  pdh   0.66 ->   0.60
  973000/denver_blend_2            -0.05%  score 0.00295359 -> 0.00295219  pdh   0.35 ->   0.37
  973300/minneapolis_blend_2       -0.04%  score 0.00288351 -> 0.00288245  pdh   0.02 ->   0.01
  972800/singapore_blend_2         -0.03%  score 0.00431136 -> 0.00431021  pdh   0.22 ->   0.23
  973103/singapore_blend_2         -0.00%  score 0.00383577 -> 0.00383560  pdh   0.46 ->   0.47
  973103/denver_blend_2            -0.00%  score 0.00181565 -> 0.00181563  pdh   0.05 ->   0.05
  972800/singapore_blend           +0.01%  score 0.00493203 -> 0.00493242  pdh   0.11 ->   0.13
  972901/denver_blend_2            +0.06%  score 0.00183219 -> 0.00183333  pdh   0.96 ->   0.86
  972901/singapore_blend           +0.08%  score 0.00473878 -> 0.00474270  pdh   0.47 ->   0.60
  973300/denver_blend_2            +0.11%  score 0.00213887 -> 0.00214119  pdh   0.01 ->   0.01
  972800/denver_blend_2            +0.14%  score 0.00188764 -> 0.00189025  pdh   0.01 ->   0.01
  972800/minneapolis_blend         +0.22%  score 0.01432792 -> 0.01435997  pdh   6.02 ->   7.72
  973000/minneapolis_blend         +0.24%  score 0.03140605 -> 0.03148288  pdh   8.23 ->  47.21
  973300/minneapolis_blend         +1.29%  score 0.03723475 -> 0.03771539  pdh  12.58 ->  39.10
  973103/minneapolis_blend_2       +3.96%  score 0.00232553 -> 0.00241756  pdh   0.07 ->   4.65
  973300/denver_blend              +5.31%  score 0.00617744 -> 0.00650537  pdh   0.27 ->  12.17

==============================================================================
Key watch-cases (% vs Preheat06 and PDH)
==============================================================================
  973300/singapore_blend_2     | Preheat06=0.006005(pdh=0.01) | Preheat06_GainClamp=+8.11%(pdh=10.33) | Preheat06_GainFloor050=-0.01%(pdh=0.01) | Preheat06_GainClampOutsidePreheat=-0.06%(pdh=0.01)
  973300/minneapolis_blend     | Preheat06=0.037235(pdh=12.58) | Preheat06_GainClamp=+3.77%(pdh=73.31) | Preheat06_GainFloor050=+1.21%(pdh=45.45) | Preheat06_GainClampOutsidePreheat=+1.29%(pdh=39.10)
  973300/denver_blend          | Preheat06=0.006177(pdh=0.27) | Preheat06_GainClamp=+5.31%(pdh=12.17) | Preheat06_GainFloor050=-0.53%(pdh=0.08) | Preheat06_GainClampOutsidePreheat=+5.31%(pdh=12.17)
  973000/minneapolis_blend     | Preheat06=0.031406(pdh=8.23) | Preheat06_GainClamp=+0.42%(pdh=50.38) | Preheat06_GainFloor050=-1.13%(pdh=7.46) | Preheat06_GainClampOutsidePreheat=+0.24%(pdh=47.21)
  973200/minneapolis_blend     | Preheat06=0.058458(pdh=424.68) | Preheat06_GainClamp=-1.10%(pdh=431.09) | Preheat06_GainFloor050=-0.27%(pdh=434.76) | Preheat06_GainClampOutsidePreheat=-1.15%(pdh=430.69)
```
