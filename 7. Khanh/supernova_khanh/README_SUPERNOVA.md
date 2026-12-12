# SuperNova V5 (`supernova_khanh/`)

Bộ controller nâng cấp **SuperNova V5** xây dựng trên nền **`FanAwareEconomizer`** (tất cả mã nguồn, notebook và script đánh giá được cô lập hoàn toàn trong thư mục [`supernova_khanh/`](file:///g:/Ôn%20thi/Học%20máy/Bài%20tập%20lớn/supernova_khanh/)).

## 1. Kiến trúc SuperNova V5 ([`supernova_policies.py`](file:///g:/Ôn%20thi/Học%20máy/Bài%20tập%20lớn/supernova_khanh/supernova_policies.py))

1. **`SmartBoilerV5`**:
   - Siết áp suất bơm nước nóng (`PUMP_SAFETY_FACTOR = 1.005`) với phép làm tròn `np.nextafter` trong `float32` để không làm hụt lưu lượng van.
   - Bảo toàn đường setpoint mượt `_phys_water_target` của `TripleCombinedV2Safe` trong giờ làm việc bình thường (tránh thiếu nhiệt khi sưởi + làm lạnh đồng thời như trên `denver_5`), chỉ can thiệp vào 3 lỗi đã chứng minh:
     - Hủy đốt lại bình nước nóng sau 19:00 (`not now_flag and not engaged and max_c <= 1.0` → `310 K`).
     - Xả nhiệt bình an toàn 45 phút cuối ngày (`min(base_tw, t_min)`).
     - Phá ngưỡng thiếu công suất cực lạnh (`pump_p >= 11.0` hoặc `heat_damper >= 0.90` kèm thiếu hụt `>= 0.25 K` → đẩy `350 K`).
2. **`ExactRewardFloorV5`**:
   - Dùng đúng trọng số điện/gas theo từng giờ `ELEC_WEIGHT_HOURLY[0..23]` (`1.963–2.256`) thay vì hằng số `1.9`.
   - Tính trọng số tiện nghi bám sát công thức reward theo `M_occ` và **chặn sàn ở `>= 30,000 W/K`** (`max(saved_w, w_ex)`), nâng mức phạt khi thiếu nhiệt nghiêm trọng nhưng không bao giờ hạ xuống dưới `30,000 W/K`.
3. **`FastHolidayV5`**:
   - Phát hiện ngày lễ liên bang Mỹ (khi tòa nhà trống suốt đầu buổi) bằng xác suất Bayes `p_zero = (35/36)^(people * steps) < 0.001` (~20 phút thay vì 60 phút), đồng thời học thời điểm đến sớm nhất thực tế của tòa nhà để tránh ngắt nhầm.
4. **`AdaptiveHotPreCoolV5`**:
   - Mở trần tiền làm lạnh buổi sáng nóng trên `0.42 h` thích nghi theo độ quá nhiệt lúc `06:10` ngày hôm trước (đến tối đa `1.00 h`), xử lý các gai quá nhiệt `06:05` trên những tòa nhà giữ nhiệt nóng qua đêm.
5. **`CleanOccV5`**:
   - Nâng cấp zero-false-release cho CleanMax bằng loại trừ Pigeonhole: chỉ ghi nhận thêm 1 người rời đi khi còn đúng 1 zone nhiễu chưa giải phóng (`0.55..2.2` người) và toàn bộ `>= 4` zone sạch đều phẳng (`mad < 0.10`, `max < 0.22`).
6. **`DeeperEconV5` & `AggressiveSafeEconV5`** *(trong `SN_CoreV5_DeepEcon`, `SN_MaxBreakthrough`)*:
   - Mở cửa sổ xả lạnh tự do sáng sớm về `02:30` (giá điện thấp điểm + khí ngoài trời lạnh nhất) khi tải lạnh ban ngày dự báo cao (`>= 2.2`).
   - Nới điều kiện `compressor > 0.45 * fan` thay vì `1.0 * fan` (bảo toàn EMA công suất quạt thật) để tránh tự khóa economizer ở khí hậu nóng vừa.
7. **`MildColdLateBlastV5`** *(trong `SN_CoreV5_MildBlast`, `SN_MaxBreakthrough`)*:
   - Trì hoãn bật AHU buổi sáng ("late blast") **chỉ** trên các buổi sáng thường (`not _long`) lạnh vừa (`>= -10 °C`, `gap <= 4.5 K`), không đụng vào sáng thứ Hai hay cực lạnh Bắc Cực `-25 °C`.

## 2. Kết quả kiểm tra cục bộ & Những bài học âm tính (quan trọng cho báo cáo / vấn đáp)

### Kiểm tra sau bản vá cuối (`supernova_policies.py`)
- **`building_train_7/denver_5` (3 ngày = 864 bước, `task-1572`):**
  - `Base_FanAware`: `0.001259` (`g=0`)
  - `Abl_SmartBoiler`: `0.001259` (`-0.00%`, `g=0`) — triệt hoàn toàn hồi quy `+15.89%` trước đó.
  - `SN_CoreV5` & `SN_MaxBreakthrough`: `0.001251` (`-0.64%`, `g=0`).
- **Smoke test toàn bộ 8 policy (`run_supernova.py --smoke`, 50 bước × 2 ca `tr36`, `task-1579`):**
  - `16/16` job hoàn thành, `guarded == 0`, `occupancy_sha256 parity: OK`.
- **Kiểm chứng 4 notebook nộp Kaggle (`verify_submission.py`, 300 bước `building_962000/fairbanks_blend`, `task-1590`):**
  - `SN_CoreV5`, `SN_CoreV5_DeepEcon`, `SN_CoreV5_MildBlast`, `SN_MaxBreakthrough`: đều đạt `0.02828993`, `diff = 0.00e+00` so với Python module, `g = 0`, sạch AST và không chứa import nội bộ.

### Phát hiện thực nghiệm trước khi đóng gói (giá trị cho phần phân tích giới hạn trong báo cáo)
- **Thử nghiệm 7 ngày sơ bộ (phiên bản prototype `probe_v5_clean.py`):** trên `962000/fairbanks_blend` giảm `-0.66%` (`0.035559 → 0.035325`, PDH `100.7 → 98.7`), trên `961800/phoenix_blend` giảm `-3.47%` (`0.009995 → 0.009648`, PDH `0.5 → 0.2`), trên `961800/fairbanks_blend` giữ nguyên `+0.00%`.
- **Những hướng thất bại đã bác bỏ (không đưa vào bộ cuối):**
  1. Bỏ lọc nhiễu bậc 2 (`d2_h/d2_c`) trong dò occupancy ở tòa `work_occupancy = 2`: dù giới hạn oracle buổi chiều đạt `-4.3%..-6.85%`, bỏ lọc nhiễu gây `154` lần giải phóng nhầm (`+4.64%`) do nhiễu đối lưu 2D FDM; nên giữ an toàn `fp == 0`.
  2. Hạ `COMFORT_W_PER_K` xuống dưới `30,000` theo công thức lý thuyết trên tòa đông người (`961800/fairbanks_blend`): gây `+0.91%` (`PDH 44.2 → 60.7`), phải chặn sàn `>= 30,000`.
  3. Ghi đè setpoint bình nước nóng ở khí hậu sưởi+lạnh đồng thời (`denver_5`): gây `+13%..+16%` vì làm mất điều chỉnh mượt theo nhu cầu coil của `TripleCombinedV2Safe`.
  4. Late-blast không giới hạn trên tuần cực lạnh `-25 °C` (`30d fairbanks_blend`): làm tăng `+1.6%..+6.3%` do kẹt quán tính sàn bê tông sáng thứ Hai.

*Lưu ý: kết quả 30 ngày (`8,640` bước) toàn diện trên 36 ca `tr36` và 36 ca `val36` sẽ chạy trên Colab Pro để chọn và khóa ứng viên thắng cuộc khách quan.*

## 3. Hướng dẫn chạy Colab Pro (3 bước)

1. Upload [`supernova_overlay.zip`](file:///g:/Ôn%20thi/Học%20máy/Bài%20tập%20lớn/supernova_khanh/supernova_overlay.zip) (`0.75 MB`) vào Google Drive: **`MyDrive/sb_ablation/`** (cùng chỗ với `sb_colab.zip` hiện có).
2. Mở [`supernova_colab.ipynb`](file:///g:/Ôn%20thi/Học%20máy/Bài%20tập%20lớn/supernova_khanh/supernova_colab.ipynb) trên Google Colab Pro → **Runtime → Change runtime type → CPU + High-RAM**.
3. Chạy tuần tự **Ô 1 → Ô 8**:
   - **Ô 1–4**: Mount Drive, giải nén `sb_colab.zip` + phủ `supernova_overlay.zip`, smoke test 50 bước và kiểm chứng 4 notebook Kaggle.
   - **Ô 5–6 (Giai đoạn 1 — `tr36`)**: Đánh giá 5 chính sách (`Base_FanAware`, `SN_CoreV5`, `SN_CoreV5_DeepEcon`, `SN_CoreV5_MildBlast`, `SN_MaxBreakthrough`) × 36 ca × 30 ngày, tự động lưu JSON về Drive và khóa ứng viên tốt nhất vào `MyDrive/sb_ablation/supernova_winner.json`.
   - **Ô 7–8 (Giai đoạn 2 — `val36` unseen)**: Chạy `Base_SuperV3`, `Base_FanAware`, `SN_CoreV5` và winner đã khóa trên 36 ca validation chưa từng thấy, rồi tự động xuất **`MyDrive/sb_ablation/SUPERNOVA_WINNER_KAGGLE.ipynb`** sẵn sàng nộp Kaggle.
