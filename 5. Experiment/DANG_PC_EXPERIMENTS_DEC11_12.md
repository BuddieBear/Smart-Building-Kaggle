# Nhật ký Thực nghiệm Cá nhân — Nhánh `Dang-PC` (10–12/12/2026)

Tổng hợp toàn bộ các nhánh thử nghiệm, chẩn đoán (exploration & exploitation) và các notebook Kaggle (kể cả bản nộp ở tài khoản phụ) chạy trên máy local của Đăng.

---

## 1. Nhánh `SpatialRCGraph` (nền `SCE_ArrivalCap_DualZero`, LB `0.00920`)
- **Kết quả LB Kaggle:** `v1` = `0.00927`, `v2` = `0.00922`, `v3` = `0.00922` (so với nền `0.00920`).
- **Kết luận:** Không vượt `0.00920`, đưa vào Mục 6 (Giả thuyết bị bác bỏ).
- **Dữ liệu & notebook:** `5. Experiment/dang-pc-local/experiments_dec11_12/spatial_rc_ab/` và `3. Our Solutions/dang-pc-submissions/`.

---

## 2. Nhánh Exploration bị bác bỏ (chứng minh sạch bằng định lượng cho Mục 6)

| Thử nghiệm | Nền so sánh | Phạm vi chạy | Kết quả chính | File kết quả |
|---|---|---|---|---|
| **`SignedACIMixin`** (Adaptive Conformal Inference có dấu) | `Preheat06` | 4 OOD × 1.440 bước | `+0.334%` agg (`1W/3L`), tệ `b961800_fairbanks` (`+0.658%`) & `b973200_singapore` (`+0.324%`) | `aci_ab/aci_5day_ood_results.json` |
| **Morning Vacant-Room Oracle** (trần lý thuyết Set-Transformer buổi sáng) | `Preheat06` | 3 OOD × 1.440 bước (Colab) | `B_Selective`: `+2.99% / +6.20% / +14.12%`; `C_Full`: `+6.38% / +10.60% / +24.08%` (`0W/3L`) | `diagnostics_and_exploration/` |
| **Top-k Multi-Leave & `t+1/t+2` `tier=0` CleanMax** | `V5PrechargeClean` | 4 OOD × 1.440 bước | `Top-k` chỉ kích hoạt `1/2/1/0` lần; `t+1` đúng `0/9` (`665` FP), `t+2` đúng `0/4` (`0.0 kWh`) | `diagnostics_and_exploration/shadow_*.json` |
| **Online Hankel-DMDc / Koopman** | `V5PrechargeClean` | 4 OOD × 2.880 bước | Thua `4/4` tòa ở mọi chân trời dự báo `H = 6, 12, 24` (`0.23–0.38 K -> 0.35–0.60 K` tại `H=6`) | `diagnostics_and_exploration/hankel_dmdc_results.json` |
| **Expected-Regret Soft-Setback** | `Preheat06` | 4 OOD × 1.440 bước | Phòng ứng viên buổi chiều vẫn còn `41%–84%` người thật → phạt tiện nghi kỳ vọng gấp `~50x` tiền năng lượng tiết kiệm | `diagnostics_and_exploration/soft_setback_gap_check.json` |
| **Passive 2-Node Gray-Box `M2_v2_AdaptivePreheat`** | `Preheat06` | 2 OOD × 8.640 bước (30 ngày) | Open-loop thắng `4/4` Hr1 RMSE & F1 (`0.02–0.74 -> 0.64–0.86`), nhưng closed-loop A/B thua `2/2` (`973300_minn +0.103%`, `973000_den +0.238%`) | `m2_v2_ab/results/batch1_pc_8640.json` |
| **`RegimeHBD_Full`** (đủ 23 hằng số `mild/cold` tại `-16 °C`, bỏ `MarkerHBD`) | `Preheat06` | 8 tòa (`6-OOD + 2-FB`) × 8.640 bước | 5 ngày `-3.494%`, nhưng 30 ngày tệ đi **`+0.628%`** (`6-OOD +1.034%`, `973300_minn` nổ regret `7.4 -> 36.4`, `RegSum 60.28`) | `v5_micro_screen/p06_regimehbd_30d.json` |

---

## 3. Sàng lọc 5 ngày trên `V5PrechargeClean` (`V5_Base = 0.009301`, `6-OOD × 1.440 bước`)
- Các ứng viên vượt mốc (`dAgg <= -0.10%`, `dAvg <= -0.03%`, `G = 0`):
  - `C15_GainClamp_075_200`: `0.009253` (`-0.513%` agg / `-0.289%` avg, `5W/1T/0L`, `RegSum 0.281`) — thực hiện trên Colab trong mẻ `C09–C16`.
  - `C18_Preheat_095_S20`: `0.009271` (`-0.322%` / `-0.131%`, `3W/3T/0L`).
  - `C19_Preheat_095_Cap20`: `0.009274` (`-0.286%` / `-0.110%`, `2W/3T/1L`).
  - `C17_Preheat_110_S25`: `0.009279` (`-0.238%` / `-0.176%`, `3W/3T/0L`).
  - `C03_Preheat_095_S25`: `0.009278` (`-0.253%` / `-0.085%`, `1W/3T/2L`).
- Lưu trữ tại: `v5_micro_screen/v5_16batch_pc_5day.json`, `v5_batch3_pc_5day.json`, `v5_log_exploits_5day_ood.json`, `v5_micro_5day_ood.json`.

---

## 4. Thực nghiệm trên nền `SCE_ArrivalCap_DualZero_Preheat06` (`LB 0.00916`)

### 4.1. Sàng lọc 16 ý tưởng `D01–D16` (5 ngày × `6-OOD`, `P06_Base = 0.009322`)
- **9/16 hướng** vượt mốc 5 ngày (`D01, D02, D03, D04, D06, D07, D08, D09, D12`) và toàn bộ 9 hướng được chạy kiểm chứng đủ **30 ngày (`8.640` bước) trên cả 8 tòa (`6-OOD + fairbanks_1 + fairbanks_8`)**.
- **Phát hiện quan trọng (Ảo ảnh 5 ngày):** Trên `973300_minn`, 5 ngày đầu `reg = 0.073`, nhưng 30 ngày `reg = 7.407`. Toàn bộ các bản `GainClamp` (`D01, D02, D03`) và `Preheat` gắt (`D04, D08`) đều thắng ở 5 ngày nhưng nổ regret trên `973300_minn` ở tuần 2–4 (`reg 7.4 -> 16.2–35.7`) khi chạy đủ 30 ngày.

### 4.2. Các biến thể thắng thật ở 30 ngày (`8.640` bước, `G = 0`)

| Biến thể | Bộ tòa | `Mean` vs `P06_Base` | `dAgg%` / `dAvg%` | W/T/L | `RegSum` | File kết quả |
|---|---|---|---|---|---|---|
| **`D12_MaxMargin_040`** (`MAX_MARGIN = 0.40`) | 8 tòa (`6-OOD + 2-FB`) | `0.016641` vs `0.016663` | **`-0.132%` / `-0.071%`** | **`6/2/0`** | `14.828` | `p06_winners_30day_rest.json` |
| **`D09_GainRate_0025`** (`GAIN_RATE = 0.025`) | 8 tòa (`6-OOD + 2-FB`) | `0.016646` vs `0.016663` | **`-0.097%` / `-0.080%`** | `6/0/2` | `14.877` | `p06_winners_30day_rest.json` |
| **`P06_RegimeHBD_ObsOnly`** (7 hằng số quan sát/biên/nước/điện chuyển tại `-16 °C`) | 8 tòa (`6-OOD + 2-FB`) | `0.016582` vs `0.016663` | **`-0.485%` / `-0.381%`** | `5/0/3` | `26.159` | `p06_regimehbd_30d.json` |
| **`Combo_MM040_GR0025`** | 4 tòa (`973300, 972800, 973200, fb8`) | `0.020102` vs `0.020151` | **`-0.241%` / `-0.272%`** | **`4/0/0`** | `9.561` | `p06_combos_rem2_30d.json` |
| **`Combo_GR0025_RegimeObs`** | 4 tòa (`973300, 972800, 973200, fb8`) | `0.020039` vs `0.020151` | **`-0.554%` / `-0.410%`** | `3/0/1` | `17.765` | `p06_combos_rem2_30d.json` |
| **`Combo_ALL3`** | 4 tòa (`973300, 972800, 973200, fb8`) | `0.020039` vs `0.020151` | **`-0.554%` / `-0.410%`** | `3/0/1` | `17.765` | `p06_all3_30d.json` |

---

## 5. Danh sách Notebook Kaggle đã lưu tại `3. Our Solutions/dang-pc-submissions/`
Bao gồm toàn bộ notebook của Đăng (cả các bản nộp trên tài khoản phụ):
- `SCE_ArrivalCap_DualZero_Preheat06_GainClamp.ipynb`
- `SCE_ArrivalCap_DualZero_Preheat06_MaxMargin040.ipynb`
- `SCE_ArrivalCap_DualZero_Preheat06_GainRate0025.ipynb`
- `SCE_ArrivalCap_DualZero_Preheat06_RegimeHBD_Full.ipynb`
- `SCE_ArrivalCap_DualZero_Preheat06_RegimeHBD_ObsOnly.ipynb`
- `SCE_ArrivalCap_DualZero_Preheat06_Combo_ALL3.ipynb`
- `SCE_ArrivalCap_DualZero_Preheat06_Combo_MM040_GR0025.ipynb`
- `SCE_ArrivalCap_DualZero_Preheat06_Combo_MM040_RegimeObs.ipynb`
- `SCE_ArrivalCap_DualZero_Preheat06_Combo_GR0025_RegimeObs.ipynb`
- Các notebook `SpatialRCGraph` (`v1`, `v2`, `v3`).
