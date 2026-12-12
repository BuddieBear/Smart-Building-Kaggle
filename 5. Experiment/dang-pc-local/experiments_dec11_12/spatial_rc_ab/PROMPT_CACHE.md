# Prompt Cache — SpatialRCGraph (v1 / v2 / v3) & Simulator Context

> **Mục đích:** Nạp nhanh ngữ cảnh cho phiên làm việc mới mà không cần đọc lại toàn bộ log/code.
> **Cập nhật:** 2026-12-11 11:12 (+07:00)

## 1. Môi trường & Quy ước bắt buộc
- **Python:** `C:\Users\dat\AppData\Roaming\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe`
- **Starter-kit:** `C:\Users\dat\Documents\Codex\2026-11-29\https-docs-google-com-document-d\work\starter-kit` (commit `1fb75606d12e016463fbc63de704967c5b2bf9d5`). Luôn `sys.path[:0]` thêm starter-kit & `.venv\Lib\site-packages` trước khi `import numpy` / `smart_buildings`.
- **Launcher trên Windows:** Chạy script Python trực tiếp bằng background task của hệ thống (không dùng `Start-Process` tách shell vì Windows Job Object sẽ kill khi shell đóng).
- **Baseline:** `StableCoolingEconomizer` (LB `0.00922`, SHA-256 `48959eb42a81fbe478634faab0ffcc5e5a69bcc4b36ea5f1bcf686ab77db566b`); `SCE_ArrivalCap_DualZero` (LB `0.00920`).
- **Kaggle LB (SpatialRC trên `SCE_ArrivalCap_DualZero`):** Baseline `0.00920` → v1 `0.00927` → v2 `0.00922` → v3 *(đang chạy Kaggle)*.
- **Metric cuộc thi:** `score = -mean_reward` trên `8.640` bước (5 phút/bước, seed `42`, **nhỏ hơn là tốt hơn**).
- **Lưu ý bảo mật/quyền:** Không đọc `outputs/ML-Competition/hypotheses.md`.

## 2. Bản chất vật lý Simulator (đã xác minh trực tiếp trong code)
- **Không truyền nhiệt 3D giữa các tầng:** `MultiFloorPlan` (`floor_generator.py`) xếp các tầng thành 1 lưới 2D duy nhất, ngăn cách bởi 10 hàng ô `exterior = 2.0`. `FiniteDifferenceSolver` (`finite_difference_solver.py`) ghim ô exterior ở $T_{\text{ambient}}$ và chỉ lắp ma trận dẫn nhiệt 4 hướng phẳng `(i±1, j), (i, j±1)`. `InteriorMass` chỉ là nút tụ nhiệt cục bộ 1-1 tại từng ô.
- **Liên kết giữa các tầng (nếu có):** Chỉ xảy ra gián tiếp qua HVAC nếu một AHU phục vụ phòng ở cả hai tầng (trộn `recirculation_temps`) và dùng chung `HotWaterSystem`.

## 3. Tiến hóa SpatialRCGraph (v1 → v2 → v3)
- **v1 (`SpatialRCGraphEconomizer`):** Trích đồ thị tường ngoài $w_{\text{ext}}$ và tường ngăn $W_{\text{int}}$ từ `zone_map`; RLS sai phân bậc 1 gộp toàn tòa để học $(\theta_{\text{ext}}, \theta_{\text{int}})$. Thắng 2/2 ca lạnh 1 tầng (`fairbanks_1`, `fairbanks_2`), thắng 3/6 ca OOD 2 tầng, nhưng hồi quy ở `atl_961800` (`+1.21%`) và `fb_961800` (`+0.18%`, $\theta_{\text{ext}}=0$).
- **v2 (`SpatialRCGraphV2`):** Sửa 3 lỗi vật lý trên tòa 2 tầng OOD:
  1. Bộ lọc trễ nhiệt dung tường RC bậc 1 ($\alpha_{\text{ext}}=0.05$, $\alpha_{\text{int}}=0.08$).
  2. Định danh bằng biến công cụ ngoại sinh (Instrumental Variables) loại bỏ endogeneity từ nhiễu trộn không khí `StochasticConvectionSimulator`.
  3. Bumpless transfer khi cập nhật $\theta_{\text{eff}}$.
  → Lật ngược cả 2 ca lạnh 2 tầng (`fb_962000` `-0.567%`, `fb_961800` `-0.321%`), giữ thắng `phx_961700` (`-0.121%`), `atl_962200` (`-0.085%`), giảm MAE dự báo nhiệt `-6.3%` đến `-20.4%`. Còn hồi quy `atl_961800` (`+1.62%` / `+1.39%` aligned) vì trừ `q_sp_step` vào `cd_q_cur` làm `CleanDrift` mất 131 lượt ghi nhận rời phòng (`623 → 492`).
- **v3 (`SpatialRCGraphV3` — tách CleanDrift):** Giữ nguyên SpatialRC v2 trong bộ quan sát nhiệt (`self.load`, `_mode_load`), **không** trừ `q_sp_step` khỏi `cd_q_cur` và không dịch `cd_q_prev`/`pre_event_load`. Trên `atl_961800`, `departures_credited` phục hồi `492 → 600`, tiền điện giảm xuống rẻ hơn Arm A (`$335.36` vs `$336.22`), mức chênh tụt từ `+1.62%` xuống `+0.2155%`.

## 4. Bảng tổng hợp kết quả (8.640 bước, seed 42, vs Arm A = `StableCoolingEconomizer`)

| Ca | Loại | Arm A | v1 (`% vs A`) | v2 (`% vs A`) | v3 (`% vs A`) |
|---|---|---:|---:|---:|---:|
| `fairbanks_1` | 1 tầng lạnh | `0.0412849` | `0.0412479` (`-0.0897%`) | `0.0413050` (`+0.0486%`) | `0.0412796` (`-0.0129%`) |
| `fairbanks_2` | 1 tầng lạnh | `0.0099273` | `0.0098822` (`-0.4539%`) | `0.0099593` (`+0.3230%`) | `0.0099611` (`+0.3405%`) |
| `fb_961800` | 2 tầng lạnh OOD | `0.0460256` | `0.0461100` (`+0.1833%`) | `0.0458779` (`-0.3210%`) | `0.0458496` (`-0.3823%`) |
| `fb_962000` | 2 tầng lạnh OOD | `0.0267413` | `0.0267767` (`+0.1322%`) | `0.0265897` (`-0.5670%`) | `0.0266203` (`-0.4528%`) |
| `phx_961700` | 2 tầng nóng OOD | `0.0151613` | `0.0151366` (`-0.1629%`) | `0.0151429` (`-0.1214%`) | `0.0151111` (`-0.3310%`) |
| `phx_962200` | 2 tầng nóng OOD | `0.0022848` | `0.0022765` (`-0.3622%`) | `0.0024196` (`+5.8970%`) | `0.0022733` (`-0.5059%`) |
| `atl_962200` | 2 tầng ôn hòa OOD | `0.0043549` | `0.0043529` (`-0.0467%`) | `0.0043512` (`-0.0854%`) | `-` |
| `atl_961800` | 2 tầng ôn hòa OOD | `0.0022126` | `0.0022395` (`+1.2136%`) | `0.0022485` (`+1.6236%`) / `0.0022433` (`+1.3894%`) | `0.0022174` (`+0.2155%`) |
| `denver_7` | 1 tầng mát mẻ | `0.0014375` | `-` | `0.0014378` (`+0.0196%`) | `0.0014383` (`+0.0519%`) |

## 5. Artifacts & Notebook chính
- **Notebook Kaggle v3 (khuyên dùng):** `C:/Users/dat/.gemini/antigravity/scratch/spatial_rc_ab/sce-arrivalcap-dualzero-spatialrc-v3-kaggle-submission.ipynb` (SHA-256 `4a222be8ff98dc130ec77c0e9b90a32130e9d065942f959f0868548a8f7d3d2e`)
- **Notebook Kaggle v2:** `C:/Users/dat/.gemini/antigravity/scratch/spatial_rc_ab/sce-arrivalcap-dualzero-spatialrc-kaggle-submission.ipynb` (SHA-256 `0e3ca14742906cf40fb311d32d221bb062a621a0b7903ddd88cdee31557426f5`)
- **Thư mục kết quả JSON:**
  - v1 1 tầng: `C:/Users/dat/.gemini/antigravity/scratch/spatial_rc_ab/results/summary.json`
  - v1 OOD 2 tầng: `C:/Users/dat/.gemini/antigravity/scratch/spatial_rc_ab/local_12jobs/results/local_summary.json`
  - v2 OOD 2 tầng: `C:/Users/dat/.gemini/antigravity/scratch/spatial_rc_ab/v2_ood_results/v2_summary.json`
  - v2 mát mẻ & diag: `C:/Users/dat/.gemini/antigravity/scratch/spatial_rc_ab/mild_atlanta_results/mild_summary.json`
  - v3: `C:/Users/dat/.gemini/antigravity/scratch/spatial_rc_ab/v3_results/` (`v3_summary.json`, `v3_heavy3_summary.json` — trung bình 3 ca nặng: A `0.0293094` → v2 `0.0292035` [`-0.3614%`] → **v3 `0.0291937` [`-0.3949%`]**)
  - `fairbanks_1` & `fairbanks_2` v2/v3: `C:/Users/dat/.gemini/antigravity/scratch/spatial_rc_ab/fb12_v2_v3_results/summary.json`
  - `phx_962200` v2/v3: `C:/Users/dat/.gemini/antigravity/scratch/spatial_rc_ab/phx962200_results/summary.json` (v2 `+5.8970%` do tụt `departures_credited=204`; **v3 `-0.5059%`** phục hồi `352`, thắng cả v1)
