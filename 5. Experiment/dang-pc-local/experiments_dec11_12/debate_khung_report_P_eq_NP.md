# Phản biện (Debate) & Hoàn thiện Khung Report Bài tập lớn — Nhóm INT3405E1_P=NP

**Ngày lập:** 10/12/2026  
**Hạn nộp Canvas:** 23:00 thứ Bảy 12/12/2026 | **Vấn đáp & nộp bản in:** thứ Tư 16/12/2026  
**Nguồn đối chiếu:** (1) Khung report hiện tại của nhóm, (2) Ghi chép nguyên văn yêu cầu từ thầy (Google Doc audio transcript), (3) Tài liệu hướng dẫn format chuẩn NeurIPS 2026 (`neurips_2026.sty`), (4) Thực trạng log thí nghiệm và kết quả mới nhất của nhóm (`0.00923 → 0.00922` & panel OOD 72 ca).

---

## 1. Tóm tắt nhanh: Khung hiện tại đang mạnh ở đâu và hổng ở đâu?

Khung của nhóm đã rất đúng hướng học thuật (cấu trúc sát bài giải nhất Round 1, có khuôn 5 bước, có mục kết quả âm và mục khai báo AI). Tuy nhiên, khi đối chiếu thẳng với **lời dặn của thầy trong audio** và **thực trạng code mới nhất**, khung đang có **5 lỗ hổng lớn**, **2 chỗ chồng chéo** và **4 bẫy format/vấn đáp** cần chốt ngay trước khi chia nhau viết.

| Hạng mục | Thực trạng trong khung hiện tại | Mức độ rủi ro | Đề xuất xử lý |
|---|---|---|---|
| **Quy chế nộp Notebook** | Chỉ ghi "link notebook và repo" | **Rất cao** (lỗi quy chế) | Thầy dặn rõ: **Notebook để PRIVATE, đính link và cấp quyền cho chị Kim Anh**. Phải thêm vào checklist nộp bài & mục Nguồn mã. |
| **Chặng tiến hóa cuối** | Dừng ở `CD_Super` (`0.00923`) | **Cao** | Bổ sung chặng `SuperV4c_C7 (0.00924)` -> truy vết phản ví dụ Singapore 4/8 -> `OverlapGuard` -> `ForecastEconomizer` + `CoolingAirflowMixin` (`StableCoolingEconomizer` / `OverlapEconomizer` = `0.00922`). |
| **Tương tác khi ghép Mixin** | Mục 8 ghi *"chưa đo tương tác mixin"* | **Cao** (bị thầy trừ điểm) | Thầy cảnh báo rất gắt việc *"ghép trick mà không giải thích được tương tác"*. Phải phân tích rõ các xung đột thật nhóm đã gặp & xử lý. |
| **Phân biệt 2 bản bằng điểm** | Chỉ nhắc lướt ở Mục 7 | **Trung bình–Cao** | Đây là câu hỏi đinh của thầy ở Day 2. Nhóm có sẵn ví dụ thật (`0.00922` Guarded vs StableCooling; `0.00949` HE vs V2Safe) để trả lời cực sắc. |
| **Chồng chéo cấu trúc** | Lặp Mục 4–5; vụn Mục 7–8–9 (~11–12 trang) | **Trung bình** | Rút gọn thân bài về **8–9 trang chuẩn NeurIPS**, gộp Mục 8+9, tách rõ vai trò Mục 4 và Mục 5. |

---

## 2. Năm chỗ SÓT quan trọng nhất (đối chiếu trực tiếp lời thầy)

### 2.1. Sót yêu cầu quy chế nộp bài của thầy
- Trong bản ghi âm thầy dặn rõ: **Notebook Kaggle phải để chế độ `Private`, đính link trong report và cấp quyền truy cập cho chị Kim Anh để chấm.**
- Khung hiện tại chưa có mục kiểm tra việc này. Cần đưa ngay vào phần "Việc cần chốt trong nhóm" và mục "Nguồn mã & Tái lập".

### 2.2. Sót chặng phát triển đắt giá nhất (`0.00923 → 0.00924 → 0.00922`)
- Khung Mục 4 & 5 đang dừng ở `CD_Super` (`0.00923`), bỏ qua toàn bộ loạt kết quả mới và câu chuyện khoa học hay nhất của nhóm:
  1. `V2CD_SuperV4c_C7` thắng local nhưng tụt public LB (`0.00923 → 0.00924`).
  2. Nhóm chủ động đi tìm phản ví dụ trên cửa sổ thời tiết Singapore 4/8, phát hiện lỗi xác nhận trễ khi tổng số người biến động chồng lấp -> tạo bản vá `OverlapGuard`.
  3. Ghép `ForecastEconomizer` (tích lạnh bằng gió ngoài khi dự báo có tải chiller) + `CoolingAirflowMixin` (tinh chỉnh áp suất quạt theo nhu cầu làm mát) -> đạt **`0.00922`** (`StableCoolingEconomizer` / `OverlapEconomizer`).
- Chuỗi này khớp **100%** triết lý chấm điểm của thầy: *Quan sát → Giả thuyết → Kết quả âm trên LB → Chẩn đoán nguyên nhân → Sửa đúng chỗ*.

### 2.3. Chưa xử lý câu hỏi "chết người" của thầy về việc ghép (merge) nhiều cải tiến
- Nguyên văn thầy nhấn mạnh: *"Bạn nào làm trick kiểu merge những kết quả tốt lại... mà không có lời giải thích rõ ràng... thì sẽ bị trừ điểm. Tại sao ghép lại? Ghép lại có khó khăn gì không? Có thêm insight gì không?"*
- Vì vậy, **tuyệt đối không để câu "chưa đo tương tác mixin" nằm trơ trọi ở Mục 8** mà không phân tích. Nhóm thực tế đã phát hiện và xử lý ít nhất **3 tương tác thực sự giữa các module** — hãy đưa thẳng vào Mục 4/5 như bằng chứng kỹ thuật sâu:
  1. `CoolingAirflowMixin` xung đột với `CleanDrift`: tinh chỉnh lưu lượng làm mát trong cửa sổ buổi chiều tạo nhiễu nhiệt làm hỏng tín hiệu rời phòng `70 W` -> buộc phải tạm ngắt trong cửa sổ `measuring_departures`.
  2. `OverlapGuard` xung đột với bộ đếm thứ cấp khi hai sự kiện rời phòng xảy ra liên tiếp trên Singapore 4/8 -> phải giữ nguyên setback cũ và bảo toàn tổng số người trước khi lọc credit.
  3. `ForecastEconomizer` khi bật không điều kiện gây lỗ trên Denver lạnh (`+7.6 kWh` quạt nhưng chỉ cứu `0.67 kWh` chiller) -> dẫn đến `DemandBackedEconomizer` / `FanAwareEconomizer`.

### 2.4. Thiếu điểm nhấn cho câu hỏi đinh của thầy: *"Hai mô hình điểm bằng nhau thì sao biết cái nào tốt hơn?"*
- Trong Day 2, thầy hỏi thẳng: *"Ngoài score có cách nào phân tích mô hình tốt hay xấu không? Nhỡ score tính sai thì sao? Hai mô hình score bằng nhau thì sao phân biệt?"*
- Nhóm có ngay **2 cặp đối chứng thật** trong lịch sử:
  - `HeatingEconomy` vs `TripleCombinedV2Safe`: cùng public LB `0.00949`, nhưng khác nhau rõ về ổn định tiện nghi và hành vi bơm/nước nóng.
  - `GuardedDepartureEconomizer` vs `StableCoolingEconomizer`: cùng public LB `0.00922`, nhưng tổng độ khó chịu có người (`occupied person-degree-hours`) giảm từ **`91.08 → 72.58`** và giảm báo giả phòng trống về `0` trên Atlanta.
- Ngoài ra, nhóm đã xây dựng **panel 72 ca OOD 2 tầng (tách riêng tập tinh chỉnh và tập kiểm chứng sạch)** — cần đặt làm tiêu mục nổi bật trong Mục 5.

### 2.5. Mục 6 (Giả thuyết bị bác bỏ) nên bổ sung các kết quả âm có chiều sâu nhất
Thầy khẳng định **có chấm kết quả âm**, miễn là giả thuyết ban đầu có lý do khoa học đáng thử. Bên cạnh bảng cũ, nên bổ sung 3 kết quả âm mới rất sắc:
1. **`DailyOccupancyFlow` (LP / đường đi ngắn nhất gán người cả ngày):** Giả thuyết hợp lý (tận dụng bảo toàn tổng số người cả ngày), nhưng thất bại nặng (`+124%` trên Denver) do sai số gán cứng lan truyền theo chuỗi thời gian.
2. **Dùng `gain0` cố định trong bộ suy luận rời phòng trên `RecoveryFloor`:** Thua `6/6` ca lạnh (`Fairbanks 1/2/4/8`, `Minneapolis 2/3`), chứng minh `gain` học online là cần thiết dù có biên kẹp.
3. **`SpatialRCGraph` (mạng nhiệt RC theo hình học `zone_map`):** Thắng sạch `2/2` trên tòa 1 tầng (`fairbanks_1: -0.09%`, `fairbanks_2: -0.45%`) và thắng trên tòa OOD nóng (`phx_961700: -0.16%`), nhưng hồi quy nhẹ (`+0.13%` đến `+0.18%`) trên 2 tòa OOD 2 tầng lạnh (`fb_961800`, `fb_962000`) -> minh họa cực rõ thách thức tổng quát hóa sang kiến trúc đa tầng.

---

## 3. Những chỗ THỪA / CHỒNG CHÉO nên rút gọn

1. **Tách vai trò giữa Mục 4 (Phương pháp) và Mục 5 (Thí nghiệm) để không lặp số liệu 2 lần:**
   - **Mục 4 (Phương pháp):** Giữ khuôn tư duy **Quan sát → Giả thuyết → Thay đổi (công thức + tên class)** cho từng cải tiến; bước "Kết quả" chỉ chốt 1 câu tóm tắt kèm tham chiếu `(xem Bảng 1, Mục 5)`.
   - **Mục 5 (Thí nghiệm):** Gom toàn bộ số liệu vào 3 khối không trùng lặp: *(a) Tiến hóa theo nhánh baseline (Local + Public LB + Sign test)*, *(b) Ablation bỏ từng mixin & phân tích tương tác*, *(c) Tổng quát hóa trên tập OOD 2 tầng giữ riêng*.
2. **Gộp Mục 7, Mục 8 và Mục 9 từ 3 mục rời thành 2 mục chắc gọn:**
   - Hiện tại Mục 7 và Mục 8 lặp lại các ý *ngày lễ, 1 seed, tham số học online trôi*, còn Mục 9 chỉ dài 3–5 câu tách riêng sẽ bị cụt trên template NeurIPS.
   - Đề xuất:
     - **Mục 7: Phân tích lỗi & Điều điểm số không đo** *(học bài giải nhất Round 1)*: phân rã score (`71%` carbon / `28%` năng lượng ở ca lạnh), Pareto dồn vào ca cực lạnh, ca lỗi `b7 Minneapolis` / `denver_blend`, và những điều metric bỏ sót (nhiệt độ tòa trống, tần suất bật/tắt AHU).
     - **Mục 8: Hạn chế, Hướng phát triển & Kết luận** (`~0.75 trang`, chốt gọn trong 1 section).

---

## 4. Khung đề xuất điều chỉnh (mục tiêu 8–9 trang thân bài chuẩn NeurIPS 2026)

| # | Mục đề xuất | Độ dài | Thay đổi so với khung cũ |
|---|---|---|---|
| – | **Abstract** | 1 đoạn | Viết cuối cùng; nêu rõ tiến trình `0.00949 → 0.00922` + phát hiện OOD. |
| 1 | **Giới thiệu** | ~1 trang | Mỗi đóng góp gắn số mục/bảng chứng minh (học bài giải nhất Round 1). |
| 2 | **Bài toán & Giao thức đánh giá** | ~1 trang | Làm rõ ranh giới **Tập Dev (tinh chỉnh)** vs **Tập OOD 2 tầng (kiểm chứng sạch)**; cách phân biệt 2 bản bằng điểm LB. |
| 3 | **Nền tảng, Nhánh Baseline & Các bài Round 1** | ~1 trang | Phả hệ nhánh baseline từ `nmindui`/`rishabh`/`arsen` (đúng yêu cầu Day 3 của thầy); giải thích rõ điểm khác biệt kỹ thuật với bài Round 1 hạng 8, 9, 12. |
| 4 | **Phương pháp** | ~2.5 trang | Cập nhật đủ tới `0.00922` (`Long Setback → HE/V2Safe → CleanDrift/CleanMax → RecoveryFloor/SuperV3 → OverlapGuard → ForecastEconomizer & CoolingAirflow`); thêm **sơ đồ khối controller tô màu phần tự làm**. |
| 5 | **Thí nghiệm, Ablation & Tổng quát hóa OOD** | ~2 trang | Bảng tiến hóa Local + LB + Sign test; bảng Ablation từng mixin **+ phân tích tương tác khi ghép**; kết quả OOD 2 tầng. |
| 6 | **Giả thuyết bị bác bỏ (Negative Results)** | ~1 trang | Bổ sung `DailyOccupancyFlow`, `gain0`, `SpatialRCGraph` OOD; mỗi dòng đều ghi rõ **vì sao giả thuyết đáng thử**. |
| 7 | **Phân tích lỗi & Điều điểm số không đo** | ~0.75 trang | Phân rã `71%` carbon / `28%` energy ở mùa lạnh; so sánh 2 bản cùng điểm `0.00922`; điểm mù của metric. |
| 8 | **Hạn chế, Hướng phát triển & Kết luận** | ~0.75 trang | Gộp Mục 8 + 9 cũ cho gọn và chắc. |
| – | **Đóng góp thành viên & Khai báo Mã nguồn / AI** *(không đánh số)* | ~0.75 trang | Đặt ngay trước `References` đúng chuẩn NeurIPS (`\section*{...}`); ghi rõ **link Notebook Private đã share chị Kim Anh**, license, phần tự viết vs dùng lại, cách dùng AI và cách thành viên tự kiểm chứng. |
| – | **Tài liệu tham khảo** | – | Chuẩn `natbib`, cỡ chữ `small` (9pt) được phép theo PDF NeurIPS. |
| A–C | **Phụ lục A, B, C** | Không giới hạn | Nhật ký nộp bài, Hướng dẫn tái lập (commit, seed, phần cứng, lệnh), Bảng số liệu chi tiết theo ca/khí hậu. |

---

## 5. Checklist kỹ thuật Format NeurIPS 2026 & Chuẩn bị Vấn đáp (tránh mất điểm oan)

### A. Kiểm tra Format LaTeX (`neurips_2026.sty` — theo PDF mẫu)
1. Dùng `\usepackage[preprint]{neurips_2026}` (hiện tên + MSSV, không dùng `final`, không để số dòng lề).
2. **Xóa hẳn** block `NeurIPS Paper Checklist` nếu không điền đủ 16 câu — tuyệt đối không để sót chữ `[TODO]` màu đỏ.
3. **Font tiếng Việt:** PDF NeurIPS cấm Type 3 bitmap font. Nếu viết tiếng Việt trên Overleaf bằng `pdflatex`, **test compile ngay hôm nay** (kiểm tra `T5` fontenc + `pdffonts` không báo Type 3) hoặc chốt dùng tiếng Anh sớm.
4. **Bảng & Hình:** Bảng dùng `booktabs`, **không kẻ dọc**, caption bảng nằm **trên bảng**; caption hình nằm **dưới hình** và phải nêu thông điệp chính; mọi hình phải đọc rõ khi **in đen-trắng** (nộp bản in ngày 16/12).
5. **Toán học:** Không dùng `$$ ... $$`; dùng `\[ ... \]` hoặc `equation`/`align`.

### B. Checklist "Sống còn" cho Vấn đáp (16/12 — 10/30 điểm)
Thầy cảnh báo sẽ hỏi xoáy tới **1–3 dòng công thức cơ bản trong codebase** và báo cáo do AI viết thô chỉ được `2/10`. Trước 16/12, mỗi thành viên phụ trách mục nào phải tự trả lời trôi chảy 4 câu sau mà không nhìn tài liệu:
1. Viết và giải thích được công thức cân bằng nhiệt 1 bước (`_step_model`) và công thức reward (`0.6 regret + 0.2 energy + 0.2 carbon`).
2. Giải thích được vì sao chọn tham số/ngưỡng cụ thể (ví dụ `HOT_WATER_ACTIVE = 326 K`, `COOLING_COP = 3.5`, `RECIRCULATION_CAP = 0.70`, `d2_coil` threshold) và điều gì xảy ra khi đổi giá trị đó.
3. Giải thích được vì sao ghép `CoolingAirflowMixin` + `CleanDrift` hay `OverlapGuard` + `SuperV4c` lại gặp xung đột và cách nhóm xử lý.
4. Chứng minh được `CleanDrift/CleanMax` xuất phát từ phân tích log nội bộ của nhóm (độc lập với 3 bài Round 1 hạng 8, 9, 12).
