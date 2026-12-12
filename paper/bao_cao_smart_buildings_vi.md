# Báo cáo: Điều khiển HVAC Zero-Shot dựa trên Cân bằng Nhiệt, Cảm nhận Hiện diện Hai Bộ Quan sát và Gia nhiệt Sáng Lùi pha (NeurIPS 2026 Smart Buildings Challenge)

---

## Tóm tắt (Abstract)

Việc điều khiển hệ thống sưởi, thông gió và điều hòa không khí (HVAC) trên các tòa nhà thương mại chưa từng thấy (*zero-shot*) mà không huấn luyện lại đòi hỏi khả năng nhận dạng mô hình vật lý trực tuyến, suy luận trạng thái có người với tỷ lệ dương tính giả bằng không, và sự phối hợp chặt chẽ giữa tiện nghi nhiệt và chi phí năng lượng. Xuất phát từ baseline mã nguồn mở `HeatBalanceDispatchPolicy` (Kaggle Public LB **`0.00953`**), chúng tôi xây dựng một kiến trúc điều khiển giám sát tiến hóa qua bốn cột mốc chính, đạt điểm Kaggle Public LB **`0.00916`** với phiên bản `SCE_ArrivalCap_DualZero_Preheat06` (**giảm `-3.88%`** so với baseline, không có bước lỗi fallback `guarded = 0`). Kiến trúc của chúng tôi kết hợp bốn trụ cột: (i) bộ nhớ khởi động riêng cho kỳ nghỉ dài ngày và tối ưu hóa kinh tế nhiệt/tháp giải nhiệt; (ii) bộ theo dõi hiện diện nhiệt *CleanDrift* loại bỏ phản hồi EMA và trôi tuyến tính; (iii) *ArrivalCap DualZero* phối hợp hai bộ quan sát để khóa cận trên sức chứa buổi sáng và xử lý bước chuyển chế độ 06:00 AM; và (iv) đường cong gia nhiệt sáng lùi pha dạng Pontryagin với độ dốc hằng số giúp giảm tổn thất nhiệt qua vỏ tòa nhà. Thông qua kiểm chứng dài hạn `30` ngày (`8,640` bước) trên các tòa nhà OOD chưa từng thấy và tập kiểm thử *LB-Canary* hiệu chỉnh theo thứ tự xếp hạng Kaggle, chúng tôi đồng thời phát hiện và bác bỏ hai cơ chế gây tụt điểm trên tập kiểm thử (bẫy nguội bình nước nóng `310 K` gây phạt `+0.00005` đến `+0.00006` LB và việc chia độ dốc gia nhiệt cho `lead_scale` gây phạt `+0.00002` LB), cũng như hiện tượng tương tác phi tuyến giữa kẹp độ lợi nhiệt và gia nhiệt sáng. [TODO: Cập nhật điểm Kaggle Public/Private LB của đợt nộp `v5` gồm `v12_safe`, `v12_alt60`, `v12_max`, `v11_pure`, `v10_pure` sau khi hoàn tất chấm điểm.]

---

## 1. Giới thiệu

**Bối cảnh:** Hệ thống HVAC chiếm tỷ trọng lớn trong tổng tiêu thụ điện năng và phát thải carbon của các tòa nhà thương mại. Cuộc thi **NeurIPS 2026 Smart Buildings Challenge** đặt ra bài toán phát triển một bộ điều khiển tổng quát có thể triển khai trực tiếp (*zero-shot*) lên các tòa nhà mô phỏng chưa từng thấy mà không được phép huấn luyện lại trên dữ liệu của tòa nhà kiểm thử.

**Thách thức:** Mỗi tòa nhà kiểm thử có số lượng vùng (*zone*), số cụm xử lý không khí (*AHU*), hằng số nhiệt dung, độ dẫn nhiệt vỏ tòa nhà, khí hậu và lịch trình sử dụng hoàn toàn khác nhau. Ngoài ra, cảm biến nhiệt độ phòng bị trễ một bước (`5` phút), và bộ điều khiển chỉ có cảm biến tổng số người ở cấp toàn tòa nhà chứ không có cảm biến hiện diện riêng cho từng phòng. Trong khi đó, các phép thử ngắn hạn `3–5` ngày rất dễ bị quá khớp (*overfitting*) vào thời tiết cục bộ và đảo chiều trên tập kiểm thử dài ngày.

**Đóng góp chính:**
- **Tối ưu hóa cụm thiết bị & bộ nhớ nghỉ dài ngày (`v0` $\rightarrow$ `v1`, `0.00953` $\rightarrow$ `0.00949`):** Tách riêng bộ nhớ khởi động sau cuối tuần/ngày lễ (tối đa `6 h`), thu hẹp biên tiện nghi sưởi ban ngày sau mở cửa, hạ nhiệt độ nước nóng chủ động xuống `326 K`, đặt lại áp suất tĩnh bảo toàn lưu lượng và thả trôi `5` phút cuối ngày.
- **Suy luận hiện diện nhiệt không dương tính giả (`v1` $\rightarrow$ `v2` $\rightarrow$ `v3`, `0.00949` $\rightarrow$ `0.00920`):** Thay thế ước lượng dư lượng nhiễu bằng *CleanDrift* (khử trôi tuyến tính và chặn bước nhảy HVAC) kết hợp *ArrivalCap DualZero* (giới hạn sức chứa buổi sáng hai bộ quan sát + sửa bước mù 06:00 AM) và *StableCoolingEconomizer*.
- **Gia nhiệt sáng lùi pha độ dốc hằng số (`v3` $\rightarrow$ `v4`, `0.00920` $\rightarrow$ `0.00916`):** Áp dụng `PontryaginPreheatMixin` ($K = 0.60\text{ K/h}$, $h_{\text{safe}} = 0.35\text{ h}$, không chia cho `lead_scale`) để giảm tổn thất nhiệt $U(T - T_{\text{out}})$ ở các tòa nhà lạnh/chậm mà vẫn đạt ngưỡng tiện nghi đúng giờ.
- **Kỷ luật kiểm chứng `30` ngày OOD & phân tích giả thuyết bị bác bỏ:** Thiết lập bộ kiểm thử `lb_canary_panel.json` tái tạo chính xác thứ tự xếp hạng Kaggle LB, giải mã bẫy bình nước nóng `310 K`, bẫy chia `lead_scale`, và tương tác phi tuyến `GainClamp × Preheat06`.

**Kết quả tóm tắt:** Trên bảng xếp hạng Kaggle Public LB, chuỗi cải tiến giảm điểm mất mát chuẩn hóa từ **`0.00953`** (`v0_baseline`) xuống **`0.00916`** (`v4_dualzero_preheat06`, **cải thiện `-3.88%`**), vượt toàn bộ các baseline công khai (`ctrl_y` `0.00981`, `beginner-friendly` `0.00963`, `cpu-b` `0.00953`, `alifeofvibecoder` `0.00946`). Đợt nộp `v5` (`v10_pure`–`v12_safe`/`v12_alt60`/`v12_max`) tiếp tục giảm thêm `-1.08%` trên tập `30` ngày `6-OOD` và thắng `4W/0L` trên *LB-Canary* [TODO: Chèn điểm LB chính thức của đợt `v5`].

**Công trình liên quan:** Nền tảng mô phỏng và chuẩn đánh giá của bài toán xuất phát từ *The Smart Buildings Control Suite* (`arXiv:2410.03756`) và bài báo chính thức của cuộc thi *The Smart Buildings Challenge* (`arXiv:2610.18511`). Về phương pháp, bên cạnh các hướng tiếp cận học tăng cường (RL) hoặc lai ghép mô hình học trôi nhiệt như `CtrlX`, baseline `HeatBalanceDispatchPolicy` của `nmindui` (Apache-2.0) chứng minh rằng điều khiển tối ưu giải tích dựa trên cân bằng nhiệt trực tuyến mang lại độ ổn định zero-shot vượt trội.

---

## 2. Động lực

### 2.1 Vì sao chọn Physics-based Dispatch thay vì Reinforcement Learning (RL)?

Trong môi trường *zero-shot* đa tòa nhà của NeurIPS 2026:
- **Kích thước không gian trạng thái và hành động biến thiên:** Số lượng zone và AHU thay đổi theo từng tòa nhà; mạng nơ-ron RL thuần túy gắn với vector cố định khó chuyển giao trực tiếp sang cấu trúc hình học chưa từng thấy.
- **Không được phép thăm dò trên tập kiểm thử:** Sai sót trong giai đoạn đầu khi có người sử dụng chịu mức phạt tiện nghi rất nặng ($w_c = 30{,}000\text{ W/K}$), đồng thời hệ thống có các giới hạn vật lý cứng (nhiệt độ gió thổi VAV tối đa `308.15 K`, áp suất bơm tối đa `20 bar`, độ mở van tối thiểu `0.10`).
- **Tính giải tích và khả năng kiểm soát lỗi:** Bộ điều phối dựa trên phương trình cân bằng nhiệt giải chính xác điểm làm việc tối ưu cho từng cụm AHU/VAV tại mỗi bước `5` phút với `guarded = 0`, cho phép cô lập từng cơ chế vật lý để kiểm chứng bằng ablation thay vì phụ thuộc vào hộp đen.

### 2.2 Vì sao chọn `HeatBalanceDispatchPolicy` làm baseline chính?

Trong số các baseline công khai trên Kaggle (`ctrl_y` `0.00981`, `beginner-friendly` `0.00963`, `cpu-b` `0.00953`, `alifeofvibecoder` `0.00946`), `HeatBalanceDispatchPolicy` (`0.00953`, giấy phép Apache-2.0) là nền tảng vật lý sạch và tự chứa nhất: nó mô hình hóa đúng hệ phương trình của simulator, có cơ chế bù trễ cảm biến một bước, vận hành không lỗi fallback (`guarded = 0`), và bộc lộ bốn điểm nghẽn độc lập có thể cải tiến tuần tự để vượt xa mọi baseline công khai.

### 2.3 Giả thuyết trung tâm (Central Hypothesis)

> **Giả thuyết trung tâm:** *Nếu giữ nguyên bộ điều phối cân bằng nhiệt nhận dạng vật lý trực tuyến làm xương sống, đồng thời giải quyết có hệ thống các điểm nghẽn về bộ nhớ khởi động, suy luận hiện diện, gia nhiệt sáng và ổn định độ lợi nhiệt dưới sự kiểm soát của kiểm chứng `30` ngày OOD và tập LB-Canary, bộ điều khiển sẽ đạt khả năng tổng quát hóa zero-shot vượt trội so với cả RL thuần túy lẫn các heuristic tinh chỉnh trên cửa sổ ngắn hạn.*

---

## 3. Phương pháp

**Phát biểu bài toán ngắn gọn:** Tại mỗi bước $k$ ($\Delta t = 300\text{ s}$), bộ điều khiển nhận vector quan sát $\mathbf{o}_k$ (nhiệt độ vùng trễ 1 bước $\mathbf{T}^{\text{read}}_k$, nhiệt độ ngoài trời, nhiệt độ nước nóng, lưu lượng gió cực đại, cờ lịch làm việc $\text{now}_k$, và tổng số người toàn tòa nhà $C_k$) và xuất lệnh điều khiển liên tục (nhiệt độ gió cấp, áp suất tĩnh, tỷ lệ hồi lưu, van gió VAV, van sưởi, nhiệt độ và áp suất nước nóng) cùng lệnh bật/tắt rời rạc cho từng AHU và lò hơi. Mục tiêu là cực tiểu hóa tổng chi phí điện/gas quy đổi và phạt tiện nghi nhiệt (PDH).

### 3.1 Nền: `HeatBalanceDispatchPolicy` (`nmindui`, `v0_baseline`, LB `0.00953`)

Baseline gốc [v0_baseline.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/milestones/v0_baseline.ipynb) thực hiện bốn bước tuần tự trong `_decide(obs)`:
- **Bộ quan sát RC 1 bước & bù trễ (`_step_model`, `_observe`):** Mô hình hóa từng vùng với độ lợi nhiệt trực tuyến $g_z$ và ghép nối khối nhiệt chậm $T_{\text{mass}, z}$ ($U_{\text{mass}} = 8.0\,\text{W/(m}^2\text{K)} \times \text{area}_z$, tốc độ EMA `0.022`):
  $$\hat{T}_{z, k+1} = \frac{T_{z,k} + g_z \bigl(Q_{\text{coil}, z} + G_{\text{air}, z} T_{\text{sup}, z} + U_{\text{mass}, z} T_{\text{mass}, z} + Q_{\text{load}, z}\bigr)}{1 + g_z (G_{\text{air}, z} + U_{\text{mass}, z})}$$
  Do cảm biến trễ 1 bước, bộ quan sát đối chiếu hành động `applied[-2]` để cập nhật nhiễu tải (`DISTURBANCE_RATE = 0.50`) và độ lợi (`GAIN_RATE = 0.04`), sau đó phát lại hành động `applied[-1]` để ước lượng nhiệt độ tức thời.
- **Cảm nhận hiện diện (`_sense`):** Khi $C_k$ giảm, chuẩn hóa sai số dự báo theo `70 W/người`, trừ trung vị theo AHU để khử trôi chung, thu thập mẫu chữ ký 1 người (`OCC_MIN_SAMPLES = 8`), và giải phóng vùng về dải nghỉ (`-3 K / +10 K`) khi số người rời đi đạt ngưỡng đồng đều $\lceil \text{peak} / N_z \rceil$.
- **Mục tiêu & gia nhiệt sáng tuyến tính (`_targets`):** Dùng một hệ số `lead_scale` chung ($\times 1.3$ nếu trễ $> 0.25\text{ K}$, $\times 0.96$ nếu đúng giờ) giới hạn tối đa `3.0 h` để nâng tuyến tính mục tiêu nhiệt độ trước giờ mở cửa.
- **Điều phối lưới giải tích (`_dispatch`):** Quét $9$ mức áp suất (`200–2000 Pa`) $\times$ $10$ nhiệt độ cấp (`285–305 K`) $\times$ $4$ tỷ lệ hồi lưu (`0.70, 0.50, 0.25, 0.0`) cộng trạng thái tắt, giải dạng đóng độ mở damper và công suất coil tối thiểu để cực tiểu hóa $w_e (P_{\text{fan}} + P_{\text{chiller}}) + \sum_z Q_{\text{coil}, z} + w_c \sum_z \text{miss}_z$ ($w_e = 1.9$, $\text{COP} = 3.5$, $w_c = 30{,}000\text{ W/K}$, `HOT_WATER_ACTIVE = 332 K`).

*Bốn hạn chế cốt lõi của `v0_baseline`:* (1) `lead_scale` đơn nhất bị trần `3 h` thiếu gia nhiệt sau cuối tuần và nước nóng `332 K` gây lãng phí; (2) sai số EMA bị dội lại qua nhiều bước làm nhiễu suy luận hiện diện; (3) sức chứa đồng đều $\lceil \text{peak}/N_z \rceil$ và điểm mù bước 06:00 AM bỏ lỡ nhiều phòng trống; (4) gia nhiệt tuyến tính giữ phòng ấm quá sớm làm tăng tổn thất nhiệt qua vỏ tòa nhà.

### 3.2 Plant dispatch và long-setback memory (`v1_triple_v2safe`, LB `0.00949`)

- **Cơ sở + Quan sát:** Sau cuối tuần hoặc ngày nghỉ dài, khối nhiệt tòa nhà nguội sâu hơn hẳn ngày thường, nên dùng chung `lead_scale` (trần `3 h`) khiến thứ Hai bị trễ nhiệt, trong khi nhiệt độ nước nóng `332 K` và biên sưởi cố định ban ngày gây dư thừa công suất lò hơi.
- **Giả thuyết:** Tách riêng bộ nhớ khởi động cho ngày nghỉ dài (tới `6 h`), hạ nước nóng chủ động xuống `326 K`, thu hẹp nửa biên sưởi sau mở cửa 1 giờ và phối hợp đặt lại áp suất/nước nóng bảo toàn lưu lượng sẽ cắt giảm tiêu thụ gas/điện mà không tăng PDH.
- **Thay đổi:** Kế thừa chuỗi `GroupPolicy` ([long_setback.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/selected/long_setback.ipynb), LB `0.00951`) $\rightarrow$ `HeatingEconomy` ([heat_economy.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/selected/heat_economy.ipynb), LB `0.00949`) $\rightarrow$ `FlowPreservingReset` + `ClosingDispatch` (`5` phút thả trôi cuối ngày) tạo thành [v1_triple_v2safe.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/milestones/v1_triple_v2safe.ipynb).
- **Kết quả + Kết luận:** Đạt **`0.00949`** (`-0.00004` so với `v0`), giảm PDH nền và hoàn thiện lớp điều phối cụm thiết bị sạch cho các tầng sau.

### 3.3 CleanDrift thermal occupancy tracking (`v2_v2safe_cleandrift`, LB `0.00928`)

- **Cơ sở + Quan sát:** Bộ lọc `self.load` trong `v0` dùng EMA (`DISTURBANCE_RATE = 0.50`) nên khi một người rời phòng, phần tải thay đổi bị hấp thụ dần vào `self.load` ở các bước kế tiếp (*EMA echo*), làm mờ tín hiệu bậc thang `70 W` và dễ gán nhầm sang phòng khác.
- **Giả thuyết:** Sử dụng tín hiệu tải tức thời không phản hồi EMA kết hợp khử trôi tuyến tính và chặn các bước nhảy lớn của hệ thống HVAC sẽ cho phép giải phóng các phòng thực sự trống với tỷ lệ dương tính giả gần bằng không, tạo mức giảm điểm lớn nhất.
- **Thay đổi:** Bổ sung `CleanDriftOccMixin` vào [v2_v2safe_cleandrift.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/milestones/v2_v2safe_cleandrift.ipynb): tính tải tức thời không EMA, khử xu hướng tuyến tính, chặn nhiễu bước nhảy van/coil, hiệu chỉnh chữ ký nhiệt buổi sáng + buổi chiều, và cấp tín dụng rời đi từng phần khi SNR cao.
- **Kết quả + Kết luận:** Giảm mạnh từ `0.00949` xuống **`0.00928`** (`-0.00021`), khẳng định suy luận hiện diện chính xác là đòn bẩy lớn nhất của bài toán.

### 3.4 All-weather economizer và DualZero arrival capacity (`v3_dualzero_base`, LB `0.00920`)

- **Cơ sở + Quan sát:** Khi có người đến ngay ở bước 0 của ngày làm việc (06:00 AM, `count_2 == 0`), bộ quan sát bị mù 1 bước chuyển chế độ, khiến `exp_miss > 0` kéo dài cả ngày; đồng thời ở thời tiết ôn hòa/nóng, việc giải phóng phòng và định cỡ áp suất làm mát của `v2` chưa tối ưu.
- **Giả thuyết:** Kết hợp *CleanDrift* với bộ quan sát `RoomHeatObserver` có kiểm tra độ phân tách để khóa cận trên sức chứa buổi sáng và xử lý tường minh bước 0 (`count_2 == 0`), cùng tầng *StableCoolingEconomizer*, sẽ nhân bội số ngày giải phóng chính xác với `0` dương tính giả.
- **Thay đổi:** Mở rộng qua `V2CD_SuperV3` ([cd_super.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/selected/cd_super.ipynb), LB `0.00923`) $\rightarrow$ `StableCoolingEconomizer` ([stablecoolingeconomizer.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/selected/stablecoolingeconomizer.ipynb), LB `0.00922`: `ForecastEconomizer`, `CoolingCreditEconomizer` sau `8 h` làm mát liên tục, `CoolingAirflowMixin` quét `0.5 K`) $\rightarrow$ `ArrivalCapDualZeroMixin` ([v3_dualzero_base.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/milestones/v3_dualzero_base.ipynb), `RHO_CLEAR_THR = 0.25`, `S0_SUSPECT_THR = 0.25`, `S0_MAX_SPREAD = 0.18`, sửa bước `count_2 == 0`).
- **Kết quả + Kết luận:** Đạt **`0.00920`** (`-0.00008` so với `v2`), đặt nền tảng hai bộ quan sát không dương tính giả.

### 3.5 Back-loaded Pontryagin morning preheat (`v4_dualzero_preheat06`, LB `0.00916`)

- **Cơ sở + Quan sát:** Theo nguyên lý tối ưu hóa tổn thất nhiệt vỏ $U(T_{\text{zone}} - T_{\text{out}})$, việc sưởi phòng lên gần ngưỡng tiện nghi quá sớm rồi duy trì suốt 1–2 giờ trước giờ làm việc làm tăng chênh lệch nhiệt độ với môi trường lạnh ngoài trời.
- **Giả thuyết:** Hạ thấp đường mục tiêu sưởi ở phần đầu cửa sổ gia nhiệt ($h \in (h_{\text{safe}}, 2.5]\text{ h}$) với độ dốc hằng số $K = 0.60\text{ K/h}$ (tuyệt đối không chia cho `lead_scale`) sẽ cắt giảm tổn thất nhiệt vỏ ở cả tòa nhà nhanh lẫn tòa nhà lạnh/chậm mà vẫn hội tụ kịp vào $21$ phút cuối.
- **Thay đổi:** Thêm `PontryaginPreheatMixin` vào [v4_dualzero_preheat06.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/milestones/v4_dualzero_preheat06.ipynb):
  $$\Delta T_{\text{drop}}(h) = K \cdot \min\bigl(h - h_{\text{safe}},\, 1.5\bigr), \qquad T_{\text{low}}(h) \leftarrow \max\bigl(T_{\text{comfort, low}} - 10.0,\, T_{\text{low}}(h) - \Delta T_{\text{drop}}(h)\bigr)$$
  với $K = 0.60\text{ K/h}$ và $h_{\text{safe}} = 0.35\text{ h}$.
- **Kết quả + Kết luận:** Đạt **`0.00916`** (`-0.00004` so với `v3`), là cột mốc LB cao nhất đã được xác thực.

### 3.6 Version 5 (`v10_pure` $\rightarrow$ `v12_safe` / `v12_alt60` / `v12_max`, [TODO: chờ điểm LB])

- **Cơ sở + Quan sát:** Dưới nhiễu tải ngoài dự kiến, độ lợi nhiệt nhận dạng trực tuyến `self.gain` có xu hướng bị kéo tụt xuống mức quá nhỏ (`0.35 * gain0`), khiến bộ điều phối đánh giá sai quán tính nhiệt của phòng; đồng thời các tinh chỉnh sạch ở lò hơi/bơm vẫn còn dư địa.
- **Giả thuyết:** Kẹp cận dưới `self.gain` ở mức `0.55–0.60 * gain0` (thay vì `0.80` vốn xung đột với `Preheat06`) kết hợp làm mát buổi chiều, xả nhiệt bình nước nóng ngoài giờ làm việc, `HOT_WATER_ACTIVE = 322 K`, lưới làm mát `1 K`, thu hẹp biên ban ngày `0.5 h` và định cỡ bơm `1.005x` sẽ cải thiện đồng đều trên cả khí hậu ôn hòa lẫn cực lạnh.
- **Thay đổi:** Xây dựng chuỗi thuần sạch [v10_pure.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/selected/v10_pure.ipynb) $\rightarrow$ [v11_pure.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/selected/v11_pure.ipynb) $\rightarrow$ [v12_safe.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/selected/v12_safe.ipynb) / [v12_alt60.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/selected/v12_alt60.ipynb) / [v12_max.ipynb](file:///c:/0. My files/3. Study/A, Trên lớp/1, Học máy/0. Kaggle/submissions/selected/v12_max.ipynb), loại bỏ hoàn toàn các module gây bẫy LB.
- **Kết quả + Kết luận:** Đạt `4W/0L` trên *LB-Canary* và giảm `-1.08%` trên `30` ngày `6-OOD` [TODO: Chốt phiên bản `v5` chiến thắng sau khi Kaggle chấm xong đợt cuối].

---

## 4. Thí nghiệm

### 4.1 Kết quả chính (Bảng 1)

Bảng 1 tổng hợp kết quả từ `v0_baseline` đến `v4_dualzero_preheat06` và các ứng viên `v5`, đối chiếu với bốn baseline công khai của cộng đồng (tất cả thí nghiệm nội bộ chạy với `seed = 42`, `guarded = 0`).

| Phiên bản / Baseline | Kế thừa từ | Kaggle Public LB | $\Delta$ vs `v0` | 30d `6-OOD` (PDH) | 30d `Fairbanks` (PDH) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ctrl_y` (công khai) | — | `0.00981` | `+0.00028` | — | — |
| `beginner-friendly` (công khai) | — | `0.00963` | `+0.00010` | — | — |
| `cpu-b` (công khai) | — | `0.00953` | `0.00000` | — | — |
| `alifeofvibecoder` (công khai) | — | `0.00946` | `-0.00007` | — | — |
| `v0_baseline` (`HeatBalanceDispatch`) | — | `0.00953` | — | — | — |
| `long_setback` (`GroupPolicy`) | `v0_baseline` | `0.00951` | `-0.00002` | — | — |
| `heat_economy` (`HeatingEconomy`) | `long_setback` | `0.00949` | `-0.00004` | — | — |
| `v1_triple_v2safe` | `heat_economy` | `0.00949` | `-0.00004` | — | — |
| `v2_v2safe_cleandrift` | `v1_triple_v2safe` | `0.00928` | `-0.00025` | — | — |
| `cd_super` (`V2CD_SuperV3`) | `v1_triple_v2safe` | `0.00923` | `-0.00030` | — | — |
| `stablecoolingeconomizer` | `cd_super` | `0.00922` | `-0.00031` | — | — |
| `v3_dualzero_base` | `stablecooling` | `0.00920` | `-0.00033` | `0.012071` (`17.54`) | `0.030648` (`31.81`) |
| **`v4_dualzero_preheat06`** | `v3_dualzero_base` | **`0.00916`** | **`-0.00037`** | `0.012012` (`21.81`) | `0.030615` (`39.49`) |
| `v5` ứng viên (`v12_safe`) | `v11_pure` | [TODO: LB] | [TODO: $\Delta$] | **`0.011882`** (`17.44`) | `0.030411` (`38.22`) |
| `v5` ứng viên (`v12_alt60`) | `v11_pure` | [TODO: LB] | [TODO: $\Delta$] | `0.011884` (`19.38`) | **`0.030375`** (`38.71`) |

### 4.2 Theo dõi các lần nộp (Bảng 2)

Bảng 2 ghi nhận các mốc nộp Kaggle tiêu biểu qua từng giai đoạn phát triển (cả thành công lẫn thất bại để đảm bảo tính minh bạch).

| Đợt / Notebook | Mốc cha | Kaggle Public LB | $\Delta$ vs Mốc cha | Trạng thái |
| :--- | :--- | :---: | :---: | :--- |
| `v0_baseline` $\rightarrow$ `v1_triple_v2safe` | `v0_baseline` (`0.00953`) | `0.00949` | `-0.00004` | Cột mốc `v1` |
| `v2_v2safe_cleandrift` | `v1_triple_v2safe` | `0.00928` | `-0.00021` | Cột mốc `v2` |
| `cd_super` $\rightarrow$ `stablecoolingeconomizer` | `v2_v2safe_cleandrift` | `0.00922` | `-0.00006` | Tiền thân chọn lọc |
| `superv4c_overlap_guard` / `overlap_economizer*` | `cd_super` / `stablecooling` | `0.00924–0.00925` | `+0.00001–0.00003` | Loại (overfit panel) |
| `v3_dualzero_base` | `stablecoolingeconomizer` | `0.00920` | `-0.00002` | Cột mốc `v3` |
| `dualzero_gainclamp` | `v3_dualzero_base` | `0.00919` | `-0.00001` | Thắng (giữ làm lõi `v5`) |
| `dualzero_adapt_preheat` / `preheat40_drain` | `v3_dualzero_base` | `0.00918` | `+0.00002` vs `0.00916` | Loại (preheat yếu) |
| **`v4_dualzero_preheat06`** | `v3_dualzero_base` | **`0.00916`** | **`-0.00004`** | **Cột mốc `v4` (Kỷ lục hiện tại)** |
| `v7_preheat06` / `dualzero_safestack` / `v5` / `v7` | `v4` / `adapt_preheat` | `0.00922–0.00924` | `+0.00005–0.00006` | Loại (bẫy lò hơi `310 K`) |
| Đợt cuối (`v12_safe`, `v12_alt60`, `v12_max`, `v11_pure`, `v10_pure`) | `v4_dualzero_preheat06` | [TODO: LB] | [TODO: $\Delta$] | Đang chấm / Chọn lọc |

### 4.3 Ablation và dynamics shift (Bảng 3, 4, 5)

**Bảng 3 — Ablation đơn thành phần trên Kaggle Public LB:**

| Mốc nền | Thay đổi đơn lẻ | Kaggle LB | $\Delta$ vs Nền | Kết luận |
| :--- | :--- | :---: | :---: | :--- |
| `v3_dualzero_base` (`0.00920`) | $+$ `PontryaginPreheat` ($K=0.60$, hằng) | **`0.00916`** | **`-0.00004`** | Giữ (`v4`) |
| `v3_dualzero_base` (`0.00920`) | $+$ `GainClamp` ($0.80\text{--}1.80 \times g_0$) | **`0.00919`** | **`-0.00001`** | Giữ (ổn định ID) |
| `v3_dualzero_base` (`0.00920`) | $+$ `AdaptPreheat` ($K / \text{lead\_scale}$) | `0.00918` | `+0.00002` vs `v4` | Bác bỏ |
| `v3_dualzero_base` (`0.00920`) | $+$ `DualPreheat40Drain` ($K=0.40$) | `0.00918` | `+0.00002` vs `v4` | Bác bỏ |
| `v4_dualzero_preheat06` (`0.00916`) | $+$ `PrechargeCleanHW` $+$ `StrictHoliday` | `0.00922` | `+0.00006` | Bác bỏ |
| `dualzero_adapt_preheat` (`0.00918`) | $+$ `CpuBHotWater` (`safestack`) | `0.00923` | `+0.00005` | Bác bỏ |
| `v5_precharge_clean` (`0.00924`) | $+$ `AfternoonCoolingMixin` | `0.00924` | `0.00000` | Giữ (an toàn) |

**Bảng 4 — Tương tác phi tuyến `GainClamp × Preheat06` (`30` ngày `8,640` bước, `guarded = 0`):** Khi chạy độc lập, `GAIN_LO = 0.80` giúp giảm PDH (`14.41`); nhưng khi ghép trực tiếp với `Preheat06`, PDH trên `6-OOD` vọt lên `84.31` (do tòa `973300`). Hạ `GAIN_LO` xuống `0.55–0.60` triệt tiêu hoàn toàn xung đột này (ngoài ra thử nghiệm `V8_GC_HiOnly` đạt `+0.000%`, chứng minh `100%` hiệu quả đến từ cận dưới `GAIN_LO`).

| Biến thể | `Preheat06` | `GAIN_LO` | 30d `6-OOD` (PDH) | 30d `Fairbanks` (PDH) | Nhận xét |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `v4_dualzero_preheat06` | Có | Không | `0.012012` (`21.81`) | `0.030615` (`39.49`) | Nền đối chiếu |
| `V10_Pure_GC80_NoPre` | Không | `0.80` | `0.011931` (`14.41`) | `0.030542` (`24.00`) | An toàn khi đứng riêng |
| `V10_Pure_GC80` | Có | `0.80` | `0.012232` (**`84.31`**) | `0.030470` (`36.06`) | Bùng nổ PDH (`973300`) |
| `V10_Pure_GC70` | Có | `0.70` | `0.012055` (**`52.71`**) | `0.030442` (`35.54`) | Vẫn tăng mạnh PDH |
| `V10_Pure_GC60` | Có | `0.60` | `0.011907` (`18.33`) | **`0.030438`** (`36.40`) | Điểm cân bằng tốt |
| `V11_GC_Lo55` | Có | `0.55` | **`0.011900`** (`18.45`) | `0.030460` (`36.37`) | Thấp nhất trên `6-OOD` |

**Bảng 5 — Tiến trình chuỗi thuần sạch `V10` $\rightarrow$ `V11` $\rightarrow$ `V12` (`30d` & `10d LB-Canary`):**

| Notebook (`submissions/selected/`) | 30d `6-OOD` (PDH) | 30d `Fairbanks` (PDH) | 10d `Canary` (PDH, W/L) | Kaggle LB |
| :--- | :---: | :---: | :---: | :---: |
| `v4_dualzero_preheat06` | `0.012012` (`21.81`) | `0.030615` (`39.49`) | `0.016846` (`38.87`, —) | **`0.00916`** |
| `v10_pure` | `0.011906` (`18.31`) | `0.030438` (`36.40`) | `0.016780` (`38.68`, `4W/0L`) | [TODO: Đợt #5] |
| `v11_pure` | `0.011888` (**`17.05`**) | `0.030436` (`38.09`) | `0.016755` (`37.53`, `4W/0L`) | [TODO: Đợt #4] |
| `v12_safe` | **`0.011882`** (`17.44`) | `0.030411` (`38.22`) | `0.016746` (`37.60`, `4W/0L`) | [TODO: Đợt #1] |
| `v12_alt60` | `0.011884` (`19.38`) | **`0.030375`** (`38.71`) | **`0.016743`** (`40.23`, `4W/0L`) | [TODO: Đợt #2] |
| `v12_max` | `0.011886` (`19.28`) | `0.030377` (`39.08`) | `0.016743` (`40.44`, `4W/0L`) | [TODO: Đợt #3] |

### 4.4 Kiểm chứng trên tập dữ liệu mới (validation)

Để tránh quá khớp vào tập huấn luyện gốc, toàn bộ các ứng viên cuối được kiểm chứng chéo trên ba tập chưa từng thấy (*unseen*):
- **Tập `6-OOD` (`30` ngày, `8,640` bước/tòa):** Sáu tòa nhà–thời tiết unseen (`972800`, `972901`, `973000`, `973103`, `973200`, `973300`), nơi `v12_safe` giảm `-1.077%` (`0.011882` vs `0.012012`) và hạ PDH từ `21.81` xuống `17.44`.
- **Tập `2-Fairbanks` (`30` ngày, `8,640` bước/tòa):** Kiểm thử cực lạnh (`fairbanks_1`, `fairbanks_8`), nơi `v12_alt60` đạt `0.030375` (so với `0.030615` của `v4`).
- **Hiệu chỉnh *LB-Canary* (`lb_canary_panel.json`, `2,880` bước):** Tái tạo **chính xác 100%** thứ tự xếp hạng Kaggle LB thực tế: `dualzero_safestack` (`LB 0.00923` $\rightarrow$ `0.016916`) $>$ `v3_dualzero_base` (`LB 0.00920` $\rightarrow$ `0.016872`) $>$ `dualzero_adapt_preheat` (`LB 0.00918` $\rightarrow$ `0.016860`) $>$ `v4_dualzero_preheat06` (`LB 0.00916` $\rightarrow$ `0.016846`) $>$ cả `5` notebook `v10–v12` (`0.016743–0.016780`, thắng tuyệt đối `4W/0L`).
- [TODO: Bổ sung kết quả kiểm chứng trên tòa mới hai tầng hoặc dải thời tiết mở rộng nếu giảng viên/nhóm yêu cầu thêm.]

---

## 5. Các giả thuyết bị bác bỏ

Thay vì chỉ báo cáo kết quả thắng, việc phân tích nguyên nhân vật lý của các giả thuyết thất bại giúp tránh lặp lại sai lầm:

- **Giả thuyết 1 (Bị bác bỏ) — Hạ nhiệt độ bình nước nóng xuống `310 K` khi tải thấp giúp tiết kiệm gas:** Các biến thể `CpuBHotWaterMixin` / `PrechargeCleanHotWaterMixin` kết hợp `StrictHolidayConfirm (0.50 h)` (`dualzero_safestack` `0.00923`, `v5` `0.00924`, `v7_preheat06` `0.00922`) đều tệ hơn `0.00916` từ `+0.00005` đến `+0.00006` trên LB. *Cơ chế vật lý:* Khi tắt tuần hoàn hoặc để nước nóng tụt về `310 K` trong giờ làm việc, bình chứa mất nhiệt âm thầm (*unbilled tank cooling*), dẫn tới cú nạp bù công suất lớn vào sáng hôm sau và ngắt sớm sai thời điểm vào ngày lễ/sáng lạnh.
- **Giả thuyết 2 (Bị bác bỏ) — Chia độ dốc gia nhiệt sáng $K$ cho `lead_scale` giúp bảo vệ tòa nhà chậm:** `AdaptPreheat` (`0.00918`) và `DualPreheat40Drain` (`K = 0.40`, `0.00918`) đều mất một nửa lợi ích của `v4` (`+0.00002` trên LB). *Cơ chế vật lý:* Chính các tòa nhà lạnh/chậm mới có `lead_scale` lớn; việc chia $K$ cho `lead_scale` vô tình triệt tiêu đường cong lùi pha ở đúng nơi có tổn thất nhiệt vỏ $U(T - T_{\text{out}})$ lớn nhất.
- **Giả thuyết 3 (Bị bác bỏ) — Đánh giá nhanh trên `3–5` ngày đủ để chọn mô hình:** Nhánh `OverlapEconomizer` (`0.00924–0.00925`) và `V4_All` (`0.00952`) thắng trên cửa sổ ngắn nhưng đảo chiều trên `30` ngày và LB do quá khớp vào một vài ngày thời tiết chuyển mùa.
- **Giả thuyết 4 (Bị hiệu chỉnh) — Kẹp `GAIN_LO = 0.80` luôn an toàn khi ghép với mọi nâng cấp:** Đúng khi đứng riêng (`0.00919`), nhưng khi ghép với `Preheat06` lại khóa độ lợi quá cao làm bộ điều khiển phản ứng quá chậm khi tải thay đổi đột ngột ở tòa `973300` (PDH tăng gấp `4x`), buộc phải hạ ngưỡng xuống `0.55–0.60`.

---

## 6. Hạn chế, hướng phát triển và kết luận

**Hạn chế:** (1) Mô hình RC bậc nhất gộp theo vùng chưa mô tả trực tiếp truyền nhiệt xuyên tường giữa các phòng liền kề; (2) cơ chế giải phóng phòng trống của `DualZero` phụ thuộc vào tính chính xác của cảm biến tổng số người toàn tòa nhà (tự động khóa an toàn khi cảm biến lỗi); (3) các phép thử nội bộ hiện chạy xác định tại `seed = 42` [TODO: Bổ sung kiểm tra độ lệch chuẩn đa seed nếu cần].

**Hướng phát triển:** Kết hợp bộ điều phối vật lý hiện tại với mô hình dự báo tải dư nhẹ (theo hướng lai ghép của `CtrlX`) được kiểm soát biên an toàn, đồng thời mở rộng xác thực trên dữ liệu thời tiết thực tế đa năm.

**Kết luận:** Báo cáo đã trình bày hệ thống điều khiển HVAC zero-shot dựa trên cân bằng nhiệt, nâng hiệu năng Kaggle Public LB từ **`0.00953`** lên **`0.00916`** (`v4_dualzero_preheat06`) và xác lập quy trình kiểm chứng `30` ngày OOD + *LB-Canary* chống quá khớp. [TODO: Chốt điểm Public/Private LB cuối cùng sau khi đợt `v5` hoàn tất chấm điểm.]

---

## 7. Tài liệu tham khảo (References)

- **[1]** J. Goldfeder, A. Rai, P. M. Wyder, N. Li, V. Dean, D. Vakalis, J. Lin, B. Dong, M. Rossetti, N. Kutz, S. Arisaka, J. Sipple, H. Lipson, Y. Bengio (2026). *The Smart Buildings Challenge: Learning Foundation Models for Real-World Optimization at Scale*. arXiv:2610.18511. URL: https://arxiv.org/abs/2610.18511
- **[2]** Google / `google/sbsim` (2024). *The Smart Buildings Control Suite: A Diverse Open Source Benchmark to Evaluate and Scale HVAC Control Policies for Sustainability*. arXiv:2410.03756. URL: https://arxiv.org/abs/2410.03756
- **[3]** `nmindui` (2026). *SmartBuildingbynmindui: Heat-Balance Dispatch and Thermal Occupancy Sensing (Version 2, Apache-2.0)*. Kaggle Public Notebook. [TODO: Điền URL notebook gốc của nmindui].
- **[4]** [TODO: Điền tên tác giả, tiêu đề đầy đủ và URL của bài báo tham chiếu `CtrlX` (`Ctrlx_paper.pdf`)].

---

## 8. Code, Licenses & AI Usage Declaration

- **Mã nguồn nền & Giấy phép:** Bộ điều khiển gốc kế thừa từ `HeatBalanceDispatchPolicy` của `nmindui` (giấy phép **Apache-2.0**) và bộ công cụ mô phỏng chính thức `smart-buildings-2026/starter-kit`. Toàn bộ mã nguồn thí nghiệm và các notebook được tổ chức trong thư mục dự án (`baselines/`, `submissions/milestones/`, `submissions/selected/`, `submissions/rejected/`, `experiments/`).
- **Liên kết lưu trữ & Notebook nộp bài:**
  - Repository mã nguồn: [TODO: Điền link GitHub repository chính thức của nhóm].
  - Notebook Kaggle Private đã chia sẻ cho chị Kim Anh: [TODO: Điền tên chính xác các notebook Kaggle Private đã share].
- **Khai báo sử dụng AI (AI Usage Declaration):** Trong quá trình thực hiện đồ án, nhóm có sử dụng công cụ AI (trợ lý lập trình) để hỗ trợ: (i) tái cấu trúc mã nguồn mô-đun thử nghiệm, tự động hóa chạy song song các kịch bản `30` ngày trên local/Colab; (ii) tổng hợp nhật ký thí nghiệm (`EXPERIMENT_LOG.md`), vẽ sơ đồ phả hệ (`VERSION_LINEAGE.md`) và rà soát cấu trúc trình bày báo cáo. Toàn bộ ý tưởng vật lý, giả thuyết kiểm chứng, cấu hình tham số, cũng như kết quả thực tế đều được nhóm **tự kiểm chứng độc lập** bằng công cụ `verify_kaggle_notebook.py`, kiểm tra khớp tuyệt đối mã nguồn (`diff = 0.000e+00`, `guarded = 0`), và nộp chấm điểm trực tiếp trên hệ thống Kaggle.
