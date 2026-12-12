# Dynamics shift: gain học được so với gain0 vật lý (11/12)

**Thiết lập.** Seed 42, 8.640 bước (30 ngày) mỗi ca, chạy trên Colab Pro 8 vCPU, tổng 240 lần, 0 lỗi.
- **36 ca tòa MỚI:** 6 tòa validation của Dũng 972800–973300 × Minneapolis/Denver/Singapore × 2 mùa.
- **12 ca tòa train:** tập con sub12 của local-test-288.

Script: `ablation_khanh/dynamics_shift.py`. Kết quả nằm trên Drive ở `sb_ablation/results_dyn`, bảng phân tích từng ca ở `ablation_khanh/dyn_parsed.json`.

**Bối cảnh.** Mỗi phòng có một phương trình cân bằng nhiệt. Hệ số `gain`, đơn vị K trên W mỗi bước, khởi đầu bằng giá trị vật lý `gain0 = dt / (3620 J/m²K × diện tích sàn)`, tức chỉ tính nhiệt dung của không khí trong phòng. Sau đó `gain` được học online trong khoảng [0,35; 3,0]×gain0. Riêng CleanMax, khi đoán số người, lại kẹp gain nó dùng vào [0,8; 1,8]×gain0.

## 1. Gain học được lệch khỏi gain0 bao nhiêu (bản Full SuperV3, cuối 30 ngày)

| | Tòa mới (912 phòng) | Tòa train (646 phòng) |
|---|---|---|
| Trung vị gain/gain0 | **0,72** | **0,68** |
| p5 – p95 | 0,39 – 0,93 | 0,41 – 1,02 |
| Tỉ lệ phòng < 0,8 | 67% | 75% |
| Tỉ lệ phòng chạm sàn 0,35 | 3,3% | 2,3% |
| Tỉ lệ phòng > 1,8 | 0% | 0% |
| Trung vị: ¼ phòng lớn nhất / ¼ phòng nhỏ nhất | 0,84 / 0,60 | 0,83 / 0,58 |

- **Gain chỉ trôi xuống, không bao giờ lên.** Mô hình "thấy" phòng chậm đổi nhiệt hơn mức vật lý thuần dự đoán, đúng như kỳ vọng: tường, đồ đạc và khối nhiệt (thermal mass) làm tăng nhiệt dung so với chỉ tính không khí.
- **Trôi mạnh nhất ở khí hậu lạnh, ít nhất ở khí hậu nóng.** Minneapolis có trung vị 0,38–0,59, Singapore 0,74–0,86. **Phòng nhỏ trôi nhiều hơn phòng lớn.**

## 2. Học gain có giúp không? Ba cách so với nhau

| Bản | Tòa mới: TB điểm | so Full | tốt hơn Full | PDH | Tòa train: TB điểm | so Full | tốt hơn Full |
|---|---|---|---|---|---|---|---|
| Full (học tự do 0,35–3,0) | 0.0085888 | | | 476 | 0.0067592 | | |
| Gain0_Fixed (không học) | 0.0085035 | **−0,99%** | 26/36 | 397 | 0.0067260 | −0,49% | 10/12 |
| **Gain_Clamp (học trong 0,8–1,8)** | **0.0084899** | **−1,15%** | **31/36** | 397 | **0.0067308** | −0,42% | **12/12** |

Tính trung bình % theo từng ca:
- Gain_Clamp trên tòa mới: trung bình −0,42%, trung vị −0,13%.
- Gain_Clamp trên tòa train: trung bình −0,58%, trung vị −0,29%.

Bỏ ca tệ nhất (973200/minneapolis, 430 PDH) thì Gain_Clamp vẫn tốt hơn Full 0,84% trên 35 ca còn lại.

Các ca lợi nhiều nhất đều là ca lạnh:

| Ca | Gain_Clamp so với Full | PDH: Full → Clamp |
|---|---|---|
| b7/minneapolis_4 | **−4,25%** | 5,35 → 0,62 |
| 973000/minneapolis | −2,68% | |
| 973200/minneapolis | −2,46% | 430 → 353 |
| 973200/denver | −2,45% | |

Điểm tệ nhất của Gain_Clamp là +0,34%, ở 2 ca Denver mùa 2.

**Hệ quả với kết luận cũ.** Ca lỗi b7/minneapolis_4 (ngày 18/5) trước đây được giải thích là do 3 mảnh LDep, DeepTank và PerAHU tương tác. Dữ liệu mới cho thấy **gốc rễ là gain bị trôi thấp**: kẹp gain lại thì ca này hết lỗi.

**Kết luận.** Mô hình học tự do bị "dynamics shift" ngược chiều: nó học một gain quá nhỏ, chạm sàn 0,35 ở một số phòng, rồi dự đoán sai khi điều kiện đổi. Ví dụ là sáng lạnh sau khi tắt sưởi qua đêm. Neo gain quanh giá trị vật lý bằng tiên nghiệm (prior) từ vật lý, tức kẹp trong [0,8; 1,8]×gain0, thì tổng quát hóa tốt hơn trên cả tòa train lẫn tòa mới.

## 3. Điểm local so với điểm LB

| Bản | LB public | Tòa mới (val36) | Tòa train (sub12) |
|---|---|---|---|
| nmindui HeatBalance | 0.00953 | 0.0088788 | 0.0069428 |
| TripleCombinedV2Safe | 0.00949 | 0.0088147 | 0.0068883 |
| V2Safe_CleanDrift | 0.00928 | 0.0087056 | 0.0069059 |
| CD_Super (SuperV3) | 0.00923 | 0.0085888 | 0.0067592 |
| OverlapEconomizer | 0.00924 | 0.0085286 (số của Dũng) | – |
| SuperV3 + GainClamp | chưa nộp | 0.0084899 | 0.0067308 |

- **val36 (tòa mới) xếp đúng thứ tự LB của cả 4 bản đầu.** Riêng sub12 (tòa train) xếp V2Safe kém hơn Triple, trong khi trên LB V2Safe tốt hơn 2,2%. Vậy đánh giá trên tòa chưa thấy đáng tin hơn đánh giá trên tòa train.
- **Chênh local ≥ 1% thì LB đi đúng chiều:**
  - V2Safe so Triple: local −1,24%, LB −2,2%.
  - SuperV3 so V2Safe: local −1,34%, LB −0,54%.
- **Chênh < 1% thì không chắc:**
  - Triple so nmindui: local −0,72%, LB −0,42%, đúng chiều.
  - OverlapEconomizer so SuperV3: local −0,70%, LB +0,11%, sai chiều nhưng chỉ lệch 1 bậc làm tròn.
  - Các bản ArrivalCap của Dũng thắng local 5/6 ca nhưng LB không đổi hoặc kém đi.
- LB làm tròn 5 chữ số, nên mỗi bậc 0.00001 tương đương khoảng 0,1%.

## 4. Notebook nộp bài

Hai notebook nằm ở `Bài tập lớn/nb_gainclamp/`. Mỗi notebook giữ nguyên notebook gốc và chỉ thêm 1 ô `GainClampMixin`:

```python
class GainClampMixin:
    GAIN_LO = 0.80
    GAIN_HI = 1.80
    def _observe(self, reading):
        super()._observe(reading)
        self.gain = np.clip(self.gain, self.GAIN_LO * self.gain0, self.GAIN_HI * self.gain0)
```

- **`V2CD_SuperV3_GainClamp - Kaggle submission.ipynb`:** đúng bản đã kiểm tra ở trên. Chạy notebook nguyên văn cho ra điểm khớp từng chữ số với `Gain_Clamp` (0.006211787481054974, ở fairbanks_1, 300 bước).
- **`SCE_ArrivalCap_DualZero_GainClamp - Kaggle submission.ipynb`:** ghép GainClamp vào bản LB tốt nhất 0.00920. Mới chạy thử là notebook chạy được, chưa đo điểm. Notebook Colab `colab_bundle/gainclamp_colab.ipynb` sẽ đo nó trên 36 ca tòa mới.
