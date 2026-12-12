# Kết quả ablation CD_Super (V2CD_SuperV3, Kaggle 0.00923), 10/12

**Thiết lập.** 12 ca lấy từ tập local-test-288 của Đăng (6 tòa train × mỗi khí hậu 2 lần, mỗi ca 1 cửa sổ 30 ngày = 8640 bước), seed 42, không ca nào bị guard. Mỗi biến thể = CD_Super bỏ đúng **một** mixin; nmindui (HeatBalanceDispatch, 0.00953) là mốc so sánh. Script: `ablation_superv3.py`; kết quả thô: `results/`. Chạy đêm 9–10/12 trên máy Khánh, 84 lần mô phỏng, khoảng 12 tiếng.

**Đọc bảng.** "% so với Full" > 0 nghĩa là bỏ mảnh đó thì điểm **tệ đi**, tức mảnh đó có ích. Dùng trung bình % theo từng ca (mỗi ca nặng như nhau); "điểm TB" thô bị các ca Fairbanks điểm cao chi phối.

## Bảng 1. Bỏ từng mảnh

| Biến thể | Điểm TB | TB % theo ca | Trung vị % | Full tốt hơn ở | Ca tệ nhất / tốt nhất khi bỏ |
|---|---|---|---|---|---|
| Full (CD_Super) | 0.0067592 | 0 | 0 | – | – |
| bỏ CleanMax (đo trôi nhiệt đoán người) | 0.0068778 | **+2.73%** | +2.04% | **12/12** | +10.3% (b4 Phoenix) / +0.4% |
| bỏ PerAHULead (bật sưởi sớm theo AHU) | 0.0067903 | +0.23% | +0.20% | 10/12 | +2.4% (b2 Minneapolis) / −3.3% (b7 Minneapolis) |
| bỏ LearnedDeparture (đoán phòng hết người) | 0.0067580 | −0.03% | +0.10% | 10/12 | +0.9% (b5 Denver) / −3.3% (b7 Minneapolis) |
| bỏ FlowResetIdleFix | 0.0067573 | −0.01% | 0.00% | 6/12 | ±0.2%, coi như nhiễu |
| bỏ DeepTank | 0.0067549 | −0.28% | 0.00% | 3/12 | +0.4% (b7 Fairbanks) / −3.8% (b7 Minneapolis) |
| nmindui (mốc) | 0.0069428 | +3.65% | +3.25% | 12/12 | +10.9% / +0.9% |

## Theo khí hậu (TB % khi bỏ)

| Khí hậu | −Flow | −LDep | −Deep | −PerAHU | −CleanMax | nmindui |
|---|---|---|---|---|---|---|
| Atlanta | 0.00 | +0.26 | 0.00 | +0.31 | +2.11 | +3.25 |
| Denver | −0.01 | +0.44 | +0.01 | +0.68 | +1.85 | +3.57 |
| Fairbanks | −0.10 | −0.01 | +0.17 | +0.59 | +1.09 | +2.19 |
| Minneapolis | +0.02 | −1.59 | −1.83 | −0.45 | +2.14 | +4.01 |
| Phoenix | +0.04 | +0.62 | 0.00 | +0.17 | +6.88 | +6.99 |
| Singapore | 0.00 | +0.08 | 0.00 | +0.06 | +2.29 | +1.91 |

## Nhận xét

1. **CleanMax gần như là toàn bộ lợi thế của CD_Super.** Bỏ nó, điểm tệ đi ở cả 12/12 ca; CD_Super hơn nmindui khoảng 3.7%, riêng CleanMax đã chiếm khoảng 2.7%. Mạnh nhất ở Phoenix (+6.9%): đoán đúng phòng trống thì khỏi làm mát vô ích.
2. **PerAHULead có ích nhỏ nhưng đều** (+0.2%, 10/12 ca), trừ một ca Minneapolis.
3. **DeepTank chỉ hoạt động khi trời lạnh**: ở Atlanta, Phoenix và Singapore bỏ đi thì kết quả *y hệt* (0.000%), tức mảnh này không bao giờ kích hoạt.
4. **FlowResetIdleFix không đo được tác dụng** trên 12 ca này (nó sửa một lỗi hiếm lúc 05:55).
5. **Ca bất thường b7/Minneapolis_4**: Full có 5.35 person-degree-hours, trong khi bỏ LDep, Deep hoặc PerAHU chỉ còn khoảng 0.3–0.8, và điểm tốt hơn khoảng 3.3–3.8%. Ba mảnh này kết hợp gây ra một lỗi ở đúng ca này. Minneapolis **không có** trong 30 kịch bản train gốc của `training_set.yaml` (chỉ 5 khí hậu; nhóm mới tự sinh vài ca Minneapolis để thử), nên đây là bằng chứng cụ thể về rủi ro khi tổng quát hóa sang khí hậu mới. Ứng viên hàng đầu cho hướng "sửa ca tệ nhất".
6. **Đánh đổi tiện nghi và năng lượng**: CD_Super dùng ít điện và gas hơn nmindui, nhưng tổng giờ-người ngoài vùng tiện nghi là 1006 so với 147 của nmindui. CD_Super tiết kiệm bằng cách chấp nhận lệch nhẹ nhưng nhiều giờ hơn.

## Giới hạn (nói rõ trong báo cáo)

- Chỉ 12 ca, 1 seed, 1 cửa sổ mỗi ca; chênh dưới khoảng 0.1% coi như nhiễu.
- Chỉ dùng 6 tòa train; chưa thử trên tòa mới (panel 6×6 validation của Dũng có).
- Bỏ một mảnh có thể làm mảnh khác hoạt động khác đi (tương tác), như ca b7/Minneapolis_4 cho thấy.

## Điều tra ca Minneapolis (chạy 10/12, 32 lần, 0 lỗi)

Bỏ một mảnh so với Full (dương nghĩa là mảnh đó giúp). PDH = person-degree-hours lúc có người.

| Ca | Full PDH | −LearnedDeparture | −DeepTank | −PerAHULead |
|---|---|---|---|---|
| b1/minneapolis_4 | 0.15 | +0.27% | 0.00% | +0.36% |
| b2/minneapolis_4 | 0.95 | +0.45% | 0.00% | +0.32% |
| b4/minneapolis_4 | 0.14 | +0.23% | 0.00% | +0.56% |
| b5/minneapolis_4 | 1.36 | +0.73% | 0.00% | +0.87% |
| b8/minneapolis_4 | 0.25 | +0.74% | 0.00% | +0.45% |
| b7/minneapolis_2 | 4.68 | −0.06% | +0.90% | +0.41% |
| **b7/minneapolis_4** | **5.35** | **−3.27%** | **−3.75%** | **−3.27%** |
| b7/minneapolis_6 | 0.42 | +1.73% | 0.00% | +0.33% |

**Kết luận.** Lỗi là **một sự cố riêng lẻ**: chỉ ở tòa 7 với thời tiết cửa sổ 4, và nằm trọn trong **một ngày** (ngày thứ 5 của tập, khoảng 18/5): Full 4.81 PDH, trong khi bỏ bất kỳ mảnh nào trong ba mảnh thì chỉ còn 0.06–0.12. Cùng thời tiết ở 5 tòa khác, và cùng tòa 7 ở 2 cửa sổ khác, đều không lỗi; ở đó LearnedDeparture và PerAHULead **có ích** (+0.2% đến +1.7%). Vì bỏ một mảnh nào trong ba cũng hết lỗi, đây là lỗi do **tương tác** giữa các mảnh (chuỗi quyết định cùng xảy ra hôm đó), không phải một mảnh sai. Bài học cho báo cáo: luật tay ghép nhiều tầng có thể sinh lỗi hiếm khó lường trước; trung bình vẫn tốt, nhưng ca xấu nhất xấu hơn.

## Bảng 2. Tổng quát hóa sang tòa nhà MỚI (Colab Pro, 10/12, 144 lần, 0 lỗi)

36 ca validation trong panel 6×6 của Dũng (`fresh_panel_dec09/manifest_6x6.json`): 6 tòa sinh mới (seed 972800–973300), chưa từng dùng để chỉnh code, × 6 thời tiết blend (Minneapolis, Denver, Singapore; mỗi nơi 2 mùa). 8640 bước, seed 42. Kiểm tra chéo: Full trên building_972800/denver_blend cho đúng 0.001374 / 0.14 PDH như kết quả V2CD_SuperV3 của Dũng.

| Biến thể | Điểm TB | TB % theo ca | Full tốt hơn ở | Trên tòa train (Bảng 1) |
|---|---|---|---|---|
| Full (CD_Super) | 0.0085888 | 0 | – | – |
| bỏ CleanMax | 0.0088730 | **+5.23%** | **36/36** | +2.73% (12/12) |
| bỏ PerAHULead | 0.0086073 | +0.45% | 31/36 | +0.23% (10/12) |
| nmindui | 0.0088788 | +5.32% | 36/36 | +3.65% (12/12) |

Theo thời tiết (TB % khi bỏ CleanMax / bỏ PerAHULead / nmindui): Denver xuân +3.7 / +1.4 / +6.6; Denver hè–thu +10.0 / +0.7 / +10.0; Minneapolis đông +1.9 / −0.1 / +2.2; Minneapolis hè +7.8 / +0.5 / +7.0; Singapore +3.8–4.1 / +0.1–0.2 / +2.9–3.4.

Theo tòa (bỏ CleanMax): từ +2.1% (972901) đến +9.2% (973300).

**Nhận xét**
1. **Không overfit vào tòa train**: trên tòa mới, CD_Super còn hơn nmindui *nhiều hơn* (+5.3% so với +3.7%), và hơn ở cả 36/36 ca.
2. **CleanMax gần như là toàn bộ lợi thế** trên tòa mới: bỏ CleanMax thì điểm TB (0.0088730) gần bằng nmindui (0.0088788). Tức là các cải tiến khác từ nmindui đến CD_Super cộng lại chỉ khoảng 0.07% trên tòa mới.
3. CleanMax giúp nhiều nhất ở **mùa chuyển tiếp hoặc hè** (+8% đến +10%): đoán đúng phòng trống thì khỏi thông gió hay làm mát vô ích. Giúp ít nhất ở **mùa đông khắc nghiệt** (+1.9%), vì khi đó phải sưởi dù phòng có người hay không.
4. PerAHULead giúp nhỏ nhưng khá đều (31/36); hại nhẹ ở Minneapolis mùa đông (−0.5% ở 2 tòa).
5. **Ca xấu nhất**: building_973200/minneapolis_blend có Full 429.6 PDH (điểm 0.0592), mọi bản đều tệ ở ca này (chênh khoảng 1%). Đây là tòa không đủ công suất sưởi cho mùa đông Minneapolis, giới hạn vật lý chứ không phải lỗi bộ điều khiển (cần kiểm tra thêm).
6. Tiện nghi: nmindui có ít PDH hơn (448 so với 476). CD_Super tiết kiệm năng lượng bằng cách chấp nhận lệch nhẹ.

## Thử sửa ca tệ nhất: giới hạn sưởi sớm tự thích nghi (10/12, kết quả ÂM)

**Chẩn đoán** (`diag_cold.py`, ghi từng bước): ở 973200/minneapolis_blend (430 PDH) và train_2/fairbanks_1 (63 PDH), khi phòng có người bị lạnh thì van sưởi khoảng 0.96, damper khoảng 0.98, nước nồi hơi 350 K (max), AHU chạy. Thiết bị đã hết công suất. Sưởi tắt hẳn khoảng 20h–03h (gas = 0), chỉ bật lại khoảng 3 h trước mở cửa vì `LEAD_MAX_HOURS = 3` cho ngày thường; khó chịu kéo từ 06h tới khoảng 13h. (AHU trong simulator chỉ làm mát: nhiệt độ cấp = min(setpoint, khí trộn), nên đặt setpoint AHU cao không giúp sưởi.)

**Bản sửa** `AdaptiveLeadCapMixin` (trong `ablation_superv3.py`, policy `Full_AdaptiveCap`): mỗi sáng, 15 phút sau mở cửa, nếu có vùng còn lạnh hơn 0.5 K dưới cận tiện nghi thì giới hạn sưởi sớm +0.5 h (tối đa 6 h); sáng không lạnh thì −0.1 h về 3 h.

| Ca | Điểm Full | Điểm bản sửa | Δ điểm | PDH Full → bản sửa |
|---|---|---|---|---|
| 973200/minneapolis_blend | 0.059213 | 0.059319 | +0.18% | 429.6 → **315.9** |
| 973300/minneapolis_blend | 0.037392 | 0.038157 | +2.05% | 10.6 → **4.4** |
| 973000/minneapolis_blend | 0.032230 | 0.032444 | +0.66% | 4.3 → 4.9 |
| train_2/fairbanks_1 | 0.020814 | 0.021101 | +1.38% | 63.3 → **40.2** |
| train_7/fairbanks_3 | 0.016161 | 0.016161 | 0.00% | không đổi |
| train_2/minneapolis_2 | 0.008428 | 0.008428 | 0.00% | không đổi |
| train_1/denver_2 | 0.006818 | 0.006818 | 0.00% | không đổi |

**Kết luận.** Sưởi sớm hơn giảm khó chịu rất mạnh (−26% đến −59% PDH ở 3/4 ca lạnh), nhưng **điểm lại tệ đi** 0.2–2%, vì tiền gas tăng nhiều hơn phần "productivity regret" giảm. Với hàm điểm của cuộc thi, để phòng lạnh vài giờ buổi sáng ở tòa thiếu công suất là lựa chọn *rẻ hơn*; giới hạn 3 h của CD_Super là hợp lý về kinh tế. Bản sửa là no-op chính xác ở các ca bình thường. Không đưa vào bản nộp; đưa vào báo cáo như một kết quả âm có giải thích (đánh đổi tiện nghi và chi phí trong hàm thưởng).
