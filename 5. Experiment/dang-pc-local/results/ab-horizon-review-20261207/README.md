# Thời gian cần để đánh giá cải tiến A/B

Phân tích **chỉ từ log đã có**, không chạy simulator. Có 48 cặp A/B hợp lệ: 33 cặp đủ 8.640 bước (H-021: 20, H-025: 3, X-18: 10) và 15 cặp chỉ có 1.440 bước (H-023: 2, H-024: 6, H-027: 7). Kiểm số bước, timestamp, seed, scenario, và SHA config; hash khác nhau ở một số ca vì CRLF/LF nhưng nội dung chuẩn hóa khớp. Cùng simulator commit 1fb75606. Các cặp 1.440 bước **không** tham gia tỷ lệ sai so với kết quả đủ kỳ.

**Giới hạn kho nhóm:** `D:/chatbot/Smart-Building-Kaggle/5. Experiment/EXPERIMENT_LOG.md` có thêm rất nhiều kết quả A/B, gồm ví dụ `V4_All` tốt ở 864 bước rồi xấu ở 8.640. Checkout này có 516 file JSON đơn lẻ ghi `steps=8640` (đây không phải 516 cặp độc lập), nhưng các JSON đã xem chỉ lưu score/tổng reward và vài thống kê, không lưu reward từng bước; không tìm thấy `reward_components.csv`, `timeseries.csv`, JSONL hoặc khóa JSON `rewards`/`step_rewards`/`reward_trace`. Vì thế **chưa thể tính Δ tại đúng 6.480 bước** cho các lượt của nhóm, và 0/33 ở mốc đó chỉ áp dụng cho kho local đã phân tích. Nếu log từng bước nằm ngoài checkout, cần bổ sung đường dẫn trước khi mở rộng mẫu số.

## Cách tính

Δ bước = reward A − reward B (vì score = −mean reward); Δ tích lũy = trung bình Δ bước từ bước 1 tới hiện tại. Âm là B tốt hơn. `curve.csv` lưu cả 48 đường theo bước; `daily.csv` lưu tổng và trung bình Δ trên các khối 288 bước liên tiếp (24 giờ mô phỏng bắt đầu ở cùng giờ với log, không phải ngày lịch 00:00–24:00). Những thay đổi dưới `max(0,000001 score, 0,1% score A đủ kỳ)` được coi là **gần như hòa**; ngưỡng này chỉ giúp phân biệt nhiễu nhỏ, không phải ngưỡng chấp nhận controller. Dùng cùng ngưỡng của một ca tại mọi mốc. Kết luận ổn định là **mốc cuối ngày đầu tiên mà từ đó tới cuối kỳ không có lần rời khỏi nhóm kết luận cuối cùng**; đây là nhãn nhìn lại, không thể biết chắc tại thời điểm chạy.

`activation_step` là bước đầu có cơ chế xuất hiện trong trace: H-021 có bản ghi giảm margin (có thể không đổi action), H-025 `early_empty=true`, X-18 có `blocked_zones`. `first_reward_divergence_step` là bước đầu reward A/B lệch quá 1e-10. Hai mốc không nhất thiết trùng: tác động lên trạng thái có thể xuất hiện muộn. `daily_reversals` chỉ đếm khi phân loại tốt hơn/xấu hơn vượt ngưỡng đổi dấu qua các điểm cuối khối 288 bước; một ngày lẻ có Δ đổi dấu không mặc nhiên là đảo chiều kết luận.

## Sai lầm nếu chốt sớm

| Dừng ở bước | Sai kết luận / 33 cặp đủ kỳ | Sai trong 20 cặp cuối kỳ thay đổi đáng kể |
|---:|---:|---:|
| 600 | 10/33 (30,3%) | 9/20 (45,0%) |
| 1.440 | 7/33 (21,2%) | 6/20 (30,0%) |
| 2.880 | 5/33 (15,2%) | 4/20 (20,0%) |
| 4.320 | 4/33 (12,1%) | 4/20 (20,0%) |
| 6.480 | 0/33 (0%) | 0/20 (0%) |
| 8.640 | 0/33 | 0/20 |

Ở 1.440 bước, H-021 sai 2/20, H-025 sai 2/3, X-18 sai 3/10. Ở 6.480, cả ba cơ chế đều 0 ca phân loại sai so với kết quả cuối kỳ trong mẫu này, nhưng Δ score có thể tiếp tục thay đổi về độ lớn. 13/33 ca cuối kỳ gần như hòa: 10 ca reward không đổi ở mọi bước; 3 ca có khác biệt nhưng dưới ngưỡng. H-021 13/20, H-025 3/3, X-18 4/10 có cải thiện đáng kể đủ kỳ. Không có ca xấu đi đáng kể ở **33 cặp đủ kỳ của mẫu này**; không được hiểu là cải tiến không thể gây hại.

## Khi nào ổn định?

Chỉ lấy 20 cặp có thay đổi đáng kể đủ kỳ: trung vị **1.152 bước**, khoảng **576–8.640**. Theo cơ chế: H-021 13 ca trung vị 576 (576–8.640), H-025 3 ca trung vị 4.608 (2.592–5.760), X-18 4 ca trung vị 2.736 (1.152–4.896). Theo vùng thời tiết: Atlanta 3 ca trung vị 576 (576–576), Denver 4 ca 576 (576–2.592), Fairbanks 10 ca 2.160 (864–8.640), Phoenix 3 ca 1.152 (576–4.896). Singapore có 4 cặp đủ kỳ nhưng 0 thay đổi đáng kể, nên không có trung vị thời điểm ổn định cho ca có tác dụng. Mỗi nhóm nhỏ, không suy rộng chắc chắn.

Ví dụ: H-021 Fairbanks 7 **xấu ở ngày đầu rồi tốt** từ mốc 1.152; H-021 Denver 2 đảo tốt→xấu→tốt ở các cuối ngày 2.304 và 2.592. H-025 Fairbanks 8 không cải thiện đáng kể cho tới sau bước 5.480, cuối cùng tốt từ 5.760. X-18 Phoenix 4 kích hoạt ở 1.534, kết luận tốt ổn định từ 4.896. H-024 Fairbanks 1 **tốt ở 600 rồi xấu ở 1.440**, nhưng chỉ có log 1.440 nên không khẳng định kết quả đủ kỳ. H-021 Atlanta 2 là ví dụ tốt sớm và giữ tới hết kỳ.

## Cách chạy nghiên cứu tiếp

- **Sửa mức điều khiển có tác dụng hằng ngày như H-021:** 1.440 bước đủ để sàng lọc, chưa đủ để chốt: sai 2/20. Nếu cải thiện ít, gần hòa, hoặc ca lạnh, chạy đủ 8.640 bước trước khi giữ. Ca Fairbanks 5 chỉ vượt ngưỡng ở cuối kỳ.
- **Sửa lịch/ngày trống như H-025:** cần nhiều ngày đủ để cơ chế kích hoạt; 1.440 và 4.320 đều sai 2/3, 6.480 đúng 3/3 trong mẫu này. Chưa đủ căn cứ để bảo đảm 6.480 sẽ đúng ở ca mới.
- **Can thiệp phụ thuộc sự kiện như X-18:** chạy cho đến khi cơ chế thực sự kích hoạt, rồi kiểm thêm nhiều ngày; 1.440 sai 3/10, 2.880 sai 1/10. Ca không kích hoạt là kiểm tra giữ nguyên hành vi, không phải bằng chứng hiệu quả.
- **Sàng lọc 1.440 bước H-023/H-024/H-027:** không suy ra độ bền đủ kỳ. H-024 cho thấy ngay 600 có thể báo tốt sai; không dùng 600 để chọn bản thắng.

Tất cả mốc trên là kinh nghiệm từ các ca đã chọn, không phải quy tắc tự dừng job; còn phải kiểm thử nhiều tòa và điều kiện ngoài tập train. Không có job nào bị dừng vì phân tích này.

## File

- `pairs.csv`: mỗi cặp, mốc kích hoạt, lần đảo chiều, quyết định ở 5 mốc, đường dẫn log.
- `curve.csv`: Δ từng bước và Δ score tích lũy.
- `daily.csv`: Δ theo khối 288 bước.
- `milestone_errors.csv`: tỷ lệ sai và mẫu số theo cơ chế.
- `audit_checks.csv`: đối chiếu metadata từng cặp.
- `cumulative-delta.svg`: biểu đồ; đường xám là mọi cặp, đường đậm là ví dụ, chấm cam là đảo chiều đáng kể.
- Tái lập: chạy `experiments/analyze_ab_horizon.py`, rồi `experiments/activation_ab_horizon.py`, `experiments/verify_ab_horizon.py`, `experiments/plot_ab_horizon.py`.

## X-18 và Kaggle submission

`X-18-two-cases/run.py` và `X-18-expanded16/run.py` lấy occupancy thật từng phòng từ `env.get_reward_info_and_response()`/`zone_reward_infos[room].average_occupancy` và dùng nó để chặn `released` trong `_targets`. Đây là thông tin từ simulator local, không nằm trong đối số `get_action(obs)` của controller. Notebook `CleanDrift_OracleGuard_X18_Kaggle.ipynb` nhúng lại hook này để chẩn đoán, không có inference server submission. Đã tìm trong workspace X-18 và checkout `D:/chatbot/Smart-Building-Kaggle`, chưa thấy biến thể X-18 chỉ dùng quan sát. Còn thiếu một cách suy đoán **phòng nào vẫn có người** chỉ từ lịch sử observation được cấp ở `get_action`, cùng A/B kiểm chứng cho cách suy đoán ấy. Kết quả oracle hiện có không chứng minh bản suy đoán có cùng score.
