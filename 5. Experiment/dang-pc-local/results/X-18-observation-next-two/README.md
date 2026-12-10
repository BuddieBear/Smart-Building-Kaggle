# X-18 ObservationGuard: hai ca cực đoan kế tiếp

Chọn đích danh Fairbanks 1 và Phoenix 6 vì đây là hai ca cực đoan có mức giảm score oracle cao tiếp theo sau Phoenix 4 và Fairbanks 2. Oracle chỉ là chẩn đoán dùng occupancy thật từng phòng; B ở đây chỉ dùng observation và cùng policy SHA-256 `2231a3f431e46eaf879265823844aecc72c299de050fdcc66ca9b6953216c56f` với notebook submission đã xuất. Score thấp hơn là tốt hơn.

| Ca | 6.480 bước A → B | Δ tại 6.480 | 8.640 bước A → B | Δ tại 8.640 | Oracle đủ kỳ (tham khảo) |
|---|---:|---:|---:|---:|---:|
| Fairbanks 1 | 0,047278556 → 0,047266714 | −0,025% | 0,041669563 → 0,041639535 | −0,072% | 0,041608733 |
| Phoenix 6 | 0,007302691 → 0,007304775 | +0,029% | 0,007012822 → 0,007014581 | +0,025% | 0,006991409 |

Hai ca smoke 600/600, hai ca đủ kỳ 8.640/8.640. A và B khớp scenario, seed 42, config SHA-256, simulator commit `1fb75606d12e016463fbc63de704967c5b2bf9d5`, timestamp và tổng occupancy từng bước. Reward hữu hạn; không có `occupancy_guarded_steps`. B chỉ ngăn CleanDrift ghi nhận phòng trống khi tín hiệu nhiệt giải thích được một phần, chưa giải thích toàn bộ người rời tòa. Không dùng occupancy thật ở policy B.

Fairbanks 1: comfort cải thiện, nhưng energy và carbon tăng; score giảm rất nhẹ. Phoenix 6: comfort cải thiện, nhưng energy và carbon tăng nhiều hơn, khiến score tăng nhẹ. Các chênh lệch dưới 0,1% nên coi là gần hòa. Trên bốn ca observation đã thử, Phoenix 4 giảm rõ 2,048%, ba ca còn lại gồm một giảm nhẹ và hai tăng nhẹ. Không suy ra public leaderboard score từ các ca training này.

Nguồn số: [comparison.json](comparison.json), [hai ca trước](../X-18-observation-two-cases/comparison.json), [Fairbanks 1 audit](full/building_train_1-fairbanks_1/audit.json), [Phoenix 6 audit](full/building_train_2-phoenix_6/audit.json). Reward và action từng bước ở thư mục `full/<ca>/`. Lệnh chạy: `python run_batch.py smoke`, `python run_batch.py full`, `python compare.py` từ thư mục này; mỗi lượt dùng output mới, không chạy đè.
