# SuperV3 vs SuperV4c_C7 · Minneapolis 2/3

Ngày 2026-12-09. A = `V2CD_SuperV3`, B = `V2CD_SuperV4c_C7` từ Dung-PC commit `d14ee9994422265f09fb9821cde52280e82b3306`. Simulator `1fb75606d12e016463fbc63de704967c5b2bf9d5`, seed 42, 8.640 bước/job, một native thread. Mỗi arm của cùng ca có cùng config gốc; runner chỉ sửa đường dẫn tuyệt đối để nạp ZIP trên PC. Score thấp hơn là tốt hơn.

| Ca | A score | B score | 100 × (B/A − 1) | Kết quả |
|---|---:|---:|---:|---|
| `building_train_8/minneapolis_2` | 0.015214420 | 0.015120625 | −0.6165% | B tốt hơn |
| `building_train_8/minneapolis_3` | 0.006152426 | 0.006134697 | −0.2882% | B tốt hơn |
| Trung bình score gốc | 0.010683423 | 0.010627661 | −0.52195% | B tốt hơn |

Đủ 4/4 job và 8.640 dòng reward/action mỗi job; reward hữu hạn, occupancy/timestamp A/B khớp, stderr trống. B tăng phạt tiện nghi ở cả hai ca nhưng giảm năng lượng và carbon. Chi tiết và thời gian ở [comparison.json](comparison.json). Raw log và manifest theo từng arm lưu local tại `runs/<case>/<arm>/`.

Hai ca Minneapolis nằm ngoài 30 cặp training chính thức, nhưng vẫn dùng `building_train_8`; không xem là holdout độc lập. Kết quả này không giải thích public score 0,00923 → 0,00924 của B.
