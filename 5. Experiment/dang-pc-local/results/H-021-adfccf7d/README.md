# E-021 · Giảm nửa biên sưởi sau giờ đầu

Nguồn HeatingEconomy local, SHA-256 4797aba4a65e7ec517f48eaffd260cc8a89025b1a0786fed87ad13cdc2647d71, cell 4, NarrowColdSide và NarrowAfterOpening._targets. Revision public chưa xác minh. Nhóm lấy nhánh cold_reduction=0.5 và warm_reduction=0, ghép vào nmindui gốc. AI triển khai đúng một cơ chế, giữ dải cho zone được nhả và nhánh tòa trống. Nguồn không có ablation riêng được xác minh.

Đã đọc AGENTS.md remote c42b1e2 trước triển khai và đồng bộ bản local cùng README. Chọn PC tối đa 4 job, một native thread/job. Bảy B đủ 1.440 bước, seed 42, simulator 1fb7560, policy nguồn và config hash khớp bảy A dùng lại theo manifest. Thời gian 401,49 giây. margins.json từng ca ghi margin, low trước/sau và số zone thay đổi theo bước. policy.py là code B thực thi, command.json cho phép tái lập từng ca bằng cùng runner.

Score trung bình A 0,0149158106815191, B 0,0148650050861848, tốt hơn 0,34062%, dưới mục tiêu 1%. Sáu ca score tốt hơn, Phoenix 5 trùng A. Tiện nghi có người tăng tối đa 0,07293447, vượt bảo vệ 0,001. Đề xuất loại cấu hình này theo tiêu chí đã duyệt. Kết quả chỉ thuộc bảy cửa sổ 5 ngày. Chưa mở rộng đánh giá.

[So sánh gas, điện, carbon, tiện nghi và score](comparison.csv) · [Manifest A dùng lại](manifest.json) · [Kết quả tổng](summary.json)
