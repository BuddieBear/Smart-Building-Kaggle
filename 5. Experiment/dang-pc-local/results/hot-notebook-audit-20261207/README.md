# Đối chiếu ba notebook đã thử với H-026

Chỉ đọc JSON/AST của file, không chạy cell, controller hoặc simulator. Cell đánh số từ 0. Người dùng xác nhận ba notebook đã thử và hữu ích với thời tiết nóng; chưa cung cấp số public score hoặc log ablation riêng. Các output nhúng đều là gateway Atlanta 2, không dùng làm số chứng minh tác động ở Phoenix hoặc public score. Snapshot nguyên bản và SHA-256 lưu cùng thư mục.

## he-cleandrift.ipynb

Entry cell 6 SubmissionPolicy → HE_CleanDrift (cell 5) → CleanDriftOccMixin + HeatingEconomy. Mixin override _observe/_sense: tính tải tức thời loại ảnh hưởng EMA, trừ drift, lọc bước HVAC/coil thay đổi, hiệu chỉnh signature theo lượt người đến/rời, cấp credit toàn phần hoặc một phần cho phòng đã trống. _targets kế thừa HeatingEconomy → NarrowColdSide, warm_reduction=0. Do đó không dùng giảm biên nóng cố định dù class cha NarrowAfterOpening có code warm_reduction=0.5. Docstring nói SNR tăng 5–40 lần là mô tả của notebook, chưa được nhóm xác minh trong lượt này.

## heat-economy-a5d.ipynb

Entry cell 5 SubmissionPolicy → DeepOccupancyA5D (cell 4) → TripleCombinedV2Safe → ClosingDispatch → FlowPreservingReset → HeatingEconomy. Ngoài nhận biết phòng trống sâu hơn, _targets của DeepOccupancyA5D có D1: khi now và engaged, thay margin cũ clip(0.06+2.5*noise,0.06,0.5) bằng clip(0.025+3*noise,0.025,0.5) tại high đang bằng comfort_high-old_margin. Không chờ qua giờ đầu. Với noise thấp, đây là giảm dự phòng làm mát; noise cao có thể giữ hoặc tăng biên, không phải lúc nào cũng giảm. Các lớp cha còn có reset áp suất quạt giữ flow, tắt sớm 5 phút, lưới hồi 8 mức, tính return-air theo flow từng candidate và boiler reset. Đây là gói nhiều cơ chế, không suy đóng góp riêng của D1 từ score toàn gói.

H-026 định dùng high += 0.5*margin, sau giờ đầu, trên nmindui gốc. Không trùng từng dòng D1 nhưng trùng câu hỏi nghiên cứu: giảm biên dự phòng làm mát để tiết kiệm điện. Ở noise=0, D1 đặt margin 0.025 K so với H-026 0.03 K; tăng noise thì hai công thức khác. Không nên trình H-026 như ý tưởng mới chưa thử; tạm gác, không chạy lại.

## v2safe-cleandrift.ipynb

Entry cell 6 SubmissionPolicy → V2Safe_CleanDrift (cell 5) → CleanDriftOccMixin + TripleCombinedV2Safe. Có CleanDrift và các cơ chế dispatch/quạt kể trên. TripleCombinedV2Safe và NarrowColdSide đều warm_reduction=0. Không có override _targets kiểu D1 của DeepOccupancyA5D. Vì vậy không trực tiếp trùng H-026; cùng mục tiêu giảm điện làm mát nhưng bằng nhận biết phòng trống/chọn lệnh tốt hơn.

## Quyết định nghiên cứu

Tạm gác H-026, giữ nguyên bằng chứng/kế hoạch cũ trong extreme-hot-review-20261207. Không chạy lại ba notebook theo yêu cầu. Ghi ba hướng đã có: CleanDrift occupancy, A5+D1 và V2Safe dispatch/pressure. Lần chọn H mới cần loại trùng cơ chế với các code này trước khi trình. Chưa xác minh được kết quả riêng từng cơ chế hoặc revision Kaggle; không tự gán score.
