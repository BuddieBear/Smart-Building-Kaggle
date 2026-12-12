# H-025 · Xác nhận trống sau 30 phút

Người dùng duyệt thử trước trên các ca cực lạnh. A = nmindui nguyên bản; B = A đổi duy nhất EMPTY_CONFIRM_HOURS 1.0 thành 0.5. Không ghép H-021. Nguồn I-038 từ log nhóm và nmindui._targets; 30 phút do nhóm/AI đề xuất, không lấy từ public notebook có ablation riêng. Fairbanks 1/2/8, seed 42, simulator 1fb7560, mỗi ca 8.640 bước, PC tối đa ba job, một native thread/job. Đủ kỳ để bao các ngày trống giữa kỳ. Không submit, commit hoặc push.

## Kết quả đã xác minh

|Ca|Score A|Score B|Score giảm|Phạt tiện nghi A → B|
|---|---:|---:|---:|---:|
|Fairbanks 1|0.042412085|0.042332621|0.187360%|10.296177 → 10.530346|
|Fairbanks 2|0.010240593|0.010201873|0.378101%|0.621945 → 0.621891|
|Fairbanks 8|0.020526592|0.020472324|0.264382%|0.384320 → 0.383689|

Trung bình đều ba ca A 0.0243930899263 → B 0.0243356060156, tốt hơn 0.235657%. Tiêu chí người dùng là cải thiện score so baseline trước khi đi tiếp: cả ba ca tốt hơn A. Phạt tiện nghi tăng ở ca 1, báo để người dùng cân nhắc; không tự loại bằng ngưỡng tiện nghi cũ.

Mốc H-021 riêng trên cùng ba ca có score trung bình 0.0243105045473: H-025 riêng xấu hơn H-021 0.103254%. H-025 chỉ tốt hơn H-021 ở Fairbanks 2; chưa chạy kết hợp, không suy lợi ích cộng dồn.

Phạt tiện nghi trong bảng là tổng -normalized_productivity_regret chưa nhân 0.6. comparison-verified.csv lưu cả năng lượng, carbon chuẩn hóa và chi phí gas/điện thô. Muốn quy về đóng góp tổng phạt: 0.6×tiện nghi +0.2×năng lượng +0.2×carbon; score là tổng phạt chia 8640.

## Cơ chế và tác động sang ngày sau

Trace ghi B xác nhận trống sớm ở đúng bốn ngày đã quan sát, 10 bước Fairbanks 1 và 5 bước mỗi ca 2/8; không kích hoạt tại ngày có người trong ba log. Do làm tròn giờ quan sát, bước đầu được ghi 06:35, không khẳng định 06:30 chính xác. Ghép trace bằng step index với reward kết thúc sau bước, không dùng chuỗi timezone của logger cũ để ghép.

Cả bốn ngày kích hoạt đều giảm tổng phạt ngày. Tuy nhiên một số ngày có người sau đó xấu hơn, điển hình Fairbanks 1 ngày 17/1 tổng phạt tăng 1.129458, tiện nghi tăng 0.225357. Đây là hiệu ứng tổng của lần can thiệp và trạng thái tiếp diễn, chưa phân biệt được do nhiệt tồn, mô hình học online hoặc lịch điều khiển. daily-comparison.csv lưu đầy đủ ngày, không chỉ các ngày có lợi.

## Xác minh và xử lý lỗi ghi log

Venv cũ trỏ runtime đã mất. Dùng Python 3.12.16 hiện tại và thư viện simulator cũ; A 1.440 bước khớp tất cả reward components của prefix A cũ trong 1e-10. Kiểm simulator Git sạch, commit cố định, config hash, scenario, seed, policy hash; chỉ một hằng số khác. Mỗi kết quả cuối đủ 8.640 dòng, reward hữu hạn, timestamp/occupancy khớp A và H-021; đủ 8.640 trace step và không có guarded_steps.

Hai lượt đầu Fairbanks 2/8 có lỗi instrumentation: logger gọi current_local_timestamp gặp giờ DST khiến controller lặp action cũ ở 12 bước/ca. Đã loại hai lượt, giữ output gốc và initial-manifest.json; sửa riêng logger sang current_simulation_timestamp rồi chạy lại từng ca. Kết quả hợp lệ và đường dẫn chính thức nằm trong manifest.json, không dùng comparison.csv ban đầu. Hai lần chạy lỗi vẫn nằm ở thư mục gốc để kiểm toán.

## Tái lập

- experiments/run_empty30.py tạo lô mới, kiểm A prefix, chạy ba B; mỗi output mới dùng UUID.
- experiments/finalize_empty30.py <root> kiểm và xuất comparison-verified.csv, summary-verified.json.
- experiments/analyze_empty30.py <root> xuất daily-comparison.csv.
- baseline.py / policy.py là code A/B đã đóng băng; worker dùng evaluator gốc, thêm trace chỉ đọc.
- Các tệp *-command.json, *-stdout.log, *-stderr.log giữ lệnh/log; corrected-trace là hai lượt chạy lại sau sửa logger. Cần đặt PYTHONPATH tới starter-kit và .venv/Lib/site-packages như runner khi gọi worker thủ công.

Thời gian simulator + export hợp lệ: Fairbanks 1 605.94s, Fairbanks 2 954.17s, Fairbanks 8 329.74s. Không cộng các số này làm wall time vì chạy chồng nhau; tổng phiên có cả A kiểm chứng và hai lượt lỗi phải chạy lại.

Kết luận: có tín hiệu cải thiện trên ba ca cực lạnh so nmindui gốc, chưa thay controller mặc định. Nếu người dùng muốn đi tiếp, đề xuất thử kết hợp riêng với H-021 trên cùng ba ca trước khi mở rộng; cần duyệt mới. Ba ca cùng vùng không chứng minh tổng quát hóa.
