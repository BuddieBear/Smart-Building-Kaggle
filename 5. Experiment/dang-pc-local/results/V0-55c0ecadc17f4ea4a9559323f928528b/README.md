# E-003 · V0 trên Fairbanks

V0 là `pid_water` nguyên bản, V-best hiện là V0. Lượt chạy này dùng desktop i3-10100, một tiến trình evaluator, Python 3.12.14, starter kit commit `1fb75606d12e016463fbc63de704967c5b2bf9d5` với working tree sạch khi bắt đầu. Chọn `building_train_8/fairbanks_8` để nối tiếp quan sát E-002 trên cùng tòa và thời tiết. Đây là một scenario phát triển.

## Đối chứng của ban tổ chức

Score của từng scenario bằng trị tuyệt đối của tổng reward chia 8.640. Score dưới đây lấy trung bình đều trên 30 scenario trong cùng file [baseline_returns.json](https://github.com/smart-buildings-2026/starter-kit/blob/1fb75606d12e016463fbc63de704967c5b2bf9d5/baseline_returns.json), SHA-256 `2c5b597bc4844850ccdec2a312117d85a434dc16581f694f440e3418e65fb8ca`. Điểm thấp hơn tốt hơn.

| Baseline | Score trung bình 30 scenario | Tổng reward staff trên scenario đã chọn |
| --- | ---: | ---: |
| pid_water | 0.05414130 | −667.2827985863423 |
| fixed_setpoint | 0.06591521 | −698.3862662860774 |
| pid | 0.06735578 | −694.7207413538417 |
| bang_bang | 0.22520252 | −1711.231069114896 |

## Đọc lượt chạy tại commit 1fb7560

Tổng reward sau 8.640 bước là −962.6514144052053, score 0.11141799, thời gian end-to-end 328.37 giây. Score staff của riêng cặp này là 0.07723181. Bảng return xuất hiện ở commit 3bb6c32. Giữa hai commit, file return, cấu hình scenario, pid_plus.py và uv.lock giống nhau. Mã simulator và tracker đã đổi, gồm [đọc occupancy](https://github.com/smart-buildings-2026/starter-kit/commit/9567419), [hệ nước nóng](https://github.com/smart-buildings-2026/starter-kit/commit/1a2ec6b) và [khí hồi](https://github.com/smart-buildings-2026/starter-kit/commit/1fb7560). Mức chênh tổng hợp chưa xác định phần đóng góp của từng thay đổi.

Trong [biểu đồ](building_train_8/fairbanks_8/pid_water/v0_audit.png), cột trái là cả kỳ, cột phải là ngày có tổng loss lớn nhất. Trục thời gian dùng timestamp gốc. Hàng đầu vẽ nhiệt độ trung bình và khoảng từ zone lạnh nhất tới nóng nhất. Hàng thứ hai là tổng occupancy dùng để chấm reward. Ba hàng cuối là đóng góp dương vào loss mỗi bước. Trung bình ba hàng lần lượt là 0.04051402, 0.02671487 và 0.04418910. Sai số tối đa khi cộng lại và đối chiếu với âm reward từng bước là 7.16 × 10⁻⁸.

Giờ đầu có người mỗi ngày chỉ gồm 241/3.113 bước có người nhưng chiếm 20.4% tổng phạt tiện nghi. Tại đỉnh phạt 06:00 ngày 14/11 theo đồng hồ mô phỏng, tòa đã có 4 người, nhiệt độ trung bình 15.21°C và zone lạnh nhất 11.45°C. Sai lệch xảy ra đúng thời điểm tòa bắt đầu được sử dụng. Chưa biết 4 người nằm ở zone nào từ chuỗi dữ liệu này.

Trong 5.527 bước tòa trống, phạt tiện nghi bằng 0 nhưng vẫn phát sinh 38.3% thành phần chi phí năng lượng và 41.9% thành phần carbon của cả tháng. Để xác định phần nào có thể tiết kiệm cần đo ảnh hưởng sang các bước sau. Tất cả nhận xét ở đây giới hạn trong một scenario. [Dữ liệu và kết quả tính](analysis.txt)

## Tái lập

Từ thư mục gốc starter kit tại commit trên, dùng môi trường có phiên bản package trong [packages.txt](packages.txt). Giữ nguyên cấu hình Gin của scenario, bao gồm seed đối lưu 5 và seed mặc định của occupancy 17321. PowerShell tạo thư mục kết quả mới cho từng lần chạy.

```powershell
$run = Join-Path $PWD ("results/V0-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $run | Out-Null
$env:MPLBACKEND = 'Agg'
$env:MPLCONFIGDIR = Join-Path $run 'mpl'
$env:PYTHONHASHSEED = '42'
Measure-Command {
    & .venv/Scripts/python.exe -u -m smart_buildings.evaluate --policies pid_water --buildings building_train_8 --weathers fairbanks_8 --steps 8640 --results-dir $run *> (Join-Path $run 'evaluator.log')
}
```

Thời gian end-to-end gồm khởi tạo, mô phỏng, vẽ và xuất log. Trường `seconds_per_step` trong summary chỉ tính thời gian bên trong `tracker.step`. Nhóm tái sử dụng evaluator, controller, biểu đồ mặc định và dữ liệu đối chứng chính thức. AI hỗ trợ chạy evaluator, tính đối chiếu và viết [script vẽ](../../experiments/plot_v0.py) nhận đường dẫn thư mục policy do evaluator tạo.
