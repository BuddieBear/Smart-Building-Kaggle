# BENCH-HVAC-001 · Throughput simulator HVAC

Mỗi worker là một tiến trình Python, chạy độc lập từng rollout. Mỗi lượt đo gồm tám job dùng `pid_water`, gồm bốn cặp tòa nhà–thời tiết và hai bản lặp của mỗi cặp. Cả hai máy dùng cùng thứ tự job, seed 42 cho Python/NumPy và seed nội bộ có sẵn trong Gin hoặc mã nguồn của starter kit. File cấu hình chốt từng cặp và ma trận worker.

| Máy | Workers | Số lượt mỗi mức | Bước mỗi job |
| --- | --- | --- | --- |
| Desktop i3-10100, 16 GB | 1, 2, 4, 8 | 3 | 96 |
| Laptop i3-1115G4, 12 GB | 1, 2, 4 | 3 | 96 |

Throughput mỗi lượt = tổng số bước thực sự hoàn thành / thời gian thực của cả lượt. Kết quả bao gồm khởi tạo từng scenario, policy và rollout sau warm-up. Mỗi worker chạy một lượt 8 bước để nạp thư viện và làm ấm trước khi tính giờ. Benchmark dùng hàm rollout của evaluator, giới hạn mỗi thư viện tính toán được cấu hình ở một thread và bỏ phần xuất biểu đồ, video và CSV của evaluator. Median qua ba lượt là số chính, kèm min/max và speedup so với một worker. Đây là phép đo tốc độ, dùng episode ngắn và reward để kiểm tra tính nhất quán.

## Chuẩn bị hai máy

Chạy từ thư mục `ML-Competition` trong PowerShell. Giữ starter kit ngoài repo BTL. Sao chép **cùng một SHA đầy đủ** từ `git -C ../starter-kit rev-parse HEAD` sang cả hai máy và dùng cùng bản vá Python. Với repo đã tải sẵn, bắt đầu ở bước checkout. `uv sync --locked` lấy môi trường từ lockfile chính thức. [Starter kit](https://github.com/smart-buildings-2026/starter-kit)

```powershell
git clone https://github.com/smart-buildings-2026/starter-kit.git ../starter-kit
$commit = '<SHA đầy đủ dùng chung>'
git -C ../starter-kit checkout --detach $commit
Push-Location ../starter-kit
uv sync --locked --python 3.12
Pop-Location
$simPython = '../starter-kit/.venv/Scripts/python.exe'
```

Cắm sạc laptop, giữ cùng chế độ nguồn trong toàn bộ phép đo và đóng các job nặng. Trong Task Manager, ghi riêng peak RAM toàn hệ thống và các dấu hiệu paging hoặc giảm xung, nhất là khi thử 8 worker trên desktop và 4 worker trên laptop.

## Chạy

Đặt `$machine = 'desktop'` trên desktop và `$machine = 'laptop'` trên laptop. Chạy smoke trước. Chạy cả ma trận sau khi nhóm duyệt ngân sách thời gian. Nếu cần đổi số bước hoặc số lượt, tạo một bản cấu hình dùng chung mới và chạy lại trên cả hai máy.

```powershell
$machine = 'desktop'
& $simPython experiments/benchmark_hvac.py run $machine --starter-kit ../starter-kit --commit $commit --smoke
& $simPython experiments/benchmark_hvac.py run $machine --starter-kit ../starter-kit --commit $commit
```

Mỗi lần chạy tạo một thư mục độc lập `results/benchmark_hvac/<máy>-<giờ UTC>-<mã ngẫu nhiên>/`. Giữ nguyên cả thư mục khi sao chép. `manifest.json` lưu lệnh, commit, fingerprint benchmark và scenario, policy, seed, cấu hình CPU và phiên bản môi trường. Mỗi lượt ghi một JSON riêng. `summary.json` chỉ xuất hiện khi hoàn tất và vượt qua kiểm tra số bước và reward. Nếu dừng giữa chừng, lần chạy lại có thư mục mới và các lượt đã ghi vẫn còn.

## Chia việc từ số đo

Sao chép hai `summary.json` của các lần chạy đầy đủ về cùng máy. Điều chỉnh `--jobs` theo số job thực tế nếu các job có độ nặng tương đương.

```powershell
& $simPython experiments/benchmark_hvac.py compare '.\desktop\summary.json' '.\laptop\summary.json' --jobs 30
```

- Chọn worker theo median cao nhất trên mỗi máy. Nếu hai mức dao động chồng lấp nhiều, đo lại hai mức đó khi máy đã ổn định. Mức bị paging, lỗi hoặc giảm tốc liên tục cần được kiểm tra bằng đợt chạy dài đại diện trước khi dùng cho batch lớn.
- Với nhiều job tương đương, chia theo tỷ lệ throughput đo được. Desktop nhận khoảng `R_desktop / (R_desktop + R_laptop)` tổng việc. Nếu scenario khác nhau nhiều, dùng thời gian từng job của lượt 1 worker làm trọng số thô, xếp job nặng trước và giao tiếp cho máy có thời gian kết thúc dự kiến sớm hơn. Khi đã có thời gian chạy thật của từng scenario, cập nhật trọng số.
- Với thí nghiệm A/B, mỗi dòng danh sách là một **cặp baseline–biến thể trên cùng scenario và seed**. Giữ cặp trên cùng máy, rồi chia các cặp giữa hai máy để kết quả vẫn so trực tiếp được. Giữ nguyên nhãn tập phát triển và tập giữ riêng khi chia. Nếu một experiment độc lập có đủ scenario và hai experiment có kích thước hợp với tỷ lệ đã đo, có thể giao mỗi máy một experiment. Khi kích thước lệch, chia theo cặp scenario để giảm thời gian máy chờ.
- Dùng một CSV chung với các cột `experiment_id,building,weather,seed,machine`. Lọc thành hai danh sách, chạy độc lập trên hai máy bằng số worker đã chọn. Mỗi lần chạy thật dùng thư mục theo ID experiment, máy và mã lần chạy. Khi gộp, đối chiếu khóa `experiment_id,policy,building,weather,seed` để phát hiện thiếu hoặc trùng. Nếu chuyển job sau khi đã bắt đầu, chỉ chuyển các dòng chưa chạy và cập nhật máy phụ trách trong CSV.
- Số đo 96 bước là ước tính throughput của tải thử này. Khi có phê duyệt chạy dài, xác nhận lại các mức worker dẫn đầu trên cùng một nhóm nhỏ scenario thực tế, nhất là khi episode 8.640 bước hoặc policy mới dùng thêm RAM.
