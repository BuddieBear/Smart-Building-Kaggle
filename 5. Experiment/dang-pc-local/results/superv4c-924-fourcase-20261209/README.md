# SuperV3 vs SuperV4c_C7 · hai cặp mới

Ngày 2026-12-09. A = `V2CD_SuperV3`, B = `V2CD_SuperV4c_C7` từ nhánh Dung-PC commit `d14ee9994422265f09fb9821cde52280e82b3306`. Notebook SHA-256 lần lượt `5558b56c3e379e841bae399b515b0929d81c3896e0dcb8cb8d650b71eba6979d` và `fd0cf8580527ec115d71314401ad24ed7f1024627b09d145b0bffe3f1e07d064`.

Mỗi job: simulator `1fb75606d12e016463fbc63de704967c5b2bf9d5`, seed 42, 8.640 bước, một native thread, cùng scenario/config gốc trong cặp. `local-test-288.zip` sinh hai tổ hợp building–weather ngoài 30 cặp training; hai tổ hợp vẫn dùng layout/weather đã có, không phải holdout độc lập. Runner thay các đường dẫn tuyệt đối cũ của ZIP sang máy hiện tại, không sửa controller.

| Ca | A score | B score | 100 × (B/A − 1) | Kết quả |
|---|---:|---:|---:|---|
| `building_train_7/singapore_2` | 0.005307229 | 0.005300504 | −0.1267% | B tốt hơn |
| `building_train_4/phoenix_5` | 0.011049103 | 0.011041438 | −0.0694% | B tốt hơn |
| Trung bình score gốc | 0.008178166 | 0.008170971 | −0.08798% | Dưới ngưỡng 0,2% |

Từng cặp có 8.640 dòng reward và action mỗi arm; timestamp/occupancy khớp, reward hữu hạn, stderr trống. Bảng chi tiết gồm ba thành phần và thời gian ở [comparison.json](comparison.json). Raw traces và manifest theo từng job nằm ở `runs/<case>/<arm>/` tại máy PC, không đưa lên GitHub vì dung lượng.

Tái lập từ repo ML-Competition ở máy PC với hai notebook gốc và ZIP đúng hash:

```powershell
$python = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1208-852-0_26.1208.852.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
$root = 'results/superv4c-924-fourcase-20261209-replay'
& $python experiments/run_superv4c_924_local.py singapore2 A --root $root
& $python experiments/run_superv4c_924_local.py singapore2 B --root $root
& $python experiments/run_superv4c_924_local.py phoenix5 A --root $root
& $python experiments/run_superv4c_924_local.py phoenix5 B --root $root
```

Không suy public score từ hai ca local. Cả hai giảm, nên chưa giải thích được public score B tăng từ 0,00923 lên 0,00924.
