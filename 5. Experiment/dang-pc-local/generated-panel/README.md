# Hai tòa mới × sáu cửa sổ thời tiết

Bộ này **chỉ tạo scenario**, chưa chạy controller, simulator hay tính score.
Hai tòa `building_981101`, `building_981102` được sinh từ
`run_floor_generator.py` của starter kit bằng seed tương ứng, shape `composite`
và vật liệu được lấy mẫu cùng lúc theo cơ chế `draw_materials` gốc. Mỗi tòa có
`zone_map.npy` khác nhau. Chúng nằm ngoài bộ 288 ca đóng gói sẵn.

Sáu cửa sổ được bốc với seed `20261209` bằng `System.Random` của .NET, lấy
một trong tám cửa sổ cho mỗi địa điểm:

| Địa điểm | Cửa sổ |
|---|---|
| Atlanta | `atlanta_2` |
| Denver | `denver_7` |
| Fairbanks | `fairbanks_5` |
| Minneapolis | `minneapolis_4` |
| Phoenix | `phoenix_2` |
| Singapore | `singapore_6` |

Hai tòa dùng cùng sáu cửa sổ, tổng 12 cặp. `manifest.json` ghi danh sách,
seed, đường dẫn và SHA-256 của mặt bằng. `buildings/` chứa YAML tòa;
`scenarios/<building>/<weather>/` chứa `config.gin`, `config.yaml`,
`floor_plan.npy`, `zone_map.npy` và thư mục metrics. Các `config.gin` tham
chiếu weather CSV có sẵn trong starter kit; để chạy, dùng từ root của starter
kit và trỏ `--config` vào file tương ứng trong `scenarios/`.

`generate.py` ghi lại thao tác sinh. Môi trường Python hiện tại dùng stub
Numba để **import** module simulator khi tạo cấu hình; không thực thi kernel
Numba và không thay thuật toán sinh scenario. Khi chạy simulator thật, dùng
môi trường starter kit đầy đủ.

Đây là ca tự sinh từ cùng phân phối starter kit, không phải hidden test Kaggle.
Nếu dùng làm holdout, khóa controller trước khi xem score và không chọn tham số
dựa trên 18 kết quả này.
