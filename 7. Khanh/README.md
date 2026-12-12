# 7. Khanh — code của Phạm Gia Khánh (nhóm P=NP, INT3405)

Toàn bộ code, notebook và kết quả thí nghiệm của Khánh cho cuộc thi Kaggle Smart Buildings.
Thư mục giữ nguyên tên như trên máy Khánh để dễ đối chiếu nguồn gốc.

| Thư mục | Nội dung |
|---|---|
| `notebooks/` | Notebook gốc: Long Setback (`int3405_group_longsetback`, `int3405_group_nm_longsetback`), GainClamp submission (SCE_ArrivalCap_DualZero, Preheat06, V2CD_SuperV3), MPC + offline RL (`mpc_offline_rl_submission`), `sb_group_thresh10`. Ba notebook public dùng làm tham khảo, không phải của nhóm: `smart-buildings-competition-beginner-friendly`, `smartbuildingbynmindui` (nmindui), `smart-buildings-causal-adaptive-hvac`. |
| `nb_gainclamp/` | Các notebook GainClamp (kẹp room gain học được vào [0.8, 1.8] × gain0) trên CD_Super và SCE_ArrivalCap_DualZero. |
| `y_tuong_12_12/` | Biến thể GainClamp ngoài preheat và GainFloor, kết quả các nhánh GainClamp ngày 12/12. |
| `ablation_khanh/` | Ablation CD_Super (5 mảnh), nghiên cứu dynamics shift, `nb_panel.py` chạy nguyên notebook submission trên tập ca test local; file `KET_QUA_*.md` là kết quả. |
| `colab_bundle/` | Notebook Colab chạy ablation, dynamics, GainClamp trên 36 ca tòa nhà mới (val36). |
| `supernova_khanh/` | Họ chính sách SuperNova và notebook submission tương ứng. |
| `code_dem_1_12/`, `code_dem_2_12/` | Code thí nghiệm đêm 1/12 và 2/12 (runner, biến thể, phân tích theo ngày, ca nghỉ lễ Fairbanks). |
| `mpc_offline_rl/` | Physics-MPC + offline RL (IQL, MBRL/MOPO): thu dữ liệu, train, đánh giá OOD. Không kèm dữ liệu thô (`data/`, 1.4 GB) và môi trường ảo. |
| `offline_rl/` | Bộ chọn episode theo nhiệt độ ngoài trời và benchmark 30 ngày. |
| `bao_cao/` | `gen_appC.py` sinh bảng kết quả chi tiết (Phụ lục C báo cáo) từ file kết quả thô; log chạy Colab Preheat06. |

Không đưa lên: dữ liệu mô phỏng (`local-test-288`, `mpc_offline_rl/data`), file zip đóng gói Colab, `.venv`, `__pycache__`, file CSV trace chi tiết của `mpc_offline_rl/results`, bản nháp báo cáo (báo cáo nộp riêng).
