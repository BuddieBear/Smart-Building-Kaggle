# Rà nguồn giả thuyết

Rà research.md, hypotheses.md, insights.md, references.md, hồ sơ ho-so-nghien-cuu.md, source trace_nmindui_ab.py/nmindui_offline.py, audit và comparison của các lượt nmindui. Git log của hypotheses.md gồm a4caa15 và các commit cũ 55897fc, c124319, f6d03c1, c386422. Nhiều H mới vẫn ở working tree, Git chưa ghi lịch sử từng bước đề xuất. Bảng nguồn trong hypotheses.md là đối chiếu hồ sơ hiện có; giữ trạng thái chưa xác minh khi thiếu nguồn gốc trực tiếp.

Notebook nmindui local ở Downloads/smartbuildingbynmindui.ipynb. Cell code 2 có SHA-256 43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b. experiments/external-sources-2026-11-30.md liệt kê Kaggle revision 375312439 nhưng chưa xác minh revision này tương ứng đúng file local. Các H sửa nmindui tham chiếu cell 2, hàm và mã băm này. Output notebook chỉ có tổng reward Atlanta, không có ablation riêng của boost hoặc các thay đổi nhóm đề xuất. Public score của toàn controller không chứng minh đóng góp một cơ chế.

## H-012

Nguồn trực tiếp là đọc code nmindui và log A Fairbanks 8 có gas cao. X-05 là cảnh báo từ CtrlX/Morev về sai khác simulator nước nóng, không phải nguồn đã xác minh của giá trị 340 K. I-001 thuộc pid_water và chỉ cảnh báo tác động sau khi bật lại.

Cell 2, _decide của nmindui gốc dùng HOT_WATER_BOOST=350 K khi heat_clock<24 và k<boost_until. Áp suất trên 9 kéo boost_until thêm 36 bước. Khi không còn trong cửa sổ boost, dùng active 332 K hoặc idle 310 K. Vì vậy 350 K là giá trị cố định trong nhánh có điều kiện, không phải mục tiêu cố định toàn episode.

H-012 chỉ thay hằng số HOT_WATER_BOOST 350 thành 340 trong trace_nmindui_ab.py; giữ điều kiện kích hoạt và thời hạn. Commit a4caa15 đã ghi mô tả lựa chọn này. Không có trích nguồn trước thử nói phải dùng 340 K. Kết luận nguồn hiện tại là giá trị nhóm/AI tự chọn để kiểm tra.

Kết quả riêng cơ chế ở results/nmindui-H012-8adc96fd6b/comparison-three.json có hai ca tốt hơn và một ca xấu hơn, trung bình xấu hơn 0,336%. Đây là dữ liệu nhóm, không phải kết quả tác giả nguồn.

Notebook HeatingEconomy được người dùng gửi sau các lượt này, kế thừa long-setback, hạ active xuống 326 K và giữ boost 350 K. Tương đồng về hạ nhiệt nước nóng không đủ để gán nguồn H-012 cho notebook đó.

## H-020

Nguồn trực tiếp là yêu cầu thử offline RL, phản ứng khác nhau theo ca của H-012 và H-014. IQL được dẫn trong references.md, paper https://arxiv.org/abs/2110.06169. Paper đề xuất học giá trị expectile và policy bằng advantage-weighted behavioral cloning từ log; không đưa bằng chứng cho bộ chọn boost HVAC này.

Nhóm/AI tự thiết kế hai mức 340/350 K, quyết định mỗi 30 phút, dữ liệu random trên Fairbanks 1/2, tòa giữ riêng 5/7, feature rút gọn, mô hình tuyến tính và fallback theo độ gần support. nmindui_offline.py, BoostSelector và train là implementation riêng NumPy/SciPy, không sao chép code chính thức IQL. Code dùng expectile 0,7, hồi quy Q, actor logistic có trọng số advantage. Reward khối là tổng không discount của sáu bước, discount giữa khối là 0,95. Các chi tiết này là quyết định nhóm/AI, chưa có ablation chứng minh riêng.

results/H-020-a01/coverage.json, model.json và replay.json lưu dữ liệu, checkpoint, độ phủ. results/H-020-eval1440-261c291a/B/comparison.json là đánh giá 1.440 bước. Một ca không boost; ca còn lại chỉ chọn 340 ở 6 bước. Chưa có bằng chứng cải thiện.

Notebook earlier-start-offline-bandit được gửi về sau. Nó chọn giữa Earlier start và nmindui một lần đầu episode theo outdoor_K<=276 K. Nội dung đó khác bộ chọn boost H-020; số public score người dùng nêu chưa được xác minh bằng bảng kết quả học ngưỡng. Không gán ngược notebook đó làm nguồn H-020.

## Giới hạn truy xuất khác

H-003/H-004 thiếu notebook hoặc ablation ban đầu trực tiếp, đã kiểm tra hồ sơ nghiên cứu và references. H-007 có ghi tên Panoras và mô tả checkpoint ở E-004, revision chưa xác minh tại lượt rà này. Các giá trị 15 phút, 2,5, 0,60, 0,10 K, 3,5 giờ và 1.300 Pa trong H-009 đến H-019 là lựa chọn nhóm theo các đề xuất/log hiện có. Những nguồn X dùng controller khác chỉ gợi ý phép thử. Bằng chứng riêng cho nmindui phải nằm ở paired log của nhóm.
