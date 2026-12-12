# Smart Buildings BTL

## SuperV3 · Sàng lọc cách chấm lệch nhiệt đầu giờ

Đã rà 462 buổi ngày thường trên 22 log, gồm 2 ca SuperV3. H-029 chờ duyệt. Việc còn thiếu là nối nhiệt độ ước tính, hệ số lead và lúc bật AHU hôm sau. [Phạm vi và đối chứng](results/superv3-opening-grade-audit/README.md)

## Xác minh ánh xạ VAV và timestamp

Tracker ghi zone_temps theo thứ tự dict _vavs, đặt tên cột theo chỉ số vị trí. Metadata xác nhận zone_82_temp là VAV_84, zone_84_temp là VAV_9; zone_77_temp là VAV_8, zone_78_temp là VAV_80. Bảng so sánh VAV84-comparison.csv trước đã dùng đúng chỉ số 82. startup ghi estimate trước action ở thời điểm t; timeseries ghi nhiệt độ VAV thực sau env.step tại thời điểm kết thúc bước. Ngày 14/2 lúc 06:00, estimate VAV_84 là 18,964°C, nhiệt độ thực cột zone_82 là 18,888°C. Sai lệch 0,076 K là khác phép ước tính/thời điểm, còn giá trị 20,841°C của zone_84 thuộc VAV_9. VAV_84 dưới 20,85°C lúc 06:00 ở 3/5 sáng thứ Hai–thứ Sáu, đạt ở 2/5. [Ánh xạ đã xác minh](results/nmindui-scan30-268e2b67/building_train_2-fairbanks_2/zone-column-map.json). Chưa chạy thêm mô phỏng.

## nmindui · Đủ baseline 30 ca × 1.440 bước

Đã hoàn tất 30/30 ca, tái sử dụng hai A Fairbanks 5/7 tại H-020-eval1440-261c291a, chạy mới 28 ca. Seed 42, policy SHA-256 43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b, simulator 1fb7560. Kiểm từng config hash, scenario, số bước và file reward/timeseries. Hàng đợi PC tối đa 4 job mất 1.758,28 giây (29 phút 18 giây); SSH laptop timeout ở hai lần kiểm tra, nên dùng PC. H-021/H-022 hoãn theo yêu cầu.

Score trung bình đều 30 ca 0,0067016501; độ lớn phạt tiện nghi chuẩn hóa trung bình 0,01733406, phạt năng lượng 25,90516563 và carbon 22,29471324 (tổng trong từng ca, lấy trung bình 30 ca). 14/30 ca có ít nhất nửa phạt tiện nghi trong giờ đầu có người; 8/30 có ít nhất 20% phạt năng lượng lúc occupancy thực ghi trong reward bằng 0; 2/30 có lead_scale tăng khi observation báo 0 người. Timestamp cụ thể và ca không lặp ở observations.json, các tỷ lệ là mô tả, chưa chứng minh nguyên nhân.

Đề xuất ưu tiên kiểm tra dữ liệu thời điểm cập nhật lead_scale ở Fairbanks 2 và Fairbanks 1, thêm Atlanta 2 làm ca bảo vệ; cần phân biệt observation báo 0 với số người trong reward bước kế tiếp. Chưa duyệt A/B. Không còn job chạy. Lệnh từ workspace là py outputs/ML-Competition/experiments/scan_nmindui.py; phân tích bằng py outputs/ML-Competition/experiments/analyze_scan.py <thư mục kết quả>. [Score từng ca](results/nmindui-scan30-268e2b67/scores.csv) · [Hiện tượng và timestamp](results/nmindui-scan30-268e2b67/observations.json) · [Manifest và log](results/nmindui-scan30-268e2b67).

## Lô từ HeatingEconomy · H-021 và H-022

Ưu tiên cơ chế đã có trong notebook người dùng đưa, Downloads/heat-balance-dispatch-heating-economy.ipynb cell 4. H-021 lấy riêng NarrowColdSide giảm margin phía sưởi 50% khi now/engaged và đã qua một giờ mở cửa. H-022 lấy CoolerWater đổi active 332 → 326 K. Nền source là GroupPolicy có long-setback; nền đối chứng nhóm là nmindui gốc, không nhập long-setback và không ghép hai thay đổi. Chưa có revision hoặc điểm public/ablation riêng được xác minh cho source. Không suy hiệu quả từ tên notebook.

Đề xuất 5 job 1.440 bước: hai B trên Fairbanks 7 dùng lại A PC đủ 1.440 bước từ H-020-eval1440; Fairbanks 2 chạy A mới và hai B trên laptop cùng môi trường đã xác minh. PC nhận hai B Fairbanks 7, laptop nhận ba job Fairbanks 2, tổng 5 job trong giới hạn mỗi máy. So ba thành phần reward, gas, điện, giờ đầu và score toàn cửa sổ, ghi số bước cơ chế có hiệu lực. Giữ từng H nếu score trung bình đều hai ca tốt hơn ít nhất 1%, mỗi ca xấu tối đa 1%, phạt tiện nghi có người tăng tối đa 0,001 và cơ chế có tác động. Bỏ nếu trung bình xấu hoặc vượt bảo vệ; tốt hơn nhẹ thì tạm gác. Chưa chạy, chờ duyệt.

## Rà nguồn giả thuyết

Đã bổ sung bảng nguồn H-001 đến H-020 trong hypotheses.md và hồ sơ chi tiết H-012/H-020. 340 K của H-012 là giá trị nhóm tự chọn; quy tắc boost gốc có điều kiện. H-020 tham khảo IQL về thuật toán, bộ chọn boost và implementation tuyến tính do nhóm/AI thiết kế. Revision nmindui local chưa ghép chắc chắn với revision Kaggle được liệt kê. Giữ nguyên bằng chứng cũ, thêm quy tắc ghi nguồn trước duyệt H mới vào AGENTS.md. [Hồ sơ rà](experiments/provenance-audit.md). Bước tiếp theo là xác minh revision và các nguồn cũ còn thiếu khi có bản xuất notebook tương ứng.

## H-020 · Đánh giá lại 1.440 bước

Đã hoàn tất 4 job A/B trên PC với checkpoint IQL H-020-a01 đóng băng, Fairbanks 5 và 7, seed 42, simulator 1fb7560. Fairbanks 5 reward trùng A ở 1.440 bước, không boost. Fairbanks 7 dùng 340 K ở 6/78 bước boost, score xấu hơn 0,00364%. Score trung bình đều xấu hơn 0,00296%, chưa đạt ngưỡng tốt hơn 1%. Đề xuất tạm gác; chỉ một ca thử thách quyết định boost. Lô đã chạy trên PC trước khi người dùng nhắc phân việc qua SSH. Lô sau có thể giao laptop từ đầu theo giới hạn repo. Không còn job đang chạy. [Bảng 1.440 bước](results/H-020-eval1440-261c291a/B/comparison.json).

## SSH laptop · Đã xác minh pid_water và nmindui

Đã duyệt dùng commit laptop 3189e85. Smoke qua SSH đúng 288 bước, reward -0.014595494139939547 khớp lượt laptop cũ. Nm​​indui Atlanta 2 đủ 600 bước, mã băm policy khớp PC, tổng reward -0.1922674301022198 và 600 reward từng bước khớp chính xác. Git blob config.gin giống nhau, SHA-256 raw khác do cách checkout. [Log lấy về PC](results/laptop-ssh-86b168e6).

Chờ duyệt quét 30 ca training công khai, mỗi ca 8.640 bước, nmindui nguyên bản, seed 42 và simulator 1fb7560. PC điều phối tối đa 4 job local và 3 job laptop, hàng đợi chung, mỗi ca chạy một lần và ghi thư mục riêng; PC thu log và tổng hợp score trung bình đều sau khi kiểm đủ bước. Hai lượt kiểm tra đã hoàn tất; chưa chạy quét.

## Kiểm tra SSH laptop · Dừng trước smoke test

SSH key từ PC xác nhận DESKTOP-IUOGKBS và tài khoản personal. Đã đọc outputs/setup-status.md, rerun-powershell.txt và AGENTS.md trên laptop. Repo ML-Competition-local ở main commit 3189e85953ae3c28a9d6f1e39093aeb0c163799e, khác ae9483fe263010703fdfdc5912c9d35431ca6460 ghi trong báo cáo. Chênh giữa hai commit chỉ là AGENTS.md. Starter kit đúng 1fb7560, phần file được Git theo dõi sạch, venv Python 3.12.14 và đủ input Fairbanks 1. Dừng theo điều kiện đã duyệt trước khi chạy. Bước tiếp theo là xác nhận dùng commit hiện tại hoặc chỉ định checkout đúng commit báo cáo.

## H-020 · Đã đo offline RL, chờ duyệt kết luận

Bốn rollout thu log đủ 1.440 bước cho 130 khối 340 K và 136 khối 350 K. Đủ ngưỡng nên huấn luyện IQL tuyến tính trên CPU (expectile 0,70, discount 0,95 mỗi khối), khóa policy rồi chạy bốn job A/B 600 bước trên hai tòa giữ riêng. Fairbanks 5 không boost, score trùng A. Fairbanks 7 dùng 340 K ở 6/66 bước boost, phạt tiện nghi trùng A nhưng score xấu hơn 0,008%. Trung bình đều xấu hơn 0,0079%, dưới ngưỡng cải thiện 1%. Đề xuất giữ A và tạm gác H-020. Chưa có đánh giá trên tập rộng hơn, không còn job chạy. [Log và checkpoint](results/H-020-a01) · [Bảng A/B](results/H-020-a01/B/comparison.json).

AI viết bộ học và ghi log H-020, dùng lại policy và simulator của nhóm. Chạy thu và đánh giá bằng trace_nmindui_ab.py với arm H-020-collect (tham số cuối seed) hoặc H-020 (tham số cuối đường dẫn model.json). Huấn luyện từ workspace bằng python outputs/ML-Competition/experiments/nmindui_offline.py outputs/ML-Competition/results/H-020-a01.

## H-020 · Offline RL chọn nhiệt độ boost

Chờ duyệt. A là nmindui nguyên bản 350 K. B chỉ chọn 340 hoặc 350 K ở đầu block 30 phút nếu boost đang hoạt động, giữ lựa chọn trong block khi còn boost. Khi boost mới khởi động giữa block hoặc trạng thái thiếu hỗ trợ dữ liệu, dùng 350 K. Các chế độ ngoài boost, điều kiện kích hoạt, damper và các quyết định dispatch khác theo baseline gốc.

Log H-012 và H-014 cho thấy giảm gas đi kèm tác động tiện nghi khác nhau. Log cũ thiếu dữ liệu chuyển trạng thái và phân bổ hành động để dùng làm replay. Đề xuất thu cố định bốn rollout 1.440 bước trên Fairbanks 1 và 2 với seed điều phối 42 và 43 mỗi ca. Tại đầu block đủ điều kiện, chọn đều hai mức và ghi observation rút gọn, mức đã chọn, xác suất chọn, reward từng bước và trạng thái cuối block. Dừng trước train nếu thiếu 20 block đã thực thi cho bất kỳ mức nào hoặc một tòa thiếu một trong hai mức.

Huấn luyện offline CPU trên log đã khóa. Dùng IQL cho hành động rời rạc, đầu vào gồm nhiệt độ ngoài trời, độ thiếu nhiệt lớn nhất, xu hướng nhiệt gần đây, thời gian đến giờ tiện nghi, số người quan sát và áp suất yêu cầu. Objective dùng reward simulator tích lũy theo bước, không cập nhật policy trong rollout kiểm tra. Không dùng nhãn ẩn hoặc thông tin tương lai tại inference.

Đánh giá hai cặp A/B, mỗi job 600 bước, trên building_train_5/fairbanks_5 và building_train_7/fairbanks_7, tách theo tòa khỏi log train. Dùng cùng seed 42, simulator 1fb7560, config và cửa sổ trong từng cặp. Giữ để kiểm chứng thêm nếu B có thực sự chọn 340 K, score trung bình hai ca tốt hơn ít nhất 1%, mỗi ca xấu đi tối đa 1% và phạt tiện nghi có người ở mỗi ca tăng tối đa 0,001. Báo cả số block từng mức, năng lượng, gas, điện, carbon, phạt đầu giờ và ca xấu nhất. Thiếu dữ liệu thì dừng; hiệu ứng nhỏ thì tạm gác; vượt ngưỡng bảo vệ hoặc score trung bình xấu đi thì đề xuất loại. Tối đa bốn job đồng thời trên PC, 4 job thu log và có điều kiện 4 job đánh giá. H-018 và H-019 vẫn chờ duyệt. [Bằng chứng H-012](results/nmindui-H012-8adc96fd6b/comparison-three.json) · [Bằng chứng H-014](results/nmindui-R4-8ab0fbf890/comparison.json).

## Vòng tiếp theo · Dispatch · Chờ duyệt H-018 và H-019

Chạy trên PC khi laptop chưa có SSH. Fairbanks 2 đã bật cả 9 AHU nhưng zone lệch nhất còn lạnh 6,317 K lúc 05:00 và 1,886 K lúc 06:00 sáng thứ Ba. Đề xuất hai B độc lập trên Fairbanks 1 và 2, mỗi job 600 bước, dùng lại A seed 42 và simulator 1fb7560. H-018 thêm phần phạt max(e-5,0)^2/5 vào thiếu nhiệt dự báo e của từng zone, tính cùng cách cho phương án bật và tắt AHU. H-019 chỉ thêm 1.300 Pa vào lưới áp suất. Đo mức lệch, phạt tiện nghi, năng lượng, carbon và score. H-018 cần giảm ít nhất 10% phạt đầu giờ Fairbanks 2. H-019 cần thực sự chọn 1.300 Pa và giảm phạt năng lượng trung bình. Cả hai cần score trung bình tốt hơn ít nhất 1%, mỗi ca không xấu quá 1% và phạt tiện nghi khi có người không tăng quá 0,001. Nếu không kích hoạt hoặc cải thiện dưới ngưỡng thì tạm gác; nếu score trung bình xấu đi hoặc vượt ngưỡng bảo vệ thì đề xuất loại. [Log A](results/nmindui-H012-8adc96fd6b/A). Chưa triển khai hoặc chạy B.

## H-016 và H-017 · Đã duyệt kết luận

Bốn B đủ 600 bước, seed 42, simulator 1fb7560 và config khớp A. Đã duyệt loại H-016 vì score trung bình xấu hơn 1,594% và phạt đầu giờ Fairbanks 2 tăng 9,15%. Đã duyệt tạm gác H-017 vì giờ bật và reward từng bước trùng A ở cả hai ca. AI bổ sung hai biến thể độc lập, giữ A nguyên bản. Không còn job đang chạy. Phân phối qua laptop đang chờ địa chỉ SSH để kiểm tra kết nối và môi trường mô phỏng. [Bảng A/B](results/nmindui-R5-e3ba6b2cac/comparison.json).

## Vòng tiếp theo · H-016 và H-017

Người dùng duyệt tạm gác H-014 và loại H-015. Đề xuất bốn job B độc lập, mỗi hướng trên Fairbanks 2 và Fairbanks 1, chạy 600 bước, dùng lại A cùng seed 42, config và commit 1fb7560. H-016 chỉ đổi phần dự phòng trong lộ trình nâng biên dưới từ 3 lên 6 bước, giữ nhánh làm mát. H-017 chỉ tăng trần bật sớm cho ca chỉ cần sưởi từ 3,0 lên 3,5 giờ. Ghi giờ bật, mức lệch nhiệt lúc 06:00, phạt đầu giờ, năng lượng, carbon và score. Giữ để kiểm chứng thêm nếu cơ chế hoạt động, phạt đầu giờ Fairbanks 2 giảm ít nhất 10%, score trung bình tốt hơn ít nhất 1%, từng ca score không xấu quá 1% và phạt tiện nghi khi có người không tăng quá 0,001. Nếu vượt ngưỡng bảo vệ hoặc score trung bình xấu đi, đề xuất loại. Lợi ích dưới ngưỡng thì tạm gác. Chờ duyệt, chưa triển khai. [Log A](results/nmindui-H012-8adc96fd6b/A).

## H-014 và H-015 · Đã đo, chờ duyệt kết luận

Bốn B chạy song song đủ 600 bước, seed 42, simulator 1fb7560, mã băm nguồn và config khớp A. H-014 dùng 340 K ở 45/70 và 39/151 bước boost, giảm tổng gas 0,585 USD và giữ phạt tiện nghi, score trung bình tốt hơn 0,300%, chưa đủ ngưỡng 1%. H-015 giảm phạt đầu giờ Fairbanks 2 khoảng 0,43%, dưới ngưỡng 10%, và score trung bình xấu hơn 0,271%. Đề xuất giữ A, tạm gác H-014 và loại H-015. AI bổ sung biến thể và trace trong bộ chạy hiện có. Không còn job đang chạy. [Kết quả và log](results/nmindui-R4-8ab0fbf890/comparison.json).

## Vòng tiếp theo · Lô H-014 và H-015

Đề xuất bốn job B độc lập, H-014 và H-015 mỗi hướng trên Fairbanks 1 và Fairbanks 2, mỗi job 600 bước. Dùng lại hai A nguyên bản đã đủ bước, giữ seed 42, simulator 1fb7560, config và 1 native thread/job. Cả bốn chạy song song trên PC sau khi duyệt. [Đối chứng và ca thất bại H-012](results/nmindui-H012-8adc96fd6b/comparison-three.json).

H-014 chỉ chọn lại nhiệt độ trong nhánh boost: 350 K nếu áp suất yêu cầu hiện tại trên 9, 340 K nếu thấp hơn hoặc bằng, giữ thời hạn boost và các chế độ khác. Đo số bước từng mức, gas, tiện nghi và score. Giữ để kiểm chứng thêm nếu score trung bình giảm ít nhất 1%, tổng chi phí gas giảm và qua ngưỡng bảo vệ.

H-015 chỉ nâng biên dưới tiện nghi 0,10 K khi tòa có người trong giờ đầu theo lịch, giữ biên trên và nhánh trước giờ mở cửa. Đo phạt tiện nghi trong giờ đầu tại Fairbanks 2, năng lượng, carbon và score. Giữ để kiểm chứng thêm nếu phạt đầu giờ Fairbanks 2 giảm ít nhất 10%, score trung bình giảm ít nhất 1% và qua ngưỡng bảo vệ.

Ngưỡng bảo vệ chung: mỗi ca score không xấu hơn quá 1% và phạt tiện nghi khi có người không tăng quá 0,001. Đề xuất loại nếu vượt ngưỡng hoặc score trung bình xấu hơn. Nếu ít bước kích hoạt hoặc lợi ích dưới ngưỡng, chưa ưu tiên mở rộng. Chờ duyệt, chưa triển khai.

## H-012 · Đã duyệt loại sau kiểm chứng ba ca

Đã chạy đủ bốn job 600 bước trên PC cho Fairbanks 1 và 2, dùng lại cặp Fairbanks 8. Cùng seed 42, simulator 1fb7560 và config khớp trong từng cặp. Boost 340 K tốt hơn A ở Fairbanks 1 (0,807%) và Fairbanks 8 (1,056%), nhưng xấu hơn ở Fairbanks 2 (1,739%). Trung bình đều ba ca xấu hơn 0,336%. Fairbanks 2 giảm chi phí gas và điện nhưng phạt tiện nghi khi có người tăng 0,519, vượt ngưỡng 0,001. Người dùng đã duyệt loại H-012 và giữ A 350 K. Vòng kiểm chứng đã khép lại. [Bảng ba ca và log](results/nmindui-H012-8adc96fd6b/comparison-three.json).

## Vòng 3 · nmindui · Đã đo, chờ duyệt kết luận

Bốn job song song đủ 600 bước, cùng seed 42, simulator 1fb7560 và config khớp A. H-011 bỏ nới dải, có 58 zone-bước B sẽ được nới theo bộ phát hiện, score xấu 0,058%, tiện nghi không đổi, đề xuất giữ A. H-012 dùng boost 73 bước, score giảm 1,056%, gas giảm 0,436 USD và phạt tiện nghi tăng 0,00000016, đề xuất giữ biến thể để đo thêm ở ca lạnh độc lập. H-013 mức khí hồi 60% được chọn 0 lần; reward từng bước trùng A ở cả hai ca, đề xuất tạm gác. Không còn job đang chạy. Bước tiếp theo là duyệt kết luận và phạm vi kiểm chứng H-012. [Số đo và log](results/nmindui-R3-2d83de58f2/comparison.json).

AI bổ sung đúng biến thể và ghi trace trong [bộ chạy](experiments/trace_nmindui_ab.py), tái dùng evaluator và A đã lưu. Từ gốc simulator, chạy `python trace_nmindui_ab.py <notebook> <building/weather> <output> <H-ID>` bằng Python 3.12.16 với môi trường starter kit, PYTHONHASHSEED=42 và OMP/OpenBLAS/MKL/NumExpr bằng 1. File audit ghi mã băm policy và config cho từng job.

## Vòng 3 · nmindui · Lô 4 job chờ duyệt

Kế hoạch mở rộng thay cho lịch chỉ có H-011. Bốn job 600 bước chạy đồng thời trên PC: H-011 Singapore 7, H-012 Fairbanks 8, H-013 Singapore 7 và Fairbanks 8. Dùng lại A nguyên bản của hai ca, cùng seed 42, config, điểm bắt đầu, simulator 1fb7560 và 1 native thread/job. Mỗi B độc lập, output riêng. Giữ tiêu chí H-011 bên dưới.

H-012 chỉ đổi HOT_WATER_BOOST 350 → 340 K. Theo dõi số bước boost, gas, năng lượng, carbon, phạt tiện nghi khi có người và score. Giữ để kiểm chứng thêm nếu gas giảm, score giảm ít nhất 1% và phạt tiện nghi tăng tối đa 0,001. Bỏ nếu score xấu đi hoặc vượt ngưỡng tiện nghi. Nếu boost không xuất hiện hoặc tác động nhỏ, chưa đủ bằng chứng.

H-013 chỉ thêm 0,60 vào RECIRCULATIONS. Ghi số AHU-bước chọn 60%, điện, gas, carbon, phạt tiện nghi và score. Giữ để kiểm chứng thêm nếu có chọn 60%, score trung bình đều hai ca giảm ít nhất 1%, mỗi ca không xấu quá 1% và phạt tiện nghi mỗi ca tăng tối đa 0,001. Bỏ nếu score trung bình xấu đi hoặc vượt ngưỡng bảo vệ. Nếu phương án hiếm khi được chọn hoặc tác động nhỏ, chưa đủ bằng chứng. Chưa sửa hoặc chạy biến thể. [Log A](results/nmindui-A-cb9bff4076).

## Vòng 3 · nmindui · Chờ duyệt H-011

Đề xuất một lượt B 600 bước Singapore 7, ghép A nguyên bản đã lưu, seed 42 và simulator 1fb7560. Trong H-010 ở cùng ca, phần reward từng bước trùng byte với A và diagnostic ghi nhận 30 zone-bước nới dải. Diagnostic thuộc H-010, chưa xác nhận cờ nới dải theo từng bước của A. B giữ bộ phát hiện người rời phòng và chỉ vô hiệu hóa áp dụng nới dải trong _targets. So score toàn cửa sổ, phạt tiện nghi khi có người, năng lượng và carbon; ghi cờ nhả zone dự kiến dưới B. Nếu B cải thiện ít nhất 1% score và phạt tiện nghi tăng không quá 0,001, đưa B vào diện kiểm chứng thêm. Nếu B làm xấu score hoặc vượt ngưỡng tiện nghi, giữ A. Hiệu ứng nhỏ hoặc không có cơ hội kích hoạt thì chưa ưu tiên mở rộng. Chưa triển khai B. [Log đối chứng](results/nmindui-A-cb9bff4076) · [Diagnostic H-010](results/nmindui-B-7390a888ec/H-010-building_train_8-singapore_7/audit.json).

## Vòng 2 · nmindui · Đã duyệt bỏ H-009 và H-010

Cả ba B đủ 600 bước, chạy trên PC với seed 42 và simulator 1fb7560. Mã băm nguồn A và config khớp log đối chứng. AI bổ sung hai thay đổi riêng trong bộ chạy, ghi mã nguồn thực thi theo từng job và viết script đối chiếu. Người dùng đã duyệt bỏ cả hai. H-009 giảm điện trước 06:00 nhưng score xấu 0,758% và phạt tiện nghi giờ đầu tăng 0,04937. H-010 cho reward từng bước trùng A ở Singapore và cải thiện score 0,00474% ở Fairbanks, dưới ngưỡng giữ. Vòng này đã khép lại, với nmindui nguyên bản làm baseline cho vòng tiếp theo. [Log và bảng đối chiếu](results/nmindui-B-7390a888ec/comparison.json).

## Vòng 2 · nmindui · Lô B đề xuất, chờ duyệt

Đề xuất ba job 600 bước chạy cùng lúc trên PC. H-009 giới hạn cửa sổ làm mát trước giờ tiện nghi ở 15 phút khi toàn bộ sai lệch chỉ theo chiều nóng, thử trên building_train_8/singapore_7. H-010 chỉ tăng ELECTRIC_WEIGHT từ 1,9 lên 2,5 trong dispatch, thử riêng trên Singapore 7 và Fairbanks 8. Cả hai đối chiếu độc lập với A trong [log đã kiểm chứng](results/nmindui-A-cb9bff4076). Tạm gác nhánh tăng lead_scale khi tòa trống. Chưa triển khai hoặc chạy B.

## Vòng 1 · nmindui · Đã đo A

Ba ca A được duyệt đã hoàn tất song song trên PC, mỗi ca 600 bước và đủ sáng thứ Hai, thứ Ba. A dùng nguyên policy từ notebook đã xác minh SHA-256, simulator 1fb7560, seed 42. [Script ghi trace](experiments/trace_nmindui.py) · [Log từng ca và cấu hình](results/nmindui-A-cb9bff4076).

Ở cả Atlanta 2, Fairbanks 8 và Singapore 7, cuộc kiểm tra sáng thứ Hai lúc 06:00 diễn ra khi 0 người và mọi zone ước tính trong dải. Hệ số lead_scale giảm 1,00 → 0,96, không quan sát thấy nhánh tăng. Lệnh bật AHU sáng thứ Ba lần lượt tại 05:30, 04:50, 05:30 theo đồng hồ simulator. Fairbanks 8 phù hợp nhất để cân nhắc A/B nếu đổi câu hỏi sang việc có nên giảm lead_scale khi tòa còn trống. Chưa có ca xác nhận cơ chế tăng lead_scale khi tòa còn trống, nên chưa đề xuất triển khai B theo giả thuyết đó.

## Vòng 1 · Baseline nmindui · Chờ duyệt

Bản nhóm lưu là smartbuildingbynmindui.ipynb, policy HeatBalanceDispatchPolicy với mã băm nguồn 43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b, đã đối chiếu với cell code. Notebook có output tổng hợp cho building_train_1/atlanta_2 nhưng không chứa log theo bước để kiểm tra khởi động. Hồ sơ ngoài ghi Kaggle version 375312439, chưa xác nhận version ID đó tương ứng với file local.

Hướng ưu tiên chờ duyệt là kiểm tra liệu _targets cập nhật lead_scale theo nhiệt độ phòng trước khi tòa có người và kéo dài khởi động sáng sau hay không. Nguồn gợi ý là X-10 và I-002; cả hai đo trên controller khác. Đề xuất đầu tiên chỉ chạy A nguyên bản 600 bước từ đầu kịch bản public building_train_1/atlanta_2 để quan sát hai buổi sáng. Nếu log xác nhận hiện tượng, trình lại đối chứng B chỉ đổi điều kiện cập nhật lead_scale để yêu cầu có người. Chưa chạy simulator hoặc triển khai B.

## BENCH-8J-CHECK · 05/12/2026 · Kiểm chứng 4 và thử 5 có điều kiện

Đọc quy tắc repo và tái dùng nguyên lô A–H của BENCH-8J-f97dd41d0f. Cùng pid_water, seed 42, 1.440 bước/job, Python 3.12.16, simulator 1fb7560 và 1 native thread/job. Chạy từ workspace bằng `py outputs/ML-Competition/experiments/check_eight_jobs.py --limits 3 4`. Cặp mới cho 3 = 417,74 giây và 4 = 366,55 giây; cặp cũ 4 = 388,60 và 3 = 424,65 giây. Trung bình hai cặp: 3 = 421,20; 4 = 377,58 giây; tiết kiệm 43,62 giây (10,36%). 4 thắng cả hai thứ tự, chênh trung bình lớn hơn dao động giữa hai lần của mức 4 (22,05 giây) và mức 3 (6,91 giây), đạt tiêu chí thực dụng đã công bố trước chạy.

Vì đạt điều kiện được duyệt, chạy tiếp `py outputs/ML-Competition/experiments/check_eight_jobs.py --limits 4 5`. Đối chứng mới 4 = 370,72 giây; 5 = 352,88 giây, tiết kiệm 17,84 giây (4,81%). CPU trung bình 48,14% và 56,96%; RAM toàn máy đỉnh 9,55 và 9,74 GiB. Ưu thế mức 5 còn sơ bộ, nhỏ hơn khoảng dao động 22,05 giây đã quan sát của mức 4. Khuyến nghị dùng 4 làm mặc định đã kiểm chứng hai thứ tự; 5 là ứng viên nếu cần throughput, cần thêm cặp đảo thứ tự được duyệt để tăng độ chắc chắn.

Cả 32 job mới đã hoàn tất, mỗi job đủ 1.440 bước; total reward, score, mọi dòng reward component và timeseries khớp chính xác lượt cũ. File theo dõi bằng Git giữ nguyên mã băm. Thư mục CHECK-f634954510 ghi nhận lỗi kiểm tra tuple/list trong manifest trước khi có job simulator nào chạy; đã sửa ở bộ điều phối, bảo toàn log cũ. Không còn job benchmark đang chạy. Bước tiếp theo chờ người dùng chọn có đo thêm; chưa có ngân sách bổ sung. [Cặp 3 → 4](results/BENCH-8J-CHECK-00e5e25a39) · [Cặp 4 → 5 và CSV tất cả cặp](results/BENCH-8J-CHECK-05189bc0c3/all_pairs.csv) · [Script](experiments/check_eight_jobs.py).

## BENCH-8J · 05/12/2026 · Giới hạn 4 trước, 3 sau

Đã hoàn tất hai lượt được duyệt trên PC, cùng hàng đợi 8 scenario A–H, pid_water, seed 42, 1.440 bước/job và 1 native thread/job. Lệnh từ workspace: `py outputs/ML-Competition/experiments/compare_eight_jobs.py`. Tái dùng môi trường BENCH-3J, Python 3.12.16 và simulator commit 1fb75606d12e016463fbc63de704967c5b2bf9d5; mã băm tất cả file được Git theo dõi giữ nguyên xuyên suốt hai lượt.

Giới hạn 4 mất 388,60 giây; giới hạn 3 mất 424,65 giây. Giới hạn 4 tiết kiệm 36,05 giây, 8,49%. CPU toàn máy trung bình 51,56% và 41,31%; RAM toàn máy đỉnh 9,84 và 9,20 GiB. Cả 16 rollout exit code 0, đủ bước. Tổng reward, score, mọi dòng reward component và timeseries khớp chính xác cho từng job giữa hai lượt. Tạm chọn 4 cho lô tương tự. Mỗi mức mới một lượt, lợi thế vừa phải; bước tiếp theo đề xuất đo đảo thứ tự 3 trước, 4 sau khi người dùng duyệt, rồi cân nhắc 5. Không còn job đang chạy. [Kết quả từng job](results/BENCH-8J-f97dd41d0f/comparison.csv) · [Tổng hợp](results/BENCH-8J-f97dd41d0f/overview.csv) · [Log và cấu hình](results/BENCH-8J-f97dd41d0f) · [Script](experiments/compare_eight_jobs.py).

## BENCH-3J · 05/12/2026 · Giới hạn 2 và 3 job

Benchmark được người dùng duyệt, 1.440 bước/job, pid_water nguyên bản, seed 42. A building_train_1/fairbanks_1, B building_train_2/phoenix_6, C building_train_4/denver_2 lấy từ config benchmark có sẵn. Giữ commit, Python và native thread như BENCH-2J. Giới hạn 2 job chạy trước mất 257,21 giây; giới hạn 3 job chạy sau mất 211,83 giây, tiết kiệm 45,38 giây (17,64%). Sáu rollout thành công, đủ 1.440 bước; tổng reward, reward component và timeseries của từng job trùng chính xác giữa hai chế độ. Nên dùng tối đa 3 job cho workload đã đo. Một lượt mỗi chế độ, chưa tách ảnh hưởng thứ tự/cache và tải nền. Việc duyệt đã hoàn tất, không còn lượt đo đang chạy. Bước tiếp theo nếu cần khái quát sang controller khác là duyệt benchmark riêng. [CSV](results/BENCH-3J-9046b85dfe/comparison.csv) · [Log và manifest](results/BENCH-3J-9046b85dfe) · [Script](experiments/compare_three_jobs.py).

## BENCH-2J · 05/12/2026 · Đã đo local

Hai job pid_water 288 bước A building_train_1/fairbanks_1 và B building_train_2/phoenix_6 trên i3-10100, commit 1fb7560. Chạy song song trước mất 67,07 giây; tuần tự sau mất 83,99 giây. Tiết kiệm 16,92 giây, 20,15%. Cả bốn rollout đủ bước, tổng reward và toàn bộ 288 dòng reward component của từng job trùng giữa hai chế độ. Nên dùng hai job cùng lúc cho workload này. Một lượt mỗi chế độ, có ảnh hưởng cache/thứ tự. Python 3.12.16 khôi phục, dùng package simulator đã pin, giới hạn native thread 1 mỗi process giống benchmark có sẵn. Bước tiếp theo nếu cần độ ổn định là lặp và đảo thứ tự theo ngân sách được duyệt. [Số đo và log](results/BENCH-2J-6d799a10b5/comparison.json) · [Script](experiments/compare_two_jobs.py).

## Bàn giao 30/11 · E-004 · GNN imitation

Hướng do người dùng chọn là tái lập GNN của Panoras, chưa huấn luyện lại. Smoke 288 bước và Fairbanks 1 đầy đủ đều hoàn tất trên starter 1fb75606d12e016463fbc63de704967c5b2bf9d5. Score một scenario 0.0479978218, reward -414.70118037, 8640 lần GNN forward, 596.53 giây. Kaggle cần phiên đăng nhập để kiểm tra notebook riêng tư, Public Score đang chờ duyệt submit. [Manifest](results/E-004/verification.json) · [Cách chạy](results/E-004/README.md).

Mục tiêu là xây một policy HVAC dùng được trên tòa nhà mới. Score thấp hơn tốt hơn.

## Trạng thái bàn giao

**E-003 · Chốt V0, tạm dừng triển khai giả thuyết.** V0 và V-best hiện cùng là pid_water nguyên bản. Desktop chạy đúng một scenario building_train_8/fairbanks_8 ở hai phiên bản, mỗi lượt 8.640 bước. Tại 3bb6c3265d8c361e3aad518525773b3db0da8dbe, tổng reward −667.2827985863423 khớp chính xác file staff, score 0.0772318054, 384.70 giây. Dùng lệnh và bộ package trong [hướng dẫn tái lập](results/V0-55c0ecadc17f4ea4a9559323f928528b/README.md) từ checkout của commit cần kiểm tra. [Log phân tích bản staff](results/V0-staff-99ef1831902a4dcb986629d7edb29b05/analysis.txt). Tại 1fb7560 của dự án, score 0.1114179878, 328.37 giây. Mỗi thử nghiệm tương lai cần ghép V0 và biến thể trên cùng commit. Giờ đầu có người chịu 22.8% tổng phạt tiện nghi ở bản staff và 20.4% ở bản dự án. Đây mới là một tòa và một khí hậu. Bước tiếp theo là nhóm đọc biểu đồ, rà ca đầu giờ và duyệt hướng nghiên cứu sau.

Đã chạy smoke test E-001 và phân tích baseline E-002 trên desktop. H-001 đã loại khỏi ưu tiên. H-002 có quan sát hỗ trợ cơ chế và đang chờ duyệt phương án đối chứng.

Theo hướng mới tập trung vào score của controller, đã lập danh sách để nhóm duyệt trong [hypotheses.md](hypotheses.md). H-005 là hướng ML chính, học đáp ứng nhiệt từng zone trên CPU. H-006 là phép thử nhỏ nhất, kiểm tra đơn vị ở nhánh lấy gió ngoài. H-002 có log tại chỗ làm căn cứ. Đã đối chiếu preprint, mã nguồn và số baseline chính thức, chưa chạy thêm simulator hay viết policy. Bước tiếp theo là nhóm chọn giả thuyết và duyệt đối chứng. Đợt chạy dài cần duyệt riêng.

## Mốc

- 4/12 — baseline, đồ thị và giả thuyết đầu tiên.
- 11/12 — so sánh trên cùng kịch bản, notebook và báo cáo nháp.
- 12/12 — nộp BTL.

## Bàn giao 29/11/2026

H-003 và H-004 đang chờ duyệt. Kết quả H-001 và H-002 nằm ở các mục E-001 và E-002 bên dưới.

## BENCH-HVAC-001 · Throughput hai máy

Hướng ML đã chọn là MLP nhỏ chạy CPU cho controller. H-004 ghi thiết kế và tiêu chí đề xuất chờ duyệt, chưa có rollout hoặc kết quả mô hình. Mốc leaderboard public đã xác minh đến hạng 99, score 0.00956. Điểm hạng 200 chưa đọc được trong phiên này.

Đã thêm cấu hình dùng chung và script đo throughput, đối chiếu hai máy và tính tỷ lệ chia việc. Hướng dẫn ở [benchmark_hvac.md](experiments/benchmark_hvac.md). Đã kiểm tra ma trận worker, phép so sánh và thư mục riêng cho mỗi lượt chạy bằng evaluator giả lập trên Windows. Chưa có số đo simulator của desktop hoặc laptop. Bước tiếp theo là chốt commit starter kit, smoke test mỗi máy và chạy ma trận worker sau khi nhóm duyệt ngân sách thời gian.

## E-001 · Sàng lọc H-001

Người dùng duyệt H-001 ngày 29/11/2026. Kiểm tra mã nguồn cho thấy `pid_water` có thể yêu cầu bật bơm khi bất kỳ AHU nào cần hoạt động. E-001 chạy `pid_water` trên `building_train_1/fairbanks_1` trong 288 bước và thử biến thể nếu baseline có lệnh bật bơm ở bước đủ điều kiện. Những bước đó có số người quan sát bằng 0 và cả hai cờ comfort hiện tại và sau 60 phút đều tắt. Biến thể sửa một action nhị phân, `hws/supervisor_run_command`, mà simulator áp dụng cho cả bơm và nguồn nhiệt. Seed Python/NumPy là 42, seed simulator do Gin quy định. Kết quả ghi trong `results/E-001/` theo ID lần chạy. Log này dùng để xác minh có cơ hội can thiệp, còn lệnh bật và bơm thực sự tiêu thụ điện cần được phân biệt khi phân tích. Một cửa sổ không ghi nhận cơ hội chỉ loại được cửa sổ đó.

Đã cài starter kit trong `work/starter-kit/.venv` trên desktop i3-10100. Chạy thành công hai rollout 288 bước ở commit `1fb75606d12e016463fbc63de704967c5b2bf9d5`, với `PYTHONHASHSEED=42` và `MPLBACKEND=Agg`. [Manifest và phiên bản package](results/E-001/20261129T075517Z-b8dk2_gf/manifest.json). Baseline có 2 lệnh bật bơm ở 276 bước đủ điều kiện. Biến thể làm tăng chi phí năng lượng và carbon trong cửa sổ này. Xem I-001 để đối chiếu hai đỉnh chi phí. Cửa sổ không có người nên chưa kiểm chứng được comfort giờ đầu. Đã tái lập biến thể 288 bước để kiểm tra hai đỉnh 05:05 và 05:10. Reward trùng kết quả cũ, phép tính từng bước khớp trong sai số `2.98e-9`; các đỉnh có gas và điện thực sự được ghi trong reward component của simulator khi hệ bật lại. Kết quả bất lợi trong cửa sổ này và phạm vi action gồm cả nguồn nhiệt. H-001 đã loại khỏi ưu tiên theo quyết định của người dùng, không chạy đủ 30 ngày. [Chẩn đoán hai đỉnh](results/E-001/peaks-20261129T083313Z-c79561e2.json)

## E-002 · Quan sát baseline cho H-002

Chạy `pid_water` 336 bước mỗi scenario trên `building_train_8/fairbanks_8` và `building_train_8/singapore_7`, cùng commit starter kit và seed 42 của E-001. Hai cửa sổ có tổng cộng 282 lượt AHU-bước trong giờ tiện nghi và có người theo observation. Có 50 lượt AHU-bước mà trung bình che một zone lệch nhiệt. Mức lệch ẩn lớn nhất 3.85 K và chưa gặp ca che lệch quá 5 K. Đây là cơ sở đề xuất kiểm chứng lợi ích của phép tổng hợp zone, với phạm vi hiện tại là hai cửa sổ của cùng một tòa. Xem I-002 để đọc từng scenario và ca cụ thể.

Bước tiếp theo là chốt đối chứng và cách chọn chiều nóng/lạnh khi cả hai cùng xuất hiện, rồi xin duyệt H-002 trước khi sửa controller. Chạy lại chẩn đoán bằng Python của starter kit và `experiments/diagnose_baseline.py baseline --starter-kit <checkout>`. Dùng mode `peaks` để tái lập phần kiểm tra E-001. [Log E-002](results/E-002/baseline-20261129T083321Z-2ffaad6a.json)

Ngày 30/11, nhóm đã rút gọn hai trang điều hướng. [Hồ sơ thực nghiệm](experiments/ho-so-nghien-cuu.md) giữ thiết kế và bằng chứng cũ để đối chiếu khi xét đề xuất.

## E-005 · H-008 hoàn tất trên CPU

Đã chạy hai mô hình huấn luyện lại trên hai tòa giữ riêng. Điểm của bản thêm cạnh cao hơn trên cả hai, nên giữ GNN đối chứng. Chưa submit Kaggle. Bước tiếp theo nếu xét lại giả thuyết là rà sai lệch tiện nghi theo phòng ở cùng timestamp. [Thiết kế, biểu đồ và kết quả E-005](results/E-005/README.md)

Ngày 30/11 đã hoàn thành [rà soát nguồn công khai](references.md) và lập [External Insights](insights.md#external-insights) để nhóm chọn câu hỏi tiếp theo. Phiên này chỉ nghiên cứu tài liệu.

## Hướng ưu tiên · Chẩn đoán boost 350 K tại Fairbanks 1

Đối chiếu 30 cặp theo [manifest](results/nmindui-scan30-268e2b67/manifest.json), gồm hai log A dùng lại từ H-020. Ghép startup với reward theo timestamp kết thúc sau 5 phút. Từ 07:00, lọc giờ tiện nghi, có người theo observation, late_k <= 0 theo ước tính của policy và boost_step = 1. Có 730 bước trên 8/30 ca, riêng Fairbanks 1 có 213 bước. Tổng phạt năng lượng và carbon trong các bước này, tính theo trọng số score, bằng 13,60% tổng phạt quan sát. Mức tiết kiệm tiềm năng chưa được đo.

Chờ duyệt một lượt A Fairbanks 1 trên PC, seed 42, 1.440 bước, simulator 1fb7560 và policy theo manifest. Tái dùng [lệnh A gốc](results/nmindui-scan30-268e2b67/building_train_1-fairbanks_1/command.json) với output mới và chỉ bổ sung log chẩn đoán. Ghi pressure mà policy tính, thời gian boost còn lại trước/sau gia hạn, nhiệt nước quan sát và setpoint; đối chiếu số bước, score và reward từng bước với A cũ. Đếm các đoạn liên tiếp pressure <= 9 trong 213 bước. Nếu có đoạn dư rõ, trình duyệt riêng A/B Fairbanks 1 và 2 theo ngưỡng người dùng nêu. Phiên này chỉ đọc log và code.

### Chẩn đoán Fairbanks 1 đã hoàn tất

[A có log áp suất](results/boost-diagnostic-39865de0/startup.csv) chạy đủ 1.440 bước trong 98,57 giây trên PC, cùng config và seed 42. [Score](results/boost-diagnostic-39865de0/A/summary.json) là 0,04027443209485379. Timestamp và mọi cột reward theo bước khớp chính xác với A cũ. [Lệnh](results/boost-diagnostic-39865de0/command.json) và [runner](results/boost-diagnostic-39865de0/trace_boost.py) dùng lại pipeline A, AI chỉ thêm ghi log. Một lượt trước đó thiếu đối số số bước và mặc định chạy 600 bước, lưu riêng trong results/boost-diagnostic-511fd9c1 và loại khỏi phân tích.

Trong 213 bước đã lọc, 140 bước có pressure <= 9, chia thành [6 đoạn liên tiếp](results/boost-diagnostic-39865de0/low-pressure-runs.csv). Hai đoạn dài nhất có 35 bước mỗi đoạn. Tại 15:20 ngày 5/1, pressure 6,26, còn 19 bước boost và nước quan sát lẫn setpoint đều là 350 K. Kết quả cho thấy boost có thể kéo dài do bộ đếm ở Fairbanks 1, còn hiệu quả thoát sớm cần đo A/B. Đề xuất trình duyệt Fairbanks 1 và 2, mỗi ca 1.440 bước, tái dùng A đã đối chiếu. B chỉ đổi điều kiện thoát boost về 332 K. Chưa chạy B.

## E-023 · H-023 thoát boost 350 K

Hoàn tất hai ca B trên PC, đủ 1.440 bước mỗi ca và xác minh đối chứng A. Score trung bình tăng 0,05927%, không đạt ngưỡng giảm 1%. Đề xuất giữ A. [Thiết kế, lệnh, kết quả và log](results/H-023-683266d9/README.md).

## nmindui · Baseline 30 ca × 8.640 bước

Đã xác minh đủ 30/30 ca A, mỗi ca 8.640 bước với reward hữu hạn. Score trung bình 0.0066860805, thời gian hàng đợi tích lũy 7146.51 giây. Chạy trên PC tối đa 4 job vì laptop từ chối SSH. Seed 42, simulator 1fb7560, hash policy và config khớp. Có 30/30 tiền tố 1.440 bước khớp từng dòng với log trước. Dùng lại runner A, bỏ hook log ngắn làm gián đoạn fallback gốc và ghi riêng các lỗi fallback trong audit. Không dùng lại log 1.440 bước như kết quả hoàn tất. [Score](results/nmindui-full30-6ef9f365/scores.csv) · [Manifest và log](results/nmindui-full30-6ef9f365/manifest.json).

## Kiểm tra cú giảm nhiệt VAV_84 ngày 20/2

Đối chiếu mapping xác nhận zone_82_temp là VAV_84. Trạng thái VAV sau bước giảm từ 292,863 K lúc 07:05 xuống 289,327 K lúc 07:10, rồi 287,354 K lúc 07:15 và 286,229 K lúc 07:20. Occupancy reward bằng 0 trong cửa sổ. Tracker đọc trực tiếp vav.zone_air_temperature để ghi timeseries. Full scan không lưu raw observation và estimate của controller, nên chưa thể lập bảng ba tín hiệu hoặc quy lỗi cho sensor. Muốn xác minh đầy đủ cần chạy lại A từ đầu tới cửa sổ này với log chỉ đọc hoặc có snapshot đầy đủ trước cửa sổ. Chưa chạy thêm.

## H-024 · Hot Storage340 đã hoàn tất

SSH qua IP cũ timeout, nhưng hostname DESKTOP-IUOGKBS với HostKeyAlias=192.168.120.12 kết nối đúng personal và khớp host key. Bảy job đã được xếp trên PC, hoàn tất 1.440 bước mỗi ca trong 370,34 giây, dùng lại đủ bảy A. Score trung bình tăng 1,05555%, có ca xấu hơn 3,02171%, tiện nghi tăng tối đa 1,52809. Không đạt tiêu chí giữ. [Nguồn, khác biệt implementation và kết quả](results/H-024-893a7632/README.md) · [So sánh đầy đủ](results/H-024-893a7632/comparison.csv).

## Vòng rà log 30 ca đầy đủ · 6/12/2026

Đã kiểm manifest và phân tích log A hiện có. Đề xuất duyệt lại H-018 theo phạm vi bảy ca 1.440 bước, có ghi hạn chế cửa sổ chưa bao đỉnh Fairbanks 1 ngày 9/1. Chưa chạy simulator. [Hai phát hiện, đối chứng và kế hoạch](results/log-review-20261206/README.md).

## H-018 · Hoàn tất sàng lọc bảy ca

Bảy B đủ 1.440 bước, dùng lại A đã xác minh. Score, reward từng bước, timeseries và AHU trùng A. Phạt bổ sung có giá trị ở bốn ca nhưng chưa tạo khác biệt quan sát. Đề xuất tạm gác, chờ quyết định. [E-018](results/H-018-070122b5/README.md).

## Chọn H-021 sau khi tạm gác H-018

Theo quyết định người dùng, H-018 tạm gác. Rà thêm log cho thấy tín hiệu kiểm tra biên sưởi ở nhiều ca, bao được trong cửa sổ 1.440 bước. Chọn H-021 để trình duyệt bảy B, chưa triển khai. [Bằng chứng, nguồn và tiêu chí](results/log-review-20261206/README.md#lựa-chọn-tiếp-theo--h-021).

## H-021 · Hoàn tất bảy ca

Đã đọc AGENTS.md remote c42b1e2 và chạy bảy B đủ 1.440 bước trên PC, dùng lại A khớp cấu hình. Score trung bình giảm 0,34062%, tiện nghi có người tăng tối đa 0,07293447 vượt ngưỡng 0,001. Đề xuất loại cấu hình, chờ quyết định. [E-021](results/H-021-adfccf7d/README.md).

## H-021 · Đủ 30 đối chứng 1.440 bước

Tái dùng 7 B và 30 A đã kiểm, chạy mới 23 B giữ nguyên mã, hết 1.443,05 giây trên PC. Score trung bình giảm 0,266698%, 17 ca tốt hơn, 13 trùng, 0 xấu. Theo tiêu chí cũ chưa đạt ngưỡng score và 11 ca vượt bảo vệ tiện nghi. Theo mục tiêu score, đây là cải thiện nhỏ có đánh đổi tiện nghi, chờ người dùng quyết định. [Đối chứng đủ 30 ca](results/H-021-all30-877f9bbd/README.md).

## Điều chỉnh lịch H-021 theo yêu cầu người dùng

Giữ ba ca tòa 5 đang chạy trên laptop tới khi hoàn tất và kéo log về PC. Không giao thêm ca laptop và không chạy trùng chúng trên PC. Ba ca bổ sung Denver 3/Fairbanks 5 của tòa 5 và Atlanta 1 của tòa 8 đã khởi chạy trên PC trong lô riêng H-021-extra3-ddc99504. Toàn bộ 20 ca gốc đã bắt đầu nên không có ca đang chờ phân máy. Từ các lượt sau mặc định chỉ dùng PC tối đa 4 job, laptop chỉ dùng lại khi người dùng yêu cầu.


## H-021 · Đủ 20 ca sau điều chỉnh lịch

Đã dừng ba ca laptop theo yêu cầu và thu file hiện có; hoàn tất ba ca PC bổ sung. Tổng 20 ca đủ 8.640 bước, 17 PC + 3 laptop, mọi tiền tố B khớp log ngắn. Score trung bình giảm 0.342173%, 15 tốt hơn, 5 trùng, 0 xấu; 13 ca vượt tiện nghi cũ. Danh sách đã đổi theo yêu cầu khi có kết quả một phần, manifest cũ giữ nguyên. Chờ quyết định. [Đối chứng và thời gian theo máy](results/H-021-final20-revised/README.md).

## Benchmark throughput PC/laptop · Chờ laptop kết nối

Theo yêu cầu so tốc độ hai máy trên cùng công việc, chốt lô sáu ca Fairbanks 1, Fairbanks 2, Fairbanks 4, Fairbanks 5, Fairbanks 7 và Fairbanks 8; mỗi tòa một ca, H-021 đóng băng, seed 42, simulator/config như đối chứng hiện có, 1.440 bước mỗi job và một native thread/job. PC giới hạn 4 job, laptop đo hai lượt giới hạn 2 rồi 3, cùng thứ tự lô và output mới. Đo makespan toàn lô và thời gian từng job, kiểm reward từng bước khớp giữa các lượt. Throughput = 6/makespan, lấy laptop tốt nhất chia PC; nếu <=20% thì ngừng dùng laptop theo tiêu chí người dùng. Mỗi mức một lượt nên kết quả là sơ bộ; PC mức 4 dùng giới hạn hiện hành.

Hai lần ssh smart-laptop đều lỗi Could not resolve hostname desktop-iuogkbs: No such host is known. Chưa chạy benchmark hoặc giao job laptop. Chờ người dùng khôi phục kết nối alias trước khi thực hiện lô so sánh.

## Tận dụng số đo throughput đã có

PC khởi chạy đồng thời với laptop lúc 14:44:46. 14 ca PC xong lúc 15:36:52, khoảng 3.126,80 giây; ba ca laptop xong lúc 15:41:34, khoảng 3.408,89 giây. Throughput lô thực tế xấp xỉ PC 16,12 ca/giờ và laptop 3,17 ca/giờ, tỷ lệ 19,66%. Hai lô khác thành phần tòa nên tỷ lệ này chỉ mô tả lịch đã chạy, chưa tách tốc độ máy khỏi độ nặng công việc.

So cùng tòa 4, A đủ kỳ trước trên PC mất 1.050–1.074 giây/job; B đủ kỳ laptop mất 3.338–3.347 giây/job. So cùng B và cùng ba scenario, PC 1.440 bước mất 296,60–305,60 giây/job, laptop 8.640 bước mất 3.338–3.347 giây/job; quy về bước/giây laptop khoảng 53–55% PC trên một job, nhưng khác độ dài và tải đồng thời. Không suy throughput toàn máy chính xác từ các so sánh khác điều kiện này.

Có thể dùng ngay số đo thực tế để chọn mặc định chỉ PC theo quyết định hiện hành. Chưa có bằng chứng sạch rằng laptop cùng workload chỉ đạt <=20% PC. Không cần chạy thêm chỉ để báo số liệu của lượt đã có.

## Cập nhật hướng dẫn PC và rà mức 5 job

Theo yêu cầu, đã bỏ phần phân phối laptop và SSH khỏi AGENTS.md, đồng bộ README. Mặc định PC tối đa 4 job. Bằng chứng cũ là các cặp pid_water 1 vs 2 (288 bước, hai ca), 2 vs 3 (1.440 bước, ba ca), 3 vs 4 (1.440 bước, tám ca, hai thứ tự), 4 vs 5 (1.440 bước, tám ca, một cặp). Mức 5 tốt hơn 4 là 4,81% trong cặp duy nhất, nhỏ hơn dao động 22,05 giây đã thấy giữa các lượt mức 4. Chưa có so 1–5 trên cùng một lô hoặc xác minh 5 tốt hơn với nmindui/H-021.

## H-021 · Chuẩn bị notebook Kaggle

Đã xuất notebook riêng tại [H-021 Kaggle](results/H-021-kaggle/h021-narrowcoldside.ipynb). Notebook giữ giao diện SmartBuildingsInferenceServer của nmindui, mang metadata competition input 157303, chạy CPU với Internet tắt và in hash cùng thời gian gateway. Kiểm tra cú pháp các cell và đối chiếu nguyên văn mã nhúng với policy H-021 đã đánh giá, SHA-256 05c6628f17e3604893cd22dc1974050620727461621c30b038982836e5e780a7. [Diff controller](results/H-021-kaggle/controller.diff). Phiên trình duyệt tự động lỗi khởi tạo kernel assets (Windows error 3) và môi trường CLI chưa có xác thực Kaggle. Chưa tạo được phiên bản từ xa hoặc xác minh output gateway.

## Rà log A và H-021 theo thời gian có người

Đã đọc lại 30 A và 20 cặp H-021 đủ kỳ. B giảm phạt chủ yếu sau giờ đầu có người, còn lúc trống và giờ đầu bù mất 23,62% phần cải thiện. Phạt tăng ở một số bước đầu ngày dù biên chưa đổi tại bước đó; các ca tăng tiện nghi mạnh cũng có nhiều lần phòng rơi dưới 294 K. Ưu tiên xác minh estimate theo phòng trước action và occupancy từng phòng nếu có. Phiên này chỉ đọc log. [I-032 đến I-034](results/h021-log-review/README.md).

## Phân nhóm thời tiết 20 ca H-021

Đọc manifest cuối và log H-021 nguồn, xác nhận mỗi ca 8.640 bước. Phân nhóm theo nhiệt độ outside_air trung bình cả kỳ (K chuyển sang °C), score = -avg_reward. Ba ca trung bình dưới 0°C chiếm 47,45% tổng score của 20 ca; hai ca trên 30°C chiếm 15,27%. Score trung bình toàn lô 0,007685076583. Bảng và số liệu từng ca: results/H-021-final20-revised/weather-regimes/regimes.csv và scenarios.csv. Đây là phân rã B, chưa phải so hiệu quả A/B theo thời tiết; không chạy simulator.

Đã ghép comparison.csv segment=full với đúng 20 ca để thêm đối chứng A theo nhóm thời tiết. Mức giảm score tương đối tính bằng (mean A - mean B)/mean A, không lấy trung bình phần trăm từng ca. Kết quả và score A/B đầy đủ: results/H-021-final20-revised/weather-regimes/regimes-ab.csv. Nhóm cực nóng trùng A; các nhóm còn lại giảm score ở mức khác nhau.

## Ưu tiên cực lạnh · 7/12/2026

Đã phân tích 6 log A/H-021 Fairbanks 1/2/8 đủ 8.640 bước, chỉ đọc dữ liệu. Script experiments/review_cold.ps1 kiểm timestamp và phép tổng hợp reward từng dòng; hồ sơ results/cold-review-20261207/README.md, periods.csv, deep-events.csv. Ghi I-035–037; chưa có bằng chứng cơ chế đủ chắc để tạo H mới. Đính chính chat: normalized_* chưa chứa trọng số objective 0,6/0,2/0,2; đã xác nhận tổng thành phần khớp -agent_reward. Giả định tập chấm nhiều cực lạnh chỉ dùng để ưu tiên. Bước tiếp theo soi chi phí vận hành sưởi Fairbanks 1 và đối chứng 2/8, tránh lặp các biến thể hạ boost đã thử. Chưa sửa controller, chạy mới, commit hoặc push.

## Soi vận hành cực lạnh · 7/12/2026

Đã đọc sáu log A/H-021 và code _targets/_sense. Bốn ngày hoàn chỉnh không có người vẫn chạy AHU buổi sáng ở cả ba ca; ghi I-038/039 và hồ sơ results/cold-operation-20261207/README.md. Script experiments/review_cold_operation.ps1 chỉ đọc log. Ứng viên giảm thời gian xác nhận trống từ 60 xuống 30 phút cần kiểm tra count quan sát và người đến muộn trên đủ 30 ca trước khi chốt H; chưa đổi hypotheses hoặc controller, chưa chạy simulator. Chưa biết lợi ích thật vì trạng thái có thể ảnh hưởng các bước sau. Không commit/push.

## H-025 · Đang kiểm chứng ba ca cực lạnh

Người dùng duyệt thử cơ chế xác nhận trống 30 phút trước khi mở rộng. Chạy B nmindui gốc chỉ đổi EMPTY_CONFIRM_HOURS=0.5, Fairbanks 1/2/8 mỗi ca 8.640 bước để bao các ngày trống giữa kỳ, seed 42, simulator 1fb7560, ba job PC và một native thread/job. Không ghép H-021; báo đối chiếu H-021 như mốc riêng. Runner experiments/run_empty30.py, manifest results/H-025-empty30-d8af5309/manifest.json. Runtime cũ mất executable; dùng Python 3.12.16 hiện tại và thư viện cũ, đang chạy A 1.440 bước để xác minh reward prefix trước khi cho phép ba B. Tiêu chí người dùng: score trung bình giảm so với A thì mới trình bước tiếp theo; báo mọi ca xấu và đánh đổi tiện nghi, không tự mở rộng. Nguồn I-038 và _targets của nmindui; 30 phút là giá trị nhóm đề xuất, chưa có nguồn public ablation riêng.

H-025 cập nhật trong lượt chạy: A kiểm chứng 1.440 bước khớp toàn bộ reward components cũ trong 1e-10. Ba B ban đầu đã xong nhưng logger gọi current_local_timestamp gây lỗi DST (12 fallback ở ca 8 và 12 ở ca 2). Đã loại các lượt đó khỏi kết luận, bảo toàn output và sửa logger sang current_simulation_timestamp; policy không đổi. Ca 8 chạy lại sạch lỗi, ca 2 đang chạy lại ở results/H-025-empty30-d8af5309/corrected-trace. Ca 1 hợp lệ, score tốt hơn A 0,18736% nhưng tiện nghi tăng. Chưa có kết luận toàn lô tới khi ca 2 chạy lại xong và finalize_empty30.py kiểm đủ ba ca.

## H-025 · Hoàn tất ba ca cực lạnh

Đủ 3/3 B hợp lệ × 8.640 bước, seed/config/simulator khớp A, chỉ đổi EMPTY_CONFIRM_HOURS 1.0 → 0.5; không ghép H-021. Đã chạy lại ca 2/8 sau lỗi logger DST, lưu và loại lượt lỗi trong manifest. Mọi kết quả cuối không guarded_steps, reward hữu hạn và đủ trace. Mean A 0,0243930899263 → B 0,0243356060156, tốt hơn 0,235657%; 3 tốt hơn, 0 xấu. Phạt tiện nghi Fairbanks 1 tăng 0,234169; ca 2/8 giảm nhẹ. B riêng xấu hơn H-021 riêng 0,103254% trên nhóm này, chưa có bằng chứng hiệu quả kết hợp. Khoảng 51,69% khoản giảm trong ngày trống bị bù ở các ngày khác. Tổng wall phiên khoảng 2.238 giây tính tới tổng hợp, gồm A kiểm chứng và hai lượt chạy lỗi. README, manifest, comparison-verified.csv, summary-verified.json, daily-comparison.csv và controller.diff tại results/H-025-empty30-d8af5309. Lệnh tái lập: Python hiện tại chạy experiments/run_empty30.py; xác minh bằng experiments/finalize_empty30.py <root>, phân tích ngày bằng experiments/analyze_empty30.py <root>. Chờ người dùng quyết định có thử kết hợp H-021 trên đúng ba ca hay không; không mở rộng, đổi mặc định, commit/push hoặc submit. Không còn job chạy.

## Đối chiếu tỷ trọng thời tiết qua các cửa sổ baseline

Đọc lại 30 A đủ kỳ bằng experiments/compare_weather_windows.py, phân loại theo outside_air trung bình từng cửa sổ. Score cực lạnh/cực nóng lần lượt: 600 bước đầu 29,93%/16,80%; 1.440 bước 36,50%/15,85%; 8.640 bước 36,48%/15,22%. Đã đối chiếu 30 prefix 1.440 với log scan30 cũ, reward từng bước khớp trong 1e-10. 600 là tiền tố của 30 log đủ kỳ, không gọi là lô 30 ca ngắn đã từng chạy riêng. Sáu ca extreme chiếm 20% số ca và 46,73–52,35% tổng score; cực lạnh là nhóm đóng góp cao nhất trong từng cửa sổ. Các lô A/B 600 ca chọn lọc không đại diện phân bố 30 ca, chưa tổng hợp riêng mọi variant. CSV tại results/weather-window-review/baseline-windows.csv. Không chạy simulator.

## Ưu tiên extreme hot theo yêu cầu

Tạm gác H-025, chưa ghép H-021. Đã phân tích ba A Phoenix 5/6/4 đủ kỳ; phần chi phí áp đảo là điện trong giờ có người, không phải gas/pre-cooling. Ghi I-042 và H-026 chờ duyệt: chỉ giảm nửa biên phía làm mát sau giờ đầu, A nmindui gốc; đề xuất ba B 1440 bước, không chạy. Nguồn NarrowAfterOpening._targets cell4 HeatingEconomy local được đọc trực tiếp; nhánh warm có trong lớp cha nhưng HeatingEconomy mặc định tắt nhánh đó. Không gán public score cho cơ chế warm. Hồ sơ results/extreme-hot-review-20261207/README.md và periods.csv; không train/simulator, sửa controller, commit/push hoặc submit.

## Đối chiếu ba notebook hot đã thử

Đã đọc toàn bộ code và chuỗi kế thừa he-cleandrift, heat-economy-a5d, v2safe-cleandrift; chụp nguyên file và hash tại results/hot-notebook-audit-20261207. Xác nhận H-026 trùng hướng giảm biên phía nóng với D1 trong DeepOccupancyA5D._targets (cell4) dù công thức/giờ kích hoạt khác, nên tạm gác H-026, chưa chạy. CleanDrift là nhận biết phòng trống; V2Safe thêm dispatch, pressure reset, hồi khí và tắt sớm. Người dùng xác nhận đã thử, không chạy lại. Output nhúng là gateway Atlanta2, chưa coi là public score hoặc ablation hot. Ghi I-043; lượt chọn H mới phải kiểm tra trùng cơ chế ba notebook trước. Không sửa controller, chạy simulator, commit/push.

Nhóm đã quyết định loại H-026 vì trùng hướng D1 của A5D (I-043). Bước tiếp theo là rà log ba ca Phoenix có nhiệt độ trung bình trên 30 °C để tìm cơ chế khác.

Rà reward_components.csv của A đủ 30 ca (259.200 bước): 256.986 bước có trị tuyệt đối phạt tiện nghi chuẩn hóa dưới 1e-10, chiếm 93,96% tổng mất score. startup.csv chọn một zone theo độ lệch ước tính hiện tại. Chưa quy được tổn thất cho observer hay dispatch. Bước 2 có đối chứng H-021; để tách bước 1 và 3 cần dự báo theo action và log ứng viên. Nguồn: results/nmindui-full30-6ef9f365/manifest.json.

Sáu ca cực đoan có 18.705 bước có người, tất cả AHU đều nhận lệnh chạy ở mọi bước. Denver 3 có 235/3.277 bước có ít nhất một AHU tắt. Chưa có mẫu tắt khi có người ở sáu ca để đo sai số floating; ưu tiên soi lệnh khi đang chạy. [Bảng ghép AHU và reward](results/extreme-hot-review-20261207/occupied-off-audit.csv).

So các cửa sổ 30 phút cùng giờ, mọi AHU chạy, nhiệt ngoài trung bình lệch tối đa 1°C, occupancy trung bình lệch tối đa 3 người, ghép không dùng lại cửa sổ. Cửa sổ mất score cao có tổng lưu lượng cao hơn ở 89/91 cặp Fairbanks 1 và 180/182 cặp Phoenix 5. Chưa tách tải thật khỏi chọn lệnh. Bước kế: đối chiếu trạng thái nhiệt phòng trước action và lệnh áp suất/damper. [Các cặp](results/extreme-hot-review-20261207/matched-running-periods.csv).

Kiểm tra nhiệt độ từng phòng ngay trước cửa sổ ghép: Phoenix 5 có 21/182 cặp lệch tối đa 0,5 K ở mọi phòng, lưu lượng bên mất score cao tăng ít nhất 20%, cả hai bên không có phạt tiện nghi đáng kể trong 30 phút. Fairbanks 1 có 0/91 cặp đạt đồng thời. Chưa xác định điện dư do tải ẩn hay lệnh. [Chi tiết](results/extreme-hot-review-20261207/matched-starting-zones.csv).

Phoenix 5: cả 21/21 cặp đã lọc đều có tổng lưu lượng cao hơn ngay trong nửa giờ trước và cả bốn AHU đều cấp nhiều gió hơn trong cửa sổ. AHU số 3 có chênh tuyệt đối lớn nhất ở 20 cặp. Cần truy thời điểm bắt đầu phân kỳ trước khi quy cho áp suất hay nhu cầu. [Dữ liệu](results/extreme-hot-review-20261207/phoenix5-ahu-deltas.csv).

Đóng nhánh Phoenix 5 ngày 21/7 và 7/8: trước lệnh bật cả 4 AHU (05:25 và 05:20), trung bình 39 phòng là 26,99 và 32,90°C, cả hai ngày 0 người. Nhu cầu ban đầu khác thật. Hai bước bật chiếm 0,053% tổng mất score, hai nửa giờ đầu chiếm 0,552%. Hướng rà sau là xếp tổng mất score theo các chế độ vận hành lặp lại trong cả kỳ.

Đã chuyển baseline sang V2Safe_CleanDrift theo người dùng. Đang chạy bộ 20 cố định gồm đủ sáu ca extreme, 8640 bước/ca, PC4. Hồ sơ results/v2safe-full20-20261207-valid/README.md; chờ xác minh toàn bộ và thống kê mode trước khi soi timestamp.

V2Safe_CleanDrift đủ 20/20 ×8640 bước, PC4, 4506,52 giây. Mean score 0,00781153, tốt hơn nmindui 1,566%, 18 tốt/2 xấu. Mode có người+AHU chạy chiếm 78,23% mất score, trống+AHU chạy 21,58%; chưa coi là tiết kiệm khả thi. Đã lưu bảng từng ca, components và action. Bước tiếp theo phân rã mode lớn, chưa đề xuất B. [Hồ sơ](results/v2safe-full20-20261207-valid/README.md).

Đối chiếu repo Dang-PC: tìm đủ 30 ca training chính thức 8640 bước cho TripleCombinedV2Safe, thêm Minneapolis 1. Không tìm file kết quả V2Safe_CleanDrift.json. Trên 20 ca trùng, CleanDrift mới tốt hơn V2Safe cũ 0,386% theo mean score, 17 tốt/3 xấu. Seed42 và normalization125 có trong runner cũ, nhưng repo thiếu simulator/config để xác minh commit/hash nên đây là đối chiếu hồ sơ. CSV comparison-repo-v2safe.csv trong lô mới.

Đóng hướng giảm sưởi sớm toàn tòa Fairbanks 8: trước người đầu tiên trên ngày đủ dữ liệu, 0/387 bước AHU chạy và có gas bắt đầu với mọi phòng đạt 294 K; 90% phòng đạt chỉ 5 bước rời, 0,474% mất score ca. Fairbanks 1 có 3/728 bước mọi phòng đạt, không liên tiếp. Chưa có occupancy từng phòng trong log mới. [Bảng lọc](results/v2safe-full20-20261207-valid/preheat-readiness.csv).

Rà gas theo các ngày đủ288 bước ở CleanDrift cực lạnh: sau người cuối cùng, AHU đều tắt khi còn gas, gas chỉ 0,0038/0,0201/0,0371% tổng gas từng ca. Trước người đầu tiên chiếm 25,53/36,61/29,47% tổng mất score. Lúc có người và mọi estimate>=low vẫn có gas, lần lượt 121/221/401 bước, 2,71/5,69/12,61% score, chưa chứng minh gas dư vì phải bù nhiệt bước kế. CSV gas-phase-review.csv lưu cách nhóm, mẫu số toàn8640 và loại ngày thiếu.

Soi401 bước Fairbanks8 trên20ngày: mọi estimate đạtlow nhưng min_headroom trung vị0,0115K, 398/401 bước còn phòng cáchlow dưới0,1K, không bước mọi phòng cáchlow>=0,25K. Trung vị mỗi bước có25/30 phòng trong0,1K trênlow. AHU supply trung vị12,15°C, ngoài trời-8,81°C, phòng thấp nhất trung vị20,92°C. Đóng suy luận đã đạt mục tiêu thì gas dư; chưa có bằng chứng phần gas tránh được. CSV fairbanks8-401.csv lưu đủ401 dòng.

Preheat CleanDrift: Fairbanks2 có381 bước trên16ngày cùngAHU có phòng estimate<low và phòng estimate>high, tổng mất reward12,8982 (14,40%ca). 352 bước còn có số đo thô phòng nóng>297K, nên không chỉ do observer. Fairbanks1/8 không có nhóm này. Dấu hiệu trước05:00 có259bước,6,75145 mất reward. Chưa quy được gas/score tránh được. Ghi H027 chờduyệt, không sửacontroller hoặc chạyB. Chỉ khởi tạo metadata3env, 0 bước simulator mới. CSV preheat-zones-dispatch.csv và preheat-dispatch-review.csv trong lôV2Safe.

H-027 đã kiểm chứng 7/7 ×1.440. Score trung bình xấu hơn 0,00462%, Fairbanks 2 gần như trùng dù 54 bước kích hoạt, Denver 8 xấu hơn 0,0822% và gas tăng. Đề xuất đóng H-027 ở cấu hình đã thử. Hồ sơ results/H-027-screen/README.md.

X-18 hai ca đích danh đủ 8.640 bước, dùng occupancy reward của bước trước để chặn action nới mục tiêu phòng còn người. Score giảm 1,474% Fairbanks 2 và 0,305% Phoenix 6. Hai trace khớp occupancy tổng với A và reward trước lần can thiệp đầu. Chưa mở rộng. Đối chiếu năm notebook Kaggle: bốn nguồn đã lưu trong external-sources-2026-11-30.md; chưa xác minh code hoặc lượt chạy đúng revision. Nhóm đã thử giảm hệ số an toàn bơm 1,001x trên 30 cặp, giảm score 0,00258%. [Kết quả X-18](results/X-18-two-cases/comparison.json).

X-18 CleanDrift_OracleGuard dừng theo yêu cầu. 10 ca hoàn tất gồm 2 thăm dò, 4 cực đoan và 4 ôn hòa/nóng thường. Score trung bình giảm 0,411%, 5 giảm và 5 giữ nguyên. Denver 8/2/5/6 đã ngừng giữa chừng, không tính. Xuất results/X-18-expanded16/CleanDrift_OracleGuard_X18_Kaggle.ipynb để chẩn đoán A/B trên Kaggle với starter kit 1fb75606. Kiểm tra cú pháp các cell, chưa chạy notebook trên Kaggle.

## Rà thời gian cần để đánh giá A/B · 7/12/2026

Chỉ đọc 48 cặp log hợp lệ, trong đó 33 cặp đủ 8.640 bước và 15 cặp đủ 1.440. Với ngưỡng gần hòa 0,1% score A hoặc 1e-6 tuyệt đối, dừng ở 600/1.440/2.880/4.320 gây sai kết luận tương ứng 10/7/5/4 trong 33 cặp đủ kỳ. Trong 20 cặp có thay đổi đáng kể cuối kỳ, trung vị mốc ổn định 1.152 bước, khoảng 576–8.640; H-025 và cải tiến theo sự kiện thường cần dài hơn. Đã lưu Δ từng bước/ngày, bảng mốc, manifest check và biểu đồ tại [hồ sơ](results/ab-horizon-review-20261207/README.md). Chưa dùng phân tích để dừng job. X-18 hiện chỉ có oracle đọc occupancy từng phòng từ simulator local; chưa có bản chỉ dùng `get_action(obs)` và chưa xuất notebook submission. Bước tiếp theo nếu muốn submission: thiết kế và kiểm chứng cách suy đoán occupancy từ observation, trình duyệt trước khi triển khai.

Đã bổ sung mốc 6.480 bước vào cùng phép tính: 0/33 cặp đủ kỳ bị phân loại khác kết quả 8.640 bước, gồm H-021 0/20, H-025 0/3, X-18 0/10. Đây là kết quả nhìn lại trên mẫu hiện có, không chứng minh mốc 6.480 đủ cho ca mới. Notebook X-18 vẫn chỉ là chẩn đoán, không nộp leaderboard.

Đã rà thêm checkout nhóm `D:/chatbot/Smart-Building-Kaggle/5. Experiment`: `EXPERIMENT_LOG.md` chứa nhiều cặp A/B và cảnh báo V4 tốt ở 864 rồi xấu ở 8.640. Có 516 JSON kết quả đơn lẻ 8.640 bước, nhưng chưa thấy log reward từng bước trong checkout (không có reward_components/timeseries/JSONL hay khóa trace tương đương), nên không thể tính điểm tại 6.480 cho số này và chưa cộng vào mẫu số 33. Cần tìm nơi lưu trace nhóm nếu muốn kiểm mốc với kho đó.

## X-18 ObservationGuard · hai ca cực đoan tiếp theo · 7/12/2026

Đã dùng đúng policy observation SHA-256 `2231a3f431e46eaf879265823844aecc72c299de050fdcc66ca9b6953216c56f`, seed 42, simulator `1fb7560`, 1 native thread/job, PC 2 job. Chạy `python results/X-18-observation-next-two/run_batch.py smoke`, rồi `full`, sau đó `compare.py`. Hai ca smoke đủ 600 bước; Fairbanks 1 và Phoenix 6 đủ 8.640 bước, đối chứng A khớp config, timestamp và occupancy. Ở 6.480 bước: score B−A lần lượt −0,025% và +0,029%; đủ kỳ: −0,072% và +0,025%. Score thấp hơn là tốt hơn. Hai mức đổi dưới 0,1% nên gần hòa; Phoenix 6 xấu hơn. [Hồ sơ, reward và action từng bước](results/X-18-observation-next-two/README.md). Chưa có public score cho bản này; bước tiếp theo là giải thích vì sao Phoenix 4 có lợi ích rõ còn ba ca khác không, không tự mở rộng hoặc đổi baseline.

## Rà hồi lưu khi tòa trống

Tạm gác hướng tăng hồi lưu để giảm tải sưởi. Fairbanks 2 có 59 bước lọc thô nhưng 0 bước đạt cùng lúc điều kiện tòa trống trước action theo log bước liền trước, ngoài trời dưới 0°C và chính AHU hồi lưu thấp đang chạy với dấu hiệu gia nhiệt. Chỉ 3/20 ca có đủ log action và ánh xạ để kiểm; cả 3 đều có 0 bước đạt. [Bảng đối chiếu](results/v2safe-full20-20261207-valid/recirc-audit-summary.csv).

## Đóng X-18 ObservationGuard

Người dùng quyết định bỏ H-028 sau bốn ca đủ 8.640 bước. Chỉ Phoenix 4 giảm score rõ, ba ca còn lại gần hòa, gồm hai ca score tăng nhẹ. Dừng cả nhánh tìm quy tắc bật bộ chặn theo điều kiện. [Đối chứng](results/X-18-observation-next-two/README.md).

## Baseline mới CleanDriftRecoveryFloor

Người dùng chọn notebook cd-recoveryfloor.ipynb làm baseline A. Class submission kế thừa CleanDriftRecoveryFloor; SHA-256 file 8c499c93da3dd3bb9a79f1cdde231a008ccff72f1ad25ed31bd5007196da439a. Chưa có kết quả đối chứng đủ kỳ đã xác minh cho đúng hash. Rà cơ chế khôi phục mục tiêu sưởi ở -15°C sau kỳ nghỉ dài, đặc biệt chi phí và tiện nghi quanh thời điểm kích hoạt.

Đã hoàn tất cặp Fairbanks 1 A/B (2/4 job đã duyệt), mỗi job 8.640 bước. B giữ biên sưởi với phòng còn lạnh sâu; score A/B cùng 0,041352465, reward từng bước khớp trong 1e-10. Cặp Minneapolis 1 chờ config đúng ca. [Hồ sơ](results/recoveryfloor-baseline-a/README.md).

Tạm gác phép thử giữ biên sưởi cho phòng lạnh sâu theo quyết định của người dùng. Fairbanks 1 đã hoàn tất đối chứng và trùng score; hai job Minneapolis 1 chưa chạy vì thiếu cấu hình ca. [Hồ sơ](results/recoveryfloor-baseline-a/README.md).

## RecoveryFloor · gain0 trong bộ suy luận rời phòng

Chuyển cặp dự kiến từ Fairbanks 1 sang Fairbanks 2 theo yêu cầu. Đã dừng hai job Fairbanks 1 trước khi đủ kỳ và giữ log dở riêng. Sau đó người dùng duyệt thêm Fairbanks 8 để đo trên tòa khác, PC tối đa bốn job. Fairbanks 8 đủ 8.640 bước mỗi arm, score B tăng 0,1817% so với A. [Đối chứng](results/recoveryfloor-gain0-fairbanks8/README.md).

Fairbanks 2 hoàn tất đủ 8.640 bước mỗi arm. B tăng score 0,3441%, từ 0,009957106 lên 0,009991364. Cả hai ca Fairbanks 2 và 8 đều xấu đi, 0/2 thắng. Đây là ablation gain0 riêng trên RecoveryFloor. [Fairbanks 2](results/recoveryfloor-gain0-fairbanks2/comparison.json) · [Fairbanks 8](results/recoveryfloor-gain0-fairbanks8/comparison.json).

Fairbanks 1 hoàn tất đối chứng gain0 trên RecoveryFloor, 8.640 bước mỗi arm. Score A 0,041352465 → B 0,041390519, tăng 0,0920%. Giữ hai cặp Fairbanks 1 và 4 đã khởi chạy, thay Fairbanks 5 và 7 trong hàng đợi bằng các fixture Minneapolis theo yêu cầu. [Fairbanks 1](results/recoveryfloor-gain0-fairbanks1-full/comparison.json).

Fairbanks 4 hoàn tất 8.640 bước mỗi arm với gain0 trên RecoveryFloor. Score A 0,001024282 → B 0,001074308, tăng 4,884%. [Đối chứng](results/recoveryfloor-gain0-fairbanks4-full/comparison.json). Phạm vi Minneapolis được chốt lại thành hai cặp trên minneapolis_2 và minneapolis_3. Đã bỏ minneapolis_4 và minneapolis_5 khỏi hàng đợi.

Minneapolis 2 và 3 hoàn tất đúng 4 job, mỗi job 8.640 bước, seed 42 và simulator 1fb75606. Fixture từ commit 0f72bf9 khớp dữ liệu tái tạo bằng generator của starter kit sau chuẩn hóa đường dẫn và xuống dòng. B tăng score 0,0319% ở Minneapolis 2 và 0,3241% ở Minneapolis 3. Phạt tiện nghi giảm ở cả hai nhưng năng lượng và carbon tăng. Minh chứng riêng gain0 trên RecoveryFloor hiện xấu đi cả 6/6 ca lạnh đo được. Minneapolis 4/5 không chạy mô phỏng. [Minneapolis 2](results/recoveryfloor-gain0-minneapolis2/comparison.json) · [Minneapolis 3](results/recoveryfloor-gain0-minneapolis3/comparison.json).

Bác bỏ B dùng gain0 cố định trong bộ suy luận người rời phòng của RecoveryFloor theo quyết định của người dùng. B tăng score ở cả 6/6 ca đủ kỳ: Fairbanks 1/2/4/8 và Minneapolis 2/3. Kết luận áp dụng cho thay đổi đơn lẻ đã đo trên RecoveryFloor. [Kết quả Minneapolis 3](results/recoveryfloor-gain0-minneapolis3/comparison.json).

## WaterTrimRespond trên RecoveryFloor · dừng trước khi chạy

Theo điều kiện duyệt, đã đọc WaterResetMixin trong Dang-PC/5. Experiment/dispatch_experiments/research_dispatch.py và runner research_holdout.py. RecoveryFloor đã kế thừa cơ chế tương đương trong SatWaterTwoSidedMixin: water_target khởi tạo ACTIVE, tăng 2 K khi áp suất >8 bar, giảm 1 K mỗi ba bước khi <3 bar, về IDLE khi heat_clock>=24; có thêm bảo vệ thiếu nhiệt/bão hòa và lớp physics chọn lệnh nước cuối. Không ghép thêm lớp ghi đè cùng cơ chế. Dừng lô 16 job ở bước kiểm tra trùng, 0 job simulator mới. Muốn thay thế logic hiện có bằng WaterReset nguyên bản sẽ là ablation khác cần xác định riêng.
Rà ClosingComfortBand A và ClosingDispatch B: tìm 32 cặp đủ 8640 bước, gồm 30 training và 2 generated; 29 thắng, 3 thua. Ca thua là Fairbanks 2 (+0,3077%), Fairbanks 7 (+0,03775%), Phoenix 6 (+0,00189%). CSV tại results/closing-audit/pairs.csv. Trung bình vùng tính lại từ score gốc, khác trung bình phần trăm từng ca. Cơ chế đã có trong RecoveryFloor.

Closing trên RecoveryFloor đã chạy 4 job Minneapolis 2/3, mỗi job 8.640 bước, seed 42, simulator 1fb75606. Theo manifest và diff notebook, A là ClosingComfort giữ dải tiện nghi 5 phút cuối, B là RecoveryFloor nguyên bản. B tăng score 0,20245% ở Minneapolis 2 và 0,01906% ở Minneapolis 3, trung bình score gốc tăng 0,14949%. B giảm phạt tiện nghi và tăng energy/carbon ở cả hai. [Minneapolis 2](results/recoveryfloor-closing-minneapolis2/comparison.json) · [Minneapolis 3](results/recoveryfloor-closing-minneapolis3/comparison.json).

Rà thêm nhánh Dung-PC commit9ed9228. RecoveryFloor reset quạt nhân damper cả phòng ở sàn; log Minneapolis2/3 cho 1390/2000 bước AHU chạy có van sưởi đóng và damper trên sàn, nhưng chưa phân biệt được nhu cầu làm mát. Kho mới có FlowResetIdleFix trong gói SuperV3; chỉ xác minh được 4 cặp đúng nhãn RecoveryFloor, đều Fairbanks, nên chưa đủ ngưỡng 5 vùng/10 cặp để đề xuất chạy B. [Dữ kiện, proxy, đối chứng và giới hạn](results/log-review-20261208/README.md).

Mở rộng rà damper: đã đọc đủ 20/20 trace CleanDrift ở 5 vùng, 6/6 A RecoveryFloor (4 Fairbanks, 2 Minneapolis) và 2 trace closing comfort Minneapolis. Tất cả 28 trace có AHU chạy, van sưởi đóng và damper trên sàn ở ít nhất một bước. CleanDrift có thêm estimate/low/high, thu hẹp còn 1.224–3.258 bước/ca có phòng trong mục tiêu. Chưa có free-float hoặc damper trước reset để xác nhận đúng điều kiện của FlowResetIdleFix. Rà ba nhánh remote đã lưu của repo nhóm, chỉ thấy cơ chế trong gói Super, chưa thấy A/B riêng. [Bảng đủ 28 trace](results/log-review-20261208/damper-all-traces-checked.json) · [Script](results/log-review-20261208/audit_damper.py).
Truy nguồn bảng SuperV3 15/15 ở Dung-PC 9ed9228: đối chiếu được 15 cặp 8.640 bước với JSON gốc và số reward làm tròn trong bảng. Bốn A Fairbanks chạy RecoveryFloor thật; 11 A còn lại lấy Staged, theo báo cáo và phép kiểm ngưỡng -15°C trong CLEANDRIFT_STAGED_EVALUATION.md. SuperV3 cả gói giảm trung bình score gốc 0,29030%; không có Minneapolis trong panel và chưa thấy đối chứng riêng FlowResetIdleFix. [Nguồn từng ca](results/log-review-20261208/superv3-provenance.json).

SuperV3 (notebook Dung-PC commit 9ed9228cc84ad6c6646e97c2eb3232f0667fe0eb) chạy đủ 8.640 bước trên Minneapolis 2 và 3, khoảng 340 giây/job. Bảng dùng lại RecoveryFloor gốc trong thư mục closing arm B. Với đối chứng đó, score giảm 0,0700% / 0,2902%, trung bình giảm 0,13349%. Fixture 0f72bf9 được tái tạo bằng starter kit, geometry khớp byte, GIN/YAML khớp sau chuẩn hóa đường dẫn/xuống dòng. Cả hai ca dùng cùng tòa 8 với hai cửa sổ thời tiết. [Minneapolis 2](results/superv3-minneapolis2/comparison.json) · [Minneapolis 3](results/superv3-minneapolis3/comparison.json).

Nâng chuẩn theo yêu cầu: ít nhất 0,3% giảm score trung bình gốc trên bộ A/B đủ 8.640 bước và đủ sáu vùng, gồm Minneapolis; trung bình từng vùng không tăng. Bảng 17 ca dùng RecoveryFloor gốc ở hai ca Minneapolis, cho mức giảm 0,272518% theo trọng số đều mỗi ca, 0,284992% theo trọng số đều mỗi vùng và 0,224471% khi bỏ ca giảm tuyệt đối lớn nhất. Bảng đã sửa với RecoveryFloor gốc ở cuối mục này.

Đào tiếp theo chuẩn 0,3%: đã rà 454 bản ghi đủ kỳ/52 nhãn trong năm thư mục kết quả Dung-PC 9ed9228, chưa thấy thay đổi đơn lẻ đủ sáu vùng đạt chuẩn. So SuperV3 với RecoveryFloor gốc, 503 bước có người và ngoài trời từ 22°C ở Minneapolis 3 đóng góp khoảng 63,3% mức giảm của ca, điện giảm trong khi lưu lượng tăng nhẹ. Dưới 0°C có người, Minneapolis 3 xấu nhẹ và Minneapolis 2 tốt nhẹ. Giờ bật đầu tiên từng AHU trùng trên 21 ngày đủ log mỗi ca với đối chứng RecoveryFloor gốc. Chưa tách được thiết bị dùng điện hoặc cơ chế gây chênh lệch. [Bảng và phương pháp](results/superv3-minneapolis-trace-audit/README.md).

Baseline tiếp theo là cd-super.ipynb trong Downloads. Năm cell code trùng bản xuất V2CD_SuperV3_Kaggle và notebook nguồn trên Dung-PC 9ed9228. Controller SHA-256 1280cd1a8ff73f223605add25968b3d0bd234bd1db925d7a26855614c74e44bc. Dùng SuperV3 làm A cho đề xuất mới.

Xác minh từ hash cell đã chạy: closing arm B là RecoveryFloor gốc. SuperV3 thắng 17/17, score giảm 0,272518%, dưới ngưỡng 0,3%. Gác hướng AHU chạm trần 20 m³/s vì không xuất hiện trong 22 log tháng, gồm hai Minneapolis SuperV3 và 20 CleanDrift. [Bảng và log](results/superv3-dedup-log-review/README.md).

Rà ngưỡng 0,3% trên SuperV3: HotCD_Final giảm 1,3605% so với TripleCombinedV2Safe trên 35 ca sáu vùng, nhưng trên 15 ca ghép trực tiếp với SuperV3 lại tăng 0,5905%. Chưa tìm được biến thể đạt chuẩn trên baseline hiện tại. [Cặp log, score gốc và phạm vi](results/superv3-score-threshold-audit/README.md).

Đề xuất [H-030](experiments/H-030-delayed-departure/README.md) từ phân tích chi phí buổi chiều trên SuperV3 và phản chứng D1C. Chưa có kết quả A/B của quy tắc xác nhận trễ; chờ duyệt.

Rà log X-18 Oracle. Sau khi phòng về 0 người, ở Fairbanks 1 có 276/729 lượt giữ lệnh mở van sưởi và bật AHU liên tục trong 30 phút. Các cửa sổ gộp chiếm 14,19% score toàn tòa, chưa xác định phần tiết kiệm. [Bảng từng ca](results/afternoon-departure-crosscase/oracle-valve-30min.csv).

H-031: hoàn tất bốn job Fairbanks đủ 8640 bước. B tăng score 3,402% / 6,246%, trung bình tăng 3,953%. Dừng hàng đợi theo yêu cầu. [Score và thành phần](results/H-031-partial-heat35/first-four/scores.csv).

SuperV3 sau 19:00: bốn ca tháng đều có những ngày lệnh nước tăng sau 25 phút ở 310 K, AHU tắt và vẫn phát sinh gas. Các cửa sổ này chiếm 0,334–0,911% score từng ca. Chưa đo mức tiết kiệm ròng qua sáng hôm sau. [Đếm ngày và score](results/superv3-off-period-audit/closing.csv).

Chuẩn mới cho đề xuất và đánh giá là giảm ròng trung bình ít nhất 0,2%. Giữ sáu vùng, tính theo score gốc và không vùng nào tăng. Phải có căn cứ định lượng về khả năng đạt ngưỡng trước khi đề xuất chạy. Kết quả cũ giữ nguyên tiêu chí lúc chạy.

Rà ngày trống trên 4 trace tháng SuperV3 và 20 CleanDrift. Quy tắc thử trên log dùng giờ người đầu tiên đến muộn nhất trong 3 ngày có người trước đó cộng 15 phút. SuperV3 có 2 ngày kích hoạt ở Fairbanks, tổng phạt trong cửa sổ chiếm 0,5672% score gộp. CleanDrift có 2 lần kích hoạt nhầm ở Atlanta 8 và Denver 5. Chưa có A/B cho quy tắc này. [Theo ca](results/superv3-score-threshold-audit/adaptive-arrival-screen.csv).
Gác hướng nhận diện ngày trống từ lịch người đến theo yêu cầu. [Hồ sơ quyết định](results/superv3-score-threshold-audit/empty-morning-decision.md). Rà thời gian từ 19h đến lần bật AHU tiếp theo ở bốn trace tháng SuperV3. [Bảng theo ngày](results/superv3-off-period-audit/next-start.csv).
Gác hướng hoãn đun sau 19h theo yêu cầu. [Quyết định](results/superv3-off-period-audit/decision.md). Trong bảng ghép nhãn SuperV3, Arr3 giảm 0,128% trên 4 ca thuộc 2 vùng; ablation trên parent HotCD giảm khoảng 0,03% và có ca tiện nghi xấu. Chưa đạt chuẩn đề xuất.
H-005 chẩn đoán Fairbanks 2, seed 42, 1.440 bước. Mọi action/reward khớp SuperV3 cũ. RLS tuyến tính từng phòng với hệ số quên 0,995 chạy song song. MAE toàn cửa sổ 0,0440 so với 0,0162 độ C. Trong bốn buổi 06–08h log có đủ, RLS dự báo sai phía dải tiện nghi 53/8160 phòng-bước so với 4/8160 của SuperV3. Gác cấu hình RLS này, chưa có A/B score. [Kết quả](results/h005-superv3-diagnostic-ab01b56e/summary.csv).
## 2026-12-09 · RecoveryFloor ClosingComfort trên hai ca đã chốt

Đã chạy 4 job local song song, A = ClosingComfort, B = RecoveryFloor gốc, trên `building_train_1/fairbanks_1` và `building_train_4/phoenix_8`; mỗi job 8.640 bước, seed 42, simulator `1fb75606`, notebook gốc SHA-256 `8c499c93…`, một native thread. Hai arm cùng config/occupancy/timestamp; đủ reward/action từng bước, reward hữu hạn. Fairbanks 1: ClosingComfort 0,041352465 so với 0,041427980 (giảm 0,1823%). Phoenix 8: 0,001087346 so với 0,001083947 (tăng 0,3135%). Ở Phoenix 8, phạt tiện nghi, năng lượng và carbon đều tăng. Đây là kết quả hai ca được chọn theo tín hiệu trong log controller cũ, không phải ước lượng public score. [Bảng và manifest](results/recoveryfloor-closing-check-20261209/comparison.json) · [Runner](experiments/run_recoveryfloor_closing_two.py). Không còn job PC của lượt này.

Notebook Colab để sàng lọc SuperV4c_C7 0,00924 so SuperV3 0,00923 trên hai ca mới (`building_train_7/singapore_2`, `building_train_4/phoenix_5`) đã xuất tại [đây](results/SuperV4c-C7-924-Four-Jobs-Colab.ipynb). Code policy lấy từ Dung-PC commit `d14ee999`; cần upload `local-test-288.zip`. Notebook đã kiểm tra cú pháp và load class local, chưa chạy Colab nên chưa có score.

Đã chạy chính hai cặp trên local PC: 4/4 job đủ 8.640 bước, seed 42, simulator `1fb7560`, code nguyên từ hai notebook Dung-PC tại `d14ee999`; mỗi job một native thread. Runner chỉ thay đường dẫn floor plan/zone map/metrics của ZIP cho máy hiện tại; hash config gốc của từng cặp khớp A/B. Singapore 2: SuperV3 0,005307229, V4c_C7 0,005300504 (giảm 0,1267%). Phoenix 5: 0,011049103 xuống 0,011041438 (giảm 0,0694%). Trung bình score gốc hai ca giảm 0,08798%, không đạt ngưỡng nghiên cứu 0,2%; chưa tìm được phản ví dụ cho public score tăng. Hai cặp ngoài 30 training chính thức nhưng tái dùng layout/weather có sẵn, chưa phải holdout độc lập. [Bảng, reward và thời gian](results/superv4c-924-fourcase-20261209/comparison.json) · [Runner tái lập](experiments/run_superv4c_924_local.py). Không còn job chạy trong lượt này.

## 2026-12-09 · SuperV4c_C7 trên Minneapolis 2/3

Theo yêu cầu, chạy thêm 4/4 job PC trên `building_train_8/minneapolis_2` và `building_train_8/minneapolis_3`, A = SuperV3, B = SuperV4c_C7. Mỗi job đủ 8.640 bước, seed 42, simulator `1fb7560`, cùng hash config gốc trong cặp, occupancy/timestamp khớp, reward hữu hạn; stderr trống. Minneapolis 2: A 0,015214420, B 0,015120625 (giảm 0,6165%). Minneapolis 3: A 0,006152426, B 0,006134697 (giảm 0,2882%). Trung bình score gốc hai ca giảm 0,52195%. B tăng phạt tiện nghi ở cả hai nhưng giảm phạt năng lượng/carbon; đây là đánh đổi đã đo. Cả hai không thuộc 30 ca training chính thức vì trạm Minneapolis không có trong danh sách đó; chúng vẫn dùng layout training, không phải building holdout độc lập. Chưa tìm được ca giải thích public score B tăng. [Bảng và log](results/superv4c-924-minneapolis-20261209/comparison.json) · [Runner](experiments/run_superv4c_924_local.py). Không còn job chạy.
