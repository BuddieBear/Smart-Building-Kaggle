# Smart Buildings experiments

## Khả năng triển khai trên Kaggle

- Mục tiêu của mọi giả thuyết cải tiến controller là tạo được notebook submission để lấy public score.
- Trước khi triển khai và chạy A/B, xác minh mọi đầu vào dùng để quyết định action đều có sẵn qua giao diện inference Kaggle tại đúng thời điểm sử dụng.
- Code controller chạy local và code xuất submission phải dùng cùng cơ chế, tham số và nguồn đầu vào. Ghi mã băm phiên bản đã đánh giá và kiểm tra tính tương đương trước khi xuất.
- Nếu cần dùng trạng thái thật của simulator để chẩn đoán, trình rõ đây là phép đo tham khảo và xin duyệt riêng trước khi chạy. Báo riêng kết quả chẩn đoán với kết quả của controller triển khai được.
- Khi người dùng yêu cầu xuất để submit, cung cấp notebook có inference server đúng giao diện cuộc thi, kiểm tra đầu vào và chạy thử gateway trước khi giao file.

Before launching a controller experiment, check [the shared experiment log](<5. Experiment/EXPERIMENT_LOG.md>) for its parent, change, scenario, and run length. Reuse matching completed results and check for an active job before starting missing cases.

When an experiment finishes, record the change, comparison policy, cases, run length, score, comfort, and result paths in the shared log. Include regressions, ties, and incomplete runs. If repeating a test, record what changed or which earlier result needs verification.

## Quy trình nghiên cứu trên nhánh Dang-PC

Tra EXPERIMENT_LOG.md, rồi kiểm tra hiện tượng trên log của baseline đang dùng. Trình đúng một giả thuyết mỗi lần và chờ người dùng duyệt trước khi sửa controller hoặc chạy biến thể. Sau phép thử, cập nhật log chung với kết quả và đường dẫn bằng chứng.

Viết đề xuất bằng tiếng Việt như cho người vừa quay lại bài toán. Dùng bốn dòng ngắn: (1) Đang dùng controller nào, muốn cải thiện gì. (2) Log cho thấy chuyện gì, dùng tối đa một số liệu chính và nói rõ điều còn là suy đoán. (3) Muốn đổi đúng một hành vi nào và so với bản hiện tại ở đâu. (4) Kết quả nào thì giữ, bỏ hoặc cần xem thêm, với ngưỡng cụ thể nếu có. Dùng tên dễ hiểu, để mã H, log và chi tiết kỹ thuật ở cuối. Nếu bằng chứng chỉ đủ để chẩn đoán, ghi rõ điều cần xác minh trước khi trình giả thuyết.
Khi trình phép thử, ghi số ca, số bước mỗi ca, số job chạy mới và log dùng lại. Nêu rõ chọn ngẫu nhiên hay chọn đích danh; nếu chọn đích danh, ghi tên và lý do.
Khi đóng hoặc tạm gác một hướng, tự chuyển sang phân tích log sẵn có của hướng kế tiếp. Chỉ dừng khi có một giả thuyết cụ thể để người dùng duyệt, gặp giới hạn phạm vi, hoặc đã rà mà chưa đủ bằng chứng và giải thích được lý do.
Ưu tiên giảm score trong chọn giả thuyết và đánh giá A/B. Khi báo kết quả, dùng cách nói score giảm (tốt hơn) hoặc score tăng (xấu hơn). Nêu riêng các đánh đổi về tiện nghi, điện, gas và carbon nếu có. Ưu tiên đề xuất có bằng chứng liên quan cho thấy thay đổi có khả năng giảm score.

## Trace và tiến độ

Với job dài hơn 288 bước, cập nhật progress tối đa mỗi 288 bước, ghi ca, policy, PID, số bước đã xong, thời gian và trạng thái. Ghi observation và action đúng thứ tự trước/sau bước. Khi phân tích một cơ chế, thêm đúng tín hiệu liên quan như nhiệt độ đo/ước tính, occupancy tổng, trạng thái release, dải nhiệt từng phòng, lệnh và lưu lượng AHU, rồi đối chiếu với reward. Ghi riêng trạng thái thật của simulator nếu dùng để chẩn đoán. Sau khi chạy, kiểm số bước, timestamp và các trường trace cần thiết trước khi dùng log để kết luận.
