# Fraud Graph · Phát hiện giao dịch bất hợp pháp trên đồ thị Bitcoin

Backtest trên Elliptic để trả lời hai câu hỏi. Đặc trưng cạnh vào bổ sung được bao nhiêu tín hiệu? Mô hình còn phát hiện được giao dịch bất hợp pháp khi giữ nguyên ngưỡng qua các giai đoạn test không?

**16.670 giao dịch có nhãn trong tập test · 1.083 giao dịch illicit · LightGBM local đạt AP 0,759**

## Model evaluation

![Đường precision–recall và recall trước/sau mốc 43 với ngưỡng cố định](eval/evaluation.png)

| LightGBM với cùng cấu hình | AP trên test | Recall có nhãn | Tỷ lệ cảnh báo trên toàn test |
|---|---:|---:|---:|
| 93 đặc trưng local Elliptic | **0,759** | 58,1% | 2,69% |
| Local + 3 đặc trưng từ cạnh vào | 0,756 | 57,6% | 2,68% |
| Chỉ 3 đặc trưng từ cấu trúc cạnh vào | 0,085 | 0,3% | 0,15% |

- **Thêm cạnh vào chưa cho thấy lợi ích về AP.** Chênh lệch so với local là −0,0028. Khoảng bootstrap ghép cặp 95% theo 15 bước test là [−0,0066; +0,0012]. Bootstrap đo độ nhạy trên các bước quan sát được.
- **Kết quả thay đổi mạnh theo thời gian.** Với mô hình local + cạnh vào và ngưỡng đã khóa, recall giảm từ **68,3% (624/914)** ở bước 35–42 xuống **0% (0/169)** ở bước 43–49. Tỷ lệ cảnh báo trên mọi giao dịch giảm từ 4,05% xuống 0,95%.
- **Khối lượng rà soát và chất lượng nhãn có mẫu số khác nhau.** Mô hình local + cạnh vào tạo 1.812 cảnh báo, trong đó 1.185 giao dịch chưa có nhãn. Precision 99,5% được tính trên 627 cảnh báo đã có nhãn. Khi mô phỏng hàng đợi rà soát, cần lấy mẫu cả giao dịch có và không có cảnh báo để ước lượng lại precision và recall.

[Dữ liệu đánh giá tổng hợp](eval/evaluation.json) · [Mã đánh giá](fg/evaluate.py) · [Kiểm thử](tests/test_evaluate.py)

### Điều tra vì sao recall về 0% từ bước 43

![Tải rà soát, số ca phát hiện và chất lượng xếp hạng qua 15 bước test](eval/monitoring-replay.png)

Với cùng mô hình local + cạnh vào, xếp lại hàng đợi để rà gần đủ 5% giao dịch mỗi bước chỉ phát hiện **2/169** ca bất hợp pháp có nhãn ở bước 43–49 (**1.480 lượt rà soát**). Ngưỡng cố định phát hiện **0/169** với **281 lượt**. AP giảm từ **0,886** ở bước 35–42 xuống **0,035** ở bước 43–49, cho thấy chất lượng xếp hạng cũng giảm.

Tín hiệu tải rà soát dưới 2,5% báo ở cả bảy bước từ 43–49 và cũng báo ở bước 37. Nên dùng tín hiệu này để mở điều tra. Đánh giá chất lượng cần lấy mẫu xác minh cả giao dịch vào hàng đợi và giao dịch ngoài hàng đợi. [Phương pháp và giới hạn](docs/MONITORING_REPLAY.md) · [Số liệu từng bước](eval/monitoring-replay.json)

### Thiết kế đánh giá

1. **Tách theo thời gian.** Fit bằng giao dịch đã có nhãn ở bước 1–27. Chọn ngưỡng bằng điểm của toàn bộ giao dịch bước 28–34, với giới hạn tối đa 5% được gửi rà soát. Giữ mô hình và ngưỡng cố định khi chấm bước 35–49.
2. **So sánh đặc trưng.** Dùng cùng cấu hình LightGBM cho ba bộ đầu vào. Đặc trưng tự tính gồm số cạnh vào và trung bình, cực đại của số cạnh vào của các giao dịch tiền nhiệm. Kiểm thử thêm cạnh đi ra từ một giao dịch và xác nhận đặc trưng của giao dịch đó không đổi.
3. **Đo trong bối cảnh lệch lớp.** AP là average precision, tính trên phần test có nhãn. Tỷ lệ lớp dương ở tập này là 6,5%. TP, FP, FN và recall cũng dùng phần có nhãn. Tỷ lệ cảnh báo dùng mọi giao dịch. Các điểm trên đường PR được lấy mẫu để vẽ. AP tính từ toàn bộ điểm dự đoán.
4. **Đọc giới hạn dữ liệu.** Đánh giá mới loại 72 đặc trưng tổng hợp lân cận hai chiều của Elliptic. Nhóm 93 cột local vẫn là dữ liệu ẩn danh có các đại lượng dẫn xuất. Để phân biệt nguồn tín hiệu, thí nghiệm chỉ cấu trúc cạnh vào dùng riêng ba đặc trưng minh bạch. [Paper Elliptic, mục 2.1.2](https://arxiv.org/abs/1908.02591)

### Benchmark offline và API minh họa

Thí nghiệm ban đầu fit trên bước 1–34 và dùng cả bộ đặc trưng đầy đủ của Elliptic. Trên bước 35–49, mô hình LightGBM hai tầng đạt AP 0,810 với đặc trưng đồ thị tự tính từ cạnh vào và 0,814 khi bổ sung cạnh ra. Random Forest trên bộ đầy đủ đạt 0,785. Các điểm này thuộc giao thức offline. API minh họa kiểm tra parity với pipeline đó và nhận đủ 165 đặc trưng, trong đó 72 cột do Elliptic tổng hợp từ cả hai chiều. [Kết quả benchmark offline](artifacts/report.json)

API trả cờ `analyst_review` khi qua ngưỡng. Repo có batch scoring, theo dõi điểm và cảnh báo, kiểm tra train–serve parity và regression gate cho benchmark offline. [Thiết kế và kiến trúc](docs/ARCHITECTURE.md)

## Tái lập

```bash
python -m pip install -r requirements.txt
python -m fg.evaluate --monitoring-output eval/monitoring-replay.json
python -m pytest -q
python -m fg.gate
```

`fg.evaluate` tải bản mirror Elliptic vào `data/raw/` nếu chưa có rồi ghi báo cáo tổng hợp. Để dựng lại hình, cài matplotlib và chạy `python eval/plot_evaluation.py` và `python eval/plot_monitoring.py`. [Nguồn dữ liệu Elliptic](https://arxiv.org/abs/1908.02591)

Để tái tạo các artifact API và batch, chạy `python -m fg.train` trước khi chạy `uvicorn fg.api:app --port 8000` hoặc `python -m fg.batch 43 44`. Giao thức benchmark ban đầu có artifact riêng và regression gate riêng.
