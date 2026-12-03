# Fraud Graph · Phân tích sự cố từ bước 43

Khi recall giảm về 0%, việc hạ ngưỡng có còn giúp tận dụng ngân sách rà soát 5% không? Thí nghiệm dùng lại điểm dự đoán từ cùng một LightGBM để tách ảnh hưởng của tải rà soát khỏi chất lượng xếp hạng. Đây là phân tích hồi cứu trên Elliptic. [Mô tả dữ liệu gốc](https://arxiv.org/abs/1908.02591)

## Thiết kế replay

1. Fit ở bước 1–27 và chọn ngưỡng trên tất cả giao dịch bước 28–34, giới hạn tối đa 5% cảnh báo. Giữ nguyên mô hình khi chấm bước 35–49. Chạy hai mô hình local và local + cạnh vào.
2. So ngưỡng cố định với việc xếp hạng ở cuối từng bước. Chính sách thứ hai chọn tối đa `floor(0.05 × số giao dịch)` và dùng ID để phá hòa. Hàng đợi được tính trước khi đọc nhãn. Kết quả ở từng bước dùng toàn bộ giao dịch để tính tải và chỉ dùng phần có nhãn để tính AP, precision và recall.
3. Gắn cờ khi tải của ngưỡng cố định ra khỏi dải 2,5–7,5% quanh mục tiêu 5%. Dải này là giả định vận hành của thí nghiệm. Theo dõi thêm PSI trên phân phối điểm so với validation với các khoảng theo phân vị. Mốc 43 đã biết từ dữ liệu và tài liệu gốc nên chỉ dùng để đọc kết quả hồi cứu.

## Kết quả của local + cạnh vào

| Giai đoạn Elliptic | AP / tỷ lệ lớp dương có nhãn | Lượt rà ở ngưỡng cố định | Ca phát hiện / ca có nhãn | Lượt rà top 5% từng bước | Ca phát hiện / ca có nhãn |
|---|---:|---:|---:|---:|---:|
| Bước 35–42 | 0,886 / 9,16% | 1.531 | 624/914 (68,3%) | 1.889 | 648/914 (70,9%) |
| Bước 43–49 | 0,035 / 2,53% | 281 | 0/169 (0%) | 1.480 | 2/169 (1,2%) |

Ở bước 43, ngưỡng cố định chỉ tạo **19 cảnh báo** trong **5.063 giao dịch**. Hàng đợi top 5% lấy **253 giao dịch** và vẫn không gặp ca nào trong **24 ca dương có nhãn** của bước đó. Từ bước 43–49, tỷ số AP trên tỷ lệ lớp dương giảm từ khoảng 9,67× ở giai đoạn trước xuống 1,40×. Đối chứng chỉ dùng local cũng phát hiện 2/169 ở cùng 1.480 lượt rà, nên phần cạnh vào trong thí nghiệm này không giải quyết được suy giảm.

Đặt cạnh số ca phát hiện với khối lượng chưa kiểm chứng. Trong 1.480 giao dịch được chọn bởi top 5% ở bước 43–49, **1.449 chưa có nhãn**. Hai ca quan sát được nằm trong 31 giao dịch có nhãn của hàng đợi. Tỷ lệ 2/31 chỉ mô tả phần này.

## Ứng dụng vào vận hành

- **Tín hiệu sớm.** Tải rà tại ngưỡng cố định xuống dưới 2,5% ở cả bảy bước 43–49 của hai mô hình. Cả hai cũng phát tín hiệu thiếu tải ở bước 37. Với local + cạnh vào, PSI so với validation là 0,256 ở bước 43 rồi nằm khoảng 0,08–0,15 trong sáu bước còn lại. Tải rà và PSI là tín hiệu mở điều tra. Recall cần nhãn phản hồi.
- **Rà mẫu để kiểm chứng.** Lấy mẫu theo lớp hàng đợi và dải điểm, có cả giao dịch dưới ngưỡng. Ghi xác suất chọn mẫu và thời điểm có nhãn. Đánh giá lại bằng trọng số nghịch đảo xác suất chọn sau khi đủ nhãn, đồng thời theo dõi phần chưa được xác minh.
- **Giới hạn triển khai.** Top 5% cần biết điểm và quy mô của cả bước, phù hợp với xử lý theo lô. Dải giám sát mới chỉ được phát lại trên một chuỗi lịch sử và mốc suy giảm đã biết. Cần thử trên giai đoạn khác để đo tần suất cảnh báo và độ trễ trước khi dùng làm ngưỡng vận hành.

[Mã tạo hàng đợi và giám sát](../fg/monitoring_replay.py) · [Số liệu tổng hợp](../eval/monitoring-replay.json) · [Ảnh báo cáo](../eval/monitoring-replay.png)
