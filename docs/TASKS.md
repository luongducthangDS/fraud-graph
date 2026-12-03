# Tasks

## Đã xong (2026-11-09 → 10)
- [x] Dữ liệu, đặc trưng đồ thị, hai tầng realtime/batch, baseline IF/RF, self-training
- [x] API realtime (parity), batch job, PSI monitoring, Docker, CI

## Tiếp theo (lần lượt từ trên xuống)
- [x] (12/11) Tạo repo GitHub và push; train lại artifacts (số khớp README), commit `report.json`
- [x] (12/11) Chuẩn CV: regression gate `fg/gate.py` + `eval/baseline.json` trong CI; API key, validate input, 503, `action: analyst_review`, log JSON + request id + model version, `/metrics` có tỉ lệ cảnh báo gần đây; sơ đồ Mermaid + quyết định thiết kế
- [x] (02/12) Đánh giá độc lập cho portfolio: tách fit, validation và test theo thời gian, khóa ngưỡng theo tải cảnh báo, kiểm tra đặc trưng cạnh vào và mức giảm recall. README dẫn tới minh chứng, mã và kiểm thử.
- [x] (03/12) Replay giám sát tải rà và PSI đã phát hiện thiếu tải ở bước 43–49. So top 5% theo bước với ngưỡng khóa để đo khả năng phục hồi chất lượng xếp hạng.
- [ ] Đo tần suất báo động và độ trễ giám sát trên giai đoạn khác trước khi đưa dải tải rà vào API.
- [ ] Online store dùng Redis thay bộ nhớ một tiến trình
- [ ] Thử GNN (GraphSAGE) so với hai tầng LightGBM
