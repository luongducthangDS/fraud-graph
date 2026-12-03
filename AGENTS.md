# fraud-graph: agent notes

Dự án phủ phần Fraud Detection trong JD (ML, Graph, Anomaly, Semi-supervised, realtime và batch). Public tại github.com/luongducthangDS/fraud-graph.

11/11: thư mục mất khi di chuyển, khôi phục từ lịch sử Claude Code; 12/11 đã push và train lại `artifacts/` (số khớp).

Đọc trước khi làm: [docs/RULES.md](docs/RULES.md) > [docs/PRD.md](docs/PRD.md) > [ARCHITECTURE](docs/ARCHITECTURE.md), [DESIGN](docs/DESIGN.md), [TASKS](docs/TASKS.md), [PROGRESS](docs/PROGRESS.md).

## Trạng thái (2026-11-12)
- Batch PR-AUC 0,814 / F1 0,824, realtime PR-AUC 0,810; sau step 43 F1 sập mà PSI không bắt được. Chi tiết ở `docs/PROGRESS.md`.
- 12/11: regression gate trong CI, API key, log JSON, `/metrics`, `action: analyst_review`, sơ đồ Mermaid.
- Việc tiếp theo: mục đầu tiên chưa tick trong `docs/TASKS.md`.

## 2026-12-03 — Đánh giá Fraud Graph cho CV TPBank Data Scientist

- `python -m fg.evaluate` chạy dữ liệu Elliptic theo fit 1–27, validation 28–34, test 35–49. Tải cảnh báo giới hạn ở 5% trên validation. Trên 16.670 giao dịch test có nhãn, AP local 0,759 và local + cạnh vào 0,756. Ở ngưỡng cố định của mô hình thứ hai, recall 68,3% trước bước 43 và 0% từ bước 43. Biểu đồ và kết quả tổng hợp ở `eval/`.
- Benchmark/API ban đầu nhận cả đặc trưng tổng hợp hai chiều đã tính sẵn của Elliptic. Số AP 0,810 của benchmark cũ thuộc giao thức offline. Thí nghiệm chỉ dùng cấu trúc cạnh vào giúp tách phần có thể kiểm chứng từ đồ thị. README và tài liệu API nêu rõ giới hạn này.
- Chạy `python -m fg.evaluate --monitoring-output eval/monitoring-replay.json` để tái lập replay. Với local + cạnh vào ở bước 43–49, ngưỡng cố định phát hiện 0/169 với 281 cảnh báo, top 5% mỗi bước phát hiện 2/169 với 1.480 lượt. AP theo giai đoạn giảm từ 0,886 xuống 0,035. Tải dưới 2,5% báo ở bước 37 và cả bảy bước 43–49. Đã ghi số liệu tổng hợp, biểu đồ và giới hạn trong `docs/MONITORING_REPLAY.md`. Dải giám sát cần kiểm chứng trên chuỗi khác trước khi triển khai, còn API hiện tại vẫn dùng ngưỡng riêng.

## Gotchas
- Dùng `.venv` riêng; `python` mặc định của shell là venv DocuMindAI.
- Test hạ `train.N_TREES` xuống 50, đừng bỏ.
- Ngưỡng API 0,24 (OOF) là cố ý; `FG_THRESHOLD` để ghi đè.
- `artifacts/store.parquet` (~36 MB, gitignored) được copy vào Docker image; chỉ `report.json` được commit.
- Gate đọc `artifacts/report.json`: train lại thì chạy `python -m fg.gate`; cập nhật `eval/baseline.json` chỉ khi có chủ đích.
