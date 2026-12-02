# Rules

## Bất biến (không gỡ)
- Chia theo thời gian: train step 1–34, test 35–49. Test `test_test_labels_never_used` (lật nhãn test, điểm không đổi) phải luôn pass.
- Đặc trưng đồ thị tự tính cho API chỉ dùng cạnh vào. Cạnh ra tự tính chỉ cho batch. API benchmark nhận cả 72 cột hai chiều của Elliptic, do đó parity chỉ chứng minh API và offline đồng nhất. Mọi đặc trưng mới của API vẫn cần kiểm parity.
- Ngưỡng API 0,24 chọn trên out-of-fold. Không đổi sang 0,5 dù test đẹp hơn (nhìn test là rò rỉ); dùng `FG_THRESHOLD` nếu cần ghi đè khi triển khai.
- Test hạ `train.N_TREES` xuống 50; không bỏ, nếu không CI mất hơn 10 phút.

## Quy ước
- Dùng `.venv` riêng; `python` mặc định của shell là venv DocuMindAI.
- LightGBM `n_jobs=1` khi máy có job nặng khác; máy rảnh có thể tăng.
- Số trong README lấy từ `eval/evaluation.json` cho đánh giá mới và `artifacts/report.json` cho benchmark/API ban đầu.

## AI không bao giờ được
- Commit `data/` hoặc `artifacts/store.parquet`.
- Tạo remote/push khi user chưa yêu cầu.
