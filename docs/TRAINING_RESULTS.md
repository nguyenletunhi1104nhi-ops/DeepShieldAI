# Kết quả train và đánh giá đưa lên GitHub — 02/12/2026

Repository chứa code train/inference/web, cấu hình thí nghiệm, báo cáo JSON/CSV
trong `docs/validation/` và ba head regional nhỏ dùng cho web. Không công bố dữ
liệu ảnh/video cá nhân, cache đặc trưng, môi trường Python/Node hoặc model pretrained lớn.

## Kết quả đã chạy

| Thí nghiệm | Kết quả | Phạm vi |
|---|---|---|
| Regional mắt + miệng, seed 42/43/44 | 7/10, 6/10, 7/10 | 10 video validation đã quan sát; không phải accuracy của ensemble |
| Chỉ mắt | 6/10, 5/10, 5/10 | Cả ba chọn epoch 0 |
| Chỉ miệng | 6/10 cả ba seed | Cùng tập validation |
| Đối chứng toàn mặt phi tuyến | 7/10, 7/10, 6/10 | Một seed chọn epoch 0; không dùng thứ tự thời gian |
| FFT, ba kiến trúc | 5/10 ở cả ba seed | Chưa có bằng chứng tốt hơn đối chứng |
| GRU | 5/10, 6/10, 6/10 | Chưa vượt đối chứng không dùng thứ tự |
| SigLIP pretrained, không train lại | 54/100 ảnh | REAL/StyleGAN đã quan sát; không phải test face-swap độc lập |

Không cộng các lần chạy thành nhiều mẫu độc lập. Không gọi điểm softmax là xác
suất đã hiệu chỉnh. Kết quả ở ngưỡng nhị phân 0,5 bao gồm cả các mẫu UNCERTAIN.

## Nguồn báo cáo

- [Phát triển từng thành phần](COMPONENT_DEVELOPMENT.md), kèm
  [run, history và kết quả replay](validation/component-development-v1-20261201.json).
- [Thử nghiệm bốn nhánh](FOUR_BRANCH_CUSTOM_EXPERIMENT.md), kèm
  [so sánh](validation/custom-four-branch-v1-comparison.json).
- [SDFVD fusion](SDFVD_FUSION_TRAINING.md), [full-tail](SDFVD_FULL_FACE_TAIL.md):
  cấu hình, lịch sử loss, validation và kiểm chứng nằm trong `docs/validation/sdfvd-*`.
- [Tích hợp video](VIDEO_PREDICTION_TIMESTAMPS.md): web dùng trung bình ba head
  regional; các báo cáo cũ ghi “web giữ nguyên” là trạng thái lịch sử của thí nghiệm đó.
- [Nhánh ảnh AI](AI_IMAGE_BRANCH.md) và [kiểm chứng XAI/reliability](XAI_RELIABILITY.md).
  Một ảnh có score 0,9965 đổi xuống 0,000086 khi nén JPEG quality70; model chưa ổn định.

## Checkpoint và chạy lại

Ba checkpoint regional ở `artifacts/models/regional-ensemble-v1/` có hash trong
`configs/models/regional-ensemble-v1.json`. Đường dẫn deploy này thay cho thư mục
`outputs/training/` cục bộ; nội dung và SHA256 checkpoint không đổi.

YuNet, Xception và SigLIP cần chuẩn bị riêng theo README và các script download
có kiểm tra checksum. Không tải lại hoặc phân phối dataset nếu chưa có quyền sử dụng.
Muốn tái train cần manifest/dataset hợp lệ cục bộ đúng contract và nguồn đã ghi
trong run config; báo cáo và hash không thay thế dữ liệu đầu vào.

Chạy `python -m pytest -q` và `npm --prefix frontend run build`.
Trước đợt công bố: toàn bộ **183 tests đạt**, frontend build đạt. Các kiểm tra này
không chứng minh accuracy hoặc khả năng định vị giả mạo tổng quát.

Các việc chưa hoàn thành: tập test độc lập có nhãn được xác minh, mask ground truth
để đo IoU, calibration tách biệt và kiểm chứng thương mại theo điều kiện nguồn dữ liệu/model.
