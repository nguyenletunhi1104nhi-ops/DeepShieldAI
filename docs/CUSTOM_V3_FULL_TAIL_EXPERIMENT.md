# Train tiếp trên bộ custom hiện có — 01/12/2026

Theo yêu cầu tiếp tục dùng dữ liệu hiện tại, đã hoàn tất đợt fine-tune lớp chập cuối `conv4` và lớp phân loại của Xception. Không đổi model hoặc cấu hình web.

## Dữ liệu và cấu hình

- Train: nhóm B, cặp 006–012 và 014–015, **18 video / 289 crop**.
- Validation: nhóm A, cặp 001–005, **10 video / 148 crop**.
- Giữ riêng 013 và 016–021; không có test độc lập. Nhóm nguồn do người dùng cung cấp, donor theo hồ sơ tạo dữ liệu; chưa xác minh chéo danh tính người đích/donor.
- Giữ square crop RGB256, cubic, reflection padding, margin 20% mỗi cạnh, mean/std 0.5. Không dùng biến thể căn chỉnh hoặc encode bổ sung.
- Bắt đầu từ checkpoint pretrained gốc, không từ head-only đã train. Đóng băng prefix và toàn bộ BatchNorm; học conv4 lr 1e-5 và head lr 1e-4; AdamW weight decay 1e-4, mini-batch 8, seed 42, tối đa 3 epoch, patience 2. Cân bằng loss theo video và lớp.
- Chọn checkpoint bằng balanced accuracy cấp video tại ngưỡng 0.5, hòa thì chọn log loss nhỏ hơn; **có tính epoch 0**. Không đổi ngưỡng.

## Kết quả trên cùng 10 video validation

| Chỉ số | Pretrained | Head-only trước đó | Conv4 + head được chọn |
|---|---:|---:|---:|
| Binary accuracy / balanced accuracy | 40.0% | 40.0% | 40.0% |
| REAL recall | 0.0% | 0.0% | 0.0% |
| FAKE recall | 80.0% | 80.0% | 80.0% |
| Video log loss | 1.1040 | 1.0898 | 0.9827 |

Ma trận nhị phân của checkpoint được chọn, ngưỡng 0.5:

| Nhãn đầu vào | Đoán REAL | Đoán FAKE |
|---|---:|---:|
| 5 REAL | 0 | 5 |
| 5 FAKE | 1 | 4 |

ROC-AUC: 0.240 → 0.240. Epoch chọn **3**, số epoch thực chạy **3**. Tổng thời gian 520.5 giây, trong đó cache prefix 452.6 giây. Đây không phải benchmark phần cứng kiểm soát.

Theo ngưỡng giao diện 0.3/0.7, kết quả là `{"UNCERTAIN": 6, "FAKE": 4}`. Accuracy nhị phân ở bảng vẫn tính cả UNCERTAIN tại ngưỡng 0.5, không phải độ chắc chắn của giao diện.

Head-only trước đó dùng cập nhật full-batch, đợt này dùng mini-batch. Vì vậy bảng so sánh các lần chạy trên cùng split; không thể quy mọi thay đổi chỉ cho việc mở conv4. Dữ liệu validation đã được xem và chỉ có một nhóm nguồn; chưa thể suy ra accuracy trên người/video/công cụ ghép mới.

Kết luận: đợt train thêm chưa cải thiện accuracy hoặc AUC trên validation. Tại ngưỡng 0.5 vẫn báo nhầm 5/5 REAL và bỏ sót 1/5 FAKE. Log loss giảm nhưng không đủ để chọn model này thay production. Theo ngưỡng giao diện, số UNCERTAIN tăng lên 6/10; không diễn giải accuracy nhị phân thành độ chắc chắn của giao diện. Checkpoint được giữ riêng để đối chiếu, không triển khai.

## Kiểm chứng và artifacts

Chín kiểm thử lớp train/tail đạt. Đối soát xác nhận checkpoint strict reload, các tensor prefix/BatchNorm giữ nguyên, metric validation tính lại khớp báo cáo và forward đầy đủ khớp prefix cache. Chỉ các tensor conv4/head được phép thay đổi. Model production không thay đổi.

- Kết quả/checkpoint: `outputs/training/custom-v3-full-tail-v1/`.
- Cache riêng: `outputs/feature-cache/custom-v3-full-prefix-v1/`.
- [JSON kết quả và kiểm chứng](validation/custom-v3-full-tail-v1-comparison.json).
- Script `scripts/train_sdfvd_full_tail.py` hiện hỗ trợ `--crops` cho crop toàn mặt ngoài SDFVD; `scripts/verify_sdfvd_full_tail.py --crops` kiểm tra tương ứng.

Lệnh chạy lại cần output mới:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/train_sdfvd_full_tail.py --crops data/processed/custom-v3-development-v1 --baseline-features outputs/training/custom-v3-head-v1/features.pt --cache outputs/feature-cache/custom-v3-full-prefix-v1 --output outputs/training/custom-v3-full-tail-new --epochs 3
```
