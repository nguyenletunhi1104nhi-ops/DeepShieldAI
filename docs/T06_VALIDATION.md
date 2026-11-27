# Kiểm chứng T06 — 28/11/2026

## Tích hợp thực tế

Đã tải checkpoint Xception deepfake chính thức DeepfakeBench v1.0.1 (87.763.531 byte), xác minh SHA256,
load state dict strict=True bằng PyTorch 2.9.1+cpu, chạy eval/inference_mode trên CPU.
Không dùng trọng số ImageNet thay thế, không fine-tune hoặc chỉnh ngưỡng theo bộ mẫu.
Pipeline inference: YuNet → crop mặt chính → RGB 256×256 INTER_CUBIC → Normalize(0,5;0,5) → Xception → softmax lớp 1.
Crop YuNet khác căn chỉnh dữ liệu huấn luyện DeepfakeBench; response có warning.

## Kiểm thử

`python -m pytest -q --basetemp outputs/test-t06-final --tb=short`: **39 passed**, 5,22 giây.
Gồm 16 test tiền xử lý trước đó, kiểm tra threshold biên, index FAKE trong softmax,
RGB/tensor contract, inference_mode, input sai shape/dtype/range, no-face không gọi classifier,
thiếu/sai checksum không tạo dự đoán, download hỏng được dọn và integration với checkpoint pretrained thật.

## Chạy 100 ảnh có nhãn

```powershell
.\.venv\Scripts\python.exe scripts/check_xception_samples.py --dataset data/raw --output outputs/t06/image-smoke
```

Source labels: 50 REAL, 50 FAKE (StyleGAN), cùng bộ MoMo_Face_Dataset_V2.
100/100 ảnh xử lý thành công; không có mẫu lỗi bị loại khỏi denominator.

| Chỉ số | Kết quả |
|---|---:|
| Accuracy nhị phân, threshold=0,50 | 46% |
| Precision lớp FAKE | 38,89% |
| Recall lớp FAKE | 14% |
| F1 lớp FAKE | 20,59% |
| REAL / UNCERTAIN / FAKE | 48 / 42 / 10 |
| Tỷ lệ kết luận REAL hoặc FAKE | 58% |
| Nhãn ba trạng thái đúng / tổng số ảnh | 24% |
| Thời gian preprocessing + inference trung bình | 1.079,69 ms/ảnh |

Confusion matrix nhị phân: TN=39, FP=11, FN=43, TP=7.
Thời gian không gồm model startup/upload/API; CPU Intel64 Family 6 Model 154, Python 3.13.2.

Ví dụ cố định, không chọn theo dự đoán:

- `images/real/face_real_001.jpg`: nhãn nguồn REAL, fake_score≈0,14907 → REAL (đúng).
- `images/fake/face_fake_001.jpg`: nhãn nguồn FAKE, fake_score≈0,23379 → REAL (sai).

Kết quả cho thấy **chưa đạt chất lượng để kết luận đáng tin cậy trên bộ ảnh StyleGAN này**.
Không diễn giải việc inference thành công thành độ chính xác đạt yêu cầu.
Đây là smoke evaluation kiểm tra tích hợp, không phải test độc lập T09: chưa xác minh training overlap/danh tính,
và checkpoint huấn luyện trên manipulation FF++ khác ảnh tổng hợp StyleGAN. Khác cách crop cũng có thể ảnh hưởng.
Chưa xác định riêng đóng góp của từng nguyên nhân; không tăng số liệu bằng loại UNCERTAIN hoặc đổi nhãn.

## Artifact

- [Tổng hợp kết quả](validation/t06-image-smoke.json).
- [Dự đoán từng ảnh, bao gồm ảnh sai](validation/t06-image-predictions.json).
- Local: `outputs/t06/real-001.json`, `outputs/t06/fake-001.json`, `outputs/t06/image-smoke/predictions.jsonl`.

## Tiếp theo

Đánh giá ảnh face swap/manipulation đúng phạm vi model; xác nhận crop/alignment và test độc lập.
Nếu demo cần phát hiện StyleGAN, chọn checkpoint có huấn luyện tương ứng hoặc fine-tune trên dữ liệu được chia độc lập.
Validation riêng để điều chỉnh ngưỡng; không tune theo bộ test này.
Chưa tích hợp prediction video, Grad-CAM hoặc API; chưa đánh dấu hoàn thành trên tracker.
