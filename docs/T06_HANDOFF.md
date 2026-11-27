# Bàn giao T06 — Xception pretrained, dự đoán ảnh

## Model và nguồn

- Checkpoint chính thức: [DeepfakeBench v1.0.1](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1), `xception_best.pth`.
- URL tải cố định: https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/xception_best.pth
- Dung lượng: 87.763.531 byte.
- SHA256: `dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47`.
- Huấn luyện: FaceForensics++, compression c23, Xception original, hai lớp.
- [Config upstream](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/config/detector/xception.yaml).
- [Dataset loader upstream](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/dataset/abstract_dataset.py): RGB, resize 256, INTER_CUBIC, Normalize(0,5; 0,5).
- [Detector upstream](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/training/detectors/xception_detector.py): fake score = softmax(logits)[:,1].

Kiến trúc vendored tại `backend/app/models/xception.py` từ tag v1.0.1: chỉ bỏ phụ thuộc registry benchmark;
giữ nguyên architecture và forward. Giữ thông tin tác giả và giấy phép tại
`backend/app/models/LICENSE.DeepfakeBench.txt`. DeepfakeBench dựa trên mã FaceForensics; thông tin nguồn có trong header.
**CC BY-NC 4.0**, dùng cho nghiên cứu/demo phi thương mại; không mặc định có quyền dùng thương mại.

Khác pipeline huấn luyện: dự án dùng YuNet + crop vuông có lề 20% mỗi phía và reflection padding;
DeepfakeBench dùng dữ liệu đã căn chỉnh mặt. Kích thước/normalization/interpolation khớp checkpoint,
nhưng không tuyên bố tái tạo toàn bộ preprocessing benchmark. Warning tương ứng luôn có trong response.

## Interface cho Phát

```python
from backend.app.services.deepfake_detector import XceptionDetector, predict_image
from backend.app.services.face_detector import YuNetDetector

face_detector = YuNetDetector()
classifier = XceptionDetector(device="cpu", threads=4)
result = predict_image("uploaded.jpg", face_detector, classifier)
```

Khởi tạo detector/model một lần, dùng lại qua request. `threads=4` đặt số luồng CPU PyTorch cho process;
truyền None để giữ cấu hình luồng do ứng dụng quản lý. CUDA chỉ dùng khi chủ động chọn và có sẵn.
Inference dùng `eval()` và `torch.inference_mode()`; không huấn luyện hoặc cập nhật weights.
`torch.load(..., weights_only=True)` chỉ load state dict đã xác minh SHA256, map CPU rồi chuyển device.
Loại prefix `backbone.`, load strict=True; toàn bộ key/shape bắt buộc khớp, không tải ImageNet fallback.

| Trường | Ý nghĩa |
|---|---|
| status | SUCCESS hoặc INSUFFICIENT_DATA |
| label | REAL / FAKE / UNCERTAIN; null khi không đủ dữ liệu |
| binary_label | REAL/FAKE ở ngưỡng 0,50, chỉ dùng đối chiếu; null khi không đủ dữ liệu |
| fake_score, real_score | softmax lớp 1 và 1-score; null khi không đủ dữ liệu |
| risk_level | LOW / MEDIUM / HIGH theo label; null khi không đủ dữ liệu |
| processing_ms | preprocessing + inference, không gồm startup/model loading/upload |
| faces_detected | số mặt đạt ngưỡng; chỉ phân loại mặt lớn nhất |
| face | bbox/padding/crop/landmarks mặt được dùng |
| model_version | deepfakebench-xception-ffpp-c23-v1.0.1 |
| warnings | khác crop training, nhiều mặt nếu có |
| thresholds | real_max=0,30; fake_min=0,70; binary=0,50 |
| disclaimer | điểm chưa hiệu chỉnh, không dùng làm căn cứ duy nhất |

Không đưa trực tiếp tensor T05 299×299 vào `predict_batch`.
`predict_batch` chỉ nhận numpy float32 [N,3,256,256], RGB chuẩn hóa [-1,1], trả numpy [N] điểm FAKE.
Có thể dùng tiếp cho T07 nhưng T06 chưa tích hợp prediction/tổng hợp video.
API thêm request_id/heatmap khi tích hợp T10/T08; T06 không tạo heatmap hoặc đưa bằng chứng giả.

File đầu vào lỗi: `MediaError` từ T05. Checkpoint thiếu/sai checksum hoặc logits không hợp lệ: `ModelError`.
Không serialize stack trace/đường dẫn server ra frontend; backend map ModelError thành lỗi dịch vụ.
Không có mặt không gọi classifier; label/score/risk đều null. Caller xóa file upload trong finally.

## Lệnh chạy

```powershell
.\.venv\Scripts\python.exe -m backend.predict_cli download-model
.\.venv\Scripts\python.exe -m backend.predict_cli image --input data/raw/images/real/face_real_001.jpg
.\.venv\Scripts\python.exe -m backend.predict_cli image --input data/raw/images/fake/face_fake_001.jpg
.\.venv\Scripts\python.exe -m pytest -q --basetemp outputs/test-t06-new
.\.venv\Scripts\python.exe scripts/check_xception_samples.py --dataset data/raw --output outputs/t06-new-run
```

CLI exit code: 0 = phân tích thành công (kể cả UNCERTAIN); 2 = INSUFFICIENT_DATA; 1 = lỗi.
Trọng số không commit; tải bằng lệnh có kiểm tra checksum. Model startup không tự tải mạng.

## Kiểm chứng và giới hạn

Kết quả smoke được ghi trong `outputs/t06/image-smoke/{predictions.jsonl,summary.json}`.
Bộ ảnh có 50 REAL và 50 FAKE tổng hợp StyleGAN; model được huấn luyện phát hiện manipulation FF++.
Không thay nhãn hay điều chỉnh ngưỡng theo bộ này. Chưa xác minh training overlap/danh tính.
Không coi smoke là test độc lập hoặc dùng thay metrics T09.
Xception có thể dự đoán sai; vùng nghi ngờ/Grad-CAM chưa có và không được suy diễn từ score.
T06 không tự đánh dấu checkbox tracker.
