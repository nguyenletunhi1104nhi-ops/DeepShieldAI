# DeepShieldAI

Pipeline phát hiện/cắt khuôn mặt và tiền xử lý **ảnh JPG/JPEG/PNG, video MP4** (T05).
Đầu ra sẵn sàng để tích hợp model ở T06/T07; chưa thực hiện phân loại thật/giả.

## Chạy nhanh trên Windows / PowerShell

Chạy các lệnh từ thư mục gốc repository. Python 3.11–3.13; đã kiểm tra trên Python 3.13.2.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m backend.preprocess_cli download-model
.\.venv\Scripts\python.exe scripts/prepare_dataset.py --zip "C:\Users\ADMIN\Downloads\MoMo_Face_Dataset_V2.zip" --output data/raw
.\.venv\Scripts\python.exe -m backend.preprocess_cli dataset --input data/raw --output outputs/momo-v2
```

`download-model` cần Internet một lần, kiểm tra SHA256 trước khi lưu. Xử lý media chạy local.
Thư mục giải nén và đầu ra phải là thư mục **mới**, tránh ghi đè dữ liệu.
Nếu `outputs/momo-v2` đã tồn tại, chọn tên khác khi chạy lại.
Dataset runner dùng duy nhất `metadata.csv`, xác minh SHA256 nếu có, giữ nguyên nhãn/nguồn/split.
Các mẫu không hợp lệ được ghi vào manifest; runner tiếp tục mẫu kế tiếp và trả exit code 1 nếu có lỗi.

Chạy riêng ảnh hoặc video:

```powershell
.\.venv\Scripts\python.exe -m backend.preprocess_cli image --input data/raw/images/real/face_real_001.jpg --output outputs/image-demo
.\.venv\Scripts\python.exe -m backend.preprocess_cli video --input data/raw/videos/real/video_real_001.mp4 --output outputs/video-demo
.\.venv\Scripts\python.exe -m pytest -q --basetemp outputs/test-tmp
```

## Pipeline và đầu ra

1. Kiểm tra loại file, nội dung, dung lượng và độ phân giải; video kiểm tra codec/FPS/thời lượng.
2. Ảnh: xử lý EXIF orientation, RGB; alpha ghép lên nền trắng. Video: lấy mẫu 1 fps, tối đa 30 frame.
3. YuNet phát hiện khuôn mặt; bỏ mặt nhỏ hơn 32 px, chọn mặt lớn nhất.
4. Cắt vuông, thêm lề 20% **mỗi phía**; phần vượt biên dùng reflection padding; resize 299 × 299.
5. Chuyển RGB, float32, CHW, chuẩn hóa `(pixel / 255 - mean) / std`.
6. Lưu PNG, tensor NCHW, bbox, confidence detector, timestamp, padding và tọa độ crop.

Mặc định: ảnh ≤10 MiB; video ≤50 MiB, ≤30 giây; tối đa 25 triệu pixel/frame.
Không có mặt → `INSUFFICIENT_DATA`; video cần ≥1 frame có mặt và coverage ≥50% số frame dự kiến.
`READY` chỉ có nghĩa **đã tiền xử lý đủ dữ liệu**, không phải REAL/FAKE.
Nếu status là `INSUFFICIENT_DATA`, không gọi classifier dù có một vài crop hợp lệ.
Confidence YuNet là độ tin cậy phát hiện mặt, không phải điểm deepfake.

```text
outputs/momo-v2/
  report.json                  # tổng hợp kết quả thực chạy
  manifest.jsonl               # mỗi media một dòng, giữ metadata nguồn
  media/images/real/*.jpg/
    face_000.png               # RGB 299 × 299, chưa normalize
    faces.npy                  # float32 [N, 3, 299, 299]
    metadata.json              # config + kết quả + bbox/timestamp
  media/videos/real/*.mp4/     # cùng cấu trúc, một PNG/frame hợp lệ
```

Không lưu tensor của frame không có mặt; `tensor_index` liên kết từng crop với record frame.
Các dữ liệu mẫu và trọng số không được đưa vào Git.
Gọi hàm dịch vụ trực tiếp không ghi ảnh/video ra đĩa; CLI ghi đầu ra để kiểm tra và bàn giao.

## Tích hợp cho Phát / T06

```python
import numpy as np
from backend.app.services.face_detector import YuNetDetector
from backend.app.services.image_processor import preprocess_image
from backend.app.services.video_processor import preprocess_video

detector = YuNetDetector()  # khởi tạo một lần, dùng lại
result = preprocess_image("input.jpg", detector)
# Hoặc: result = preprocess_video("input.mp4", detector)
if result.status == "READY":
    batch = np.stack([sample.tensor for sample in result.samples])
    # batch: float32 NCHW; torch.from_numpy(batch) khi tích hợp PyTorch.
    # Chạy checkpoint deepfake thật ở T06/T07.
else:
    # Map sang status INSUFFICIENT_DATA; label/fake_score để null.
    pass
```

`MediaError` cung cấp `code`, `http_status`, message; FastAPI có thể map sang HTTP 400/413/415/422.
Model thiếu/sai checksum là lỗi cấu hình khi khởi động, không phải lỗi người upload.
Chi tiết contract, giới hạn và cách chiếu heatmap: [docs/T05_HANDOFF.md](docs/T05_HANDOFF.md).

## Cấu hình checkpoint

Mặc định `mean=std=(0.5,0.5,0.5)` → [-1,1], RGB 299 × 299.
Đây là cấu hình khởi tạo, **chưa xác nhận tương thích checkpoint Xception của nhóm**.
Tên kiến trúc Xception không đủ để quyết định normalization, crop hay interpolation.
Khi chọn checkpoint, kiểm tra preprocessing trong mã inference/training đi kèm.

Override bằng JSON, ví dụ `configs/preprocessing.json`, rồi thêm `--config configs/preprocessing.json`:

```json
{"size": 299, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5], "margin": 0.2}
```

Đổi layout sang NHWC khi dùng Keras: `batch.transpose(0, 2, 3, 1)`.
Không normalize lại tensor đã chuẩn hóa.

## Nguồn kỹ thuật

- [OpenCV FaceDetectorYN](https://docs.opencv.org/4.x/df/d20/classcv_1_1FaceDetectorYN.html)
- [YuNet / OpenCV Zoo, weights và MIT license](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [Keras Xception: 299 × 299 và preprocess_input [-1,1]](https://keras.io/api/applications/xception/xception_model/)
