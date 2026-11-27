# DeepShieldAI

Pipeline phát hiện/cắt khuôn mặt và tiền xử lý **ảnh JPG/JPEG/PNG, video MP4** (T05),
kèm **Xception pretrained dự đoán ảnh thật/giả** (T06).
Lấy mẫu video đã có; dự đoán và tổng hợp điểm video thuộc T07.

## Dự đoán ảnh bằng Xception (T06)

Checkpoint: **DeepfakeBench v1.0.1 `xception_best.pth`**, đã huấn luyện trên FaceForensics++ c23,
không phải backbone chỉ pretrained ImageNet. Trọng số ~87,8 MB tải riêng, không đưa vào Git.
Nguồn model và mã kiến trúc có giấy phép **CC BY-NC 4.0**; cần quyền riêng nếu dùng thương mại.
Chi tiết nguồn, contract và giới hạn: [docs/T06_HANDOFF.md](docs/T06_HANDOFF.md).

```powershell
# CPU: cài trước để tránh tải bản torch ngoài nhu cầu demo.
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m backend.preprocess_cli download-model
.\.venv\Scripts\python.exe -m backend.predict_cli download-model
.\.venv\Scripts\python.exe -m backend.predict_cli image --input data/raw/images/real/face_real_001.jpg --output outputs/prediction-real.json
.\.venv\Scripts\python.exe -m backend.predict_cli image --input data/raw/images/fake/face_fake_001.jpg --output outputs/prediction-fake.json
```

Nếu chưa có `.venv`, tạo môi trường bằng `python -m venv .venv` trước.
Đường dẫn output phải chưa tồn tại. Có thể bỏ `--output` để chỉ in JSON.
Lần đầu tải model cần Internet; inference chạy local, không tải ảnh người dùng lên dịch vụ ngoài.

```python
from backend.app.services.deepfake_detector import XceptionDetector, predict_image
from backend.app.services.face_detector import YuNetDetector

faces = YuNetDetector()
classifier = XceptionDetector()  # khởi tạo một lần khi backend startup
result = predict_image("input.jpg", faces, classifier)
print(result["label"], result["fake_score"])
```

`fake_score = softmax(logits)[1]`; REAL=0, FAKE=1.
`label`: REAL nếu score ≤0,30; FAKE nếu score ≥0,70; giữa hai ngưỡng là UNCERTAIN.
`binary_label` dùng ngưỡng 0,50 để đối chiếu nhị phân; frontend dùng `label` để giữ UNCERTAIN.
Không có mặt: INSUFFICIENT_DATA, label và score là null.
Model thiếu/sai checksum hoặc inference lỗi: báo lỗi, không sinh điểm dự phòng.
Điểm chưa được hiệu chỉnh thành xác suất. Ngưỡng khởi tạo chưa tune trên validation.

T06 tự dùng **RGB 256×256, INTER_CUBIC, float32 NCHW, mean/std=0,5** theo checkpoint.
Không đưa trực tiếp tensor 299×299 từ T05 vào model này.
YuNet/crop vuông của dự án khác căn chỉnh mặt của DeepfakeBench; response ghi warning về khác biệt này.

Chạy smoke evaluation trên 100 ảnh có nhãn, ghi cả kết quả sai:

```powershell
.\.venv\Scripts\python.exe scripts/check_xception_samples.py --dataset data/raw --output outputs/t06-new-run
```

Ảnh giả trong ZIP là StyleGAN, khác miền FaceForensics++ dùng huấn luyện checkpoint.
Đây là kiểm tra tích hợp, chưa phải đánh giá test độc lập cho T09.
Lần chạy hiện tại: **46% accuracy nhị phân, recall FAKE 14%, 42/100 UNCERTAIN**.
Chưa đạt chất lượng kết luận đáng tin cậy trên bộ ảnh này; xem [kết quả đầy đủ](docs/T06_VALIDATION.md).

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

## Dùng riêng đầu ra tiền xử lý T05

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
    # Đây là tensor mặc định T05 299×299. Với Xception T06, dùng predict_image ở trên.
else:
    # Map sang status INSUFFICIENT_DATA; label/fake_score để null.
    pass
```

`MediaError` cung cấp `code`, `http_status`, message; FastAPI có thể map sang HTTP 400/413/415/422.
Model thiếu/sai checksum là lỗi cấu hình khi khởi động, không phải lỗi người upload.
Chi tiết contract, giới hạn và cách chiếu heatmap: [docs/T05_HANDOFF.md](docs/T05_HANDOFF.md).

## Cấu hình checkpoint

Mặc định `mean=std=(0.5,0.5,0.5)` → [-1,1], RGB 299 × 299.
Đây là cấu hình riêng của CLI T05. **Xception T06 dùng cấu hình 256×256 riêng đã ghi ở trên**.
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
