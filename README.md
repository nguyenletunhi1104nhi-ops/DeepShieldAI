# DeepShieldAI

[Tổng hợp kết quả train, checkpoint đi kèm và giới hạn đánh giá](docs/TRAINING_RESULTS.md).

Đã thêm **Grad-CAM cho ảnh và frame có điểm cao nhất**: SigLIP toàn ảnh,
Xception toàn mặt hoặc đúng nhánh mắt/miệng ba seed. Heatmap giải thích ảnh hưởng
tới điểm model, không xác nhận vùng bị giả mạo và không làm tăng accuracy.
[Cách xem, kiểm chứng và giới hạn](docs/GRADCAM.md).

Đã bổ sung Direct CAM đối chiếu SigLIP, viewer ảnh gốc/heatmap/chồng lớp và kiểm tra
ROI/TTL. Phát hiện một mẫu có AI score đảo chiều sau nén JPEG; chưa đủ độ ổn định
để dùng làm kết luận. [Báo cáo kiểm chứng XAI và độ tin cậy](docs/XAI_RELIABILITY.md).

Đã nhập và bật model ảnh AI riêng, kiểm chứng API thật. Trên 100 ảnh REAL/StyleGAN
đã quan sát, model đúng **54/100** tại ngưỡng 0,5; còn báo nhầm nhiều và chưa có
hiệu chỉnh xác suất hoặc test độc lập. Giao diện ghi rõ trạng thái thử nghiệm.
[Nguồn model, kết quả thực tế và giới hạn](docs/AI_IMAGE_BRANCH.md).

**Cập nhật luồng video:** web dùng nhánh mắt+miệng đã train, trung bình ba seed,
có timestamp, ảnh toàn khung hình/crop mặt, cụm mẫu điểm cao và xuất CSV/JSON.
Model vẫn là bản thử nghiệm chưa hiệu chỉnh xác suất. Các ghi chú “web giữ nguyên”
ở báo cáo cũ mô tả giai đoạn trước lần tích hợp này.
[Luồng mới, cách chạy và kiểm chứng](docs/VIDEO_PREDICTION_TIMESTAMPS.md).

Đã phát triển riêng từng thành phần và lặp ba seed trên cùng 10 video validation đã
quan sát: mắt+miệng 6–7/10, FFT 5/10, GRU 5–6/10; đối chứng toàn mặt phi tuyến không
dùng thứ tự đạt 6–7/10 nhưng có một seed chọn epoch 0. Không thay model web.
[Kết quả từng phần và 30 checkpoint đã kiểm chứng](docs/COMPONENT_DEVELOPMENT.md).

Đã chạy thử bốn nhánh trên cùng 10 video custom validation đã quan sát: toàn mặt
4/10, mắt/miệng 6/10, FFT-CNN 5/10, GRU 5/10 (chọn epoch 0), fusion 4/10.
Đây là điểm development chưa hiệu chỉnh xác suất; model web giữ nguyên.
[Kiến trúc, kết quả từng nhánh và giới hạn](docs/FOUR_BRANCH_CUSTOM_EXPERIMENT.md).

Đã chấm lại ZIP V3 (42 video mới + 100 ảnh): video có điểm 41/42, accuracy nhị phân
56,10% trên các video có điểm; ở ngưỡng giao diện chỉ cảnh báo đúng 7/21 bản ghép và
báo nhầm 12/21 bản nguồn. Kết quả development, không phải test độc lập.
[Báo cáo đầy đủ và giới hạn](docs/MOMO_V3_PRETRAINED_EVALUATION.md).

Xception pretrained đã được kiểm chứng qua API ảnh/video thực tế; CLI hiện hỗ trợ cả
`image` và `video`, cùng normalization/scoring mặc định với web. **42 tests đạt**,
điểm video CLI/API khớp trong smoke test. Mẫu ghép mới vẫn có trường hợp bỏ sót hoặc
chưa đủ căn cứ; đây không phải bằng chứng accuracy đã tăng.
[Hướng dẫn và kết quả tích hợp Xception](docs/XCEPTION_PRETRAINED_INTEGRATION.md).

Đã thử crop sát biên và fine-tune `conv4`/classifier cho hướng toàn mặt;
chưa đủ bằng chứng thay model web. [Kết quả partial-backbone](docs/SDFVD_FULL_FACE_TAIL.md).

Đối chứng cách crop sát biên, giữ nguyên checkpoint để đo riêng tác động:
[docs/CROP_BOUNDARY_EXPERIMENT.md](docs/CROP_BOUNDARY_EXPERIMENT.md).

Run huấn luyện thử fusion head trên SDFVD, đóng băng Xception và đối chứng cùng split
với full-face-only: [docs/SDFVD_FUSION_TRAINING.md](docs/SDFVD_FUSION_TRAINING.md).

Đã thêm tách vùng mắt/miệng và kiến trúc Xception nhiều vùng ở chế độ thử nghiệm.
Tài liệu dưới đây ghi bước chuẩn bị dữ liệu ban đầu; kết quả train mới được dẫn ở trên.
Dữ liệu, kiểm chứng hình học và giới hạn:
[docs/MULTI_REGION_EXPERIMENT.md](docs/MULTI_REGION_EXPERIMENT.md).

Baseline ngoài nguồn trên 106 video SDFVD, xuất chính crop dùng để suy luận và
báo đủ các trường hợp thiếu dữ liệu/chưa kết luận: [docs/SDFVD_BASELINE.md](docs/SDFVD_BASELINE.md).

Đã duyệt 253 crop bị gắn cờ, tạo bản MoMo đã duyệt gồm 674 crop; đối chiếu nhãn
với mirror và bổ sung SDFVD v1 gồm 106 video vào nguồn holdout ứng viên riêng.
Chi tiết kết quả, nhãn xác minh được tới đâu và điều kiện trước khi train tiếp:
[docs/DATA_REVIEW_AND_EXPANSION.md](docs/DATA_REVIEW_AND_EXPANSION.md).

## Kiểm kê và split bộ MoMo

Đã bổ sung script kiểm kê file, giải mã toàn video, đối chiếu hash với ZIP và tạo
manifest theo split nguồn FF++. Giữ nhóm video gốc/bản thao tác cùng split;
100 ảnh StyleGAN/REAL để riêng ngoài tập train video, nguồn chưa rõ vào quarantine.
Hướng dẫn, hợp đồng crop mở rộng và giới hạn đánh giá: [docs/MOMO_DATASET_SPLIT.md](docs/MOMO_DATASET_SPLIT.md).

Tạo crop RGB PNG 256×256 theo manifest, lề 20%, giữ split và truy vết timestamp:
[docs/MOMO_FACE_CROPS.md](docs/MOMO_FACE_CROPS.md). Khi train, đọc CSV đã lọc chất lượng;
thư mục PNG có thể chứa cả crop cần review.

Pipeline thử fine-tune lớp phân loại cuối của Xception, cân bằng loss theo video
và chọn checkpoint theo validation cấp video: [docs/XCEPTION_HEAD_TRAINING.md](docs/XCEPTION_HEAD_TRAINING.md).
Backbone đóng băng; không tự thay checkpoint trên web.

## Web local — phát hiện dấu hiệu ghép/thay mặt (T07)

React + FastAPI, chạy local tại **http://127.0.0.1:8000**. Nhận JPG/PNG ≤10 MiB,
MP4/MOV ≤50 MiB và ≤30 giây. Video được chuẩn hóa H.264, 24 fps, cạnh dài ≤720 px;
sau đó lấy mẫu 1 fps (tối đa 30 mẫu). Xception chấm từng crop, tổng hợp trung bình,
hiển thị coverage, timestamp và thumbnail khuôn mặt; bấm vào mẫu để xem lại video.
Đây là detector face manipulation, không xác minh danh tính/liveness hoặc phân loại filter.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
cd frontend
npm ci
npm run build
cd ..
# Cấu hình đường dẫn FFmpeg; ffprobe phải nằm cùng thư mục.
$env:DEEPSHIELD_FFMPEG = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Trên máy đã cấu hình, chạy `Open-DeepShield.cmd` hoặc `scripts/Start-DeepShield.ps1`.
FFmpeg có thể cài riêng và nằm trên PATH; không bắt buộc FaceFusion để chạy web.
Trọng số cần tải riêng theo hướng dẫn bên dưới. Thiếu/sai model trả lỗi, không tạo điểm giả.
Mặc định web dùng **CPU** của môi trường dự án; CUDA của FaceFusion là môi trường khác.

API upload: `POST /api/jobs?filename=clip.mp4` với raw file body, không phải multipart.
Nhận request_id → `GET /api/jobs/{id}` để lấy tiến độ/kết quả.
`GET /api/jobs/{id}/media` phục vụ bản MP4 xem lại; `DELETE /api/jobs/{id}` hủy/xóa.
Một worker, tối đa 4 tác vụ nhận đồng thời; hàng đợi đầy trả 429.
Input được xóa trước khi công bố hoàn tất. Preview/kết quả ở lại tối đa khoảng 10 phút
(reaper mỗi 15 giây), hoặc xóa thủ công. Không có tài khoản/lịch sử lưu lâu dài.
Chỉ bind localhost; chưa phải dịch vụ public có xác thực, TLS hoặc nhiều người dùng.

Video nhiều mặt → chưa đủ căn cứ, label/score null; không gộp điểm các người.
Một mặt mỗi frame vẫn chưa bảo đảm cùng người xuyên suốt; chưa có tracking danh tính.
Ngưỡng 0,30/0,70 chưa hiệu chỉnh; sampling/trung bình có thể bỏ sót đoạn giả ngắn.
Điểm không phải xác suất; thumbnail không phải Grad-CAM/bằng chứng vùng đã chỉnh sửa.
Giới hạn chất lượng và quyền checkpoint/dataset vẫn áp dụng.

Đánh giá 40 video qua cùng pipeline web:

```powershell
.\.venv\Scripts\python.exe scripts/check_video_samples.py --dataset data/raw --output outputs/t07-new-run
```

Chọn thư mục output mới. Báo mọi lỗi/thiếu dữ liệu/UNCERTAIN cùng metrics có điều kiện;
40 video là smoke/debug vì đã biết có ID train FF++ trùng nguồn pretrained.
Chi tiết triển khai và kiểm chứng: [docs/T07_HANDOFF.md](docs/T07_HANDOFF.md).

Thử nghiệm video: `DEEPSHIELD_VIDEO_FPS=2` lấy tối đa 60 mẫu trong 30 giây;
`DEEPSHIELD_VIDEO_AGGREGATION=mean_or_sustained_run` xét thêm chuỗi điểm cao.
Đặt các biến trước khi khởi động backend. Mặc định vẫn là `1` và `mean`.
Đối chứng 6 clip chưa cải thiện kết luận, thời gian CPU trung bình tăng từ 15,77 lên
30,14 giây. Chi tiết và cách chạy lại: [thử nghiệm lấy mẫu video](docs/VIDEO_POLICY_EXPERIMENT.md).

Pipeline phát hiện/cắt khuôn mặt và tiền xử lý **ảnh JPG/JPEG/PNG, video MP4** (T05),
kèm **Xception pretrained dự đoán ảnh thật/giả** (T06).
Phần dưới lưu hướng dẫn CLI T05/T06; web/T07 bổ sung ở trên.

## Dự đoán ảnh bằng Xception (T06)

Checkpoint: **DeepfakeBench v1.0.1 `xception_best.pth`**, đã huấn luyện trên FaceForensics++ c23,
không phải backbone chỉ pretrained ImageNet. Trọng số ~87,8 MB tải riêng, không đưa vào Git.
Nguồn model và mã kiến trúc có giấy phép **CC BY-NC 4.0**; cần quyền riêng nếu dùng thương mại.
Chi tiết nguồn, contract và giới hạn: [docs/T06_HANDOFF.md](docs/T06_HANDOFF.md).

Biến thể căn chỉnh 5 điểm hiện ở chế độ thử nghiệm; mặc định vẫn crop square.
Thử bằng `--alignment yunet_5pt` trên CLI ảnh hoặc `DEEPSHIELD_ALIGNMENT=yunet_5pt`
trước khi khởi động web. 59 test kỹ thuật đạt; phép so sánh 6 clip chưa chứng minh
cải thiện phát hiện. Xem [thử nghiệm alignment và nguồn phương pháp](docs/ALIGNMENT_EXPERIMENT.md).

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
