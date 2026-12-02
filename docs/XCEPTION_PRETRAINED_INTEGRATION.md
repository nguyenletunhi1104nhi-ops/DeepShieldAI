# Xception pretrained cho ảnh/video — kiểm chứng 30/11/2026

Web đã dùng YuNet + Xception pretrained thực tế. Bước này bổ sung lệnh CLI video, sửa xuất JSON tiếng Việt trên Windows và kiểm chứng đường đi API/CLI với checkpoint thật; không train lại hoặc thay trọng số đang dùng.

## Model và pipeline

- Checkpoint DeepfakeBench v1.0.1 `xception_best.pth`, Xception được huấn luyện cho phát hiện giả mạo trên FF++ c23; không dùng backbone ImageNet như một bộ phân loại thật/giả hoàn chỉnh.
- SHA-256: `dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47`, 87.763.531 byte. Kiểm tra kích thước, hash và load state dict strict; thiếu/sai trọng số trả lỗi, không khởi tạo ngẫu nhiên để chấm điểm.
- YuNet phát hiện mặt → crop vuông mở rộng biên → RGB 256×256, cubic, mean/std 0.5 → Xception eval/inference mode → softmax, REAL=0 và FAKE=1.
- Video được chuẩn hóa H264/24fps/cạnh dài ≤720px/CRF20 trước khi lấy mẫu. Mặc định 1fps, tối đa 30 mẫu; trung bình điểm các mẫu hợp lệ. CLI mới gọi chính các hàm normalization/scoring của web.
- Ảnh ≤10 MiB, MP4/MOV ≤50 MiB và ≤30 giây. Không có mặt/thiếu coverage/nhiều mặt trả thiếu dữ liệu, không tạo điểm thay thế.
- Điểm ≤0.3: REAL, giao diện “Chưa phát hiện dấu hiệu giả mạo”; ≥0.7: FAKE; khoảng giữa: UNCERTAIN. Ngưỡng nhị phân 0.5 chỉ là báo cáo bổ sung. Điểm chưa được hiệu chỉnh thành xác suất.

Nguồn tải trọng số được khai báo trong `backend/app/services/deepfake_detector.py`; downloader chạy riêng, không tải model trong request. Crop YuNet khác căn chỉnh dữ liệu train DeepfakeBench; cảnh báo này vẫn được trả trong kết quả. Không xác minh danh tính hay liveness.

## Chạy

Tại thư mục dự án, sau khi cài `requirements-dev.txt`:

```powershell
.\.venv\Scripts\python.exe -m backend.predict_cli download-model
$env:DEEPSHIELD_FFMPEG = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'

.\.venv\Scripts\python.exe -m backend.predict_cli image --input 'C:\media\photo.jpg' --output 'outputs\image-result.json'
.\.venv\Scripts\python.exe -m backend.predict_cli video --input 'C:\media\clip.mp4' --output 'outputs\video-result.json' --no-thumbnails
```

Có thể đặt FFmpeg trên PATH thay vì đường dẫn ví dụ. CLI giữ nguyên input, không ghi đè JSON đã có. Video chuẩn hóa tạm nằm trong thư mục con riêng tại `outputs/cli-runtime`, được dọn sau thành công hoặc lỗi; `--temp-dir` đổi nơi lưu tạm. JSON file là UTF-8, stdout dùng Unicode escapes để không lỗi trên console/pipe Windows CP1252. Exit code: 0 thành công, 2 thiếu dữ liệu, 1 lỗi.

Các lựa chọn thử nghiệm: `--sample-fps 2`, `--aggregation mean_or_sustained_run`, `--alignment yunet_5pt`. Không coi các lựa chọn đó là cải thiện đã được chứng minh. Mặc định vẫn square crop / 1fps / mean như web.

Web: chạy `Open-DeepShield.cmd`, hoặc `scripts/Start-DeepShield.ps1`, rồi mở `http://127.0.0.1:8000`. Frontend hiện có gọi `POST /api/jobs` và poll kết quả; không cần thay giao diện để dùng CLI mới.

## Kiểm chứng thực tế

42 pytest đạt: detector/checkpoint thực, video prediction, CLI và API queue/upload/error/delete. Có kiểm thử JSON tiếng Việt với stdout CP1252, đảm bảo video sai không load model hoặc sinh báo cáo giả, và ảnh nhiều mặt không chấm điểm một người thay cho cả ảnh.

`scripts/verify_pretrained_integration.py` dùng FastAPI TestClient + Engine/YuNet/Xception thật, không mock model. Kiểm tra engine được dùng lại, preview MP4 hợp lệ, input upload được xóa và DELETE làm job biến mất. CLI và API chấm cùng video có độ lệch điểm **0.0** trong lần chạy này. Đây là kiểm chứng tích hợp, không phải browser E2E mới hoặc đánh giá accuracy.

| Mẫu phát sinh từ cặp ghép 018 | Kết quả | Điểm FAKE | Nhận xét |
|---|---|---:|---|
| Ảnh một frame đã ghép | REAL | 0.084239 | Bỏ sót mẫu đã biết được ghép; không diễn giải thành ảnh thật. |
| Video đã ghép | UNCERTAIN | 0.650528 | Chưa đủ căn cứ ở ngưỡng giao diện; nhị phân 0.5 là FAKE. 15/16 mẫu có mặt, coverage 93.75%. |

API ảnh khoảng 1.51 giây, video khoảng 18.86 giây CPU trong lần kiểm tra; không phải benchmark tổng quát. Không dùng hai mẫu development này để khẳng định accuracy hay chỉnh threshold. Không có training hoặc cập nhật checkpoint từ dataset tự tạo.

Báo cáo nhỏ không chứa ảnh: [validation/xception-integration-20261130.json](validation/xception-integration-20261130.json). Raw results trong `outputs/xception-integration-20261130-v2/` bị Git ignore. Chạy lại bằng output mới:

```powershell
.\.venv\Scripts\python.exe scripts/verify_pretrained_integration.py --image 'C:\media\face.jpg' --video 'C:\media\clip.mp4' --output 'outputs\xception-integration-next'
```

Script yêu cầu ảnh/video có một khuôn mặt đủ rõ để kiểm tra đường thành công, đồng thời cần FFmpeg. Windows sandbox có thể cần quyền truy cập localhost cho TestClient. Quyền sử dụng checkpoint và dữ liệu vẫn cần tuân theo điều kiện nguồn; không tự đưa media cá nhân hoặc weights lên GitHub.
