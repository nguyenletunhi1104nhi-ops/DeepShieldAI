# Nhánh phân biệt ảnh AI và ảnh thật — cập nhật 02/12/2026

## Trạng thái hiện tại

**Đã nhập đúng trọng số, chạy inference thật và kiểm chứng API.** File người dùng tải trong Downloads có kích thước **371.567.992 byte**, SHA-256 khớp nguồn công bố:

`ab0b8cad7462a047ff4e2888cb4f11b1abe568d73ce07a2649a3f1541f73675f`

Lần sao chép đầu bị đầy ổ đĩa. Đã xóa riêng bản sao dở do lần nhập đó tạo ra và dùng **hard link cùng ổ đĩa**, không nhân đôi 372 MB dữ liệu. File Downloads vẫn được giữ nguyên. Model nằm tại `backend/models/ai-image-siglip-v1/model.safetensors`; manifest đã được tạo sau kiểm tra hash. Loader chỉ đọc trọng số, không ghi vào file nguồn.

Các thông báo chưa tải được trọng số trong báo cáo cũ đã được thay thế bởi trạng thái này. Network CDN vẫn có thể timeout; lần nhập thành công này dùng file tải sẵn của người dùng.

## Kết quả thực chạy trên 100 ảnh hiện có

Nguồn: `data/raw/metadata_images.csv`, 50 REAL và 50 StyleGAN FAKE, đã được quan sát trước đây. Không train hoặc đổi ngưỡng trong đợt này. Nhãn theo metadata nguồn, chưa xác minh pháp chứng từng ảnh. Dữ liệu không phải tập test độc lập và chưa biết overlap với tập train model bên ngoài.

**Accuracy nhị phân ở ngưỡng 0,5: 54/100 = 54%.**

| Nhãn nguồn | Dự đoán PHOTO_LIKE | Dự đoán AI |
|---|---:|---:|
| 50 REAL | 29 | 21 |
| 50 StyleGAN FAKE | 25 | 25 |

Theo ngưỡng giao diện thử nghiệm 0,3/0,7:

| Nhãn nguồn | Nghiêng về ảnh thật | Chưa đủ căn cứ | Có dấu hiệu AI |
|---|---:|---:|---:|
| 50 REAL | 28 | 2 | 20 |
| 50 StyleGAN FAKE | 25 | 1 | 24 |

Benchmark mất khoảng **55,50 giây** trên CPU, batch 1 để hạn chế RAM. Xception cũ đạt 46/100 trên cùng bộ ảnh; mức 54/100 mới chưa đủ tốt và chưa chứng minh cải thiện tổng quát. Không lấy accuracy do tác giả công bố làm accuracy của dự án.

**Model vẫn có thể sai dù điểm rất cao:** ảnh mang nhãn `face_real_001.jpg` bị dự đoán AI với điểm khoảng **0,9965**. Điểm chưa được hiệu chỉnh thành xác suất, không dùng như bằng chứng nguồn gốc AI, ảnh chụp gốc hoặc danh tính người. Giao diện hiển thị rõ kết quả 54/100 và trạng thái thử nghiệm.

## Luồng ảnh mới

- Model: [Ateeqq/ai-vs-human-image-detector](https://huggingface.co/Ateeqq/ai-vs-human-image-detector), revision `60e82406916921b823616bee33397baab38af3f0`. Model card công bố Apache-2.0 và ghi nhận phản ánh overfitting; chưa xác minh phạm vi dữ liệu train bên dưới.
- Kiến trúc `SiglipForImageClassification`. Nhãn nguồn **ai=0, hum=1**, khác Xception **REAL=0, FAKE=1**; có kiểm thử cột xác suất riêng.
- Đọc toàn ảnh JPG/PNG, giữ kiểm tra MIME/byte/pixel, EXIF và alpha. Không yêu cầu tìm được khuôn mặt.
- Nạp Safetensors local với checksum và kiểm tra không có state key thiếu/thừa/sai shape. Không nạp mã Python từ repo hoặc gửi ảnh tới inference bên ngoài.
- Kết quả dùng `analysis_task=ai_image_generation`, `ai_score`, `photo_like_score`. Không dùng `fake_score` của nhánh ghép mặt để gán nhãn AI.
- Nhãn: `AI_GENERATED` → có dấu hiệu ảnh AI; `PHOTO_LIKE` → nghiêng về ảnh thật; `UNCERTAIN` → chưa đủ căn cứ. Đây là hướng dự đoán của model, không xác nhận nguồn máy ảnh hoặc người thật.
- Nhánh video mắt/miệng đã train giữ nguyên. Ảnh AI và ghép mặt là hai tác vụ khác nhau.

## Kiểm chứng API và phần mềm

Đã kiểm tra API thực tế với ảnh REAL đầu tiên, ảnh FAKE đầu tiên và PNG trắng không có mặt. Hai ảnh đầu cho điểm **khớp benchmark, sai khác 0**; PNG chỉ kiểm tra khả năng xử lý không có mặt, không dùng tính accuracy. Đã xác nhận model được tái sử dụng, trường `fake_score` vẫn null trên tác vụ ảnh AI và xóa job thành công.

Bộ hồi quy 41 kiểm thử đạt; sau khi thêm nhập hard link đã chạy thêm bộ 12 kiểm thử AI/import (có phần trùng). Frontend build thành công. Không kiểm tra giao diện trực tiếp bằng browser trong lần này; lần thử browser trước bị timeout.

## Chạy và quản lý model

Web mặc định `DEEPSHIELD_IMAGE_MODEL=auto`: khi artifact sẵn sàng sẽ dùng nhánh ảnh AI; nếu thiếu sẽ ghi rõ phân biệt AI chưa hỗ trợ và giữ tác vụ mặt tách biệt. `ai` yêu cầu model AI và không fallback; `pretrained` chỉ dành cho đối chiếu nhánh cũ.

Khởi động lại server cũ để nạp backend mới. File model không đưa vào Git; máy khác cần nhập đúng artifact. Các thư viện đã được pin trong `requirements.txt`.

Để kiểm tra lại manifest mà không tải lại:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/download_ai_image_model.py
```

Nhập file tải sẵn và tránh nhân đôi dữ liệu trên cùng volume:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/download_ai_image_model.py --local-file 'C:\Users\ADMIN\Downloads\model.safetensors' --hard-link
```

File nguồn được xác minh trước khi nhập. Đích đúng checksum được giữ lại; đích khác bị từ chối, không tự ghi đè. Hard link chỉ dùng khi hai đường dẫn cùng volume và được filesystem hỗ trợ.

Chạy benchmark vào thư mục mới:

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/evaluate_ai_image_model.py --output outputs/evaluation/ai-image-next --batch-size 1
```

## Artifact và giới hạn tiếp theo

- [JSON benchmark](validation/ai-image-initial-20261202.json).
- [Nhập trọng số và kiểm chứng API](validation/ai-image-activation-20261202.json).
- Điểm từng ảnh: `outputs/evaluation/ai-image-initial-20261202/`.
- API thực tế: `outputs/ai-image-api-20261202/`.
- Mã: `backend/app/services/ai_image_detector.py`, `scripts/download_ai_image_model.py`, `scripts/evaluate_ai_image_model.py`, `scripts/verify_ai_image_integration.py`.

Chưa có tập calibration hoặc test giữ kín mới. Chưa có cơ sở suy ra hiệu quả trên ảnh diffusion, screenshot, chỉnh sửa hay generator khác từ 100 ảnh StyleGAN/REAL này. Cần giữ giới hạn này khi demo và tiếp tục cải thiện thay vì ép mọi ảnh thành một kết luận chắc chắn.
