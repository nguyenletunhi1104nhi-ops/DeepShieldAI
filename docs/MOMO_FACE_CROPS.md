# Crop khuôn mặt theo manifest MoMo

## Kết quả thực chạy ngày 28/11/2026

| Split | Video đầu vào | Video đạt bộ lọc | Crop REAL | Crop FAKE | Tổng crop đạt bộ lọc |
|---|---:|---:|---:|---:|---:|
| Train | 27 | 25 | 271 | 205 | 476 |
| Validation | 5 | 5 | 34 | 32 | 66 |
| Test kỹ thuật | 6 | 5 | 90 | 56 | 146 |
| Tổng | 38 | 35 | 395 | 293 | 688 |

Đã thử 729 mẫu tại 1 fps, lưu 688 PNG; 41 mẫu có nhiều mặt không được lưu crop.
Ba video có nhiều mặt trên toàn bộ mẫu đã lấy: `video_real_005.mp4`,
`video_real_011.mp4` (train) và `video_real_004.mp4` (test).
Chúng không đóng góp crop vào CSV đã lọc; trong lần chạy này `review.csv` chỉ có header.
Mọi mẫu và lý do loại vẫn có trong `frames.jsonl` và `summary.json`.

Không có lỗi xử lý. Thời gian tạo crop khoảng 104,3 giây trên máy hiện tại.
Đã kiểm tra cả 688 file: đúng RGB 256×256, hash khớp CSV, số file khớp manifest,
không có PNG giống hệt nằm ở các split khác nhau. Chưa kiểm tra gần trùng do nén/cắt khác nhau.
28 kiểm thử liên quan đến crop, split và preprocessing đạt. Đã xem bảng mẫu crop
để kiểm tra khung cắt; chưa duyệt tay toàn bộ 688 ảnh.

Báo cáo không chứa ảnh: [momo-face-crops-v1-summary.json](validation/momo-face-crops-v1-summary.json).

## Quy trình

Script `scripts/create_face_crops.py` chỉ đọc ba manifest train/val/test đã audit,
kiểm tra rò rỉ nhóm nguồn, rồi đối chiếu SHA-256 từng video trước khi xử lý.
100 ảnh ngoài phạm vi và hai video quarantine không được đưa vào bước này.

Mỗi video dùng pipeline chuẩn hóa H.264, CRF 20, 24 fps, cạnh dài tối đa 720 px,
với cùng thiết lập thread/scale của web. Video dài được chia các đoạn liên tiếp
không quá 30 giây; timestamp crop lưu thời gian tính từ đầu video nguồn.
Các đoạn của video dài dùng phép seek và mã hóa lại chính xác ở bước chuẩn hóa,
không thay đổi giới hạn upload 30 giây của web. Mỗi đoạn giữ nguyên split/group của nguồn.

Lấy mẫu **1 fps**, YuNet confidence ≥0,85, chỉ lưu mẫu có đúng một mặt hợp lệ ≥32 px.
Crop vuông quanh mặt, mở rộng lề **20% mỗi phía theo cạnh dài của bbox**,
padding phản chiếu nếu vượt biên, resize cubic về **256×256 RGB**.
Mục tiêu là giữ vùng biên quanh mặt có thể chứa dấu hiệu ghép/thay mặt.
Lề này chưa được xác nhận là tối ưu; crop hiện vẫn khác alignment của checkpoint pretrained.

Không chạy classifier, không sinh nhãn mới, không train và không tạo augmentation.
Nhãn crop kế thừa video; đây là nhãn yếu vì chưa có annotation cho đoạn nào thực sự bị thao tác.

## Đầu ra

Thư mục `data/processed/momo-face-crops-v1/`:

| File/thư mục | Nội dung |
|---|---|
| `train/<video_id>/*.png` | Crop từ nguồn train, bao gồm crop cần review nếu có |
| `val/<video_id>/*.png`, `test/<video_id>/*.png` | Tương tự cho các split còn lại |
| `crops.csv` | Tất cả crop đã lưu, đường dẫn, nhãn video, timestamp, bbox, padding, group, hash |
| `train.csv`, `val.csv`, `test.csv` | Chỉ crop từ video đạt kiểm tra chất lượng tự động |
| `review.csv` | Crop đã lưu nhưng video nguồn không đạt kiểm tra chất lượng |
| `frames.jsonl` | Mọi mẫu đã thử, kể cả thiếu mặt/nhiều mặt; liên kết tới crop nếu có |
| `summary.json` | Kết quả từng video, số lượng và lỗi |
| `config.json` | Toàn bộ cấu hình crop, hash model YuNet và hash manifest đầu vào |

**Dùng các CSV đã lọc, không glob trực tiếp thư mục PNG khi train.**
Nếu có bất kỳ mẫu nhiều mặt, lỗi xử lý/giải mã, hoặc tỷ lệ mẫu đúng một mặt dưới 50%,
toàn bộ crop của video nguồn được đánh dấu `quality_eligible=False`, không vào CSV đã lọc.
Crop ở `review.csv` chỉ phục vụ xem xét; không tự chọn mặt lớn nhất để đưa vào train.
Một vài mẫu thiếu mặt không làm loại video nếu vẫn đạt coverage và không có lỗi khác.
Đây là bộ lọc tự động, chưa thay thế duyệt crop bằng mắt.

PNG lưu RGB uint8, chưa áp dụng normalization vào file. Loader huấn luyện cần đọc RGB,
chia 255, chuẩn hóa `(x - 0.5) / 0.5`, rồi chuyển CHW float32 một lần.
Không coi các crop cùng video là mẫu độc lập khi chia split hay tính metrics cuối cùng.

Trường `crop_path` tính từ thư mục output, `source_path` tính từ thư mục `data/raw`.
`segment_frame_index` là chỉ số frame trong đoạn chuẩn hóa; `timestamp_seconds`
là thời gian gần đúng trên video nguồn sau lượng tử hóa về 24 fps.

## Chạy lại

```powershell
$env:DEEPSHIELD_FFMPEG = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
.\.venv\Scripts\python.exe scripts/create_face_crops.py --dataset data/raw --manifests data/manifests/momo-v2-v1 --output data/processed/momo-face-crops-new-run
```

Thư mục output phải mới. Dữ liệu gốc và manifest split không bị sửa.
Chỉ cần YuNet đã tải trong dự án, không nạp trọng số Xception để chấm các ảnh này.

## Giới hạn trước khi train

`quality_eligible=True` chỉ nói về điều kiện tự động nêu trên. Quyền sử dụng vẫn là
`NOT_VERIFIED`; các video đã dùng debug nên không tạo ra một tập test độc lập mới.
Chưa xác minh danh tính xuyên video, vị trí thao tác theo frame hoặc gần trùng nội dung.
Bộ dữ liệu nhỏ và thiếu một số phương pháp giả mạo ở từng split; giữ các giới hạn
này khi lập kế hoạch fine-tune và báo cáo chất lượng.
