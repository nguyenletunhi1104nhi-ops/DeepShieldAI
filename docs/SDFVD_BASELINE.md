# Baseline Xception trên SDFVD v1

## Kết quả thực chạy ngày 28/11/2026

Đã xử lý **106/106 video**, lưu **400 crop RGB 256×256** từ 410 mẫu dự kiến.
10 mẫu không có crop hợp lệ; cả 106 video vẫn đạt coverage cần thiết.
Không có video ERROR hoặc INSUFFICIENT_DATA trong lần chạy này.

| Nhãn tác giả | Chưa phát hiện / REAL | Cảnh báo / FAKE | Chưa đủ căn cứ / UNCERTAIN | Tổng |
|---|---:|---:|---:|---:|
| REAL | 33 | 0 | 20 | 53 |
| FAKE | 28 | 5 | 20 | 53 |
| Tổng | 61 | 5 | 40 | 106 |

Ở ngưỡng giao diện 0,30/0,70: cảnh báo được **5/53 FAKE (9,43%)**, bỏ sót rõ
28/53 FAKE (52,83%), chưa kết luận 20/53 FAKE. Trên REAL không có cảnh báo sai
ở ngưỡng 0,70, nhưng 20/53 cũng chưa kết luận. Không diễn giải 0 cảnh báo sai
thành độ tin cậy hoàn hảo khi tỷ lệ bỏ sót cao và còn nhiều trường hợp UNCERTAIN.
Tỷ lệ video có điểm 100%; tỷ lệ quyết định REAL/FAKE là 66/106 = **62,26%**.

Nếu ép binary tại 0,5: TN=47, FP=6, FN=35, TP=18; accuracy **61,32%** trên
106 video có điểm. FP=6 trong phép tính này khác với 0 cảnh báo FAKE ở bảng
giao diện vì sáu điểm đó nằm trong vùng UNCERTAIN theo ngưỡng 0,30/0,70.
Không thay ngưỡng để tối ưu sau khi xem kết quả.

Trong 28 video FAKE bị gán REAL, **không video nào có mẫu đã chấm đạt 0,70**.
Do đó các bỏ sót này không đơn thuần do lấy trung bình làm mất một mẫu điểm cao
ở chính các mốc đã kiểm tra. Điều này không loại trừ khả năng 1 fps bỏ qua đoạn giả ngắn.

Tổng vòng lặp 636,394 giây (khoảng 10 phút 36 giây); trung bình 6,001 giây/video,
gồm chuẩn hóa, crop, suy luận và ghi PNG. Suy luận trung bình 4,932 giây/video trên CPU.
Không bao gồm nạp model hoặc bước kiểm chứng hậu kỳ; không phải latency web được đo riêng.

**Kết luận:** checkpoint hiện chưa đủ nhạy với video giả mạo trong bộ SDFVD này.
Đây là kết quả theo nhãn công bố, không phải xác minh độc lập nội dung thật/giả.
Không train thêm hoặc thay checkpoint web dựa trên lần đánh giá này.

Đã xác minh mọi PNG/hash/kích thước/nhãn nguồn và tính lại metrics từ predictions.
Chấm lại 2 PNG bằng checkpoint gốc khớp điểm frame đã lưu, sai khác lớn nhất
`7,45e-09`. 23 kiểm thử liên quan đến runner, xử lý lỗi, suy luận video và API đạt.
Đã xem bảng ảnh ví dụ; có trường hợp padding phản chiếu tạo vùng đầu/tóc lặp ở biên.
Baseline giữ nguyên contract này, chưa loại các mẫu đó để điều chỉnh kết quả.

Báo cáo lưu trong repository, không có ảnh mặt:

- [Summary](validation/sdfvd-baseline-v1-summary.json)
- [Kết quả từng video](validation/sdfvd-baseline-v1-predictions.json)
- [Kiểm chứng artifact](validation/sdfvd-baseline-v1-verification.json)
- [Cấu hình đóng băng](validation/sdfvd-baseline-v1-config.json)

Các danh sách dễ mở bằng CSV nằm ở `data/processed/sdfvd-baseline-v1/analysis/`:
`all-video-results.csv` (106), `fake-missed-as-REAL.csv` (28),
`real-false-alarm-FAKE.csv` (0), `uncertain.csv` (40), `insufficient-data.csv` (0), `errors.csv` (0).
Bảng mẫu `baseline-examples.jpg` hiển thị crop đầu tiên và điểm **toàn video**,
không khẳng định score đó là của riêng crop minh họa.

## Phạm vi phép đo

Đánh giá toàn bộ 106 video trong manifest đã audit: 53 REAL và 53 FAKE theo nhãn
tác giả SDFVD, DOI `10.17632/bcmkfgct2s.1`. Không dùng tập này để train,
chọn epoch, thay checkpoint hoặc điều chỉnh ngưỡng trong lần chạy này.
Đây là baseline ngoài nguồn MoMo; chưa xác minh danh tính tách biệt hoặc việc
checkpoint chưa từng thấy dữ liệu liên quan. Không gọi kết quả là benchmark độc lập đã được chứng nhận.

## Cấu hình cố định

- Checkpoint pretrained: `deepfakebench-xception-ffpp-c23-v1.0.1`, SHA-256
  `dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47`.
- YuNet hiện có, confidence 0,85, mặt hợp lệ tối thiểu 32 px.
- Chuẩn hóa video H.264, CRF 20, 24 fps, cạnh dài tối đa 720 px, cùng FFmpeg/thread với web.
- Lấy mẫu 1 fps, tối đa 30 mẫu/video; crop square, lề 20% mỗi phía theo cạnh dài bbox,
  reflection padding, resize cubic về 256×256 RGB, mean/std 0,5.
- Tổng hợp trung bình các điểm frame hợp lệ; REAL ≤0,30, FAKE ≥0,70,
  ở giữa là UNCERTAIN. Ngưỡng binary phụ là 0,5.
- Nếu có mẫu nhiều mặt hoặc coverage dưới 50%, trả INSUFFICIENT_DATA và không gọi classifier.
  Lỗi xử lý không được gán nhãn hoặc điểm mặc định.

`predict_video` trên web và runner dùng chung `predict_preprocessed_video`.
Các mẫu được tiền xử lý một lần; chính tensor của crop được xuất PNG được đưa vào classifier.
Không dò khuôn mặt lại hoặc chấm thumbnail JPEG thay cho crop 256×256.
Kiểm thử đối chiếu xác nhận wrapper web và hàm dùng chung trả cùng kết quả,
bao gồm cả trường hợp nhiều mặt và thiếu coverage.

## Artifact đầu ra

Thư mục `data/processed/sdfvd-baseline-v1/`:

| File/thư mục | Nội dung |
|---|---|
| `config.json` | Thông số đóng băng, hash checkpoint/model YuNet/manifest đầu vào |
| `predictions.jsonl` | Tất cả video, nhãn nguồn, kết quả model, coverage, timestamps và thời gian |
| `frames.jsonl` | Mọi mẫu, bbox/padding, liên kết PNG và điểm nếu video đủ điều kiện |
| `crops/<video_id>/*.png` | Crop lossless RGB 256×256 từ mẫu đúng một mặt |
| `crops.csv` | Toàn bộ crop đã lưu, kể cả crop chẩn đoán từ video không đủ điều kiện |
| `scored-crops.csv` | Crop thuộc video đã được model chấm |
| `unscored-diagnostic-crops.csv` | Crop xem xét từ video không được chấm; không có điểm model |
| `summary.json` | Tổng hợp đủ 106 video, kết quả theo nhãn nguồn và thời gian |
| `verification.json` | Kiểm chứng artifact và tính lại số liệu từ predictions |

Nhãn crop là `source_label` kế thừa video công bố, không phải nhãn thao tác theo frame.
Giữ `training_allowed=False`. Việc đã đánh giá không tự đưa những ảnh này vào tập train.
Mốc thời gian tính trên bản chuẩn hóa, có thể lệch so với nguồn trong phạm vi lượng tử hóa FPS.

PNG chưa normalize; phép suy luận hiện dùng tensor trong bộ nhớ theo contract trên.
Khi đọc PNG để đối chiếu, chuẩn hóa một lần `(RGB/255 - 0.5)/0.5`, float32 CHW.
Nếu video không đủ điều kiện, có thể vẫn lưu crop từ các mẫu một mặt để chẩn đoán,
nhưng không được diễn giải chúng là các frame đã có dự đoán.

## Cách đọc metrics

Ưu tiên bảng quyết định theo nhãn nguồn, có cả UNCERTAIN/INSUFFICIENT_DATA/ERROR:

- Trên 53 FAKE: FAKE là phát hiện; REAL là bỏ sót rõ; UNCERTAIN là chưa kết luận.
- Trên 53 REAL: FAKE là cảnh báo sai; REAL là chưa phát hiện dấu hiệu; UNCERTAIN là chưa kết luận.
- Video không đủ dữ liệu hoặc lỗi nằm trong mẫu số 106, không bị bỏ khỏi báo cáo.
- `binary_accuracy_scored_only` dùng ngưỡng 0,5, **chỉ trên video có điểm**, bao gồm
  điểm trong vùng UNCERTAIN. Nó không phải accuracy trên toàn bộ đầu vào hoặc
  accuracy của riêng các quyết định chắc hơn theo ngưỡng 0,30/0,70.
- `scored_coverage` là số video có điểm/106; `confident_coverage_all_inputs` là
  số quyết định REAL hoặc FAKE/106. Từ "confident" ở đây là tên vùng ngưỡng, không phải xác suất đã hiệu chỉnh.

Thời gian từng video tách chuẩn hóa, tiền xử lý, suy luận, xuất PNG và tổng wall time.
Thời gian tổng có cả chi phí ghi crop, không tương đương latency giao diện web.
Nạp model nằm ngoài thời gian vòng lặp; CPU có thể chịu ảnh hưởng tác vụ nền,
bao gồm kiểm thử chạy trong giai đoạn đầu. Đây không phải benchmark hiệu năng có kiểm soát.

## Chạy lại

```powershell
$env:DEEPSHIELD_FFMPEG = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
.\.venv\Scripts\python.exe scripts/baseline_sdfvd.py --output data/processed/sdfvd-baseline-new-run
.\.venv\Scripts\python.exe scripts/verify_sdfvd_baseline.py --run data/processed/sdfvd-baseline-new-run
.\.venv\Scripts\python.exe scripts/analyze_sdfvd_baseline.py --run data/processed/sdfvd-baseline-new-run
```

Output phải là thư mục mới. Runner kiểm tra SHA từng video và xử lý hết manifest;
lỗi một video không dừng các video sau. Giữ nguyên manifest, model và ngưỡng để đối chứng.
Sau khi xem kết quả baseline, nếu dùng chúng để chọn cách cải tiến thì cần một
tập test cuối mới trước khi công bố chất lượng tổng quát.
