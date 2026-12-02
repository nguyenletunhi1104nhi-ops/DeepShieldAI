# Thử nghiệm toàn mặt + mắt + miệng

## Đã triển khai ngày 28/11/2026

Đã tạo **1.074 bộ ba đầu vào** từ crop đã có, giữ nhãn video, timestamp, nhóm và split:

| Nguồn | Toàn mặt | Vùng mắt | Vùng miệng | Bộ ba đạt kiểm tra hình học |
|---|---:|---:|---:|---:|
| MoMo đã duyệt | 674 | 674 | 674 | 674 |
| SDFVD baseline | 400 | 400 | 400 | 400 |

MoMo: train 462, validation 66, test 146 bộ. SDFVD giữ nguyên 400 bộ thuộc
`external_candidate_holdout`; không tự thêm vào train. Không tạo thêm video độc lập.
Các crop cùng video vẫn tương quan, nhãn kế thừa video chưa phải annotation từng vùng.

**Chưa train mô hình nhiều vùng, chưa tạo điểm riêng cho mắt/miệng và chưa chứng minh cải thiện phát hiện.**
Web tiếp tục dùng checkpoint/toàn mặt như baseline trước. Đây là dữ liệu và kiến trúc thử nghiệm
để chuẩn bị phép so sánh, không phải một detector nhiều vùng đã được huấn luyện.

## Tách vùng như thế nào?

`backend/app/services/face_regions.py` dùng đúng năm landmark YuNet lưu khi crop video:
hai mắt, mũi và hai khóe miệng. Tọa độ được chuyển từ khung hình chuẩn hóa sang ảnh
toàn mặt bằng bbox crop và công thức pixel-center của resize. Không chạy detector lại.

- Toàn mặt: giữ nguyên file PNG RGB 256×256 và hash gốc.
- Mắt: ROI chữ nhật bao hai mắt, kích thước xuất 128×64.
- Miệng: ROI chữ nhật quanh hai khóe miệng và vùng lân cận, kích thước xuất 128×96.
- ROI được mở theo khoảng cách hai mắt và giữ tỷ lệ đầu ra. Đây là cửa sổ vùng,
  không phải phân đoạn chính xác môi, mí mắt hoặc răng.
- Không đưa phần reflection padding của ảnh toàn mặt vào ROI mắt/miệng; có biên
  đệm theo support của resize cubic. Ảnh toàn mặt vẫn giữ contract padding hiện có.

Landmark thiếu, không hữu hạn, đảo thứ tự, ngoài pixel nguồn, hình học mắt/mũi/miệng
không nhất quán hoặc roll >45° được ghi lỗi, không tự bịa tọa độ.
ROI cần giữ ≥80% diện tích yêu cầu và cạnh ngắn quy đổi về pixel nguồn ≥8 px.
Nếu không đạt, trạng thái INCOMPLETE/INVALID_LANDMARKS được giữ; không điền ảnh đen
hoặc ảnh toàn mặt giả làm vùng mắt/miệng.

Các ngưỡng trên là kiểm tra hình học/độ phân giải ban đầu, chưa được hiệu chỉnh bằng
chất lượng phát hiện. Tất cả đầu vào hiện có đạt ngưỡng, nhưng nhiều ROI vẫn mờ do
video nguồn ít chi tiết. Resize không tạo thêm thông tin thật.

## Artifact

Thư mục:

- `data/processed/multi-region-momo-v1`
- `data/processed/multi-region-sdfvd-v1`

Trong mỗi thư mục có `full/`, `eyes/`, `mouth/`, `metadata/`, `regions.csv`,
`ready.csv`, `needs-review.csv`, CSV theo split, `config.json`, `summary.json`,
`verification.json` và `preview.jpg`.

`full_path`, `eyes_path`, `mouth_path` tính từ thư mục bộ ba, cùng các SHA-256 tương ứng.
`crop_path` trỏ tới ảnh toàn mặt giữ nguyên; `original_crop_path` tham chiếu manifest cha.
Metadata riêng ghi ROI yêu cầu/đã dùng, landmark đã chuyển hệ tọa độ, phần diện tích giữ lại,
độ phân giải gốc ước tính, góc roll và `model_scores=null`.
Điểm baseline cũ nếu có được đổi tên `baseline_full_face_frame_score` để không nhầm thành điểm vùng.

`backend/multi_region_data.py` cung cấp `RegionDataset`: kiểm tra hash/kích thước RGB,
chuẩn hóa một lần `(x/255 - 0.5)/0.5`, xuất float32 CHW cho cả ba nhánh.
Truy cập holdout cần tham số rõ ràng `allow_holdout=True`; điều này chỉ cho phép đọc,
không biến tập holdout thành tập train.

## Kiến trúc thử nghiệm

`backend/app/models/multi_region.py` cung cấp `MultiRegionXception`:

1. Dùng chung một backbone Xception cho toàn mặt, mắt và miệng.
2. ReLU + global average pooling cho mỗi đầu vào → ba vector 2.048 chiều.
3. Ghép thành vector 6.144 chiều → linear head hai lớp.
4. Có chế độ đóng băng backbone; BatchNorm vẫn eval khi train head.

Khởi tạo head bằng trọng số cũ ở phần toàn mặt, phần mắt/miệng bằng 0. Vì vậy trước
khi học, model trả về kết quả toàn mặt như cũ; nó **chưa sử dụng hai vùng mới để quyết định**.
Không dùng pretrained Xception để tự chấm riêng vùng mắt/miệng rồi coi đó là xác suất giả mạo.
Không có heatmap giải thích hoặc phân tích chuyển động trong mô hình này.

Đã chạy forward với checkpoint thật trên một bộ ba MoMo: score khởi tạo trùng baseline,
sai khác 0. Đây là kiểm tra khởi tạo/luồng dữ liệu, không phải ablation về độ chính xác.
Kiểm thử cũng xác nhận fusion head có gradient, backbone đóng băng không có gradient,
BatchNorm giữ eval và thiếu/sai kích thước vùng bị từ chối.

## Tái lập

```powershell
.\.venv\Scripts\python.exe scripts/prepare_face_regions.py --source data/processed/momo-face-crops-reviewed-v2 --output data/processed/multi-region-momo-new-run
.\.venv\Scripts\python.exe scripts/prepare_face_regions.py --source data/processed/sdfvd-baseline-v1 --output data/processed/multi-region-sdfvd-new-run
.\.venv\Scripts\python.exe scripts/verify_face_regions.py --source data/processed/momo-face-crops-reviewed-v2 --regions data/processed/multi-region-momo-new-run --check-model
.\.venv\Scripts\python.exe scripts/verify_face_regions.py --source data/processed/sdfvd-baseline-v1 --regions data/processed/multi-region-sdfvd-new-run
.\.venv\Scripts\python.exe -m pytest -q tests/test_face_regions.py
```

Output phải mới. 11 kiểm thử đạt. Đã kiểm tra toàn bộ 1.074 bộ ba về hash, kích thước,
nhãn, split, nhóm nguồn và ranh giới pixel thật; đã xem bảng ảnh mẫu để kiểm tra ROI.
Không thay dữ liệu/crop/baseline cũ.

Báo cáo không chứa ảnh:

- [MoMo summary](validation/multi-region-momo-v1-summary.json)
- [MoMo verification](validation/multi-region-momo-v1-verification.json)
- [SDFVD summary](validation/multi-region-sdfvd-v1-summary.json)
- [SDFVD verification](validation/multi-region-sdfvd-v1-verification.json)

## Trước khi học và so sánh

Cần tập train có quyền sử dụng rõ ràng và chia theo video/lineage. Quyền FF++ hiện
chưa được cấp; dữ liệu MoMo vẫn mang giới hạn đó. SDFVD đã dùng cho đánh giá baseline,
không tự chuyển nó sang train để cải thiện số liệu đã xem.
Khi có dữ liệu phù hợp, so sánh toàn mặt với toàn mặt+mắt+miệng trên cùng tập và
quy trình huấn luyện, báo cả bỏ sót/cảnh báo sai/thiếu vùng và thời gian. Nếu dùng kết quả
SDFVD để chọn cấu hình phát triển, cần một tập test cuối mới.
