# Huấn luyện thử lớp phân loại Xception

## Kết quả thực chạy ngày 28/11/2026

**Chưa tìm được checkpoint tốt hơn.** Early stopping sau 5 epoch, chọn lại epoch 0.

| Mốc | Weighted train crop loss | Validation video log loss | Binary đúng / 5 video validation |
|---|---:|---:|---:|
| Pretrained / epoch 0 | — | 0,128650 | 5/5 |
| Epoch 1 | 0,472667 | 0,129073 | 5/5 |
| Epoch 5 | 0,470746 | 0,130789 | 5/5 |

Loss train giảm nhẹ trong khi log loss validation tăng. Binary accuracy không đổi,
nhưng đó chỉ là 5 video đã quan sát, không phải chất lượng tổng quát hoặc kết quả test.
Không đổi ngưỡng, không đổi split và không chọn một epoch kém hơn chỉ vì đã train.

Trích đặc trưng mất 568,8 giây; toàn bộ run khoảng 571,6 giây trên CPU.
Artifact `experimental_best.pth` được tạo và nạp lại strict; **mọi tensor của artifact
được chọn giống pretrained**, bao gồm head, vì best epoch là 0. SHA/file container
có thể khác do cách serialize; điều đó không có nghĩa là trọng số đã cải thiện.
Forward đầy đủ trên hai crop validation khớp phép tính dùng feature cache, sai khác 0.
Cache chỉ có train/val. Web không đổi checkpoint.

18 kiểm thử liên quan đến pipeline train/crop/split đạt. Báo cáo đã lưu:

- [Thông số run](validation/xception-head-v1-run.json)
- [Lịch sử học và kết quả theo video](validation/xception-head-v1-report.json)
- [Xác minh checkpoint và dữ liệu](validation/xception-head-v1-verification.json)
- [Kiểm tra chất lượng crop](validation/momo-crop-review-v2-summary.json)

Việc tiếp theo nên ưu tiên là duyệt crop/nhãn bị gắn cờ và bổ sung dữ liệu có nguồn,
quyền sử dụng, nhóm gốc/bản thao tác rõ ràng, cùng tập validation/test mới.
Chưa mở toàn bộ backbone hoặc tăng epoch chỉ để cố cải thiện trên 5 video này.

## Mục đích

Chạy quy trình học thực tế từ crop đã chia theo nguồn video, kiểm tra nạp dữ liệu,
trọng số loss, chọn checkpoint và nạp lại checkpoint. Đây là **fine-tune lớp linear cuối**,
backbone Xception đóng băng và BatchNorm ở chế độ eval, không phải fine-tune toàn mạng.

Input: `data/processed/momo-face-crops-v1`. Dùng 476 crop train từ 25 video và
66 crop validation từ 5 video. Chỉ đọc metadata test để kiểm tra chia nhóm;
146 crop test không dùng trích đặc trưng, tối ưu, chọn epoch hay chỉnh ngưỡng.
Toàn bộ bộ MoMo vẫn là dữ liệu đã quan sát trong phát triển, không phải tập test mù mới.

## Duyệt chất lượng

`scripts/review_face_crops.py` kiểm tra hash, RGB, kích thước, Laplacian variance,
độ tương phản và tỷ lệ padding. Báo cáo `outputs/crop-review-v2/review.csv` có
688 bản ghi; 253 crop có cờ ưu tiên review: 235 sắc nét thấp theo ngưỡng heuristic,
18 có padding phản chiếu trên 5% diện tích crop.

Không tự loại hoặc đổi nhãn bằng các ngưỡng này: video nén có thể tự nhiên kém sắc nét,
và padding là một phần pipeline đã chọn. Đã xem 5 bảng ảnh, gồm ba mốc của mỗi
video trong 35 video; ở `video_real_012.mp4` thấy phần phản chiếu ngoài biên cần lưu ý.
Chưa duyệt tay toàn bộ crop hoặc xác minh nhãn giả mạo theo frame.
Lần train này giữ dữ liệu đã lọc tự động để kiểm tra pipeline, không tuyên bố dữ liệu đã sạch.

Phân bố cờ review lệch theo lớp/split: train REAL 112/271, FAKE 39/205;
validation REAL 4/34, FAKE 16/32; test REAL 77/90, FAKE 5/56.
Đây là dấu hiệu cần kiểm tra nguy cơ mô hình học chất lượng nén/nguồn ảnh thay vì
dấu hiệu giả mạo. Không xóa tất cả crop có cờ để làm số liệu đẹp hơn.

## Cách học

1. Kiểm tra split/group/source ID/hash crop không giao nhau giữa train/val/test.
2. Kiểm tra SHA-256 crop, RGB 256×256; chuyển float32 CHW, chuẩn hóa `(x/255 - 0.5)/0.5`.
3. Nạp checkpoint pretrained đã xác minh checksum của dự án.
4. Trích đặc trưng 2048 chiều sau ReLU + global average pooling, giống classifier gốc.
   Backbone không có gradient; đặc trưng train/val được cache để tránh chạy lại mỗi epoch.
5. Khởi tạo linear head bằng trọng số pretrained hiện tại, cập nhật bằng AdamW,
   lr `1e-4`, weight decay `1e-4`, tối đa 20 epoch, patience 5, seed 42.
6. Loss cân bằng hai lớp và các video trong từng lớp: trọng số crop tỉ lệ nghịch
   số crop của video và số video trong lớp. Video dài không tự chi phối loss vì có nhiều frame.
7. Tổng hợp score bằng trung bình crop theo video, chọn epoch có **video validation log loss**
   nhỏ nhất. Có cả baseline epoch 0; nếu không tốt hơn thì giữ baseline.
   Ngưỡng báo cáo cố định REAL ≤0,3, FAKE ≥0,7; ngưỡng binary 0,5.

Không augmentation trong thử nghiệm này vì đang cache đặc trưng backbone đóng băng.
Metrics cuối cùng tính theo video; số crop không phải số mẫu độc lập.
Validation chỉ 5 video, việc chọn epoch có thể overfit; không dùng số này làm độ chính xác triển khai.

## Chạy lại

```powershell
.\.venv\Scripts\python.exe scripts/review_face_crops.py --output outputs/crop-review-new-run
.\.venv\Scripts\python.exe scripts/train_xception_head.py --crops data/processed/momo-face-crops-v1 --output outputs/training/xception-head-new-run --epochs 20 --batch-size 2
.\.venv\Scripts\python.exe scripts/verify_xception_training.py --run outputs/training/xception-head-new-run
.\.venv\Scripts\python.exe -m pytest -q tests/test_training_pipeline.py tests/test_face_crop_export.py tests/test_dataset_split.py
```

Output phải mới. CPU là mặc định và phù hợp với môi trường torch hiện có;
`--device cuda` chỉ dùng khi PyTorch của môi trường dự án thực sự hỗ trợ CUDA.
Script báo lỗi nếu yêu cầu CUDA nhưng không có; không tự cài hoặc chuyển môi trường.

Đầu ra `outputs/training/xception-head-v1/`:

- `run.json`: seed, thông số, mode, hash dữ liệu/checkpoint nguồn và giới hạn.
- `features.pt`: tensor đặc trưng train/val và hash nguồn liên kết; không có đặc trưng test.
- `experimental_best.pth`: state dict full Xception với head đã chọn; format `backbone.*`.
- `report.json`: baseline và checkpoint chọn trên validation, lịch sử epoch, metrics theo video,
  SHA-256 checkpoint mới và kết quả nạp lại strict.
- `verification.json` (sau lệnh verify): backbone không đổi, hash dữ liệu khớp, cache không có test,
  so sánh score từ feature cache với forward đầy đủ trên hai crop validation.

Trọng số thử nghiệm nằm ngoài Git. Web hiện xác minh SHA của checkpoint pretrained cũ;
không tự nạp checkpoint mới chỉ vì file có tên Xception. Thay model production cần
đánh giá riêng và cập nhật contract/version có kiểm soát.

## Giới hạn

Chưa xác nhận quyền sử dụng dữ liệu, chưa hoàn tất duyệt nhãn, chưa có test độc lập.
Những điều này vẫn giữ nguyên sau khi train thành công. Không suy luận danh tính hoặc
người sống từ điểm mô hình; không tự cập nhật checkpoint web dựa trên 5 video validation.
