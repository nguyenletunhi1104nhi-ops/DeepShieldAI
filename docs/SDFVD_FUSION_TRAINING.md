# Train lớp kết hợp toàn mặt + mắt + miệng trên SDFVD

## Kết quả thực chạy ngày 28/11/2026

Đã trích đủ **400 vector ba vùng**, train lớp kết hợp trên 317 mẫu và chọn checkpoint
bằng 83 mẫu validation (22 video / 11 cặp). **Chưa chứng minh phương án nhiều vùng tốt hơn**.

| Mô hình trên cùng 22 video validation | Video log loss | Binary đúng tại 0,5 |
|---|---:|---:|
| Pretrained chỉ toàn mặt, trước train | 0,749140 | 13/22 (59,09%) |
| Học lại head chỉ toàn mặt | 0,663167 | 11/22 (50,00%) |
| Học head toàn mặt + mắt + miệng | 0,694043 | 10/22 (45,45%) |

Fusion chọn **epoch 10**, dừng sau epoch 20 vì patience 10. Đối chứng toàn mặt
chọn epoch 23, dừng sau epoch 33. Chọn theo video log loss đã chốt trước run,
không đổi sang epoch/ngưỡng làm accuracy đẹp hơn. Log loss thấp hơn baseline
không đồng nghĩa accuracy tại ngưỡng 0,5 tăng.

Theo ngưỡng giao diện 0,30/0,70, fusion trên validation:

| Nhãn nguồn | Chưa phát hiện / REAL | Cảnh báo / FAKE | UNCERTAIN |
|---|---:|---:|---:|
| REAL (11 video) | 4 | 1 | 6 |
| FAKE (11 video) | 1 | 3 | 7 |

Đã xác minh toàn bộ tensor backbone giữ nguyên, head mắt/miệng có trọng số khác 0,
checkpoint nạp strict thành công, metrics train/val tái tính khớp báo cáo.
Forward đầy đủ ba nhánh trên một mẫu validation khớp score từ cache, sai khác 0.
So sánh head khởi tạo với baseline cũ trên toàn bộ cache lệch lớn nhất `1,67e-06`,
trong dung sai kiểm chứng. 23 kiểm thử liên quan đạt.

Artifact thành công nằm tại **`outputs/training/sdfvd-fusion-v3`**,
checkpoint **`multiregion_best.pth`** (87.802.496 byte), SHA-256:
`95ed1bdc1ab0f7c684fcc651324d8d86c1aadd4159365e62467d0f97bbb1145b`.
Đây là checkpoint phát triển, không tự đưa vào web.

Run sử dụng lại các batch cache từ những lần trích trước và tiếp tục bằng bố trí
bộ nhớ channels-last trên CPU. Trọng số, dữ liệu, kích thước, normalize và thông số
học không đổi; cache cũ được kiểm tra hash và score. Có gián đoạn kết nối trong
quá trình chạy, nên wall time ghi nhận không dùng làm benchmark train lạnh.
Chi tiết thời gian/tái dùng cache lưu trong `execution-notes.json`.

Báo cáo đã lưu, không chứa ảnh/đặc trưng:

- [Thông số run](validation/sdfvd-fusion-v3-run.json)
- [Lịch sử học và metrics từng video](validation/sdfvd-fusion-v3-report.json)
- [Đối chứng trên cùng validation](validation/sdfvd-fusion-v3-comparison.json)
- [Kiểm chứng checkpoint](validation/sdfvd-fusion-v3-verification.json)

Kết quả chỉ trên dữ liệu phát triển đã được quan sát; chưa có đánh giá test cuối độc lập.
Không thay checkpoint web. Cần dữ liệu/nhãn và phép đánh giá phù hợp hơn trước khi
kết luận tách vùng giúp phát hiện giả mạo.

## Phạm vi và dữ liệu

Run này dùng **SDFVD v1**, theo chỉ định của người dùng sau khi chốt nguồn và split.
Không dùng MoMo/FF++ để huấn luyện. Giữ metadata và cơ sở giấy phép công bố tại
[quyết định nguồn](SDFVD_TRAINING_DECISION.md).

| Nhóm phát triển | Video | Cặp/cảnh | Bộ crop ba vùng |
|---|---:|---:|---:|
| Train | 84 | 42 | 317 |
| Validation | 22 | 11 | 83 |

Các cặp video gốc/bản ghép, crop trùng chính xác và cảnh gần trùng đã kiểm tra được giữ
cùng split. Seed 42. Chưa xác minh danh tính/donor tách biệt giữa các cặp.
SDFVD đã được xem baseline và nay là dữ liệu phát triển; **không có tập test cuối độc lập**.

## Quy trình đã thiết lập

1. Giữ nguyên các PNG/ROI đã kiểm tra, SHA-256 và nhãn công bố theo video.
2. Nạp checkpoint Xception pretrained đã xác minh, đóng băng toàn bộ backbone;
   BatchNorm ở eval, không cập nhật thống kê trên train hoặc validation.
3. Trích ReLU + global-average-pooling 2.048 chiều cho mỗi vùng:
   full 256×256, mắt 128×64, miệng 128×96, RGB chuẩn hóa `(x/255-.5)/.5`.
4. Cache vector 6.144 chiều theo thứ tự full → mắt → miệng. Mỗi lô lưu riêng,
   có contract/hash nguồn, giúp dùng lại khi bị gián đoạn. Cache được tạo bằng
   backbone cố định, không fit thống kê hay dùng nhãn validation để tạo đặc trưng.
5. Kiểm tra score của head khởi tạo trên cache khớp score baseline từng frame đã lưu.
6. Học linear fusion head 6.144→2. Khởi tạo phần full bằng head pretrained,
   phần mắt/miệng bằng 0. Chỉ fusion head có gradient.
7. Huấn luyện đối chứng linear head 2.048→2 chỉ dùng full trên cùng cache/split,
   cùng loss, learning rate và số epoch tối đa, để so sánh công bằng hơn.

Thông số cố định trước khi xem kết quả run: seed 42, CPU / torch threads 4,
batch extraction 2, AdamW lr 0,001, weight decay 0,0001, tối đa 50 epoch,
patience 10. Loss cân bằng hai lớp và cân bằng video trong mỗi lớp;
video nhiều crop không tự chi phối loss.

Chọn checkpoint theo **log loss validation cấp video**: trung bình score frame
trước, rồi tính log loss mỗi video và lấy trung bình. Có epoch 0 làm mốc đối chứng;
nếu không tốt hơn thì giữ mốc đó. Ngưỡng báo cáo không đổi: REAL ≤0,30,
FAKE ≥0,70, giữa hai ngưỡng là UNCERTAIN; binary phụ tại 0,5.

Đây là fine-tune lớp kết hợp trên backbone cố định, **không phải fine-tune toàn mạng**.
Không có augmentation động vì dùng feature cache. Các nhãn vùng là nhãn video kế thừa,
chưa có ground truth phần mắt/miệng thực sự bị chỉnh sửa.

## Artifact và tái lập

```powershell
.\.venv\Scripts\python.exe scripts/train_sdfvd_fusion.py --cache outputs/feature-cache/sdfvd-three-regions-v1 --output outputs/training/sdfvd-fusion-new-run --channels-last
.\.venv\Scripts\python.exe scripts/verify_sdfvd_fusion.py --run outputs/training/sdfvd-fusion-new-run --cache outputs/feature-cache/sdfvd-three-regions-v1
```

Output run phải mới. Cache chỉ tái sử dụng khi model, source manifest, region config,
torch version và batch size khớp contract; mỗi PNG vẫn được đối chiếu hash khi đọc cache.

Run thành công: `outputs/training/sdfvd-fusion-v3`:

- `run.json`: thông số, hash manifest và các giới hạn của phép đo.
- `progress.json`: tiến độ trích đặc trưng, sau đó trạng thái hoàn tất.
- `report.json`: lịch sử và metrics theo video của fusion/full-only, trước và sau chọn epoch.
- `multiregion_best.pth`: full state dict của MultiRegionXception, có `backbone.*` và `fusion.*`.
- `full_only_comparator_head.pth`: head đối chứng; backbone tương ứng là checkpoint pretrained đã ghi.
- `verification.json`: backbone không đổi, checkpoint nạp strict, metrics tái tính và forward thật so với cache.

Cache nằm tại `outputs/feature-cache/sdfvd-three-regions-v1`; các tensor và trọng số
không đưa vào Git. Không tự đưa checkpoint mới vào web.

## Giới hạn sử dụng kết quả

Validation chỉ có 22 video từ 11 cặp/cảnh và đã được quan sát trong phát triển.
Điểm tốt hơn trên tập này chưa chứng minh tổng quát hóa sang nguồn hoặc công cụ ghép mặt khác.
Mô hình kết hợp cho điểm toàn mẫu; không được diễn giải thành xác suất riêng từng bộ phận.
Cần tập test cuối mới trước khi công bố chất lượng hoặc quyết định triển khai.
