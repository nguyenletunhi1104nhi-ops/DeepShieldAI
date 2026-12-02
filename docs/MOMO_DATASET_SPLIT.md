# Kiểm kê và chia bộ MoMo V2

## Mục đích và phạm vi

Tạo manifest theo **video nguồn**, phục vụ phát triển detector ghép/thay mặt.
Không chia ngẫu nhiên các frame, không sửa nhãn gốc, không di chuyển hoặc tạo bản sao media.
File nguồn là `MoMo_Face_Dataset_V2.zip`; dữ liệu đã giải nén nằm ở `data/raw`.

## Kết quả thực chạy ngày 28/11/2026

| Nhóm | REAL | FAKE | Tổng |
|---|---:|---:|---:|
| Train | 15 | 12 | 27 |
| Validation | 2 | 3 | 5 |
| Test kỹ thuật, đã quan sát | 3 | 3 | 6 |
| Quarantine | 0 | 2 | 2 |
| Ảnh ngoài phạm vi train video | 50 | 50 | 100 |
| Tổng | 70 | 70 | 140 |

140/140 file đọc/giải mã được. Hash từng media khớp với ZIP và các hash đã khai báo;
không phát hiện file media ngoài manifest, trùng byte hoặc trùng pixel RGB đã giải mã.
Không có ID nguồn, nhóm quan hệ đã biết hay nội dung giống hệt nằm ở nhiều split hoạt động.
Có 26 nhóm nguồn trong train, 5 trong val và 6 trong test; không gọi các nhóm này là danh tính người.
Tám kiểm thử bảo vệ split đạt, gồm kiểm tra sửa đổi danh sách split tham chiếu.

Hai file quarantine là `video_fake_005.mp4` và `video_fake_017.mp4` thuộc DeepFakeDetection.
Sáu file vượt giới hạn web 30 giây: REAL 002, 008, 015, 020; FAKE 007, 017.
Đây là hạn chế upload, không phải lỗi giải mã hoặc lý do tự chuyển chúng sang split khác.

Train hiện có Deepfakes (5), FaceSwap (3), NeuralTextures (2), FaceShifter (2),
không có Face2Face. Validation chỉ có FaceSwap (2) và NeuralTextures (1).
Sự thiếu phương pháp này cần được xử lý khi bổ sung dữ liệu; không đổi split chỉ để làm đẹp số liệu.

Bản tổng hợp lưu trong repository: [momo-v2-inventory-summary.json](validation/momo-v2-inventory-summary.json).

100 ảnh (50 REAL, 50 FAKE StyleGAN) nằm ngoài tập train video giả mạo khuôn mặt.
Chúng được ghi vào `excluded.csv`, giữ `original_split=test` để không mất thông tin gốc.
Không coi ảnh StyleGAN là ảnh khuôn mặt đã ghép trên một video thật.

## Cách chia

Dùng [split chính thức của FaceForensics++](https://github.com/ondyari/FaceForensics/tree/e452f055b6eefee41289f9f4cf62718057688c5e/dataset/splits),
đã lưu bản pin và SHA-256 ở `configs/datasets/ffpp-official-splits`.
Bộ ID chính thức gồm 720 video nguồn train, 140 val, 140 test. Đây là quy mô
bộ nguồn, không phải số file có trong ZIP MoMo.

Với file REAL, ánh xạ ID video nguồn; với FAKE dạng `AAA_BBB`, kiểm tra cả hai ID.
Ghép nhóm cả hai chiều và quan hệ cặp trong danh sách chính thức, kể cả khi video gốc
chưa có trong ZIP. Không suy luận ai là nguồn/đích chỉ từ thứ tự tên file.
`group_id` là nhóm video liên quan, **không phải danh tính người đã xác minh**.

- Nếu hai ID thuộc split khác nhau hoặc thiếu thông tin nguồn: quarantine.
- SHA-256 file và hash RGB đã giải mã được kiểm tra để bắt bản sao giống hệt.
- Bản sao cùng nhãn được loại bớt; trùng nội dung khác nhãn hoặc khác split đưa vào quarantine.
- Lỗi giải mã hoặc sai hash làm cả nhóm liên quan vào quarantine.
- DeepFakeDetection dùng kiểu ID khác: hai file hiện có chưa đủ provenance để chia bằng quy tắc FF++ này.

Không bịa một tỷ lệ 70/15/15 mới: giữ split nguồn giúp hạn chế đưa video đã nằm trong
tập train của checkpoint sang một tập test tự đặt tên.

## Đầu ra

Các manifest nằm tại `data/manifests/momo-v2-v1/`:

| File | Nội dung |
|---|---|
| `inventory.csv`, `inventory.json` | Toàn bộ file, nhãn nguồn, hash, thông tin giải mã, nhóm và split |
| `train.csv` | Ứng viên train có nguồn thuộc official train |
| `val.csv` | Nhóm official val để kiểm tra kỹ thuật |
| `test.csv` | Nhóm official test; đã quan sát trong quá trình phát triển |
| `quarantine.csv` | File chưa đủ thông tin hoặc có xung đột |
| `excluded.csv` | Ảnh ngoài phạm vi hoặc bản sao bị loại |
| `summary.json` | Tổng hợp kiểm kê, nguồn split, giới hạn và kết quả kiểm tra rò rỉ |

Trường `path` tính từ thư mục dữ liệu `data/raw`, không tính từ thư mục manifest.
`original_split` giữ nguyên nhãn split trong metadata ZIP; `split` là kết quả audit mới.
Các file này chỉ là danh sách; chưa tạo crop, tensor hoặc train model.

## Hợp đồng crop để chuẩn bị train

Giữ chức năng: **cắt khuôn mặt và mở rộng vùng cắt để giữ vùng biên có thể chứa dấu hiệu giả mạo**.
Hiện dùng crop square với lề 20% mỗi phía, padding phản chiếu khi vượt biên ảnh,
resize 256×256 cho checkpoint Xception hiện tại, RGB và chuẩn hóa mean/std 0,5.
Đây là cấu hình hiện tại cần dùng nhất quán giữa bước chuẩn bị train và inference;
20% chưa được chứng minh là mức lề tối ưu.

Mọi frame, đoạn clip, crop, bản nén lại và augmentation của một video phải kế thừa
`split` và `group_id` của video đó. Chia video trước, rồi mới sinh crop.
Video hơn 30 giây không phải file hỏng: giữ nguyên nhóm, đánh dấu vượt giới hạn web.
Nếu tạo đoạn ≤30 giây về sau, các đoạn vẫn phải ở cùng split với video nguồn.

## Giới hạn sử dụng

Toàn bộ 40 video đã được dùng trong smoke/debug. Không gọi sáu video trong `test.csv`
là một đánh giá mù, độc lập; cũng không dùng kết quả trên chúng để công bố độ chính xác tổng quát.
Quy mô hiện tại nhỏ và không cân bằng phương pháp thao tác giữa các split.

Việc kiểm tra hiện bắt trùng file, trùng pixel giải mã và quan hệ ID đã biết.
Chưa kiểm tra gần trùng do nén/cắt lại hoặc cùng người xuất hiện ở nhiều video nguồn.
Ánh xạ nguồn dựa trên đường dẫn metadata cung cấp, chưa xác thực với tệp gốc FF++ được cấp quyền.

`rights_status=NOT_VERIFIED` trên tất cả bản ghi. Có bản mirror và tạo manifest không
có nghĩa là đã được cấp quyền train/demo; cần xác nhận điều kiện truy cập và sử dụng nguồn gốc.
Trang [mirror bitmind](https://huggingface.co/datasets/bitmind/FaceForensicsC23) không thay thế
việc xác minh quyền sử dụng dữ liệu gốc.

Ưu tiên bổ sung dữ liệu có quyền sử dụng, video nguồn và bản thao tác tương ứng,
cùng tập đánh giá mới chưa từng dùng chọn thuật toán. Giữ các split này làm bộ thử pipeline nhỏ.

## Tái lập

```powershell
$env:DEEPSHIELD_FFMPEG = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
.\.venv\Scripts\python.exe scripts/audit_momo_dataset.py --dataset data/raw --archive 'C:\Users\ADMIN\Downloads\MoMo_Face_Dataset_V2.zip' --output data/manifests/momo-v2-new-run
.\.venv\Scripts\python.exe -m pytest -q tests/test_dataset_split.py
```

Output phải là thư mục mới. `--archive` đối chiếu hash từng file với ZIP, không giải nén lại.
Audit giải mã toàn bộ luồng video, không chỉ xem vài frame; việc này không đánh giá
chất lượng phát hiện deepfake hoặc chất lượng khuôn mặt. Không cần tải model AI cho bước này.
