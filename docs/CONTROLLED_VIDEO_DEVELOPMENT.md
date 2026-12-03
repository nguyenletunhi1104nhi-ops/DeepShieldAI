# Đối chứng nén, resize và nhánh phân loại — 03/12/2026

Mục tiêu: đo độ nhạy với chất lượng video và so sánh toàn mặt với mắt + miệng
trên cùng đầu vào. Đây là thí nghiệm phát triển trên dữ liệu đã quan sát, không
phải accuracy trên test độc lập và không tự thay model của web.

## Kết quả đã chạy

Đã hoàn tất 28 video: 72 frame train và 40 frame validation, mỗi frame có ba
điều kiện. Đã train và nạp lại strict 12 checkpoint (2 nhánh × 2 chế độ × 3 seed).
Các hàng dưới là ensemble cố định cả ba seed; hàng model hiện tại dùng ba head
đã triển khai, chỉ thay sampling sang cùng 4 frame để làm đối chứng.

| Cấu hình | Gốc: đúng /10 | Nén thêm CRF32: đúng /10 | Hạ độ phân giải + CRF20: đúng /10 | UNCERTAIN ở gốc /10 |
|---|---:|---:|---:|---:|
| Model hiện tại, lấy cùng 4 frame | 7 | 5 | 5 | 7 |
| Toàn mặt, train gốc | 6 | 6 | 6 | 6 |
| Toàn mặt, train có biến đổi | 8 | 6 | 7 | 9 |
| Mắt + miệng, train gốc | 7 | 5 | 5 | 8 |
| Mắt + miệng, train có biến đổi | 7 | 5 | 5 | 7 |

Đúng/sai trong bảng dùng ngưỡng nhị phân 0,50, không có nghĩa hệ thống đã cảnh
báo FAKE hoặc kết luận REAL. Không gọi 8/10 là accuracy tổng quát hay mức tăng
accuracy của web. Một video tương ứng 10 điểm phần trăm; validation đã quan sát
nhiều lần và chỉ có 5 cặp.

Model hiện tại: nén thêm làm đổi quyết định nhị phân của 2/10 video và đổi
nhãn hiển thị của 3/10; điểm thay đổi tuyệt đối trung bình 0,1274. Hạ độ phân
giải + encode cũng đổi 2 quyết định nhị phân và 3 nhãn; thay đổi trung bình
0,1165. Đây là bằng chứng nhạy với xử lý đầu vào, chưa chứng minh chỉ học dấu
vết công cụ hoặc xác định vùng giả mạo thật.

Toàn mặt có biến đổi khi train: AUC gốc 0,80; CRF32 0,88; hạ độ phân giải +
CRF20 0,76. Ở ngưỡng cảnh báo 0,70, điều kiện gốc phát hiện **0/5 FAKE**, báo
nhầm **0/5 REAL**, và có **9/10 UNCERTAIN**. Sau nén/hạ độ phân giải mỗi điều
kiện phát hiện 1/5 FAKE, báo nhầm 0/5 REAL. Chưa đáp ứng mục tiêu cảnh báo dù
accuracy nhị phân ở gốc cao hơn trong pilot.

Ba trong 12 lượt chọn epoch 0 (toàn mặt clean seed42; toàn mặt có biến đổi
seed42/43). Nhánh regional có biến đổi không tăng accuracy và còn báo nhầm
1/5 REAL sau mỗi biến đổi, so với 0/5 của regional train gốc trong pilot.
Không dùng các kết quả này để tự đổi ngưỡng hoặc cập nhật model web.

Đối chứng chỉ dùng metadata đạt 5/10, AUC 0,60, tất cả UNCERTAIN. Chưa có bằng
chứng shortcut đơn giản từ các metadata đã kiểm tra, nhưng kết quả này không
loại trừ dấu vết encode trong pixel, lịch sử chỉnh sửa hoặc domain shift.

Nguồn chi tiết: [báo cáo JSON](validation/controlled-video-pilot-20261203.json).
Kiểm thử kỹ thuật: **223 backend tests đạt**, gồm 4 test mới cho metric,
geometry, aggregation và thống kê độ nhạy; đây không phải 223 mẫu đánh giá accuracy.

## Quyết định và bước tiếp theo

Giữ model web hiện tại. Nhánh toàn mặt có biến đổi là ứng viên nghiên cứu,
chưa được chọn để triển khai: phải kiểm tra đủ sampling của web, đối chứng
encode CRF20 nguyên độ phân giải và các nguồn video khác. Không tiếp tục thêm
nhánh hoặc tăng epoch chỉ dựa trên 8/10 này.

**Đã cập nhật kiểm tra tiếp theo:** đủ sampling và đối chứng CRF20 đã hoàn
tất, xem [kết quả follow-up](VIDEO_CANDIDATE_FOLLOWUP.md). Ứng viên đạt 7/10
nhị phân trên đủ 148 frame nhưng cảnh báo 0/5 FAKE tại 0,70; chưa thay model.
Kiểm thử trên nguồn video mới vẫn chưa thực hiện được.

Chưa thực hiện test độc lập: audit xác nhận test có 0 video; 14 reserve đều
trùng lineage phát triển. Khi có dữ liệu mới, dùng bộ kiểm kê/split audit hiện
có, đóng băng cấu hình rồi đánh giá một lần ở cấp video. Không dùng tập test
đó chọn checkpoint, ngưỡng hay augmentation.

## Thiết kế cố định trước khi chạy

- Giữ split hiện có: 18 video train (9 REAL, 9 FAKE), 10 video validation
  (5 REAL, 5 FAKE). Không trích đặc trưng hay train từ test/reserve.
- Pilot dùng 4 frame phân bố đều trong manifest crop hợp lệ mỗi video. Không
  chọn frame theo điểm model hoặc nhãn. Các mô hình nhận cùng frame/timestamp.
- Chạy trên video gốc đã chuẩn hóa theo luồng hiện tại (H264/24fps/max720/CRF20).
  Hai biến thể cùng áp dụng cho REAL và FAKE: encode thêm H264 CRF32; hoặc
  giảm mỗi chiều xấp xỉ một nửa, phục hồi kích thước và encode thêm CRF20.
- Dùng chính tọa độ crop nguyên và landmark đã lưu, không chạy lại detector.
  Xác nhận pixel crop điều kiện gốc khớp PNG đã train. Giữ RGB, margin,
  interpolation, normalization và encoder Xception. Không bỏ frame lỗi để tăng điểm.
- Cả hai nhánh dùng head tuyến tính 2 lớp đầu ra, trung bình softmax theo frame,
  AdamW lr=0,001, weight decay=0,001, batch 4 video, gradient clip=1, tối đa
  5 epoch. Seed 42/43/44 và thứ tự video giống nhau. Số chiều đầu vào khác nhau
  (2048/4096) nên số tham số head khác nhau; chưa phải đối chứng cùng ngân sách tham số.
- Hai chế độ train: chỉ đầu vào gốc; hoặc luân phiên ba điều kiện. Mỗi cặp
  REAL/FAKE nhận cùng điều kiện tại cùng epoch. Cùng thống kê chuẩn hóa tính
  chỉ từ feature train gốc, không fit validation.
- Chọn checkpoint bằng balanced accuracy cấp video trên validation gốc tại
  0,5, hòa thì log loss; có epoch 0. Không chọn theo biến thể nén hoặc test.
  Báo cả ba seed và ensemble, không lấy seed đẹp nhất.
- Ngưỡng hiển thị vẫn 0,30/0,70; ngưỡng 0,50 chỉ dùng tính metric nhị phân.

## Đo những gì

Mỗi video có một điểm tổng hợp: accuracy/balanced accuracy nhị phân, ROC-AUC,
recall FAKE và báo nhầm REAL tại ngưỡng nhị phân; tỷ lệ cảnh báo FAKE, báo nhầm
REAL tại 0,70; số UNCERTAIN, coverage có quyết định. Giữ UNCERTAIN trong mẫu số
cảnh báo, không chỉ tính accuracy trên các mẫu tự tin.

Độ nhạy giữa điều kiện: thay đổi điểm tuyệt đối, đổi dấu tại 0,50, đổi nhãn
hiển thị và thay đổi trung bình riêng REAL/FAKE. Metadata codec, kích thước,
fps, bitrate và thời lượng được kiểm kê. Một logistic regression chỉ dùng
metadata, fit train trong 200 bước cố định, giúp phát hiện tương quan giữa
nhãn và nguồn xuất video; không chứng minh model ảnh đang dùng metadata.

## Giới hạn bắt buộc

Encode thêm giống nhau không thể xóa lịch sử encode hoặc dấu vết công cụ trước
đó. Điểm đổi mạnh chỉ chứng minh nhạy với biến đổi, chưa xác định nguyên nhân
nhân quả. Cần nhiều nguồn quay/công cụ ghép và đối chứng xuất lại video không
ghép mặt để kiểm tra khả năng tổng quát tiếp.

Biến thể hạ độ phân giải còn có một lần encode CRF20, nên pilot chưa tách
riêng tác động resize khỏi encode thêm. Muốn quy nguyên nhân riêng cho resize,
cần đối chứng bổ sung encode CRF20 ở nguyên độ phân giải.

Pilot 4 frame/video khác luồng web đầy đủ. Hình học cố định chỉ kiểm tra
classifier, chưa đo detector mất mặt, coverage thực tế hoặc toàn bộ video.
Không dùng kết quả pilot để quảng bá accuracy mới của web. Nhãn FAKE cấp video
không bảo đảm mọi frame/vùng mắt/miệng đều bị chỉnh sửa.

Test hiện trống; reserve 14 video còn trùng nguồn/donor với development.
Không chuyển chúng sang test để tạo kết quả độc lập. Bước test riêng chỉ thực
hiện khi có nguồn/người/phiên quay/ảnh ghép mới, giữ toàn bộ bản gốc và các
biến thể trong cùng nhóm, xác minh nhãn và nguồn sử dụng. Đóng băng model,
preprocessing, ngưỡng và manifest trước khi xem kết quả test.

## Chạy lại

Trong thư mục dự án, cấu hình `DEEPSHIELD_FFMPEG` trỏ tới FFmpeg đã cài.
Đường dẫn archive là bản lưu dữ liệu hiện có, không sửa bản lưu đó.

```powershell
.\.venv\Scripts\python.exe scripts/controlled_video_development.py `
  --archive 'D:\Dự án cá nhân\DeepShieldAI-cu-20261203-001019-5c91e4e4' `
  --output outputs/controlled-video-pilot-20261203 --epochs 5 --frames-per-video 4

.\.venv\Scripts\python.exe scripts/report_controlled_video_development.py `
  --run outputs/controlled-video-pilot-20261203 `
  --publish docs/validation/controlled-video-pilot-20261203.json
```

Output chứa plan/hash, metadata, audit split, feature cache, 12 checkpoint,
lịch train từng seed và summary. `--resume` chỉ được dùng với plan và input
hash không đổi. Không upload video/ảnh hoặc API key. Đợt thử toàn bộ frame đầu
tiên đã dừng sau khi đo chi phí CPU, được đánh dấu `INTERRUPTED_BEFORE_TRAINING`;
không dùng kết quả dở dang đó làm bằng chứng accuracy.
