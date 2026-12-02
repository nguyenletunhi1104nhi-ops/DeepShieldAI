# Thử nghiệm lấy mẫu và tổng hợp video

Ngày thực hiện: 28/11/2026. Mặc định web giữ **1 fps + trung bình**.
Hai thay đổi đã được triển khai dưới dạng tùy chọn, chưa đủ bằng chứng để đổi mặc định.

## Thiết kế đối chứng

- Giữ checkpoint `deepfakebench-xception-ffpp-c23-v1.0.1`, crop square, lề 0,2 mỗi phía,
  ngưỡng REAL ≤0,3 và FAKE ≥0,7. Không huấn luyện hoặc chỉnh ngưỡng trên các clip này.
- Mỗi clip chuẩn hóa một lần bằng pipeline web; hai tốc độ dùng cùng file chuẩn hóa.
- So sánh 1 fps (tối đa 30 mẫu) và 2 fps (tối đa 60 mẫu).
- Với mỗi tốc độ, tái sử dụng cùng điểm từng frame cho hai cách tổng hợp:
  trung bình, hoặc lấy giá trị lớn hơn giữa trung bình toàn clip và trung bình chuỗi điểm cao.
- Chuỗi cần ít nhất 3 mẫu, mỗi điểm ≥0,7, trải dài ít nhất 1 giây.
  Khoảng cách giữa mẫu không vượt `1.5 / sample_fps` giây. Mẫu thiếu điểm,
  nhiều mặt, điểm thấp, timestamp trùng/lùi hoặc khoảng trống quá lớn ngắt chuỗi.
  Ở 1 fps, ba mẫu trải dài ít nhất 2 giây; ở 2 fps là 1 giây.

Quy tắc chuỗi là heuristic trên các mẫu đã chấm, chưa phải mô hình học chuyển động.
Không theo dõi danh tính; không bảo đảm cùng người qua các cảnh cắt, cũng không
xác định ranh giới chính xác của đoạn bị chỉnh sửa.

## Kết quả thực chạy

Sáu clip từng được xem khi debug, gồm 3 REAL và 3 FAKE theo nhãn nguồn.
Đây không phải tập validation/test độc lập; có nguy cơ trùng nguồn huấn luyện checkpoint.

| Clip | 1 fps mean | 1 fps + chuỗi | 2 fps mean | 2 fps + chuỗi |
|---|---:|---:|---:|---:|
| real_001 | 0,0678 | 0,0678 | 0,1064 | 0,1064 |
| real_009 | 0,2415 | 0,2415 | 0,2110 | 0,2110 |
| real_010 | 0,2895 | 0,2895 | 0,2440 | 0,2440 |
| fake_001 | 0,7697 | 0,8180 | 0,7540 | 0,9191 |
| fake_008 | 0,4427 | 0,4427 | 0,4957 | 0,4957 |
| fake_014 | 0,0945 | 0,0945 | 0,1089 | 0,1089 |

Cả bốn cấu hình đều cho: 3/3 REAL chưa phát hiện dấu hiệu; trong 3 FAKE có
1 cảnh báo, 1 chưa đủ căn cứ và 1 bỏ sót. Điểm cao hơn ở fake_001 chưa chứng minh
chất lượng tốt hơn. fake_014 vẫn bị bỏ sót dù tăng số mẫu.

Thời gian lấy mẫu + phát hiện mặt + Xception trung bình: **15,768 giây/clip ở 1 fps**,
**30,144 giây/clip ở 2 fps** (khoảng 1,91 lần). Không gồm chuẩn hóa dùng chung và
nạp model; phép tổng hợp chuỗi tái sử dụng điểm, không chạy inference lần nữa.
Đo trên CPU, có thể chịu ảnh hưởng tác vụ khác; không phải benchmark hiệu năng kiểm soát.

Báo cáo có điểm từng mẫu: [video-policy-ablation-v1.json](validation/video-policy-ablation-v1.json).
Không kèm ảnh mặt, thumbnail hoặc video.

## Kiểm tra web

Đã upload clip ghép mặt tạo cục bộ `face-swapped.mp4` vào bản thử cổng 8001:
2 fps + chuỗi, 9/11 mẫu có mặt, điểm 0,686, **chưa đủ căn cứ**, thời gian hiển thị
15,7 giây. Không có chuỗi đủ điều kiện; không nối qua hai mẫu thiếu mặt ở 4 và 4,5 giây.
Mốc `00:00.5` tua đúng video tới 0,5 giây; phần phương pháp hiển thị 2 fps / 60 mẫu.
Kết quả này cũng cho thấy tăng fps có thể làm thay đổi kết luận theo hướng kém nhạy hơn.

68 kiểm thử tự động đạt; frontend build thành công. Kiểm thử kỹ thuật bảo đảm
quy tắc chạy đúng, không thay thế đánh giá chất lượng mô hình trên tập độc lập.

## Chạy lại

```powershell
$env:DEEPSHIELD_FFMPEG = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
.\.venv\Scripts\python.exe scripts/compare_video_policies.py --output outputs/video-policy-new-run
```

Thư mục output phải mới. Có thể thêm `--all-videos`; clip không hợp lệ được ghi lỗi,
không tạo nhãn dự đoán. Không xem tập debug là bằng chứng khái quát hóa.

Để thử riêng trên web, đặt biến trước khi khởi động:

```powershell
$env:DEEPSHIELD_VIDEO_FPS = '2'
$env:DEEPSHIELD_VIDEO_AGGREGATION = 'mean_or_sustained_run'
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
```

Đưa về mặc định bằng giá trị `1` và `mean`, rồi khởi động lại backend.
Giới hạn video 30 giây, 50 MiB và chính sách thiếu dữ liệu/nhiều mặt vẫn áp dụng.

## Quyết định và việc tiếp theo

Giữ cấu hình nhẹ 1 fps + mean. Chưa có bằng chứng để tăng độ tin cậy hoặc hạ ngưỡng.
Ưu tiên tập validation có nguồn gốc, quyền sử dụng và split độc lập, bao gồm video
ghép mặt khó, video thật bị nén và trường hợp thiếu mặt. Sau đó đo bỏ sót/cảnh báo sai
ở cấp video và hiệu chỉnh ngưỡng trên validation; khóa cấu hình trước khi đánh giá test.
Nếu fine-tune, phải dùng cùng pipeline crop/chuẩn hóa khi train và inference; chia
video gốc cùng mọi phiên bản thao tác vào cùng split để tránh rò rỉ.
