# T07 và web local — 28/11/2026

Phạm vi: cảnh báo dấu hiệu giả mạo khuôn mặt trong ảnh/video; ưu tiên video.
Không phân loại filter, không xác minh người sống hoặc danh tính. Chưa fine-tune.

## Triển khai

- `backend/app/services/video_prediction.py`: dùng preprocessing theo checkpoint,
  scoring từng mẫu, trung bình điểm hợp lệ, timestamp/thumbnail, coverage.
- `video_normalization.py`: FFprobe kiểm tra nội dung/duration/resolution, FFmpeg
  chuyển MOV/MP4 sang H.264 24 fps, max720, CRF20, giữ audio khi có; timeout và giới hạn luồng.
- `backend/app/main.py`: raw streaming upload, giới hạn dung lượng, queue một worker,
  tối đa bốn slot nhận/xử lý. Model khởi tạo một lần khi có job đầu tiên.
- React/Vite: preview, upload, tiến độ, hủy/xóa, kết quả ba trạng thái,
  biểu đồ điểm, thumbnail bấm được và JSON report không kèm ảnh.

Nhiều mặt ở bất kỳ mẫu nào hoặc coverage thấp → INSUFFICIENT_DATA,
label/score null; classifier video không chạy trên trường hợp này.
Một mặt mỗi mẫu vẫn chưa bảo đảm cùng người xuyên suốt. Không có tracking/Grad-CAM.
Giao diện không diễn giải REAL thành người thật hoặc đúng danh tính.

## Hợp đồng

- JPG/JPEG/PNG: 10 MiB. MP4/MOV: 50 MiB, 30 giây, 25 triệu pixel/frame.
- `POST /api/jobs?filename=...`: raw body; 202 + request_id. Tên file chỉ dùng lấy suffix,
  đường dẫn lưu do server sinh, không dùng filename làm đường dẫn.
- `GET /api/jobs/{id}`: queued/running/done/error/cancelled, progress, result/error.
- `GET /api/jobs/{id}/media`: preview MP4 sau hoàn tất, hỗ trợ trình phát HTML5.
- `DELETE /api/jobs/{id}`: xóa ngay khi kết thúc; nếu đang chạy, yêu cầu hủy và xóa
  khi bước hiện tại trả quyền điều khiển. Không hứa hủy tức thì trong FFmpeg/inference.
- Input được xóa trước trạng thái terminal. Preview/kết quả TTL600 giây,
  sweep mỗi 15 giây, tối đa khoảng 12 kết quả giữ trong phiên; kết thúc bình thường dọn jobs.
- Mô hình CPU mặc định. Cần PyTorch CUDA riêng nếu đổi DEEPSHIELD_DEVICE=cuda.

Đây là demo một người dùng localhost. Chưa có xác thực/TLS, quota theo tài khoản,
worker tách process, watchdog cho inference, khôi phục sau crash hoặc quản lý lưu trữ production.
Không triển khai public nguyên trạng. Dừng cưỡng bức có thể để lại file ở outputs/web-runtime;
cần dọn thư mục runtime sau khi đã dừng server nếu phiên bị crash.

## Bằng chứng đã chạy

- 49 kiểm thử đạt, gồm test checkpoint thực T06 và test video/API mới; Windows
  sandbox chặn socketpair nên bộ API chạy bằng quyền thực thi có truy cập localhost.
- React build Vite 7.3.8 thành công; npm audit toàn bộ dependency: 0 vulnerabilities tại lần kiểm tra.
- Browser E2E: upload `face-swapped.mp4`, inference thật, kết quả FAKE score 0,763,
  5/6 mẫu có mặt, khoảng 10 giây CPU; bấm 00:03 đưa video.currentTime=3, không có video error.
- Browser E2E lỗi → tiếp tục: video 50,76 giây trả “Video không hợp lệ”, lý do quá 30 giây,
  không có nhãn/điểm thật giả. Bấm “Chọn video tiếp theo”, chọn clip hợp lệ,
  lỗi cũ được xóa và inference thật trả FAKE 0,763, 5/6 mẫu, 11,3 giây CPU.
- Điểm khác phép thử cũ 0,806 vì web chuẩn hóa thêm H.264 trước inference;
  không dùng khác biệt này để tuyên bố cải thiện accuracy.
- Smoke 40 video hoàn tất: 31 có điểm, 6 từ chối do dài quá 30 giây (đã kiểm tra lại
  nguyên nhân bằng validator cuối), 3 thiếu dữ liệu/nhiều mặt. Nhãn: REAL12, FAKE14,
  UNCERTAIN5, không có kết luận9. Accuracy nhị phân trên riêng 31 video có điểm là
  25/31 = 80,65%; không dùng làm accuracy của toàn bộ 40 video hay chất lượng thực tế.
  Confusion matrix có điểm: TN11/FP2/FN4/TP14. Tổng thời gian batch 674,72 giây.
  Có train-ID overlap với FF++, nhãn nguồn chưa xác minh độc lập.
  [Tổng hợp](validation/t07-video-summary.json), [từng video](validation/t07-video-predictions.json).
- Batch đầu dùng số luồng FFmpeg tự động; web cuối khóa 2 luồng. Các thông số H264/24fps/max720/CRF20
  giống nhau nhưng tái mã hóa có thể khác pixel/score. Không dùng batch làm snapshot hồi quy
  bit-exact của web cuối hoặc nói điểm của hai lần phải giống nhau.
- Browser E2E thêm ba mẫu: `video_real_001.mp4` → REAL/LOW 0,068, 17/17 mẫu,
  29,2 giây CPU; `video_fake_014.mp4` (nhãn nguồn FAKE) → REAL/LOW 0,095,
  17/17 mẫu, 23,2 giây CPU: một trường hợp bỏ sót theo nhãn nguồn.
  `video_real_004.mp4` → INSUFFICIENT_DATA do nhiều mặt, score null,
  15/15 mẫu có mặt, 3,8 giây. Nhãn nguồn chưa được xác minh độc lập.

## Quyền và giới hạn

Giữ checkpoint DeepfakeBench v1.0.1 và hash/config T06, CC BY-NC 4.0.
FF++ cần quyền gốc và tuân thủ Terms of Use; mirror không thay thế quyền.
Không commit media người dùng, dataset, weights hoặc ảnh thumbnail; outputs/data bị ignore.
39 test T06 hay 49 test kỹ thuật không chứng minh accuracy thực tế.
