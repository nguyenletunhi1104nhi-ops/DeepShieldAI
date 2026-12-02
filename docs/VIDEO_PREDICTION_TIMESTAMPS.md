# Tổng hợp video, timestamp và khung hình — model train mới

## Luồng hiện tại

Web mặc định dùng **nhánh mắt + miệng đã train**, tổng hợp ba seed 42/43/44: `deepshield-regional-eyes-mouth-3seed-v1`. Xception pretrained chỉ đóng vai trò encoder đóng băng cho video này; điểm không còn lấy trực tiếp từ head pretrained toàn mặt. Ba checkpoint được liệt kê kèm SHA-256 trong `configs/models/regional-ensemble-v1.json` và kiểm tra khi tải. Thiếu/sai checkpoint sẽ báo lỗi, không tự quay lại pretrained.

Các báo cáo thử nghiệm trước ghi “model web giữ nguyên” mô tả trạng thái **trước** lần tích hợp này. Nhánh ảnh vẫn dùng pretrained toàn mặt và ghi đúng model tương ứng. Bộ chấm archive pretrained và script kiểm chứng pretrained đã ghim rõ profile cũ để không ghi nhầm tên model khi web đổi mặc định.

Luồng video: chuẩn hóa H.264/24fps/max720 → lấy mẫu 1fps → phát hiện/cắt mặt → ROI mắt/miệng → đặc trưng Xception → ba head đã train → trung bình điểm ba head theo frame → trung bình các frame hợp lệ theo video. Đây đúng phép tổng hợp của cách train mới. Video cần ít nhất bốn mẫu vùng hợp lệ và coverage tối thiểu 50%; nhiều mặt hoặc thiếu ROI không được gán kết luận bằng dữ liệu một phần. Không theo dõi danh tính.

Điểm vẫn **chưa hiệu chỉnh xác suất**. Giữ ngưỡng giao diện 0,3/0,7 và nhị phân 0,5, chưa hiệu chỉnh riêng cho model mới. Profile này là bản demo thử nghiệm trên dữ liệu custom phát triển, không phải model đã chứng minh tổng quát.

## Kết quả và phần xem lại

- Điểm tổng hợp, phiên bản model, ba seed và phương pháp suy luận trong JSON.
- Tóm tắt số mẫu lấy, số mẫu có/chưa có điểm, số mẫu điểm cao, điểm cao nhất và timestamp.
- Timeline bấm để dừng/seek video; giữ mốc nửa giây nếu chạy sampling 2fps.
- Ảnh **toàn khung hình** giới hạn cạnh dài 480px và crop mặt riêng. Chúng không đi ngược vào đầu vào model.
- Chọn mẫu theo điểm hoặc theo thời gian; lọc mẫu vượt ngưỡng; xem đủ danh sách thay vì chỉ bốn crop.
- Các cụm mẫu điểm cao ngắt khi có mẫu thấp, thiếu điểm hoặc khoảng trống thời gian. Cụm một mẫu có start=end; không thêm khoảng thời gian giả định.
- CSV từng frame có timestamp, điểm, nhãn, trạng thái, số mặt và model version. JSON tải từ web loại bỏ ảnh base64 nhưng giữ số liệu và giới hạn.

Timestamp thuộc **video xem lại đã chuẩn hóa**, không phải khẳng định frame index hoặc timecode gốc trước chuyển đổi. Các cụm chỉ mô tả mốc đã lấy mẫu; không phải ranh giới đoạn giả mạo. Mẫu không có điểm không bị đưa vào danh sách nghi ngờ.

## Kiểm chứng thực tế

Đã chạy `fake_001.mp4` thuộc bộ phát triển đã quan sát qua API và CLI với model mới:

- 15/15 mẫu được chấm; điểm video **0,7205660383**, nhãn giao diện FAKE.
- 9 mẫu vượt 0,7; đỉnh **0,8526565433 tại 7,0 giây**, frame index 168 của bản xem lại 24fps.
- Điểm API và CLI khớp, sai khác **0**.
- Điểm online và trung bình điểm từ ba checkpoint trong báo cáo train sai khác khoảng **3,58e-8**.
- Đã kiểm tra ảnh toàn khung hình, timestamp, tải preview, xóa job và CLI không xuất thumbnail khi yêu cầu.

Đây là kiểm chứng luồng và tính nhất quán điểm trên **mẫu đã dùng trong phát triển**, không phải đo accuracy mới hay xác minh video độc lập.

**37 kiểm thử Python** liên quan pipeline/API đạt; **3 kiểm thử JavaScript** đạt; frontend build thành công. Kiểm tra trực tiếp giao diện bằng công cụ trình duyệt bị timeout, nên chưa xác nhận visual/interaction bằng trình duyệt trong đợt này.

## Chạy và cấu hình

`Open-DeepShield.cmd` hoặc `scripts/Start-DeepShield.ps1` chạy web với video profile `regional` nếu chưa đặt biến môi trường. Khởi động lại server cũ để nạp thay đổi backend, rồi tải lại trang. Profile `pretrained` chỉ được dùng khi chủ động đặt `DEEPSHIELD_VIDEO_MODEL=pretrained` để đối chiếu; không phải fallback.

CLI cũ giữ mặc định pretrained để tương thích benchmark. Muốn dùng cách train mới:

```powershell
$env:DEEPSHIELD_FFMPEG='D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
.\.venv\Scripts\python.exe -m backend.predict_cli video --input video.mp4 --model regional --output outputs/result-new.json
```

Checkpoint ba head hiện nằm dưới `outputs/training/custom-regional-component-v1/` tại workspace này; thư mục outputs không đưa vào Git. Máy khác cần có đủ artifact đúng manifest; chỉ clone source code chưa đủ để chạy model này.

- [JSON kiểm chứng](validation/video-regional-integration-20261201.json).
- Kết quả đầy đủ có ảnh: `outputs/video-regional-integration-20261201/`.
- Script chạy kiểm chứng thật: `scripts/verify_regional_video_integration.py`.
