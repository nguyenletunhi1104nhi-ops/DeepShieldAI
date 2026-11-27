# Bàn giao T05 — pipeline ảnh/video

Phạm vi: phát hiện mặt, crop, chuẩn hóa đầu vào; hỗ trợ lấy mẫu video để dùng tiếp ở T07.
Không bao gồm Xception classifier, tổng hợp điểm fake, Grad-CAM, API hoặc UI.

## Interface

- `preprocess_image(path, detector, config=None) -> PreprocessResult`
- `preprocess_video(path, detector, config=None) -> PreprocessResult`
- `YuNetDetector()` dùng lại trọng số đã tải; lock bảo vệ thao tác OpenCV detector.
- `PreprocessConfig` chứa kích thước, mean/std, margin, giới hạn file và coverage.

Các hàm không tạo file tạm, không sửa file đầu vào. CLI là lớp xuất artifact local.
Backend chịu trách nhiệm xóa file upload trong `finally` sau khi gọi pipeline.

`PreprocessResult.status`: `READY` hoặc `INSUFFICIENT_DATA`.
`samples`: crop RGB uint8 và tensor float32 CHW của các frame có mặt.
`records`: tất cả frame được chọn, gồm `NO_FACE` / `DECODE_ERROR` / `READY`.
`frames_sampled`: số lần thử lấy frame tại các mốc được chọn.
`frames_expected`: số frame dự kiến; coverage = số crop hợp lệ / frames_expected.
Ảnh tính là 1 frame. `faces_detected` trong summary là tổng số detection hợp lệ, không phải số người khác nhau.

HTTP gợi ý cho `MediaError`:

| HTTP | Ví dụ |
|---|---|
| 400 | File trống, hỏng, không giải mã được |
| 413 | Quá dung lượng/độ phân giải |
| 415 | Sai định dạng hoặc nội dung không khớp đuôi file |
| 422 | Video quá dài hoặc metadata FPS/frame count không hợp lệ |

`INSUFFICIENT_DATA` là kết quả nghiệp vụ, không gán REAL; API để label/fake_score là null.
Không serialize đối tượng numpy trực tiếp vào JSON; dùng `result.summary()`.

## Tọa độ cho Grad-CAM

Tọa độ tính trên ảnh sau EXIF transpose (video dùng frame OpenCV đã decode).
`bbox_xywh` đã clip vào ảnh; `crop_xyxy_unclipped = [left, top, right, bottom]` là crop vuông trước padding.
`padding_tblr` theo thứ tự top, bottom, left, right.

Đưa heatmap từ size × size về crop side × side, bỏ padding và đặt vào `crop_xyxy_clipped` trên ảnh gốc.
Đổi tọa độ một điểm bằng `x_original = left + x_crop * side / size`, tương tự y.
Lưu ý phần reflection ngoài ảnh không phải bằng chứng hình ảnh gốc.
Không alignment/beautify/denoise/augmentation hoặc tái nén JPEG trước inference.
Blur Laplacian chỉ là số đo chất lượng tham khảo, không phải dấu hiệu deepfake và không tự loại mẫu.

## Video và giới hạn

Mặc định lấy frame đầu tiên tại hoặc sau mỗi mốc giây, tối đa 30 frame; timestamp từ decoder khi có,
fallback index/FPS. Việc chọn index dùng FPS trung bình: video VFR có thể lệch mốc 1 giây.
Đã thử bộ MP4 được cung cấp; không cam kết mọi codec, file xoay metadata hoặc container tùy biến.
Chọn mặt lớn nhất mỗi frame; chưa có identity tracking. Nhiều người có thể làm thay đổi người được chọn.
Không dùng pipeline để xác minh danh tính.
Video không đủ coverage trả INSUFFICIENT_DATA; record lỗi decode vẫn được giữ.
Lấy mẫu 1 fps có thể bỏ sót đoạn giả ngắn.

## Dữ liệu và độc lập tập test

Giữ REAL=0, FAKE=1 theo manifest nguồn; không tự chia lại các frame.
Ảnh nguồn ghi split=test; metadata video không có split. Danh tính và quan hệ video gốc chưa đủ để
chứng minh test độc lập với tập training của checkpoint. Hash trùng chỉ phát hiện file giống hệt;
không thay thế kiểm tra near-duplicate/identity leakage.
Ảnh tổng hợp StyleGAN là tác vụ khác face swap trong video; báo cáo metrics riêng khi có classifier.

## Tài liệu dự án tham chiếu

- [Timeline & tracker, T05/T06/T07](https://docs.google.com/spreadsheets/d/1WaQhu9VPZPFKFpaLY1QCeq9libVJq21nTV8KawkOHPo/edit?gid=101#gid=101)
- [Baseline phạm vi và kiến trúc](https://docs.google.com/document/d/18DJIy3ZPGS5ygoXL8iBD6i73F20Bq5_XJVlCPZxWuGM/edit)
- [Repo nhóm](https://github.com/nguyenletunhi1104nhi-ops/DeepShieldAI)

Đây là implementation để bàn giao T05; chưa cập nhật checkbox tracker.
