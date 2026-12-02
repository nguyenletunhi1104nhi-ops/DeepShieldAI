# Grad-CAM cho ảnh và frame — 02/12/2026

**Nâng cấp kiểm chứng:** có Direct CAM đối chiếu SigLIP, viewer ảnh gốc/heatmap/chồng
lớp và kiểm tra ROI/TTL. Đã kiểm tra trực quan viewer ảnh trên trình duyệt.
[Kết quả độ ổn định JPEG, ECE/Brier và deletion/insertion](XAI_RELIABILITY.md).

Web tạo heatmap sau khi chấm điểm; không train lại hoặc đổi checkpoint, ngưỡng hay cách tổng hợp video.

Ảnh SigLIP: giải thích **logit AI_GENERATED (cột 0)** tại `vision_model.post_layernorm`.
196 patch token được chuyển thành lưới 14×14; classifier thực tế lấy trung bình token rồi Linear.
Ảnh dùng Xception toàn mặt: giải thích **logit FAKE (cột 1)** tại đặc trưng cuối sau ReLU, lưới 8×8.

Video mắt/miệng: giải thích **trung bình điểm FAKE của đúng ba head regional**,
bao gồm chuẩn hóa, clamp và softmax đang dùng khi dự đoán. Tạo riêng bản đồ mắt
(4×2) và miệng (4×3), có tọa độ ROI trên crop mặt. Không dùng classifier toàn mặt
cũ để giải thích model regional. Bản đồ nằm trên từng ROI; không phủ lên toàn frame.

Với video, chỉ tạo heatmap cho **một mẫu hợp lệ có điểm cao nhất**, kể cả khi mẫu đó
chưa vượt ngưỡng cảnh báo. Chọn mốc này trong giao diện để xem. Không tạo cho video
không đủ dữ liệu/nhiều mặt hoặc frame thiếu vùng hợp lệ. `thumbnails=False` cũng tắt
Grad-CAM video để các lần đánh giá hàng loạt không phát sinh ảnh/chi phí này.

Đặc trưng được tính trong `no_grad`, sau đó lấy gradient của classifier suffix đối với
chính activation đó. Đây là gradient tại lớp đích, không cần lưu graph toàn backbone,
không cập nhật tham số và không tích lũy `.grad`. Công thức: trung bình gradient theo
không gian làm trọng số kênh, cộng activation theo trọng số rồi ReLU. Bản đồ được
chia cho cực đại dương; bản đồ không có đóng góp dương giữ nguyên ảnh nền.

API trả `gradcam` cho ảnh hoặc `frame_scores[i].gradcam` cho frame đã chọn, gồm lớp
mục tiêu, điểm giải thích, lớp đặc trưng, scope, kích thước bản đồ gốc và overlay JPEG
giới hạn cạnh dài 480 pixel. Lỗi tạo heatmap trả `UNAVAILABLE` và giữ kết quả dự đoán.
JSON tải xuống bỏ ảnh base64; CSV vẫn chỉ xuất điểm/mốc. Heatmap theo vòng đời job,
được xóa cùng kết quả sau TTL hoặc nút xóa.

## Giới hạn cần hiển thị

- Vùng nóng cho biết đóng góp dương tới lớp mục tiêu, không phải mặt nạ vùng giả mạo.
- Model có thể dự đoán sai với điểm cao và heatmap rõ. Ví dụ ảnh mang nhãn nguồn REAL
  trong smoke test vẫn nhận AI score 0,9965; heatmap không sửa được lỗi phân loại này.
- Bản đồ rất thô, đặc biệt mắt/miệng. Nội suy không tạo thêm chi tiết; không dùng để
  khẳng định một pixel, mắt hoặc miệng đã bị chỉnh sửa.
- Chuẩn hóa riêng từng vùng; màu đỏ giữa hai vùng/ảnh không có cùng độ lớn tuyệt đối.
- Bản đồ rỗng có thể do đóng góp âm, gradient nhỏ, softmax bão hòa hoặc clamp;
  không chứng minh ảnh thật. Nhánh regional dùng gradient qua điểm softmax nên dễ
  nhỏ ở vùng bão hòa.
- Chỉ giải thích một lớp và một frame được lấy mẫu, không giải thích toàn video,
  chuyển động thời gian hay phần không được model xem; có thể bỏ sót đoạn giả ngắn.
- Không xác minh danh tính, người sống, nguồn máy ảnh hoặc tên công cụ chỉnh sửa.
  Không phải bằng chứng accuracy đã tăng, cũng chưa có đánh giá chất lượng định vị.

Tham khảo công thức: [Grad-CAM, ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html).

## Kiểm chứng

`python -m pytest tests/test_gradcam.py tests/test_ai_image_detector.py tests/test_ai_image_routing.py tests/test_video_prediction.py tests/test_regional_inference.py -q`

23 tests trên và 24 tests Xception đạt (47 tổng); frontend `npm run build` đạt.
Ba job API ảnh thật chạy thành công, trả Grad-CAM với điểm không đổi và xóa job được kiểm chứng.
`python scripts/verify_gradcam.py` chạy
checkpoint thật SigLIP, regional và Xception: sai khác điểm giải thích so với luồng
dự đoán bằng 0 trên ba mẫu kiểm tra. Không có parameter gradient tích lũy. Overlay
JPEG đã giải mã và kiểm tra trực quan. Đây là smoke test toán học/tích hợp,
không phải đánh giá accuracy hoặc định vị vùng giả mạo. Kiểm tra trình duyệt bổ sung
cho viewer ảnh được ghi ở báo cáo nâng cấp bên trên; luồng video chưa được kiểm tra trực quan lại.

Artifact cục bộ: `outputs/gradcam-smoke-20261202/summary.json` và các JPEG cùng thư mục.
