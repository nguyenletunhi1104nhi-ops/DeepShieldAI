# Chính sách cảnh báo giả mạo khuôn mặt — demo v1, 02/12/2026

Chốt `face-manipulation-demo-review-v1`: **chỉ hỗ trợ xem xét**, chưa đủ cơ sở
dùng để tự động xác thực, cho phép hoặc chặn giao dịch. Giữ nguyên checkpoint,
ngưỡng và cách tổng hợp đã dùng; không tối ưu ngưỡng bằng validation đã quan sát.

| Điều kiện | Thông báo | Cách hiểu và bước tiếp theo |
|---|---|---|
| Điểm ≤0,30 | Chưa phát hiện dấu hiệu rõ | Model chưa tìm thấy tín hiệu mạnh trong phần đã xem; không xác nhận video thật |
| 0,30 < điểm <0,70 | Chưa đủ căn cứ | Xem nội dung gốc, nguồn phát hành và yêu cầu thêm bằng chứng |
| Điểm ≥0,70 | Có dấu hiệu nghi ngờ ghép/thay mặt | Ưu tiên xem lại các mốc đã lấy mẫu và xác minh qua kênh độc lập; không khẳng định người đó giả danh |
| Video thiếu dữ liệu, nhiều mặt không hỗ trợ, ROI/coverage không đạt hoặc lỗi | Không đủ dữ liệu để đánh giá | Không cấp nhãn thật/giả; quay/chọn lại video phù hợp hoặc kiểm tra trực tiếp |

Mức **0,50 chỉ phục vụ đánh giá nhị phân**, không dùng làm ngưỡng cảnh báo giao diện.
So sánh ngưỡng bằng điểm đầy đủ, trước khi làm tròn để hiển thị.

## Cách tính cho video regional

Phân tích mặt theo hợp đồng train: crop vuông256, YuNet, ROI mắt/miệng, ba head
seed42/43/44. Trung bình điểm ba head cho mỗi frame rồi trung bình các frame hợp lệ.
Mặc định1fps, tối đa30 frame/30giây; ít nhất4 frame hợp lệ và coverage>=0,5.
Thiếu điều kiện thì giữ điểm/nhãn null. Không dùng frame cao nhất thay điểm toàn video.

Mốc có điểm >=0,70 được đưa vào danh sách cần xem lại, kể cả khi điểm trung bình
video chưa đạt ngưỡng cảnh báo. Các mốc này không xác định ranh giới đoạn ghép.
Grad-CAM hiện chỉ giải thích mẫu hợp lệ có điểm cao nhất.

API ảnh/video face manipulation có `decision_policy` kèm version, ngưỡng, mục đích,
giới hạn và hướng dẫn xem xét. Thay ngưỡng,2fps hoặc đổi cách aggregation sẽ được
đánh dấu `experimental-override`, không gán nhầm là chính sách demo đã chốt.
Nhánh ảnh AI SigLIP có mục tiêu và ngưỡng riêng; không coi điểm AI là điểm ghép mặt.

## Cơ sở và giới hạn

Đây là **ngưỡng vận hành demo được giữ nguyên**, không phải ngưỡng được xác nhận
đạt độ nhạy, độ đặc hiệu hoặc tỷ lệ báo nhầm mục tiêu. Chưa có test độc lập mới.
Không tăng/hạ ngưỡng sau khi xem kết quả test; thay đổi sau này cần phiên bản,
validation phù hợp và đánh giá cuối tách biệt.

Trên10 video validation đã quan sát: accuracy nhị phân6/10, AUC0,72,
7 UNCERTAIN. Với ngưỡng cảnh báo0,70: chỉ1/5 video FAKE được cảnh báo FAKE,
0/5 video REAL bị cảnh báo FAKE. Một video FAKE còn được gán REAL và ba video
FAKE là UNCERTAIN. Mẫu quá nhỏ và đã dùng chọn model; không tuyên bố “0% báo nhầm”
hoặc “20% recall thực tế”. Các số này cho thấy vẫn có nguy cơ bỏ sót đáng kể.

- Điểm0,70 **không có nghĩa70% xác suất giả mạo**. Chưa có calibration.
- Nén, resize, ánh sáng, góc mặt, che khuất, thiết bị hoặc công cụ ghép mới có thể
  làm sai dự đoán. Thử nghiệm SigLIP ảnh đã cho thấy độ nhạy JPEG, nhưng đó là nhánh
  khác; không chuyển số đo đó thành kết quả độ bền của regional video.
- Lấy mẫu thưa có thể bỏ qua đoạn ghép ngắn. Trung bình điểm có thể làm loãng tín hiệu.
- Nhãn nguồn video không chứng minh mọi frame đều bị sửa. Hệ thống chưa theo dõi
  danh tính, xác minh người sống hoặc phân biệt ai đang giả danh ai.
- Heatmap không phải mặt nạ vùng giả mạo, không xác minh tên công cụ chỉnh sửa và
  không cứu được một dự đoán sai. Bản đồ ROI mắt/miệng rất thô.
- Điểm thấp không xác nhận camera gốc; điểm cao không phải bằng chứng kết tội hoặc
  căn cứ duy nhất cho giao dịch. Ưu tiên nguồn gốc, bản gốc và kênh xác minh độc lập.

Nguồn số liệu dự án: [đánh giá cấp video và kiểm tra split](VIDEO_ALIGNMENT_AND_SEPARATE_TEST.md),
[báo cáo JSON](validation/video-alignment-separate-test-20261202.json).
Kiểm thử kiểm tra đúng các biên0,30/0,50/0,70, trạng thái thiếu dữ liệu và gắn nhãn
cấu hình thí nghiệm; không chứng minh ngưỡng tối ưu hoặc tăng accuracy.
