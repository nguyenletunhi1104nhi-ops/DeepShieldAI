# Tích hợp frontend, API và model — 02/12/2026

Web cho chọn rõ mục tiêu ảnh. Request mang mục tiêu đó tới API, rồi job chạy đúng
model và trả về kết quả tương ứng. Không gộp điểm ảnh AI và điểm ghép mặt.

| File / mục tiêu | API `analysis_task` | Model | Đầu vào / kết quả |
|---|---|---|---|
| JPG/PNG, ảnh AI / ảnh thật | `ai_image_generation` | SigLIP pinned | Toàn ảnh; AI_GENERATED / PHOTO_LIKE / UNCERTAIN; không cần tìm thấy mặt |
| JPG/PNG, dấu hiệu ghép/thay mặt | `face_manipulation_signals` | Xception pretrained | Một crop mặt; REAL / FAKE / UNCERTAIN hoặc thiếu dữ liệu |
| MP4/MOV, dấu hiệu ghép/thay mặt | `face_manipulation_signals` | Regional mắt/miệng ba head | Chuẩn hóa video, lấy mẫu, tổng hợp video; timestamp, preview, crop, Grad-CAM |

Tên nhãn REAL/FAKE trong JSON là mã kỹ thuật. Giao diện diễn đạt “chưa phát hiện
dấu hiệu rõ” / “có dấu hiệu nghi ngờ ghép/thay mặt”; không xác nhận danh tính hoặc
khẳng định pháp chứng thật/giả. `auto` vẫn được API hỗ trợ để tương thích bản cũ;
frontend mới luôn gửi mục tiêu cụ thể. Video gửi nhánh ảnh AI bị từ chối422.

## Luồng dùng web

1. Chọn/kéo thả JPG/JPEG/PNG (10MiB) hoặc MP4/MOV (50MiB, tối đa30giây).
2. Với ảnh, chọn mục tiêu trong dropdown. Đổi mục tiêu sẽ bỏ kết quả trước để
   không hiển thị điểm model cũ dưới lựa chọn mới. Với video, mục tiêu ghép mặt
   được ghi rõ, không hiện tùy chọn ảnh AI.
3. Phân tích: tạo job, hiển thị queued/running và tiến độ; khóa mục tiêu khi đang chạy.
4. Hiển thị điểm/nhãn/model/phạm vi/giới hạn. Ảnh có Grad-CAM; video có previewMP4,
   timeline và crop, heatmap ở mẫu điểm cao nhất. Bấm timestamp để seek và pause.
5. Xem giới hạn, tải JSON/CSV, hủy/xóa hoặc chọn file tiếp theo.

Model nạp theo nhu cầu và được dùng lại trong worker: ảnh AI không nạp YuNet,
Xception hoặc regional heads. Ảnh ghép mặt không tự dùng điểm SigLIP. Thiếu model
được yêu cầu hoặc alignment sai trả lỗi, không thay bằng dự đoán từ nhánh khác.
`/health` cung cấp các tác vụ hỗ trợ và không kích hoạt load model video.

## API

- `POST /api/jobs?filename=sample.jpg&analysis_task=ai_image_generation`:
  body là byte file, `Content-Type: application/octet-stream`; trả202 và request_id.
- `GET /api/jobs/{id}`: state/progress; khi done có result, khi error có error_code/error.
- `GET /api/jobs/{id}/media`: MP4 chuẩn hóa cho video hoàn tất.
- `DELETE /api/jobs/{id}`: hủy hoặc xóa dữ liệu job.

Mục tiêu không hợp lệ/tổ hợp video+ảnh AI trả422 trước tạo job. File hỏng trả lỗi
decode trong job, không có score/nhãn. Thiếu mặt/nhiều mặt/ROI hoặc coverage không
đạt trả thiếu dữ liệu với điểm null. Ngưỡng cảnh báo và điều kiện chấp nhận video
theo [chính sách demo](ALERT_POLICY.md), không thay vì tích hợp UI.

Uploads gốc được xóa sau xử lý. Preview và kết quả theo TTL600giây (sweep15giây)
hoặc xóa/hủy; API no-store. Browser/file tải xuống do người dùng giữ không thể
bị server thu hồi. Bản báo cáo nghiên cứu ngoài thư mục job được giữ để tái lập.

## Chạy

Chuẩn bị Python/Node, pinned weights và FFmpeg theo README và tài liệu model.
YuNet/Xception/SigLIP lớn không nằm trong Git; regional heads nhỏ có trong artifacts.
Không tự động tải model hoặc gọi dịch vụ AI từ xa khi phân tích.

Chạy `npm --prefix frontend ci`, `npm --prefix frontend run build`, rồi
`scripts/Start-DeepShield.ps1` (hoặc Open-DeepShield.cmd), mở `http://127.0.0.1:8000`.
Bản đang chạy để kiểm tra trong phiên này dùng `http://127.0.0.1:8021`.

Khi phát triển riêng frontend: `npm --prefix frontend run dev`. Vite proxy `/api`
và `/health` tới `http://127.0.0.1:8000`. Có thể đặt `DEEPSHIELD_API_URL` trước khi
chạy Vite để đổi backend, ví dụ sang8021. Proxy giữ request cùng origin; không mở
CORS tùy ý hoặc đổi kiểm tra origin của backend. Đây là demo local một worker,
chưa phải triển khai Internet nhiều người dùng có xác thực và quota.

## Bằng chứng đã chạy

`python scripts/verify_media_flow.py --output outputs/media-flow-NEW` chạy API
thật với checkpoint cục bộ. Bản lần này ở `outputs/media-flow-integration-20261202/`:

- Cùng một ảnh, tác vụ AI chạy SigLIP và tác vụ ghép mặt chạy Xception; cả hai có
  Grad-CAM. Nhánh AI kiểm tra không nạp model không liên quan.
- Video `fake_001`: điểm0,720566,15 frame chấm được, peak7giây; điểm video khớp
  trung bình frame. PreviewMP4, crop và heatmap có sẵn.
- Ảnh hỏng: DECODE_ERROR, không có dự đoán. Tổ hợp sai video+AI nhận422.
- Input gốc được xóa; xóa job thành công, GET tiếp theo404, thư mục runtime rỗng.
- Kiểm tra trực tiếp trên browser: selector và cả hai luồng ảnh; video có timeline/
  heatmap, bấm00:07 thì video currentTime=7, paused=true, readyState=4.
- Vite dev proxy: GET `/health` qua5173 đúng capability; POST từ origin5173 tới
  `/api/jobs` được backend kiểm tra và trả422 đúng tổ hợp sai, không lỗi CORS/origin.
- **206 tests đạt**, frontend build đạt, `git diff --check` đạt.

Đây là kiểm tra tích hợp, không phải đo accuracy mới. Mẫu có nhãn nguồn REAL vẫn
nhận AI score0,9965 ở SigLIP, còn face score0,149 ở Xception: hai nhánh giải quyết
hai câu hỏi khác nhau và SigLIP vẫn có nghi báo nhầm. Không xem việc request chạy
thành công là bằng chứng model đáng tin cậy. Chưa có test độc lập/calibration.

## Hoàn thiện kết nối — 03/12/2026

Frontend hiện dùng chung `mediaApi.js` cho upload, lấy trạng thái, xóa job và yêu
cầu giải thích. Giữ đúng tên file Unicode/ký tự query; video luôn gọi tác vụ ghép
mặt dù trước đó đã chọn ảnh AI. API lỗi hoặc response thiếu mã job/result sẽ được
báo lỗi thay vì hiển thị kết quả thành công. Xóa job hết hạn được xử lý idempotent.
Yêu cầu OpenAI cần consent=true ở cả client và server; frontend chỉ gửi consent
và ID job, server tự lấy/giới hạn dữ liệu từ kết quả local.

Kiểm thử mới: **219 backend tests**, **8 frontend tests**, build đạt. Đã chạy lại
model thật trên ảnh AI, ảnh ghép mặt và video; video15 frame có score0,720566,
peak7giây, preview và Grad-CAM. Ảnh hỏng không trả prediction. Mỗi tác vụ thành
công đều kiểm tra endpoint giải thích/caching và score không đổi bằng provider
mock. Đợt này không gọi OpenAI tính phí; kiểm tra kết nối OpenAI thật bằng số liệu
giả lập trước đó đã thành công, không phải kiểm định ảnh/video từ OpenAI.

Script `verify_media_flow.py` có `--image`, `--video` để đọc media từ thư mục khác,
bao gồm bản sao lưu sau khi chuyển dự án sang ổD; `--mock-explanations` kiểm tra
endpoint mà không gọi provider thật. Báo cáo ở
`docs/validation/full-media-integration-20261203.json`. Server8000 đã xác nhận
phục vụ đúng bundle frontend mới. Chưa kiểm tra lại giao diện bằng browser trong
lần thay đổi API client này; các kiểm tra browser trước đó được ghi riêng bên trên.
Model, ngưỡng, privacy và giới hạn accuracy giữ nguyên; đây không phải test độc lập.
