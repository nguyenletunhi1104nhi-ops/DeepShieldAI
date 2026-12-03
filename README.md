# DeepShieldAI

MVP nghiên cứu phát hiện **dấu hiệu ghép/thay mặt trong ảnh và video**.
React + FastAPI chạy local; có nhánh phân biệt ảnh AI riêng và phần giải thích
kết quả tùy chọn qua OpenAI.

**[STATUS — báo cáo cho reviewer](docs/PROJECT_STATUS_FOR_REVIEW.md)** ghi nguồn
số liệu, checkpoint, dữ liệu, giới hạn và các phần chưa kiểm chứng.

[Đối chứng và kiểm tra demo 03/12](docs/DEMO_DEADLINE_20261203.md): đã thử train
kết hợp dữ liệu cũ; chưa cải thiện cảnh báo nên giữ model web hiện tại.

## Trạng thái

- Video mặc định: Xception trích đặc trưng mắt/miệng, trung bình ba head đã train.
- Ảnh: chọn riêng dấu hiệu ghép mặt hoặc ảnh AI (SigLIP).
- Có timestamp, preview, Grad-CAM và xuất CSV/JSON.
- Chưa có test độc lập đã duyệt. Trên 10 video validation đã quan sát, model
  video đúng nhị phân 6/10; tại ngưỡng cảnh báo 0,70 chỉ cảnh báo 1/5 FAKE và
  có 7/10 UNCERTAIN. Đây không phải accuracy tổng quát.
- Nhánh ảnh AI đúng 54/100 ảnh REAL/StyleGAN đã quan sát; còn nhiều lỗi.
- Điểm chưa hiệu chỉnh thành xác suất. Không xác minh danh tính, liveness,
  camera gốc hoặc khẳng định ai đang giả danh ai.

Nguồn: [đánh giá video](docs/VIDEO_CANDIDATE_FOLLOWUP.md),
[ảnh AI](docs/AI_IMAGE_BRANCH.md), [quy trình đánh giá](docs/RESEARCH_EVALUATION_V2.md).
[Hướng dữ liệu tiếp theo](docs/CROSS_DATASET_PLAN.md): DFDC, DF40, RLDF và bộ local có consent;
chưa có dữ liệu mới được nhận vào train/test.
Các tài liệu cũ trong `docs/` là lịch sử thí nghiệm; xem ngày và model trước khi so sánh.

## Chạy local

Yêu cầu Python 3.13, Node/npm và FFmpeg/ffprobe. Từ root repo:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe -m backend.preprocess_cli download-model
.\.venv\Scripts\python.exe -m backend.predict_cli download-model
.\scripts\Start-DeepShield.ps1
```

Mở `http://127.0.0.1:8000`. FFmpeg phải có trên PATH hoặc được cấu hình bằng
`DEEPSHIELD_FFMPEG`. Các model lớn không đi kèm Git; xem
[model/checksum](backend/models/README.md) và [cài nhánh ảnh AI](docs/AI_IMAGE_BRANCH.md).
Thiếu model trả lỗi, không tạo điểm giả.

Ảnh JPG/PNG ≤10 MiB; video MP4/MOV ≤50 MiB, ≤30 giây. Đây là demo một người dùng,
chưa có xác thực/TLS để triển khai public.

## OpenAI và dữ liệu

Suy luận và Grad-CAM chạy local. Chỉ khi đồng ý và bấm giải thích, backend mới
gửi **JSON số liệu đã giới hạn** sang OpenAI; không gửi ảnh/video/frame, tên file
hay đường dẫn. OpenAI không phải bộ xác minh thứ hai và không đổi điểm model.

Muốn bật: sao chép `.env.example` thành `.env`, nhập key chỉ trên máy, rồi chạy
`Open-DeepShield-Env.cmd`; hoặc dùng `Open-DeepShield-OpenAI.cmd` để nhập key có che.
**Không commit `.env` hoặc đặt key trong frontend.** Xem [chi tiết](docs/OPENAI_EXPLANATION.md).

Input upload được xóa khi job kết thúc; preview/result có TTL mặc định 600 giây
và có thể xóa thủ công. Xóa sau crash/lỗi filesystem chưa được bảo đảm.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest -q
npm --prefix frontend test
npm --prefix frontend run build
```

Test phần mềm không chứng minh chất lượng phát hiện. Số test của từng lượt chạy
và phương pháp đánh giá nằm trong STATUS.

## Giấy phép

Phần đóng góp DeepShieldAI áp dụng [CC BY-NC 4.0](LICENSE).
Giữ nguyên giấy phép/ghi công của thành phần bên thứ ba trong
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
LICENSE này không cấp quyền sử dụng dataset, trọng số bên ngoài hoặc consent
của người xuất hiện trong dữ liệu. Các hạn chế nguồn và trạng thái chưa xác minh vẫn áp dụng.
