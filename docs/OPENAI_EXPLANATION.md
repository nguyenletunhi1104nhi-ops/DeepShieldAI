# OpenAI giải thích kết quả — 02/12/2026

Nguồn dự án hiện đặt tại `D:/Dự án cá nhân/DeepShieldAI`.

## Mở ứng dụng và nhập key

Nhấp đúp `Open-DeepShield-OpenAI.cmd` trong thư mục dự án. Cửa sổ PowerShell yêu
cầu nhập API key có che ký tự; key chỉ đặt vào biến môi trường của phiên chạy,
không ghi vào code, file, lịch sử lệnh hoặc Git. Không gửi key vào chat.
Sau khi server khởi động, mở http://127.0.0.1:8000 và giữ cửa sổ đó chạy.
Nếu cổng8000 đã được ứng dụng khác dùng, mở PowerShell tại dự án và chạy:

```powershell
.\scripts\Start-DeepShield.ps1 -EnableOpenAI -Port 8022
```

Sau đó mở http://127.0.0.1:8022. File `.env` không tự được đọc; cách khởi động này
nhận key bằng prompt hoặc biến môi trường có sẵn. Đổi key/model cần khởi động
lại backend và tải lại trang. Không đặt key trong biến `VITE_*` hoặc frontend.

## Cách dùng

1. Phân tích ảnh/video bằng model cục bộ như trước.
2. Mở phần **AI giải thích kết quả · OpenAI**.
3. Đọc thông tin gửi dữ liệu/phí; đánh dấu đồng ý rồi bấm **AI giải thích kết quả**.
4. Lời giải thích hiện bên cạnh kết quả; không đổi điểm/nhãn/ngưỡng hoặc model.

Chỉ gửi mục tiêu phân tích, nhãn/điểm model, ngưỡng, số frame/độ phủ và tối đa5
mốc thời gian tương đối kèm điểm. Không gửi tên file, đường dẫn, request_id,
ảnh/video, thumbnail, heatmap, embedding khuôn mặt hoặc nội dung người dùng tự nhập.
OpenAI chưa xem nội dung gốc; lời giải thích không phải phép xác minh thứ hai.
Nó vẫn có thể diễn giải sai hoặc tạo nội dung không chính xác.

## Cấu hình và API

Backend gọi trực tiếp Responses API ở https://api.openai.com/v1/responses,
model mặc định `gpt-4.1-mini`, có thể đặt `OPENAI_MODEL` ở backend. Cần quyền model
và Billing/quota phù hợp trên tài khoản. Request giới hạn650 output tokens,
25giây, không tự retry, `store:false`. Không hỗ trợ base URL bên thứ ba.
`/health` chỉ báo key có tồn tại, không chứng minh key/quota hợp lệ và không gọi OpenAI.

`POST /api/jobs/{id}/explanation` nhận JSON `{"consent":true}`; chỉ nhận job đã
phân tích thành công. Không chấp nhận prompt tự do hoặc client tự gửi điểm thay
cho result trên server. Thiếu đồng ý bị từ chối trước gọi mạng. Một request đang
chạy trên toàn server, tối đa3 lần thử mỗi job. Lời giải thích thành công được
cache theo job; bấm/gọi lại trả cache, không phát sinh thêm lần gọi OpenAI.

Lỗi thiếu key/key sai/model không được phép/quota/timeout được diễn đạt an toàn,
không trả raw response của provider và không làm mất kết quả local. Xóa/TTL job
xóa cache; xóa trong lúc gọi sẽ bỏ phản hồi khi về. Không thể thu hồi tóm tắt đã
truyền đến OpenAI hoặc hoàn phí request đang chạy. Bản tải JSON có thể kèm lời
giải thích khi người dùng chọn xuất; trình duyệt/file người dùng giữ nằm ngoài TTL server.

## Dữ liệu và kiểm thử

Request dùng `store:false` để không yêu cầu lưu response làm application state;
điều này không đồng nghĩa Zero Data Retention. Theo tài liệu OpenAI, mặc định dữ
liệu API không dùng train trừ khi opt-in; abuse monitoring logs có thể được giữ
tới30ngày hoặc lâu hơn trong các trường hợp quy định. Xem nguồn chính thức:
https://developers.openai.com/api/docs/guides/your-data

Đã kiểm thử bằng mock transport và explainer giả lập: whitelist payload, host
chính thức, consent, cache, giữ nguyên prediction, xóa trong khi in-flight,
key/quota lỗi, không retry và giới hạn số lần gọi. Không dùng key thật hoặc gọi
API tính phí trong các kiểm thử này. Chỉ có thể xác minh kết nối tài khoản thật
sau khi người dùng nhập key và chủ động bấm nút trên web.

Tạo key không đồng nghĩa server đang nhận key. Nếu web báo chưa cấu hình, chạy
lại đúng file khởi động có OpenAI và mở đúng cổng. Không cần dán key cho trợ lý.

## Vị trí dữ liệu dự án

Code, frontend build, model pretrained cục bộ và ba head regional đã được chép
sang ổD; Git của thư mục đích được giữ và fast-forward từ origin/main. Bản nguồn
cũ vẫn ở OneDrive. Chưa chép dataset ảnh/video gốc hoặc toàn bộ outputs thí nghiệm;
muốn chạy lại train/benchmark cần chỉ đúng dữ liệu hoặc chuyển thêm riêng sau này.
Không chép file secret. Model và môi trường chạy cục bộ vẫn được Git ignore.

Kiểm chứng sau chuyển thư mục: **219 tests đạt** và frontend build đạt tại ổD.
Đã sửa PNG export để hỗ trợ Unicode và nạp ONNX qua buffer; kiểm tra YuNet cho
kết quả giống hệt loader cũ, video đường dẫn có dấu giải mã được. Chi tiết ở
`docs/validation/openai-explanation-destination-20261202.json`.
