# Bản demo cho hạn 21:00 ngày 03/12/2026

Đối chứng hoàn tất lúc **2026-12-03T18:56:04.029458+07:00** (thời điểm chính xác xem `finished_at`
trong báo cáo JSON). **Không thay model web**: train kết hợp bộ tự quay và SDFVD
chưa cải thiện khả năng đưa cảnh báo với ngưỡng hiện tại. Không đạt mục tiêu
TPR ≥80%, FPR ≤5%, chưa kết luận ≤30%. Không tuyên bố accuracy cao trên video mới.

## Đã thử và kết quả

Nguồn duy nhất cho bảng dưới: [report gốc](validation/joint-heads-deadline-20261203.json),
`ensembles`. Tất cả là **validation development đã từng quan sát**, không phải test
độc lập. Mỗi hàng là ensemble ba seed 42/43/44; mỗi video có một điểm trung bình
từ các crop đã lưu. Các mẫu này chưa đi qua kiểm tra chất lượng video của web
trong lượt đối chứng cache này.

| Model/cách train | Validation | Đúng nhị phân (.5) | FAKE cảnh báo / tổng FAKE (≥.7) | REAL báo nhầm / tổng REAL (≥.7) | UNCERTAIN | AUC |
|---|---|---:|---:|---:|---:|---:|
| Web hiện tại, mắt+miệng | Tự quay | 6/10 | 1/5 | 0/5 | 7/10 | .72 |
| Toàn mặt, chỉ tự quay | Tự quay | 7/10 | 0/5 | 0/5 | 4/10 | .92 |
| Toàn mặt, kết hợp | Tự quay | 7/10 | 0/5 | 0/5 | 10/10 | .72 |
| Mắt+miệng, chỉ tự quay | Tự quay | 6/10 | 1/5 | 0/5 | 7/10 | .68 |
| Mắt+miệng, kết hợp | Tự quay | 7/10 | 0/5 | 0/5 | 10/10 | .76 |
| Web hiện tại, mắt+miệng | SDFVD | 14/22 | 1/11 | 2/11 | 12/22 | 72/121 |
| Toàn mặt, chỉ tự quay | SDFVD | 9/22 | 6/11 | 7/11 | 8/22 | 52/121 |
| Toàn mặt, kết hợp | SDFVD | 15/22 | 0/11 | 0/11 | 22/22 | 74/121 |
| Mắt+miệng, chỉ tự quay | SDFVD | 9/22 | 5/11 | 4/11 | 13/22 | 54/121 |
| Mắt+miệng, kết hợp | SDFVD | 15/22 | 0/11 | 0/11 | 21/22 | 83/121 |

FPR trong bảng dùng ngưỡng **cảnh báo .7**; FPR nhị phân .5, confusion matrix và
điểm từng video có trong JSON. Không được dùng accuracy nhị phân để mô tả chất
lượng cảnh báo. Ví dụ toàn mặt chỉ train tự quay tuy có AUC .92 trên 10 video,
nhưng không cảnh báo được FAKE nào; sang SDFVD, cả 11 REAL đều sai nhị phân.
Đó là kết quả xấu, không phải ứng viên thay thế tốt.

## Cách thực hiện và giới hạn

Lệnh: `python scripts/train_joint_cached_heads.py --archive ARCHIVE --output OUTPUT_MOI`.
`ARCHIVE` là bản lưu dữ liệu cục bộ ngoài Git; không chứa đường dẫn cá nhân trong báo cáo.

- Train: bộ tự quay 18 video/289 crop; SDFVD 84 video/317 crop.
- Validation: tự quay 10 video/148 crop; SDFVD 22 video/83 crop.
- Xception đóng băng, vector toàn mặt 2048 chiều hoặc mắt+miệng 4096 chiều;
  chỉ train lớp Linear hai nhãn REAL=0/FAKE=1. Đây không phải fine-tune toàn backbone.
- Kiểm tra SHA256 manifest, encoder contract, thứ tự cache và byte ảnh RGB;
  không có trùng hash nguồn/crop qua split/domain được đọc. Điều này **không chứng minh**
  không trùng người hoặc ảnh nguồn ghép; phần đó chưa xác minh được.
- Cân bằng domain → class → video → frame trong loss và thống kê chuẩn hóa train.
  Không dùng validation để tính mean/std.
- 12 head: hai nhánh × hai chế độ train × ba seed; AdamW lr .001,
  weight decay .01, tối đa 40 epoch, patience 8; có xét epoch 0.
- Chỉ tự quay: chọn checkpoint theo validation tự quay. Kết hợp: chọn theo
  balanced accuracy trung bình hai validation domain tại .5, hòa thì log loss thấp hơn.
  Vì cả tập train và tiêu chí chọn thay đổi, đây không cô lập riêng tác động thêm dữ liệu.
- Giữ ngưỡng .3/.7 và .5; không hiệu chỉnh ngưỡng trên các kết quả này.
- Có một head kết hợp chọn **epoch 0**. Tất cả 12 checkpoint đã lưu/nạp lại
  strict và đối chiếu logits đúng bằng nhau. SHA256/kích thước/epoch trong JSON.
- Chạy CPU, Torch 2.9.1+cpu. Tổng kiểm tra cache và train head khoảng 8 giây;
  xem giá trị đầy đủ `elapsed_seconds`. Không bao gồm chi phí trích đặc trưng trước đây.
  Không dùng GPU, không tải dataset mới, không dùng sáu video mới để chỉnh model.
- Không có test độc lập hay CI hợp lệ mới. Số REAL nhỏ không đủ xác nhận FPR 5%.
  Quyền sử dụng dữ liệu vẫn theo các giới hạn trong STATUS và THIRD_PARTY_NOTICES.

Checkpoint mới chỉ nằm ở `outputs/joint-heads-final-20261203/` ngoài Git, chưa phát hành.
Manifest và ba head model web được giữ nguyên. Sai sót trong lượt chạy: lần đầu thiếu
tzdata; lần kế tiếp đọc sai lớp bọc `state_dict` của head đang chạy. Đã sửa, chạy lại
toàn bộ đối chứng và kiểm tra strict reload; báo cáo công bố thuộc lần chạy thành công.

## Kiểm tra phần mềm và demo

Nguồn: [biên bản kiểm tra](validation/deadline-demo-check-20261203.json).

| Kiểm tra chạy lại | Kết quả |
|---|---|
| Backend `python -m pytest -q` | 247 đạt, 0 lỗi, 0 bỏ qua; 16.99 giây; 1 cảnh báo deprecation Starlette/AnyIO |
| Frontend `npm --prefix frontend test` | 8 đạt, 0 lỗi, 0 bỏ qua; 204.365 ms |
| `npm --prefix frontend run build` | Thành công; 1.07 giây |
| HTTP trang chủ và health | 200; model video regional, CPU |
| Upload REAL cũ → kết quả → Grad-CAM → preview → xóa | Thành công; UNCERTAIN, score .37258550307305993; 15 frame |
| Upload FAKE cũ → kết quả → Grad-CAM → preview → xóa | Thành công; FAKE, score .7205660382906596; 15 frame |
| Upload crop mặt cũ, chọn dấu hiệu ghép mặt → Grad-CAM → xóa | Thành công; REAL, score .11728949844837189 |

Ba job đã xóa và kiểm tra trả 404. Preview hai video trả 200, Grad-CAM AVAILABLE.
Sau smoke check, đã khởi động lại bằng `scripts/Start-DeepShield-Env.ps1` và xác nhận
health báo `openai_explanation_configured=true`; model nạp lazy khi nhận job.
Không gọi OpenAI. Thời gian HTTP từng job lần lượt 17.141187200000786,
11.885285900000781 và 3.135745499999757 giây; đây là smoke check, có thể bị ảnh hưởng
bởi test chạy đồng thời, không phải benchmark tốc độ chuẩn. Giới hạn TTL/crash vẫn
theo STATUS. **Chưa kiểm tra trực quan trình duyệt trong lượt này.**

Script tái hiện: `python scripts/smoke_local_demo.py --real-video REAL_CU.mp4 --fake-video FAKE_CU.mp4 --face-image CROP_CU.png --output outputs/smoke.json`.
Script gửi media lên API **localhost**, không gửi OpenAI; không lưu media, đường dẫn
đầu vào hay payload ảnh vào báo cáo. Những mẫu này đã được quan sát, không tính
ba kết quả demo là đánh giá accuracy mới.

Để trình diễn: chạy `scripts/Start-DeepShield.ps1` (hoặc
`scripts/Start-DeepShield-Env.ps1` nếu muốn nạp key từ `.env`), mở `http://127.0.0.1:8000`,
chọn đúng tác vụ **dấu hiệu ghép/thay mặt**. Giới thiệu rõ đây là demo nghiên cứu,
cho xem cả kết quả UNCERTAIN và lỗi phân loại trong bảng. Heatmap là giải thích
phản ứng model, không phải mặt nạ giả mạo đã được xác nhận; điểm không phải xác suất
đã hiệu chỉnh. Không xác minh danh tính, liveness hoặc kết luận người trong video giả danh.

Sau hạn demo, ưu tiên dữ liệu mới có nguồn/nhãn/quyền rõ và test tách người/nguồn.
Các kết quả hiện tại không cung cấp cơ sở để hứa tăng độ chính xác bằng train thêm
trên đúng bộ cũ hoặc bằng phần giải thích OpenAI.
