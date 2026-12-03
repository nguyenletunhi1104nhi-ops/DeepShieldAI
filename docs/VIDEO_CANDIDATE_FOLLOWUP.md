# Kiểm tra ứng viên với đủ sampling và đối chứng CRF20 — 03/12/2026

Đã hoàn tất kiểm tra tiếp theo, giữ nguyên model web và cả ba checkpoint
ứng viên toàn mặt có augmentation. Không train lại, không chọn lại seed,
checkpoint hoặc ngưỡng trong đợt này. Dữ liệu vẫn là 5 cặp validation đã quan
sát, không phải test độc lập.

## Đánh giá đủ frame theo cấu hình web

10 video, tổng **148 frame hợp lệ**, 11–16 frame/video, coverage 100% trong
bộ này. Chuẩn hóa H264/24fps/max720/CRF20, lấy mẫu 1 fps tối đa 30 frame,
YuNet và hình học crop/ROI giống web. Đã chạy lại preprocessing trên cả 10
video và xác minh pixel crop, ROI, timestamp khớp manifest.

Để tiết kiệm CPU, encoder được replay từ cache có kiểm tra hash model,
manifest, config, định nghĩa ROI, phiên bản PyTorch và thứ tự feature. 40
frame của pilot cũng được đối chiếu feature với cache trong sai số 1e-5.
Điểm model hiện tại khớp lần đánh giá luồng video trước với sai số tối đa
**6,51e-8**. Đây là replay theo sampling/preprocessing của web, không phải
kiểm tra latency HTTP hay chạy lại encoder cho toàn bộ 148 frame.

| Chỉ số | Model web hiện tại | Ứng viên toàn mặt có augmentation |
|---|---:|---:|
| Đúng nhị phân tại 0,50 | 6/10 | 7/10 |
| ROC-AUC | 0,72 | 0,84 |
| FAKE đúng tại 0,50 | 3/5 | 2/5 |
| REAL đúng tại 0,50 | 3/5 | 5/5 |
| Cảnh báo FAKE tại 0,70 | 1/5 | 0/5 |
| REAL bị cảnh báo FAKE tại 0,70 | 0/5 | 0/5 |
| UNCERTAIN | 7/10 | 8/10 |

Ứng viên giảm báo nhầm nhị phân nhưng giảm recall FAKE. Cả 5 video FAKE đều
UNCERTAIN ở ngưỡng hiển thị. 7/10 không đủ để tuyên bố model tốt hơn: tăng
chỉ một video, tập validation nhỏ và đã được dùng chọn checkpoint trước đó.
Kết quả 8/10 của pilot 4 frame giảm còn 7/10 khi lấy đủ frame. Không so các
sampling khác nhau như một cải thiện train mới.

## Tách encode thêm, mức nén và giảm độ phân giải

Đối chứng dùng đúng 4 frame/crop cố định của pilot, cùng cả REAL và FAKE.
Bổ sung encode CRF20 nguyên độ phân giải với cùng libx264/veryfast/yuv420p
và cùng số lần encode như biến thể giảm độ phân giải. Vì vậy có thể so
CRF20 nguyên kích thước với CRF20 giảm rồi phục hồi kích thước.

| Điều kiện | Model hiện tại: đúng /10 | Ứng viên: đúng /10 |
|---|---:|---:|
| Chuẩn hóa gốc | 7 | 8 |
| Encode thêm CRF20, giữ kích thước | 7 | 8 |
| Encode thêm CRF32, giữ kích thước | 5 | 6 |
| Giảm độ phân giải + encode thêm CRF20 | 5 | 7 |

Số đúng giữ nguyên không đồng nghĩa dự đoán từng video giữ nguyên:

| Đối chứng | Model hiện tại: đổi quyết định tại 0,50 | Ứng viên: đổi quyết định tại 0,50 |
|---|---:|---:|
| Gốc → encode thêm CRF20 | 2/10 | 2/10 |
| CRF20 nguyên kích thước → CRF20 giảm/phục hồi kích thước | 4/10 | 3/10 |
| CRF20 → CRF32 nguyên kích thước | 4/10 | 4/10 |

Với model hiện tại, thay đổi điểm tuyệt đối trung bình do giảm/phục hồi kích
thước ở cùng CRF20 là **0,1197**; ứng viên **0,0581**. Ứng viên ít đổi điểm
hơn ở phép biến đổi này nhưng vẫn đổi 3/10 quyết định nhị phân. Nó cũng vẫn
nhạy với mức nén: CRF20 → CRF32 đổi 4/10 quyết định ở cả hai model.

Đối chứng chỉ xác định ảnh hưởng của các thiết lập xử lý đã chọn trên các
crop cố định. Nó không xóa lịch sử codec/công cụ, không chứng minh model chỉ
học dấu vết encode, chưa đo redetection/coverage trên video đã nén và không
chứng minh khả năng tổng quát trên người/nguồn mới.

## Quyết định

**Không thay model web, không hạ ngưỡng để tạo thêm cảnh báo.** Ứng viên có
tín hiệu xếp hạng tốt hơn trong đợt này, nhưng chưa đáp ứng mục tiêu cảnh báo
FAKE và chưa được kiểm thử trên nguồn mới. Bộ test vẫn trống; reserve 14
video chưa độc lập với dữ liệu phát triển.

Bước phát triển tiếp theo cần dữ liệu đa dạng hơn theo người, phiên quay,
ảnh nguồn ghép và lịch sử xuất video, có nhãn/nguồn rõ ràng. Khi chưa có dữ
liệu mới, các thử nghiệm tiếp theo chỉ là nghiên cứu trên development,
không đủ cơ sở quảng bá accuracy hoặc hiệu chỉnh điểm thành xác suất.

## Tái hiện và bằng chứng

- [Báo cáo JSON](validation/video-candidate-followup-20261203.json): metric,
  đối chứng từng video và giới hạn.
- Output `outputs/video-candidate-followup-20261203`: frozen plan/hash,
  predictions, pixel/cache verification, feature CRF20 và summary.
- **226 backend tests đạt**, gồm 3 test mới cho ensemble và điều kiện so sánh;
  đây là kiểm thử kỹ thuật, không phải 226 mẫu đánh giá accuracy.

```powershell
$env:DEEPSHIELD_FFMPEG = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
.\.venv\Scripts\python.exe scripts/verify_video_candidate.py `
  --archive 'D:\Dự án cá nhân\DeepShieldAI-cu-20261203-001019-5c91e4e4' `
  --pilot outputs/controlled-video-pilot-20261203 `
  --output outputs/video-candidate-followup-20261203
```

Script yêu cầu output mới; dùng tên thư mục mới khi chạy lại. Không ghi đè
checkpoint, dữ liệu archive hoặc cấu hình deployment. Không gửi video/ảnh
hay gọi OpenAI trong đợt đánh giá này.
