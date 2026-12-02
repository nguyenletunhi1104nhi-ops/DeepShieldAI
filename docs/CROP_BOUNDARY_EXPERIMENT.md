# Đối chứng crop sát biên trên hướng toàn mặt

## Kết quả thực chạy ngày 28/11/2026

Đã đối chiếu 22 video / 83 mẫu có mặt. Cả 83 crop tham chiếu tái dựng khớp pixel
với baseline cũ. Có 30 crop đổi pixel, 13 crop cần giảm lề cho vừa ảnh;
không có frame bị cắt mặt hoặc video mất điều kiện phân tích.

| Crop, cùng pretrained checkpoint | Binary đúng / 22 | Video log loss |
|---|---:|---:|
| Reflection hiện tại | 13/22 | 0,749140 |
| Dịch khung vào trong ảnh | 13/22 | 0,777467 |

Ở ngưỡng 0,30/0,70, chỉ một kết luận đổi: video REAL `v24` từ REAL sang UNCERTAIN.
FAKE vẫn có 1 cảnh báo, 5 bỏ sót rõ và 5 chưa đủ căn cứ trên 11 video.
Việc loại reflection làm ảnh biên sạch hơn về hình học nhưng chưa cải thiện
khả năng phát hiện với checkpoint này. Giữ crop mặc định hiện tại cho pilot fine-tune
toàn mặt, không tự đổi web theo kết quả ảnh minh họa.

Mọi PNG đối chiếu đã được kiểm tra RGB/kích thước/hash; ảnh shift không dùng padding
và giữ ≥99,9% bbox mặt đang nhìn thấy. Thời gian ablation khoảng 153,94 giây trên CPU.

[Summary](validation/crop-boundary-sdfvd-val-v1-summary.json) ·
[Kiểm chứng](validation/crop-boundary-sdfvd-val-v1-verification.json).

## Mục đích

Kiểm tra thay đổi cách xử lý biên trước khi fine-tune thêm backbone. Phép thử giữ
nguyên checkpoint pretrained, detector đã ghi nhận, timestamp, ngưỡng 0,30/0,70,
lấy mẫu 1 fps và cách tổng hợp trung bình. Không train thêm hoặc tự đổi model web.

Input là 83 crop có mặt từ **22 video validation phát triển SDFVD** đã chốt trước đó,
gồm 11 video REAL và 11 FAKE theo nhãn tác giả. Dữ liệu này đã được quan sát;
không phải tập test cuối độc lập.

## Hai cách crop

`backend/app/services/crop_boundary.py` cung cấp phép render theo bbox crop đã lưu:

- `reflect`: tái dựng đúng crop square + reflection padding đang dùng trên web.
- `shift_inside`: dịch khung vuông vào trong ảnh để dùng pixel nguồn thật.
  Nếu cạnh crop lớn hơn cạnh ngắn của ảnh, giảm cạnh vuông cho vừa ảnh và ghi
  `context_reduced=True`. Lề thực tế khi đó có thể nhỏ hơn mức 20% yêu cầu.

Phương án mới cần giữ ít nhất 99,9% diện tích bbox mặt đang nhìn thấy trong ảnh.
Nếu không thể giữ mặt bằng một khung vuông nằm trong ảnh, ghi `FACE_WOULD_BE_CUT`;
không cắt mất mặt hoặc quay lại padding một cách im lặng. Đây là kiểm tra theo bbox,
không khẳng định đã khôi phục được phần mặt vốn nằm ngoài khung hình nguồn.

Resize vẫn cubic về 256×256 RGB, normalize `(x/255-.5)/.5` như checkpoint gốc.
Những crop nằm trọn trong ảnh và không cần thay đổi phải giữ nguyên pixel.

## Kiểm chứng đối chứng

Mỗi video được chuẩn hóa lại với cùng cấu hình FFmpeg đã cố định. Không dò khuôn mặt lại.
Tại đúng frame đã lưu, tái dựng crop `reflect` và yêu cầu pixel bằng chính PNG baseline cũ.
Nếu không khớp thì dừng phép thử, không coi hai bên là cùng đầu vào để so sánh.

Với crop mới khác pixel, chấm cặp cũ/mới trong cùng batch bằng cùng checkpoint;
đối chiếu score cũ với score baseline đã lưu trong dung sai float32.
Với crop không đổi pixel, tái sử dụng score baseline cho cả hai bên.
Chuẩn hóa dữ liệu, tensor và trọng số không đổi; dùng channels-last để chạy CPU.

Video mới chỉ có điểm nếu vẫn đạt coverage ≥50%; frame thiếu dữ liệu được tính
theo tổng số mẫu kỳ vọng cũ. Báo cả kết quả trên mọi đầu vào và metrics trên
nhóm video đủ điều kiện chung, tránh bỏ mẫu khó khỏi mẫu số mà không ghi nhận.

## Artifact và tái lập

```powershell
$env:DEEPSHIELD_FFMPEG = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
.\.venv\Scripts\python.exe scripts/compare_crop_boundaries.py --output outputs/crop-boundary-sdfvd-val-new-run
.\.venv\Scripts\python.exe -m pytest -q tests/test_crop_boundary.py
```

Output phải mới. Run hiện tại: `outputs/crop-boundary-sdfvd-val-v1`, gồm:

- `config.json`: hash checkpoint/manifest và điều kiện đối chứng.
- `frames.jsonl`, `frames.csv`: bbox cũ/mới, padding, diện tích mặt giữ lại, score và đường dẫn PNG.
- `videos.csv`: kết luận cũ/mới, coverage và các lý do frame bị loại.
- `summary.json`: metrics, mẫu số và số crop thay đổi.
- `reflect/`, `shift_inside/`: ảnh đối chiếu.
- `preview.jpg`: các cặp crop thay đổi đầu tiên, phục vụ kiểm tra hình học.

8 kiểm thử crop đạt: tái dựng contract cũ, ảnh nội biên giữ nguyên, dịch không thêm
padding, giảm lề khi mặt vẫn vừa, từ chối cắt mặt và các trường hợp hình học không hợp lệ.

Phép thử chỉ đo ảnh hưởng lên checkpoint cũ. Nó chưa đo chất lượng sau khi train
lại trên crop mới; không dùng ảnh sạch hơn bằng mắt làm bằng chứng detector chính xác hơn.
