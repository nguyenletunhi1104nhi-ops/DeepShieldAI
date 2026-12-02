# Thử nghiệm căn chỉnh khuôn mặt — 28/11/2026

## Mục đích và nguồn phương pháp

So sánh crop vuông hiện tại với căn chỉnh similarity 5 điểm trước cùng checkpoint
Xception. Đây là thay đổi preprocessing, không thay weights hoặc ngưỡng.

Biến thể `yunet_5pt` tham khảo hình học đích của
[DeepfakeBench v1.0.1 preprocessing/preprocess.py](https://github.com/SCLBD/DeepfakeBench/blob/v1.0.1/preprocessing/preprocess.py),
phần `extract_aligned_face_dlib`/`img_align_crop`. Dự án dùng YuNet thay cho dlib nên
vị trí landmarks không giống pipeline training; không gọi là tái hiện chính xác.
Hệ số scale 1,3 của template alignment này không phải cùng phép biến đổi với
margin 0,2 mỗi phía của crop vuông (cạnh bằng 1,4 lần cạnh bbox).

Bài Rössler et al., *FaceForensics++: Learning to Detect Manipulated Facial Images*,
ICCV 2019, chỉ dùng làm tài liệu tham khảo cách làm theo yêu cầu người dùng:

- §4.2, trang 5–6/Figure 5: theo dõi mặt, trích vùng mặt, đưa vào classifier.
- §4, trang 5: tách train/validation/test trước khi đánh giá; không chia frame
  cùng video qua các tập trong quy trình của dự án.
- §4.2.2, trang 7: lựa chọn checkpoint dựa trên validation.
- §3, trang 5 và §5, trang 8: xem xét ảnh hưởng của nén/resize và điều kiện khác dữ liệu train.

Đây không phải yêu cầu tái hiện toàn bộ nghiên cứu, lịch training hay số liệu công bố.
Xception/weights DeepfakeBench hiện tại và kết quả thực nghiệm riêng của dự án được giữ rõ nguồn.
Bài 2019 không phải nguồn của thuật toán similarity 5 điểm đang thử. Quy tắc benchmark
trang 8 gán fake khi tracking lỗi không được áp dụng vào web; dự án trả thiếu dữ liệu.

## Code và cách dùng

- `face_alignment.py`: nghiệm similarity bằng SVD, không reflection; inverse affine,
  sai số fit và tỷ lệ border; warp linear/border đen theo hình học tham khảo.
- `PreprocessConfig(alignment='yunet_5pt')` hoặc `XceptionDetector(alignment='yunet_5pt')`.
- Thiếu/không hợp lệ landmarks → INVALID_LANDMARKS, không âm thầm quay về crop cũ
  hoặc gọi classifier. Pipeline ảnh/video trả label/score null khi thiếu dữ liệu.
- JSON có alignment_mode để phân biệt hai biến thể.
- Web có thể bật thử qua `DEEPSHIELD_ALIGNMENT=yunet_5pt` trước khi khởi động lại server.
  Mặc định vẫn là square vì chưa chứng minh cải thiện.

```powershell
.\.venv\Scripts\python.exe -m backend.predict_cli image --input input.jpg --alignment yunet_5pt --output outputs/aligned-image.json
$env:DEEPSHIELD_FFMPEG = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
.\.venv\Scripts\python.exe scripts/compare_alignment.py --dataset data/raw --output outputs/alignment-new-run
```

## Kết quả thực chạy

59 test đạt, gồm hình học đã biết, transform ngược, RGB/tensor, config sai,
landmarks thiếu/suy biến và bảo đảm không inference/fallback trên alignment lỗi.

Thử 6 clip chẩn đoán, 6 frame/clip, cùng video đã chuẩn hóa, chỉ số frame,
detections, checkpoint và ngưỡng; tổng thời gian 94,39 giây. Các clip đã xem trước
và thuộc nguồn FF++ có overlap nên không gọi là validation hoặc test độc lập.

| ID | Nhãn nguồn | Square | YuNet 5 điểm | Nhãn diagnostic cũ → mới |
|---|---|---:|---:|---|
| real_001 | REAL | 0,121 | 0,305 | REAL → UNCERTAIN |
| real_009 | REAL | 0,218 | 0,279 | REAL → REAL |
| real_010 | REAL | 0,285 | 0,394 | REAL → UNCERTAIN |
| fake_001 | FAKE | 0,738 | 0,869 | FAKE → FAKE |
| fake_008 | FAKE | 0,446 | 0,688 | UNCERTAIN → UNCERTAIN |
| fake_014 | FAKE | 0,123 | 0,225 | REAL → REAL |

Điểm tăng ở cả sáu clip; hai clip nguồn REAL mất kết luận chắc chắn, trường hợp
fake_014 vẫn bị bỏ sót. Không thể kết luận alignment tốt hơn từ phép thử này.
Giữ biến thể ở chế độ thử nghiệm, cần đối chiếu landmarks gốc và dữ liệu validation
phù hợp trước khi chọn mặc định hoặc hiệu chỉnh ngưỡng. Không tăng fps/thay aggregation cùng đợt này.

[Bằng chứng từng frame](validation/alignment-ablation-v1.json).
