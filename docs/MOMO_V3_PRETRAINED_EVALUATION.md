# Kiểm thử ZIP V3 với Xception pretrained — 01/12/2026

Đã chạy hết **142 đầu vào** trong `MoMo_Face_Dataset_V3_CustomVideos.zip`: 42 video mới và 100 ảnh giữ nguyên. Kết quả cho thấy pipeline hoạt động nhưng checkpoint pretrained chưa phân biệt tốt bộ video này. Đây là dữ liệu development đã xem trước, có tái sử dụng người/donor; không phải test độc lập và không phải bằng chứng accuracy ngoài thực tế.

## Kết quả video theo nhãn manifest

| Nhãn nguồn | Tổng | Dự đoán REAL ≤0.3 | Cảnh báo FAKE ≥0.7 | UNCERTAIN | Thiếu dữ liệu | Lỗi |
|---|---:|---:|---:|---:|---:|---:|
| Bản nguồn REAL | 21 | 0 | 12 | 8 | 1 | 0 |
| Bản ghép FAKE | 21 | 0 | 7 | 14 | 0 | 0 |

- Có điểm: **41/42 = 97,62%**. Có kết luận REAL/FAKE ở ngưỡng giao diện: **19/42 = 45,24%**, tất cả là FAKE.
- Cảnh báo đúng **7/21 bản ghép = 33,33%**; báo nhầm **12/21 bản nguồn = 57,14%**. Trong 19 cảnh báo FAKE, có 7 cảnh báo đúng theo nhãn nguồn, tương ứng 36,84%.
- Nếu ép phân loại nhị phân tại **0.5**, kể cả những điểm đang hiển thị UNCERTAIN, accuracy trên 41 video có điểm là **23/41 = 56,10%**, balanced accuracy **55,36%**.
- Ma trận nhị phân: TN=5, FP=15, FN=3, TP=18; recall FAKE 85,71%, specificity REAL 25%. Đây không phải các chỉ số cảnh báo ở ngưỡng 0.7.
- Ba bản ghép có điểm dưới 0.5 là `fake_001.mp4` (0.492090), `fake_009.mp4` (0.494207), `fake_019.mp4` (0.486427). Cả ba hiển thị UNCERTAIN, không hiển thị REAL.
- `real_013.mp4` không có điểm: chỉ 6/16 mẫu có mặt hợp lệ, coverage 37,5% dưới yêu cầu 50%. Lý do thực tế là **LOW_FACE_COVERAGE**, không phải nhánh từ chối nhiều mặt. Bản ghép tương ứng có 9/16 mẫu, coverage 56,25%, nên được chấm; không bỏ sự bất đối xứng này khỏi báo cáo.

Trong 20 cặp có điểm ở cả hai phía, chỉ **9 cặp** có điểm FAKE của bản ghép cao hơn bản nguồn. Chênh lệch trung bình `fake_score(ghép) - fake_score(nguồn)` là **−0.007744**. Trung bình điểm của các video nguồn có điểm là 0.676121, của video ghép là 0.667628. Quan sát này cho thấy khả năng tách hai nhóm còn kém; không có cơ sở chỉ hạ threshold rồi tuyên bố model đã tốt hơn.

REAL ở đây là nhãn của video tham chiếu do người dùng cung cấp, chưa được xác minh độc lập là video camera nguyên bản. Các kết luận báo nhầm/bỏ sót ở trên đều là đối chiếu với nhãn manifest, không phải xác minh danh tính hoặc tính xác thực pháp chứng.

## Kết quả ảnh legacy — báo riêng

| Nhãn nguồn | Tổng | REAL | FAKE | UNCERTAIN | Thiếu dữ liệu/lỗi |
|---|---:|---:|---:|---:|---:|
| REAL | 50 | 20 | 6 | 24 | 0 |
| FAKE/StyleGAN | 50 | 28 | 4 | 18 | 0 |

100/100 ảnh có điểm. Accuracy nhị phân ở 0.5: **46%**; TN=39, FP=11, FN=43, TP=7. Có **42 ảnh UNCERTAIN**. Ảnh StyleGAN là loại giả mạo khác video ghép mặt, nên không gộp hai nhóm thành một accuracy chung. Kết quả ảnh khớp phép thử legacy trước; phần ảnh không được thay khi tạo ZIP V3.

## Cấu hình và kiểm chứng

- Bộ mã: **131 pytest đạt**, sau đó **2 kiểm thử mới về mẫu số/UNCERTAIN/không có điểm đạt**; tổng 133 ca được chạy thành công. Một cảnh báo deprecation của AnyIO/Starlette, không phải lỗi kiểm thử.
- Xception DeepfakeBench FF++ c23 v1.0.1, CPU, cùng `Engine` dùng trên web; YuNet, crop square RGB256/cubic/mean-std 0.5. Video H264/24fps/max720/CRF20, lấy mẫu 1fps, trung bình điểm hợp lệ, ngưỡng 0.3/0.7 và nhị phân 0.5.
- Không train, không tìm hoặc đổi threshold, không thay checkpoint production trong lần chạy. Tổng thời gian **886,43 giây ≈ 14 phút 46 giây** trên máy hiện tại; đây không phải benchmark phần cứng tổng quát.
- ZIP SHA-256: `46004957757cc9b99ed6a4bce6fec87ed7ee43f786531b42cbc0c330947d97bc`.
- Checkpoint SHA-256: `dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47`.
- Mọi media được kiểm tra hash trước suy luận. Bộ đối soát độc lập xác nhận đủ 142 ID, nhãn/ngưỡng, phép trung bình frame của 41 video, các ma trận nhầm lẫn/mẫu số, 21 cặp và việc dọn thư mục tạm.
- `fake_018.mp4` lặp lại điểm **0.6505278371**, bằng phép thử API/CLI trước đó.

## Báo cáo và chạy lại

- [Tổng hợp JSON](validation/momo-v3-pretrained-20261201-summary.json).
- [Kết quả từng mẫu CSV](validation/momo-v3-pretrained-20261201-results.csv).
- [Đối chiếu từng cặp video](validation/momo-v3-pretrained-20261201-pairs.csv).
- [Đối soát](validation/momo-v3-pretrained-20261201-verification.json).

Kết quả đầy đủ, frame scores và các danh sách lỗi/bỏ sót/báo nhầm ở `outputs/evaluation/momo-v3-pretrained-20261130/`. Tên thư mục là ngày bắt đầu job; báo cáo hoàn tất ngày 01/12. Raw media và thumbnails không được thêm vào Git.

```powershell
$env:DEEPSHIELD_FFMPEG = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
$env:DEEPSHIELD_DEVICE = 'cpu'
$env:DEEPSHIELD_ALIGNMENT = 'square'
$env:DEEPSHIELD_VIDEO_FPS = '1'
$env:DEEPSHIELD_VIDEO_AGGREGATION = 'mean'
.\.venv\Scripts\python.exe -X utf8 scripts/evaluate_media_archive.py --archive outputs/dataset-releases/MoMo_Face_Dataset_V3_CustomVideos.zip --output outputs/evaluation/momo-v3-next
.\.venv\Scripts\python.exe scripts/verify_archive_evaluation.py --archive outputs/dataset-releases/MoMo_Face_Dataset_V3_CustomVideos.zip --results outputs/evaluation/momo-v3-next
```

Chọn output mới. Đánh giá dùng nhãn trong ZIP, không tự đưa bộ này vào train hoặc đổi manifest split.

## Bước cải thiện có cơ sở từ lần chạy này

Ưu tiên rà nhãn và nguồn video tham chiếu, xác định nhóm người đích/donor, rồi bổ sung một tập giữ kín từ nguồn khác trước đợt fine-tune có đối chứng. Đợt train tiếp theo cần giải quyết báo nhầm REAL và kiểm tra khả năng tách điểm trong từng cặp; so sánh với checkpoint hiện tại bằng balanced accuracy/recall trên validation riêng. Vấn đề coverage của `real_013` cần được kiểm tra riêng ở bước phát hiện mặt. Chưa có bằng chứng để đưa model hiện tại thành công cụ kết luận thật/giả đáng tin cậy.
