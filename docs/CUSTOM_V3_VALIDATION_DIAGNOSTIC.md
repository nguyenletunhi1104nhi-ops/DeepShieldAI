# Kiểm tra năm cặp validation — 01/12/2026

## Kết quả chính

Chưa phát hiện lỗi đảo cột xác suất, chuẩn hóa giữa train/inference hoặc lưu sai crop trong phạm vi đã kiểm tra. Có khác biệt về cách căn chỉnh so với mã tham khảo, vùng biên phản chiếu và mờ/che khuất; chưa có đối chứng để kết luận chúng là nguyên nhân chính. Chưa thay model, ngưỡng, nhãn hoặc split.

## 1. Nhãn và xác suất

Manifest validation có đúng 5 REAL (0), 5 FAKE (1), cặp 001–005. Nhãn REAL theo xác nhận tự quay/chưa ghép mặt của người cung cấp; nhãn FAKE theo hồ sơ tạo FaceFusion. `XceptionDetector.predict_batch` lấy `softmax(logits)[:,1]`; lớp phân loại train cũng lấy cột 1. Cột 0 + cột 1 bằng 1 trong sai số float. Cache và manifest có hash khớp lần train.

Cách lấy cột 1 khớp [detector Xception trong mã nguồn DeepfakeBench](https://github.com/SCLBD/DeepfakeBench/blob/main/training/detectors/xception_detector.py). Không đảo nhãn vì thấy AUC thấp trên tập nhỏ này: việc đó sẽ thay ý nghĩa checkpoint và sử dụng kết quả validation để sửa nhãn tùy tiện.

## 2. Tensor và crop

- Kiểm tra hash, định dạng RGB 256×256 của toàn bộ **148 crop** validation.
- Hàm đọc crop để train và `normalize_rgb` của inference cho tensor giống nhau, sai khác lớn nhất **0**; miền chuẩn hóa [-1,1].
- So hai crop qua mạng đầy đủ với đầu phân loại dùng cache: sai khác xác suất nhỏ hơn 1e-5. Kiểm tra này không chứng minh tính đúng của nhãn nguồn.
- Chuẩn hóa lại cả 10 video bằng pipeline web, decode theo frame index gốc và dựng lại 148 crop bằng bounds/padding/interpolation đã lưu: **148/148 khớp từng pixel**, sai khác RGB lớn nhất **0**. Vì vậy không thấy lỗi lưu/đọc màu hoặc sai frame trong các crop này.
- Đã xem 30 ô đầu/giữa/cuối và 10 khung hình đầy đủ ở giữa video; các ô có khuôn mặt, có vùng phản chiếu lặp tóc/nền, tay che và mờ chuyển động. Chưa duyệt riêng bằng mắt toàn bộ 148 crop.

RGB, cubic resize, resolution 256 và mean/std 0.5 khớp [loader](https://github.com/SCLBD/DeepfakeBench/blob/main/training/dataset/abstract_dataset.py) và [cấu hình Xception](https://github.com/SCLBD/DeepfakeBench/blob/main/training/config/detector/xception.yaml) tham khảo tại thời điểm kiểm tra. Tuy nhiên, [tiền xử lý tham khảo](https://github.com/SCLBD/DeepfakeBench/blob/main/preprocessing/preprocess.py) dùng dlib landmarks và similarity alignment; pipeline hiện tại dùng YuNet square crop, margin 20% mỗi cạnh và reflection padding. Đó là khác biệt đã biết, **chưa chứng minh quan hệ nhân quả với lỗi báo nhầm**. Đối chiếu nguồn nhánh main hiện tại không tái dựng đầy đủ môi trường train checkpoint v1.0.1.

## 3. Nhãn ghép mặt

Đã đối chiếu 5 job completed với output tương ứng: đều dùng processor `face_swapper`, model `hyperswap_1a_256`, selector `one`. Dữ liệu và hồ sơ tạo hỗ trợ nhãn FAKE ở cấp video. Không có mask giả mạo hoặc log xác nhận thay mặt thành công từng frame; không coi mọi crop FAKE là một annotation thao tác đã xác minh độc lập. Không so khớp danh tính người trong ảnh.

## 4. Thử lọc crop để chẩn đoán

Giữ nguyên điểm của checkpoint pretrained trên cache, chỉ tính lại trung bình của các crop còn lại. Đây là phân tích trên validation đã quan sát, không phải kết quả test mới hoặc cấu hình lọc được phê duyệt để triển khai.

| Crop được tính | Số crop | Video còn điểm | Đúng nhị phân | REAL đúng | FAKE đúng |
|---|---:|---:|---:|---:|---:|
| Tất cả | 148 | 10 | 4/10 | 0/5 | 4/5 |
| Biên phản chiếu ≤5% | 108 | 10 | 5/10 | 0/5 | 5/5 |
| Laplacian variance ≥40 | 134 | 10 | 4/10 | 0/5 | 4/5 |
| Cả hai điều kiện | 97 | 10 | 5/10 | 0/5 | 5/5 |

Việc lọc đổi tập frame được lấy trung bình nên không phải phép đối chứng tái tạo cùng frame không padding. Dù lọc, **cả 5 REAL vẫn bị báo nhầm ở ngưỡng 0.5**. Không có bằng chứng chỉ cần loại crop mờ hoặc padding sẽ giải quyết được vấn đề.

Điểm còn dao động lớn theo frame: ví dụ `real_002` khoảng 0.046–1.000, `real_004` khoảng 0.195–0.999. Chưa xác định dao động do cảnh, chuyển động, crop hay model. Không dùng giá trị điểm cao như bằng chứng pháp chứng rằng video gốc có ghép mặt.

## Quyết định tiếp theo

Giữ nguyên model trên web. Trước khi train sâu hơn, nên chạy đối chứng căn chỉnh/crop trên cùng frame và tạo bản REAL đối chứng qua cùng lịch sử xuất/nén của FAKE nhưng không thay mặt. Metadata hiện cho biết FAKE có thêm bước generation/encoding, nên cùng codec đầu ra không đủ loại trừ ảnh hưởng nén. Các phép thử này chưa được thực hiện trong lần chẩn đoán này.

Đồng thời bổ sung nhóm nguồn/donor khác và annotation kiểm tra ghép mặt ở các đoạn mẫu; 5 cặp thuộc một nhóm nguồn chưa đủ đánh giá tổng quát. Mọi thử chọn preprocessing tiếp theo phải ghi là phát triển trên validation đã quan sát và cần đánh giá lại trên tập giữ kín mới.

Cập nhật sau đợt chẩn đoán này: đã hoàn tất [đối chứng căn chỉnh YuNet và một lượt encode thêm](CUSTOM_V3_ALIGNMENT_COMPRESSION.md). Căn chỉnh đưa cả 10 video thành FAKE; encode thêm chưa giúp nhận đúng REAL ở ngưỡng 0,5. Cấu hình web được giữ nguyên. Control encode chưa phải tái tạo toàn bộ lịch sử xuất FaceFusion.

## Artifacts và kiểm tra

- [JSON kết quả](validation/custom-v3-validation-diagnostic-20261201.json).
- `outputs/custom-v3-review-20261201/validation-diagnostic/`: CSV điểm/cờ từng crop, bảng ảnh crop, khung hình đầy đủ.
- Script: `outputs/custom-v3-review-20261201/diagnose_validation.py`. Thư mục tạm video đã dọn tự động; video gốc/crop/model không bị ghi đè.
- **32 kiểm thử detector và training pipeline đạt**. Các kiểm thử phần mềm xác nhận hành vi code, không phải độ chính xác nhận diện giả mạo.
