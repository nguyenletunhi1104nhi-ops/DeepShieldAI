# Rà dữ liệu custom trước fine-tune — 01/12/2026

## Nguồn và nhãn

Đã kiểm kê **21 cặp, 42 video** và đối chiếu SHA-256/kích thước với metadata tạo video và kết quả baseline. Không có hash xuất trùng hoặc hash nguồn gốc trùng trong 21 cặp này; điều đó không chứng minh các video độc lập về người/buổi quay.

Người dùng xác nhận trong cuộc trò chuyện ngày 01/12/2026: **“Tự quay, chưa từng ghép/thay mặt”** đối với 21 video tham chiếu. Nhãn REAL hiện là `REAL_USER_ATTESTED`; đây là xác nhận nguồn của người cung cấp, chưa phải kiểm chứng pháp chứng độc lập. 21 nhãn FAKE có hồ sơ tạo FaceFusion, nhưng không bảo đảm mọi frame hoặc mọi khuôn mặt đều bị sửa. Không suy ra giấy phép hoặc quyền của những người xuất hiện từ xác nhận này.

Ảnh donor theo hồ sơ tạo video chia thành hai nhóm: cặp 001–005 và cặp 006–021. Người dùng đã cung cấp nhóm nguồn: **A = 001–005, 016–021 (11 cặp); B = 006–015 (10 cặp)**. Đây là nhóm người/buổi quay do người dùng báo, không phải kết quả so khớp danh tính. Toàn bộ bộ custom đã được quan sát và là dữ liệu phát triển, không phải tập test kín.

## Crop và duyệt mẫu

- 668 frame được lấy mẫu, **626 crop** lưu thành công; 42 frame không phát hiện mặt.
- 41 video đạt điều kiện coverage kỹ thuật, tương ứng 620 crop chờ phân nhóm. Sáu crop của `real_013` giữ riêng để chẩn đoán vì coverage chỉ 6/16.
- Đã kiểm tra hash và định dạng RGB 256×256 của toàn bộ crop. Đã xem 126 ô đầu/giữa/cuối của 42 video và 42 ô có padding lớn nhất mỗi video; các ô có thể trùng. Chưa duyệt trực quan đủ từng crop.
- 174 crop có vùng phản chiếu trên 5%; 121 crop có Laplacian variance dưới 40. Hai tập có thể giao nhau; các ngưỡng chỉ để rà soát, không tự động loại ảnh.
- Mẫu có khuôn mặt, nhưng có lặp hình do reflection padding, mờ chuyển động, tay che và nghiêng đầu. Đặc biệt crop 007/011 có vùng phản chiếu rõ. Không kết luận ảnh thật/giả bằng cách nhìn các ô này.

Thử xoay khung hình của cặp 013 giúp detector tìm được ứng viên mặt ở các frame baseline bỏ sót. Đây chỉ là chẩn đoán; chưa xác minh đúng vùng mặt trên toàn bộ frame, ảnh hưởng đến phát hiện nhiều mặt hoặc điểm phân loại. Chưa thay detector production.

## Cấu hình đợt train tiếp theo

1. Donor 002 được dùng ở cả nhóm A và B: nếu giữ toàn bộ 21 cặp, các quan hệ nối thành một nhóm duy nhất. Đã tạo bản phát triển giới hạn bằng cách giữ riêng các cặp nối nhóm 016–021 và cặp lỗi coverage 013; không chia ngẫu nhiên frame.
2. Giữ Xception toàn mặt làm baseline. So sánh lớp phân loại đóng băng backbone trước, sau đó mới cân nhắc mở block cuối. Các thử nghiệm fusion trước chưa cho thấy lợi ích.
3. Giữ cùng tiền xử lý giữa train và web. Lấy mẫu cân bằng theo video rồi theo lớp để video dài không chi phối. Nếu thử lọc padding/mờ hoặc sửa hướng ảnh, chạy thành đối chứng riêng với cùng split và ghi tỷ lệ loại theo lớp.
4. So sánh với epoch 0. Chọn checkpoint bằng balanced accuracy ở cấp video trên validation; theo dõi riêng specificity REAL, recall FAKE, AUC và số UNCERTAIN. Chỉ dùng validation để chọn model/ngưỡng.
5. Đánh giá thêm nguồn/người/công cụ ghép khác được giữ kín. Không dùng kết quả trên 21 cặp đã xem để tuyên bố accuracy tổng quát. Chỉ cập nhật model web khi có kết quả đối chứng tốt hơn và kiểm tra API/pipeline đạt.

## Trạng thái và đường dẫn

Đã cập nhật nhóm cho cả 42 video và 626 crop. Bản review đầy đủ có trạng thái `GROUPS_RECORDED_SINGLE_COMPONENT`: chưa chia toàn bộ dữ liệu vì donor nối nhóm. Cờ `training_allowed=False` của bản review không còn phản ánh thiếu thông tin người dùng.

Bản phát triển riêng `data/processed/custom-v3-development-v1/` đã tạo:

| Phần | Cặp | Video | Crop |
|---|---|---:|---:|
| Train | B: 006–012, 014–015 | 18 | 289 |
| Validation | A: 001–005 | 10 | 148 |
| Giữ riêng | 013, 016–021 | 14 | 189 |

Đã kiểm tra train/validation không trùng mã nhóm nguồn, donor đã ghi, cặp, video hoặc hash crop; xác minh lại hash/RGB256 của 437 crop được chọn bằng loader train. Không xác minh danh tính donor/người đích giữa hai vai trò. Giữ riêng nguyên cặp 013 thay vì chỉ loại REAL để tránh mất cân bằng cặp. `test.csv` rỗng chỉ phục vụ schema của loader; **không có tập test độc lập**. Validation chỉ có một nhóm nguồn với 5 cặp, nên đây là thử nghiệm nhỏ và không cho phép suy ra độ chính xác tổng quát. Chưa đổi checkpoint hoặc ngưỡng production.

- Kiểm kê/nhãn và xác nhận nguồn: `data/manifests/custom-v3-review-20261201/`.
- Crop, danh sách kỹ thuật và frame metadata: `data/processed/custom-v3-crops-review-20261201/`.
- Ảnh duyệt, cờ padding/mờ, chẩn đoán coverage: `outputs/custom-v3-review-20261201/`.
- Script kiểm kê và chuẩn bị crop ghi lại trạng thái ban đầu; chạy `apply_source_attestation.py` sau chúng để áp dụng xác nhận trong cuộc trò chuyện này.
- Sau bước xác nhận nguồn, chạy `apply_source_groups.py` để ghi nhóm và kiểm tra liên kết donor; `prepare_development_subset.py` tạo bản crop/split riêng, không ghi đè bản review.
- [Thống kê split phát triển](validation/custom-v3-development-v1-summary.json).
- Đã hoàn tất một đợt train lớp phân loại cuối, 20 epoch, kiểm tra checkpoint đạt: accuracy validation vẫn 4/10 (40%), không cải thiện; model production giữ nguyên. [Kết quả đối chứng](CUSTOM_V3_HEAD_EXPERIMENT.md).
- Theo yêu cầu tiếp tục train bằng bộ hiện có, đã mở conv4 + head và chạy thêm 3 epoch từ pretrained gốc; checkpoint kiểm chứng đạt, accuracy vẫn 4/10, AUC 0.24. [Kết quả đợt train tiếp](CUSTOM_V3_FULL_TAIL_EXPERIMENT.md).

Video, ZIP phát hành, nhãn/split trong manifest gốc và báo cáo baseline vẫn giữ nguyên để có thể đối chiếu. Dữ liệu nhận diện cá nhân và ảnh crop không được đưa vào Git trong bước này.
