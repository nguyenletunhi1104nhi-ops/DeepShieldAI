# Kế hoạch cải thiện accuracy — 2026-11-28

## Thay đổi đã thực hiện

Các lần train mới chọn checkpoint theo **balanced accuracy cấp video** tại ngưỡng 0.5. Khi bằng điểm, chọn video log loss thấp hơn (cải thiện hơn 1e-6). Epoch 0 tham gia lựa chọn; early stopping dùng cùng tiêu chí. Báo cáo thêm recall REAL và FAKE. Balanced accuracy chỉ có giá trị khi có cả hai lớp; thiếu lớp sẽ dừng lựa chọn checkpoint.

Áp dụng chung cho linear head, fusion head và full-face conv4/head. Không sửa các báo cáo hay checkpoint của những lần chạy trước. Thay đổi tiêu chí không phải bằng chứng accuracy đã tăng. Chưa train lại hoặc cập nhật model trên web.

Kiểm tra: 15 tests đạt trong các nhóm training pipeline, region training, full-face tail và development split. Có ca kiểm tra classifier chỉ đoán lớp đa số (accuracy 90% nhưng balanced accuracy 50%), ưu tiên balanced accuracy dù loss kém hơn, phân xử khi bằng điểm, thiếu lớp và khôi phục epoch 0. Lần chạy đầu lỗi tạo thư mục tạm của sandbox; chạy lại với thư mục tạm riêng trong workspace đạt toàn bộ.

## Nguồn dữ liệu và vai trò

| Nguồn | Vai trò | Trạng thái và điều kiện |
|---|---|---|
| [SDFVD v1](https://data.mendeley.com/datasets/bcmkfgct2s/1), DOI 10.17632/bcmkfgct2s.1, Shilpa Kaman và Aziz Makandar | Train/validation phát triển; giữ nguyên split hiện có | 106 video, 53 cặp; nhà xuất bản ghi CC BY 4.0. Video từ Pexels, ảnh nguồn từ Freepik, ghép bằng Remaker AI. Lưu attribution và thay đổi; quyền từng tài sản và danh tính donor chưa được xác minh. Không dùng lại làm test độc lập. |
| MoMo / FF++ mirror | Dữ liệu debug hiện có | Chưa xác minh quyền sử dụng; không đưa vào đợt train mới. |
| Video tự quay và ảnh donor được đồng ý sử dụng | Ưu tiên bổ sung train/validation và test mới | Chỉ nhập khi có nguồn, người tham gia đồng ý và điều kiện của công cụ tạo video được ghi nhận. Hiện chưa thu thập. |
| [FaceForensics++](https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md) | Nguồn nghiên cứu sau khi được cấp quyền | Cần đăng ký và được chấp thuận; hiện chưa có quyền. Không tải từ mirror để thay thế phê duyệt. |
| [DeeperForensics-1.0](https://github.com/EndlessSora/DeeperForensics-1.0/blob/master/dataset/README.md) | Ứng viên kiểm tra khác miền sau khi duyệt điều khoản | Tác giả yêu cầu đọc Terms of Use, điền form và chờ chấp thuận. Chưa tải, chưa coi là nguồn đã được phép train. MIT của code không thay thế điều khoản dataset. |

Không có dữ liệu mới nào được tải trong bước này. Không coi một phiên bản/mirror mới là test độc lập nếu chưa kiểm tra trùng nguồn.

## Đợt dữ liệu đề xuất — chưa phải số lượng đang có

Mục tiêu thử nghiệm tiếp theo: bổ sung khoảng **150 video gốc cho train, 30 cho validation và 50 cho test**, mỗi video dài 5–15 giây, có khuôn mặt đủ rõ. Với mỗi video gốc, tạo ít nhất một bản ghép; train nên có hai phương pháp ghép nếu có quyền sử dụng công cụ. Số lượng này là ngân sách khởi đầu, không bảo đảm độ chính xác hoặc đủ cho triển khai.

Chia danh tính và video gốc **trước khi tạo fake**. Donor, người đích, video gốc, clip con và mọi phiên bản nén/ghép liên quan tạo thành một nhóm liên thông và chỉ thuộc một split. Không lấy donor từ nhóm test để tạo fake cho train. Nếu thiếu thông tin donor hoặc quyền nguồn thì để pending, chưa nhập train/test. Nếu có phương pháp ghép thứ ba, dành nó cho một nhóm test khác phương pháp và báo cáo riêng.

Manifest nhập mới cần: `asset_id`, `parent_video_id`, `target_person_id`, `donor_person_id`, `group_id`, `label`, `manipulation_method`, `tool_version`, `source_url_or_local_origin`, `permission_record`, `terms_url`, `sha256`, `split`, `review_status`. Hồ sơ đồng ý lưu riêng; không đưa tên người hoặc ảnh/video lên GitHub.

Đọc metadata, kiểm tra hash và trùng cảnh trước khi khóa split. Sau khi khóa test, không xem điểm test để chọn model, threshold hoặc augmentation. Nếu đã dùng để sửa mô hình, chuyển nó thành development và tạo test mới.

## Thứ tự thực hiện lần train tiếp theo

1. Thu thập và duyệt nhãn/quyền dữ liệu mới; khóa nhóm và manifest.
2. Tạo crop toàn mặt giữ vùng biên theo pipeline hiện tại; duyệt mẫu mất mặt, nhiều mặt, mờ và padding. Báo cả tỷ lệ video xử lý không thành công.
3. Chạy baseline pretrained trên validation; train full-face head rồi thử mở thêm lớp cuối với cấu hình cố định và cùng split. Chỉ augmentation trên train: nén JPEG/video, resize, blur nhẹ, với phân bố giống nhau cho REAL/FAKE.
4. Với augmentation làm thay đổi ảnh, không tái sử dụng feature/prefix cache của ảnh gốc làm dữ liệu augmentation. Cache cần gắn với đúng ảnh và cấu hình; mở backbone thì phải tính lại phần đặc trưng thay đổi.
5. Chọn bằng validation balanced accuracy, kiểm tra FAKE recall và false-positive rate trên REAL, coverage và độ trễ. Giữ ngưỡng binary 0.5 cho so sánh; ngưỡng giao diện .3/.7 được báo riêng cùng UNCERTAIN.
6. Khi cấu hình đã chốt, đánh giá một lần trên test mới; báo ma trận nhầm lẫn, balanced accuracy, recall từng lớp, độ bất định theo nhóm nguồn và kết quả từng phương pháp ghép. Chỉ thay model web khi có bằng chứng cải thiện và không có lỗi pipeline nghiêm trọng.

Nút thắt hiện tại là thiếu dữ liệu nguồn độc lập và thông tin donor, không phải thiếu một lần train dài hơn trên cùng 53 cặp SDFVD.
