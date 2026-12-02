# Đối chứng căn chỉnh và nén video — 01/12/2026

## Kết quả

Hai phép thử đã hoàn tất trên checkpoint pretrained, không dùng checkpoint fine-tune vừa thử và không thay model/cấu hình web. Dữ liệu là 5 cặp validation đã được quan sát, không phải test độc lập. Thời gian chạy 319,91 giây trên máy hiện tại.

| Cách xử lý | REAL đúng ở ngưỡng 0,5 | FAKE đúng ở ngưỡng 0,5 | Accuracy trên 10 video |
|---|---:|---:|---:|
| Square crop hiện tại | 0/5 | 4/5 | 40% |
| Căn chỉnh 5 điểm YuNet | 0/5 | 5/5 | 50% |

Căn chỉnh trả **cả 10 video thành FAKE**, kể cả ở ngưỡng cảnh báo 0,7. Vì vậy tăng accuracy từ 40% lên 50% chỉ phản ánh bắt thêm một video FAKE, không giải quyết lỗi báo nhầm REAL. ROC-AUC trên cùng 10 video giảm 0,24 → 0,16; log loss tăng 1,1040 → 1,2918. Không có cơ sở chọn cách căn chỉnh này cho production từ phép thử này.

## Thiết kế căn chỉnh

Giữ checkpoint, video đã chuẩn hóa, 148 frame index, landmarks đã lưu, RGB/mean/std, ngưỡng và phép trung bình điểm giống nhau. Baseline square crop dựng lại từ geometry đã lưu, xác nhận khớp pixel với crop train trước khi so sánh. Biến thể dùng similarity transform 5 điểm YuNet, scale 1,3. **148/148 frame có kết quả căn chỉnh**, không loại frame lỗi để làm lệch mẫu so sánh.

Đây là so sánh hai pipeline crop: chúng thay đổi vị trí, kích thước mặt, nội suy và xử lý biên cùng lúc. Không thể tách riêng hiệu ứng xoay mặt. YuNet cũng không dùng đúng các điểm dlib của tiền xử lý tham khảo; kết quả không bác bỏ mọi phương án căn chỉnh khác.

## Đối chứng nén REAL

Lấy 5 video REAL xuất hiện có, encode thêm đúng một lượt `libx264`, preset `fast`, CRF18, yuv420p, không scale/đổi FPS; bỏ audio vì model không dùng âm thanh. Cả baseline và control sau đó đều đi qua cùng chuẩn hóa web H.264/24fps/max720/CRF20.

Đã kiểm tra video chuẩn hóa hai phía có cùng FPS, số frame và kích thước. Dùng **74 frame index chung** và khóa cùng hình học crop gốc; không phát hiện mặt lại để chọn crop mới. Do đó phép thử đo phản ứng của điểm phân loại với lượt encode thêm trong điều kiện crop cố định, không đo ảnh hưởng encode tới detector.

| Video REAL | Điểm FAKE baseline | Sau căn chỉnh | Sau nén thêm |
|---|---:|---:|---:|
| 001 | 0,775 | 0,854 | 0,692 |
| 002 | 0,763 | 0,821 | 0,759 |
| 003 | 0,906 | 0,971 | 0,899 |
| 004 | 0,739 | 0,892 | 0,707 |
| 005 | 0,898 | 0,907 | 0,816 |

Điểm FAKE giảm ở cả 5 video sau nén thêm, giảm trung bình **0,04164** theo video. REAL recall nhị phân vẫn **0/5**. Ở ngưỡng giao diện, 001 chuyển từ FAKE sang UNCERTAIN; 4 video còn lại vẫn FAKE. Không có video nào được kết luận REAL. Không tính FAKE recall, ROC-AUC hoặc balanced accuracy cho đối chứng chỉ gồm REAL.

Lượt encode thêm chỉ là một control về nén; **không tái tạo toàn bộ chuỗi trích frame, xuất và encode của FaceFusion**. Kết quả cho thấy điểm nhạy với encode, nhưng chưa chứng minh lịch sử nén là nguyên nhân chính của lỗi ban đầu và chưa loại trừ hoàn toàn yếu tố này.

## Quyết định

Giữ nguyên square crop, checkpoint và ngưỡng trên web. Chưa train thêm trong đợt đối chứng. Không đảo nhãn hoặc chọn ngưỡng theo kết quả của 5 cặp này.

Bước phát triển tiếp theo cần dữ liệu REAL bổ sung từ nhóm nguồn khác, cùng các cặp giả mạo được kiểm tra ở frame mẫu và control xuất video tương ứng. Nếu tiếp tục thử thuật toán/crop hoặc train mở block cuối, phải giữ baseline, báo riêng tỷ lệ báo nhầm REAL và đánh giá trên nhóm mới chưa dùng để chọn cấu hình. Hai phép thử này chưa tìm ra một sửa đổi đủ tốt để triển khai.

## Kiểm tra và artifacts

- **12 kiểm thử** căn chỉnh và chuẩn hóa video đạt.
- Bộ đối soát tính lại toàn bộ metric từ frame records, xác nhận 148 frame căn chỉnh và 74 frame nén, checkpoint gốc giữ nguyên hash.
- Đã xem 10 cặp crop giữa video (square/aligned) và 5 cặp crop (square/nén thêm); chưa xem trực quan từng frame. Không nhận diện hoặc so khớp danh tính.
- Video control/tạm được dọn tự động; không đổi media gốc, nhãn hoặc split.
- [JSON kết quả và đối soát](validation/custom-v3-alignment-compression-20261201.json).
- Chi tiết frame, CSV so điểm và ảnh: `outputs/custom-v3-review-20261201/alignment-compression-v1/`.
- Script chạy: `outputs/custom-v3-review-20261201/compare_alignment_compression.py`; đối soát: `verify_alignment_compression.py` trong cùng thư mục cha.
