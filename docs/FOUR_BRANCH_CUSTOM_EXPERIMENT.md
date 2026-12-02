# Thử bốn hướng phân tích trên bộ custom — 01/12/2026

## Kết quả thực chạy

Đã triển khai và chạy riêng bốn nhánh, sau đó chạy một bản kết hợp. Dùng đúng split phát triển hiện có: train 18 video/289 crop nhóm B; validation 10 video/148 crop nhóm A. Giữ riêng cặp 013 và 016–021, không có test độc lập hoặc tập hiệu chỉnh xác suất.

| Phương án | REAL đúng /5 | FAKE đúng /5 | Đúng nhị phân /10 | Epoch được chọn |
|---|---:|---:|---:|---:|
| Toàn mặt | 0 | 4 | 4 (40%) | 5 |
| Vùng mắt + miệng | 3 | 3 | 6 (60%) | 2 |
| Phổ FFT + CNN nhỏ | 0 | 5 | 5 (50%) | 5 |
| Chuỗi đặc trưng + GRU | 5 | 0 | 5 (50%) | **0** |
| Kết hợp bốn nhánh | 0 | 4 | 4 (40%) | 5 |

Các số đúng/sai trên dùng **ngưỡng nhị phân 0,5**, tính cả video mà giao diện sẽ trả UNCERTAIN. Kết quả 6/10 của mắt/miệng chỉ là tín hiệu trên validation nhỏ đã quan sát, chưa phải bằng chứng accuracy tổng quát. Không so trực tiếp với thử nghiệm fusion SDFVD trước đây vì khác nguồn và cách train.

GRU được chọn ở epoch 0, trước tối ưu: chạy ba epoch nhưng không vượt được khởi tạo theo tiêu chí chọn checkpoint. **Không coi 50% này là thành công học chuyển động**. FFT dự đoán toàn FAKE ở ngưỡng 0,5, GRU được chọn dự đoán toàn REAL; cả hai mức 50% đều chưa thể hiện khả năng phân biệt hai lớp.

## Bốn nhánh thực hiện gì?

1. **Toàn mặt:** đặc trưng Xception pretrained đóng băng, học lớp phân loại. Xác suất frame được lấy trung bình thành điểm video; nhánh này khởi tạo từ lớp phân loại gốc.
2. **Mắt/miệng:** lấy ROI từ landmark/geometry đã lưu, loại vùng reflection khỏi ROI; trích đặc trưng bằng cùng Xception đóng băng, ghép 2×2048 đặc trưng và train lớp phân loại riêng. Không có nhánh chuyên biệt cho biên khuôn mặt trong phiên bản này. Encoder được chuyển từ toàn mặt, không phải pretrained riêng cho mắt/miệng.
3. **Tần số:** grayscale, trừ trung bình, Hann window, log biên độ FFT centered, loại DC, resize 32×32 và chuẩn hóa từng frame; CNN nhỏ hai lớp chập học từ đầu. Không đưa phổ FFT vào Xception RGB rồi giả định đã có pretrained detector.
4. **Thời gian:** đặc trưng toàn mặt theo timestamp, projection 32 chiều và GRU với khoảng cách thời gian giữa frame. Lấy mẫu hiện tại 1 fps; không đủ để kết luận về chớp mắt hoặc chuyển động môi nhanh. Nhãn không được dùng làm đặc trưng đầu vào. Độ dài chuỗi/coverage vẫn có thể là dấu hiệu nhiễu, chưa được đối chứng riêng.

Bản kết hợp ghép đầu ra dạng log-probability của bốn nhánh thành 8 chiều, học lớp tuyến tính và đồng thời cập nhật các module nhánh. Khởi tạo fusion chỉ lấy toàn mặt, nên điểm video lúc đầu bằng baseline toàn mặt; sau đó các nhánh khác có thể được học trọng số. Đây là kết hợp có học, không lấy trung bình bốn điểm và gọi là xác suất chuẩn. Các thử nghiệm đơn nhánh và fusion dùng model/optimizer riêng.

## Huấn luyện và kiểm chứng

- Toàn bộ 437 crop đạt điều kiện lấy ROI; không bỏ frame/video để tạo một tập dễ hơn. Các nhánh dùng cùng video và timestamp, không có fallback bằng ảnh đen hoặc vùng giả.
- Encoder Xception đóng băng và giữ eval. Tái sử dụng cache toàn mặt đã kiểm chứng; chỉ trích mới đặc trưng vùng. Chuẩn hóa đặc trưng vùng/GRU được fit từ crop train, không fit từ validation.
- Seed 42, tối đa 5 epoch mỗi phương án, mini-batch 4 video, AdamW weight decay 1e-3; lớp phân loại toàn mặt lr 1e-4, phần khác lr 1e-3; gradient clipping 1. Loss cân bằng theo lớp và video, không để video dài tự có trọng số cao hơn.
- Chọn balanced accuracy cấp video tại 0,5, hòa thì log loss thấp hơn; có epoch 0, patience 3. Đây là một cấu hình thử cố định, chưa tìm kiếm hyperparameter.
- Thời gian thực chạy 166,74 giây; tạo đặc trưng/cache 162,24 giây. Không phải benchmark phần cứng tổng quát.
- **8 kiểm thử** đạt: fusion khởi tạo bằng toàn mặt, gradient hữu hạn của cả năm chế độ, từ chối chuỗi ngắn/sai timestamp, tổng hợp xác suất ổn định với logits cực trị.
- Bộ kiểm chứng độc lập đọc lại 437 crop/hash và tái tạo 437 FFT map, kiểm tra lại một đặc trưng vùng bằng mạng thật (sai khác tối đa khoảng 8,2e-8), nạp strict cả năm checkpoint và tính lại điểm/metric validation khớp. Thống kê chuẩn hóa train-only tái tính khớp.

## Điểm model chưa phải xác suất đã hiệu chỉnh

Không có bước temperature scaling hoặc hiệu chỉnh nào được fit trong đợt này vì chưa có tập calibration phù hợp. Toàn bộ đầu ra vẫn là **điểm model chưa hiệu chỉnh**, không dùng như tỷ lệ chắc chắn video giả.

Với nhánh mắt/miệng và ngưỡng giao diện hiện tại 0,3/0,7:

| Nhãn nguồn | REAL | UNCERTAIN | FAKE |
|---|---:|---:|---:|
| 5 REAL | 1 | 4 | 0 |
| 5 FAKE | 1 | 4 | 0 |

Nhánh này chưa đưa cảnh báo FAKE cho video nào và vẫn nhận nhầm `fake_002` là REAL. Bởi vậy không dùng kết quả nhị phân 60% để tuyên bố đã có detector đáng tin.

## Quyết định và giới hạn

**Không thay checkpoint, ngưỡng hoặc pipeline web.** Nhánh mắt/miệng đáng kiểm chứng thêm trong thử nghiệm tiếp theo; fusion bốn nhánh hiện tại chưa tốt hơn toàn mặt. Không suy ra kết hợp bốn hướng nói chung vô ích từ một cấu hình nhỏ này.

Validation chỉ có một nhóm nguồn, năm cặp, đã được quan sát qua nhiều thử nghiệm. Kiến trúc mới có thể quá khớp; hiệu ứng lịch sử encode và nhãn yếu theo video chưa được loại trừ. Cần đánh giá riêng trên nhóm/công cụ ghép khác trước khi chọn model triển khai; không điều chỉnh ngưỡng hoặc tuyên bố hiệu chỉnh chỉ dựa vào 10 video này.

## Mã nguồn và artifacts

- `backend/app/models/four_branch.py`: bốn module và lớp fusion thử nghiệm, chưa nối API/web.
- `scripts/train_four_branch_experiment.py`: tạo cache, train năm chế độ, giữ nguyên split.
- `scripts/verify_four_branch_experiment.py`: replay/đối soát checkpoint và dữ liệu.
- `tests/test_four_branch.py`: kiểm thử hành vi mô hình.
- Run, checkpoint, ảnh ROI và báo cáo: `outputs/training/custom-four-branch-v1/`.
- Cache riêng: `outputs/feature-cache/custom-four-branch-v1/`.
- [JSON kết quả và kiểm chứng](validation/custom-four-branch-v1-comparison.json).

Checkpoint thử nghiệm chỉ chứa các module của kiến trúc này và thống kê chuẩn hóa; không được sao chép đè thành checkpoint Xception production. Nhãn REAL là xác nhận nguồn của người dùng, không phải xác minh pháp chứng độc lập; nhãn FAKE dựa trên quá trình tạo, không xác nhận từng pixel/frame.
