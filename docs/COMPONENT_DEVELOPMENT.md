# Phát triển từng phần — đợt 1, ngày 01/12/2026

Đã tách các phần thành module và chạy đối chứng riêng, không tiếp tục ghép thêm nhánh vào web. Mục tiêu của đợt này là xác định phần nào có tín hiệu học được và phần nào chưa vượt đối chứng đơn giản.

## Dữ liệu và cách so sánh

Giữ nguyên train **18 video / 289 crop**, validation **10 video / 148 crop**, cùng nhóm nguồn/donor đã ghi nhận. Cặp 013 và 016–021 giữ riêng. Ba seed cố định **42, 43, 44**, tối đa 5 epoch, có xét epoch 0; checkpoint chọn bằng balanced accuracy cấp video tại 0,5, hòa thì log loss nhỏ hơn. Không chọn seed tốt nhất để triển khai.

Validation chỉ có **một nhóm nguồn và năm cặp**, đã được quan sát nhiều lần. Lặp seed chỉ kiểm tra độ nhạy của quá trình tối ưu, **không tạo thêm dữ liệu độc lập hoặc khoảng tin cậy thống kê**. Tất cả số đúng dưới đây tính cả UNCERTAIN tại ngưỡng nhị phân 0,5.

## 1. Toàn mặt: giữ baseline và thêm đối chứng phi tuyến

- Lớp phân loại tuyến tính khởi tạo từ Xception pretrained: **4/10, 4/10, 4/10** qua ba seed. Chưa giải quyết báo nhầm REAL.
- Đối chứng phi tuyến: projection 32 chiều theo frame, tanh, lấy trung bình rồi phân loại: **7/10, 7/10, 6/10**. Nó không dùng thứ tự thời gian, nên được coi là đối chứng gộp đặc trưng toàn mặt, không phải thành công của phát hiện chuyển động.
- Seed 44 của đối chứng phi tuyến chọn **epoch 0**; chưa có cải thiện học được ở seed đó. Chỉ hai seed 42/43 chọn checkpoint đã tối ưu. Không quảng bá trung bình 66,7% như accuracy tổng quát.

## 2. Mắt/miệng: module độc lập, tách đóng góp từng vùng

Đã thêm `RegionalVideoHead`, chỉ nhận đặc trưng mắt/miệng và timestamp; không cần tạo đủ FFT/GRU/toàn mặt trong forward. Module kiểm tra shape, ít nhất bốn frame, dữ liệu hữu hạn, timestamp tăng và thống kê chuẩn hóa hợp lệ. Chế độ chỉ mắt không thể sử dụng đặc trưng miệng, và ngược lại.

Đã chuyển checkpoint mắt/miệng 6/10 trước đây sang module độc lập, nạp strict và tái hiện đúng điểm để bảo đảm việc tách code không làm thay đổi hành vi. Sau đó train ba cấu hình mới với trọng số khởi tạo chung được cắt theo vùng, cùng thứ tự mini-batch cho mỗi seed.

| Cấu hình | Seed 42 | Seed 43 | Seed 44 | Chọn epoch 0 |
|---|---:|---:|---:|---:|
| Chỉ mắt | 6/10 | 5/10 | 5/10 | 3/3 |
| Chỉ miệng | 6/10 | 6/10 | 6/10 | 0/3 |
| Mắt + miệng | 7/10 | 6/10 | 7/10 | 0/3 |

Chỉ mắt chưa có bằng chứng học thêm tốt hơn khởi tạo. Miệng riêng ổn định hơn trong ba lần chạy này; kết hợp hai vùng có tín hiệu tốt hơn nhưng vẫn có đánh đổi bỏ sót/báo nhầm:

| Mắt + miệng | REAL đúng /5 | REAL báo nhầm /5 | FAKE đúng /5 | FAKE bỏ sót /5 |
|---|---:|---:|---:|---:|
| Seed 42 | 4 | 1 | 3 | 2 |
| Seed 43 | 2 | 3 | 4 | 1 |
| Seed 44 | 5 | 0 | 2 | 3 |

Không chọn riêng seed 44 vì hết báo nhầm: nó vẫn bỏ sót 3/5 FAKE. Cũng không so mức tăng 6 → 7/10 với lần trước như một cải tiến kiến trúc đơn yếu tố, vì init và thứ tự tối ưu của thí nghiệm mới khác; checkpoint cũ được replay riêng làm mốc.

Toàn bộ 437 crop vẫn đủ điều kiện ROI, không loại frame để cải thiện điểm. Cạnh ngắn gốc nhỏ nhất khoảng 33,61 px ở mắt và 37,34 px ở miệng; retained area thấp nhất mắt 82,80%, miệng 100%; head roll lớn nhất khoảng 35,94°. Đây là chỉ số hình học, chưa chứng minh chất lượng nhận diện. Không thay định nghĩa crop hoặc tự sinh nhãn từng vùng.

## 3. Tần số: kiểm tra việc giữ vị trí trên phổ

Đã tách ba head dùng cùng FFT map 32×32:

- CNN gộp global average: đối chứng kiến trúc cũ.
- Tuyến tính trên toàn bộ phổ: giữ vị trí từng ô tần số.
- CNN giữ bố cục phổ trước lớp ẩn 32 chiều: thay global average bằng flatten và lớp ẩn.

Cả ba đều đạt **5/10 ở cả ba seed**. Mỗi cấu hình có một seed chọn epoch 0. Một số checkpoint chỉ dự đoán một lớp; kết quả 50% này không chứng minh đã tìm được dấu hiệu giả mạo. Việc giữ thêm vị trí trên phổ chưa đem lại lợi ích ở cấu hình và dữ liệu hiện tại. Dấu vết lịch sử encode vẫn là yếu tố gây nhiễu chưa loại trừ.

## 4. Thời gian: phải vượt được cách không dùng thứ tự

Đã tách ba biến thể, dùng đúng đặc trưng và timestamp hiện tại:

| Biến thể | Seed 42 | Seed 43 | Seed 44 | Chọn epoch 0 |
|---|---:|---:|---:|---:|
| MLP gộp trung bình, không dùng thứ tự | 7/10 | 7/10 | 6/10 | 1/3 |
| GRU đọc chuỗi + khoảng cách timestamp | 5/10 | 6/10 | 6/10 | 1/3 |
| GRU residual trên điểm toàn mặt | 4/10 | 4/10 | 4/10 | 0/3 |

GRU residual được khởi tạo chính xác bằng baseline toàn mặt, để không làm lệch điểm chỉ vì thêm module ngẫu nhiên. GRU chưa vượt được MLP không dùng thứ tự. Đã có kiểm thử thứ tự: MLP không đổi kết quả khi đảo đặc trưng frame, còn GRU có thể phản ứng khác. Tính nhạy với thứ tự tự nó không chứng minh phát hiện được giả mạo; phép đảo đặc trưng trong replay chỉ là chẩn đoán.

Sampling vẫn **1 fps**. Chưa triển khai hoặc tuyên bố phát hiện chớp mắt, lip-sync, chuyển động nhanh hoặc tracking danh tính. Độ dài chuỗi và coverage có thể thành dấu hiệu nhiễu. Không tăng fps rồi so trực tiếp với tập frame cũ trong đợt này.

## Kiểm chứng và trạng thái tích hợp

- **23 kiểm thử đạt** cho module bốn nhánh ban đầu, module vùng độc lập và các head thành phần. Có kiểm tra vùng không dùng không ảnh hưởng kết quả, xác suất video bằng trung bình frame, gradient hữu hạn, timestamp/sequence không hợp lệ, residual khởi tạo bằng baseline và đối chứng thứ tự.
- Nạp strict và replay trong quy trình riêng cho **30 checkpoint**: 9 mắt/miệng và 21 toàn mặt/tần số/thời gian. Điểm/ma trận validation khớp báo cáo; thống kê train-only tái tính khớp; hash nguồn và hợp đồng cache giữ nguyên.
- Mỗi seed dùng cùng thứ tự video/mini-batch giữa các biến thể; lr 1e-3 trừ head toàn mặt 1e-4, AdamW weight decay 1e-3, batch 4 video, gradient clip 1, patience 3. Kiến trúc khác có số tham số và init khác, nên không quy mọi khác biệt chỉ cho một cơ chế.
- Toàn bộ encoder Xception vẫn đóng băng; chỉ head/CNN nhỏ/GRU được học. Chưa fit calibration, không có tập test giữ kín mới.
- **Model và cấu hình web không thay đổi.** Chưa ghép các checkpoint mới vào fusion để chạy theo điểm validation cao nhất. Nhãn REAL là xác nhận của người cung cấp, nhãn FAKE theo quá trình tạo; chưa có annotation xác minh từng frame.

## Bước phát triển có cơ sở

Ưu tiên tiếp tục kiểm chứng mắt+miệng và đối chứng toàn mặt phi tuyến. Tần số và GRU cần vượt các baseline hiện có trước khi đưa vào fusion. Chưa có cơ sở dùng đủ bốn nhánh để tạo “xác suất chuẩn”; calibration là bước riêng, cần dữ liệu có nhãn tách khỏi phần chọn model. Không chọn checkpoint triển khai chỉ theo các lần thử trên 10 video này.

## Mã nguồn và artifacts

- `backend/app/models/regional_video.py`: head mắt/miệng độc lập.
- `backend/app/models/component_heads.py`: toàn mặt, FFT và chuỗi frame.
- `scripts/train_regional_component.py`: ablation vùng và replay bằng `--verify`.
- `scripts/train_component_ablation.py`: ablation các phần còn lại và replay bằng `--verify`.
- `tests/test_regional_video.py`, `tests/test_component_heads.py`: kiểm thử phần mới.
- Run: `outputs/training/custom-regional-component-v1/` và `outputs/training/custom-components-development-v1/`.
- [Toàn bộ run, metric và kiểm chứng JSON](validation/component-development-v1-20261201.json).

Checkpoint thành phần chỉ dành cho loader tương ứng; không chép đè vào file checkpoint Xception production. Tách module, cache và báo cáo giúp phát triển từng phần mà không thay luồng sử dụng web.
