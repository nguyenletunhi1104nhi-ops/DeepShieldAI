# Kiểm chứng XAI và độ ổn định — 02/12/2026

Đã giữ nguyên checkpoint, cột nhãn, ngưỡng phân loại và cách tổng hợp video.
Đây là đợt kiểm chứng, không phải bằng chứng accuracy tăng hoặc hệ thống đã đáng tin cậy.

## Kết quả quan trọng nhất

Mẫu `face_real_001.jpg` có nhãn nguồn REAL, metadata ghi
`RajuFace/140k-Real-and-Fake-Faces`; `original_path` trống. SHA256 khớp metadata,
nhưng chưa có ảnh gốc hoặc bằng chứng độc lập để xác minh ground truth.
Không suy luận nhãn thật/giả từ việc nhìn ảnh hoặc từ heatmap.

| Biến thể trên cùng mẫu | AI score |
|---|---:|
| File hiện có | 0,9965108 |
| Resize 192 rồi khôi phục | 0,9977728 |
| Tăng sáng 5% | 0,9961346 |
| JPEG quality 70 | 0,00008579 |
| JPEG quality 40 | 0,00006557 |

Đây là thay đổi dự đoán rất lớn khi lưu JPEG lại. Chưa xác định nguyên nhân nhân quả;
không thể từ một mẫu kết luận model chỉ học nhiễu JPEG. Kết quả đủ để cảnh báo rằng
độ ổn định chưa được chứng minh. Web hiện hiển thị cảnh báo này trong nhánh ảnh AI.

RGB, resize PIL bilinear 224×224 và normalization `(RGB/255 - 0.5)/0.5` được tính
độc lập rồi đối chiếu với processor: sai khác cực đại **0**. Label mapping đúng
AI=0, hum=1. Các kiểm tra này chưa xác nhận được ground truth hoặc chất lượng tổng quát.

## Direct CAM và kiểm chứng toán học

SigLIP dùng mean pooling token rồi Linear. Tính đóng góp có dấu của mỗi token
`M_i = sum_k(w_k A_ik)`. `mean(M_i) + bias` tái tạo logit AI.
Không dùng bản đồ đã ReLU/chuẩn hóa để tái tạo logit.

Trên mẫu thật chạy checkpoint: logit AI **4,77136755**, sai khác tái tạo **0**;
chênh lệch lớn nhất giữa Direct CAM và Grad-CAM sau chuẩn hóa **2,3842e-7**.
Mỗi lần giải thích ảnh kiểm tra trong dung sai 1e-4; nếu không khớp sẽ trả
UNAVAILABLE và giữ nguyên dự đoán. Unit tests kiểm tra cả hai lớp và gradient sai phân hữu hạn.
Việc hai phương pháp khớp là tính chất của mean pooling + Linear tại lớp này,
không phải đánh giá độc lập về chất lượng lời giải thích.

## Reliability trên dữ liệu đã quan sát

Tính lại từ 100 kết quả phát triển đã có, không chạy train/calibration hoặc đổi ngưỡng:

- Confusion matrix tại 0,5: TN=29, FP=21, FN=25, TP=25, đúng 54/100.
- Brier score: **0,44903**.
- ECE lớp dương: **0,44863**, 10 bin đều theo AI score; so trung bình điểm với tỷ lệ
  nhãn nguồn FAKE trong bin. Đây không phải cách ECE theo confidence lớp thắng.
- JSON có dữ liệu từng bin để dựng reliability diagram; chưa tạo biểu đồ riêng.

Tập này đã được quan sát nhiều lần, nhãn từ metadata, nguồn FAKE là StyleGAN;
không phải test độc lập, không đo chất lượng phát hiện face-swap và không đại diện
cho phân phối thực tế. Không diễn giải các con số này như calibration sản phẩm.

## Deletion/insertion: một nghiên cứu trường hợp

Dùng ảnh đầu vào model 224×224, patch 16×16, baseline xám RGB128, các mức che
0/25/50/75/100%; so CAM giảm dần, tăng dần và ba hoán vị ngẫu nhiên seed42.

| Thứ tự | Deletion AUC ↓ | Insertion AUC ↑ |
|---|---:|---:|
| CAM giảm dần | 0,25121 | 0,99862 |
| CAM tăng dần | 0,99862 | 0,25121 |
| Random 0 | 0,99705 | 0,99776 |
| Random 1 | 0,99799 | 0,99754 |
| Random 2 | 0,99797 | 0,99701 |

CAM có ảnh hưởng tới score trên mẫu này. Tuy nhiên score softmax bão hòa, chỉ có
năm mốc và che patch tạo ảnh ngoài phân phối. Baseline xám cũng có thể nhận điểm
AI cao. Đây không chứng minh nguyên nhân thị giác, chất lượng định vị hoặc độ
trung thực tổng quát; chưa có kết quả trên nhiều ảnh hoặc nhiều baseline che.

## Giao diện, ROI và vòng đời dữ liệu

Đã thêm ảnh gốc / heatmap / chồng lớp, điều chỉnh độ đậm 0–100%, tên lớp mục tiêu,
target layer, lưới gốc và tọa độ ROI. Ba chế độ và slider 0/100% được kiểm tra trực
quan trên trình duyệt với ảnh thực, Direct CAM check hiện đúng. Video vẫn chỉ
giải thích một frame có điểm cao nhất; chưa có top-K/on-demand hoặc chẩn đoán riêng từng head.

Heat overlay PNG lưu alpha theo cường độ đóng góp; slider nhân alpha này nên 100%
không đồng nghĩa che kín toàn ảnh. Bản đồ không có đóng góp dương giữ nguyên ảnh nền.
Giới hạn cạnh dài 480px cho từng ảnh trả về; JSON tải xuống bỏ các ảnh base64.

Unit test dùng ảnh tọa độ RGB để kiểm tra ROI pixels đúng bounds trên crop mặt,
resize cubic đúng, PNG alpha đúng kích thước. Không phủ ROI lên toàn frame;
không tuyên bố đã kiểm tra trực quan luồng video trong lần nâng cấp này.

Tests API xác nhận xóa thủ công và sweep TTL đều xóa thư mục job, heatmap giả lập,
video xem lại và kết quả trong registry; endpoint trả 404, raw input bị xóa sau xử lý,
response API `Cache-Control: no-store`. Không thể thu hồi bản đã tải xuống hoặc
chụp màn hình của người dùng. File báo cáo nghiên cứu trong `outputs/` không phải job,
không thuộc TTL và được giữ để tái lập.

## Chạy lại

`python scripts/evaluate_xai_reliability.py --output outputs/xai-reliability-NEW`

Báo cáo đầy đủ và ảnh mẫu: `outputs/xai-reliability-20261202/report.json`.
Script dùng checkpoint cục bộ, batch1 CPU, không truy cập mạng; thời gian một lần
inference + explanation sau load trên mẫu gốc khoảng 1,35 giây trong lần đo này.
Đây không phải benchmark CPU/RAM đầy đủ, không bao gồm cold load hoặc video.

Đã hoàn thành kiểm tra nhãn/processor, ROI, xóa theo TTL, UI ảnh, Direct CAM và
case study faithfulness. Còn cần nguồn nhãn đáng tin cậy, tập test độc lập,
mask ground truth để tính IoU, sanity check tham số, đánh giá nhiều mẫu và thử
các phương pháp/lớp XAI khác. Chưa hiệu chỉnh xác suất.
