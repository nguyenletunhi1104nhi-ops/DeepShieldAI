# Xception head — custom V3 development v1

Ngày 01/12/2026. Train: nhóm B, cặp 006–012 và 014–015 (18 video, 289 crop). Validation: nhóm A, cặp 001–005 (10 video, 148 crop). Giữ riêng cặp 013 và 016–021 để tránh nối donor và lỗi coverage; không đánh giá chúng trong lần train này. Các nhóm do người dùng cung cấp.

Chạy một thử nghiệm lớp phân loại cuối, backbone đóng băng, seed 42, AdamW lr 0.0001, tối đa 20 epoch, early stopping patience 5. Chọn bằng balanced accuracy cấp video tại ngưỡng 0.5; hòa thì chọn log loss thấp hơn; epoch 0 được xét. Cân bằng đóng góp theo video và lớp bằng trọng số loss. Tiền xử lý khớp bản crop baseline.

| Chỉ số trên cùng 10 video validation | Trước train | Checkpoint được chọn |
|---|---:|---:|
| Binary accuracy / balanced accuracy | 40.0% | 40.0% |
| REAL recall (specificity) | 0.0% | 0.0% |
| FAKE recall | 80.0% | 80.0% |
| ROC-AUC | 0.240 | 0.240 |
| Cặp có điểm fake cao hơn tham chiếu | 1/5 | 1/5 |
| Video log loss | 1.1040 | 1.0898 |

Epoch chọn: **20**, đã chạy 20 epoch. Thời gian 656.1 giây. Nhãn giao diện ở model được chọn: `{"UNCERTAIN": 3, "FAKE": 7}`. Accuracy nhị phân vẫn tính cả video UNCERTAIN tại ngưỡng 0.5, không phải tỷ lệ kết luận chắc chắn của giao diện.

Checkpoint strict reload thành công; backbone không đổi; cache chỉ chứa train/validation; đối chiếu dự đoán cache với mạng đầy đủ trên 2 crop đạt. Tám kiểm thử training pipeline đạt. **Không thay checkpoint hoặc ngưỡng trên web.**

Validation chỉ có **một nhóm nguồn, năm cặp**; toàn bộ đã được quan sát. Không có test độc lập và chưa xác minh chéo danh tính donor/người đích giữa các vai trò. Không so accuracy subset này trực tiếp với 56.1% của toàn bộ 42 video. Nhãn frame kế thừa nhãn video; chưa có annotation xác minh từng frame.

Kết luận của đợt chạy: **chưa cải thiện accuracy hoặc ROC-AUC**, vẫn báo nhầm 5/5 REAL và bỏ sót 1/5 FAKE ở ngưỡng 0.5. Không đưa checkpoint này lên web. Chỉ có 1/5 cặp mà điểm fake cao hơn tham chiếu, vì vậy chưa có cơ sở để kỳ vọng đổi ngưỡng đơn thuần giải quyết được vấn đề. Cần thêm nhóm nguồn/donor độc lập để đánh giá ổn định; nếu tiếp tục thử mở block cuối, giữ nguyên split và đối chứng epoch 0, không mặc định train sâu hơn sẽ tốt hơn.

Kết quả và checkpoint thử nghiệm: `outputs/training/custom-v3-head-v1/`. [JSON đối chiếu](validation/custom-v3-head-v1-comparison.json). Split: [báo cáo rà dữ liệu](CUSTOM_V3_TRAINING_REVIEW.md).
