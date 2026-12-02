# Fine-tune một phần backbone toàn mặt

## Kết quả thực chạy ngày 28/11/2026

Đã cache đủ 400 prefix toàn mặt và chạy 3 epoch; chọn epoch 3 theo video validation
log loss. Chưa có bằng chứng cải thiện tổng thể để đổi model web.

| Phương án, cùng 22 video validation | Binary đúng tại 0,5 | Video log loss |
|---|---:|---:|
| Pretrained toàn mặt | 13/22 (59,09%) | 0,749140 |
| Dịch crop vào trong ảnh, checkpoint giữ nguyên | 13/22 (59,09%) | 0,777467 |
| Fine-tune conv4 + classifier, crop cũ | 11/22 (50,00%) | 0,687277 |

Log loss epoch 1/2/3 lần lượt 0,720368 / 0,699958 / 0,687277;
binary accuracy 54,55% / 54,55% / 50,00%. Không đổi epoch hoặc ngưỡng báo cáo
để chọn số accuracy cao hơn sau khi đã xem kết quả.

Theo ngưỡng giao diện 0,30/0,70 của checkpoint được chọn:

| Nhãn nguồn | Chưa phát hiện / REAL | Cảnh báo / FAKE | UNCERTAIN |
|---|---:|---:|---:|
| REAL (11) | 4 | 0 | 7 |
| FAKE (11) | 3 | 2 | 6 |

Cảnh báo FAKE tăng từ 1 lên 2 video, nhưng số trường hợp chưa kết luận tăng
và accuracy nhị phân giảm. Đây là thay đổi trên validation nhỏ đã quan sát,
không phải bằng chứng đủ để triển khai hoặc khẳng định giảm bỏ sót ngoài nguồn.

Kiểm chứng checkpoint xác nhận chỉ bốn tensor thay đổi:
`conv4.conv1.weight`, `conv4.pointwise.weight`, `last_linear.weight`, `last_linear.bias`.
Toàn bộ prefix và mọi tensor BatchNorm giữ nguyên. Nạp strict thành công,
metrics validation tái tính khớp, score full-network khớp cached-prefix, sai khác 0.
9 kiểm thử mới liên quan đến crop biên và partial-backbone đạt.

Cache prefix mất khoảng 548,09 giây; toàn bộ run khoảng 622,48 giây trên CPU,
không phải benchmark phần cứng kiểm soát. Checkpoint 87.753.621 byte:
`outputs/training/sdfvd-full-tail-v1/full_face_tail_best.pth`, SHA-256
`7a807de70b22eab4d919d3961fbdda6f7ded0b2ec268471f0a55ed6af37f9a63`.
Đã lưu artifact riêng, không cập nhật checkpoint web.

- [Thông số](validation/sdfvd-full-tail-v1-run.json)
- [Lịch sử và kết quả](validation/sdfvd-full-tail-v1-report.json)
- [Kiểm chứng](validation/sdfvd-full-tail-v1-verification.json)

## Thiết kế thử nghiệm

Sau ablation crop sát biên không cải thiện checkpoint cũ, run này giữ contract
toàn mặt ban đầu: reflection square, lề 20%, 256×256 RGB, mean/std 0,5.
Nguồn SDFVD v1 và split phát triển không đổi: train 84 video / 317 crop,
validation 22 video / 83 crop theo 42/11 cặp-cảnh, seed 42.
Không dùng MoMo/FF++ để train và không có tập test cuối độc lập.

Khác với lần chỉ học linear head, run này cập nhật **`conv4` cuối của Xception
và `last_linear`**. Tất cả lớp phía trước, BatchNorm affine và running statistics
được đóng băng. Prefix tới `conv3 → bn3 → ReLU` được cache ở dạng float32
1536×8×8, theo từng crop, giúp train phần cuối mà không chạy lại cả mạng mỗi epoch.

Thông số chốt trước run: CPU 4 threads, channels-last; trích prefix batch 2;
train batch 8, tối đa 3 epoch, AdamW với lr conv4 `1e-5`, lr classifier `1e-4`,
weight decay `1e-4`. Không augmentation động. Loss cross entropy cân bằng theo
lớp và video. Chọn theo video validation log loss, có epoch 0, patience 2.
Ngưỡng báo cáo vẫn REAL ≤0,30, FAKE ≥0,70, binary phụ 0,5.

Nhãn video kế thừa cho frame chưa phải annotation vị trí/thời gian thao tác.
Split mới tách cặp/cảnh, chưa chứng minh danh tính/donor tách biệt.
SDFVD đã được xem nhiều lần trong phát triển; kết quả không phải test độc lập.

## Tái lập

```powershell
.\.venv\Scripts\python.exe scripts/train_sdfvd_full_tail.py --cache outputs/feature-cache/sdfvd-full-prefix-v1 --output outputs/training/sdfvd-full-tail-new-run
.\.venv\Scripts\python.exe scripts/verify_sdfvd_full_tail.py --run outputs/training/sdfvd-full-tail-new-run --cache outputs/feature-cache/sdfvd-full-prefix-v1
```

Output phải mới. Run hiện tại: `outputs/training/sdfvd-full-tail-v1`.
`run.json` ghi cấu hình và hash; `report.json` ghi baseline/epoch/metrics;
`full_face_tail_best.pth` là checkpoint full Xception dạng `backbone.*`;
`verification.json` kiểm tra chỉ conv4/classifier thay đổi, BatchNorm/prefix giữ nguyên,
metrics được tái tính và full forward khớp cache.
Không tự thay model web.
