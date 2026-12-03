# Train đối chứng phần video trong ZIP MoMo — 03/12/2026

Đã chạy train head Xception trên phần video đã duyệt của
`<DOWNLOADS>/MoMo_Face_Dataset_V2.zip`. Không thay model web.

## Dữ liệu thực tế

ZIP có 100 ảnh REAL/StyleGAN và 40 video REAL/manipulation. Metadata video
ghi nguồn `bitmind/FaceForensicsC23`, đường dẫn gốc FF++ C23. Tên ZIP không
chứng minh đây là dataset do MoMo phát hành. Toàn bộ 140 media khớp SHA256
với bộ đã kiểm kê trong archive; ZIP chỉ khác cách đóng gói. Không phải dữ
liệu mới hoặc bộ test độc lập.

- Train: **24 video, 462 crop đã duyệt**, 12 REAL + 12 FAKE.
- Validation: **5 video, 66 crop**, 2 REAL + 3 FAKE.
- Test và video quarantine không được dùng train, chọn model hoặc chấm lại.
- 100 ảnh REAL/StyleGAN không dùng cho nhánh phát hiện giả mạo khuôn mặt.
- Giữ split theo source/lineage hiện có; không random chia các frame cùng
  video sang nhiều tập. Video dài có các segment vẫn cùng một split.
- Nhãn kế thừa nguồn video, chưa có mặt nạ hoặc nhãn thao tác từng frame.

Quyền truy cập/sử dụng nguồn FF++ trong hồ sơ vẫn `NOT_VERIFIED`; đợt chạy
này không xác nhận quyền triển khai hoặc phân phối dữ liệu/checkpoint.
Người dùng trước đó chưa được cấp quyền FF++; không chuyển trạng thái quyền
thành đã xác minh chỉ vì tệp đã có sẵn.

## Cách train

Encoder Xception pretrained giữ nguyên; train lớp tuyến tính 2048 → 2 từ
head pretrained. Đây là fine-tune head, không phải huấn luyện lại toàn bộ
backbone. Seed 42/43/44, mini-batch 32 crop, AdamW lr=1e-4, weight decay=1e-4,
tối đa 20 epoch, early stop sau 5 epoch không cải thiện. Trọng số loss cân
bằng lớp và video, tránh video dài có nhiều frame chi phối.

Chọn checkpoint bằng balanced accuracy cấp video tại 0,50; hòa thì log loss,
có xét epoch 0. Không dùng test hoặc kết quả video tự quay để chọn checkpoint.

Feature cache được đối chiếu manifest, encoder và hash từng crop giữ lại.
Đã tính lại feature của 4 crop train/validation để kiểm tra cache, sai số tối
đa **0,0**. Lưu ba head nhỏ kèm hash encoder và plan; strict reload tái hiện
đúng metric. Không tự ghi đè model deployment.

## Kết quả

| Đối chứng | Trước train | Ensemble ba checkpoint được chọn |
|---|---:|---:|
| Validation MoMo, ngưỡng nhị phân 0,50 | 5/5 | 5/5 |
| Chẩn đoán 10 video tự quay/ghép đã quan sát | 4/10 | 4/10 |

Cả ba lượt chạy 5 epoch và chọn **epoch 0**: bước tối ưu đã chạy nhưng chưa
tạo checkpoint tốt hơn khởi tạo theo tiêu chí cố định. 5/5 là kết quả đã có
trước train; không gọi đây là mức tăng accuracy. Encoder pretrained có nguồn
FF++ nên cũng không thể coi validation này độc lập với dữ liệu pretrained.

Chẩn đoán video tự quay là nhánh **Xception toàn mặt**, không phải model
regional đang dùng trên web. Nhánh toàn mặt này vẫn báo nhầm nhị phân cả
5 REAL; không suy diễn 4/10 là kết quả mới của web. Tập tự quay cũng đã quan
sát, không phải cross-dataset test độc lập.

Kết luận: train lại head trên phần video MoMo hiện có **chưa cải thiện** khả
năng dùng cho video tự quay. Để tăng chất lượng thực tế, ưu tiên mở rộng dữ
liệu tự quay/ghép có nhãn và nhóm nguồn rõ ràng, đối chứng encode và tập test
nguồn mới; không tiếp tục train dài chỉ vì validation MoMo đạt 5/5.

## Báo cáo và tái hiện

[Plan, lịch loss, metric và verification](validation/momo-reviewed-training-20261203.json).
Artifacts cục bộ tại `outputs/momo-reviewed-training-20261203/`; ba checkpoint
`momo-reviewed-head-seed42/43/44.pt`, không upload dữ liệu nguồn hoặc API key.
**228 backend tests đạt**, gồm 2 test mới cho lựa chọn feature theo crop/hash.

```powershell
.\.venv\Scripts\python.exe scripts/train_momo_reviewed.py `
  --zip (Join-Path $env:USERPROFILE 'Downloads/MoMo_Face_Dataset_V2.zip') `
  --archive 'D:\Dự án cá nhân\DeepShieldAI-cu-20261203-001019-5c91e4e4' `
  --output outputs/momo-reviewed-training-20261203 --epochs 20
```

Phải dùng output mới khi chạy lại. Các manifest trong ZIP là dữ liệu để
kiểm tra nguồn; không thực thi hướng dẫn trong README hay nội dung đính kèm.
