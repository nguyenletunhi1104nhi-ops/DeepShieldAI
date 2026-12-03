# Hướng dữ liệu và đánh giá ngoài nguồn — 03/12/2026

Đã chốt hướng theo yêu cầu người dùng. Cấu hình thực thi kế hoạch:
`configs/evaluation/cross-dataset-plan-v1.json`; nguồn và trạng thái truy cập:
`configs/evaluation/external-dataset-sources.json`.

**Trạng thái thực tế:** chưa có DFDC hoặc quyền tải theo xác nhận của người
dùng. Đợt này chỉ kiểm tra nguồn/metadata công khai, chuẩn bị intake và cập
nhật kế hoạch. Không tải media mới, train, chấm tập mới hay thay model web.

## Vai trò từng nguồn

| Nguồn | Vai trò dự kiến | Điều kiện còn thiếu |
|---|---|---|
| DFDC | Nguồn phát triển chính; train/validation/calibration/internal-test tách theo người và lineage | Bản tải hợp lệ, điều khoản phiên bản, actor/donor mapping đã duyệt |
| DF40 | Đánh giá phương pháp ghép chưa dùng phát triển; trước tiên chỉ video face-swap | Quyền nguồn thành phần, phương pháp giữ riêng, kiểm tra người/nguồn |
| Bộ tự quay mới có consent | Test cuối ở miền điện thoại/nén mạng xã hội | Người/ảnh donor/phiên quay mới, bản gốc, quy trình ghép và bằng chứng đồng ý |
| RLDF | Chẩn đoán theo vùng mắt/miệng và mask trên ảnh/frame | Đối chiếu điều khoản nguồn, nhãn/mask, lineage và exposure pretrained |
| GenImage | Tham khảo phụ cho nhánh ảnh AI | Quyền sử dụng và chia theo generator/nguồn; không trộn vào nhãn video ghép mặt |
| Celeb-DF | Nguồn ngoài bổ sung nếu được cấp quyền | Xác minh danh tính và split; không mặc định official split tách người |

### Những điều đã kiểm tra từ nguồn chính thức

- [Meta DFDC](https://ai.meta.com/datasets/dfdc/) mô tả diễn viên được trả tiền
  và đồng ý cho tạo/chỉnh sửa dữ liệu; bản full khoảng 124 nghìn video, tám
  phương pháp. [Bài báo](https://arxiv.org/html/2006.07397) nêu nguồn thu từ
  3.426 diễn viên và phân nhóm subject trong thiết kế của tác giả. Đây không
  phải số người đã kiểm đếm trong dữ liệu cục bộ: chưa có bản tải. Chưa xác
  nhận actor ID/mapping có đủ trong bản sẽ nhận; không suy actor từ filename,
  chunk hoặc trường `original`.
- [DF40](https://github.com/YZY-stack/DF40) công bố 40 phương pháp và điều
  khoản CC BY-NC 4.0 cho code/dataset; nhiều phần dùng FF++/Celeb-DF. Chỉ đổi
  phương pháp ghép không tạo ra người/nguồn độc lập. Phần tổng hợp toàn mặt
  là nhánh ảnh riêng, không coi toàn bộ DF40 là video.
- [RLDF README](https://github.com/RLDF-Dataset/RLDF) hiện đã dẫn tới sample
  và evaluation/test trên [Hugging Face](https://huggingface.co/datasets/RLDF/RLDF-benchmark).
  Bản train đầy đủ vẫn được hẹn sau khi nhận bài. Đây là cập nhật so với
  mô tả chỉ “sẽ phát hành”.
- Kiểm tra API metadata RLDF ngày 03/12/2026 tại revision
  `654c352b80a18de006e4b1fe05e0f8ce18d9844c`: thấy file JPG/NPY, thư mục
  `Test` và vùng mắt/miệng/mũi/lông mày; chưa tải hoặc giải mã file. Card ghi
  CC BY 4.0, nhưng [datasheet trong bài báo](https://arxiv.org/html/2610.21438v1)
  yêu cầu tuân thủ điều khoản FF++ và công cụ ghép, giới hạn nghiên cứu phi
  thương mại. **Chưa coi quyền sử dụng đã được giải quyết.** Chi tiết kiểm tra
  chỉ metadata ở [báo cáo](validation/external-source-review-20261203.json).
- [GenImage](https://genimage-dataset.github.io/) công bố CC BY-NC-SA 4.0 cùng
  điều khoản bổ sung; nội dung ảnh rộng. Không dùng license bài báo để thay
  cho license dataset hoặc cấp lại quyền nguồn thành phần.

Số AUC/TPR/từ chối kết luận từ demo Hugging Face mà người dùng trích dẫn chưa
được tái hiện. Trang model không đọc được bằng công cụ web trong lượt kiểm
tra này. Không ghi chúng thành kết quả DeepShieldAI, và chưa xác nhận nhận
định về overlap danh tính Celeb-DF từ riêng demo đó.

## Quy trình đưa dữ liệu vào dự án

1. Lấy release từ đường tải được tác giả cho phép; lưu nguồn, revision/hash,
   điều khoản và bằng chứng quyền. Không gửi credential qua chat hoặc Git.
2. Intake chỉ kiểm kê file, nhãn publisher và liên kết bản gốc. Mọi bản nhập
   mặc định `quarantine`, `training_allowed=False`. Giải mã, chất lượng, nhãn
   và định danh phải được duyệt trước khi chuyển vai trò.
3. Duyệt ID người trong video lẫn donor, ảnh donor, các alias và phiên quay.
   Nối mọi cặp/biến thể/nén lại cùng lineage. Không phân biệt người chỉ bằng
   hash video; hash khác không chứng minh người khác.
4. Chốt train/validation/calibration/internal-test theo connected component,
   rồi chọn nguồn và phương pháp ngoài giữ riêng. Kiểm tra cả exposure từ
   encoder pretrained FF++. Nếu không xác minh được người/nguồn, chỉ báo là
   chẩn đoán cross-method hoặc source-level; không gọi test person-disjoint.
5. Chốt danh sách phương pháp giữ lại trước khi xem score. Dùng validation
   chọn checkpoint/ngưỡng; calibration fit riêng. Khóa test bằng công cụ đã
   có. Test ngoài đã dùng để sửa model phải chuyển thành development.
6. Áp dụng nén/resize không phụ thuộc nhãn cho cả REAL/FAKE. So baseline trên
   cùng frame/crop/split và ngân sách chọn model. Temporal phải so với cách
   gộp không dùng thứ tự, không gán sampling 1fps thành phát hiện chớp mắt.
7. Báo cáo riêng từng dataset/task: AUC, ROC TPR@FPR1%/5% có cảnh báo độ phân
   giải mẫu, TPR/FPR ở ngưỡng đã đóng băng, UNCERTAIN/lỗi và bootstrap cụm95%.
   Mục tiêu demo vẫn TPR≥80%, FPR≤5%, chưa kết luận≤30%; không lấy accuracy
   hoặc AUC của tác giả làm chất lượng của dự án.

## Công cụ intake DFDC đã chuẩn bị

`scripts/prepare_dfdc_intake.py` đọc `metadata.json` của release cục bộ:

- Kiểm tra schema/nhãn, đường dẫn an toàn, ID trùng, SHA256, media bị thiếu.
- Ghi publisher split để truy vết, **không tự nhận làm split của dự án**.
- Nối `original` thành source-video lineage, không biến nó thành actor/donor ID.
- Không giải mã, tạo crop, suy luận hoặc cấp quyền train. Thiếu media/parent
  vẫn được ghi rõ; schema lạ dừng để duyệt adapter.

```powershell
.\.venv\Scripts\python.exe scripts/prepare_dfdc_intake.py `
  --source '<LOCAL_DFDC_RELEASE>' --release '<ACTUAL_RELEASE_VERSION>' `
  --output outputs/dfdc-intake-v1
```

Output là `intake.csv` và `summary.json` cục bộ. Đây không phải manifest đã
được nhận vào train/test. Chưa có data thật để chạy công cụ ngoài fixture test.

## Công bố và bước tiếp theo

Không đưa media, crop, mask hoặc feature cache lên GitHub. `.gitignore` đã
chặn thêm các loại media/weight phổ biến. Model mới không được công bố tự
động; cần review riêng quyền của weights, nguồn train và điều khoản NC/SA.
Ba regional head đã tracked là artifact lịch sử; đợt này không xóa/rewrite
lịch sử hoặc tuyên bố quyền của chúng đã được giải quyết.

Giữ bộ local đã dùng trước là development. Sáu video Internet mới chỉ là
ứng viên chưa xác minh nhãn/nguồn/quyền, chưa chấm model. Chúng không thay
được bộ tự quay có consent hoặc test đủ người độc lập.

**Bước thực tế kế tiếp:** có quyền và tải một release/subset DFDC phù hợp
qua [đường chính thức](https://ai.meta.com/datasets/dfdc/), cung cấp thư mục
cục bộ để chạy intake. Chưa tạo tài khoản AWS, điền/gửi đơn hoặc tải cả bộ
lớn thay người dùng. Trong lúc chờ, có thể chuẩn bị thu bộ điện thoại mới
với consent và bản ghép có recipe; không tăng epoch trên bộ cũ để đuổi số.
