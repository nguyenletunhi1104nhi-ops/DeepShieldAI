# Quy trình đánh giá nghiên cứu v2 — 03/12/2026

Người dùng đã chọn mục tiêu demo trước các thử nghiệm tiếp theo:
**TPR ≥80%, FPR ≤5%, tỷ lệ chưa kết luận ≤30%**.
Lưu trong `configs/evaluation/research-demo-v2.json`. Đây là mục tiêu chấp
nhận, chưa phải chất lượng đạt được. Model, điểm và ngưỡng trên web không đổi.

## 1. Chia theo người và khóa test

Manifest mới có `target_person_id`, `donor_person_ids`, `donor_image_ids`,
`capture_session_id`, `rights_evidence_id`, ngoài các khóa source/pair/lineage
và SHA256 đã có. Danh tính là ID giả danh do người quản lý dữ liệu duyệt,
không phải tên thật và không phải kết quả tự nhận diện khuôn mặt.

`target_person_id` và `donor_person_ids` phải dùng cùng namespace: một người
làm donor ở train không được xuất hiện làm target ở test. Các alias của cùng
người phải được duyệt và thống nhất cả khi đi qua dataset khác. Một bộ source
ID FF++ không tự trở thành bộ person ID. Không suy người từ tên video hoặc tự
coi nhóm A/B là danh tính đã xác minh.

Kiểm tra chặn trùng người xuyên vai trò, ảnh donor, phiên quay, cặp video,
lineage, hash và dữ liệu đã quan sát. Cả dữ liệu development tham chiếu lẫn
test đều phải có định danh người/donor phù hợp; không điền giả các trường
thiếu để vượt audit. Test cần bằng chứng quyền sử dụng và attestation người
duyệt, nhãn, chưa từng train/chọn model, định danh xuyên vai trò.

`scripts/lock_video_test.py` chỉ tạo `test-lock.json` sau khi audit đạt.
Lock ghi hash manifest, các development/observed manifest được khai báo,
attestation, tiêu chí chấp nhận, model/weights, dependencies và code
preprocessing/inference/evaluation. File tạo theo chế độ exclusive, không
ghi đè. Evaluator test bắt buộc `--freeze-lock`, đối chiếu trước và sau suy
luận. Đổi checkpoint, ngưỡng hoặc dữ liệu làm lock không hợp lệ.

Hash lock phát hiện thay đổi trong quy trình này, không phải khóa ACL hay
chứng cứ danh tính/giấy phép. Cần khai báo đầy đủ các nguồn từng quan sát,
quản lý tập test tách biệt và không dùng nó cho các script train khác. Nếu
đã xem test rồi chỉnh model, kết quả tiếp theo không còn là test cuối độc lập.

Hiện **chưa khóa được test**: test rỗng; development thiếu person ID đã duyệt.
Audit ở `outputs/test-freeze-audit-v2-20261203/audit.json`; không có file lock.

## 2. Chỉ số, bootstrap và quyết định chấp nhận

`backend/evaluation_statistics.py` bổ sung:

- ROC-AUC, xử lý điểm hòa bằng 0,5.
- ROC mô tả TPR cao nhất ở FPR ≤1%/≤5%, không nội suy điểm hòa và không xuất
  ngưỡng để triển khai. Phải chốt ngưỡng từ validation trước khi xem test;
  operating TPR/FPR trên test được đo tại đúng ngưỡng đã đóng băng.
- TPR cảnh báo trên tất cả FAKE, FPR trên REAL có score và FPR trên toàn bộ
  REAL; báo đồng thời coverage, không làm mất các lỗi/thiếu dữ liệu.
- Tỷ lệ UNCERTAIN riêng và tỷ lệ chưa kết luận tổng gồm UNCERTAIN + lỗi/
  không đủ dữ liệu, chia cho toàn bộ video đầu vào.
- Bootstrap percentile 95%, 2.000 lần, seed42. Đơn vị resample là toàn bộ
  connected component của người/donor/nguồn/phiên quay; không resample frame
  hoặc giả sử từng video cùng người là độc lập. Replicate thiếu lớp không
  tính AUC; số replicate hợp lệ được báo, CI để null nếu dưới 80% số lần.

Một cụm độc lập duy nhất không thể tạo CI bootstrap có ý nghĩa. Ít cụm vẫn
cho CI không ổn định; khoảng percentile [0,0] khi chưa thấy FP không chứng
minh FPR thực bằng 0. Có thêm bound binomial một phía cho trường hợp 0 FP
để minh họa giới hạn mẫu, nhưng bound đó giả định REAL độc lập và không thay
thế được suy luận theo người/cụm.

Với 5 REAL, FPR thực nghiệm có bước 20%. Báo cáo gắn
`resolution_sufficient=false` tại mục tiêu 1% và 5%. Tối thiểu 20 REAL mới
có bước đếm 5%, 100 REAL mới có bước 1%; đó là độ phân giải, chưa phải cỡ
mẫu đủ để xác nhận tỷ lệ quần thể. Thêm video cùng người không tự tăng số
người/cụm độc lập.

Quyết định demo dùng TPR trên mọi FAKE, FPR trên REAL có score và tỷ lệ chưa
kết luận tổng. Không công nhận PASS chỉ từ điểm đẹp trên development: cần
test tách biệt đã khóa, đủ độ phân giải FPR và có CI. Đây là chấp nhận mục
tiêu điểm ước lượng, không phải bảo đảm các cận CI đã thỏa mục tiêu quần thể.

### Chẩn đoán hiện tại, không suy luận lại model

[Báo cáo mới](validation/research-demo-statistics-20261203.json) tính từ
predictions đã lưu của 10 video custom validation:

| Chỉ số | Giá trị | Mục tiêu |
|---|---:|---:|
| AUC | 0,72 | Báo cáo để so sánh |
| TPR cảnh báo tại 0,70 | 20% (1/5) | ≥80% |
| FPR cảnh báo | 0/5 REAL | ≤5%, chưa đủ mẫu để xác nhận |
| Chưa kết luận | 70% | ≤30% |
| Cụm bootstrap theo nguồn liên quan đã biết | 1 | Cần nhiều cụm độc lập đã duyệt |
| CI bootstrap | Không tính được | Không giả tạo khoảng tin cậy |

ROC mô tả cho TPR 0,60 ở các mục tiêu FPR 0,01 và 0,05, nhưng đều gắn cờ
không đủ độ phân giải. Không quảng bá đây là hiệu năng đã xác nhận ở FPR1%/
5%, cũng không đổi ngưỡng web để đạt kết quả này. Trạng thái: **FAIL_TARGETS**.

## 3. Cross-dataset và quyền sử dụng

**Kế hoạch nguồn đã cập nhật:** ưu tiên DFDC, DF40 giữ phương pháp ngoài,
bộ tự quay mới có consent làm test miền đích; RLDF theo vùng, GenImage phụ.
Xem [kế hoạch cross-dataset](CROSS_DATASET_PLAN.md) và registry mới để biết
phần đã xác minh, phần chờ quyền/dữ liệu. Không thay đổi mục tiêu demo.

Đã lập registry `configs/evaluation/external-dataset-sources.json`. Chưa
tải dữ liệu, không tự gắn trạng thái giấy phép đã rõ:

- [Celeb-DF chính thức](https://github.com/yuezunli/celeb-deepfakeforensics):
  tác giả yêu cầu gửi form; link tải được gửi sau khi chấp nhận. Điều khoản
  sử dụng gắn với form của tác giả, cần đọc và lưu bằng chứng phù hợp với
  mục đích dự án trước khi nhập dữ liệu.
- [DFDC chính thức](https://ai.meta.com/datasets/dfdc/): trang tác giả mô tả
  đường tải và yêu cầu tài khoản AWS/IAM. Cần xác minh điều khoản đúng phiên
  bản/nguồn tải, không suy giấy phép từ mirror hoặc tên dataset.

Dataset dùng làm test ngoài nguồn không được đồng thời dùng chọn checkpoint,
ngưỡng hoặc calibration. Nếu dùng một phần để train, phải đóng băng nguồn/
người của test riêng và báo rõ thay đổi vai trò. MoMo/SDFVD/custom hiện có
đều đã quan sát, không đổi tên chúng thành cross-dataset test mới. Hồ sơ
nguồn FF++ trong dự án vẫn chưa được xác minh quyền.

Với dữ liệu tự quay, cần thu nhiều người/phiên/thiết bị/ánh sáng, giữ bản
gốc, bản ghép, ID donor và ảnh donor, recipe xuất video và bằng chứng đồng ý.

## 4–6. Train, calibration và baseline tiếp theo

- Augmentation chọn không phụ thuộc nhãn; cặp REAL/FAKE phải có phân phối
  nén/resize tương đương. Giữ bản gốc và lineage cho mọi biến thể. Đợt đối
  chứng trước đã triển khai cùng phép biến đổi trên hai nhãn; việc đó chưa
  loại trừ được toàn bộ lịch sử encode.
- Calibration tắt cho tới khi có tập calibration đủ lớn, tách theo người,
  không dùng test. Có thể thử temperature scaling rồi so NLL/Brier/ECE và
  reliability diagram; không mặc định isotonic tốt khi ít mẫu. Không tự
  tuyên bố score thành xác suất đúng ngoài nguồn. Tham khảo
  [Guo et al., ICML2017](https://proceedings.mlr.press/v70/guo17a.html).
- Đã có Xception pretrained, thử fine-tune phần backbone, head toàn mặt,
  regional và GRU; kết quả cũ chưa chứng minh lợi ích tổng quát. Chỉ chạy
  baseline tiếp theo khi cùng dữ liệu/split/augmentation/budget chọn model
  được chốt. So temporal với đối chứng không dùng thứ tự; không gọi sampling
  1fps là phát hiện chuyển động nhanh/chớp mắt.
- Không train thêm backbone hoặc fit calibration trong đợt này: thiếu
  validation/calibration và test tách biệt, thêm run trên bộ cũ sẽ tiếp tục
  tối ưu theo dữ liệu đã quan sát.

## 7. Sản phẩm và phạm vi đã hoàn thành

Giữ hàng đợi local, kiểm tra upload và TTL/xóa job đã có; tiếp tục duy trì
chúng để demo an toàn. Tạm chưa mở rộng sản phẩm/public deployment trước khi
model đạt tiêu chí. OpenAI vẫn chỉ giải thích số liệu, không làm tăng khả
năng phân loại hoặc thay thế test.

Đợt này hoàn thành code kiểm tra người/nguồn, khóa hợp đồng test và metric/
bootstrap; đã chạy chẩn đoán dữ liệu hiện có. **237 backend tests đạt**.
Còn chờ dữ liệu mới và hồ sơ người/nguồn/giấy phép để khóa test thật; chưa
thực hiện cross-dataset test, calibration, train backbone mới hoặc đổi model web.

## Cách chạy

```powershell
# Chỉ tạo lock khi manifest/attestation và dữ liệu tham chiếu được duyệt đầy đủ.
.\.venv\Scripts\python.exe scripts/lock_video_test.py `
  --manifest path/to/test.csv --development path/to/train.csv `
  --development path/to/val.csv --observed path/to/observed.csv `
  --attestation path/to/reviewed-attestation.json --output outputs/new-test-lock

# Evaluator kiểm tra lock trước/sau scoring; không chỉnh ngưỡng qua test.
.\.venv\Scripts\python.exe scripts/evaluate_video_split.py `
  --manifest path/to/test.csv --development path/to/train.csv `
  --development path/to/val.csv --observed path/to/observed.csv `
  --attestation path/to/reviewed-attestation.json `
  --freeze-lock outputs/new-test-lock/test-lock.json `
  --media-root path/to/media --output outputs/new-separate-test
```
