# Đồng bộ alignment và đánh giá cấp video — 02/12/2026

Đã buộc nhánh regional dùng đúng hình học khi train và kiểm chứng lại trên video
gốc. **Chưa có test độc lập**: người dùng xác nhận chưa có bộ video mới.

## Sửa lệch cấu hình

Trước đây CLI regional từ chối `yunet_5pt`, nhưng web có thể nhận
`DEEPSHIELD_ALIGNMENT=yunet_5pt` rồi adapter regional vẫn lấy cấu hình square.
Đây là cấu hình bị bỏ qua, không phải web đang chạy alignment 5 điểm.

Manifest deployment hiện ghi preprocessing và hash config đã dùng lúc train.
`RegionalDetector` kiểm tra hình học đầu vào, mean/std, interpolation và video
normalization; đối chiếu hash crop config trong từng checkpoint với manifest.
Truyền encoder alignment khác sẽ bị từ chối trước khi load head, thay vì âm thầm
chạy square. API job trả `MODEL_CONFIGURATION_ERROR` và lý do cụ thể.

Hợp đồng hiện tại: crop vuông 256×256, margin 0,2 mỗi cạnh, cubic, phản chiếu
`BORDER_REFLECT_101`, RGB, mean/std 0,5; YuNet cùng checksum; video H264/24fps,
cạnh tối đa720, CRF20; lấy mẫu1fps tối đa30 frame. Nhánh regional cần ít nhất
4 frame hợp lệ và coverage>=0,5. ROI mắt128×64, miệng128×96, giữ định nghĩa đã train.

Đồng bộ với **train custom regional**, không tuyên bố đã đồng bộ YuNet với dlib
của encoder pretrained FF++. Muốn dùng similarity 5 điểm cho regional phải chuẩn
bị ROI trong hệ tọa độ mới và train/đánh giá như phiên bản khác; không đổi warp
trên checkpoint hiện có rồi gọi là sửa accuracy. Model, weights, ngưỡng và cách
trung bình video vẫn giữ nguyên. Nhánh ảnh AI SigLIP tách biệt với đánh giá này.

## Kiểm chứng thực tế

- Chuẩn hóa lại `real_001` và `fake_001` từ file nguồn; SHA nguồn/crop đã đối chiếu.
  Cả **30 frame** khớp chính xác RGB, tensor chuẩn hóa, timestamp và pixels ROI
  mắt/miệng với PNG/metadata train đã lưu.
- Chạy lại **10 video validation** (5 REAL,5 FAKE), không dùng thumbnail/Grad-CAM
  trong benchmark; lấy đúng một điểm tổng hợp cho mỗi video.
- Điểm khớp trung bình ba head trong báo cáo train: sai khác lớn nhất
  **6,5023e-8**, dung sai1e-6. Không chọn seed tốt nhất.

| Chỉ số validation đã quan sát | Kết quả |
|---|---:|
| Video chấm được / tổng | 10/10 |
| Accuracy nhị phân, ngưỡng0,5 | 6/10 |
| Balanced accuracy | 0,60 |
| ROC-AUC cấp video | 0,72 |
| TN / FP / FN / TP | 3 / 2 / 2 / 3 |
| REAL / FAKE / UNCERTAIN theo ngưỡng0,3/0,7 | 2 / 1 / 7 |
| Video FAKE cảnh báo FAKE | 1/5 |
| Video REAL cảnh báo FAKE | 0/5 |

Accuracy nhị phân bao gồm điểm UNCERTAIN được cắt tại0,5. Không nhầm 6/10 với
sáu quyết định giao diện chắc chắn đúng: chỉ3/10 video có nhãn REAL/FAKE, đúng2/3.
Validation chỉ có một nhóm nguồn và đã dùng chọn model; đây không phải test kín,
không có bằng chứng accuracy đã tăng. Mười video không phải hàng trăm mẫu độc lập
chỉ vì có nhiều frame. Nhãn nguồn cũng không xác nhận từng frame bị sửa.

## Kiểm tra tập test hiện có

`test.csv` có **0 video**. Bộ14 video giữ riêng gồm013 và016–021 không được dùng
thay thế: vẫn có donor002, nhóm nguồnA/B hoặc lineage nối dữ liệu phát triển và
đã được quan sát. Split audit ghi các cạnh trùng theo từng video. SDFVD cũng đã
được dùng cho phát triển trước đây; không đổi tên nó thành test độc lập.

Không tính accuracy/test AUC trên tập rỗng và không tạo split bằng cách chia
ngẫu nhiên frame. Quy trình mới lưu `TEST_NOT_ADMITTED` và không gọi model nếu
manifest không qua cổng test. Có cờ `--development-diagnostic` riêng để đánh giá
dữ liệu cũ và ghi nhãn báo cáo đúng vai trò; nó không nâng cấp dữ liệu thành test.

## Chuẩn bị video mới và chạy test riêng

Copy hai template trong `configs/evaluation/` sang thư mục dữ liệu cục bộ.
CSV chỉ có header, JSON mặc định các xác nhận là false để tránh vô tình tự nhận
tập dữ liệu hợp lệ. Không điền xác nhận thay người cung cấp dữ liệu.

Mỗi video cần ID, đường dẫn tương đối dưới media root, SHA256, label0=REAL/1=FAKE,
`split=test`, `training_allowed=False`, nhãn/nguồn/quyền sử dụng, group, pair,
lineage component, và donor cho video FAKE. Dùng `source_ids` dạng JSON array cho
các nguồn/cá nhân liên quan. Gộp tất cả cặp, người nguồn, người donor, clip cùng
buổi quay và bản dẫn xuất thành component; dùng cùng ID người xuyên vai trò donor/
target khi có thông tin, không tạo hai ID để che trùng lặp.

Audit kiểm tra ID video/hash, group/pair/lineage/donor/source_ids không giao dữ
liệu phát triển; phát hiện nội dung test trùng và metadata xung đột. Dùng
`--observed` lặp lại cho các manifest đã từng xem kết quả. Người cung cấp cần
xác nhận chưa dùng dữ liệu để train/chọn model, đã rà nhóm/donor, nhãn và quyền;
đó là xác nhận provenance, không phải bằng chứng so khớp danh tính tự động.
Không xác nhận được exposure trong pretraining, nên báo cáo vẫn ghi unknown.

```powershell
# Audit trước, không inference.
python scripts/evaluate_video_split.py --manifest data/new-test/videos.csv --development data/processed/custom-v3-development-v1/train.csv --development data/processed/custom-v3-development-v1/val.csv --observed data/processed/custom-v3-development-v1/reserved.csv --attestation data/new-test/attestation.json --audit-only --output outputs/new-test-audit

# Khi audit đã đạt, chạy trên media gốc với checkpoint/ngưỡng/policy cố định.
python scripts/evaluate_video_split.py --manifest data/new-test/videos.csv --development data/processed/custom-v3-development-v1/train.csv --development data/processed/custom-v3-development-v1/val.csv --observed data/processed/custom-v3-development-v1/reserved.csv --attestation data/new-test/attestation.json --media-root data/new-test --output outputs/new-test-evaluation
```

Đây là ví dụ đường dẫn, không có bộ `data/new-test` sẵn. Cần cấu hình FFmpeg như
web. Chương trình kiểm tra toàn bộ file/hash trước scoring, lưu frozen plan với
manifest/model/checkpoint hashes, preprocessing, thresholds và sampling policy.
Không train/calibrate/chọn ngưỡng bằng test. Video lỗi/thiếu dữ liệu vẫn nằm trong
coverage và số đếm theo lớp; accuracy/recall/AUC trên các video chấm được ghi rõ
điều kiện. AUROC chỉ trả số khi cả hai lớp có video chấm được, tie tính0,5.

## Artifact và tái lập

- `outputs/video-split-test-audit-20261202/`: test rỗng, không scoring.
- `outputs/video-split-reserved-audit-20261202/`: overlap và lý do từ chối.
- `outputs/video-alignment-validation-20261202/`: frozen plan, điểm từng video/
  frame và summary validation; không chứa thumbnail.
- `outputs/regional-alignment-parity-20261202/verification.json`: pixel và score parity.
- Bản tóm tắt có thể đưa vào Git: `docs/validation/video-alignment-separate-test-20261202.json`.

Script `verify_regional_alignment.py` tái lập kiểm tra pixels/ROI và so điểm với
training report, yêu cầu dữ liệu cục bộ. Kiểm thử tự động bao gồm sai alignment,
test rỗng/thiếu provenance, trùng group/pair/donor/hash, dữ liệu đã quan sát,
coverage/abstention và AUC có tie. Chưa thực hiện test độc lập vì chưa có dữ liệu.
Toàn bộ suite sau thay đổi: **193 tests đạt**; `git diff --check` đạt.
