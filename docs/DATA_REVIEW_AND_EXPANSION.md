# Duyệt crop, đối chiếu nhãn và bổ sung dữ liệu — 28/11/2026

## Kết quả thực hiện

Đã xem đủ **253 crop bị gắn cờ** trên 8 contact sheet ở độ phân giải 148×148 mỗi crop:

| Quyết định chất lượng | Số crop | Lý do |
|---|---:|---|
| Giữ ảnh ít chi tiết | 235 | Mặt vẫn nhìn được; giữ các điều kiện nén/độ nét khó thay vì chỉ chọn ảnh sắc nét |
| Giữ padding nhẹ | 4 | Có biên phản chiếu nhưng không lặp vùng đầu rõ như trường hợp bị loại |
| Loại crop có ảnh hưởng padding | 14 | `video_real_012.mp4` bị lặp vùng đầu ở mép trên do reflection padding |

Không đổi nhãn REAL/FAKE theo cảm giác nhìn ảnh hoặc theo dự đoán của model.
Chưa duyệt tay mọi crop còn lại; 435 crop không bị gắn cờ giữ trạng thái kiểm tra tự động.
Không khẳng định các crop giữ lại đều tối ưu để train hoặc mọi vùng thao tác đều đã được xác minh.

Đã tạo bản crop riêng `data/processed/momo-face-crops-reviewed-v2`, giữ nguyên bản v1:

| Split | REAL | FAKE | Tổng |
|---|---:|---:|---:|
| Train | 257 | 205 | 462 |
| Validation | 34 | 32 | 66 |
| Test kỹ thuật đã quan sát | 90 | 56 | 146 |
| Tổng | 381 | 293 | 674 |

674 PNG giữ lại đều đúng RGB 256×256 và hash gốc. Loader kiểm tra split/source/group
không giao nhau đã đọc thành công bản mới. File, video nguồn, nhóm và split không bị đổi.
Chỉ loại 14 crop khỏi danh sách đề xuất; file gốc trong v1 vẫn còn để kiểm tra.
Chưa thay đổi cách padding trên web, chưa tự tạo crop thay thế với contract khác.

Quyết định đã xem được gắn SHA-256 của đúng CSV review; script từ chối áp dụng
quyết định đó vào một danh sách ảnh khác. Quyết định chi tiết:
[momo-visual-review-decisions.csv](validation/momo-visual-review-decisions.csv).

## Nhãn đã xác minh tới đâu?

Đối chiếu **40/40 video MoMo** với chỉ mục ZIP công khai của
[mirror bitmind](https://huggingface.co/datasets/bitmind/FaceForensicsC23), commit
`d8b51023ad41c6620ac70677d3145a1f418417ab`:

- Tên đường dẫn gốc, dung lượng và CRC32 khớp file hiện có.
- Nhãn khớp thư mục `real`/`fake`; nhãn từng crop khớp nhãn và SHA-256 video nguồn.
- Không có nhãn nào bị đảo hoặc sửa: **0 thay đổi nhãn**.
- Chỉ tải khoảng 899 KB chỉ mục archive qua HTTP range; không tải video FF++ bổ sung.

Đây là xác minh **sự tương ứng với nhãn mirror**, không phải chứng thực độc lập từ
nguồn FF++ gốc. CRC32 là kiểm tra đối chiếu, không phải chữ ký mật mã.
Chưa có annotation theo frame/đoạn bị thao tác và chưa xác minh độc lập nội dung REAL/FAKE.
Vì vậy `independent_forensic_label_verified=False` được giữ nguyên.

Người dùng xác nhận **chưa được cấp quyền FF++**. Dữ liệu MoMo vẫn ghi quyền sử dụng
chưa được xác nhận; không train sâu hơn hoặc mở rộng FF++ trong bước này.
Hai file DeepFakeDetection vẫn ở quarantine vì chưa có lineage phù hợp để chia nhóm.

Báo cáo đối chiếu: [momo-reviewed-v2-summary.json](validation/momo-reviewed-v2-summary.json).

## Dữ liệu mới đã tải và kiểm tra

**SDFVD v1** của **Shilpa Kaman và Dr. Aziz Makandar**,
DOI [10.17632/bcmkfgct2s.1](https://doi.org/10.17632/bcmkfgct2s.1).
[Trang công bố chính thức](https://data.mendeley.com/datasets/bcmkfgct2s/1) ghi
53 video gốc, 53 video ghép mặt bằng Remaker AI và giấy phép **CC BY 4.0**.
Nguồn video/ảnh mặt được tác giả nêu là Pexels/Freepik. Đây là ghi nhận giấy phép
ở cấp bộ dữ liệu, chưa phải kiểm toán quyền/đồng ý của từng nội dung gốc.

Đã tải bản ZIP **182.044.263 byte**, SHA-256 khớp checksum nơi công bố:
`734a101fdfd89d5b20ac69f510d6a7cf3b588a145c1993ba2488322ae50d95a5`.
Đã giải nén an toàn và giải mã toàn bộ **106/106 video** thành công.
Không có file/pixel giải mã trùng chính xác trong bộ mới hoặc so với MoMo.
Cả 106 file đều trong giới hạn dung lượng/thời lượng/độ phân giải của web hiện tại.
REAL và FAKE cùng 30 fps và có phân bố kích thước giống nhau trong inventory.

Thư mục dữ liệu mới: `data/external/sdfvd-v1-release/raw/SDFVD`.
Danh sách và metadata: `data/manifests/sdfvd-v1-candidate`.

Đã xem khung đầu của **53/53 cặp tên số** `vN`/`vsN`: bối cảnh tương ứng.
Đây chỉ là kiểm tra hình ảnh đầu clip, chưa xác nhận đồng bộ thời gian toàn video,
donor nguồn hay mọi frame đã thao tác. Riêng cặp 22 có khác tư thế/thời điểm,
cần kiểm tra kỹ hơn trước khi so sánh pixel theo frame.

Giữ toàn bộ bộ mới trong **`external_candidate_holdout`**, một nhóm chung trong lúc
chưa hoàn tất lineage. Chưa chia ngẫu nhiên thành train/val/test và chưa chấm model
trên bộ này. Các số cặp là ứng viên quan hệ, chưa phải nhãn danh tính người.
Không tuyên bố đã loại trừ gần trùng, cùng người giữa các nguồn hay việc model từng thấy dữ liệu này.

Báo cáo tải/kiểm kê: [sdfvd-v1-candidate-summary.json](validation/sdfvd-v1-candidate-summary.json).

## Kiểm chứng và tái lập

22 kiểm thử liên quan đến review, provenance, giới hạn HTTP range, train loader và split đạt.
Không train thêm, không thay model web. Trọng số pretrained và các artifact huấn luyện cũ giữ nguyên.

```powershell
# Đối chiếu chỉ mục mirror, không tải payload video FF++.
.\.venv\Scripts\python.exe scripts/fetch_mirror_zip_index.py --output outputs/new-source-index.json
.\.venv\Scripts\python.exe scripts/finalize_crop_review.py --index outputs/new-source-index.json --output data/processed/momo-reviewed-new-run

# Tải đúng bản công bố SDFVD theo checksum và kiểm kê.
.\.venv\Scripts\python.exe scripts/fetch_sdfvd.py --output data/external/sdfvd-new-run
$env:DEEPSHIELD_FFMPEG = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
.\.venv\Scripts\python.exe scripts/audit_sdfvd.py --release data/external/sdfvd-new-run --output data/manifests/sdfvd-new-run
```

Output phải mới. `finalize_crop_review.py` áp dụng quyết định của lần xem đã ghi nhận,
không phải một AI tự xác minh nhãn hoặc tự xem ảnh mới.
Scripts không gửi video, ảnh mặt hoặc đặc trưng lên dịch vụ ngoài.

## Trước khi train sâu hơn

Ưu tiên hoàn tất nguồn được phép sử dụng cho train và annotation đoạn thao tác;
giữ bộ ngoài nguồn làm ứng viên đánh giá. Cần xác minh lineage/quan hệ nguồn trước
khi chia nhỏ bộ mới. Các nhãn từ model không được dùng thay nhãn công bố.
Tập validation MoMo hiện chỉ 5 video; dữ liệu bổ sung không làm các kết quả cũ tự trở thành benchmark độc lập.
