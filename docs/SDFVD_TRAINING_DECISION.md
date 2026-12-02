# Chốt nguồn và chia nhóm trước khi train — 28/11/2026

## Quyết định nguồn

Chọn **SDFVD v1** làm dữ liệu phát triển cho phương án toàn mặt + mắt + miệng,
dựa trên giấy phép **CC BY 4.0 do nơi công bố ghi nhận**.
Không đưa dữ liệu MoMo/FF++ vào run này vì người dùng chưa được cấp quyền FF++.

Nguồn chính thức: Shilpa Kaman và Dr. Aziz Makandar,
“SDFVD: Small-scale Deepfake Forgery Video Dataset”, version 1,
[DOI 10.17632/bcmkfgct2s.1](https://doi.org/10.17632/bcmkfgct2s.1).
[Trang bộ dữ liệu](https://data.mendeley.com/datasets/bcmkfgct2s/1) công bố 53 video gốc,
53 video giả mạo bằng Remaker AI và CC BY 4.0. ZIP đã tải khớp checksum công bố.

Theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cần ghi công,
liên kết giấy phép và ghi rõ thay đổi. Những thay đổi dự án đã thực hiện gồm
chuẩn hóa video, lấy mẫu, crop mặt, tách ROI mắt/miệng và tạo manifest phát triển.
Đây là cơ sở giấy phép công bố ở cấp bộ dữ liệu; chưa kiểm toán từng nội dung gốc
Pexels/Freepik hoặc quyền liên quan đến người xuất hiện. Giấy phép không bảo đảm
mọi quyền khác cần cho mọi cách sử dụng; chưa kết luận quyền triển khai sản phẩm thương mại.

## Quyết định chia dữ liệu phát triển

Chia theo **cặp video nguồn và nhóm gần trùng cảnh**, seed 42, khoảng 80/20:

| Nhóm | Cặp nguồn | Video | REAL / FAKE | Bộ ba crop |
|---|---:|---:|---:|---:|
| Train dự kiến | 42 | 84 | 42 / 42 | 317 |
| Validation phát triển | 11 | 22 | 11 / 11 | 83 |

Các video `vN`/`vsN` có cùng số được giữ cùng nhóm dựa trên tên công bố và lần
kiểm tra bối cảnh khung đầu của 53 cặp. Không giả định chúng đồng bộ từng frame.
Mọi crop/toàn mặt/mắt/miệng cùng video kế thừa split đó.

Kiểm tra bổ sung:

- pHash/dHash và màu trung bình trên khung đầu/giữa/cuối của 53 video gốc,
  để gộp cảnh gần trùng nếu phát hiện. Quy tắc cố định pHash ≤6 bit, dHash ≤6 bit,
  chênh lệch màu trung bình ≤0,05; lần này không có cạnh ghép thêm.
- Gộp các cặp có hash crop toàn mặt/mắt/miệng trùng chính xác.
- Kiểm tra không giao nhau theo nhóm, số cặp, video và hash ba vùng.

Các heuristic trên không chứng minh không có mọi dạng gần trùng. **Chưa xác minh
danh tính và việc tái sử dụng ảnh donor giữa các cặp**, nên đây là chia theo cặp/cảnh,
không phải person-disjoint split đã xác nhận. Nhãn video từ tác giả vẫn là nhãn yếu cho crop.

SDFVD đã được xem kết quả baseline trước đây; nay đổi vai trò thành dữ liệu phát triển
theo chỉ định của người dùng. Không còn dùng nó làm tập test cuối độc lập.
Hiện **chưa có tập test cuối mới**. Validation ở trên chỉ dùng chọn checkpoint thử nghiệm.

## Artifact đã chốt

Manifest mới nằm ở `data/manifests/sdfvd-multiregion-development-v1/`:
`train.csv`, `val.csv`, `all.csv`, `summary.json`, `decision.json`.
Không sửa manifest holdout/baseline gốc; lưu `original_split` và `original_group_id`
trong bản phát triển để truy vết việc đổi vai trò.
Đường dẫn PNG trong các manifest mới tính từ `data/processed/multi-region-sdfvd-v1`.

Ba kiểm thử chia nhóm đạt: split tái lập theo seed, giữ cặp/cảnh/crop trùng cùng nhóm,
và phát hiện mẫu bị đưa sang cả hai split. Chưa khởi động trainer, chưa trích cache
đặc trưng cho run huấn luyện và chưa tạo checkpoint mới trong bước này.

[Tổng hợp split](validation/sdfvd-multiregion-development-v1-summary.json).
