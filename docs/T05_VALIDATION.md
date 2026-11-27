# Kết quả kiểm tra T05

Ngày: 27/11/2026. Chạy local trên Windows 11, Python 3.13.2, CPU Intel64 Family 6 Model 154.
Phiên bản thư viện được khóa trong `requirements.txt` và `requirements-dev.txt`.

## Bộ dữ liệu thực chạy

Nguồn local: `MoMo_Face_Dataset_V2.zip`, 86.605.638 byte.
SHA256 ZIP: `3c151706e041362acba8a5ca11ccea9bd3e1d975e26853ab4830b5b944481e4f`.
Chạy từ `metadata.csv` với cấu hình mặc định và YuNet confidence=0,85.
Giữ nhãn nguồn REAL=0, FAKE=1; không chạy classifier deepfake.

| Loại | Nhãn nguồn | READY | Vượt 30 giây |
|---|---|---:|---:|
| Ảnh | REAL | 50 | 0 |
| Ảnh | FAKE | 50 | 0 |
| Video | REAL | 16 | 4 |
| Video | FAKE | 18 | 2 |
| Tổng | | 134 | 6 |

100/100 ảnh và 34/34 video trong giới hạn có crop hợp lệ.
Tổng cộng 658 crop/tensor: 100 ảnh và 558 frame video; không có frame được chọn nào thiếu mặt trên các mẫu được chấp nhận.
Thời gian batch ban đầu 44,487 giây, gồm xử lý và ghi artifact.
Media chậm nhất 2.674,59 ms (chỉ preprocessing; chưa có inference/Grad-CAM/API).
Số này không phải thời gian end-to-end và không phải cam kết hiệu năng production.

| Video bị từ chối đúng giới hạn | Thời lượng từ decoder |
|---|---:|
| videos/real/video_real_002.mp4 | 50,760 s |
| videos/real/video_real_008.mp4 | 38,480 s |
| videos/real/video_real_015.mp4 | 30,040 s |
| videos/real/video_real_020.mp4 | 40,240 s |
| videos/fake/video_fake_007.mp4 | 35,800 s |
| videos/fake/video_fake_017.mp4 | 52,875 s |

Không tự cắt ngắn video hoặc nới giới hạn để biến các mẫu này thành đạt.
Dataset command trả exit code 1 vì manifest chứa 6 lỗi `VIDEO_TOO_LONG` như mong đợi.
Không thấy file trùng SHA256; 40 video thiếu split. Chưa xác minh trùng danh tính/video gốc với training checkpoint.

## Kiểm thử và kiểm tra artifact

`python -m pytest -q --basetemp outputs/test-tmp-final --tb=short`: **16 passed**, 1,17 giây.

Bao phủ: thứ tự RGB và normalization; chọn mặt lớn nhất; crop ở biên và padding;
EXIF/alpha; không có mặt; file hỏng/sai nội dung/quá dung lượng/quá pixel;
mốc frame và thời lượng; coverage thấp; frame cap; MP4 giả; giải nén chống path traversal;
liên kết tensor/crop/metadata; từ chối ghi đè; video decode thiếu; giải phóng capture khi detector lỗi.

Đã duyệt contact sheet gồm 12 crop từ ảnh/video thật/giả theo nhãn nguồn.
Đã kiểm tra **toàn bộ 658 tensor**: float32, NCHW 3×299×299, hữu hạn, giá trị [-1,1],
đúng tensor_index và file crop trong metadata.

Artifact local:

- `outputs/momo-v2/report.json`: tổng hợp.
- `outputs/momo-v2/manifest.jsonl`: từng mẫu và lỗi.
- `outputs/momo-v2/contact-sheet.jpg`: hình kiểm tra crop.
- `outputs/momo-v2/media/`: PNG, NPY, metadata từng mẫu.
- [validation/momo-v2-report.json](validation/momo-v2-report.json): bản tổng hợp gọn để đưa vào Git.

## Điều còn cần cho T06/T07

Chốt checkpoint deepfake thực tế và xác nhận crop/size/normalization/interpolation theo checkpoint;
tích hợp inference, mapping label, tổng hợp điểm video và Grad-CAM ở các bước sau.
Kết quả trên chỉ xác nhận pipeline tiền xử lý hoạt động trên bộ mẫu, **không đo accuracy phát hiện deepfake**.
Chưa cập nhật tracker.
