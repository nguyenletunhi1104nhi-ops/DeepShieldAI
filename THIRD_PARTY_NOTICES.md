# Thành phần và quyền sử dụng

LICENSE ở root áp dụng cho phần đóng góp gốc của DeepShieldAI. Không dùng nó
để đổi giấy phép hoặc cấp quyền thay cho bên thứ ba. Đây là kiểm kê từ các
file nguồn/metadata hiện có, không phải xác nhận pháp lý toàn bộ chuỗi dữ liệu.

| Thành phần | Nguồn/ghi công | Điều khoản và bằng chứng |
|---|---|---|
| Kiến trúc Xception được điều chỉnh | SCLBD/DeepfakeBench v1.0.1; CUHK(SZ); các tác giả được giữ trong file nguồn | CC BY-NC 4.0; giữ nguyên `backend/app/models/LICENSE.DeepfakeBench.txt` và header `xception.py` |
| Xception pretrained FF++ C23 | DeepfakeBench release v1.0.1 | Tải riêng; điều khoản nguồn trong `backend/models/README.md`; không suy là có quyền thương mại |
| Regional heads, FFT/GRU/fusion và các thí nghiệm | DeepShieldAI, sử dụng encoder Xception | LICENSE cho đóng góp gốc không thay quyền của encoder hoặc dữ liệu đã dùng train |
| YuNet | OpenCV Zoo | MIT theo nguồn được ghi trong `backend/models/README.md`; tải riêng có kiểm tra hash |
| SigLIP AI-image checkpoint | `Ateeqq/ai-vs-human-image-detector`, revision `60e82406916921b823616bee33397baab38af3f0` | Publisher khai Apache-2.0 trong manifest cục bộ; quyền dữ liệu train phía tác giả chưa kiểm chứng; không phân phối weight trong Git |
| FF++/bản mirror, bộ ZIP MoMo | Nguồn trong các manifest và STATUS | Quyền truy cập/sử dụng chưa xác minh; tên ZIP không chứng minh dataset chính thức hoặc quyền phân phối |
| SDFVD v1 | DOI `10.17632/bcmkfgct2s.1` | Publisher khai CC BY 4.0; quyền item nguồn và consent chưa xác minh đầy đủ |
| Video tự quay/ghép, ảnh REAL/StyleGAN | Hồ sơ nguồn cục bộ | Không đưa media vào Git; consent/quyền nguồn chưa được xác minh đầy đủ |

Metadata dependency cài đặt được kiểm kê trong STATUS: React/ReactDOM/Vite,
FastAPI và pytest (MIT); Torch/Uvicorn/HTTPX (BSD-3-Clause); NumPy (BSD);
OpenCV/Transformers/Safetensors/hf-xet (Apache-2.0); Pillow (MIT-CMU).
Giữ các license/notice của nhà phân phối khi đóng gói. Chưa audit đầy đủ các
dependency gián tiếp, FFmpeg binary và dữ liệu huấn luyện của model ngoài.

Nguồn điều khoản: https://creativecommons.org/licenses/by-nc/4.0/legalcode

Không dùng trạng thái public/private của repo thay cho quyền hoặc consent.
