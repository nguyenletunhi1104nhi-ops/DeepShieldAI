# DeepShieldAI — trạng thái cho reviewer bên ngoài

> Bổ sung 03/12/2026 buổi tối: [đối chứng train dữ liệu cũ và kiểm tra demo](DEMO_DEADLINE_20261203.md).
> Đã thử 12 head toàn mặt/mắt+miệng, chỉ tự quay/kết hợp SDFVD; không thay model web
> vì cảnh báo chưa cải thiện. Kiểm thử mới 247 backend, 8 frontend đạt; ba job HTTP
> ảnh/video và Grad-CAM/xóa đã kiểm tra. Không có test độc lập mới; snapshot audit bên dưới giữ nguyên.

> Cập nhật dọn repo 2026-12-03T15:58:29.954800+07:00: README đã rút gọn, thêm LICENSE CC BY-NC 4.0 và THIRD_PARTY_NOTICES.md. Các số liệu và snapshot Git dưới đây giữ nguyên thời điểm audit; xem `git log -1` cho commit dọn mới. Không thay model, ngưỡng hoặc xác nhận thêm quyền dữ liệu.

Tạo: **2026-12-03T15:43:21.073237+07:00**. HEAD **lúc audit** `36fee8cf4bfad370693e5aebb9a0c07c37ffe095`, branch `main`, có thay đổi chưa commit **tại thời điểm audit**. Cửa sổ kiểm tra bắt đầu 2026-12-03 15:32:43 +07:00; ngày giờ bên dưới cùng múi giờ. Không chấm lại toàn bộ model: phần lớn metric được đọc/tính lại từ báo cáo gốc.

Quy ước: đường dẫn tương đối từ repo; `ARCHIVE/` là bản lưu cục bộ ngoài Git, không công bố vị trí cá nhân. `CHƯA KIỂM CHỨNG` không đồng nghĩa đạt. Không có media, secret hoặc nội dung nhận dạng cá nhân trong tài liệu này.

Mục lục: 1 Mục tiêu; 2 Code; 3 Test; 4 Weights; 5 Score; 6 Data; 7 Đánh giá; 8 Riêng tư; 9 Vận hành; 10 License; 11 Vấn đề; 12 Ưu tiên; 13 Tái hiện.


> Cập nhật kế hoạch dữ liệu 03/12/2026: [DFDC/DF40/RLDF và test local có consent](CROSS_DATASET_PLAN.md). Đã thêm intake DFDC và 7 test mới (tổng 244 backend tests trong lượt này); chưa có quyền/dữ liệu DFDC, chưa tải media hoặc train mới. Các metric/audit bên dưới vẫn là snapshot đã ghi ngày giờ.

## 1. Mục tiêu

MVP nghiên cứu/demo sàng lọc dấu hiệu ghép/thay mặt; có nhánh ảnh AI (`README.md`, `Engine.analyze`). Người dùng dự kiến cần xem xét nội dung nghi ngờ; nhu cầu thị trường **CHƯA KIỂM CHỨNG**. Không xác minh danh tính/liveness, giả danh, camera gốc, công cụ chỉnh sửa hay chứng nhận thật/giả. **Phần mềm chạy đúng ≠ model phát hiện đúng**; Grad-CAM/OpenAI không tăng accuracy.

## 2. Code

Lệnh Git ở mục13: remote main trùng HEAD; **working tree mới chưa lên GitHub**. `git log --oneline -20` chỉ trả 4 commit:

```text
36fee8c Publish DeepShield web, trained regional heads, XAI and evaluation reports
d3eb707 Integrate pretrained Xception image detection and record smoke results
3a4dacc Add image and video face preprocessing pipeline
28fcca2 Initial commit
```

`git diff --stat`: 19 file, 238 dòng thêm/47 xóa; không gồm untracked. `status` báo 166 mục, 53 mục untracked (có thư mục gộp). Nhiều mục M chỉ khác LF/CRLF ở working tree, không hiện trong numstat; không quy tất cả M thành thay đổi thuật toán. Danh sách đầy đủ ở mục13, snapshot trước khi tạo chính file báo cáo này.

Cấu trúc đã đọc bằng `Get-ChildItem`/`rg --files`:
- `backend/`: API, preprocessing, inference, train/evaluation.
- `frontend/`: React, API client, timeline/heatmap, test Node.
- `configs/`: model manifest, split, tiêu chí/lock đánh giá.
- `artifacts/models/`: ba regional head theo Git.
- `scripts/`: chuẩn bị dữ liệu, train, replay, kiểm tra.
- `tests/`: kiểm thử kỹ thuật; `docs/validation/`: báo cáo, không phải benchmark độc lập.
- `outputs/`, `backend/models/`, `.venv/`: artifact/runtime/weights/môi trường cục bộ; phần lớn bị ignore. Dữ liệu gốc hiện trong `ARCHIVE/data/`, không có sẵn khi clone repo.

## 3. Kiểm thử

Đã chạy lại, exit code đều 0; log riêng không đưa vào Git vì có đường dẫn máy:

|Phần|Lệnh|Đạt|Lỗi/bỏ qua|Thời gian|Mốc chạy|
|---|---|---:|---|---|---|
|backend|`.venv/Scripts/python.exe -m pytest -q`|237|0 fail, 0 skip; 1 DeprecationWarning|8.16s; wall 10.480478700003005s|2026-12-03T15:39:20.202067+07:00 → 2026-12-03T15:39:30.683100+07:00|
|frontend|`npm.cmd --prefix frontend test`|8|0 fail, 0 skip, 0 cancelled|190.4239ms; wall 1.4609195999946678s|2026-12-03T15:39:30.684378+07:00 → 2026-12-03T15:39:32.145290+07:00|

README còn mốc 42 test tích hợp; `docs/TRAINING_RESULTS.md` ghi 183; `MEDIA_FLOW_INTEGRATION.md` ghi 219. Đó là snapshot cũ, không phải tổng hiện tại: đã thêm test API client, Unicode, OpenAI, policy, thống kê và khóa test. Đọc `tests/`, `frontend/src/*.test.js`, `git status` xác nhận các file mới; không suy số test thành accuracy. Build/frontend browser **không chạy lại trong lượt review này**; tải lớn/crash/pentest **CHƯA KIỂM CHỨNG**.

## 4. Checkpoint

Kiểm tra `/health` lúc 2026-12-03 15:46:36 +07:00: status=ok, video_model=regional, video_model_version=deepshield-regional-eyes-mouth-3seed-v1, ai_image_available=true, device=cpu. Đây là trạng thái process local, không chứng minh accuracy.

Kiểm bằng `Path.stat`, `hashlib.file_digest(...,'sha256')`, `git ls-files` lúc 2026-12-03T15:34:44.455107+07:00. Bảng liệt kê mọi weight tìm được trong `backend/models`, `artifacts/models`, `ARCHIVE/outputs/training` và hai đợt train mới; loại cache feature. Các bản seed là checkpoint riêng, không phải mẫu độc lập.

|Đường dẫn checkpoint|Nhánh/kiến trúc|Web mặc định|Byte|SHA256|Trong Git|
|---|---|---|---:|---|---|
|`backend/models/face_detection_yunet_2023mar.onnx`|YuNet: phát hiện mặt|Có, detector|232589|`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`|Không|
|`backend/models/xception_best.pth`|Xception, toàn mặt|Có, ảnh/encoder video|87763531|`dd61186f9ac8e99aae85982cae338b555dfaeef042f6b699e5a55cae3998ba47`|Không|
|`backend/models/ai-image-siglip-v1/model.safetensors`|SigLIP+mean-pool+linear, AI ảnh|Có, ảnh AI|371567992|`ab0b8cad7462a047ff4e2888cb4f11b1abe568d73ce07a2649a3f1541f73675f`|Không|
|`artifacts/models/regional-ensemble-v1/both-seed42.pt`|Linear mắt+miệng, mean/std|Có, video|69317|`9f568609561f9e357e794a6379a0b3a2cd9da350b7817302b3915ec563991eff`|Có|
|`artifacts/models/regional-ensemble-v1/both-seed43.pt`|Linear mắt+miệng, mean/std|Có, video|69317|`c77a79baed61cc8e3a92699d38151a582af8aefed461fd1fc7dee480e7de91da`|Có|
|`artifacts/models/regional-ensemble-v1/both-seed44.pt`|Linear mắt+miệng, mean/std|Có, video|69317|`a94cbf4f4a9bdc01ab97e44a77832c3fc87d10c77e7c52fd2d843cd848457661`|Có|
|`ARCHIVE/outputs/training/custom-components-development-v1/frequency-layout_cnn-seed42.pt`|FFT layout_cnn|Không|175655|`b06f644c31d3019f8641287b70da7b11d23ff6c57aa9309d7763940808fa3db5`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/frequency-layout_cnn-seed43.pt`|FFT layout_cnn|Không|175655|`5a013bfc4f6190f4d5fcf2e4c10125d71208e09aeb39cc73cdfc2fac4a7bb11e`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/frequency-layout_cnn-seed44.pt`|FFT layout_cnn|Không|175655|`bbd296b6b06f1997d4fa9c2d46f4da29c7f309de46b58e3d27a138037c132f7a`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/frequency-linear_spectrum-seed42.pt`|FFT linear_spectrum|Không|45697|`ccd86925a40d38795bc280c2dc80a6342527e0ca14a3a48548574fdec8351815`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/frequency-linear_spectrum-seed43.pt`|FFT linear_spectrum|Không|45697|`378e5650aaf3a901a9425f1c28da43875a6bf2cd8d7963665521bb56299d441b`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/frequency-linear_spectrum-seed44.pt`|FFT linear_spectrum|Không|45697|`daea00f6499f38afd2de984c5777fdea0015b184d4c22efcbab37455df7a0dc7`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/frequency-pooled_cnn-seed42.pt`|FFT pooled_cnn|Không|43781|`a5ae24d82554c73dd92d6a273458314eefd279f1cc7950383328b04c8ecc3ee4`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/frequency-pooled_cnn-seed43.pt`|FFT pooled_cnn|Không|43781|`3cea9d728bacd1a02b9710bd2020485fb44622cb80cc81cf79d971f43a83afc1`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/frequency-pooled_cnn-seed44.pt`|FFT pooled_cnn|Không|43781|`f0e8d5e420637798cb7f36ab1e4b2b9e263adea4020b56f67dd14593ea779f73`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/full-linear-seed42.pt`|Head/thí nghiệm Xception|Không|36683|`296b832b9b5ff29e16dd06234eb5fb6cd53680b081282fffa15038190e56b0b5`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/full-linear-seed43.pt`|Head/thí nghiệm Xception|Không|36683|`75bdf199276db8326746c7cfe2684112b8d35a3c8620ea36bc917427c52e5c98`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/full-linear-seed44.pt`|Head/thí nghiệm Xception|Không|36683|`f32c1dd648912d755f752e933cf241896e2d47cc7a6993ba8a16f4d26f98e133`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/temporal-gru-seed42.pt`|Chuỗi gru|Không|327127|`b78c78b01de2314d0bfa2aefa2379b965b0e8d20525b9af4998499ca1bf6f50a`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/temporal-gru-seed43.pt`|Chuỗi gru|Không|327127|`092af0834018b6a6e9e36f88cbbf296e5f05498bf6e9ac0830b6bd884260b25a`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/temporal-gru-seed44.pt`|Chuỗi gru|Không|327127|`50d8d1396c407030c0af6036aac9e36abe50b0c109d3ebca03303eaea4088f22`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/temporal-mean_mlp-seed42.pt`|Chuỗi mean_mlp|Không|300475|`7e1c654a85bceae3dc422241eb2e26452127c0d9c85608134be7cde53a2ce5c6`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/temporal-mean_mlp-seed43.pt`|Chuỗi mean_mlp|Không|300475|`cffa35875591fcebc29e628b9ff1a2017650b6d96e11cdbf8a45a1cd2ce7379e`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/temporal-mean_mlp-seed44.pt`|Chuỗi mean_mlp|Không|300475|`c65037d6b8382c296d8a7e186fc7450691e9b4f7625dc4c81611581f6002c8a4`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/temporal-residual_gru-seed42.pt`|Chuỗi residual_gru|Không|327417|`fddc04c33ba879c96f32508136bde3cba1e4f842051734e5907914a59748f572`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/temporal-residual_gru-seed43.pt`|Chuỗi residual_gru|Không|327417|`e9677ec08dad81b8f7e360a32cffef56d335084c1a1920fa9ac2df19a6bba876`|Không|
|`ARCHIVE/outputs/training/custom-components-development-v1/temporal-residual_gru-seed44.pt`|Chuỗi residual_gru|Không|327417|`4bb2637bdef640dc8c5da132545aad3cf183280863cd3c1b5c7c8810b61a467b`|Không|
|`ARCHIVE/outputs/training/custom-four-branch-v1/frequency-best.pt`|FFT best.pt|Không|401389|`8b180dad26473b7694f4f8f258fc5c93182bbc169d966205167cb1ec3639d5ef`|Không|
|`ARCHIVE/outputs/training/custom-four-branch-v1/full-best.pt`|Bốn nhánh full-best|Không|401239|`47664a21077c6227f42eb0dbc5431e04896baf74a06c156ad01ee58777515e3c`|Không|
|`ARCHIVE/outputs/training/custom-four-branch-v1/fusion-best.pt`|Bốn nhánh fusion-best|Không|401299|`1916af925a67d834ae3526d378c7d9636e3125e50bbccc15e65e93e77bef3a7f`|Không|
|`ARCHIVE/outputs/training/custom-four-branch-v1/regional-best.pt`|Bốn nhánh regional-best|Không|401359|`d2cd17ddcc5c6296dc696891bfb97e240cb5ac1fac0338866a35ef97775719d8`|Không|
|`ARCHIVE/outputs/training/custom-four-branch-v1/temporal-best.pt`|Chuỗi best.pt|Không|401359|`42210ad50784b77d2aa70cf2d9503676daf091e86276dd02c9a9dac54b91c6b4`|Không|
|`ARCHIVE/outputs/training/custom-regional-component-v1/both-seed42.pt`|Head/thí nghiệm Xception|Không|69317|`9f568609561f9e357e794a6379a0b3a2cd9da350b7817302b3915ec563991eff`|Không|
|`ARCHIVE/outputs/training/custom-regional-component-v1/both-seed43.pt`|Head/thí nghiệm Xception|Không|69317|`c77a79baed61cc8e3a92699d38151a582af8aefed461fd1fc7dee480e7de91da`|Không|
|`ARCHIVE/outputs/training/custom-regional-component-v1/both-seed44.pt`|Head/thí nghiệm Xception|Không|69317|`a94cbf4f4a9bdc01ab97e44a77832c3fc87d10c77e7c52fd2d843cd848457661`|Không|
|`ARCHIVE/outputs/training/custom-regional-component-v1/eyes-seed42.pt`|Linear chỉ mắt|Không|52933|`ea4c9758f90ced23071c276ba40a9dbfdfda8c73efdbc4b9808ac576f6f92e9f`|Không|
|`ARCHIVE/outputs/training/custom-regional-component-v1/eyes-seed43.pt`|Linear chỉ mắt|Không|52933|`87ca373b158226aba071f80a630a150edffd99b3798ab206052a7853b47d3d02`|Không|
|`ARCHIVE/outputs/training/custom-regional-component-v1/eyes-seed44.pt`|Linear chỉ mắt|Không|52933|`f715d9c1211de963e06d937ae5fc77f8959d2a59d9de13e7cec8f9433e8f6453`|Không|
|`ARCHIVE/outputs/training/custom-regional-component-v1/mouth-seed42.pt`|Linear chỉ miệng|Không|52943|`2118764743df8d5399bc4dc1669c7ae73c4c109300bd4ad03e69bbce2295db83`|Không|
|`ARCHIVE/outputs/training/custom-regional-component-v1/mouth-seed43.pt`|Linear chỉ miệng|Không|52943|`ccb90fe13933efd42c9ffef709f764edd551cc86928d95920764aed4668c925d`|Không|
|`ARCHIVE/outputs/training/custom-regional-component-v1/mouth-seed44.pt`|Linear chỉ miệng|Không|52943|`99cef1f135e88f33af2708dca0a30692de4f8cbefbc782e0084b762e1f66560d`|Không|
|`ARCHIVE/outputs/training/custom-v3-full-tail-v1/full_face_tail_best.pth`|Xception partial backbone|Không|87753621|`a104142826f2583a8577b5ab8b83f30f77c674d2afc58c3ecf5ecba6a0958e14`|Không|
|`ARCHIVE/outputs/training/custom-v3-head-v1/experimental_best.pth`|Head/thí nghiệm Xception|Không|87752979|`52fca04fa69c8ad985207e1cb237dc2bee042722f468dc9f57d9230b9550112f`|Không|
|`ARCHIVE/outputs/training/sdfvd-full-tail-v1/full_face_tail_best.pth`|Xception partial backbone|Không|87753621|`7a807de70b22eab4d919d3961fbdda6f7ded0b2ec268471f0a55ed6af37f9a63`|Không|
|`ARCHIVE/outputs/training/sdfvd-fusion-v3/full_only_comparator_head.pth`|Head/thí nghiệm Xception|Không|18485|`282bdbc13cd7099e1e136d5a9bb5df93240df6e174dcfa84eb652eb0bee777d1`|Không|
|`ARCHIVE/outputs/training/sdfvd-fusion-v3/multiregion_best.pth`|Fusion full+eyes+mouth|Không|87802496|`95ed1bdc1ab0f7c684fcc651324d8d86c1aadd4159365e62467d0f97bbb1145b`|Không|
|`ARCHIVE/outputs/training/xception-head-v1/experimental_best.pth`|Head/thí nghiệm Xception|Không|87752979|`ac607bf218766ef15e952ca385dadd0ac2903fac616987c0b1a47d1271cca069`|Không|
|`outputs/controlled-video-pilot-20261203/full-balanced_transforms-seed42.pt`|Head/thí nghiệm Xception|Không|35661|`8eeb611eb58cc40c8af8f38d9df50aeb1fc86842b05a8f8a15a99eb4777bd648`|Không|
|`outputs/controlled-video-pilot-20261203/full-balanced_transforms-seed43.pt`|Head/thí nghiệm Xception|Không|35661|`bf2e3800ca46dad6dc00fb45e208eee654f07cccbf03e7e7d12136a36434e552`|Không|
|`outputs/controlled-video-pilot-20261203/full-balanced_transforms-seed44.pt`|Head/thí nghiệm Xception|Không|35661|`321d389133c4fd4ae092952fb6e2331283bd348725e3ca31ea1ab1e6e918c604`|Không|
|`outputs/controlled-video-pilot-20261203/full-clean-seed42.pt`|Head/thí nghiệm Xception|Không|35393|`f8af05d929eb4a329b9dab842f6fbf2baac59b250e13481bc28ff354340699a7`|Không|
|`outputs/controlled-video-pilot-20261203/full-clean-seed43.pt`|Head/thí nghiệm Xception|Không|35393|`d9c02da4173bc630abef9f24aa1d038081ef5e4ab12a330612d3646d9be2ac18`|Không|
|`outputs/controlled-video-pilot-20261203/full-clean-seed44.pt`|Head/thí nghiệm Xception|Không|35393|`711a5b5ef579a68df554108de392dd89edab412737a474a6f41d08ff92bcb626`|Không|
|`outputs/controlled-video-pilot-20261203/regional-balanced_transforms-seed42.pt`|Head/thí nghiệm Xception|Không|68469|`5a59661896e4c5ebe3e7663c4ea29cd644e840be335cf1dd556537dd2ab246ed`|Không|
|`outputs/controlled-video-pilot-20261203/regional-balanced_transforms-seed43.pt`|Head/thí nghiệm Xception|Không|68469|`04d24ac0e0f30407b153796b9a24321bfe29fb4c2bc72618f3d735ccec473778`|Không|
|`outputs/controlled-video-pilot-20261203/regional-balanced_transforms-seed44.pt`|Head/thí nghiệm Xception|Không|68469|`da25ced6c9f07162b4fcdd90a84e48e13560c446b032b8033a0734e24133c864`|Không|
|`outputs/controlled-video-pilot-20261203/regional-clean-seed42.pt`|Head/thí nghiệm Xception|Không|68201|`4510dd75de40f057e57233da5d484ff01280d1bb0d6d72f6f55fd067001184a2`|Không|
|`outputs/controlled-video-pilot-20261203/regional-clean-seed43.pt`|Head/thí nghiệm Xception|Không|68201|`b9170f11b44c7fc1885e66d6a2fd0eacc78f0208cd0980f8e27f6569e7fd801a`|Không|
|`outputs/controlled-video-pilot-20261203/regional-clean-seed44.pt`|Head/thí nghiệm Xception|Không|68201|`350d205f49a6e892be09b567ed05b05ba6a7ddfd3d8e9a0303d535512c470f69`|Không|
|`outputs/momo-reviewed-training-20261203/momo-reviewed-head-seed42.pt`|Head/thí nghiệm Xception|Không|18741|`cd5d21355cfcb8d8fb0cd71696399f2c72544aca1868c250d5dc9a39c0f7e476`|Không|
|`outputs/momo-reviewed-training-20261203/momo-reviewed-head-seed43.pt`|Head/thí nghiệm Xception|Không|18741|`a1b7143a4b750ea02a96ca092f17d724d50bb6eeeff5c46553d6b28ec46f53d2`|Không|
|`outputs/momo-reviewed-training-20261203/momo-reviewed-head-seed44.pt`|Head/thí nghiệm Xception|Không|18741|`5cbb4d12fd2fb9534aeca5b4717d89f96a74f1a905f5d076ee62565b734f5567`|Không|

Nguồn: YuNet/OpenCV Zoo (MIT theo `backend/models/README.md`); Xception/DeepfakeBench v1.0.1 FF++C23 (`deepfake_detector.py`), code kèm CC BY-NC4.0. Regional/FFT/GRU/fusion/head/tail là thí nghiệm cục bộ dùng Xception; không có license riêng được kiểm chứng. SigLIP: `Ateeqq/ai-vs-human-image-detector`, revision `60e82406916921b823616bee33397baab38af3f0`, publisher khai Apache-2.0 trong `backend/models/ai-image-siglip-v1/manifest.json`; quyền dữ liệu train phía tác giả **CHƯA KIỂM CHỨNG**.

`gitignore` loại data/outputs/weights lớn; ba head trong artifacts không bị loại. File tracked lớn nhất (byte, working tree): `docs/validation/component-development-v1-20261201.json` 812519; `docs/validation/custom-four-branch-v1-comparison.json` 123157; `docs/validation/custom-v3-alignment-compression-20261201.json` 85951; `docs/validation/momo-visual-review-decisions.csv` 80827; `docs/validation/video-policy-ablation-v1.json` 75225. Weight local lớn nhất là SigLIP (byte trong bảng); không nằm trong Git. Model lớn không được cung cấp khi clone; cần đúng weight/hash. Đọc code `component_heads.py`, `four_branch.py`, `multi_region.py`, `regional_video.py`: FFT dùng phổ+CNN/linear; GRU đọc chuỗi feature; fusion ghép đầu ra/feature, không có bằng chứng kiến trúc phức tạp làm tốt hơn.

## 5. Điểm và nhãn

- Xception/tail/head video: REAL=0, FAKE=1; softmax cột1 (`deepfake_detector.py`). `RegionalDetector.predict_samples`: feature train-normalized/clamp[-6,6], trung bình softmax ba head/frame. Các head trong bảng dùng encoder Xception.
- `ComponentVideoHead.forward`/`FourBranchVideo.forward`/`mean_frame_log_prob`: FFT phổ→CNN/linear; GRU feature+timestamp→sequence head; fusion ghép feature/output. Cột1 FAKE; không phải xác suất vùng giả mạo.
- SigLIP: **AI=0, HUMAN=1**; `AIImageDetector.predict_rgb_batch` softmax cột0, loader kiểm id2label. Trả ai_score, fake_score=null. Tái dùng quy ước Xception sẽ đảo chiều; **không thấy bằng chứng đảo chiều trong code hiện tại**, test mapping vừa đạt. Nhãn dữ liệu vẫn có thể sai.
- `classify_score`/`PredictionThresholds`: ≤0,30 REAL, ≥0,70 FAKE, giữa UNCERTAIN; binary FAKE khi ≥0,50. `classify_ai_score` tương ứng PHOTO_LIKE/AI_GENERATED. Đây là ngưỡng demo, chưa được xác nhận đạt FPR (`docs/ALERT_POLICY.md`).
- `predict_video`/`aggregate_frames`: mean frame hợp lệ, 1fps/max30; regional cần ≥4 frame, coverage≥0,5. Nhiều mặt/ROI thiếu có thể trả không đủ dữ liệu; không dùng frame cao nhất thay điểm tổng. Heatmap chỉ giải thích frame cao nhất.

## 6. Dữ liệu

|Bộ|Số lượng/nguồn|Vai trò/nhãn|Trùng và quyền|
|---|---|---|---|
|Tự quay/ghép|42 video=21 cặp; 2 nhóm nguồn, 2 donor theo attestation; số người thật **CHƯA KIỂM CHỨNG**|Train18/val10/reserve14; crop289/148/189; REAL người dùng khai tự quay, FAKE quy trình ghép|Subset tách source/donor/hash; toàn bộ graph nối một cụm, chưa xác minh người xuyên vai trò/consent|
|MoMo V2/FF++ mirror|40 video (20/20), 100 ảnh (50/50)|Raw official split video27/5/6+2 quarantine; sau duyệt train24/val5/test5, crop462/66/146|Split theo source video, không chứng minh tách người; test đã quan sát, pretrained nguồn FF++; NOT_VERIFIED quyền|
|MoMo V3|42 video custom +100 ảnh legacy|Gói đánh giá development, không bộ mới độc lập|Video là custom phía trên, ảnh tái dùng; không cộng thành data bổ sung|
|SDFVD v1|106 video=53 REAL/53 FAKE; số người chưa biết|Train84/val22 sau baseline toàn bộ; crop317/83|Pair/scene grouping không bảo đảm identity; publisher CC BY4.0, quyền item nguồn chưa rõ|
|REAL/StyleGAN|100 ảnh từ mirror RajuFace/140k|Đánh giá ảnh AI, không train ghép mặt video|Đã quan sát; nhãn metadata, quyền item và overlap pretrained chưa xác minh|

Nguồn: `docs/validation/custom-v3-development-v1-summary.json`, `momo-v2-inventory-summary.json`, `momo-reviewed-v2-summary.json`, `momo-v3-pretrained-20261201-summary.json`, `sdfvd-v1-candidate-summary.json`, `sdfvd-multiregion-development-v1-summary.json`; attestation trong `ARCHIVE/data/manifests/custom-v3-review-20261201/`. Đã đối chiếu 140 media ZIP V2 với bản cũ bằng hash trong `momo-reviewed-training-20261203.json`: cùng nội dung, không phải dữ liệu mới.

**Test thật sự độc lập: KHÔNG CÓ theo hồ sơ đã kiểm tra.** `research-demo-statistics-20261203.json`/audit mới: một cụm nguồn, thiếu person ID duyệt, test trống; không tạo test-lock. Các nhãn “test” lịch sử không chứng minh chưa từng dùng phát triển.

## 7. Kết quả model

**Một bảng đánh giá chính**, mọi hàng là development đã quan sát. Ngưỡng nhị phân0,50; UNCERTAIN dùng label lưu hoặc tính lại từ 0,30/0,70. Recall/FPR dưới đây ở **0,50**, không lẫn với cảnh báo0,70. Tỷ lệ là phân số chính xác; N tổng/score nếu có lỗi. Tính lại từ predictions/confusion matrix trong nguồn R, không chạy inference lại. Các giá trị ngăn bởi `;` lần lượt seed42/43/44; không lấy trung bình. AUC tính rank pairwise có xử lý hòa; CI95 **CHƯA KIỂM CHỨNG** cho các hàng vì chưa có nhiều nhóm người độc lập được duyệt; bootstrap mới cho custom trả null do một cụm.

|Thí nghiệm|Model|Dữ liệu/split|N|Ngưỡng|Acc|Recall FAKE|FPR REAL|UNCERTAIN/tổng|AUC|Test độc lập?|Báo cáo gốc|
|---|---|---|---:|---|---|---|---|---|---|---|---|
|V3 legacy image|Xception|V3 đã xem|100|0,5;UI0,3/0,7|46/100|7/50|11/50|42/100|0.3864|Không|R1|
|V3 legacy video|Xception|V3 đã xem|42/41 score|0,5;UI0,3/0,7|23/41|18/21|15/20|22/42|0.4380952380952381|Không|R1|
|AI ảnh|SigLIP|REAL/StyleGAN đã xem|100|0,5;UI0,3/0,7|54/100|25/50|21/50|3/100|0.5304|Không|R2|
|SDFVD baseline|Xception|SDFVD toàn bộ|106|0,5;UI0,3/0,7|65/106|18/53|6/53|40/106|0.615877536489854|Không|R3|
|SDFVD full_only_control|full_only_control|SDFVD val|22|0,5;UI0,3/0,7|11/22|5/11|5/11|20/22|0.6694214876033058|Không|R4|
|SDFVD multi_region|multi_region|SDFVD val|22|0,5;UI0,3/0,7|10/22|5/11|6/11|13/22|0.6446280991735537|Không|R4|
|SDFVD partial backbone|Xception tail|SDFVD val|22|0,5;UI0,3/0,7|11/22|5/11|5/11|13/22|0.6776859504132231|Không|R5|
|Bốn nhánh full|full|Custom val|10|0,5;UI0,3/0,7|4/10|4/5|5/5|3/10|0.24|Không|R6|
|Bốn nhánh regional|regional|Custom val|10|0,5;UI0,3/0,7|6/10|3/5|2/5|8/10|0.72|Không|R6|
|Bốn nhánh frequency|frequency|Custom val|10|0,5;UI0,3/0,7|5/10|5/5|5/5|10/10|0.52|Không|R6|
|Bốn nhánh temporal|temporal|Custom val|10|0,5;UI0,3/0,7|5/10|0/5|0/5|10/10|0.68|Không|R6|
|Bốn nhánh fusion|fusion|Custom val|10|0,5;UI0,3/0,7|4/10|4/5|5/5|3/10|0.24|Không|R6|
|Thành phần both|regional|Custom val; seed42/43/44|10/lượt|0,5;UI0,3/0,7|7/10;6/10;7/10|3/5;4/5;2/5|1/5;3/5;0/5|8/10;3/10;8/10|0.68;0.72;0.72|Không|R7|
|Thành phần eyes|regional|Custom val; seed42/43/44|10/lượt|0,5;UI0,3/0,7|6/10;5/10;5/10|2/5;5/5;3/5|1/5;5/5;3/5|10/10;10/10;10/10|0.4;0.36;0.44|Không|R7|
|Thành phần mouth|regional|Custom val; seed42/43/44|10/lượt|0,5;UI0,3/0,7|6/10;6/10;6/10|4/5;4/5;4/5|3/5;3/5;3/5|3/10;3/10;7/10|0.72;0.72;0.72|Không|R7|
|Thành phần frequency-layout_cnn|component|Custom val; seed42/43/44|10/lượt|0,5;UI0,3/0,7|5/10;5/10;5/10|5/5;5/5;0/5|5/5;5/5;0/5|10/10;10/10;10/10|0.8;0.4;0.72|Không|R7|
|Thành phần frequency-linear_spectrum|component|Custom val; seed42/43/44|10/lượt|0,5;UI0,3/0,7|5/10;5/10;5/10|4/5;4/5;4/5|4/5;4/5;4/5|10/10;10/10;10/10|0.64;0.56;0.6|Không|R7|
|Thành phần frequency-pooled_cnn|component|Custom val; seed42/43/44|10/lượt|0,5;UI0,3/0,7|5/10;5/10;5/10|5/5;5/5;0/5|5/5;5/5;0/5|10/10;10/10;10/10|0.68;0.68;0.56|Không|R7|
|Thành phần full-linear|component|Custom val; seed42/43/44|10/lượt|0,5;UI0,3/0,7|4/10;4/10;4/10|4/5;4/5;4/5|5/5;5/5;5/5|3/10;3/10;3/10|0.24;0.24;0.24|Không|R7|
|Thành phần temporal-gru|component|Custom val; seed42/43/44|10/lượt|0,5;UI0,3/0,7|5/10;6/10;6/10|2/5;3/5;2/5|2/5;2/5;1/5|10/10;10/10;8/10|0.68;0.68;0.64|Không|R7|
|Thành phần temporal-mean_mlp|component|Custom val; seed42/43/44|10/lượt|0,5;UI0,3/0,7|7/10;7/10;6/10|2/5;3/5;3/5|0/5;1/5;2/5|5/10;7/10;10/10|0.8;0.84;0.76|Không|R7|
|Thành phần temporal-residual_gru|component|Custom val; seed42/43/44|10/lượt|0,5;UI0,3/0,7|4/10;4/10;4/10|4/5;4/5;4/5|5/5;5/5;5/5|3/10;3/10;3/10|0.24;0.24;0.24|Không|R7|
|Custom partial backbone|Xception tail|Custom val|10|0,5;UI0,3/0,7|4/10|4/5|5/5|6/10|0.24|Không|R8|
|Đủ sampling deployed|deployed|Custom val|10|0,5;UI0,3/0,7|6/10|3/5|2/5|7/10|0.72|Không|R9|
|Đủ sampling candidate|candidate|Custom val|10|0,5;UI0,3/0,7|7/10|2/5|0/5|8/10|0.84|Không|R9|
|4frame original|deployed|Custom val|10|0,5;UI0,3/0,7|7/10|4/5|2/5|7/10|0.76|Không|R9|
|4frame h264_crf32|deployed|Custom val|10|0,5;UI0,3/0,7|5/10|3/5|3/5|6/10|0.64|Không|R9|
|4frame half_resolution_crf20|deployed|Custom val|10|0,5;UI0,3/0,7|5/10|4/5|4/5|4/10|0.72|Không|R9|
|4frame h264_crf20|deployed|Custom val|10|0,5;UI0,3/0,7|7/10|3/5|1/5|7/10|0.72|Không|R9|
|4frame original|candidate|Custom val|10|0,5;UI0,3/0,7|8/10|3/5|0/5|9/10|0.8|Không|R9|
|4frame h264_crf32|candidate|Custom val|10|0,5;UI0,3/0,7|6/10|5/5|4/5|9/10|0.88|Không|R9|
|4frame half_resolution_crf20|candidate|Custom val|10|0,5;UI0,3/0,7|7/10|4/5|2/5|9/10|0.76|Không|R9|
|4frame h264_crf20|candidate|Custom val|10|0,5;UI0,3/0,7|8/10|4/5|1/5|9/10|0.88|Không|R9|
|Pilot original|full-clean|Custom val|10|0,5;UI0,3/0,7|6/10|1/5|0/5|6/10|0.84|Không|R10|
|Pilot h264_crf32|full-clean|Custom val|10|0,5;UI0,3/0,7|6/10|4/5|3/5|10/10|0.84|Không|R10|
|Pilot half_resolution_crf20|full-clean|Custom val|10|0,5;UI0,3/0,7|6/10|3/5|2/5|8/10|0.84|Không|R10|
|Pilot original|full-balanced_transforms|Custom val|10|0,5;UI0,3/0,7|8/10|3/5|0/5|9/10|0.8|Không|R10|
|Pilot h264_crf32|full-balanced_transforms|Custom val|10|0,5;UI0,3/0,7|6/10|5/5|4/5|9/10|0.88|Không|R10|
|Pilot half_resolution_crf20|full-balanced_transforms|Custom val|10|0,5;UI0,3/0,7|7/10|4/5|2/5|9/10|0.76|Không|R10|
|Pilot original|regional-clean|Custom val|10|0,5;UI0,3/0,7|7/10|4/5|2/5|8/10|0.76|Không|R10|
|Pilot h264_crf32|regional-clean|Custom val|10|0,5;UI0,3/0,7|5/10|4/5|4/5|7/10|0.6|Không|R10|
|Pilot half_resolution_crf20|regional-clean|Custom val|10|0,5;UI0,3/0,7|5/10|4/5|4/5|8/10|0.72|Không|R10|
|Pilot original|regional-balanced_transforms|Custom val|10|0,5;UI0,3/0,7|7/10|4/5|2/5|7/10|0.68|Không|R10|
|Pilot h264_crf32|regional-balanced_transforms|Custom val|10|0,5;UI0,3/0,7|5/10|3/5|3/5|7/10|0.64|Không|R10|
|Pilot half_resolution_crf20|regional-balanced_transforms|Custom val|10|0,5;UI0,3/0,7|5/10|4/5|4/5|5/10|0.72|Không|R10|
|MoMo head baseline_validation|Xception head|MoMo val trước train|5|0,5;UI0,3/0,7|5/5|3/3|0/2|0/5|1.0|Không|R11|
|MoMo head ensemble_validation|Xception head|MoMo val sau train|5|0,5;UI0,3/0,7|5/5|3/3|0/2|0/5|1.0|Không|R11|
|MoMo head ensemble_custom_diagnostic|Xception head|Custom chẩn đoán|10|0,5;UI0,3/0,7|4/10|4/5|5/5|3/10|0.24|Không|R11|

Nguồn R; metric tính lại từ predictions/confusion matrix:
- R1: `docs/validation/momo-v3-pretrained-20261201-results.csv`.
- R2: `ARCHIVE/outputs/evaluation/ai-image-initial-20261202/predictions.json`.
- R3: `docs/validation/sdfvd-baseline-v1-predictions.json`.
- R4: `docs/validation/sdfvd-fusion-v3-report.json`.
- R5: `docs/validation/sdfvd-full-tail-v1-report.json`.
- R6: `docs/validation/custom-four-branch-v1-comparison.json`.
- R7: `docs/validation/component-development-v1-20261201.json`.
- R8: `docs/validation/custom-v3-full-tail-v1-comparison.json`.
- R9: `outputs/video-candidate-followup-20261203/predictions.json`.
- R10: `docs/validation/controlled-video-pilot-20261203.json`.
- R11: `docs/validation/momo-reviewed-training-20261203.json`.

Ở ngưỡng cảnh báo0,70: model web cảnh báo 1/5 FAKE, 0/5 REAL, 7/10 UNCERTAIN; ứng viên toàn mặt 0/5 FAKE, 0/5 REAL, 8/10 UNCERTAIN (`video-candidate-followup-20261203.json`). AUC web0,72; TPR mục tiêu≥0,8 và chưa kết luận≤0,3 **chưa đạt**. Có 5 REAL nên FPR có bước1/5; không xác nhận mức1%/5%. Bootstrap theo cụm không thể tạo thêm người độc lập (`research-demo-statistics-20261203.json`).

## 8. Dữ liệu và riêng tư

|Bước|Nơi xử lý/lưu|Giữ/xóa|Ra ngoài?|
|---|---|---|---|
|Upload|`outputs/web-runtime/job-*/input.*`, stream giới hạn byte|Xóa input trong `Jobs.run.finally`|Không thấy gửi media|
|Preprocess/inference|Local, preview.mp4, feature trong RAM|Preview tới TTL/xóa job|Local|
|Grad-CAM|Local, ảnh/heatmap base64 trong result RAM/trình duyệt|Theo job, browser/export do người dùng giữ|Không gửi sang OpenAI|
|OpenAI tùy chọn|Backend gọi Responses API HTTPS sau consent|Cache câu trả lời theo job; `store=False`|**Có gửi JSON số liệu**, không ảnh/frame/tên file|

Nguồn `backend/app/main.py:Jobs.run/create_app`, `openai_explanation.py:explanation_payload/OpenAIExplanation.explain`. TTL mặc định600s sau hoàn tất; sweep mỗi15s khi process sống. Không bảo đảm xóa vật lý/an toàn hoặc orphan sau crash; `sweep` chỉ biết job trong RAM, `rmtree(ignore_errors=True)` không báo xóa thất bại.

Allowlist gửi OpenAI: analysis_task, media_type, label, model_version; probability_calibrated/independent_test_available/includes_images_or_video/ai_has_viewed_media; ai_score/photo_like_score/fake_score/real_score; thresholds(real_max,fake_min,binary,photo_like_max,ai_min); coverage; frames_expected/frames_valid; sampling_fps; review_samples[{seconds,fake_score}] tối đa5. Không có request_id, file/path, embedding, thumbnail hoặc heatmap. Trích code, đã ẩn authorization:

```python
body = {'model': model, 'store': False, 'max_output_tokens': 650,
        'instructions': INSTRUCTIONS,
        'input': json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}
response = client.post(ENDPOINT,
    headers={'Authorization': 'Bearer <ẨN>'}, json=body)
```

README câu “không tải ảnh người dùng lên dịch vụ ngoài” còn đúng với code media hiện đọc; **không tương đương không gửi dữ liệu nào ra ngoài**. Server OpenAI giữ/xử lý phía provider bao lâu **CHƯA KIỂM CHỨNG**; `store=False` không chứng minh zero retention. Không gọi OpenAI tính phí trong lượt review này.

## 9. Vận hành

Đo mới 2026-12-03T15:35:38.879923+07:00: `Engine.analyze`, cold instance CPU, video14,25s,15/15 mẫu; gồm load model/normalize/Grad-CAM, không HTTP/OpenAI. Wall **9.409904700005427s**; preprocessing **6899.09ms**. WinAPI GetProcessMemoryInfo: peak **501092352 byte**, trước **222740480**, sau **408121344**; không tính peak FFmpeg con. Đây là một mẫu, không P95/throughput; không reset cache hệ điều hành.

`Get-CimInstance` trong cửa sổ review: i7-12700H,14 core/20 logical; RAM8279613440 byte. Torch2.9.1+cpu, CUDA=False; GPU inference **CHƯA KIỂM CHỨNG**.

`Jobs`:1 worker,4 slot queued/running tổng. Upload10MiB ảnh/50MiB video,≤30s. Local HTTP127.0.0.1; có TrustedHost/origin guard, không thấy auth người dùng/TLS trong app. Giới hạn slot không thay rate-limit public. Load/pentest/restart recovery **CHƯA KIỂM CHỨNG**.

## 10. Giấy phép

Lúc audit chưa có LICENSE root; đợt dọn sau đó đã thêm LICENSE cho đóng góp gốc DeepShieldAI và THIRD_PARTY_NOTICES.md. Code DeepfakeBench kèm `backend/app/models/LICENSE.DeepfakeBench.txt`: **CC BY-NC4.0, hạn chế thương mại**. Head tự train chưa có license riêng được xác minh, không cấp quyền encoder/dataset. SigLIP publisher Apache-2.0 (`manifest.json`); YuNet MIT theo `backend/models/README.md`, chưa đọc lại upstream trong lượt này. FFmpeg build/license **CHƯA KIỂM CHỨNG**.

Đọc metadata/license package cài đặt và package.json: NumPy2.2.6 BSD; OpenCV4.11.0.86 Apache2.0; Pillow11.3.0 MIT-CMU; Torch2.9.1+cpu BSD-3-Clause; FastAPI0.115.12 MIT; Uvicorn0.34.2/HTTPX0.28.1 BSD-3-Clause; Transformers4.57.6/Safetensors0.7.0/hf-xet1.8.0 Apache2.0; pytest8.4.2 MIT; React/ReactDOM19.2.0/Vite7.3.8 MIT. Toàn bộ transitive dependencies/quyền thương mại dự án **CHƯA KIỂM CHỨNG**.

`git ls-files`, `rev-list --objects --all` và quét blob data-URL lúc 2026-12-03T15:40:24.897012+07:00: không thấy media extension thông dụng/ảnh base64 literal. Unreachable history, branch chưa fetch, encoding khác, secret audit toàn diện: **CHƯA KIỂM CHỨNG**. Không suy weights không ghi nhớ dữ liệu.

Attestation trong `ARCHIVE/data/manifests/custom-v3-review-20261201/` ghi21 bản gốc; authenticity độc lập=False, permission inferred=False. Consent hợp lệ cho mọi người/donor **CHƯA KIỂM CHỨNG**. Đã train thử FF++ mirror khi quyền còn NOT_VERIFIED: thiếu sót này chưa được giải quyết bằng việc thêm LICENSE.

## 11. Vấn đề

- Nén/resize cùng CRF20 đổi nhãn nhị phân4/10 video regional (`video-candidate-followup-20261203.json`).
- MoMo ba seed chọn epoch0; 5/5 có trước train, custom toàn mặt vẫn4/10 (`momo-reviewed-training-20261203.json`). FFT5/10, fusion4/10, GRU chưa vượt mean-MLP; xem bảng7.
- REAL SigLIP score **0.9965108036994934** đảo chiều sau JPEG70 (`xai-reliability-20261202.json`); đây chỉ là một case.
- Thiếu calibration, localization ground truth, kiểm tra browser bản API-client mới, test người/nguồn mới. TTL sau crash không được bảo đảm.
- **Tài liệu lệch:** README/`DATA_REVIEW_AND_EXPANSION.md` còn gọi SDFVD holdout, trong khi `SDFVD_TRAINING_DECISION.md` đã chuyển train. README “lần chạy hiện tại46%” là Xception ảnh cũ, không thay SigLIP54/100; phần video mô tả Xception chung thay vì regional3head mặc định. Mốc42/183/219 test là lịch sử. Pilot8/10 và full-sampling7/10 khác sampling, không phải train cải thiện. Source/donor-disjoint không đồng nghĩa person-disjoint.

## 12. Ưu tiên

1. Duyệt người/donor/consent/quyền: hồ sơ nguồn dùng chính thức phải có bằng chứng.
2. Thu người/nguồn mới, khóa test chưa xem: audit không leakage xuyên vai trò.
3. Đủ cụm độc lập/REAL: báo AUC,TPR,FPR,abstention+CI, không chứng nhận FPR5% bằng5 REAL.
4. Train đối chứng cùng split/encode/budget: vượt baseline theo tiêu chí đã chốt, không chọn trên test.
5. Calibration tập riêng: cải thiện NLL/Brier/ECE ngoài tập fit.
6. Dọn tài liệu/license/commit: clone sạch tái hiện test/hash, không mang secret/media.
7. Khi model đạt: đo tải/độ dài, orphan cleanup, auth/TLS nếu public; báo phép đo riêng.

## 13. Tái hiện

Chạy từ root repo; cần đúng environment, weights và data (không có trong Git). Các lệnh audit đã dùng, nguồn timestamp là cửa sổ kiểm tra và log mục3/9:

```powershell
Get-Date -Format 'yyyy-MM-dd HH:mm:ss K'
git status --short
git branch --show-current
git rev-parse HEAD
git log --oneline -20
git diff --stat
git diff --numstat
git ls-remote origin refs/heads/main
git ls-files
git rev-list --objects --all
.\.venv\Scripts\python.exe -m pytest -q
npm --prefix frontend test
Get-CimInstance Win32_Processor
Get-CimInstance Win32_ComputerSystem
```

Audit Python cục bộ dùng `Path.stat().st_size`, `hashlib.file_digest`, `importlib.metadata`; hash so `git ls-files` để xác định tracking. Với từng R, tính lại TP/TN/FP/FN bằng score≥0,5; UNCERTAIN theo label hoặc 0,3<score<0,7; AUC đếm cặp positive>negative, hòa0,5. Có thể gọi `backend.video_evaluation.video_summary` sau chuẩn hóa record. Đo runtime bằng `time.perf_counter`, RAM bằng WinAPI; `Engine().analyze(source,tempdir,lambda p:None,analysis_task='face_manipulation_signals')`, không gửi OpenAI.

Danh sách `git status --short` trước tạo báo cáo (bản báo cáo này cũng là file mới):

```text
M .gitattributes
 M .gitignore
 M Open-DeepShield.cmd
 M README.md
 M artifacts/models/regional-ensemble-v1/README.md
 M backend/app/main.py
 M backend/app/models/__init__.py
 M backend/app/models/xception.py
 M backend/app/services/deepfake_detector.py
 M backend/app/services/face_detector.py
 M backend/app/services/regional_detector.py
 M backend/app/services/video_prediction.py
 M backend/models/README.md
 M configs/datasets/ffpp-official-splits/README.md
 M configs/datasets/ffpp-official-splits/sources.json
 M configs/models/ai-image-siglip-v1.json
 M configs/models/regional-ensemble-v1.json
 M docs/ACCURACY_IMPROVEMENT_PLAN.md
 M docs/ALIGNMENT_EXPERIMENT.md
 M docs/COMPONENT_DEVELOPMENT.md
 M docs/CROP_BOUNDARY_EXPERIMENT.md
 M docs/CUSTOM_V3_ALIGNMENT_COMPRESSION.md
 M docs/CUSTOM_V3_TRAINING_REVIEW.md
 M docs/CUSTOM_V3_VALIDATION_DIAGNOSTIC.md
 M docs/DATA_REVIEW_AND_EXPANSION.md
 M docs/FOUR_BRANCH_CUSTOM_EXPERIMENT.md
 M docs/GRADCAM.md
 M docs/MOMO_DATASET_SPLIT.md
 M docs/MOMO_FACE_CROPS.md
 M docs/MOMO_V3_PRETRAINED_EVALUATION.md
 M docs/MULTI_REGION_EXPERIMENT.md
 M docs/SDFVD_BASELINE.md
 M docs/SDFVD_FULL_FACE_TAIL.md
 M docs/SDFVD_FUSION_TRAINING.md
 M docs/SDFVD_TRAINING_DECISION.md
 M docs/T05_HANDOFF.md
 M docs/T05_VALIDATION.md
 M docs/T06_HANDOFF.md
 M docs/T06_VALIDATION.md
 M docs/T07_HANDOFF.md
 M docs/TRAINING_RESULTS.md
 M docs/VIDEO_POLICY_EXPERIMENT.md
 M docs/VIDEO_PREDICTION_TIMESTAMPS.md
 M docs/XAI_RELIABILITY.md
 M docs/XCEPTION_HEAD_TRAINING.md
 M docs/XCEPTION_PRETRAINED_INTEGRATION.md
 M docs/validation/ai-image-activation-20261202.json
 M docs/validation/ai-image-initial-20261202.json
 M docs/validation/alignment-ablation-v1.json
 M docs/validation/component-development-v1-20261201.json
 M docs/validation/crop-boundary-sdfvd-val-v1-config.json
 M docs/validation/crop-boundary-sdfvd-val-v1-summary.json
 M docs/validation/crop-boundary-sdfvd-val-v1-verification.json
 M docs/validation/custom-four-branch-v1-comparison.json
 M docs/validation/custom-v3-alignment-compression-20261201.json
 M docs/validation/custom-v3-development-v1-summary.json
 M docs/validation/custom-v3-full-tail-v1-comparison.json
 M docs/validation/custom-v3-head-v1-comparison.json
 M docs/validation/custom-v3-training-review-20261201.json
 M docs/validation/custom-v3-validation-diagnostic-20261201.json
 M docs/validation/gradcam-20261202.json
 M docs/validation/momo-crop-review-v2-summary.json
 M docs/validation/momo-face-crops-v1-summary.json
 M docs/validation/momo-reviewed-v2-summary.json
 M docs/validation/momo-v2-inventory-summary.json
 M docs/validation/momo-v2-report.json
 M docs/validation/momo-v3-pretrained-20261201-summary.json
 M docs/validation/momo-v3-pretrained-20261201-verification.json
 M docs/validation/multi-region-momo-v1-summary.json
 M docs/validation/multi-region-momo-v1-verification.json
 M docs/validation/multi-region-sdfvd-v1-summary.json
 M docs/validation/multi-region-sdfvd-v1-verification.json
 M docs/validation/sdfvd-baseline-v1-config.json
 M docs/validation/sdfvd-baseline-v1-predictions.json
 M docs/validation/sdfvd-baseline-v1-summary.json
 M docs/validation/sdfvd-baseline-v1-verification.json
 M docs/validation/sdfvd-full-tail-v1-report.json
 M docs/validation/sdfvd-full-tail-v1-run.json
 M docs/validation/sdfvd-full-tail-v1-verification.json
 M docs/validation/sdfvd-fusion-v3-comparison.json
 M docs/validation/sdfvd-fusion-v3-execution-notes.json
 M docs/validation/sdfvd-fusion-v3-report.json
 M docs/validation/sdfvd-fusion-v3-run.json
 M docs/validation/sdfvd-fusion-v3-verification.json
 M docs/validation/sdfvd-multiregion-development-v1-summary.json
 M docs/validation/sdfvd-v1-candidate-summary.json
 M docs/validation/t06-image-predictions.json
 M docs/validation/t06-image-smoke.json
 M docs/validation/t07-video-predictions.json
 M docs/validation/t07-video-summary.json
 M docs/validation/video-policy-ablation-v1.json
 M docs/validation/video-regional-integration-20261201.json
 M docs/validation/xai-reliability-20261202.json
 M docs/validation/xception-head-v1-report.json
 M docs/validation/xception-head-v1-run.json
 M docs/validation/xception-head-v1-verification.json
 M docs/validation/xception-integration-20261130.json
 M frontend/index.html
 M frontend/package.json
 M frontend/src/main.jsx
 M frontend/src/style.css
 M frontend/src/videoEvidence.js
 M frontend/src/videoEvidence.test.js
 M pytest.ini
 M requirements-dev.txt
 M requirements.txt
 M scripts/Start-DeepShield.ps1
 M scripts/baseline_sdfvd.py
 M scripts/compare_alignment.py
 M scripts/create_face_crops.py
 M tests/test_ai_image_routing.py
 M tests/test_face_crop_export.py
 M tests/test_sdfvd_baseline.py
?? .env.example
?? Open-DeepShield-Env.cmd
?? Open-DeepShield-OpenAI.cmd
?? Remove-Old-Project.cmd
?? Remove-Old-Project.ps1
?? backend/app/services/decision_policy.py
?? backend/app/services/image_io.py
?? backend/app/services/openai_explanation.py
?? backend/app/services/regional_contract.py
?? backend/evaluation_protocol.py
?? backend/evaluation_statistics.py
?? backend/video_evaluation.py
?? configs/evaluation/
?? docs/ALERT_POLICY.md
?? docs/CONTROLLED_VIDEO_DEVELOPMENT.md
?? docs/MEDIA_FLOW_INTEGRATION.md
?? docs/MOMO_REVIEWED_TRAINING.md
?? docs/OPENAI_EXPLANATION.md
?? docs/RESEARCH_EVALUATION_V2.md
?? docs/VIDEO_ALIGNMENT_AND_SEPARATE_TEST.md
?? docs/VIDEO_CANDIDATE_FOLLOWUP.md
?? docs/validation/alert-policy-20261202.json
?? docs/validation/controlled-video-pilot-20261203.json
?? docs/validation/full-media-integration-20261203.json
?? docs/validation/media-flow-integration-20261202.json
?? docs/validation/momo-reviewed-training-20261203.json
?? docs/validation/openai-explanation-destination-20261202.json
?? docs/validation/research-demo-statistics-20261203.json
?? docs/validation/video-alignment-separate-test-20261202.json
?? docs/validation/video-candidate-followup-20261203.json
?? frontend/src/OpenAIExplanation.jsx
?? frontend/src/mediaApi.js
?? frontend/src/mediaApi.test.js
?? frontend/vite.config.js
?? scripts/Start-DeepShield-Env.ps1
?? scripts/controlled_video_development.py
?? scripts/evaluate_video_split.py
?? scripts/lock_video_test.py
?? scripts/report_controlled_video_development.py
?? scripts/report_video_statistics.py
?? scripts/train_momo_reviewed.py
?? scripts/verify_media_flow.py
?? scripts/verify_regional_alignment.py
?? scripts/verify_video_candidate.py
?? tests/test_controlled_video_development.py
?? tests/test_decision_policy.py
?? tests/test_evaluation_protocol_v2.py
?? tests/test_media_integration.py
?? tests/test_momo_reviewed_training.py
?? tests/test_openai_explanation.py
?? tests/test_unicode_paths.py
?? tests/test_video_candidate.py
?? tests/test_video_evaluation.py
```
