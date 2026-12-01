# Lab 03 – Bảng dự án

Cập nhật phần Phát: 24/11/2026 · Kế hoạch gốc: 19/11/2026, Trần Đình Khoa

**Handoff tuần 2 của Phát:** R09/R14–R17 đã có implementation và đang chờ reviewer tương ứng. Xem [protocol](../reports/fewshot-protocol.md), [API/handoff](fewshot-handoff.md) và [validation evidence ngày 24/11](../reports/week2-validation-evidence.json). Snapshot 24/11 ghi nhận test và fixture synthetic. Cache R13 và bước chuẩn bị bundle train/validation hiện đã được tích hợp; lệnh chạy nằm trong API/handoff. Trạng thái 👀 không có nghĩa đã được reviewer duyệt.

- **Bài báo:** Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021 – mô hình CLIP ViT-B/32.
- **Hướng đã chọn:** Option 2 – Model Improvement: dùng bộ phân loại zero-shot của CLIP làm điểm khởi đầu cho few-shot (khắc phục hiện tượng few-shot kém zero-shot, mục 3.1.5 và Phần 6 của bài). Nghiên cứu prompt đã làm được giữ lại làm **baseline zero-shot mạnh**; app Gradio chỉ dùng làm demo phụ trong video.
- **Theo dõi công việc:** GitHub Issues (mã R01–R30) và file `Lab03_PhanCong.xlsx` trong thư mục Drive chung `<link Drive chung>`. File này chỉ tóm tắt; trạng thái chi tiết xem ở Issues.

## Thành viên

| Thành viên | Vai trò | Task phụ trách |
|---|---|---|---|
| Trần Đình Khoa | Hạ tầng repo & tích hợp | R01, R02, R03, R08, R11, R13, R18, R26, R30 |
| Trịnh Tấn Phát | Phương pháp cải tiến (người viết code gốc) | R09, R14, R15, R16, R17, R24 |
| Nguyễn Trung Hiếu | Lý thuyết & báo cáo | R04, R07, R24, R25 |
| Lê Minh Đức  | Dữ liệu & trực quan | R06, R10, R12, R22, R23, R27 |
| Lại Minh Thông  | Tái lập & thực nghiệm | R05, R19, R20, R21; dựng video R28 |

Cả nhóm: R28 (slide, video), R29 (kiểm tra chéo). Mỗi task có một người review khác người làm (xem cột Review bên dưới).

## Tình trạng thực tế (19/11/2026)

**Đã có trong repo** (code gốc `ebaee0b` đã merge; remote `main@247d084` được kiểm tra ngày 24/11):

- Đánh giá zero-shot ViT-B/32 trên CIFAR-10 và Oxford-IIIT Pet, chia validation/test chống rò rỉ, lưu đầy đủ thông tin chạy.
- Nghiên cứu prompt: chọn trên validation, đánh giá test một lần (CIFAR-10 −0,15 điểm; Pets +0,87 điểm; 1 seed, chưa kiểm định thống kê).
- App Gradio (phân loại và tìm ảnh) – ngoài phạm vi Option 2.
- Notebook Colab `notebooks/colab_setup.ipynb` và hướng dẫn `docs/colab-guide.vi.md` (R03, nhánh `add-setup`).

**Còn thiếu so với đề Lab03:**

| Vấn đề | Mức độ | Task |
|---|---|---|
| Chưa có dataset không nằm trong bài báo (bắt buộc) | Mất điểm trực tiếp | R10, R11, R12 |
| So zero-shot với số linear probe của bài (95,1%); đúng phải là 91,3% / 87,0% (Bảng 11) | Sai số liệu | R04, R06 |
| CIFAR-10 thấp hơn bài báo 1,5 điểm chưa giải thích | Thiếu phần tái lập | R05 |
| Chưa có đóng góp cải tiến riêng (prompt engineering là kỹ thuật bài báo đã làm) | Option 2 yếu | R09, R13–R21 |
| Chưa có kiểm định thống kê, mới 1 seed | Phân tích yếu | R19, R20 |
| Tài liệu giải thích code đã có trong repo | Yêu cầu 3.3.2 | R08 |
| Phân tích bài báo còn sơ lược | Yêu cầu 3.2 | R07 |
| Chưa có báo cáo IEEE, video | Nộp bài | R25, R28 |
| Code đã có trong `main` | Quy trình | R01 |

## Mốc kiểm tra (gate)

Các mốc trước đây ghi "Complete/Approved 8–10/11" đã được đặt lại theo kế hoạch mới, vì hướng nghiên cứu thay đổi và còn thiếu các phần ở bảng trên.

| Gate | Hạn | Điều kiện đạt | Trạng thái |
|---|---|---|---|
| G1 – Chốt giao thức | 25/11 | Số tham chiếu đúng (R04); phân tích bài báo đủ mục 3.2 (R07); vấn đề và giả thuyết few-shot (R09); dataset mới đã chọn (R10); code ở `main` (R01) | Chưa đạt – giao thức prompt ngày 8/11 là bản nháp, cần cập nhật cho few-shot |
| G2 – Baseline và hạ tầng | 02/12 | Tái lập CIFAR-10 (R05); zero-shot trên dataset mới (R12); cache đặc trưng, k-shot, baseline và 2 cải tiến chạy được (R13–R18); hàm thống kê (R19) | Một phần – đã có baseline zero-shot CIFAR-10/Pets |
| G3 – Khoá đánh giá | 04/12 | Cấu hình few-shot (k, seed, α, siêu tham số) được chốt trên validation trước khi chạy test (R18, R20) | Chưa đạt |
| G4 – Nộp bài | 09/12 | Báo cáo PDF, README chạy lại được, link dataset công khai, video ≤ 30 phút, kiểm tra chéo (R25–R30) | Chưa đạt |

## Kế hoạch theo tuần

Trạng thái: ⬜ chưa làm · 🔄 đang làm · 👀 đang review · ✅ xong · ⛔ bị chặn

### Tuần 1 (19–25/11)

| Mã | Task | Phụ trách | Review | Hạn | Trạng thái |
|---|---|---|---|---|---|
| R01 | Đưa code vào `main`, bảo vệ nhánh, mời thành viên | Khoa | Phát | 19/11 | ⬜ |
| R02 | Cập nhật bảng dự án theo thực tế | Khoa | Hiếu | 21/11 | 👀 |
| R03 | Notebook Colab chạy repo | Khoa | Thông | 19/11 | 👀 chờ ghi kết quả bước 7b |
| R04 | Sửa số liệu tham chiếu của bài báo | Hiếu | Thông | 21/11 | ⬜ |
| R05 | Tái lập CIFAR-10 bằng `openai/CLIP` | Thông | Phát | 24/11 | 👀 script + kết quả test + báo cáo `reports/r05-openai-reproduction.md`, chờ Phát review |
| R06 | Thêm độ đo mean per-class accuracy | Đức | Thông | 23/11 | ⬜ |
| R07 | Mở rộng phân tích bài báo (mục 3.2) | Hiếu | Đức | 25/11 | ⬜ |
| R08 | Tài liệu giải thích code | Khoa | Phát | 25/11 | ⬜ |
| R09 | Vấn đề và giả thuyết cho cải tiến few-shot | Phát | Hiếu | 23/11 | 👀 protocol/config đã có, chờ Hiếu review |
| R10 | Chọn dataset mới | Đức | Hiếu | 22/11 | ⬜ ưu tiên: chặn R11, R12 |

### Tuần 2 (26/11–02/12)

| Mã | Task | Phụ trách | Review | Hạn | Trạng thái |
|---|---|---|---|---|---|
| R11 | Loader ImageFolder cho dataset mới | Khoa | Đức | 28/11 | ⬜ |
| R12 | Prompt và zero-shot trên dataset mới | Đức | Thông | 01/12 | ⬜ |
| R13 | Cache đặc trưng ảnh | Khoa | Phát | 27/11 | ⬜ đường găng |
| R14 | Chia k-shot (k = 1–16, 5 seed) | Phát | Thông | 28/11 | 👀 sampler + invariant tests đã có, chờ Thông review |
| R15 | Baseline linear probe k-shot | Phát | Thông | 29/11 | 👀 reference probe + tests đã có, chờ Thông review |
| R16 | Cải tiến 1: khởi tạo bằng vector văn bản | Phát | Khoa | 01/12 | 👀 text/random control + tests đã có, chờ Khoa review |
| R17 | Cải tiến 2: trộn logit zero-shot và few-shot | Phát | Khoa | 01/12 | 👀 mixture + endpoint tests đã có, chờ Khoa review |
| R18 | Lệnh `clip-eval fewshot` và config | Khoa | Phát | 02/12 | ⬜ |
| R19 | Kiểm định thống kê (bootstrap, McNemar) | Thông | Phát | 02/12 | ⬜ |

### Tuần 3 (03–09/12)

| Mã | Task | Phụ trách | Review | Hạn | Trạng thái |
|---|---|---|---|---|---|
| R20 | Chạy toàn bộ thí nghiệm few-shot | Thông | Phát | 04/12 | ⬜ đường găng |
| R21 | Ablation | Thông | Phát | 05/12 | 👀 code + config + notebook Kaggle, chờ chạy rồi viết `reports/r21-ablation.md` |
| R22 | Biểu đồ và bảng tổng hợp | Đức | Hiếu | 05/12 | ⬜ |
| R23 | Phân tích lỗi trên dataset mới | Đức | Phát | 06/12 | ⬜ |
| R24 | Viết Results & Discussion | Hiếu + Phát | Khoa | 07/12 | ⬜ |
| R25 | Báo cáo PDF theo mẫu IEEE | Hiếu | Khoa | 08/12 | ⬜ |
| R26 | README hoàn chỉnh | Khoa | Thông | 07/12 | ⬜ |
| R27 | Link dataset công khai | Đức | Khoa | 06/12 | ⬜ |
| R28 | Slide và video (≤ 30 phút) | Cả nhóm | – | 09/12 | ⬜ |
| R29 | Kiểm tra chéo | Cả nhóm | – | 08/12 | ⬜ |
| R30 | Nén `[GroupXX].zip` và nộp | Khoa | Hiếu | 09/12 | ⬜ |

**Đường găng:** R01 → R13 → R14 → R15 → R16/R17 → R18 → R20 → R22 → R24 → R25. Hạn chót là đề xuất theo lịch 3 tuần; chỉnh lại khi có hạn nộp chính thức.

## Quy tắc làm việc

- Mỗi task một nhánh tạo từ `main`, tên dạng `r10-dataset-moi`; xong mở Pull Request vào `main`, ghi `Closes #<số issue>`, nhờ người review trong bảng. Không push thẳng lên `main`.
- Cập nhật trạng thái ở GitHub Issues và file Excel; bảng trong file này cập nhật ở mỗi gate.
- `openspec/changes/.../tasks.md` là kế hoạch cũ của hướng nghiên cứu prompt, **không** dùng để theo dõi tiến độ nữa.
- Không commit dữ liệu tải về, cache model, ảnh gallery, chỉ mục embedding, token.
- Trước khi lưu notebook từ Colab lên GitHub: **Edit → Clear all outputs**.
- Không dùng kết quả trên tập test để chọn prompt, chọn k hay chỉnh siêu tham số.
- Dữ liệu chung, kết quả và tài liệu báo cáo để trong thư mục Drive chung; bộ nhớ đệm Colab để trong Drive riêng của từng người.

## Nhật ký quyết định

| Ngày | Quyết định | Lý do |
|---|---|---|
| 08/11 | Nghiên cứu prompt trên CIFAR-10 và Oxford-IIIT Pet (giao thức trong `reports/research-protocol.md`) | Bản kế hoạch ban đầu |
| 19/11 | Chuyển sang Option 2 với cải tiến few-shot khởi đầu từ zero-shot; prompt ensemble tốt nhất làm baseline zero-shot | Prompt engineering là kỹ thuật bài báo đã làm, đóng góp riêng mỏng; few-shot kém zero-shot là hạn chế bài báo tự nêu |
| 19/11 | Bổ sung ít nhất một dataset không có trong bài báo | Đề Lab03 bắt buộc |
| 19/11 | Chạy trên Colab bằng `notebooks/colab_setup.ipynb`; cache model không lưu trên Google Drive | File model 605 MB lưu trên Drive bị ghi dở khi runtime bị xoá (`SafetensorError: header too large`) |
| 19/11 | Phân công 5 thành viên theo vai trò (bảng trên) | Mỗi người có phần code/tài liệu riêng để thể hiện đóng góp |
