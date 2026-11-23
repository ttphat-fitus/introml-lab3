# Hướng dẫn chạy repo trên Google Colab

Dành cho mọi thành viên. Làm phần **Chuẩn bị** một lần, sau đó mỗi lần chạy chỉ cần phần **Chạy notebook**.

Notebook: [`notebooks/colab_setup.ipynb`](../notebooks/colab_setup.ipynb)

## Chuẩn bị (làm một lần)

### 1. Nhận quyền vào repo
Repo đang để private. Nhờ chủ repo mời bạn làm collaborator (Settings → Collaborators), rồi mở email/thông báo GitHub và bấm **Accept invitation**.

### 2. Tạo GitHub token chỉ có quyền đọc
Colab cần token để clone repo private.

- **Fine-grained token** (khuyên dùng): GitHub → ảnh đại diện → **Settings** → **Developer settings** → **Personal access tokens** → **Fine-grained tokens** → **Generate new token**
  - Repository access: **Only select repositories** → `introml-lab3`
  - Permissions → Repository permissions → **Contents: Read-only**
- **Token classic** (nếu không chọn được repo ở trên): **Tokens (classic)** → **Generate new token (classic)** → chỉ tick **repo**.

Chép chuỗi token ngay (bắt đầu bằng `github_pat_` hoặc `ghp_`); rời trang là không xem lại được. **Không** gửi token cho ai, không dán vào notebook hay chat.

### 3. Lưu token vào Colab Secrets
Mở Colab → thanh bên trái → biểu tượng **🔑 Secrets** → **Add new secret**:

| Ô | Điền |
|---|---|
| Name | `GITHUB_TOKEN` |
| Value | chuỗi token vừa chép (một dòng, không có dấu cách) |

Bật công tắc **Notebook access**. Secret gắn với tài khoản Google của bạn nên các notebook khác dùng lại được.

## Chạy notebook

1. Mở notebook: Colab → **File → Open notebook** → tab **GitHub** → tick **Include private repos** → repo `ttphat-fitus/introml-lab3` → chọn nhánh → `notebooks/colab_setup.ipynb`.
   (Hoặc **File → Upload notebook** nếu đã có file trên máy.)
2. **Runtime → Change runtime type → T4 GPU**.
3. Ở ô cấu hình, đặt `BRANCH` là nhánh muốn chạy (`main` sau khi đã merge, hoặc nhánh của bạn).
4. Mở 🔑 Secrets, bật **Notebook access** cho `GITHUB_TOKEN` (mỗi notebook mới phải bật lại).
5. **Runtime → Run all**. Khi được hỏi quyền Google Drive, bấm **Connect to Google Drive** và cho phép.

### Kết quả mong đợi

| Bước | Dấu hiệu chạy đúng |
|---|---|
| 1 | In ra tên GPU (Tesla T4) |
| 4 – Clone | In `Commit: …` của nhánh đã chọn |
| 5 – Cài đặt | Dòng cuối `✅ clip_lab 0.1.0 từ /content/introml-lab3/src/...` |
| 6 – Chạy thử | `cat` có xác suất cao nhất, in `✅ Model chạy đúng` |
| 7a | `✅ CIFAR-10 sẵn sàng tại …` (lần đầu tải ~170 MB) |
| 7b | `Colab (cuda): …% | Repo (mps): 89.90%`, chênh dưới 0,3 điểm → `✅ Tái lập được` |

Bước 7b có thể **im lặng 1–5 phút** vì `clip-eval` không in tiến trình mã hoá ảnh; xem thanh RAM/GPU góc trên bên phải để biết đang chạy.

## Lỗi thường gặp

| Thông báo | Nguyên nhân | Cách sửa |
|---|---|---|
| `Fetch for https://api.github.com/... failed: 404` khi mở notebook | Repo private, Colab chưa được cấp quyền GitHub | Mở qua tab GitHub có tick **Include private repos**, hoặc Upload notebook |
| `Không tìm thấy secret GITHUB_TOKEN` | Chưa tạo secret, sai tên, hoặc chưa bật Notebook access | Kiểm tra lại mục Chuẩn bị 3 |
| `url contains a newline` / `credential url cannot be parsed` | Ô Value của secret không phải token | Dán lại đúng chuỗi token |
| `NameError: name 'REPO_URL' is not defined` | Chạy lẻ một ô sau khi phiên bị khởi động lại | **Run all** từ đầu |
| `No module named 'clip_lab'` | Đang chạy notebook bản cũ | Mở lại notebook mới nhất, Runtime → Disconnect and delete runtime, Run all |
| `SafetensorError: header too large` | File model trong cache bị ghi dở (bản notebook cũ lưu model trên Drive) | Runtime → **Restart session** rồi Run all; ô 3 tự xoá cache cũ trên Drive |
| Colab báo cần **Restart session** sau khi cài | Thư viện vừa được nâng cấp | Restart rồi Run all lại |

## Lưu ý khi làm việc nhóm

- Kết quả trong `outputs/` sẽ mất khi tắt phiên; ô 9 sao chép sang Drive. Muốn đưa kết quả vào repo thì commit qua Pull Request.
- Trước khi lưu notebook từ Colab lên GitHub (**File → Save a copy in GitHub**): **Edit → Clear all outputs**.
- Cảnh báo `unauthenticated requests to the HF Hub` là bình thường, không cần xử lý.
