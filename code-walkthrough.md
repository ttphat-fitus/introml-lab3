# Tài liệu giải thích code (code walkthrough)

## 1. Cấu trúc thư mục và chức năng

    introml-lab3/
    │
    ├── 🔧 PHÒNG MÁY – code chạy thật
    │   ├── src/clip_lab/          ← "thư viện" của nhóm
    │   │   ├── __init__.py        đánh dấu đây là package, ghi số phiên bản
    │   │   ├── cli.py             nhận lệnh từ terminal (clip-eval ...)
    │   │   ├── config.py          đọc file YAML, tìm đường dẫn repo
    │   │   ├── datasets.py        nạp CIFAR-10 / Pet, chia validation/test
    │   │   ├── model.py           gói CLIP lại: ảnh → vector, chữ → vector
    │   │   ├── prompts.py         tạo câu prompt, gộp thành vector cho mỗi lớp
    │   │   ├── evaluate.py        "nhạc trưởng": ghép tất cả lại, chạy đánh giá
    │   │   ├── metrics.py         tính accuracy, F1, confusion matrix
    │   │   ├── reporting.py       từ kết quả → bảng CSV + biểu đồ
    │   │   └── gallery.py         tạo kho ảnh Pet để demo tìm kiếm
    │   └── app.py                 giao diện demo Gradio
    │
    ├── ⚙️ PHÒNG ĐIỀU KHIỂN – cấu hình, không có logic
    │   └── configs/
    │       ├── eval/              mỗi dataset 1 file: tên lớp, model, seed, tỉ lệ validation
    │       ├── prompts/           bộ prompt gốc của OpenAI (baseline)
    │       └── experiments/       các bộ prompt nhóm tự đề xuất để thử
    │
    ├── 📦 KHO – dữ liệu vào và kết quả ra
    │   ├── data/                  chỉ có README; ảnh tải về cache/ (không đưa lên Git)
    │   └── outputs/metrics/       file JSON/CSV kết quả đã chạy
    │
    ├── 📝 PHÒNG GIẤY TỜ – tài liệu
    │   ├── reports/               báo cáo, phân tích bài báo, protocol, dàn ý thuyết trình
    │   ├── docs/project-board.md  bảng phân công
    │   └── notebooks/             notebook + hướng dẫn chạy trên Colab
    │
    └── 🏗️ HẠ TẦNG – môi trường và quản lý
        ├── pyproject.toml         khai báo thư viện cần cài + tạo lệnh clip-eval
        ├── uv.lock                khóa chính xác phiên bản từng thư viện
        ├── .python-version        Python 3.11
        ├── .gitignore             những thứ KHÔNG đưa lên Git (data, cache)
        └── openspec/              spec/thiết kế viết trước khi code (không chạy)

## 2. Entry point (điểm vào)

Entry point là chỗ chương trình bắt đầu chạy khi bạn gõ lệnh. Repo này có 3 entry point và 1 lối tắt.

| Cửa                                 | Lệnh gõ                  | Chạy vào hàm nào        | Làm gì                           |
|-------------------------------------|--------------------------|-------------------------|----------------------------------|
| Đánh giá (cửa chính của nghiên cứu) | `clip-eval baseline ...` | `cli.py` → `main()`     | Chạy zero-shot, tính metric      |
| Tạo kho ảnh                         | `clip-gallery ...`       | `gallery.py` → `main()` | Chuẩn bị ảnh Pet cho demo        |
| Demo                                | `python app.py`          | `app.py` → `main()`     | Mở giao diện web                 |
| Lối tắt: Colab                      | chạy từng cell           | `colab_setup.ipynb`     | Cài đặt rồi gọi lại cửa đánh giá |

-   Nơi bắt đầu có thể được nhận ra ở `pyproject.toml` (mục `[project.scripts]`).

## 3. Các hàm quan trọng: đi theo dữ liệu

### 3.1. Phân tích các hàm khi gõ `clip-eval baseline`

**Một số khái niệm cần biết trước:**

-   **Embedding (vector nhúng):** là một dãy số đại diện cho ý nghĩa của ảnh hoặc của chữ. Với ViT-B/32 là 512 con số. Ví dụ: 1 ảnh con chó và câu “a photo of a dog” cho ra 2 vector gần nhau.
-   **Batch:** xử lý nhiều ảnh một lượt. Ở đây `batch_size = 64`.
-   **DataLoader:** công cụ của PyTorch, gom ảnh thành từng lô 64 ảnh rồi đưa vào mô hình.
-   **Stratified split (chia phân tầng):** khi cắt 10% làm validation, cắt đều từng lớp.
-   **Shape** `[N, 512]`**:** ma trận N hàng, 512 cột. Mỗi hàng là embedding của một ảnh.

![Sơ đồ 1](docs/assets/code-walkthrough/media/image1.png)

![Sơ đồ 2](docs/assets/code-walkthrough/media/image2.png)

![Sơ đồ 3](docs/assets/code-walkthrough/media/image3.png)

Phần 3: một số file phụ trợ

Retrieval (truy xuất / tìm kiếm): cho một câu hỏi, tìm trong kho những mục giống nhất. Phân loại hỏi "ảnh này thuộc lớp nào?". Truy xuất thì hỏi ngược lại: "trong kho, ảnh nào giống câu 'a fluffy white dog' nhất?". Với CLIP, hai việc này dùng cùng một phép toán. Đây cũng là một năng lực được nêu trong bài báo.

Index (chỉ mục): embedding của toàn bộ kho ảnh được tính trước một lần rồi lưu lại.

Manifest: file "danh sách kèm lý lịch". Nó ghi hàng thứ i trong file embedding ứng với ảnh nào, nhãn gì, tạo bằng model revision nào. File .npy chỉ chứa các con số, manifest cho biết các con số đó là của ai.

Top-k và argsort: np.argsort(scores) trả về thứ tự vị trí khi sắp xếp điểm tăng dần, \[::-1\] đảo lại thành giảm dần, \[:k\] lấy k vị trí đầu.

Quy trình chạy của demo

![Sơ đồ 4](docs/assets/code-walkthrough/media/image4.png)

**W3 – Dữ liệu và tiền xử lý**

1.  **Nạp dữ liệu: load\_benchmark(): từ file trên đía đến các lô ảnh**

Định nghĩa: trong PyTorch, Dataset là một đối tượng có 2 khả năng: cho biết có bao nhiêu mẫu (len(ds)) và lấy mẫu thứ i (ds\[i\]).

Định nghĩa: DataLoader lấy lần lượt các mẫu từ Dataset, gom thành từng lô (batch), rồi đưa ra từng lô một.

![Sơ đồ 5](docs/assets/code-walkthrough/media/image5.png)

2.  Tiền xử lí ảnh:

    ảnh PIL đủ mọi kích cỡ biến thành tensor \[64, 3, 224, 224\] như thế nào

### 6 bước tiền xử lý

| **\#** | **Bước**                    | **Làm gì**                       | **Vì sao**                                   |
|--------|-----------------------------|----------------------------------|----------------------------------------------|
| 1      | Chuyển RGB                  | đảm bảo 3 kênh                   | Mô hình chỉ nhận đúng 3 kênh                 |
| 2      | **Resize cạnh ngắn về 224** | phóng to hoặc thu nhỏ, giữ tỉ lệ | ViT-B/32 cần ảnh 224×224                     |
| 3      | **Cắt giữa 224×224**        | bỏ phần thừa hai bên             | Ảnh phải vuông                               |
| 4      | Rescale                     | chia 255: \[0, 255\] → \[0, 1\]  | Đưa về số thực nhỏ                           |
| 5      | **Normalize**               | (x − mean) / std từng kênh       | Khớp với dữ liệu lúc mô hình được huấn luyện |
| 6      | Gom lô                      | xếp chồng 64 ảnh                 | Ra \[64, 3, 224, 224\]                       |

Bước 2 và 3 thay đổi **hình học** của ảnh

![Sơ đồ 6](docs/assets/code-walkthrough/media/image6.png)

Bước 2: resize và “bicubic”

-   **Nearest (lân cận gần nhất):** pixel mới lấy màu của pixel gốc gần nhất. Ảnh ra **vỡ ô vuông**, như phóng to ảnh trong game cũ.

-   **Bicubic (nội suy bậc ba):** pixel mới được tính từ **16 pixel gốc xung quanh** (lưới 4×4), theo một đường cong mượt. Ảnh ra **mượt nhưng mờ**.

    Bước 2-3: resize về 224\*224 thì có 2 cách

    \- 1 là ép thẳng 500\* 375 về 224\*224 thì giữ đc nội dung nhưng con vật bị bóp méo

    \- 2 là resize rồi cắt cạnh (CLIP dùng ) thì giữ đúng tỉ lệ nhưng mất phần rìa

    Bước 5: Normalize ở đây là “chuẩn hóa z-score"

    x\_mới = (x − mean) / std

**Vì sao phải làm vậy?** Có hai lý do:

1.  **Giúp mạng nơ-ron học ổn định**

2.  Phải khớp với lúc huấn luyện (lý do quan trọng với nhóm

    ![Sơ đồ 7](docs/assets/code-walkthrough/media/image7.png)

3.  Tiền xử lí văn bản

    Có 2 tầng: tầng của nhóm (tạo câu ) và tầng của thử viện (biến câu thành số )  
    Tầng 1: tạo câu

    mẫu câu "a photo of a {}." × tên lớp "cat" → "a photo of a cat."

    Tầng 2: biến câu thành số (CLIPTokenizier làm)

    Token: đơn vị nhỏ nhất mà mô hình đọc, có thể là một từ, một mảnh từ hoặc một dấu câu. Mỗi token có một id (số nguyên) trong từ điển khoảng 49.400 mục

| **Bước** | **Làm gì**                                                  | **Ví dụ với "a photo of a cat."**                             |
|----------|-------------------------------------------------------------|---------------------------------------------------------------|
| 1        | Làm sạch và **chuyển chữ thường**                           | "a photo of a cat."                                           |
| 2        | Tách **BPE**                                                | a · photo · of · a · cat · .                                  |
| 3        | Thêm token đầu và cuối                                      | &lt;\|startoftext\|&gt; … &lt;\|endoftext\|&gt;, tổng 8 token |
| 4        | Đổi token thành id                                          | \[49406, …, 49407\]                                           |
| 5        | **Padding** cho cả lô dài bằng câu dài nhất; cắt nếu quá 77 | input\_ids \[B, L\] + attention\_mask \[B, L\]                |

**Ba chi tiết đáng nhớ:**

1.  **Chữ thường hóa**

2.  BPE xử lý từ hiếm.

3.  Padding và attention\_mask.

    Padding (đệm): các câu trong lô dài ngắn khác nhau, nhưng tensor phải hình chữ nhật, nên câu ngắn được đệm thêm token vô nghĩa cho bằng câu dài nhất.  
    attention\_mask: mảng 1/0 đánh dấu token thật (1) và token đệm (0), để mô hình bỏ qua phần đệm.

    ![Sơ đồ 8](docs/assets/code-walkthrough/media/image8.png)

4.  Nối lại thành 1 bức tranh hoàn chỉnh (W3.1 -&gt; W3.3)

    ![Sơ đồ 9](docs/assets/code-walkthrough/media/image9.png)

    **W4.Kiến trúc ViT-B/32**

    **4.1 mã hóa ảnh**

    ![Sơ đồ 10](docs/assets/code-walkthrough/media/image10.png)

**Bước 2: Cắt ô và chiếu (patch embedding).**  
Ảnh 224×224 chia cho ô 32×32 được lưới **7×7 = 49 ô**. Đây chính là con số "/32" trong tên ViT-B/32. Mỗi ô có 32 × 32 × 3 = **3.072 số**, được nhân với một ma trận đã học để còn **768 số**. (MỖI ĐIỂM CÓ 3 KÊNH MÀU RGB NÊN NHÂN THÊM 3)

> **768** là "độ rộng" (hidden size) của ViT cỡ **B**ase: mỗi token được mô tả bằng 768 con số suốt 12 lớp.

Trong code thư viện, bước này viết bằng nn.Conv2d(3, 768, kernel\_size=32, stride=32)

Bước 3: Token CLS.

Token CLS (classification) là một vector 768 số đã học, không lấy từ ảnh, được chèn vào đầu chuỗi. Ban đầu nó "trống", nhưng qua 12 lớp nó thu gom thông tin từ cả 49 ô, và cuối cùng được dùng làm đại diện cho cả ảnh.

Bước 4: Position embedding.

Position embedding là 50 vector đã học, mỗi vị trí một vector, được cộng vào token để mỗi ô "mang theo" tọa độ của mình.

LayerNorm: chuẩn hóa 768 số của từng token về trung bình 0, độ lệch chuẩn 1. Cùng ý tưởng z-score ở W3.2, nhưng áp dụng bên trong mạng để giữ các con số ổn định qua nhiều lớp.

Bước 5: 12 lớp Transformer (trái tim của mô hình). Mỗi lớp gồm 2 khối:

1.  **Self-attention (tự chú ý):** mỗi token **nhìn tất cả 50 token** và quyết định nên lấy bao nhiêu thông tin từ mỗi token. Ví dụ ô chứa tai mèo sẽ chú ý mạnh vào ô chứa mắt và ria (cùng thuộc về con mèo), chú ý yếu vào ô nền tường. Sau bước này, mỗi ô không chỉ biết "tôi là cái tai" mà còn biết "tôi là tai **của một con mèo**".

**Multi-head (12 đầu):** làm việc trên 12 "góc nhìn" song song, mỗi góc 768 / 12 = 64 số. Đầu này có thể chú ý đến hình dạng, đầu kia chú ý đến màu sắc…

2.  **MLP:** mỗi token tự xử lý riêng thông tin vừa thu được: 768 → 3.072 → 768 số, với hàm kích hoạt quick\_gelu.

    Bước 6: Lấy token CLS. Sau lớp 12, chỉ giữ hàng đầu tiên (last\_hidden\_state\[:, 0, :\]), bỏ 49 token ô. Áp dụng thêm LayerNorm (post\_layernorm), ra \[B, 768\].

    Bước 7: Phép chiếu visual\_projection. Một ma trận 768 × 512, không có bias. Đây chính là W\_i trong mã giả Hình 3. Nhiệm vụ là đưa đặc trưng ảnh (768 chiều, "ngôn ngữ riêng" của ViT) vào không gian chung 512 chiều, nơi văn bản cũng được đưa vào

    Bước 8: Chuẩn hóa L2 để vector có độ dài 1. Bước này do sentence-transformers làm khi code nhóm truyền normalize\_embeddings=True.

    ![Sơ đồ 11](docs/assets/code-walkthrough/media/image11.png)

    4.2 Bộ mã hóa văn bản

### 8 bước, so sánh với bên ảnh

| **Bước** | **Văn bản**                         | **Shape**     | **So với ảnh**                                            |
|----------|-------------------------------------|---------------|-----------------------------------------------------------|
| 1        | input\_ids từ tokenizer             | \[B, L\]      | ảnh dùng pixel \[B, 3, 224, 224\]                         |
| 2        | **Tra bảng** token embedding        | \[B, L, 512\] | ảnh dùng "cắt ô + chiếu"                                  |
| 3        | Cộng position embedding             | \[B, L, 512\] | giống, nhưng **không có CLS** và không có LayerNorm trước |
| 4        | 12 lớp Transformer, **có mask**     | \[B, L, 512\] | mỗi token **chỉ nhìn chính nó và các token đứng trước**, không nhìn token tương lai |
| 5        | LayerNorm cuối (final\_layer\_norm) | \[B, L, 512\] | tương tự post\_layernorm                                  |
| 6        | Lấy token \[E\]                     | \[B, 512\]    | ảnh lấy token **CLS ở đầu**                               |
| 7        | Phép chiếu text\_projection (W\_t)  | \[B, 512\]    | ảnh: W\_i 768 → 512                                       |
| 8        | Chuẩn hóa L2                        | \[B, 512\]    | giống hệt                                                 |

Bước 2: Token embedding, "tra từ điển"

Token embedding là một bảng 49.408 hàng × 512 cột, mỗi hàng ứng với một token trong từ điển. Biến token thành vector chỉ đơn giản là lấy đúng hàng có số thứ tự = id của token.

Bước 4: Masked attention, "chỉ được nhìn về phía trước"

Attention bên văn bản giống hệt bên ảnh (Q, K, V, softmax, chép vở), chỉ thêm một luật:

Causal mask (mặt nạ nhân quả): token ở vị trí i chỉ được chú ý vào các token ở vị trí 0 đến i, tức chính nó và các từ đứng trước. Các từ phía sau bị "che", điểm của chúng bị đặt thành −∞ trước softmax nên trọng số thành 0%.

Bước 6: Vì sao lấy \[E\] ở cuối câu, trong khi ảnh lấy CLS ở đầu?

Đây là hệ quả trực tiếp của mask:

Bên ảnh không có mask: CLS ở vị trí 0 vẫn nhìn được cả 49 ô, nên đặt ở đầu được.

Bên văn bản có mask: token ở đầu (\[S\]) chỉ thấy chính nó, không biết gì về câu. Chỉ token cuối cùng mới thấy toàn bộ câu. Vì vậy người tóm tắt phải đứng ở cuối, và đó là \[E\].

### Các thông số và số tham số

|                  | **Bộ mã hóa ảnh (ViT-B/32)** | **Bộ mã hóa văn bản**         |
|------------------|------------------------------|-------------------------------|
| Token            | 49 ô + CLS = 50              | tối đa 77                     |
| Độ rộng          | **768**                      | **512**                       |
| Số lớp           | 12                           | 12                            |
| Số đầu attention | **12** (× 64)                | **8** (× 64)                  |
| MLP              | 768 → 3.072 → 768            | 512 → 2.048 → 512             |
| Mask             | không                        | **causal**                    |
| Token đại diện   | CLS (đầu)                    | \[E\] (cuối)                  |
| Phép chiếu       | W\_i 768 × 512               | W\_t 512 × 512                |
| Số tham số       | \~88 triệu                   | **\~63 triệu** (khớp bài báo) |

W4.3 Khong gian chung và logit\_scale

Không gian chung (joint embedding space) là một hệ tọa độ 512 chiều mà cả ảnh lẫn câu đều được đặt vào, theo cùng một quy ước: thứ gì có nghĩa giống nhau thì nằm gần nhau, bất kể là ảnh hay chữ.

| **So sánh** | **Ví dụ**                           | **Trong repo**                                       |
|-------------|-------------------------------------|------------------------------------------------------|
| Ảnh ↔ câu   | ảnh này giống "cat" hay "dog"?      | Phân loại zero-shot (evaluate.py, classify của demo) |
| Câu → ảnh   | ảnh nào giống "a fluffy white dog"? | Tìm ảnh bằng chữ (search của demo)                   |
| Ảnh → ảnh   | ảnh nào giống ảnh này?              | Tìm ảnh bằng ảnh (search của demo)                   |

Ý 2: logit\_scale, "núm chỉnh độ tự tin"

Vấn đề: cosine thật rất sát nhau

Giải pháp: nhân với một số lớn trước softmax

Mã giả Hình 3 của bài báo:

logits = np.dot(I\_e, T\_e.T) \* np.exp(t) \# t là tham số "nhiệt độ" được học

Nhân với 100:

29, 26, 18 → so với điểm cao nhất: 0, −3, −11

e^0 = 1 e^−3 = 0,050 e^−11 = 0,000017 → cat 95% dog 5% truck \~0%

Nhiệt độ (temperature) τ: tên gọi lấy từ vật lý. exp(t) = 1/τ. τ nhỏ (hệ số lớn) thì phân phối "lạnh", sắc nhọn, tự tin. τ lớn (hệ số nhỏ) thì phân phối "nóng", dàn đều, lưỡng lự.

Khởi tạo: τ = 0,07, tức hệ số exp(t) = 1/0,07 ≈ 14,3. Trong transformers: logit\_scale\_init\_value = 2,6592 = ln(14,3).

Vì sao code nhóm bỏ logit\_scale mà accuracy vẫn đúng?

Code nhóm: scores = image\_embeddings @ text\_embeddings.T, không nhân hệ số, không softmax. Như bạn vừa thấy trên thanh trượt:

Nhân mọi điểm với cùng một số dương không đổi thứ tự, nên argmax không đổi. Vì vậy top-1 accuracy, macro-F1, confusion matrix đều không đổi.  
  
Code hiện tại nhóm ko có temperate (cân nhắc nếu làm demo)

W4.4 các tham số chia làm 2 loại

-   **Loại A, tham số kiến trúc:** **bị khóa cứng theo trọng số**. Đổi bất kỳ số nào là trọng số không còn khớp, phải huấn luyện lại từ đầu. Nhóm **không chọn** các số này, chỉ cần hiểu.

-   **Loại B, tham số pipeline:** do **nhóm chọn**, nằm trong config hoặc code, đổi được mà không cần huấn luyện.

### Loại A: kiến trúc ViT-B/32 (khóa theo trọng số)

| **Tham số**                  | **Giá trị**                                             | **Ý nghĩa**                          | **Nếu đổi**                                                  |
|------------------------------|---------------------------------------------------------|--------------------------------------|--------------------------------------------------------------|
| image\_size                  | 224                                                     | Kích thước ảnh đầu vào               | Số ô thay đổi, position embedding không khớp                 |
| patch\_size                  | **32**                                                  | Cạnh mỗi ô, chữ "/32" trong tên      | 16 → 196 ô: chi tiết hơn, chậm hơn (đó là mô hình B/16 khác) |
| vision hidden\_size          | 768                                                     | Số chiều mỗi token ảnh (cỡ **B**ase) | Mọi ma trận đổi kích thước                                   |
| vision num\_hidden\_layers   | 12                                                      | Số vòng "họp nhóm + suy nghĩ"        | Sâu hơn thì mạnh hơn nhưng chậm hơn                          |
| vision num\_attention\_heads | 12                                                      | 12 góc nhìn, mỗi góc 64 số           |                                                              |
| vision intermediate\_size    | 3.072                                                   | Độ rộng MLP (gấp 4 lần 768)          |                                                              |
| text hidden\_size            | 512                                                     | Số chiều mỗi token văn bản           |                                                              |
| text num\_hidden\_layers     | 12                                                      |                                      |                                                              |
| text num\_attention\_heads   | 8                                                       | 8 góc nhìn × 64 số                   |                                                              |
| text intermediate\_size      | 2.048                                                   | Độ rộng MLP (gấp 4 lần 512)          |                                                              |
| vocab\_size                  | 49.408                                                  | Số token trong từ điển BPE           |                                                              |
| max\_position\_embeddings    | 77                                                      | Độ dài câu tối đa (token)            | Câu dài hơn bị cắt                                           |
| projection\_dim              | **512**                                                 | Số chiều không gian chung            | Mọi embedding đổi kích thước                                 |
| hidden\_act                  | quick\_gelu                                             | Hàm phi tuyến trong MLP              |                                                              |
| logit\_scale (đã học)        | ≈ 100 sau exp                                           | Nhiệt độ, độ "sắc" của softmax       | **Code nhóm không dùng** (W4.3)                              |
| **Tổng tham số**             | \~88 triệu (ảnh) + \~63 triệu (văn bản) ≈ **151 triệu** |                                      |                                                              |

### Loại B: tham số pipeline (nhóm chọn)

| **Tham số**           | **Giá trị**                  | **Ở đâu**                              | **Vai trò**                              | **Nếu đổi**                                                               |
|-----------------------|------------------------------|----------------------------------------|------------------------------------------|---------------------------------------------------------------------------|
| model.id, revision    | clip-ViT-B-32 @ 327ab67      | configs/eval/\*.yaml                   | Chọn mô hình **và khóa phiên bản**       | Đổi model thì kết quả đổi; đổi revision thì không tái lập được kết quả cũ |
| batch\_size           | 64                           | tham số --batch-size của clip-eval     | Số ảnh mỗi lô                            | **Chỉ ảnh hưởng tốc độ và bộ nhớ, không ảnh hưởng kết quả**               |
| normalize\_embeddings | True                         | model.py                               | Bật chuẩn hóa L2                         | Tắt thì điểm không còn là cosine, có thể sai dự đoán (W4.1 bước 8)        |
| validation\_fraction  | 0,1                          | config                                 | Tỉ lệ cắt validation từ train            | Lớn hơn thì chọn prompt đáng tin hơn                                      |
| seed                  | 42                           | config                                 | Cố định cách chia validation             | Đổi seed thì tập validation khác, có thể chọn prompt khác                 |
| templates             | 18 câu (CIFAR) / 1 câu (Pet) | configs/prompts/, configs/experiments/ | Bộ prompt, **biến chính của nghiên cứu** | Đổi accuracy, đây chính là thí nghiệm của nhóm                            |
| aggregation           | trung bình vector            | prompts.py                             | Cách gộp nhiều prompt                    |                                                                           |
| device                | cuda / mps / cpu             | tự chọn trong model.py                 | Thiết bị chạy                            | Chỉ ảnh hưởng tốc độ (có thể lệch rất nhỏ ở chữ số thập phân)             |

**Câu chốt khi vấn đáp:** *"Nhóm không thay đổi kiến trúc hay trọng số. Thứ nhóm điều chỉnh là pipeline xung quanh mô hình, chủ yếu là bộ prompt, và việc chọn prompt được làm trên validation để tránh rò rỉ dữ liệu."*
