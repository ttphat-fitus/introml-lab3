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
    │   │   ├── gallery.py         tạo kho ảnh Pet để demo tìm kiếm
    │   │   ├── features.py        R13: chạy CLIP một lần, lưu vector ảnh ra .npy (cache)
    │   │   ├── predictions.py     ghi/đọc dự đoán TỪNG ảnh (.predictions.jsonl)
    │   │   ├── statistics.py      R19: bootstrap, McNemar, Holm trên kết quả đã lưu
    │   │   ├── results_report.py  R24: sinh bảng kết quả few-shot vào báo cáo
    │   │   ├── error_analysis.py  R23: phân tích lỗi theo lớp trên CUB-200
    │   │   ├── openai_reproduction.py  R05: chạy lại bằng code gốc openai/CLIP
    │   │   └── fewshot/           ← PHẦN CẢI TIẾN CỦA NHÓM (mục 5)
    │   │       ├── contracts.py   kiểu dữ liệu FeatureBundle/FeaturePartition + mã băm
    │   │       ├── cache.py       gói train_pool + validation + vector prompt (không có test)
    │   │       ├── prompts.py     dựng W_text từ prompt khởi đầu
    │   │       ├── sampling.py    bốc k ảnh mỗi lớp theo seed
    │   │       ├── classifiers.py linear probe, SGD text/random-init, logit mix
    │   │       ├── selection.py   chọn siêu tham số trên validation → freeze.json
    │   │       ├── runner.py      chạy test một lần theo freeze (clip-eval fewshot)
    │   │       └── artifacts.py   ghi kết quả, kiểm tra freeze
    │   └── app.py                 giao diện demo Gradio
    │
    ├── ⚙️ PHÒNG ĐIỀU KHIỂN – cấu hình, không có logic
    │   └── configs/
    │       ├── eval/              mỗi dataset 1 file: tên lớp, model, seed, tỉ lệ validation
    │       ├── prompts/           bộ prompt gốc của OpenAI (baseline)
    │       ├── experiments/       các bộ prompt nhóm tự đề xuất + lưới chạy few-shot (fewshot.yaml)
    │       └── fewshot/           giao thức few-shot (protocol-v1.yaml) + 2 file ablation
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

Entry point là chỗ chương trình bắt đầu chạy khi bạn gõ lệnh. Repo có các entry point sau (4 dòng cuối thuộc phần few-shot, xem mục 5).

| Cửa                                 | Lệnh gõ                  | Chạy vào hàm nào        | Làm gì                           |
|-------------------------------------|--------------------------|-------------------------|----------------------------------|
| Đánh giá (cửa chính của nghiên cứu) | `clip-eval baseline ...` | `cli.py` → `main()`     | Chạy zero-shot, tính metric      |
| Tạo kho ảnh                         | `clip-gallery ...`       | `gallery.py` → `main()` | Chuẩn bị ảnh Pet cho demo        |
| Demo                                | `python app.py`          | `app.py` → `main()`     | Mở giao diện web                 |
| Lối tắt: Colab                      | chạy từng cell           | `colab_setup.ipynb`     | Cài đặt rồi gọi lại cửa đánh giá |
| Cache đặc trưng (R13)               | `python -m clip_lab.features --config ...` | `features.py` → `main()` | Chạy CLIP một lần, lưu vector ảnh |
| Few-shot (R18/R20)                  | `clip-eval fewshot`      | `cli.py` → `fewshot/runner.py` → `run_fewshot()` | Chọn trên validation, chạy test |
| Thống kê (R19)                      | `clip-eval stats fewshot` | `cli.py` → `statistics.py` → `fewshot_statistics()` | CI, McNemar, Holm |
| Bảng báo cáo (R24)                  | `python -m clip_lab.results_report --update-report ...` | `results_report.py` | Ghi bảng vào final-report.md |

-   Nơi bắt đầu có thể được nhận ra ở `pyproject.toml` (mục `[project.scripts]`).

## 3. Các hàm quan trọng: đi theo dữ liệu

### 3.1. Phân tích các hàm khi gõ `clip-eval baseline`

**Một số khái niệm cần biết trước:**

-   **Embedding (vector nhúng):** là một dãy số đại diện cho ý nghĩa của ảnh hoặc của chữ. Với ViT-B/32 là 512 con số. Ví dụ: 1 ảnh con chó và câu “a photo of a dog” cho ra 2 vector gần nhau.
-   **Batch:** xử lý nhiều ảnh một lượt. Ở đây `batch_size = 64`.
-   **DataLoader:** công cụ của PyTorch, gom ảnh thành từng lô 64 ảnh rồi đưa vào mô hình.
-   **Stratified split (chia phân tầng):** khi cắt 10% làm validation, cắt đều từng lớp.
-   **Shape** `[N, 512]`**:** ma trận N hàng, 512 cột. Mỗi hàng là embedding của một ảnh.

![Sơ đồ 1](assets/code-walkthrough/media/image1.png)

![Sơ đồ 2](assets/code-walkthrough/media/image2.png)

![Sơ đồ 3](assets/code-walkthrough/media/image3.png)

Phần 3: một số file phụ trợ

Retrieval (truy xuất / tìm kiếm): cho một câu hỏi, tìm trong kho những mục giống nhất. Phân loại hỏi "ảnh này thuộc lớp nào?". Truy xuất thì hỏi ngược lại: "trong kho, ảnh nào giống câu 'a fluffy white dog' nhất?". Với CLIP, hai việc này dùng cùng một phép toán. Đây cũng là một năng lực được nêu trong bài báo.

Index (chỉ mục): embedding của toàn bộ kho ảnh được tính trước một lần rồi lưu lại.

Manifest: file "danh sách kèm lý lịch". Nó ghi hàng thứ i trong file embedding ứng với ảnh nào, nhãn gì, tạo bằng model revision nào. File .npy chỉ chứa các con số, manifest cho biết các con số đó là của ai.

Top-k và argsort: np.argsort(scores) trả về thứ tự vị trí khi sắp xếp điểm tăng dần, \[::-1\] đảo lại thành giảm dần, \[:k\] lấy k vị trí đầu.

Quy trình chạy của demo

![Sơ đồ 4](assets/code-walkthrough/media/image4.png)

**W3 – Dữ liệu và tiền xử lý**

1.  **Nạp dữ liệu: load\_benchmark(): từ file trên đía đến các lô ảnh**

Định nghĩa: trong PyTorch, Dataset là một đối tượng có 2 khả năng: cho biết có bao nhiêu mẫu (len(ds)) và lấy mẫu thứ i (ds\[i\]).

Định nghĩa: DataLoader lấy lần lượt các mẫu từ Dataset, gom thành từng lô (batch), rồi đưa ra từng lô một.

![Sơ đồ 5](assets/code-walkthrough/media/image5.png)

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

![Sơ đồ 6](assets/code-walkthrough/media/image6.png)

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

    ![Sơ đồ 7](assets/code-walkthrough/media/image7.png)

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

    ![Sơ đồ 8](assets/code-walkthrough/media/image8.png)

4.  Nối lại thành 1 bức tranh hoàn chỉnh (W3.1 -&gt; W3.3)

    ![Sơ đồ 9](assets/code-walkthrough/media/image9.png)

    **W4.Kiến trúc ViT-B/32**

    **4.1 mã hóa ảnh**

    ![Sơ đồ 10](assets/code-walkthrough/media/image10.png)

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

    ![Sơ đồ 11](assets/code-walkthrough/media/image11.png)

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

## 5. Phần few-shot: cải tiến của nhóm (R13–R21)

Mục 3–4 giải thích cách CLIP biến ảnh và chữ thành vector. Mục này giải thích phần **nhóm tự làm thêm**: dùng **vài ảnh có nhãn** để phân loại tốt hơn zero-shot, mà vẫn **không sửa trọng số CLIP**.

### 5.0. Bài toán và các khái niệm cần biết trước

**Bài toán.** Bài báo CLIP (mục 3.1.5, Hình 6) chỉ ra một nghịch lý: khi mỗi lớp chỉ có 1–2 ảnh có nhãn, việc học một bộ phân loại trên đặc trưng CLIP lại cho kết quả **tệ hơn zero-shot**, tức tệ hơn cả khi không dùng ảnh nào. Trung bình phải có khoảng 4 ảnh mỗi lớp thì mới bằng zero-shot. Nhóm thử hai cách để không lãng phí "kiến thức sẵn có" trong câu prompt:

1. **Text-init:** khởi tạo bộ phân loại bằng chính vector văn bản của prompt, rồi mới học tiếp.
2. **Logit mix:** cộng điểm zero-shot với điểm của bộ phân loại học được, theo một tỉ lệ chọn trên validation.

**Khái niệm:**

- **k-shot (few-shot):** mỗi lớp chỉ có **k ảnh có nhãn** để học. Ví dụ Oxford Pet có 37 lớp, với k = 2 thì cả tập huấn luyện chỉ có 37 × 2 = **74 ảnh**. Nhóm thử k ∈ {1, 2, 4, 8, 16}. Trường hợp k = 0 chính là zero-shot.
- **Support set (tập hỗ trợ):** chính k × C ảnh được bốc ra để học (C là số lớp).
- **Đặc trưng đóng băng (frozen features):** CLIP chỉ chạy để lấy vector 512 số cho mỗi ảnh. Trọng số CLIP **không bao giờ bị sửa**. Mọi thứ nhóm học là một lớp tuyến tính nhỏ đặt phía sau.
- **Bộ phân loại tuyến tính (linear head):** một ma trận **W** kích thước [C, 512] và vector **b** [C]. Điểm của ảnh x cho lớp c là `x · W[c] + b[c]`, lớp nào điểm cao nhất thì đoán lớp đó. Với Pet: W có 37 × 512 = 18.944 số, b có 37 số.
- **Logit:** điểm thô của mỗi lớp *trước* softmax. Logit có thể âm hoặc lớn hơn 1, chưa phải xác suất.
- **Tham số và siêu tham số:** *tham số* là những số được học tự động (W, b). *Siêu tham số* là những núm người chọn trước khi học (learning rate, λ, C, α, β). Nhóm chọn siêu tham số **trên validation**, không bao giờ chọn trên test.
- **Seed (hạt giống ngẫu nhiên):** con số khởi đầu cho bộ sinh ngẫu nhiên. Cùng seed thì bốc ra cùng một bộ ảnh. Seed khác thì bốc ra bộ khác. Nhóm chạy 5 seed (0–4) để biết kết quả có phụ thuộc vào "may rủi khi bốc ảnh" hay không.

> **Ý quan trọng nhất của cả phần này:** zero-shot **cũng là một bộ phân loại tuyến tính**, với W = ma trận vector văn bản [C, 512] và b = 0.
> Điểm zero-shot = `x · W_text[c]` = cosine giữa ảnh và prompt của lớp c (vì cả hai đã chuẩn hóa L2, xem W4.1 bước 8).
> Vì zero-shot và linear probe có **cùng hình dạng** nên mới có thể dùng cái này khởi tạo cái kia (text-init) hoặc cộng điểm hai cái lại với nhau (logit mix).

### 5.1. Bức tranh tổng thể: dữ liệu chảy qua các file

    ảnh train / validation / test
            │  (1) features.py: chạy CLIP MỘT LẦN, lưu .npy
            ▼
    data/cache/features/<dataset>/<revision>/*_features.npy   [N, 512]
            │
            │  (2) fewshot/cache.py + fewshot/prompts.py
            ▼
    FeatureBundle = train_pool + validation + W_text      ← KHÔNG có test
            │
            │  (3) fewshot/selection.py: run_validation()
            │      với mỗi k: bốc ảnh (sampling.py) → học mọi cấu hình
            │      (classifiers.py) → chấm trên validation → chọn tốt nhất
            ▼
    outputs/metrics/fewshot/<dataset>/selection/freeze.json   ← "niêm phong" lựa chọn
            │
            │  (4) fewshot/runner.py: run_fewshot()
            │      mở test LẦN ĐẦU → học lại đúng như freeze → chấm test MỘT lần
            ▼
    <dataset>/test/*.json + *.predictions.jsonl  →  fewshot-test.csv
            │
            │  (5) statistics.py (clip-eval stats fewshot)
            ▼
    fewshot-stats-*.csv (khoảng tin cậy, McNemar, Holm)  →  results_report.py → bảng trong báo cáo

| Bước | Lệnh gõ | File chính | Task |
|---|---|---|---|
| 1. Cache đặc trưng | `python -m clip_lab.features --config configs/eval/<ds>.yaml` | `features.py` | R13 |
| 2–4. Chọn trên validation rồi chạy test | `clip-eval fewshot` (thêm `--dry-run` để xem lưới mà không chạy) | `fewshot/runner.py`, `fewshot/selection.py` | R14–R18, R20 |
| 5. Thống kê | `clip-eval stats fewshot` | `statistics.py`, `metrics.py` | R19 |
| 6. Bảng báo cáo | `python -m clip_lab.results_report --update-report reports/final-report.md` | `results_report.py` | R24 |

Cấu hình nằm ở hai file:

- `configs/fewshot/protocol-v1.yaml`: **giao thức**, gồm k, seed, lưới siêu tham số, độ đo chính và prompt khởi đầu.
- `configs/experiments/fewshot.yaml`: **lưới chạy test**, gồm dataset, phương pháp và thư mục output.

Hai file phải khớp nhau. Nếu lệch, `load_experiment()` báo lỗi và dừng.

### 5.2. Bước 1: cache đặc trưng ảnh (`features.py`, R13)

**Vì sao cần cache?** CLIP đóng băng, nên vector của một ảnh **không bao giờ đổi**. Trong khi đó, khâu chọn siêu tham số phải học **hàng trăm** bộ phân loại cho mỗi dataset (xem 5.6). Chạy lại ViT-B/32 cho từng lần học như vậy là lãng phí. Vì vậy `get_features()` chỉ chạy CLIP **một lần cho mỗi split**, rồi lưu thành:

    data/cache/features/cifar10/327ab67.../
        train_pool_features.npy   [45000, 512] float32   (~92 MB)
        train_pool_targets.npy    [45000]       nhãn
        train_pool_item_ids.npy   [45000]       tên/ID từng ảnh
        train_pool_manifest.json  "lý lịch": model, tiền xử lý, mã băm từng file

**Khái niệm: mã băm nội dung (content hash, SHA-256).** Đây là một "vân tay" 64 ký tự tính từ nội dung. Chỉ cần đổi một byte là vân tay đổi hoàn toàn. Code dùng `content_hash()` (cho dict) và `array_hash()` (cho mảng numpy) để phát hiện cache cũ hoặc bị sửa.

Lần sau gọi lại, code **không tin cache một cách mù quáng** mà kiểm tra:

- Mã băm từng file `.npy` có khớp manifest không.
- `item_ids` có đúng thứ tự split hiện tại không. Nếu không, hàng i của features có thể không còn là ảnh i.
- Model revision và cấu hình tiền xử lý có khớp không. Thư mục được đặt tên theo revision nên đổi model thì không dùng nhầm cache cũ.
- Mọi hàng có độ dài 1 không (đã chuẩn hóa L2).

Khi ghi cache, code ghi vào thư mục tạm trước, rồi mới chuyển sang chỗ thật, và ghi **manifest sau cùng**. Nếu máy tắt giữa chừng thì không có manifest, nên lần sau code biết cache này hỏng.

### 5.3. Bước 2: gói dữ liệu cho khâu chọn (`fewshot/cache.py`, `fewshot/contracts.py`)

`prepare_feature_bundle()` gom 3 thứ thành một `FeatureBundle`:

| Thành phần | Là gì | Ví dụ Pet |
|---|---|---|
| `train_pool` | train chính thức trừ phần validation: **chỗ duy nhất được bốc ảnh k-shot** | 3.312 ảnh |
| `validation` | 10% train, chia phân tầng với seed 42: **chỗ duy nhất dùng để chọn siêu tham số** | 368 ảnh |
| `text` (`TextClassifier`) | W_text [C, 512] dựng từ prompt khởi đầu (`fewshot/prompts.py`) | 37 × 512 |

**Test không có trong bundle.** Hàm chọn siêu tham số chỉ nhận bundle, nên về cấu trúc, nó **không thể** nhìn thấy test. Đây là cách code chống rò rỉ dữ liệu (data leakage), không chỉ dựa vào lời hứa "nhóm không nhìn test".

Prompt khởi đầu lấy đúng prompt đã chọn trên validation ở phần zero-shot:

- CIFAR-10: 18 prompt gốc của OpenAI (`paper_release_cifar10`).
- Pet: `task_aware_ensemble`.
- CUB: `field_guide`.

Các prompt này được ghi cứng trong `protocol-v1.yaml`, mục `starting_prompts`.

`FeaturePartition.validate()` kiểm tra: không trùng ID, mọi lớp đều có mặt, nhãn nằm trong khoảng hợp lệ, vector có độ dài 1.

### 5.4. Bước 3: bốc k ảnh mỗi lớp (`fewshot/sampling.py`, R14)

```python
for label, name in enumerate(class_names):
    rows = sorted(np.flatnonzero(partition.targets == label).tolist(), key=partition.sample_ids.__getitem__)
    rng = np.random.default_rng(np.random.SeedSequence([seed, label]))
    selected.extend(np.asarray(rows)[rng.permutation(len(rows))[:k]].tolist())
```

Đọc từng dòng:

1. Lấy mọi ảnh của lớp `label` trong `train_pool`, rồi **sắp theo ID**. Như vậy thứ tự không phụ thuộc vào cách file được đọc từ đĩa.
2. Tạo bộ sinh ngẫu nhiên từ cặp **(seed, label)**. Mỗi lớp có một dòng ngẫu nhiên riêng.
3. Xáo trộn toàn bộ danh sách (`permutation`) rồi lấy **k ảnh đầu**.

**Tính chất "lồng nhau" (nested).** Phép xáo trộn **không phụ thuộc k**, nên bộ ảnh của k = 2 luôn **chứa** bộ ảnh của k = 1. Ví dụ lớp "cat", seed 0, xáo ra thứ tự [812, 37, 4410, …]:

- k = 1 lấy [812].
- k = 2 lấy [812, 37].
- k = 4 lấy [812, 37, 4410, …].

Nhờ vậy, khi so k = 1 với k = 2, chênh lệch đến từ **ảnh thêm vào**, không phải do "bốc lại một bộ khác may hơn".

**Cùng một bộ ảnh cho mọi phương pháp.** Với mỗi (k, seed), linear probe, text-init, random-init và logit mix đều học trên **đúng cùng k × C ảnh**. Đây là **so sánh cặp (paired)**: khác biệt giữa các phương pháp không thể do may rủi khi bốc ảnh.

`training_arrays()` kiểm tra lại: đúng k ảnh mỗi lớp, không trùng, rồi trả về `x` [k·C, 512] và `y` [k·C] ở dạng float64.

### 5.5. Bước 4: năm "arm" để so sánh (`fewshot/classifiers.py`, R15–R17)

**Khái niệm: arm.** Một arm là một nhánh thí nghiệm, tức một cách phân loại được đánh giá riêng. Mọi arm đều ra cùng một dạng `LinearHead(weights [C, 512], bias [C])` và tính điểm bằng `scores = features @ weights.T + bias`. Riêng logit mix là tổ hợp điểm của hai arm khác.

| Arm | Hàm | Học gì | Vai trò |
|---|---|---|---|
| `zero_shot` | (không học) | W = W_text, b = 0 | điểm xuất phát, k = 0 |
| `linear_probe` | `fit_linear_probe` | W, b từ k ảnh, học đến hội tụ | **baseline** theo bài báo |
| `text_init_sgd` | `fit_sgd(initialization="text")` | bắt đầu từ W_text, 200 bước SGD | **cải tiến 1** |
| `random_init_sgd` | `fit_sgd(initialization="random")` | bắt đầu ngẫu nhiên, 200 bước SGD | **đối chứng** của cải tiến 1 |
| `logit_mix` | `mix_logits` | trộn zero-shot với linear probe | **cải tiến 2** |

#### (a) Linear probe: baseline

```python
estimator = LogisticRegression(C=c, solver="lbfgs", fit_intercept=True, tol=tolerance, max_iter=max_iterations)
```

- **Logistic regression (hồi quy logistic nhiều lớp):** một bộ phân loại tuyến tính, học W, b sao cho softmax của `x·Wᵀ + b` gán xác suất cao cho nhãn đúng. Đây chính là "linear probe" mà bài báo dùng (Phụ lục A.3).
- **L-BFGS:** một thuật toán tối ưu "thông minh" hơn gradient descent thường. Nó ước lượng độ cong của hàm mất mát để đi những bước lớn mà vẫn đúng hướng, nên hội tụ nhanh với bài toán lồi.
- **C (nghịch đảo của độ chính quy):** C nhỏ thì phạt trọng số lớn mạnh, mô hình "dè dặt". C lớn thì gần như không phạt và mô hình bám sát dữ liệu. Lưới thử: C ∈ {0,001; 0,01; …; 1000}.
- Code yêu cầu **hội tụ thật sự** (tol = 1e-6, tối đa 5000 vòng). Nếu sklearn cảnh báo chưa hội tụ thì cấu hình đó bị loại (`FitError`), không được chọn.

#### (b) SGD với text-init và random-init: cải tiến 1 và đối chứng

```python
if initialization == "text":
    initial = text.weights.astype(np.float64).copy()          # W bắt đầu = vector prompt
else:
    rng = np.random.default_rng(sample.seed)
    initial = rng.normal(size=text.weights.shape)
    initial /= np.linalg.norm(initial, axis=1, keepdims=True)  # cùng độ dài 1 như W_text
...
def objective():
    return cross_entropy(x @ weights.T + bias, y) + regularization / 2 * weights.square().sum()
for step in range(steps):            # steps = 200
    loss = objective(); loss.backward(); optimizer.step()
```

- **SGD (gradient descent):** mỗi bước, tính độ dốc (gradient) của hàm mất mát rồi đi ngược chiều một đoạn bằng **learning rate (lr)**. Ở đây mỗi bước dùng **toàn bộ** k·C ảnh (full batch), không có momentum.
- **Cross-entropy:** hàm mất mát = −log(xác suất mô hình gán cho nhãn đúng). Đoán đúng và tự tin thì loss gần 0. Đoán đều cho mọi lớp thì loss = ln(C).
- **λ (regularization):** cộng thêm λ/2 · ‖W‖² vào loss để phạt trọng số lớn. Chú ý: λ kéo W **về 0**, chứ **không** kéo về W_text.
- **Ngân sách cố định 200 bước**, không dừng sớm. Hai arm dùng **cùng** lr, λ, số bước, nên khác biệt chỉ còn ở **điểm xuất phát**. Đó chính là thứ giả thuyết H1 muốn đo.
- Vector khởi tạo ngẫu nhiên cũng được chuẩn hóa về độ dài 1, để không arm nào được lợi vì có trọng số "to" hơn ngay từ đầu.
- Chạy trên **CPU, float64** để mọi máy ra cùng kết quả (tái lập được).

**Ở bước 0, text-init chính là zero-shot.** Trong `selection.py`, code còn chấm riêng một lần "`text_init_zero_update`" để kiểm chứng điều này.

**Nhận xét quan trọng, nối với W4.3 (logit_scale):** cosine giữa ảnh và các prompt rất sát nhau (thường chỉ quanh 0,2–0,3), mà code **không nhân logit_scale**. Vì vậy ở bước 0, softmax gần như **chia đều** cho mọi lớp. Loss trong file kết quả thật cho thấy đúng như vậy:

| Dataset, k | lr chọn | loss bước 0 | ln(C) (đoán đều) | loss bước 200 |
|---|---|---|---|---|
| Pet, k = 1 | 0,1 | 3,677 | 3,611 | 3,537 |
| Pet, k = 2 | 1,0 | 3,497 | 3,611 | 2,612 |
| CIFAR-10, k = 1 | 0,1 | 2,246 | 2,303 | 1,852 |

Nghĩa là text-init **xếp hạng đúng như zero-shot nhưng "không tự tin"**. Để giảm loss, SGD phải kéo W đi khá xa. Với lr lớn (1,0), W đi xa đến mức thứ hạng ban đầu bị phá. Đây là một lý do khiến text-init SGD vẫn **thấp hơn zero-shot** ở CIFAR-10 và Pet (xem báo cáo mục 7.3).

#### (c) Logit mix: cải tiến 2

```python
result = (1 - alpha) * beta * zero_shot_cosines + alpha * linear_probe_logits
```

- **α (alpha), trọng số cho phần học được.** α = 0 là zero-shot thuần, α = 1 là linear probe thuần. Lưới thử: {0; 0,25; 0,5; 0,75; 1}.
- **β (beta), hệ số phóng to cosine.** Cosine chỉ quanh 0,2–0,3, trong khi logit của linear probe thường lớn hơn nhiều lần. Không có β thì phần zero-shot gần như không đóng góp gì. **β đóng đúng vai trò của logit_scale ở W4.3.** Lưới thử: {1; 10; 100}. Trên thực tế validation hay chọn β = 100, khớp với logit_scale ≈ 100 của CLIP.
- **Logit mix dùng linear probe (L-BFGS), không dùng text-init.** Đây là hai cải tiến **độc lập**.

**Ví dụ số (minh họa).** Ảnh một con mèo, α = 0,5, β = 100:

| Lớp | cosine zero-shot | 50 × cosine | logit probe (k = 1, học lệch) | 0,5 × logit | **tổng** |
|---|---|---|---|---|---|
| cat | 0,30 | 15,0 | 0,2 | 0,1 | **15,1** |
| dog | 0,27 | 13,5 | 1,0 | 0,5 | 14,0 |

Nếu chỉ dùng probe thì sẽ đoán sai "dog". Nhờ phần zero-shot mà kết quả vẫn đúng "cat". Khi k lớn, probe đáng tin hơn, và validation sẽ tự chọn α lớn hơn.

### 5.6. Bước 5: chọn siêu tham số trên validation (`fewshot/selection.py`, `run_validation`)

Với **mỗi dataset, mỗi k**, hàm làm theo thứ tự:

1. Bốc 5 bộ ảnh (seed 0–4) bằng `sample_k_shot`.
2. **Linear probe:** thử 7 giá trị C × 5 seed = 35 lần học. Chọn C cho điểm trung bình 5 seed cao nhất.
3. **SGD:** thử 3 lr × 4 λ = 12 cấu hình, × 5 seed × 2 arm = 120 lần học. Chọn **một cặp (lr, λ) chung** cho cả text-init và random-init.
4. **Logit mix:** thử 5 α × 3 β = 15 cấu hình × 5 seed, dùng đúng các probe đã chọn ở bước 2.
5. `choose_candidate()`: điểm của một cấu hình = **trung bình độ đo chính qua 5 seed** (và qua 2 arm với SGD). Nếu hòa thì so macro-F1, nếu vẫn hòa thì lấy cấu hình đứng trước trong lưới.

**Độ đo chính:** CIFAR-10 và CUB dùng top-1 accuracy. Pet dùng **mean per-class accuracy**, giống bài báo (xem R06).

**Điểm cần hiểu kỹ: chọn lr chung bằng trung bình của hai arm.** Cách này đảm bảo so sánh text-init với random-init là công bằng (cùng siêu tham số). Đổi lại, siêu tham số bị kéo về phía hợp với random-init. Số thật trên validation của Pet, k = 1:

| lr | λ | text-init | random-init | trung bình |
|---|---|---|---|---|
| 0,01 | 0 | **85,66%** | 2,81% | 44,23% |
| 0,1 | 0,01 | 73,35% | 22,52% | **47,93%** ← được chọn |
| 1,0 | 0 | 50,04% | 40,28% | 45,16% |

Với lr nhỏ (0,01), text-init gần như đứng yên ở zero-shot nên rất tốt. Nhưng random-init không học được gì: 2,81% ≈ đoán bừa 1/37. Trung bình hai arm vì vậy chọn lr lớn hơn. Từ k = 2, lr = 1,0 được chọn, và text-init trên Pet tụt xuống khoảng 58%. Đây là **hệ quả của quy tắc chọn**, không phải "thêm dữ liệu làm mô hình tệ đi".

**Niêm phong: `freeze.json`.** Kết quả chọn được ghi vào file này, gồm:

- Toàn bộ giao thức.
- Danh sách ảnh đã bốc cho từng (k, seed).
- Siêu tham số chọn cho từng k.
- Mã băm SHA-256 của chính file.

Ví dụ CIFAR-10:

| k | C (probe) | lr, λ (SGD) | α, β (mix) |
|---|---|---|---|
| 1 | 1 | 0,1; 0 | 0,5; 10 |
| 4 | 1000 | 1,0; 0,001 | 0,25; 100 |
| 16 | 10 | 1,0; 0 | 0,75; 100 |

### 5.7. Bước 6: chạy test một lần (`fewshot/runner.py`, R18/R20)

Đơn vị công việc là một **`Cell(dataset, method, k, seed)`**.

Một bẫy dễ nhầm: cột `method` trong CSV là tên **lệnh** (`baseline` / `init` / `mix` / `zero_shot`), còn cột `arm` mới là **cách phân loại thật**. `method = init` sinh ra **hai** dòng, `arm = text_init_sgd` và `arm = random_init_sgd`. Khi vẽ hình hoặc làm bảng phải nhóm theo **`arm`**. Nếu nhóm theo `method`, hai arm sẽ bị trộn lẫn.

`run_fewshot()` làm theo thứ tự:

1. Nạp bundle (không có test). Nếu đã có `freeze.json` thì đọc lại, chưa có thì chạy `run_validation()`.
2. `validate_frozen()`: kiểm tra mã băm của freeze. Kiểm tra giao thức và dữ liệu không đổi. **Bốc lại** ảnh và so với danh sách trong freeze. **Chỉ khi qua bước này mới mở test.**
3. `check_test_partition()`: test phải cùng model và tiền xử lý, và **không có ID nào trùng** với train_pool hay validation.
4. `_fit_and_score()`: học lại đúng bộ phân loại theo siêu tham số đã niêm phong, trên đúng bộ ảnh đã bốc, rồi chấm test.
5. Ghi mỗi dòng thành một file `.json` (độ đo, cấu hình, mã băm freeze, môi trường) và một file `.predictions.jsonl` (dự đoán **từng ảnh**, cần cho McNemar). Sau đó dựng lại `fewshot-test.csv`.

Vài cơ chế bảo vệ khác:

- Ô nào đã có kết quả thì bỏ qua, trừ khi thêm `--force`.
- Nếu trong thư mục có kết quả sinh từ một freeze **khác**, code từ chối chạy. Nhờ vậy không thể trộn kết quả của hai lần chọn.

Tổng số dòng: 3 dataset × (1 zero-shot + 5 k × 5 seed × 4 arm) = 3 × 101 = **303 dòng**.

### 5.8. Bước 7: thống kê (`statistics.py`, `metrics.py`, R19)

Kết quả có hai nguồn dao động khác nhau, nên code đo cả hai:

| Loại khoảng tin cậy | Đo cái gì | Cách tính |
|---|---|---|
| **Seed CI** | Bốc **bộ ảnh huấn luyện** khác thì kết quả dao động bao nhiêu | khoảng Student-t của trung bình 5 seed (`seed_mean_ci`) |
| **Bootstrap CI** | Giữ nguyên mô hình, nếu **tập test** được lấy mẫu khác thì sao | lấy mẫu lại ảnh test có hoàn lại 10.000 lần, lấy phân vị 2,5% và 97,5% (`bootstrap_ci`) |

**McNemar (`mcnemar_test`).** Kiểm định này so hai arm **trên cùng từng ảnh test**, và chỉ quan tâm những ảnh mà hai bên **bất đồng**. Ví dụ:

- 120 ảnh: A đúng, B sai.
- 80 ảnh: A sai, B đúng.

Nếu A và B ngang tài thì 200 ảnh bất đồng này phải chia khoảng 50/50, giống tung đồng xu. Code dùng kiểm định nhị thức chính xác (`binomtest(120, 200, 0.5)`) để xem lệch 120/80 có thể do may rủi hay không. McNemar luôn dùng đúng/sai top-1 của từng ảnh, kể cả với Pet.

**Holm-Bonferroni (`holm_bonferroni`).** Làm nhiều kiểm định cùng lúc thì dễ "may mắn" có kết quả có ý nghĩa. Holm sắp các p-value tăng dần, rồi nhân p nhỏ nhất với m, p thứ hai với m − 1, và cứ thế. Cách này làm ngưỡng chặt hơn. Code áp Holm trong từng dataset.

Các cặp so sánh được khai báo ở `FEWSHOT_COMPARISONS`. Cặp quan trọng nhất là `random_init_sgd` với `text_init_sgd`, vì nó cô lập đúng tác động của điểm khởi đầu.

### 5.9. Ablation (R21): tách đóng góp từng thành phần

**Ablation:** bỏ hoặc thay **một** thành phần, giữ nguyên phần còn lại, để xem thành phần đó đóng góp bao nhiêu.

| Thành phần bị bỏ | Làm thế nào | Có cần chạy lại không |
|---|---|---|
| Khởi tạo bằng văn bản | so text-init với random-init | không, dùng arm có sẵn |
| Phần zero-shot trong mix | so mix với linear probe (α = 1) | không |
| Phần học được trong mix | so mix với zero-shot (α = 0) | không |
| Việc chọn α trên validation | `configs/fewshot/ablation-fixed-alpha.yaml`: α cố định 0,5, β vẫn chọn | có |
| Prompt khởi đầu đã chọn | `configs/fewshot/ablation-single-prompt.yaml`: chỉ dùng "a photo of a {}." rồi chọn lại siêu tham số | có |

Hai file ablation giống hệt `protocol-v1.yaml`, chỉ khác đúng một dòng cấu hình.

### 5.10. Tham số pipeline của phần few-shot (bổ sung cho bảng Loại B)

| Tham số | Giá trị | Ở đâu | Vai trò | Nếu đổi |
|---|---|---|---|---|
| k_values | 1, 2, 4, 8, 16 | protocol-v1.yaml | số ảnh mỗi lớp | trục ngang của đường cong accuracy theo k |
| seeds | 0–4 | protocol-v1.yaml | 5 lần bốc ảnh khác nhau | ít seed thì khoảng tin cậy rộng, khó kết luận |
| c_values | 0,001 → 1000 | protocol-v1.yaml | độ chính quy của linear probe | |
| learning_rates, lambdas | {0,01; 0,1; 1}, {0; 0,001; 0,01; 0,1} | protocol-v1.yaml | lưới cho SGD | lr lớn thì W đi xa khỏi W_text |
| steps | 200 | protocol-v1.yaml | ngân sách SGD cố định | nhiều bước hơn thì lợi thế của text-init có thể biến mất (hàm lồi, cùng điểm hội tụ) |
| alpha_values, beta_values | {0 … 1}, {1; 10; 100} | protocol-v1.yaml | lưới cho logit mix | |
| primary_metrics | top-1 / MPCA (Pet) | protocol-v1.yaml | độ đo dùng để chọn | đổi độ đo thì có thể chọn cấu hình khác |
| initialization_aggregation | trung bình 2 arm | protocol-v1.yaml | quy tắc chọn lr chung | chọn riêng thì text-init có lẽ sẽ chọn lr nhỏ, ở gần zero-shot |

### 5.11. Câu hỏi vấn đáp thường gặp

**Vì sao không fine-tune cả CLIP cho nhanh?**
Với 1–16 ảnh mỗi lớp mà sửa 151 triệu tham số thì gần như chắc chắn bị overfit. Chạy cũng tốn GPU. Học một lớp tuyến tính trên đặc trưng đóng băng là đúng cách bài báo đánh giá few-shot.

**Làm sao chứng minh không rò rỉ test?**
Có ba lớp bảo vệ:

1. Hàm chọn chỉ nhận `FeatureBundle`, mà bundle không chứa test.
2. Test chỉ được mở sau khi `validate_frozen()` qua.
3. `check_test_partition()` cấm trùng ID giữa test với train hoặc validation.

**Vì sao text-init vẫn thua zero-shot ở CIFAR và Pet?**
Xem 5.5(b) và 5.6. Text-init xuất phát đúng tại zero-shot nhưng "không tự tin" vì thiếu logit_scale. Lr được chọn chung cho hai arm lại lớn, nên 200 bước SGD kéo W ra xa W_text.

**Logit mix khác gì Tip-Adapter?**
Tip-Adapter (Zhang và cộng sự, 2022) cũng cộng điểm zero-shot với một điểm học từ k-shot. Phần học của họ là một "cache" so khớp ảnh mới với từng ảnh support. Nhóm dùng **linear probe** thay cho cache, và chọn α, β trên validation. Ý tưởng trộn hai nguồn **không phải mới**, nên báo cáo phải trích dẫn Tip-Adapter.

**Vì sao dùng float64 và CPU cho SGD?**
Để bất kỳ ai chạy lại cũng ra **đúng từng chữ số**. GPU và float32 có thể lệch nhẹ do thứ tự cộng số thực.

**Câu chốt khi vấn đáp:** *"CLIP vẫn đóng băng. Nhóm chỉ học một lớp tuyến tính nhỏ trên đặc trưng 512 chiều. Vì zero-shot cũng là một lớp tuyến tính, nhóm dùng nó làm điểm khởi đầu (text-init) hoặc cộng điểm với lớp học được (logit mix). Mọi siêu tham số được chọn trên validation rồi niêm phong trong freeze.json trước khi mở test."*