# Chạy thí nghiệm trên Google Colab

Notebook: [colab_setup.ipynb](colab_setup.ipynb). Hướng dẫn này phân biệt kiểm tra kết quả đã lưu với chạy lại mô hình.

## Chuẩn bị

1. Mở notebook từ GitHub hoặc tải file notebook lên Colab.
2. Chọn revision cần đánh giá trong ô cấu hình. Với bản bàn giao, dùng revision đã nhận cùng source; không dùng tên nhánh phát triển cũ.
3. Nếu repository yêu cầu xác thực, lưu token có quyền đọc repository trong Colab Secrets với tên `GITHUB_TOKEN` và cho notebook truy cập. Không ghi token vào source hoặc output.
4. Chọn GPU tương thích khi cần trích đặc trưng. Kiểm tra artifact không cần GPU hay tải dataset.
5. Chọn đường dẫn dữ liệu và kết quả trước khi chạy. Giữ kết quả mới riêng với các artifact đã khóa.

## Hai cách kiểm tra

**Kiểm tra artifact:** cài môi trường Python 3.11 theo README, sau đó chạy publication validator và bộ kiểm tra report. Các lệnh này đọc predictions đã lưu; chúng không đo lại hiệu năng mô hình.

**Chạy mô hình:** notebook kiểm tra thiết bị, tải checkpoint đúng revision, chạy baseline CIFAR-10 trên validation và so với artifact tham chiếu. Đây là kiểm tra tính khả chuyển của baseline, không phải toàn bộ lưới few-shot. Các notebook Kaggle đi kèm mô tả lưới chính và ablation.

## Môi trường

Môi trường được hỗ trợ của package là Python 3.11 với `uv.lock`. Notebook có thể dùng Python và PyTorch do Colab cung cấp, kèm `--ignore-requires-python`; đây là sai khác môi trường phải ghi nhận, không tương đương cài đặt locked. Dùng phần cài Python 3.11 trong notebook khi cần đối chiếu phiên bản thư viện. Không giả định phiên bản Python mặc định của Colab.

## Lưu trữ và xử lý lỗi

- Có thể lưu dataset trên Drive để dùng lại. Giữ cache model trên ổ cục bộ của runtime để tránh file tải dở khi phiên bị ngắt.
- Trước khi kết thúc phiên, tải kết quả về hoặc sao lưu vào thư mục riêng trên Drive.
- Khi tải Oxford chậm, xem nguồn dự phòng và checksum trong [hướng dẫn dữ liệu](../data/README.md).
- Nếu cache hoặc freeze không khớp, dùng thư mục đầu ra mới; không sửa metadata hoặc xóa bằng chứng đã khóa để tiếp tục.
- Nếu Gradio/model báo lỗi sau cài đặt, khởi động lại runtime rồi chạy lại các ô chuẩn bị theo thứ tự.
- Xóa output chứa thông tin xác thực hoặc đường dẫn cá nhân trước khi chia sẻ notebook.
