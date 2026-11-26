# ViMed Chat

ViMed Chat nghiên cứu truy hồi thông tin sức khỏe bằng tiếng Việt, đặc biệt với câu hỏi được gõ không dấu. Kho gồm 9.895 tài liệu và 11.227 đoạn. Câu trả lời của demo được **trích xuất từ tài liệu tìm được**, kèm nguồn và mức độ tin cậy; đây là công cụ nghiên cứu, không thay thế nhân viên y tế.

Repo có hai luồng riêng:

- **Demo Gradio trích xuất** (`app.py`): E5 + BM25 → RRF → BGE reranker, chọn câu nguyên văn, hiển thị nguồn, cảnh báo cấp cứu và cơ chế từ chối. Demo không gọi Qwen để tổng hợp câu trả lời.
- **Thí nghiệm Qwen** (`research/bootcamp_generation.py`): runner local riêng dùng Qwen để sinh và chấm thử câu trả lời. Đây là pilot nghiên cứu, chưa tích hợp vào demo Gradio.

## Cài đặt và chạy demo

Cần Python 3.10 trở lên; Python 3.11 là phiên bản dùng trong CI. Tại thư mục repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Mở địa chỉ Gradio local được in trong terminal. Lần đầu chạy cần kết nối mạng để tải dataset `tarudesu/ViHealthQA` và model `intfloat/multilingual-e5-small`, `BAAI/bge-reranker-v2-m3` vào cache Hugging Face. Máy có GPU CUDA phù hợp sẽ được sử dụng; nếu không, demo chạy CPU và có thể chậm. Không bật chia sẻ công khai nếu chưa chủ động cấu hình.

`app.py` cần các file `artifacts/e5_small_chunks.f16.npy`, `artifacts/chunk_ids.json`, và `artifacts/confidence.json`. Tab nghiên cứu đọc bảng truy hồi đã lưu trong `research/results/`; nếu thiếu, tab sẽ hiển thị thông báo chưa có kết quả. Hai file embedding/ID phải khớp thứ tự chunk của dữ liệu được nạp; ứng dụng dừng nếu ID không khớp. Script `python scripts/build_embeddings.py` có thể tạo lại hai file embedding và ID, nhưng **ghi đè** file hiện có: sao lưu trước và chỉ chạy khi chủ động cần xây lại. Nó tải dữ liệu/model theo cấu hình hiện tại, không tự ghim revision benchmark.

Lưu ý: ứng dụng nạp dataset và model theo tên mặc định, không tự kiểm revision manifest nghiên cứu. Demo còn dùng cache embedding cũ chưa xác minh được revision encoder passage và bộ khôi phục dấu học từ corpus cùng câu hỏi train gốc. Vì vậy kết quả demo không tự động là kết quả split v1; đừng dùng app để chấm tập test khóa.

Kiểm thử đơn vị:

```bash
python -m pip install -r requirements.txt -r requirements-ci.txt
python -m pytest -q
```

## Kết quả nghiên cứu

Tab Nghiên cứu hiển thị bảng so sánh với notebook Bootcamp gốc, gồm Recall@K, MRR@10, thời gian truy hồi, Judge, từ chối và trích dẫn. Xem [bảng kết quả](research/results/ui-research-summary-v1.md) để biết mẫu số, cấu hình và giới hạn.

ViMed Chat là nguyên mẫu nghiên cứu phục vụ tra cứu thông tin. Tránh nhập thông tin cá nhân và đối chiếu đoạn trích với nguồn.
