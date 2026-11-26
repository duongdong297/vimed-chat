"""Kết quả nghiên cứu được đóng gói cùng giao diện."""

RESEARCH_SUMMARY = """\
## Kết quả nghiên cứu

Các kết quả dưới đây dùng để phát triển và kiểm tra hệ thống; **test v1 chưa được đánh giá**. Các chỉ số truy hồi đo việc tìm thấy tài liệu gold, không đo độ đúng y khoa. Mỗi câu có một gold nên Recall@k tương đương Hit@k theo tài liệu.

Trên màn hình nhỏ, vuốt ngang từng bảng để xem các cột còn lại.

### Truy hồi câu có dấu · 100 historical dev

| Cấu hình | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Notebook baseline, E5 + Chroma | 36% | 46% | 50% | 54% | 0,4170 |
| BM25 | 34% | 43% | 43% | 51% | 0,3922 |
| E5 dense | 37% | 47% | 50% | 55% | 0,4267 |
| RRF | 39% | 45% | 53% | 57% | 0,4395 |
| ViMed Chat, RRF + BGE | 44% | 54% | 57% | 57% | 0,4910 |

Coverage kho (gold có trong index): **100/100** cho cả baseline và ViMed Chat; đây là coverage tài liệu, khác với tỷ lệ câu được trả lời. Cùng 100 ID/gold, chênh lệch Recall@5 của RRF + BGE so với baseline là **+7 điểm %**, CI bootstrap 95% **[0; +14]**; thắng/thua/hòa **10/3/87**. Baseline tái lập dùng index L2 mới và thư viện tương thích, vẫn khác notebook gốc về runtime và nạp dữ liệu. RRF+BGE dùng cache passage cũ chưa rõ revision encoder; đây là so sánh cấu hình, không cô lập ảnh hưởng một thành phần.

**Thời gian truy hồi CPU:** baseline trung bình **25,1 ms/câu** trên 100 câu (trung vị 24,1; p95 30,6), gồm encode query và Chroma. ViMed Chat trung bình **3.025,8 ms/câu** trên 10 câu, gồm E5, BM25, RRF và BGE. Không gồm tải model; hai phép đo khác mẫu và phạm vi, không dùng để kết luận chênh lệch tốc độ trực tiếp.

### Câu hỏi không dấu

| Tập và cấu hình | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Historical 100 · baseline E5, bỏ dấu | 0% | 1% | 1% | 3% | 0,0079 |
| Historical 100 · RRF+BGE raw | 28% | — | 44% | 46% | 0,3453 |
| Historical 100 · RRF+BGE khôi phục | 45% | — | 54% | 56% | 0,4876 |
| Tune v1 849 · raw | 32,98% | — | 47,47% | 50,41% | 0,3883 |
| Tune v1 849 · khôi phục | 45,47% | — | 60,54% | 63,49% | 0,5201 |

Dấu gạch ngang: chỉ số không ghi trong kết quả tổng hợp. Trên historical 100, khôi phục tăng Recall@5 **+10 điểm %**, CI 95% **[+3; +17]**, thắng/thua/hòa **12/2/86**. Restorer fit theo cách lịch sử trên toàn corpus và câu hỏi train gốc; chỉ dùng để tái lập mốc lịch sử. Trên tune v1, chênh lệch là **+13,07 điểm %**, CI 95% **[+10,48; +15,67]**, thắng/thua/hòa **127/16/706**; restorer chỉ fit trên 6.944 cặp train v1. Đây là kết quả phát triển, chưa xác nhận trên test. Baseline và RRF+BGE khác pipeline; hai nhánh raw/khôi phục cùng pipeline và chỉ khác bật/tắt khôi phục dấu.

### Hỏi đáp thử nghiệm · 10 dev và 15 ngoài phạm vi

| Chỉ số | Baseline notebook thích nghi | ViMed Chat trích xuất |
|---|---:|---:|
| Judge thô trên 10 dev | 8/10 | 8/10 |
| Judge sau loại câu không trả lời, trên 10 dev | 6/10 | 5/10 |
| Không trả lời dev | 4/10 từ chối | 3/10 từ chối qua cổng; 2/10 confidence thấp chỉ hiện nguồn |
| Coverage: có trả lời dev | 6/10 | 5/10 |
| Từ chối ngoài phạm vi | 15/15 | 15/15 qua cổng |
| Câu có citation nội tuyến hợp lệ, mọi câu dev | 1/10 | 7/10 |
| Câu có citation hợp lệ, các câu trả lời | 1/6 | 5/5 |
| Nguồn hiển thị trung bình, mọi câu dev | 3,0 | 2,1 |
| Nguồn hiển thị trung bình, câu trả lời | 5,0 | 3,0 |
| Hỏi đáp trung bình/câu dev | 8.534 ms | 4.336,6 ms |

Baseline dùng prompt notebook với Qwen local qua **llama.cpp**, không phải Ollama nguyên bản; 5 câu OOS đầu thuộc mẫu notebook, 10 câu còn lại từ mẫu ứng dụng. ViMed Chat trích xuất, không sinh bằng Qwen. Thời gian hỏi đáp gồm truy hồi và xử lý câu trả lời, không gồm nạp model hoặc Judge; hai cấu hình khác nhau. Citation hợp lệ được xác định theo chỉ số nguồn hiển thị, không xác nhận nội dung nguồn.

Cả hai cột Judge dùng prompt notebook trên Markdown đầy đủ; Judge từng chấm câu từ chối là đúng nên điểm chỉ để tham khảo, **không phải độ đúng đã xác minh**. Điều chỉnh chỉ tính điểm khi trạng thái là có trả lời. Lượt Judge cũ chỉ chấm bằng evidence-only cho ViMed Chat là 6/10 thô và 4/10 sau điều chỉnh, khác đầu vào nên không thay cho cột trên. Mẫu 10/15 nhỏ; không khái quát thành kết quả an toàn.

Pilot Qwen ban đầu trên 2 dev và 2 OOS mỗi nhánh đều từ chối; mẫu nhỏ không đủ so sánh. Các số liệu trên là kết quả đã lưu của dự án.
"""
