# Kế hoạch nghiên cứu ViHealthQA

**Phiên bản 1.0 · Khóa ngày 2026-11-24.** Tài liệu này khóa nhiệm vụ chính, phân hoạch dữ liệu và thứ tự nghiên cứu. Ghi mọi thay đổi ảnh hưởng corpus, qrels, split hoặc tiêu chí chính thành phiên bản mới, kèm lý do, thời điểm và ảnh hưởng đến so sánh. Sau khi xem điểm test, mọi điều chỉnh cần một tập đánh giá cuối độc lập nếu muốn dùng để xác nhận.

## 1. Khóa nhiệm vụ và split

Nhiệm vụ chính là tìm tài liệu trả lời đúng trong **kho ViHealthQA cố định**. Mỗi truy vấn được chấm theo thứ hạng tài liệu sau khi gộp các đoạn cùng `doc_id`. Corpus gồm 9.895 tài liệu xây từ câu trả lời của cả ba split. Giữ câu hỏi và nhãn test ngoài bước huấn luyện, chọn mô hình, hiệu chỉnh ngưỡng và xử lý lỗi. Với bài toán tài liệu mới, thiết kế một protocol riêng theo nguồn hoặc nhóm tài liệu, có bộ tài liệu giữ lại để đánh giá.

**RQ1 chính.** Khi cùng dùng BM25 bỏ dấu, E5, RRF và reranker, khôi phục dấu ảnh hưởng thế nào đến Hit@5 trên câu tiếng Việt không dấu?

**RQ2 phụ.** Ở cùng tỷ lệ câu được trả lời, cổng confidence có giảm số câu được trả lời khi bằng chứng không đủ hay không?

| Phân hoạch v1 | Số câu | Mục đích |
|---|---:|---|
| `train` | 6.944 | Học thành phần phụ thuộc dữ liệu |
| `tune` | 849 | Chọn cấu hình và hiệu chỉnh ngưỡng |
| `historical_dev` | 100 | Hồi quy Bootcamp, lấy mẫu validation với seed 2026 |
| `test` | 1.904 | Báo cáo xác nhận sau khi khóa cấu hình |
| `excluded_cross_split` | 218 | Loại khỏi các tập câu hỏi, giữ tài liệu liên quan trong kho truy hồi |

[Manifest v1](research/vihealthqa-split-v1.json) ghim revision `d90a62deedfc822a15de3f35535bb41474e4d3f4`, SHA-256 ba CSV, SHA-256 văn bản tài liệu sau làm sạch, URL nguồn và ánh xạ từ `query_id` đến split gốc, gold ID và nhóm gần trùng. SHA-256 của manifest là `fd13e10a1f2a0778164991a52e1cd12145f41c46c96a689441031d8c4c33bb5d`.

Audit gộp các câu hỏi hoặc câu trả lời trùng sau chuẩn hóa chữ hoa, Unicode và dấu câu, rồi nối các cặp có Jaccard trigram từ ≥ 0,80. Phép gần trùng yêu cầu ít nhất bốn trigram phân biệt. Rà được 95 nhóm đi qua nhiều split gốc. Trong mỗi nhóm liên thông, giữ các truy vấn hợp lệ từ phân hoạch ưu tiên cao nhất theo thứ tự hồi quy lịch sử, train, tune, test. Loại các truy vấn còn lại ra khỏi các tập đánh giá hoặc học. Cách rà theo chuỗi vẫn có thể bỏ sót diễn đạt lại về ngữ nghĩa. Test lấy từ bộ công khai, nên việc giữ kín điểm và nhãn trong quá trình phát triển dựa vào quy trình của nhóm.

Để tái tạo manifest, lấy `train.csv`, `val.csv` và `test.csv` từ đúng revision rồi chạy `python3 research/freeze_vihealthqa.py <thư-mục-CSV> > <manifest-tái-tạo.json>`. So SHA-256 của output với giá trị phía trên.

## 2. Khôi phục dấu vết của ba mốc lịch sử

- [ ] Ghi lại commit gốc, lệnh chạy, phiên bản dependency và model, checksum đầu vào, cấu hình, môi trường máy, trạng thái cache và artifact theo từng lượt. Giữ số liệu lịch sử thành bộ riêng. ViCare ở `d0aaeb9`, Medical-RAG ở `25307e3`, RikkeiSoft ở `8d59d4d`.
- [ ] Đối chiếu ngưỡng khuyến nghị `0.127` và ngưỡng cuối `0.08` trong [artifact ablation](../ViCare_Bootcamp24h_RikkeiSoft/results/ablation_results.json). Truy nguồn [baseline ghi tay trong notebook](../ViCare-Medical-RAG/ViCare_Bootcamp24h.ipynb) và tài liệu đi kèm. So sánh ba dense baseline theo corpus, chunk, độ chính xác số, chế độ tìm kiếm và mẫu số. Đánh dấu nguồn gốc chưa xác minh khi thiếu log.
- [ ] Trước khi dùng nhánh sinh làm đối chứng, kiểm trường hợp context giữ hạng `[1,2,3,5]` và trường hợp judge cho điểm khi hệ thống từ chối. Ghi riêng quyết định từ chối, tính đúng của ID nguồn và mức bằng chứng hỗ trợ nội dung.

## 3. Tái lập retrieval trên ViCare

- [ ] Sau khi có quyền chạy benchmark, bắt đầu trên bản sao ViCare. So BM25, E5 dense, RRF, RRF + reranker, rồi thêm khôi phục dấu. Giữ corpus, tập truy vấn, nhãn, chunk và ngân sách ứng viên cố định trong từng phép so phù hợp. Mốc hồi quy đầu tiên là **44% → 54% Hit@5** trên câu bỏ dấu tổng hợp khi chỉ bật thêm khôi phục dấu. Dùng 100 câu lịch sử để tái lập mốc này, dùng test v1 để xác nhận RQ1.
- [ ] Lưu top-k theo `query_id`, cùng `doc_id`, `chunk_id`, thứ hạng và điểm. Báo Hit@1/5/10, MRR@10, chênh lệch ghép cặp với CI 95% bootstrap theo câu hỏi gốc, và latency p50/p95 theo trạng thái cache và phần cứng. Với một gold, Hit@k tương đương Recall@k theo cách các repo đang báo.
- [ ] Khóa tham số trên tune trước khi đánh giá test. Lưu kết quả test theo cấu hình đã khóa để phân biệt phân tích xác nhận và phân tích sau khi xem điểm.

## 4. Thu bộ đánh giá độc lập và rà nhãn

- [ ] Ưu tiên truy vấn gõ tự nhiên, thiếu dấu một phần, viết tắt và câu hỏi y tế nghe hợp lý nhưng kho không đủ bằng chứng. Thực hiện EDA theo split và nguồn. Báo quy tắc đếm thiếu dấu, viết tắt và phân bố độ dài.
- [ ] Cho người chấm độc lập đánh giá các tài liệu top-k có vẻ liên quan nhưng thiếu trong qrels gốc. Dùng cùng pool và hướng dẫn chấm cho mọi phương pháp. Lưu phiên bản qrels bổ sung và báo độ nhạy theo cả hai phiên bản.
- [ ] Tách quyền truy cập nhãn và điểm của tập đánh giá cuối khỏi khâu chọn ngưỡng. So đường risk–coverage, false refusal trên câu có căn cứ và false acceptance trên câu thiếu căn cứ.

## 5. Mở rộng sang đánh giá câu trả lời

- [ ] Sau khi retrieval đã được tái lập và đánh giá trên cấu hình khóa, cấp cùng đoạn, thứ tự và ID nguồn cho ViCare trích nguyên văn và RikkeiSoft/Qwen tổng hợp. Chấm mức hỗ trợ theo từng mệnh đề, độ đầy đủ, quyết định từ chối và an toàn. Đánh giá riêng ca cấp cứu và báo động giả.
- [ ] Nếu nguồn lực hạn chế, tập trung paper vào RQ1 và phép so từ chối của RQ2. Dời so sánh end-to-end sang nghiên cứu tiếp theo.

Tham chiếu thiết kế [pipeline tổng quan](figures/pipeline_vihealthqa.pdf) và [pipeline thuật toán](figures/pipeline_thuat_toan_vihealthqa.pdf).
