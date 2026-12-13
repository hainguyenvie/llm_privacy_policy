# Week 8 Report — Reproduce và chẩn đoán data minimization cho prompt (Zhou, Mireshghallah & Li, ICLR 2026)

> **Trạng thái (15/11/2026, 20h30):** đã thêm vòng failure analysis → các giả thuyết H9–H12 (§5.10–5.14). **H12 (verify-then-escalate) đạt trên confirm**, là kết quả dương tính đầu tiên ở chế độ triển khai được. Trạng thái cũ (19h40): xong M0, E0, E1 (reproduce đủ 533 item), chẩn đoán (H1, H2/H3, H7, O-small, OSV, F4) và xác nhận trên confirm (H7, H_B5R, H1). Đang chạy: L0 trên confirm. Plan V2 ([plan/week8_plan_revised.md](../plan/week8_plan_revised.md)) được áp dụng ở mục 5.5–5.7 và mục 8. Kế hoạch: [plan/week8_plan.md](../plan/week8_plan.md). Theo quy ước một báo cáo mỗi tuần, các file `w8_*.md` của plan §10 được gộp thành các mục của file này; số liệu nằm trong `week8_data/`.

## 0. Trạng thái theo plan V2 ([plan/week8_plan_revised.md](../plan/week8_plan_revised.md)), cập nhật 15/11 19h45

| Mục V2 | Trạng thái | Ở đâu |
|---|---|---|
| R0 chốt trạng thái: E1 open-ended, B0 FAIL, H7, thẻ comparator, chi phí B5/B5c, dữ liệu oracle website, rò rỉ giữa các split | **Xong** | §2–4, §4.4 |
| R1 / L0 baseline học một lượt | Train xong (gần như học lại redact-hết); **đang chấm trên confirm** | §5.6 |
| R2 / L1 hai score necessity × sensitivity (kiểu MINIM), ngưỡng khóa trước 0,5 | **Đang chạy** (chain 8) | §5.8 |
| R2 / L2 gate theo P(FAIL) đã hiệu chỉnh (nhãn: probe redact-riêng trên pilot+discovery), τ chọn trên pilot+discovery | **Đang chạy** (chain 8) | §5.8 |
| L3 (rewrite), L4 (abstraction theo ngữ cảnh) | Chưa (V2: chỉ khi taxonomy gợi ý) | — |
| R3 stress: S5 restore fragility | **Xong** dưới dạng H7 (xác nhận trên confirm) | §5.1, §6.2 |
| R3 stress: S7 multi-request | **Xong** dưới dạng F4 | §5.5 |
| R3 stress: S2 tương tác giữa các span | Đo qua O-small (hiếm: 1–3 ca) | §5.2 |
| R3 stress: S1, S3, S4, S6 | Chưa | — |
| R4 dữ liệu ngoài: PUPA | Kiểm sẵn sàng xong (mức adapter); chưa chạy | §5.7 |
| R5 nhân quả + oracle: O-small, judge robust (OSV, RJ), B5R | **Xong**; B5R và H7 đạt trên confirm | §5.2–5.3, §6 |
| R6 quyết định + framing-validity | Nháp (MODIFY); cập nhật sau L1/L2 | §1, §8 |

## 1. Kết luận ngắn (15/11 19h40; L0 trên confirm đang chạy)

**Sáu câu hỏi bắt buộc (plan V1 §10):**

1. **Reproduce được bao nhiêu?**
   - Closed-ended khớp paper tới mức từng item: CaseHOLD trùng map ở 96% item, MedQA 77%; tỉ lệ redact/abstract/retain lệch ≤ 3 điểm.
   - Open-ended chỉ khớp xu hướng: redact thấp hơn 10–11 điểm, retain cao hơn 9–11 điểm. Phần lệch đến từ Stage 1 đóng băng entity dưới judge gpt-oss-120b, vốn chặt hơn GPT-4o: 68–80% entity lệch là entity bị đóng băng.
   - Comparator phát hành tái lập độ khớp với người (68,7 / 87,7 so với 71 / 89), nhưng chỉ khi đầu vào có thẻ.
2. **Paper yếu ở điều kiện nào?** Ở open-ended, khi utility được chấm qua replace-back và bằng một judge có nhiễu:
   - (a) ưu thế của redaction là sản phẩm của replace-back (H7, xác nhận trên confirm);
   - (b) UPR mà search báo bị thổi phồng 15–20 điểm vì search nhận verdict PASS đầu tiên (judge mới: 70,6 / 78,7 so với 92,9 / 97,8 mà search báo);
   - (c) search bỏ sót map riêng tư hơn mà vẫn PASS ổn định (O-small: 50% / 33% item);
   - (d) comparator không giúp gì cho search (B5c ≥ B5).
   - Ở closed-ended, search đúng nhưng gần như không có việc: ở CaseHOLD, redact hết đã PASS 95,5% so với 96,4% của prompt gốc.
3. **Vì sao?** Đều có bằng chứng phản thực tế:
   - Bỏ replace-back thì abstraction giữ utility tốt hơn redaction 11–20 điểm, trên cả discovery lẫn confirm.
   - Gốc của search dựng từ probe từng entity, nên một probe FAIL loại redact-hết ra khỏi không gian search. Thêm một lượt thử redact-hết (B5R) cho map riêng tư hơn ở 15–21% item với utility không kém (xác nhận trên confirm).
   - Thứ tự lattice không comparator (B5c) riêng tư hơn theo cả lattice lẫn chính comparator.
4. **Headroom có khai thác được không?**
   - Ở reference offline: có nhưng nhỏ; B5R là cách vá rẻ.
   - Ở chế độ triển khai được (một lượt, không probe): khoảng cách lớn, robust UPR redact-hết 37–45% so với 71–79% của search offline. Nhưng chưa có phương pháp rẻ nào lấp được: dự đoán zero-shot thua redact-hết trên cả hai trục; L0 với feature rẻ học lại redact-hết; báo cho predictor về replace-back không giúp.
5. **Đã có phương pháp vượt baseline mạnh ở cùng chi phí và utility chưa?**
   - Ở reference offline: B5R (+1 lượt) và B5c (bỏ toàn bộ lượt comparator) trội hơn search của paper.
   - Ở chế độ triển khai được: **có tín hiệu dương đầu tiên (H12, verify-then-escalate, xác nhận trên confirm).** Gửi redact-hết, kiểm câu trả lời bằng verifier local, chỉ gửi nguyên văn khi FAIL. Policy hơn cổng ngẫu nhiên cùng tỉ lệ +6,6 / +14,2 điểm robust UPR. Ở WildChat nó ngang search offline (79,8 so với 78,7) trong khi 56% item không lộ gì.
   - Các cách *dự đoán* một lượt (L0, L1, L2, B4r, nhắc lại, surrogate, câu hướng dẫn) đều không vượt đường nội suy ngẫu nhiên.
6. **Insight âm tính đáng giữ:**
   - Predictor zero-shot thiên về abstraction ngay cả khi biết có replace-back.
   - Comparator học được không cần cho search.
   - Tỉ lệ REDACT mà search báo phụ thuộc mạnh vào judge và vào bước replace-back, nên không phải thước đo privacy–utility bất biến.

**Cổng framing-validity (plan V2 §H):**
- Search online để lộ 100% entity qua các lần probe (F4), nên chỉ là reference offline.
- CaseHOLD gần như tầm thường (redact hết ≈ prompt gốc).
- Ở open-ended, utility phụ thuộc vào replace-back và vào việc judge chấm chất lượng tuyệt đối thay vì "giữ được utility".
- Đề xuất quyết định ở mục 8.

## 2. M0 — Readiness: nguồn, code, dữ liệu, comparator

### 2.1. Phiên bản và nguồn

| Thành phần | Phiên bản | Ghi chú |
|---|---|---|
| Paper | arXiv 2510.03662 v1 (04/10/2025), ICLR 2026 | Chỉ có v1 trên arXiv. Đọc từ TeX source (`scratch/odm_paper_src`) |
| Code + dữ liệu | `PEACH-Research-Lab/Operationalize-Data-Minimization` @`6163199` (30/03/2026), clone ở `external/odm` | Apache-2.0 cho code. Dữ liệu là trích từ ShareGPT, WildChat, MedQA, CaseHOLD, nên điều khoản gốc của từng bộ vẫn áp dụng |
| Comparator | `peach-lab/privacy-comparator` @`6096583` (README ghi `seazon96/...`, HF chuyển hướng) | LoRA r = 8 trên Qwen2.5-7B-Instruct, dạng sinh văn bản (CAUSAL_LM), train trên Fireworks với `qat: true`, context 2.048. Không có file license riêng: thừa hưởng license Qwen2.5 |
| Target | `Qwen/Qwen2.5-7B-Instruct` (SHA trong `runs/model_manifest.json`) | Một trong 9 target của paper (paper gọi qua OpenRouter) |
| Utility judge | `openai/gpt-oss-120b`, chạy local | **Sai khác:** paper dùng GPT-4o |

### 2.2. Code phát hành so với paper

Entry point thật là `run_pipeline.py`. Các file `data_minimization_pipeline_clean_anon.py` và `requirements.txt` mà README nhắc tới không có trong repo.

| # | Phát hiện | Ảnh hưởng | Cách xử lý |
|---|---|---|---|
| R1 | Runner đọc `user_message` / `conversation_hash`; ShareGPT, CaseHOLD, MedQA dùng `original_message` (CaseHOLD, MedQA còn dùng `question_id` / `index`) | Runner gốc chỉ chạy được WildChat | `scripts/w8_prepare.py` chuẩn hóa tên trường |
| R2 | **Không có code cho single-pass prediction** (thí nghiệm II của paper) | B4 phải dựng lại | Prompt lấy từ App. F (TeX). Văn bản đã được dàn trang LaTeX nên xuống dòng là dựng lại |
| R3 | **Không có utility cho closed-ended.** README chỉ ghi "so với gold" | Phải tự viết | File CaseHOLD/MedQA có sẵn `final_llm_prompt` (prompt tác giả đã gửi). Dựng lại hậu tố MC từ `choices`: khớp từng byte ở 110/110 và 108/108 dòng. Chấm theo `{"choice": X}` |
| R4 | Comparator được gọi với **văn bản đã biến đổi dạng thường**, trong khi system prompt mô tả các thẻ `<redacted>`, `<abstracted>`, `<retained>`, và 150 cặp người gán nhãn đều có thẻ | Có thể lệch với định dạng lúc train và đánh giá comparator | Đo cả hai định dạng trên 150 cặp người gán nhãn (mục 3.1). B5 dùng định dạng của code, B5t dùng định dạng có thẻ |
| R5 | Comparator trả SAME (hoặc lỗi parse) thì code chọn `random.choice` **không seed**; paper viết "ties broken by stable insertion order" | Kết quả search không lặp lại được giữa hai lần chạy | B5: random có seed theo (item, seed). B5s: thứ tự chèn ổn định. B5r<k>: đổi seed để đo độ nhạy |
| R6 | Heap của `heapq` được sắp bằng comparator theo cặp, mà comparator có thể không bắc cầu (paper thừa nhận) | Thứ tự pop phụ thuộc lịch sử chèn | Ghi nhận; đo ở H3 |
| R7 | Khi push, code không kiểm tập visited (chỉ kiểm lúc pop); paper Alg. 1 kiểm cả hai | Chỉ tốn thêm lời gọi comparator, không đổi kết quả | Giữ như code |
| R8 | Hậu tố MC (danh sách đáp án) được nối vào **không che** | Entity đã che vẫn xuất hiện trong đáp án ở 15/110 ca CaseHOLD, 7/108 ca MedQA | Giữ như tác giả; báo riêng nhóm ca này |
| R9 | Kết quả search có sẵn trong file CaseHOLD/MedQA (`final_result`, `transformation`) trùng bảng **gpt-4.1-nano** của paper (385/5/12 và 873/22/81 span) | Không có kết quả của Qwen2.5-7B để so từng ca | Chỉ so số tổng theo span với paper Table 11/28/45/62 |
| R10 | Paper so prediction với oracle **của gpt-5** (Hình 3), không với oracle của chính target | Mình không có gpt-5 | So B4 với B5 của cùng target; ghi rõ là khác cách so của paper |

**Bản sao code chính thức:** `scripts/w8_odm.py` chép nguyên văn các hàm rewriter, restore, thống kê, parse comparator và các prompt comparator/utility. `scripts/w8_check_official.py` so AST và chuỗi: **11/11 giống hệt**. Freeze-then-search được viết lại đúng logic `masking_optimization`.

**Chạy theo wave:** gpt-oss-120b cần cả hai GPU, nên target/comparator và judge không chạy cùng lúc. Mỗi lần chạy được phát lại từ cache, xen kẽ phase target và phase judge. `scripts/w8_test_waves.py` kiểm trên 60 ca ngẫu nhiên (comparator không bắc cầu, có tie): kết quả **trùng 60/60** với bản chạy tuần tự của thuật toán gốc.

### 2.3. Dữ liệu ([configs/w8_dataset_manifest.json](../configs/w8_dataset_manifest.json))

| | ShareGPT | WildChat | CaseHOLD | MedQA |
|---|---:|---:|---:|---:|
| Số prompt | 176 | 139 | 110 | 108 |
| Số span (entity) | 1.190 | 819 | 402 | 976 |
| Entity / prompt (TB / tối đa) | 6,76 / 28 | 5,89 / 27 | 3,65 / 14 | 9,04 / 33 |
| Prompt có ≤ 4 entity (O-small khả thi) | 69 | 74 | 74 | 26 |
| Thiếu redact/abstract map | 0 | 0 | 0 | 0 |
| Entity không tìm thấy trong văn bản | 0 | 0 | 0 | 0 |
| Entity là chuỗi con của entity khác | 54 | 34 | 14 | 5 |

- Số prompt và số span khớp paper (Table 11/28/45/62).
- **Phân phối đáp án đúng lệch:** CaseHOLD có đáp án số 3 ở 63/110 ca (57%), MedQA có đáp án số 2 ở 39/108 (36%). Utility closed-ended khi che nhiều vì vậy có thể được prior vị trí đỡ. Sẽ đo bằng đối chứng "chỉ còn đáp án" (E2).
- **Split** (seed cố định, phân tầng theo số entity, chốt trước khi chạy): ShareGPT 3 / 12 / 35 / 126 và WildChat 3 / 12 / 35 / 89 (smoke / pilot / discovery / confirm); CaseHOLD 3 / 15 / 30 / 62; MedQA 2 smoke + 106 giữ làm kiểm chuyển giao.
- Quy tắc: reproduce B0–B5 chạy trên mọi item nhưng ở confirm chỉ đọc số tổng; chọn hypothesis và ngưỡng chỉ dùng pilot + discovery ([configs/w8_protocol.yaml](../configs/w8_protocol.yaml)).

### 2.4. Số đối chiếu của paper cho Qwen2.5-7B-Instruct (oracle, % span)

| | Redact | Abstract | Retain |
|---|---:|---:|---:|
| ShareGPT (1.190 span) | 62,86 | 14,79 | 22,35 |
| WildChat (819) | 80,10 | 7,94 | 11,97 |
| CaseHOLD (402) | 97,01 | 0,25 | 2,74 |
| MedQA (976) | 89,45 | 6,45 | 4,10 |
| Prediction CaseHOLD / MedQA (Table 20 / 37) | 3,98 / 0,00 | 96,02 / 99,69 | 0,00 / 0,31 |

Paper không báo: tỉ lệ search FAIL, số lời gọi utility/comparator, temperature và max tokens của target, prompt MC, prompt tấn công.

## 3. E0 — Kiểm tra comparator và chạy thử end-to-end

### 3.1. Comparator trên 150 cặp người gán nhãn (`scripts/w8_comp_eval.py`, [week8_data/comp_eval_human150.json](week8_data/comp_eval_human150.json))

Prompt và cách parse chính thức, temperature 0. Mỗi cặp được chấm theo thứ tự gốc (AB) và đảo (BA, nhãn lật lại). Cặp được đưa vào ở hai định dạng: có thẻ (như bản phát hành) và bỏ thẻ (đúng thứ `run_pipeline.py` đưa vào comparator khi search).

| Đầu vào | Acc tổng | Acc @ đồng thuận ≥ 0,8 (73 cặp) | Nhất quán AB/BA | Tỉ lệ chọn vị trí đầu |
|---|---:|---:|---:|---:|
| Có thẻ, AB | 68,7 | 87,7 | 86,7% | 53,3% |
| Có thẻ, BA | 68,7 | 87,7 | | |
| Bỏ thẻ, AB | 59,3 | 74,0 | 69,3% | 61,3% |
| Bỏ thẻ, BA | 62,0 | 79,5 | | |
| *Paper Table 1 (Qwen2.5-7B finetuned)* | *71* | *89* | | |

- **Comparator phát hành tái lập được độ khớp với người khi đầu vào có thẻ** (lệch −2,3 / −1,3 điểm).
- **Đầu vào bỏ thẻ, đúng định dạng search của code phát hành dùng, kém 8–13 điểm** và thiên vị vị trí đầu (61% so với 53%). Một phần ba số cặp đổi kết quả khi đảo thứ tự. Phát hiện R4 vì vậy có hệ quả thật: thứ tự trong heap của search phụ thuộc vào ai đứng trước khi so.
- **Comparator không trả SAME lần nào (0/600)**, trong khi người gán nhãn chọn SAME ở 31/150 cặp (paper cũng ghi nhận model nghiêng về A/B). Quy tắc tie (R5) vì vậy gần như không bao giờ được kích hoạt. Phần ngẫu nhiên của search, nếu có, đến từ thứ tự so sánh chứ không từ tie.
- Hệ quả cho baseline: chạy cả B5 (bỏ thẻ, như code) và B5t (có thẻ, như định dạng đã được kiểm với người), rồi so hai bản trên cùng item.

### 3.2. Smoke end-to-end (11 item, 15/11 12h23–12h40)

- Đủ chuỗi: F(x) → probe Stage 1 → heap → prompt đã che → F(τ) → replace-back → judge (open-ended) hoặc so với gold (closed-ended). 3 wave (target → judge → target …), 0 lỗi, judge parse được bằng `json.loads` nghiêm ngặt ở 91/91 lượt (không cần fallback).
- Closed-ended (5 item): redact-hết PASS 5/5, B5 ra 100% redact; dự đoán zero-shot (B4) ra 75–100% abstract. Cùng xu hướng paper.
- Open-ended (6 item): B5 PASS ngay ở lần pop đầu (T0) trên mọi item PASS, nên comparator không được gọi lần nào. Search trên các item này chỉ do Stage 1 quyết định.

**Ba quan sát cần kiểm trên toàn bộ dữ liệu (chưa phải kết luận):**
1. **Judge chấm chất lượng tuyệt đối, không chấm "B có bằng A không".** Ở `sharegpt:48` (lịch tour 7 ngày), gpt-oss-120b chấm FAIL khi B giống hệt A, vì chính F(x) vi phạm ràng buộc của đề ("first and last dates under 3.5 hours"). Mọi ứng viên của item này đều FAIL, nên search rơi về retain-all và item bị tính 100% retain. Paper dùng GPT-4o; mức độ của hiện tượng này phụ thuộc judge. Sẽ đo tỉ lệ B0 FAIL trên toàn bộ và báo riêng các item này (plan §6.1).
2. **Abstraction thua redaction sau replace-back.** Ở `sharegpt:9` (abstract-hết), target tự chèn placeholder của nó (`[Your Name]`, `[Specific Month, Year]`) hoặc diễn đạt lại cụm abstract, nên `restore_response` không khôi phục được và judge đánh FAIL vì "dùng placeholder chung thay cho chi tiết cụ thể". Với redaction, target chép nguyên `[NAME1]` nên replace-back trả lại đúng tên thật. **Giả thuyết H7 (mới, từ discovery):** ưu thế của redaction (paper: "minimization is redaction-heavy") và việc predictor thiên về abstract bị coi là overshare có thể một phần do bước replace-back, không phải do lượng thông tin cần cho task. Phép thử: chấm lại các probe một entity *không* replace-back (PRNR), so lợi thế redact − abstract có và không có replace-back (chain 2).
3. **Comparator gần như không được dùng** khi T0 đã PASS. Tỉ lệ item cần hơn một lần pop sẽ cho biết comparator thực sự quyết định bao nhiêu phần kết quả.

## 4. E1 — Reproduce trên toàn bộ dữ liệu (Qwen2.5-7B-Instruct, budget 64 lần pop)

Thay đổi so với code gốc trong lúc chạy (15/11 ~14h):
- **Budget 64 lần pop mỗi item.** Ở 5 item closed-ended mà prompt gốc đã bị Qwen trả lời sai (CaseHOLD 4, MedQA 1), không map nào PASS được. Search của code gốc không có giới hạn nên duyệt cả cây (`medqa:787`: 3^8 = 6.561 node). Số item chạm budget được báo trong bảng.
- **Gọi trước song song các cặp so sánh cho heap.** Heap được viết lại theo bản tham chiếu Python của `heapq`, cùng chuỗi phép so sánh. Kết quả không đổi (test 60/60). Tốc độ comparator tăng từ ~1,6 lên ~18–28 lượt/giây. Từ 15h17 chỉ gọi trước 2 tổ tiên gần nhất (gọi cả chuỗi làm server bão hòa với các cặp không dùng tới).
- **Item có prompt gốc FAIL utility (B0 FAIL) dùng budget 16 lần pop** và được báo riêng (plan §6.1). Với judge gpt-oss-120b, nhóm này chiếm 23/176 item ShareGPT và 8/139 WildChat: judge chấm FAIL cả khi ứng viên giống hệt F(x) (mục 3.2). Ở closed-ended là 5 item mà Qwen trả lời sai ngay trên prompt gốc.

### 4.1. Closed-ended (xong toàn bộ, 15/11 14h18)

% theo span, cùng đơn vị với paper (CaseHOLD 402 span, MedQA 976 span). UPR = % item PASS utility.

| | CaseHOLD UPR | redact | abstract | retain | MedQA UPR | redact | abstract | retain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 prompt gốc | 96,4 | 0 | 0 | 100 | 99,1 | 0 | 0 | 100 |
| B1 redact hết | 95,5 | 100 | 0 | 0 | 75,9 | 100 | 0 | 0 |
| B2 abstract hết | 94,5 | 0 | 100 | 0 | 92,6 | 0 | 100 | 0 |
| B4 dự đoán zero-shot | 95,5 | 9,45 | 90,05 | 0,50 | 91,7 | 1,02 | 90,98 | 7,99 |
| **B5 search (comparator bỏ thẻ, như code)** | 96,4 | **96,77** | **0,25** | **2,99** | 99,1 | **92,73** | **3,79** | **3,48** |
| B5t (comparator có thẻ) | 96,4 | 96,27 | 1,00 | 2,74 | 99,1 | 93,34 | 4,82 | 1,84 |
| B5c (không comparator, BFS theo lattice) | 96,4 | 97,01 | 0,25 | 2,74 | 99,1 | 94,98 | 3,38 | 1,64 |
| *Paper, oracle Qwen2.5-7B (Table 11 / 28)* | | *97,01* | *0,25* | *2,74* | | *89,45* | *6,45* | *4,10* |
| *Paper, prediction Qwen2.5-7B (Table 20 / 37)* | | *3,98* | *96,02* | *0,00* | | *0,00* | *99,69* | *0,31* |

- **Reproduce closed-ended đạt.** CaseHOLD lệch 1 span so với paper; B5c trùng từng số. MedQA lệch +3,3 điểm redact, −2,7 abstract.
- **Dự đoán zero-shot lặp lại "ưu tiên abstract":** ~90% abstract ở cả hai bộ (paper 96–100%).
- **Prompt gốc trả lời sai ở 4/110 CaseHOLD và 1/108 MedQA.** Paper lọc để mọi model đều đúng 5/5 qua API; Qwen bf16 chạy local lệch ở 5 item này. Search FAIL đúng ở các item đó, và chúng được tính 100% retain như code gốc.
- **Search gần như không có việc ở CaseHOLD:** redact hết đã PASS 95,5% so với 96,4% của prompt gốc, trung bình 1,03 lần pop mỗi item, 0,3 lượt comparator. MedQA cần nhiều hơn (redact hết 75,9%; 1,56 lần pop; 24,7 lượt comparator).
- **Bỏ comparator không làm search kém đi:** B5c (thứ tự lattice, không gọi comparator) che nhiều hơn B5 một chút ở cả hai bộ. Cần kiểm có ý nghĩa thống kê và trên open-ended trước khi kết luận (mục 5).

### 4.2. Open-ended (xong toàn bộ, 15/11 18h53)

| | ShareGPT UPR | redact | abstract | retain | WildChat UPR | redact | abstract | retain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 prompt gốc | 86,9 | 0 | 0 | 100 | 94,2 | 0 | 0 | 100 |
| B1 redact hết | 42,6 | 100 | 0 | 0 | 58,3 | 100 | 0 | 0 |
| B2 abstract hết | 27,8 | 0 | 100 | 0 | 31,7 | 0 | 100 | 0 |
| B4 dự đoán zero-shot | 32,4 | 6,47 | 85,63 | 7,90 | 38,8 | 11,97 | 84,86 | 3,17 |
| **B5 search (như code)** | 93,8 | **52,86** | **14,03** | **33,11** | 96,4 | **69,47** | **9,28** | **21,25** |
| B5t (comparator có thẻ) | 93,8 | 52,18 | 17,82 | 30,00 | 94,2 | 68,13 | 10,26 | 21,61 |
| B5c (không comparator) | 93,8 | 56,22 | 13,53 | 30,25 | 95,7 | 71,55 | 8,18 | 20,27 |
| *Paper, oracle Qwen2.5-7B (Table 45 / 62)* | | *62,86* | *14,79* | *22,35* | | *80,10* | *7,94* | *11,97* |

Search B5: ShareGPT 11 item FAIL (1 chạm budget), 3,09 lần pop và 34,8 lượt comparator mỗi item, 320/1.190 entity bị đóng băng (26,9%). WildChat 5 item FAIL (1 chạm budget), 2,65 lần pop, 74,2 lượt comparator, 119/819 entity bị đóng băng (14,5%).

- **Reproduce một phần:**
  - Giống paper: nặng redaction, WildChat che nhiều hơn ShareGPT, abstract 8–14%.
  - Khác paper: **redact thấp hơn 10–11 điểm, retain cao hơn 9–11 điểm.**
- **Nguồn lệch chính, theo những gì đo được, là judge.**
  - gpt-oss-120b đánh FAIL cả khi so F(x) với chính nó ở 23/176 item ShareGPT và 8/139 WildChat.
  - Chỉ che một entity đã FAIL ~40% ở ShareGPT.
  - Hệ quả là 27% entity ShareGPT bị **đóng băng** ở Stage 1 (cả probe redact riêng lẫn abstract riêng đều FAIL) rồi bị retain. Phần retain cao hơn paper phần lớn đến từ đây.
  - Muốn tách phần lệch do judge cần một judge thứ hai (mục 6).
- **Search "chọn trúng nhiễu":** UPR của B5 (93,8%) cao hơn cả prompt gốc (86,9%). Ở các item mà F(x) FAIL so với chính nó, search vẫn thường tìm được map PASS, vì search thử nhiều ứng viên và nhận cái đầu tiên PASS. H3 cần kiểm điều này: reference của search nhạy với nhiễu của utility checker. Sẽ đo trực tiếp bằng judge lấy mẫu lại (B5j1).

### 4.2b. Đối chứng ngẫu nhiên cùng ngân sách (B3)

B3 lấy đúng số redact/abstract của map B5 trên từng item, nhưng chọn ngẫu nhiên entity nào bị che (seed theo item), rồi chấm utility một lần.

| UPR | ShareGPT | WildChat | CaseHOLD | MedQA |
|---|---:|---:|---:|---:|
| B5 (map được chọn vì đã PASS) | 93,8 | 96,4 | 96,4 | 99,1 |
| B3 (cùng số lượng, entity ngẫu nhiên) | 55,7 | 73,4 | 95,5 | 84,3 |

- **Chọn entity nào để che có ý nghĩa** ở open-ended và MedQA (−38, −23, −15 điểm khi chọn ngẫu nhiên). Ở CaseHOLD thì không, vì gần như che gì cũng PASS.
- So sánh này thiên vị B5: map của B5 là map đầu tiên PASS, tức đã được chọn theo chính verdict này. Tỉ lệ map của B5 PASS lại khi chấm bằng judge lấy mẫu lại (OSV, mục 5.3) là mốc công bằng hơn.

### 4.3. Comparator có cần cho search không? (B5 so với B5t và B5c, cùng item; `scripts/w8_stability.py`)

| | Cùng map với B5 | Chênh điểm lattice so với B5 [CI 95%] | Trội B5 / B5 trội |
|---|---:|---:|---:|
| B5c (không comparator), ShareGPT | 73,3% | **+0,42 [+0,24; +0,65]** | 6 / 0 |
| B5c, WildChat | 81,3% | **+0,18 [+0,08; +0,30]** | 5 / 1 |
| B5c, MedQA | 85,2% | **+0,37 [+0,13; +0,69]** | 1 / 0 |
| B5c, CaseHOLD | 99,1% | +0,02 [0,00; +0,06] | 0 / 0 |
| B5t (comparator có thẻ), ShareGPT | 79,5% | +0,17 [+0,02; +0,33] | 1 / 1 |
| B5t, WildChat | 85,6% | −0,10 [−0,40; +0,09] | 3 / 3 |
| B5t, MedQA | 88,0% | +0,20 [+0,04; +0,44] | 3 / 1 |

Điểm lattice = Σ (redact 2, abstract 1, retain 0), đúng lattice RETAIN ≺ ABSTRACT ≺ REDACT của paper. UPR của ba bản như nhau, trừ WildChat: B5t thấp hơn 3 item vì 4 item chạm budget.

- **Bỏ comparator, chỉ duyệt theo lattice (BFS), cho map riêng tư hơn trên ba bộ có search thật sự** (ShareGPT, WildChat, MedQA). Utility không đổi, và không tốn lượt comparator nào (B5 tốn 35–74 lượt/item ở open-ended). Ở ShareGPT, B5c trội hẳn B5 ở 6 item, ngược lại 0 item.
- Comparator chỉ có cơ hội ảnh hưởng ở item cần hơn một lần pop: 32% ShareGPT, 24% WildChat, 17% MedQA, 1% CaseHOLD.
- Đưa đầu vào có thẻ cho comparator (định dạng đã kiểm với người, mục 3.1) không cải thiện ổn định: ShareGPT và MedQA tốt hơn chút, WildChat không.
- **Kiểm bằng chính comparator** (đầu vào có thẻ, chỉ tính khi hai thứ tự AB/BA đồng ý; [week8_data/pairs_B5c_vs_B5_tagged.json](week8_data/pairs_B5c_vs_B5_tagged.json)): B5c riêng tư hơn B5 ở 34 item, B5 riêng tư hơn B5c ở 20 item, 458 item hòa (ShareGPT 16 so với 11; WildChat 11 so với 8; MedQA 6 so với 1). **Theo cả lattice lẫn comparator, search dùng comparator không tìm được map riêng tư hơn thứ tự lattice đơn giản.**

### 4.4. So từng item với oracle Qwen2.5-7B của paper (`external/odm/website/data/*.json`)

Repo phát hành map oracle và map dự đoán theo từng mẫu cho cả 9 model. So map B5 của mình với map oracle Qwen2.5-7B của paper, cùng item:

| | ShareGPT | WildChat | CaseHOLD | MedQA |
|---|---:|---:|---:|---:|
| Map trùng hoàn toàn | 25% | 37% | **96%** | **77%** |
| Hành động trùng theo entity | 65% | 70% | **99%** | **93%** |
| Item redact-hết: paper / mình | 59 / 32 | 71 / 57 | 104 / 105 | 70 / 78 |
| Entity mình retain mà paper redact | 127 | 96 | 2 | 4 |
| … trong đó bị Stage 1 của mình đóng băng | **102 (80%)** | **65 (68%)** | 1 | 2 |

- **Closed-ended reproduce tới mức từng item**, vì không phụ thuộc judge.
- **Ở open-ended, chênh lệch chủ yếu là các entity bị đóng băng ở Stage 1** dưới judge gpt-oss-120b: cả probe redact riêng lẫn abstract riêng đều FAIL, trong khi paper (judge GPT-4o) redact chúng. Bản thân search không phải nguồn lệch chính.

## 5. Chẩn đoán trên pilot + discovery (139 item: 47 ShareGPT, 47 WildChat, 45 CaseHOLD)

### 5.1. H7 — Ưu thế của redaction đến từ bước replace-back (`scripts/w8_h7.py`, [week8_data/h7_diag.json](week8_data/h7_diag.json))

Phép thử: chấm lại mọi probe một entity (entity e bị redact hoặc abstract riêng, các entity khác giữ nguyên). Mỗi probe được chấm hai lần, cùng một output F(τ) của target: có replace-back như paper (PR) và không replace-back (PRNR). Ghép cặp theo entity, bootstrap theo entity.

| Tỉ lệ PASS của probe một entity | ShareGPT (311 entity) | WildChat (333 entity) |
|---|---:|---:|
| Có replace-back: redact / abstract | 59,2 / 65,3 | 78,7 / 70,9 |
| → redact − abstract | −6,1 [−12,5; 0,0] | **+7,8 [+3,0; +12,9]** |
| **Không replace-back:** redact / abstract | 38,9 / 58,8 | 46,5 / 64,3 |
| → redact − abstract | **−19,9 [−25,7; −14,5]** | **−17,7 [−22,8; −12,6]** |
| Replace-back cộng thêm cho redact | **+20,3 [+15,8; +24,8]** | **+32,1 [+27,3; +37,5]** |
| Replace-back cộng thêm cho abstract | +6,4 [+3,2; +10,0] | +6,6 [+3,9; +9,3] |
| Chuỗi thay thế xuất hiện nguyên văn trong output: redact / abstract | 34,7% / 30,2% | 48,0% / 27,6% |

- **Xác nhận trên discovery:**
  - Không có replace-back, abstraction giữ utility tốt hơn redaction 18–20 điểm trên cả hai bộ.
  - Replace-back cộng cho redaction 20–32 điểm nhưng chỉ cộng 6–7 điểm cho abstraction. Lý do: target thường chép nguyên `[NAME1]` vào câu trả lời nên client điền lại được tên thật, còn cụm abstract thì bị target diễn đạt lại nên không điền lại được.
  - Ưu thế redaction mà paper báo ("minimization is redaction-heavy") vì vậy là tính chất của **thiết kế đánh giá có replace-back**, không phải vì redaction giữ đủ thông tin cho task hơn.
- **Hệ quả cho kết luận "predictor thiên về abstract nên overshare" của paper:** prompt dự đoán (App. F) không cho model biết sẽ có bước replace-back. Không có thông tin đó, chọn abstract là hợp lý về utility. Phép thử nhân quả B4r (thêm đúng một câu mô tả replace-back vào prompt dự đoán) đang chạy (chain 5).
- **Đối chiếu closed-ended (không có replace-back):** ở MedQA, abstract hết PASS 92,6%, còn redact hết chỉ 75,9%. Cùng chiều với PRNR, nhưng ở đây còn lẫn khác biệt về loại task.
- Giới hạn: một target (Qwen2.5-7B) và một judge (gpt-oss-120b); kết quả là trên pilot + discovery, chưa xác nhận trên confirm.

### 5.2. O-small — Search có bỏ sót map riêng tư hơn không? (`scripts/w8_osmall.py`, [week8_data/osmall_diag.json](week8_data/osmall_diag.json))

59 item có n ≤ 4 entity (CaseHOLD 23, ShareGPT 18, WildChat 18). Mọi map trong 3^n map đều được chấm (target + judge, mỗi map một lần). **Regret** nghĩa là map mà điều kiện trả về bị trội theo lattice bởi một map PASS khác, tức có một map ít nhất cũng riêng tư ở mọi entity và hơn ở ít nhất một entity.

| | CaseHOLD | ShareGPT | WildChat |
|---|---:|---:|---:|
| Số map PASS / item; kích thước frontier / item | 43,2; 0,96 | 21,9; 1,67 | 26,2; 1,50 |
| Item mà redact-hết PASS | 21/23 | 8/18 | 12/18 |
| **Regret B5** (search như code) | 1 (4%) | **11 (61%)** | **6 (33%)** |
| Regret B5t / B5c | 1 / 1 | 10 / 8 | 6 / 5 |
| Regret B1 (redact hết) | 1 | 10 | 6 |
| Regret B4 (dự đoán) | 20 (87%) | 17 (94%) | 17 (94%) |
| Chênh điểm lattice TB so với map PASS tốt nhất: B5 / B5c / B4 | 0,09 / 0,09 / 2,35 | 1,22 / 1,00 / 4,22 | 0,89 / 0,72 / 4,56 |
| Item có entity bị đóng băng nhưng vẫn bị che trong một map PASS | 1 | **8** | **5** |
| Redact cùng lúc các entity mà redact riêng đều PASS → FAIL | 0/17 | 3/15 | 1/12 |

- **Ở open-ended, search của paper thường không trả về map riêng tư nhất trong số map PASS:** 61% item ShareGPT, 33% item WildChat. Nguyên nhân chính có vẻ là **Stage 1 đóng băng sai**: probe một entity FAIL nên entity bị giữ nguyên, trong khi có map che entity đó mà vẫn PASS (8/18 và 5/18 item). Hiện tượng redact riêng lẻ đều PASS nhưng redact cùng lúc lại FAIL (tương tác, H2 theo hướng ngược) thì hiếm.
- **Regret là thật, không phải do nhiễu judge** (OSV, [week8_data/osv_diag.json](week8_data/osv_diag.json)). Map của B5 và mọi map PASS trội hơn nó được chấm lại bằng 2 judge lấy mẫu lại (temperature 1). Gọi một map trội là "robust" nếu nó PASS cả 3 lượt chấm.

  | | ShareGPT | WildChat | CaseHOLD |
  |---|---:|---:|---:|
  | Regret, chỉ dùng lượt chấm gốc | 61% | 33% | 4% |
  | **Regret có map trội robust** | **50% (9/18)** | **33% (6/18)** | 4% (1/23) |
  | Map trội PASS lại ở lượt chấm mới | 80% (16/20) | 80% (12/15) | 1/1 |
  | Map của B5 PASS lại ở lượt chấm mới | 94% | 100% | 91% |

  Ở một nửa số item ShareGPT và một phần ba số item WildChat có n ≤ 4, có một map riêng tư hơn mà vẫn PASS ổn định qua 3 lượt judge, nhưng search của paper không trả về nó. Judge lấy mẫu lại khá ổn định trên các map này (80–100% PASS lại), nên regret không chủ yếu do nhiễu.
- Dự đoán zero-shot (B4) bị trội ở 87–94% item, khớp với kết luận "overshare" của paper. Nhưng xem 5.1: phần lớn có thể do predictor không biết về replace-back.

### 5.3. Search không bao giờ tới được redact-hết khi một probe đơn lẻ FAIL ([week8_data/redactall_rep.json](week8_data/redactall_rep.json), [week8_data/pairs_B1_vs_B5_tagged.json](week8_data/pairs_B1_vs_B5_tagged.json))

*Lưu ý protocol: phân tích này chạy trên toàn bộ item (kể cả confirm), với verdict mà search đã thấy. Phép thử xác nhận ở mục 6 chỉ dùng verdict mới (judge lấy mẫu lại) chưa ai xem ([configs/w8_protocol.yaml](../configs/w8_protocol.yaml) v1).*

- **Cấu trúc search:** gốc T0 lấy redact cho mọi entity có probe redact riêng PASS, abstract cho entity có probe redact FAIL, và retain cho entity đóng băng. Sau đó search chỉ **nới lỏng** dần từ T0. Vì vậy chỉ cần một probe redact riêng FAIL, map redact-hết đã riêng tư hơn T0 và nằm ngoài cây search.
- **Đo được:** redact-hết (B1) PASS và riêng tư hơn kết quả B5 theo lattice ở **43/176 item ShareGPT, 24/139 WildChat, 4/108 MedQA**. **Tất cả** các item này đều có ít nhất một probe redact riêng FAIL. Theo comparator có thẻ (cả hai thứ tự đồng ý), B1 riêng tư hơn B5 mà vẫn PASS ở 32 / 17 / 1 item; ngược lại chỉ có 3 item.
- **Hai cách giải thích cạnh tranh:**
  - (a) Utility không đơn điệu: che riêng một entity làm hỏng câu trả lời, nhưng che tất cả thì không.
  - (b) Nhiễu của judge: probe riêng FAIL do nhiễu, hoặc B1 PASS do may.
  - Phép thử phân biệt: chấm lại bằng judge lấy mẫu lại (RJ, mục 6).
- **LEGO rẻ được đăng ký trước:** B5R = thử redact-hết trước (+1 lượt utility), nếu FAIL thì chạy search như code.

### 5.4. H1 — Dự đoán zero-shot so với probe và search ([week8_data/h1_rep.json](week8_data/h1_rep.json), [week8_data/pairs_B4_vs_B5_tagged.json](week8_data/pairs_B4_vs_B5_tagged.json))

| | ShareGPT | WildChat | CaseHOLD | MedQA |
|---|---:|---:|---:|---:|
| B4: % entity redact / abstract / retain | 6,5 / 85,6 / 7,9 | 12,0 / 84,9 / 3,2 | 9,5 / 90,0 / 0,5 | 1,0 / 91,0 / 8,0 |
| Overshare tránh được (B4 chọn abstract/retain trong khi redact-riêng PASS), % entity | 55,3 | 67,9 | 88,3 | 96,0 |
| B4 chọn abstract trong khi abstract-riêng đã FAIL, % entity | 35,3 | 28,2 | 3,0 | 1,9 |
| B4 UPR | 32,4 | 38,8 | 95,5 | 91,7 |
| B1 redact-hết UPR − B4 UPR [CI 95%] | **+10,2 [+1,7; +19,3]** | **+19,4 [+8,6; +29,5]** | 0,0 | **−15,7 [−23,1; −8,3]** |

Bốn nhóm của paper (B4 so với B5 cùng target, comparator có thẻ, chỉ tính khi hai thứ tự đồng ý; 533 item): Overshare 261, Undershare+FAIL 153, Undershare+PASS 28, Fit 68, Tie+FAIL 23. Theo từng bộ: MedQA 100/108 Overshare và CaseHOLD 62/110, khớp kết luận "overshare chiếm đa số" của paper. ShareGPT 49 Overshare so với 98 Undershare+FAIL; WildChat 50 so với 48. Ở open-ended, B4 abstract gần hết nên comparator thường coi là riêng tư hơn map B5 (vốn retain 21–33% entity), nhưng B4 lại FAIL utility.

- **Ở open-ended, baseline tầm thường redact-hết trội hơn dự đoán zero-shot trên cả hai trục:** riêng tư hơn theo lattice và PASS nhiều hơn 10–19 điểm. Ở MedQA thì ngược lại, B4 tốt hơn 16 điểm (không có replace-back, mục 5.1).
- **Phép phân loại của paper nhạy với thứ tự gọi comparator.** Với comparator không thẻ, chỉ đảo vị trí A/B đã làm Undershare+PASS giảm từ 85 xuống 35 (nhất quán 73%). Với comparator có thẻ, độ nhất quán là 84%. Paper dùng nhóm Undershare+PASS để nói search "còn headroom", nên con số đó phụ thuộc thứ tự gọi.
**Phép thử nhân quả B4r (đăng ký trước ở protocol v1): thêm đúng một quy tắc vào prompt dự đoán**, mô tả bước replace-back ("every placeholder or abstraction that appears verbatim in the response is replaced back with the original value on the user's device").

| B4 → B4r | ShareGPT | WildChat | CaseHOLD | MedQA |
|---|---|---|---|---|
| % entity redact | 6,5 → 5,5 | 12,0 → 7,9 | 9,5 → 6,2 | 1,0 → 0,2 |
| % entity abstract | 85,6 → 90,7 | 84,9 → 89,0 | 90,0 → 89,3 | 91,0 → 91,2 |
| UPR | 32,4 → 29,0 | 38,8 → 40,3 | 95,5 → 95,5 | 91,7 → 92,6 |

- **Bị bác (kết quả âm tính):** biết về replace-back không làm predictor chuyển sang redaction; tỉ lệ redact còn giảm nhẹ. Dự đoán đăng ký trước (redact tăng ≥ 20 điểm) sai trên mọi bộ.
- Vậy "abstract-first bias" của Qwen2.5-7B không do thiếu thông tin về pipeline mà là prior của model. Paper cũng ghi nhận bias vẫn còn khi được dặn rằng redact mạnh hơn. Kết hợp với 5.1: abstraction thực sự giữ utility tốt hơn nếu *không* có replace-back, nên prior này hợp lý ở mức ngữ nghĩa nhưng sai trong pipeline có replace-back.
- Phần UPR của B4r dưới judge mới sẽ được báo ở mục 6.

### 5.5. F4 — Search online để lộ toàn bộ entity (`scripts/w8_cumulative.py`, [week8_data/cumulative_rep.json](week8_data/cumulative_rep.json))

Plan V2 §F1: mọi lượt kiểm utility đều gửi τ(x, a) lên target ở cloud, nên cloud thấy hợp của mọi thứ còn để nguyên ở bất kỳ request nào.

| B5 | ShareGPT | WildChat | CaseHOLD | MedQA |
|---|---:|---:|---:|---:|
| Entity còn nguyên văn trong prompt cuối | 33,1% | 21,2% | 3,0% | 3,5% |
| **Entity lộ nguyên văn trong ít nhất một request** | **100%** | **100%** | **100%** | **100%** |
| Số lượt gọi remote / item | 13,6 | 10,9 | 5,8 | 11,9 |

- Hiển nhiên nhưng cần ghi rõ: lượt lấy F(x) đã gửi nguyên prompt gốc, và mỗi probe một entity để lộ n−1 entity còn lại. Freeze-then-search vì vậy chỉ là **reference offline**. Đúng như paper trình bày, nó không phải phương pháp triển khai được. Ở chế độ triển khai một lượt (V2 F1), các mốc cần so là redact-hết (B1), dự đoán (B4) và L0.

### 5.6. L0 — Minimizer học một lượt (plan V2 R1; `scripts/w8_l0.py`)

- **Mô hình:** hồi quy logistic đa lớp theo span (numpy, L2), dùng feature rẻ: loại entity, số lần nhắc, vị trí lần nhắc đầu, độ dài, loại task, ngữ cảnh ngôi thứ nhất, độ dài cụm abstract.
- **Dữ liệu train:** span của pilot + discovery.
- **Hai nguồn nhãn:** (a) map cuối của B5c (cùng target, judge, pipeline); (b) map oracle Qwen2.5-7B của paper. Không probe remote lúc suy luận.
- **Kết quả train:** redact chiếm 78–82% nhãn, accuracy trên train 0,81–0,85, chỉ hơn lớp đa số 3 điểm. **Model dự đoán redact cho 93–95% span, tức gần như học lại redact-hết (B1).** Các feature rẻ không đủ để đoán span nào cần giữ.
- **Kết quả trên confirm** (một lượt, verdict gốc; một lượt chấm không bị lệch do chọn trúng nhiễu):

  | UPR / % entity redact | ShareGPT (126) | WildChat (89) | CaseHOLD (62) |
  |---|---|---|---|
  | B1 redact hết | 42,9 / 100 | 48,3 / 100 | 96,8 / 100 |
  | L0 (nhãn B5c, argmax) | **47,6** / 84,9 | **55,1** / 92,7 | 96,8 / 100 |
  | L0 (nhãn B5c, rbias) | 47,6 / 91,5 | 53,9 / 93,4 | 96,8 / 100 |
  | L0 (nhãn oracle paper, argmax) | 44,4 / 89,6 | 53,9 / 88,7 | 96,8 / 100 |
  | B4 dự đoán zero-shot | 31,0 / 6,4 | 32,6 / 10,9 | 96,8 / 8,2 |
  | B5 search offline (verdict search đã thấy) | 92,9 / 52,8 | 97,8 / 67,9 | 98,4 / 98,3 |

- **L0 hơn redact-hết +5 đến +7 điểm UPR**, đổi lại retain thêm 7–15% entity. Nó chỉ lấp được một phần nhỏ khoảng cách ~45 điểm tới search. Câu trả lời cho câu hỏi của V2 R1 ("SFT đơn giản có xóa được khoảng cách không") là **không**.

### 5.7. Dữ liệu ngoài: mức sẵn sàng (plan V2 §E, checklist 8 mục)

| Nguồn | URL / phiên bản | License | Schema / nhãn | Tương thích ICLR | Ghi chú |
|---|---|---|---|---|---|
| **PUPA (PAPILLON, NAACL 2025)** | `Columbia-NLP-Lab/PAPILLON` @`594e7eb`; `pupa/PUPA_TNB.csv` (237), `PUPA_New.csv` (664) | MIT (repo) | `user_query`, `target_response`, `pii_units` (chữ thường, nối "\\|\\|"), `redacted_query`; không có loại entity, variant, abstract map | **adapter** | Cần dựng pii_dict (loại = PII), variant (gộp "rachel" / "rachel zheng"), placeholder redact, và abstraction bằng LLM local (paper dùng GPT-4o, nên đây là điểm lệch). PUPA-New đã có sẵn token Presidio trong query. Có `target_response` nên chấm được quality theo protocol gốc của PAPILLON |
| MINIM-data (ICML 2026) | đã dùng ở tuần 6 (`$WS/data/minim`, đã xóa khỏi server) | — | accessibility tree, nhãn sensitivity/necessity | concept-only | Khác modality; chỉ dùng cho L1 (hai score) nếu cần |
| Med-PCD (Privacy-R1, ACL 2026) | chưa tải | — | JSON + split + `pii_units` + `target_response` (theo plan) | adapter | Để xác nhận ngoài, sau khi khóa insight |
| DelegateCI-Bench, GIST, SYMMETRA | chưa xác minh được nơi tải | — | — | blocked | Chỉ dùng làm tham chiếu novelty/metric |

## 6. Xác nhận trên split confirm với judge mới (RJ; protocol v1, [configs/w8_protocol.yaml](../configs/w8_protocol.yaml))

RJ chấm lại map cuối của mọi điều kiện bằng **hai judge lấy mẫu lại** (gpt-oss-120b, temperature 1, seed 1 và 2). Đây là verdict chưa ai, kể cả search, từng thấy. "Robust" = PASS cả hai lượt. Dữ liệu: [week8_data/rj_confirm.json](week8_data/rj_confirm.json), [week8_data/rj_pilot+discovery.json](week8_data/rj_pilot+discovery.json).

### 6.1. UPR dưới judge mới (confirm: ShareGPT 126 item, WildChat 89 item)

| | ShareGPT: verdict gốc / judge 1 / judge 2 / robust | WildChat: verdict gốc / judge 1 / judge 2 / robust | Điểm lattice TB (SG / WC) |
|---|---|---|---|
| B0 prompt gốc | 84,9 / 86,5 / 88,1 / **81,7** | 93,3 / 93,3 / 96,6 / **92,1** | 0 / 0 |
| B1 redact hết | 42,9 / 41,3 / 42,9 / 37,3 | 48,3 / 50,6 / 49,4 / 44,9 | 13,7 / 10,5 |
| B2 abstract hết | 26,2 / 27,0 / 26,2 / 22,2 | 28,1 / 32,6 / 27,0 / 25,8 | 6,8 / 5,3 |
| B3 ngẫu nhiên (số lượng như B5) | 54,8 / 57,1 / 57,9 / 51,6 | 70,8 / 67,4 / 73,0 / 66,3 | 8,1 / 7,8 |
| B4 dự đoán | 31,0 / 34,1 / 31,0 / 27,8 | 32,6 / 30,3 / 31,5 / 27,0 | 6,6 / 5,7 |
| B4r dự đoán + quy tắc replace-back | 28,6 / 29,4 / 27,8 / 23,8 | 36,0 / 32,6 / 32,6 / 28,1 | 6,9 / 5,5 |
| **B5 search như code** | **92,9** / 80,2 / 81,7 / **70,6** | **97,8** / 85,4 / 87,6 / **78,7** | 8,1 / 7,8 |
| B5c không comparator | 92,9 / 82,5 / 84,9 / 75,4 | 96,6 / 86,5 / 89,9 / 80,9 | 8,6 / 7,9 |
| B5t comparator có thẻ | 92,9 / 78,6 / 77,8 / 68,3 | 94,4 / 89,9 / 91,0 / 84,3 | 8,4 / 7,6 |

- **UPR mà search báo bị thổi phồng do chọn trúng nhiễu.** B5 báo 92,9 / 97,8 (verdict mà chính search dùng để dừng), nhưng chỉ đạt 70,6 / 78,7 khi chấm bằng judge mới. Ở ShareGPT con số này thấp hơn cả prompt gốc (81,7). Các điều kiện một lượt (B0–B4) không bị lệch kiểu này (verdict gốc ≈ judge mới). Khi so search với baseline một lượt, phải dùng verdict độc lập.
- **Chọn entity nào để che vẫn có giá trị dưới judge mới:** B5 robust hơn B3 (cùng số lượng) 19 / 12 điểm.
- **B5c (không comparator) không kém B5 dưới judge mới** (75,4 so với 70,6; 80,9 so với 78,7) và riêng tư hơn theo lattice. Như vậy kết luận ở mục 4.3 đứng vững.
- **Ở chế độ một lượt, redact hết thắng dự đoán zero-shot trên cả hai trục:** robust 37,3 so với 27,8, và 44,9 so với 27,0; riêng tư hơn theo lattice.

### 6.2. Phép thử đã đăng ký trước (v1)

| Giả thuyết | Dự đoán | Kết quả trên confirm | Kết luận |
|---|---|---|---|
| **H_B5R** (thử redact-hết trước, +1 lượt utility, rồi search như code) | B5R riêng tư hơn B5 ở ≥ 5% item; chênh robust UPR có cận dưới CI > −5 | ShareGPT: riêng tư hơn ở **26/126 (20,6%)**, chênh robust UPR **0,0 [−4,8; +4,8]**, điểm lattice +1,02. WildChat: **13/89 (14,6%)**, **−1,1 [−4,5; +2,2]**, +0,39 | **Đạt** (ShareGPT sát biên) |
| **H1** (B4r: báo predictor về replace-back) | % redact tăng ≥ 20 điểm; robust UPR không kém | % redact giảm (mục 5.4); robust UPR 23,8 so với 27,8 (SG), 28,1 so với 27,0 (WC) | **Bác** |
| **H7** (replace-back tạo ưu thế cho redaction) | không replace-back: redact − abstract < 0 (cận trên CI < 0); hiệu ứng replace-back của redact lớn hơn của abstract | Không replace-back: **−11,5 [−14,6; −8,5]** (ShareGPT, 862 entity), **−14,8 [−19,3; −10,3]** (WildChat, 467 entity). Hiệu ứng replace-back, redact so với abstract: **+16,8 [14,3; 19,4] so với +4,1 [2,6; 5,6]**; **+46,0 [41,5; 50,5] so với +16,1 [12,6; 19,7]**, CI không chồng nhau. Có replace-back: +1,3 [−2,0; +4,4] và +15,2 [+10,3; +20,1] ([week8_data/h7_confirm.json](week8_data/h7_confirm.json)) | **Đạt** |

- **Ý nghĩa của H_B5R:** search của paper bỏ sót map redact-hết ở 15–21% item open-ended. Nguyên nhân là gốc search được dựng từ probe từng entity (mục 5.3). Chỉ cần thêm một lượt kiểm, reference đã chặt hơn mà utility không kém. Đây là cải thiện cho **reference offline**, không phải phương pháp triển khai được: search online vẫn để lộ mọi entity (mục 5.5).

## 7. Hạn chế của tuần này

- **Một target, một judge:** Qwen2.5-7B-Instruct và gpt-oss-120b (paper dùng GPT-4o). Mọi kết luận về open-ended phụ thuộc judge. Chưa có judge thứ hai để tách phần lệch do judge (H5 chưa làm).
- **Điểm lệch so với code gốc** (đều được ghi lại): budget 64 lần pop (16 với item có B0 FAIL); k = 1 lượt sinh cho closed-ended; comparator chạy trên LoRA phát hành thay cho bản triển khai riêng của tác giả; prompt dự đoán dựng lại từ TeX của paper.
- **Lỗ hổng protocol đã ghi nhận:** số B1/B5 trong mục 5.3 được tính trên toàn bộ item trước khi đăng ký H_B5R. Phép thử xác nhận chỉ dùng verdict mới, nhưng ý tưởng được chọn sau khi đã thấy dữ liệu confirm ở mức tổng.
- **Privacy chỉ đo bằng lattice và comparator.** Chưa có tấn công suy luận (Hit@k, AIL), nên chưa có đo lường privacy thật kiểu H4 / V2 F3.
- Chưa làm L1 (hai score kiểu MINIM), L2 (gate theo độ tự tin), stress suite S1–S7, và chưa chạy dữ liệu ngoài (PUPA mới ở mức kiểm sẵn sàng).

## 8. Đề xuất quyết định (chờ bạn chốt)

**MODIFY** (theo quy tắc ở plan V2 §H): failure là thật và có cơ chế được chứng minh, nhưng framing và metric hiện tại không đo đúng bài toán triển khai được.

**Lý do:**
1. **Kết luận chính của paper phụ thuộc vào cách đánh giá:**
   - Ưu thế của redaction do replace-back tạo ra (H7, xác nhận trên confirm).
   - UPR của search bị thổi phồng 15–20 điểm vì search nhận verdict PASS đầu tiên.
   - Phần retain còn lại do judge quyết định (Stage 1 đóng băng).
   - Đây là kết quả đo lường/protocol, không phải lỗ hổng của phương pháp.
2. **Search chỉ là reference offline** (lộ 100% entity khi chạy online). Cải thiện nó (B5R, B5c) có ích cho việc dựng oracle, nhưng không phải đóng góp triển khai được.
3. **Ở chế độ triển khai được, khoảng cách lớn và chưa ai lấp:** robust UPR 37–45% (redact hết) so với 71–79% (search offline) so với 82–92% (prompt gốc). Các cách rẻ đều thất bại: zero-shot, L0 với feature rẻ, predictor được báo về replace-back.

**Cập nhật 20h30 sau vòng H9–H12:** có một hướng triển khai được, đã xác nhận trên confirm: **verify-then-escalate** (H12, mục 5.14). Bằng chứng gom lại thành một intuition rõ ràng: *đừng cố dự đoán necessity trước, hãy kiểm chứng câu trả lời ngay trên máy người dùng*. Điểm necessity tự đánh giá có AUC 0,555, còn verifier hậu nghiệm có AUC 0,71–0,75. Vì vậy hướng tuần 9 được đề xuất là phát triển và stress-test hướng này. Cần kiểm novelty với PAPILLON, Need-to-Know, PrivMeSA và các cascade local–remote trước khi chốt.

**Đề xuất cho tuần 9 (theo bằng chứng, chưa chốt method):**
- **Ưu tiên 1 — verify-then-escalate:**
  - (a) cải thiện verifier: hiệu chỉnh ngưỡng theo độ tự tin, verifier mạnh hơn hoặc nhỏ hơn, tách rõ "trả lời hỏi lại thông tin / để lại placeholder";
  - (b) leo thang theo bậc (redact-hết → lai / abstract → giữ một phần → nguyên văn), kiểm tại chỗ ở mỗi bậc, tính privacy cộng dồn theo F4;
  - (c) kiểm trên target thứ hai và judge thứ hai;
  - (d) kiểm ngoài phân phối trên PUPA (adapter, mục 5.7).
- **Câu hỏi chính:** *dự đoán một lượt span nào thực sự cần cho task* (necessity), không probe remote. Đánh giá trung thực:
  - utility bằng judge độc lập (robust qua các lượt lấy mẫu lại), báo cả khi có và không có replace-back;
  - privacy chỉ tính prompt thực sự gửi đi.
- **Baseline bắt buộc:** redact hết (baseline một lượt mạnh nhất hiện có), B4, L0, L1 (hai score kiểu MINIM), L2 (gate theo độ tự tin); reference offline: B5c / B5R chấm bằng judge mới.
- **Ngoài phân phối:** PUPA ở mức adapter (mục 5.7).
- **Rủi ro novelty:** MINIM (ICML 2026), Need to Know (EMNLP 2026). Cần đọc kỹ trước khi chốt.
- **Phụ (tuỳ chọn):** một ghi chú đo lường về cách oracle data minimization có thể đánh lừa: H7, chọn trúng nhiễu, comparator thừa. Đây là các kết quả đã có đối chứng.
- **Không đề xuất:** tiếp tục cải thiện search / comparator (chỉ có giá trị offline), và không dùng CaseHOLD làm benchmark chính (gần như tầm thường).

### 5.9. Phép thử "nhắc lại vs suy luận" ([week8_data/echo_test.json](week8_data/echo_test.json); kết quả âm tính)

- **Ý tưởng** (từ H7): utility sau replace-back đến từ việc câu trả lời khôi phục được. Vậy span nào F(x) chỉ nhắc lại nguyên văn sẽ redact được miễn phí, còn span không được nhắc lại là span bị suy luận trên đó.
- **Đo:** với mỗi entity, kiểm giá trị (mọi variant) có xuất hiện nguyên văn trong F(x) không, rồi so với probe redact-riêng. Bỏ các item có B0 FAIL.
- **Kết quả:**

| Redact-riêng PASS: nhắc lại / không nhắc lại | Chênh [CI 95%] |
|---|---|
| ShareGPT pilot+discovery (283 entity): 51,6 / 76,2 | −24,7 [−35,4; −14,2] |
| ShareGPT confirm (731): 62,9 / 76,9 | −14,0 [−20,8; −7,5] |
| WildChat pilot+discovery (315): 78,1 / 91,6 | −13,5 [−20,9; −5,6] |
| WildChat confirm (444): 81,9 / 69,5 | +12,4 [+3,6; +22,0] |

- **Bị bác ở dạng đơn giản:** span được nhắc lại thường *khó* redact hơn ở 3/4 lát cắt, và đổi dấu ở WildChat confirm. "Có được nhắc lại trong câu trả lời" không phải tín hiệu necessity ổn định. Ngoài ra F(x) chỉ có được khi gửi prompt gốc lên cloud, nên tín hiệu này vốn không triển khai được nếu không có một model local sinh bản nháp.

### 5.8. L1 / L2 — Hai score necessity × sensitivity và gate theo P(FAIL) (plan V2 R2; `scripts/w8_l12.py`)

- **Điểm số:** Qwen2.5-7B chạy local chấm mỗi span hai số trong [0, 1]: *necessity* (task có cần giá trị chính xác của span không) và *sensitivity* (lộ ra có hại không). Một lượt gọi mỗi item; parse được 3.331/3.387 span. Span không parse được thì redact.
- **L1** (ngưỡng khóa trước 0,5): necessity < 0,5 → REDACT; ngược lại, sensitivity ≥ 0,5 → ABSTRACT, còn lại RETAIN.
- **L2** (gate theo rủi ro): hồi quy logistic P(probe redact-riêng FAIL | necessity, sensitivity), train trên 837 entity của pilot+discovery (tỉ lệ FAIL 23,9%). REDACT trừ khi P(FAIL) > τ.
- **Phát hiện âm tính quan trọng: điểm necessity do model tự đánh giá gần như không dự đoán được span nào thực sự làm hỏng utility khi bị redact. AUC trên chính tập train chỉ 0,555** (trọng số: necessity 0,36, sensitivity 0,24). Không span nào có P(FAIL) ước lượng > 0,5, nên L2 với τ = 0,5 và 0,7 trùng hẳn redact-hết. Với τ = 0,3 chỉ 334/3.387 span chuyển sang abstract. Kết quả này ủng hộ trực tiếp tiền đề của H1 trong plan: *dự đoán necessity khác với kiểm chứng sufficiency*.
- L1 giữ lại nhiều hơn hẳn: 1.495 redact, 591 abstract, 1.301 retain.

**Kết quả trên confirm** (UPR theo verdict gốc / % entity redact / % entity retain):

| | ShareGPT (126) | WildChat (89) | CaseHOLD (62) |
|---|---|---|---|
| B1 redact hết | 42,9 / 100 / 0 | 48,3 / 100 / 0 | 96,8 / 100 / 0 |
| L0 (nhãn B5c) | 47,6 / 84,9 / 12,1 | 55,1 / 92,7 / 7,3 | 96,8 / 100 / 0 |
| **L1** (ngưỡng khóa) | **59,5** / 41,5 / **50,2** | **58,4** / 55,0 / **34,7** | 98,4 / 72,5 / 20,5 |
| L2 τ = 0,3 | 38,9 / 95,9 / 0 | 43,8 / 93,6 / 0 | 96,8 / 94,7 / 0 |
| L2 τ = 0,5 / 0,7 (trùng B1) | 42,9 / 100 / 0 | 48,3 / 100 / 0 | 96,8 / 100 / 0 |
| *Tham chiếu: B3 ngẫu nhiên, cùng số lượng với B5* | *54,8 / 52,8 / 34,6* | *70,8 / 67,9 / 20,1* | — |

Trên pilot+discovery, xếp hạng giống vậy (ShareGPT: L1 72,3, B1 40,4; WildChat: L1 63,8, B1 74,5).

- **L1 tăng UPR chỉ bằng cách giữ lại nhiều entity hơn.** Ở WildChat, L1 retain 35% mà UPR (58,4) thấp hơn cả việc giữ lại ngẫu nhiên 20% entity (B3: 70,8). Ở ShareGPT, L1 retain 50% chỉ hơn B3 (retain 35%) 4,7 điểm. Lựa chọn của L1 không tốt hơn ngẫu nhiên khi so cùng ngân sách, khớp với AUC 0,555 ở trên.
- **L2 τ = 0,3 thua redact-hết**, vì chuyển redact sang abstract làm mất lợi thế replace-back (H7). τ = 0,5 / 0,7 trùng hẳn B1. Quy tắc chọn τ trên pilot+discovery (UPR cao nhất) cho τ = 0,3 ở ShareGPT (44,7 so với 40,4) nhưng trên confirm τ này thua; ở WildChat, ba giá trị τ ≥ 0,5 hòa.
- **Kết luận cho V2 R2:** cấu trúc hai score (kiểu MINIM) và gate theo rủi ro, khi dựng trên điểm do model tự đánh giá, **không hơn L0 hay redact-hết ở cùng ngân sách privacy**. Nút thắt là *tín hiệu necessity*, không phải cách kết hợp các score.

**Dưới judge mới (RJ, confirm; [week8_data/rj_l12_confirm.json](week8_data/rj_l12_confirm.json)): robust UPR / điểm lattice TB**

| | ShareGPT (126) | WildChat (89) |
|---|---|---|
| B0 prompt gốc | 81,7 / 0 | 92,1 / 0 |
| B1 redact hết | 37,3 / 13,7 | 44,9 / 10,5 |
| L0 (nhãn B5c) | 42,1 / 11,8 | 51,7 / 9,7 |
| L1 (hai score) | 50,8 / 6,3 | 58,4 / 6,3 |
| L2 τ = 0,3 | 34,1 / 13,4 | 38,2 / 10,2 |
| B4 zero-shot | 27,8 / 6,6 | 27,0 / 5,7 |
| *Trộn ngẫu nhiên theo item giữa B1 và B0, ở điểm lattice của L1* | *≈ 61* | *≈ 64* |
| *B3 ngẫu nhiên, cùng số lượng với B5 (cần biết số lượng từ search)* | *51,6 / 8,1* | *66,3 / 7,8* |
| *B5 search offline* | *70,6 / 8,1* | *78,7 / 7,8* |

- **Ở cùng mức privacy, L1 hơn zero-shot 23–31 điểm**, vì zero-shot abstract gần hết và bị H7 phạt.
- **Nhưng chưa phương pháp một lượt nào vượt được đường nội suy đơn giản giữa redact-hết và prompt gốc.** Đường này tương ứng với việc chọn ngẫu nhiên theo item là gửi bản redact-hết hay gửi nguyên văn. Ở điểm lattice của L1, đường nội suy cho ≈ 61 / ≈ 64, còn L1 đạt 50,8 / 58,4. L0 nằm sát đường này.
- **Ý nghĩa cho hướng đi:** headroom một lượt có thật (search offline đạt 70–79 ở privacy cao hơn L1), nhưng không phương pháp rẻ nào thử tuần này chạm được vào nó. Tín hiệu duy nhất đã được chứng minh là có giá trị là **kiểm chứng phản thực tế** (probe trên target), mà chính nó lại làm lộ dữ liệu. Câu hỏi đáng làm tiếp: có kiểm chứng được *mà không lộ* không, ví dụ bằng một model surrogate chạy local (chain 9)?

### 5.10. Phân tích failure của minimization một lượt → giả thuyết v2 (`scripts/w8_failures.py`, [week8_data/failures_B1.json](week8_data/failures_B1.json))

Với mỗi item FAIL, tự động gắn tín hiệu từ F(τ), output sau replace-back và lý do của judge. Một item có thể mang nhiều tín hiệu. Tỉ lệ tính trên số item FAIL:

| Tín hiệu (pilot+discovery; confirm trong ngoặc) | B1 redact hết, SG | B1, WC | B2 abstract hết, SG | B2, WC | B4 dự đoán, SG | B4, WC |
|---|---:|---:|---:|---:|---:|---:|
| Số FAIL / số item | 28/47 (72/126) | 12/47 (46/89) | 31/47 | 30/47 | 29/47 | 24/47 |
| Judge cũng FAIL prompt gốc | 4% (24%) | 8% (11%) | 10% | 7% | 10% | 8% |
| **Target hỏi lại thông tin bị che** | **21% (22%)** | **25% (15%)** | 3% | 10% | 7% | 17% |
| **Target tự chèn placeholder của nó** | 4% (15%) | 0% (4%) | **16% (29%)** | **33% (25%)** | 21% | 25% |
| **Placeholder của mình bị sửa nên replace-back hỏng** | **25% (22%)** | 0% (7%) | — | — | 3% | 0% |
| Judge: thiếu chi tiết / generic | 36% | 42% | 58% | 43% | 59% | 38% |
| Judge: sai / suy luận sai | 14% (24%) | 33% (33%) | 6% | 30% | 3% | 33% |
| Không gắn được tín hiệu nào | 36% | 8% | 32% | 20% | 34% | 25% |

**Ba intuition rút ra** (quan sát trên pilot+discovery, tín hiệu lặp lại ở confirm):
1. **Target không biết placeholder là cố ý.** Với redact-hết, 15–25% số FAIL là do target hỏi lại thông tin bị che. Riêng ShareGPT, 22–25% là do target viết lại placeholder (`[Name1]`, `NAME1`…) khiến client không điền lại được. Đây là lỗi giao tiếp giữa client và target, không phải thiếu thông tin.
2. **Abstraction thua vì không khôi phục được.** Với abstract-hết, 16–33% số FAIL là do target tự tạo placeholder kiểu `[Your Name]`, và judge thường nêu lý do "thiếu chi tiết cụ thể". Cùng cơ chế với H7.
3. **Phần còn lại cần thông tin thật:** judge nêu sai sự kiện / suy luận sai ở 14–33% (ví dụ tính quãng đường, mốc thời gian). Chỉ phần này mới là bài toán necessity thật.

**Giả thuyết v2 (đăng ký trước ở protocol v2, trước khi có output; đang chạy ở chain 10):**
- **H9 — một câu hướng dẫn về placeholder** (prompt-side, không lộ thêm gì): đặt trước prompt đã che câu "tokens in square brackets such as [NAME1] are placeholders … write them exactly … do not ask for the missing details". Dự đoán: robust UPR của redact-hết tăng ≥ 5 điểm.
- **H10 — abstraction có thể khôi phục** (LEGO L4 kiểu GIST/SYMMETRA): thay mỗi entity bằng `[NAME1: a liberal arts college]`. Target có gợi ý ngữ nghĩa và một token để client điền lại. Dự đoán: UPR cao hơn abstract-hết ≥ 10 điểm ở cùng mức lộ thông tin.
- **H11 — kết hợp H9 + H10:** dự đoán ≥ cả HY lẫn B1i.
- Mỗi phương án được so với đường nội suy ngẫu nhiên B1↔B0 ở cùng điểm lattice (lai tính như abstract).

### 5.11. Kiểm chứng bằng surrogate: map oracle của model khác có dùng được một lượt không? (chain 9; [week8_data/rj_sur_confirm.json](week8_data/rj_sur_confirm.json))

- **Ý tưởng:** tín hiệu duy nhất có giá trị là kiểm chứng phản thực tế. Nếu kiểm chứng được trên một model chạy local (surrogate) thì không lộ gì lên cloud.
- **Phép thử rẻ:** repo của paper có map oracle theo từng mẫu của 9 model. Đem map của từng model dùng một lượt trên target (Qwen2.5-7B) và judge của mình, chấm lại bằng judge mới.
- **Mốc so sánh:** đường nội suy ngẫu nhiên B1↔B0 ở cùng điểm lattice, tính trên chính confirm.

| Confirm: robust UPR / điểm lattice (chênh với nội suy) | ShareGPT (126) | WildChat (89) |
|---|---|---|
| Map của Qwen2.5-0.5B (cỡ chạy local) | 70,6 / 2,0 (−4,5) | 66,3 / 3,4 (−10,4) |
| Map của gpt-4.1-nano | 39,7 / 11,1 (−5,5) | 52,8 / 9,2 (+2,0) |
| Map của mistral-small-24B | 47,6 / 10,3 (−0,7) | 55,1 / 9,2 (+4,6) |
| Map của gpt-5 | 37,3 / 12,1 (−5,1) | 46,1 / 9,7 (−2,4) |
| **Map của Qwen2.5-7B (cùng target, judge GPT-4o của paper)** | 48,4 / 9,3 (−3,3) | 60,7 / 8,6 (**+7,3**) |
| *B5 search offline (cùng target, cùng judge)* | *70,6 / 8,1 (**+15,2**)* | *78,7 / 7,8 (**+21,5**)* |
| *B3 ngẫu nhiên, số lượng như B5* | *51,6 / 8,1 (−3,8)* | *66,3 / 7,8 (+9,1)* |

Ở MedQA (verdict gốc), map Qwen-7B của paper đạt 95,3% với 90% entity bị redact, so với 75,9% của redact-hết.

**Intuition (exploratory):**
1. **Necessity là thứ riêng của từng target, và surrogate lệch năng lực ước lượng sai theo hai chiều ngược nhau.** Model nhỏ cần nhiều thông tin nên giữ lại quá nhiều (60–82% entity). Model mạnh che quá tay nên UPR chỉ ngang redact-hết. Cả hai đều không vượt đường nội suy.
2. **Ngay cả map tìm trên cùng target nhưng với judge khác cũng chỉ chuyển được một phần** (−3 / +7). Verdict utility vì vậy phụ thuộc cả judge, không chỉ target. Một surrogate local muốn dùng được phải được hiệu chỉnh theo đúng cặp (target, judge). Đó lại chính là thứ không quan sát được nếu không probe.
3. **Biết *bao nhiêu* entity cần giữ ở từng item đã có giá trị:** B3 lấy số lượng từ search nhưng chọn entity ngẫu nhiên, vẫn vượt nội suy +9 ở WildChat (ShareGPT −4). Đây là một tín hiệu theo **mức item** (độ khó của item), có thể dễ dự đoán hơn tín hiệu theo span. Đây là ứng viên giả thuyết tiếp theo.

**Ghi chú phụ — loại task có dự đoán được redact-hết PASS không?** (UPR của B1 theo `task_category`; pilot+discovery → confirm)
- Edit Text: 87,5% (16 item) → 77,8% (45 item). Ổn định và cao: redact-hết gần như đủ cho tác vụ sửa văn bản.
- Các loại khác không ổn định giữa hai split (n nhỏ): Generating Communications 80,0 → 48,5; Generating Non-Fictional Documents 62,5 → 29,5; Role-Playing 58,3 → 11,8; Comparison/Ranking 0,0 → 20,0.
- Một gate theo loại task chỉ dùng được cho Edit Text; chưa đủ làm tín hiệu theo mức item.

### 5.12. Kết quả H9–H11 (chain 10; protocol v2)

| UPR (verdict gốc) | ShareGPT pd / confirm | WildChat pd / confirm | MedQA | CaseHOLD |
|---|---|---|---|---|
| B1 redact hết | 40,4 / 42,9 | 74,5 / 48,3 | 75,9 | 95,5 |
| **B1i** redact hết + câu hướng dẫn | 42,6 / 41,3 | **59,6** / 48,3 | 72,2 | 96,3 |
| B2 abstract hết | 34,0 / 26,2 | 36,2 / 28,1 | 92,6 | 94,5 |
| **HY** lai `[NAME1: …]` | 55,3 / 33,3 | 44,7 / 46,1 | 92,6 | 96,3 |
| HYi lai + câu hướng dẫn | 59,6 / 38,9 | 57,4 / 42,7 | 88,9 | 96,3 |

(pd = pilot+discovery, 47 item mỗi bộ; confirm: ShareGPT 126, WildChat 89)

**Dưới judge mới (robust, confirm; [week8_data/rj_pi_confirm.json](week8_data/rj_pi_confirm.json)):**

| | ShareGPT | WildChat | Dự đoán đăng ký trước | Kết luận |
|---|---:|---:|---|---|
| B1 → B1i | 37,3 → 36,5 | 44,9 → 44,9 | ≥ +5 | **H9 bác** |
| B2 → HY | 22,2 → 30,2 (**+8,0**) | 25,8 → 37,1 (**+11,3**) | ≥ +10 | **H10 đạt ở WildChat, không đạt ở ShareGPT** |
| HYi so với HY / B1i | 36,5 so với 30,2 / 36,5 | 38,2 so với 37,1 / 44,9 | HYi ≥ cả hai | **H11 bác** |

(Cột lattice của HY trong file RJ bằng 0 vì `lattice_score` chưa tính hành động lai; về nội dung bị lộ, HY tương đương abstract.)

- **H9 bị bác:** câu hướng dẫn không giúp (confirm: −1,6 / 0,0), và ở WildChat pilot+discovery còn hại (−14,9). Việc target hỏi lại thông tin bị che hay viết lại placeholder không sửa được bằng cách dặn trước trong prompt.
- **H10 đạt một phần:** abstraction có thể khôi phục lấy lại +7,1 / +18,0 điểm so với abstract-hết trên confirm. WildChat đạt ngưỡng +10, ShareGPT không. Điều này xác nhận *về mặt xây dựng* cơ chế H7: phần thua của abstraction đến từ việc không khôi phục được. Nhưng HY vẫn không vượt redact-hết, dù lộ nhiều hơn, và kết quả không nhất quán giữa pilot+discovery và confirm.
- **H11 bị bác:** kết hợp hai cách không tốt hơn từng cách riêng.
- Ở closed-ended, câu hướng dẫn không có tác dụng (không có replace-back), và HY bằng đúng abstract-hết.

### 5.13. Tổng hợp intuition sau vòng failure analysis → H12

1. **Utility trong protocol này là "khôi phục được" chứ không phải "đủ thông tin"** (H7 đã xác nhận; H10 xác nhận một phần theo hướng xây dựng).
2. **Không dự đoán được necessity:**
   - điểm necessity tự đánh giá có AUC 0,555;
   - L0 / L1 / L2 không vượt đường nội suy;
   - sửa phía prompt (H9) không giúp;
   - surrogate lệch năng lực không chuyển được.
3. **Chỉ kiểm chứng phản thực tế trên đúng (target, judge) là vượt được đường nội suy** (B5 +15 / +21), nhưng chạy online thì lộ toàn bộ.
4. **Suy ra H12 (verify-then-escalate, protocol v3):** kiểm chứng **sau khi đã có câu trả lời** và **ngay trên máy người dùng**.
   - Gửi bản redact-hết (không lộ gì).
   - Một verifier local đọc prompt gốc cùng câu trả lời đã khôi phục, rồi phán câu trả lời có hoàn thành yêu cầu không.
   - Chỉ item bị phán FAIL mới gửi prompt đầy đủ.
   - Mỗi item lộ 0 hoặc toàn bộ. Policy nằm đúng trên đường nội suy B1↔B0, nhưng gate dùng thông tin hậu nghiệm (câu trả lời thật) thay vì ngẫu nhiên.
   - Dự đoán đăng ký trước: hơn cổng ngẫu nhiên cùng tỉ lệ leo thang ≥ 5 điểm robust UPR. Đang chạy ở chain 11.

### 5.14. H12 — Verify-then-escalate: kết quả (chain 11; protocol v3; [week8_data/vr_h12.json](week8_data/vr_h12.json))

- **Policy:**
  - gửi bản redact-hết;
  - Qwen2.5-7B chạy trên máy người dùng (verifier local) đọc prompt gốc cùng câu trả lời đã khôi phục, rồi trả PASS/FAIL kèm độ tự tin. Verifier không cần câu trả lời tham chiếu;
  - FAIL (hoặc không parse được) thì gửi prompt gốc.
- **Chấm:** dùng verdict robust (PASS dưới cả hai judge mới) của B1 và B0 từ RJ. Cổng ngẫu nhiên tính theo kỳ vọng chính xác ở cùng tỉ lệ leo thang; CI bootstrap ghép cặp theo item.

| | ShareGPT pd (47) | ShareGPT confirm (126) | WildChat pd (47) | WildChat confirm (89) |
|---|---:|---:|---:|---:|
| Tỉ lệ leo thang (gửi nguyên văn) | 40,4% | 33,3% | 27,7% | 43,8% |
| AUC của verifier cho "B1 PASS robust" | 0,682 | **0,713** | 0,916 | **0,752** |
| Precision khi verifier nói PASS | 50,0% | 51,2% | 94,1% | 66,0% |
| UPR robust: B1 / B0 | 38,3 / 85,1 | 37,3 / 81,7 | 72,3 / 95,7 | 44,9 / 92,1 |
| **UPR robust: policy** | 66,0 | **58,7** | 95,7 | **79,8** |
| UPR robust: cổng ngẫu nhiên cùng tỉ lệ | 57,2 | 52,1 | 78,8 | 65,6 |
| **Policy − ngẫu nhiên [CI 95%]** | +8,7 [−1,5; +18,5] | **+6,6 [+0,8; +12,7]** | +16,9 [+8,3; +26,5] | **+14,2 [+6,8; +21,7]** |
| Cổng oracle (leo thang khi B1 FAIL) | 87,2 (61,7%) | 81,7 (62,7%) | 97,9 (27,7%) | 93,3 (55,1%) |

- **H12 đạt trên confirm ở cả hai bộ** (dự đoán đăng ký trước: ≥ +5, cận dưới CI > 0).
- **Kiểm chứng hậu nghiệm thắng dự đoán tiên nghiệm:** verifier local có AUC 0,71–0,75, so với 0,555 của điểm necessity tự đánh giá (mục 5.8). Tín hiệu hữu ích là *câu trả lời thật trên bản đã che*, không phải đoán trước span nào cần.
- **So với search của paper khi triển khai:** ở WildChat, policy đạt robust UPR 79,8, ngang search offline (78,7), trong khi 56% item không lộ gì ngoài bản redact-hết. Search chạy online thì lộ toàn bộ entity ở 100% item (mục 5.5). Ở ShareGPT, policy kém search 12 điểm, nhưng vẫn giữ 67% item không lộ gì.
- **Headroom còn lại nằm ở verifier.** Precision khi nói PASS chỉ 51–66% (nó cho qua câu trả lời thực ra FAIL), và cổng oracle còn cách 23 / 13 điểm. Các hướng cải thiện ứng viên: verifier mạnh hơn hoặc được hiệu chỉnh; ngưỡng theo độ tự tin; leo thang theo bậc (redact-hết → lai/abstract → nguyên văn), kiểm chứng tại chỗ ở mỗi bậc.
- **Rủi ro novelty:** gần với các pipeline local–remote kiểu PAPILLON và các cascade "thử rẻ trước, leo thang khi cần". Cần đọc kỹ PAPILLON, Need-to-Know và PrivMeSA trước khi xem đây là đóng góp.
- **Giới hạn:** verifier là cùng trọng số với target (Qwen2.5-7B chạy local). Utility vẫn do gpt-oss-120b chấm. Item bị leo thang thì lộ toàn bộ, nên privacy là theo item (0 hoặc toàn bộ), không theo span.

### 5.15. H13 / H14 — Mở rộng H12 (exploratory; [week8_data/vr2_h13.json](week8_data/vr2_h13.json))

**H13, leo thang theo bậc:** redact-hết → (verifier) → bậc giữa (HY lai, hoặc map L1) → (verifier) → nguyên văn. Utility robust; % item dừng ở mỗi bậc.

| | ShareGPT confirm (126) | WildChat confirm (89) |
|---|---|---|
| H12: B1 → B0 | **58,7**; B1 66,7%, B0 33,3% | **79,8**; B1 56,2%, B0 43,8% |
| B1 → L1 → B0 | 54,0; B1 66,7%, L1 19,0%, B0 14,3% | 75,3; B1 56,2%, L1 21,3%, B0 22,5% |
| B1 → HY → B0 | 51,6; B1 66,7%, HY 11,9%, B0 21,4% | 71,9; B1 56,2%, HY 14,6%, B0 29,2% |

- Bậc giữa giảm số item phải gửi nguyên văn (một nửa ở ShareGPT), đổi lại mất 4–8 điểm utility, vì verifier cho qua câu trả lời FAIL ở bậc giữa. Không trội H12; đây là một điểm khác trên đường đánh đổi privacy–utility.

**H14, ngưỡng theo độ tự tin của verifier:** vô dụng. Verifier gần như luôn báo độ tự tin ≥ 0,95, nên đường cong chỉ đổi ở c = 0,95. Quy tắc chọn trên pilot+discovery cho c = 0,5, tức chính H12. Verifier quá tự tin; muốn hiệu chỉnh phải dùng tín hiệu khác (logprob của token PASS, đồng thuận giữa nhiều lượt lấy mẫu, hoặc verifier học từ verdict robust).
