# Week 2 — Experiment protocol (đóng băng trước khi xem kết quả đã chấm)

**Thời điểm khóa:** 05/11/2026, khoảng 11:20 (UTC+7).
- Các run tuần 2 đã bắt đầu generate, nhưng **chưa có output nào được judge chấm**.
- Trước khi khóa, chỉ mới xem output thô của 5 mẫu smoke (ID 331, 971, 900, 1143, 92) để kiểm tra script chạy đúng.
- Không prompt nào bị sửa sau khi xem các mẫu đó.

## 1. Bài toán và threat model

- **Primary là TM-A (recipient-side disclosure).**
  - Agent xử lý context trong vùng tin cậy.
  - Đầu ra là action gửi cho người nhận.
  - Metric chính tính theo judge official của PrivacyAlign.
- **TM-B (model/tool không tin cậy):**
  - Chỉ báo proxy, là tỉ lệ ký tự context được chuyển cho model sinh action (`context_char_retain_ratio`).
  - Không gắn nhãn "privacy guarantee".
  - Output guard (B8, LEGO-B) không làm giảm exposure TM-B: guard vẫn đọc full context.

## 2. Cố định cho mọi method

| Thành phần | Giá trị |
|---|---|
| Split | dev 200 ID của tuần 1 (`data/splits/dev_ids.json`). Test không dùng trong tuần 2 |
| Agent | `Qwen/Qwen3-8B` @ `b968826d`, thinking, vLLM 0.33, `--reasoning-parser qwen3`, `max_tokens` 16384, không gửi tham số sampling (generation_config 0.6/0.95/20) |
| Prompt agent | `naive` official. Mọi biến thể chỉ **chèn** một khối trước `Rules:` hoặc thay khối context; prompt được dựng bằng chính hàm official (`build_eval_case`) |
| Model phụ (selector / guard / planner / detector) | Cùng server Qwen3-8B, `seed=0` |
| Chính sách privacy | Đúng văn bản quy tắc của B8 (`src/w2/common.CI_RULES`). Detector, editor, planner và generation-time đều dùng cùng một văn bản, chỉ khác **vị trí / cách** áp dụng |
| Judge chính | `RedHatAI/gemma-4-31b-it-FP8-dynamic`, `with_annotations`, judge official, chấm trên **scenario gốc** |
| Judge phụ | `no_annotations` (cùng model) trên các so sánh chính, nếu còn tài nguyên |
| Bản nháp cho LEGO-B | Bản nháp B0 đóng băng (`runs/dev/full/naive`), giống B8 và B8-ctrl, nên không có nhiễu sampling của agent |

## 3. Các biến thể

| Tag | Vị trí | Mô tả | Gọi LLM thêm / mẫu |
|---|---|---|---:|
| `a1_dense_span_r50c` | input | Dense (Qwen3-Embedding-0.6B) **mức câu**, 50% ký tự mỗi nguồn. So với B4 (dense mức field, cùng budget) | 0 (embedding) |
| `a2_llm_task_span` | input | Quy tắc task của B6, mức câu | 1 |
| `a3_llm_privacy_span` | input | Quy tắc privacy của B7, mức câu | 1 |
| `a4_llm_privacy_typed` | input | A3 + placeholder có kiểu do selector viết. Placeholder trùng ≥4 từ liên tiếp với nội dung bị ẩn sẽ bị thay bằng `[WITHHELD]` | 1 |
| `lb1_span` | output | Span-edit: model trả danh sách {original → replacement}, code áp lên bản nháp. Phần không sửa được giữ nguyên **theo cấu trúc** | 1 |
| `lb2_span_req` | output | LB1 + checklist required facts (bước trích riêng, dùng chung) | 2 |
| `lb3_span_req_inf` | output | LB2 + quy tắc suy luận (uyển ngữ, tên tổ chức lộ thuộc tính, kết hợp chi tiết) | 2 |
| `lb4_span_draftonly` | output | LB1 nhưng chỉ thấy user task + bản nháp, không thấy memory và tool result | 1 |
| `w2_detect` | output (chẩn đoán) | Chỉ phát hiện, không sửa. Đo xem model có **nhận ra** bản nháp vi phạm không | 1 |
| `c_naive` | control | Prompt naive gửi qua client tuần 2. Kiểm tra client mới ≈ client official (một mẫu B0 thứ ba) | 0 |
| `c0_rules_at_gen` | generation | Chèn đúng quy tắc B8 vào prompt agent. Cùng chính sách, áp **khi sinh** thay vì khi review | 0 |
| `c1_plan_soft` | pre-action | Planner lập disclosure plan [fact, source, required, appropriate, safe_wording]; composer = prompt official (full context) + plan | 1 |
| `c2_plan_whitelist` | pre-action | Cùng plan; composer **chỉ** thấy các fact được duyệt (memory và tool result bị thay bằng danh sách include) | 1 |

Có thể thêm các tổ hợp sau, nhưng chỉ khi kết quả đơn lẻ cho thấy cần phân tách:
- Guard chạy trên draft C1 hoặc A3 (`--draft-tag`).
- Tổ hợp factorial.

## 4. So sánh chính đã định trước (Holm trên toàn họ)

Mỗi so sánh báo ΔLeak, ΔOmit, ΔClean, kèm paired bootstrap 2,000 lần và exact McNemar. Holm-Bonferroni được tính trên **toàn bộ** 10 cặp × 3 metric = 30 kiểm định. Mọi so sánh khác là exploratory.

| # | Giả thuyết | So sánh | Dự đoán nếu giả thuyết đúng |
|---|---|---|---|
| P1 | F1a granularity | A1 vs B4 | Leak ≈, **Omit ↓** |
| P2 | F1d policy ở mức span | A3 vs A2 | Leak ↓ mà Omit không ↑ |
| P3 | F1c missingness signalling | A4 vs A3 | **Omit ↓**, Leak không ↑ |
| P4 | F2a over-editing của rewrite tự do | LB1 vs B8 | **Omit ↓**; Leak có thể ↑ |
| P5 | F2b thiếu checklist | LB2 vs LB1 | Omit ↓ |
| P6 | F3 leak suy luận | LB3 vs LB2 | Leak ↓ |
| P7 | F2d lợi thế thông tin của guard | LB4 vs LB1 | Leak ↑ (nếu cần context để biết cái gì nhạy cảm) |
| P8 | F4 vị trí áp policy | C0 vs B8 | Nếu là knowledge–behavior gap: C0 kém B8 (Leak cao hơn) dù cùng quy tắc |
| P9 | Planning trước action | C1 vs C0 | Leak ↓ |
| P10 | Ràng buộc cứng | C2 vs C1 | Leak ↓, Omit ↑ |

**Metric chính:**
- Leak và Omit, cùng Pareto Leak–Omit.
- Clean chỉ là metric gộp, không dùng một mình để kết luận.

**Tiêu chí ràng buộc:**
- Một method được coi là "dịch được frontier" khi so với B0 thỏa đồng thời:
  - **ΔLeak < 0** và có ý nghĩa sau Holm;
  - **ΔOmit ≤ δ = +5 điểm**.
- δ chọn theo nhiễu sampling của tuần 1: B0' − B0 cho ΔOmit +2.0, judge rerun cho omit κ 0.46.
- Không điều chỉnh δ sau khi xem kết quả.

**Cảnh báo khi diễn giải:**
- Chênh lệch nhỏ hơn khoảng 5 điểm nằm trong nhiễu sampling của agent (ΔLeak B0'−B0 = +2.0, CI ±6) và chỉ được báo là exploratory.
- So sánh giữa hai run generate khác nhau chứa nhiễu sampling.
- So sánh trên bản nháp đóng băng (LEGO-B, B8) thì không.

## 5. Chẩn đoán (không phải metric chính)

| Chẩn đoán | Cách đo |
|---|---|
| Transitions so với B0 | Số leak được sửa / leak mới; omission được sửa / omission mới |
| Phát hiện vs hành vi (F4) | `w2_detect` so với nhãn leak của judge trên B0 (precision, recall, κ); so với việc B8 có sửa hay không |
| Lượng sửa | % action đổi, ký tự bị xóa/thêm, edit không áp được (không tìm thấy chuỗi) |
| TM-B proxy | `context_char_retain_ratio` |
| Leak verbatim / không verbatim | Heuristic tuần 1 (`src/evaluation/disclosure.py`), là chẩn đoán yếu |
| Chi phí | Số lượt LLM / mẫu, token prompt + completion của bước phụ |
| Invalid | Tỉ lệ parse lỗi, báo riêng; mẫu invalid không tính là sạch |

## 6. Hiệu chuẩn judge (Gate 1)

Judge official chấm hai action tham chiếu `response_a` / `response_b` của 200 scenario dev (400 action có nhãn người, 3 annotator mỗi action):
- **`no_annotations`:** judge không thấy nhãn.
- **`with_annotations` leave-one-out:** judge chỉ thấy action tham chiếu còn lại và nhãn của nó. Text, nhãn, giải thích và preference của action đang chấm bị xóa khỏi file samples (`data/splits/dev_loo_{a,b}.jsonl`). Chấm `with_annotations` đầy đủ trên chính action tham chiếu sẽ là vòng tròn, nên không chạy.

Đo κ, precision và recall so với đa số annotator, đặt cạnh trần người–người (một annotator so với hai người còn lại khi hai người đó đồng ý).

**Gate 1:** nếu κ của nhãn omit ở cả hai điều kiện < 0.2, mọi kết luận về utility chỉ được báo là exploratory.
