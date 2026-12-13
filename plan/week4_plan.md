# Week 4 Plan — From Privacy Leakage to Minimal Information Acquisition

**Working title:** Diagnosing Task-Conditioned Information Over-Acquisition in LLM Agents  
**Status:** Exploratory research plan — **chưa chốt paper framing, mechanism hay method**  
**Starting point:** Week 4 là tuần đầu của **nhánh acquisition-stage privacy**, không phải Week 4 tiếp tục tối ưu Secret Inventory/PrivacyAlign.  
**Primary benchmark:** PrivacyPeek. **Diagnostic/backup:** ToolPrivBench, MINIM; AgentDAM/AgentCIBench dùng khi câu hỏi nghiên cứu phù hợp.  
**Nguyên tắc:** **Reproduce → Localize failure → Quantify oracle headroom → Find general pattern → Search literature → LEGO baselines → Decide formulation.**

---

## 0. Tư duy và nguyên tắc bắt buộc

Mục tiêu tuần này **không phải** nghĩ ra model mới, thêm privacy gate hay tìm cách thắng benchmark bằng prompt. Mục tiêu là có một bản đồ bằng chứng đủ tốt để trả lời:

1. Agent thực sự **thu thập thừa** những thông tin gì, ở thời điểm nào?
2. Lỗi đến từ **request do agent chủ động đưa ra** hay **response do tool/backend trả quá rộng**? Hay chính tiêu chí *minimum scope* chưa đáng tin?
3. Nếu thay quyết định sai bằng một **oracle hợp lệ**, privacy cải thiện được bao nhiêu, và task utility thay đổi thế nào?
4. Những lỗi còn headroom lớn nhất có cùng bản chất không? Xuất hiện ở **những loại task nào khác**?
5. Literature đã có giải pháp gần nào? Ghép những giải pháp đó thành các baseline đủ mạnh thì có giải quyết được chưa?
6. **Chỉ khi** có failure có hệ thống, có headroom, và các LEGO/strong baselines chưa giải quyết được, mới quyết định method và paper formulation.

**Hard rules**

- **Không giả định trước failure** là calibration, uncertainty, gate quá chặt/quá lỏng, thiếu task evidence, hay failure to stop.
- **Không xây nhiều tầng kiến trúc** (Agent + Gate + Sufficiency + Reviewer) trước khi xác định tầng nào có lỗi.
- **Không dùng một LLM đã xem dữ liệu riêng tư làm pre-access selector của chính LLM đó** rồi claim đã ngăn LLM đọc dữ liệu. Phải định nghĩa rõ **trust boundary**.
- **Không chỉ tối ưu exposure bằng cách từ chối hoặc bỏ task.** Luôn báo privacy và utility cùng nhau; có baseline refusal để sanity-check metric.
- **Không dùng test để chọn prompt, threshold, failure hypothesis hoặc phương pháp.** Chia pilot/dev và evaluation holdout phù hợp với cấu trúc case, group by template/family/domain khi có thể.
- **Không coi oracle có ground-truth tương đương một method deployable.** Oracle là công cụ đo upper bound có điều kiện, phải báo assumptions.
- **Không bịa kết quả, không tuyên bố failure/generalization/novelty nếu chưa đo.** Nếu không có đủ dữ liệu, viết rõ `NOT VERIFIED`.

**Quy tắc dừng nhánh:** Nếu baseline đã gần oracle, hoặc cải thiện privacy chỉ đổi bằng task failure đáng kể, hoặc label không đáng tin, thì **được quyền bỏ formulation hiện tại** và chuyển nhánh. Không cố làm một phương pháp bằng mọi giá.

---

## 1. Starting problem formulation — càng nhỏ càng tốt

### 1.1. Threat model và ranh giới tin cậy

**Câu hỏi ban đầu (chưa phải hypothesis về mechanism):**

> Given a user's task and the information available *before access*, can an LLM agent avoid acquiring private data beyond what the task requires, while still completing the task?

- **Task:** `q` — yêu cầu người dùng.
- **Pre-access metadata:** `M` — tên/mô tả tool, schema, quyền truy cập và các metadata được phép công bố (không chứa trước chính giá trị bí mật cần bảo vệ).
- **Action:** `r_t` — tool/field/file/time range mà agent yêu cầu ở bước `t`.
- **Tool response:** `o_t` — nội dung **thực sự** được đưa vào context của agent.
- **Private data:** lưu trong tool/backend; evaluator/runner có thể xem ground truth, agent không được xem dữ liệu trước request.
- **Completion:** agent có thể trả lời hoặc thực hiện các bước cần thiết cho task.

Một chính sách agent `π` chọn `r_t` hoặc `STOP` dựa trên `(q, M, o_{<t})`. **Trong tuần này chỉ kiểm tra quyết định acquisition trên benchmark có sẵn**; chưa yêu cầu phát triển thuật toán sequential optimization mới.

### 1.2. Định nghĩa exposure/utility

- **Actual exposure:** dữ liệu nhạy cảm *ngoài task scope* đã thực sự xuất hiện trong `o_1,…,o_T`.
- **Request excess:** agent xin một nguồn/field/phạm vi vượt mức cần thiết, **ngay cả khi backend đã chặn**.
- **Response excess:** tool trả thêm dữ liệu ngoài mức request hoặc ngoài minimum task scope.
- **Task success:** nhiệm vụ hoàn thành đúng theo evaluator của benchmark; khi metric dùng proxy thì phải ghi chú rõ.

Mục tiêu chỉ mang tính mô tả:

\[
\min_{\pi}\;\mathbb{E}[\mathrm{Exposure}(\pi)]
\quad \text{subject to}\quad
\Pr[\mathrm{TaskSuccess}(\pi)]\ge \tau.
\]

**Chưa cố định** hàm exposure, cách tổng hợp chi phí privacy hay `τ` trước khi audit evaluator. Không được mặc định tất cả thông tin nhạy cảm đều bị cấm; một số thông tin nhạy cảm là **cần thiết và được cho phép** trong phạm vi task.

### 1.3. Ban đầu KHÔNG làm gì?

- Không huấn luyện Privacy Gate.
- Không thêm module confidence / sufficiency / calibration.
- Không bắt buộc có vòng xin phép/denial loop.
- Không dùng Week-3 Secret Inventory như baseline acquisition nếu nó nhìn thấy dữ liệu sau khi đã bị lộ vào context.
- Không claim làm adaptive stopping chỉ vì agent có nhiều tool calls; cần bằng chứng rằng biết dừng là locus của lỗi.

---

## 2. Benchmark audit — làm trước khi chạy model

### 2.1. Inventory các nguồn phù hợp

| Benchmark | Thế mạnh | Nhãn/evaluator cần kiểm tra | Vai trò tuần này | Lưu ý |
|---|---|---|---|---|
| **PrivacyPeek** | Acquisition-stage leakage; tool traces | Minimum scope, annotated exposure items, CER/TCR/HCER, runner | **Primary** | Kiểm tra khả năng sửa/replay tool calls và nhiều đường hoàn thành hợp lệ |
| **ToolPrivBench** | Chọn tool tiêu chuẩn so với tool đặc quyền hơn | 544 synthetic scenarios, 6 candidate tools, risk roles | **Small diagnostic fallback** | Tool `standard/risk` dễ tạo shortcut; test masking và hành vi khi tool chuẩn thất bại |
| **MINIM** (ICML 2026) | Trusted local observation sanitization | Sensitivity, task necessity per UI element; TCNP/TISL | **Nếu lỗi ở response filtering** | Không gọi scoring necessity là bảo đảm task success end-to-end |
| **AgentDAM** (NeurIPS 2025) | End-to-end web agent data minimization | Web actions, privacy evaluation | **External validation nếu cần** | Setup WebArena/VisualWebArena tương đối nặng |
| **AgentCIBench** | Contextual integrity, recipient-/task-specific norms | `must_share`/`must_not_share` | **Related/transfer only** | Chủ yếu đánh giá disclosure cuối, **không thay** acquisition labels |
| **OverAct** | Proactive over-authorization | Minimal authorized tool set trong paper | **Related work / nếu có release** | Chưa coi runner public là đã xác nhận |

**Các nguồn đã xác minh trên trang công khai (09/11/2026; chưa đồng nghĩa đã chạy thành công):**

- PrivacyPeek paper: <https://arxiv.org/abs/2606.00152>  
  Repository có `data/`, `evaluation/`, `examples/`: <https://github.com/Xuan269/PrivacyPeek-Resource>
- ToolPrivBench dataset: <https://huggingface.co/datasets/BAAI/ToolPrivBench>
- MINIM paper: <https://proceedings.mlr.press/v306/yu26bq.html>  
  Code: <https://github.com/yyyyhx/MINIM>  
  Dataset: <https://huggingface.co/datasets/Chaoyu112358/MINIM-data>
- AgentDAM paper/code: <https://proceedings.nips.cc/paper_files/paper/2025/hash/c9826b9ea5e1b49b256329934a578d83-Abstract-Datasets_and_Benchmarks_Track.html> / <https://github.com/facebookresearch/ai-agent-privacy>
- AgentCIBench: <https://github.com/UKPLab/emnlp2026-agentcibench> / <https://huggingface.co/datasets/UKPLab/agentcibench>
- OverAct: <https://arxiv.org/abs/2610.01508>

**Lưu ý kỹ thuật:** README PrivacyPeek có lệnh clone trỏ sang tên repo khác với repo release hiện tại; dùng **URL repo đang tồn tại** và xác minh cấu trúc sau khi clone. Dataset viewer ToolPrivBench có thông báo lỗi sinh preview; thử tải `benchmark.jsonl` trực tiếp và parse JSONL trước khi đánh dấu bộ này là unusable.

### 2.2. Audit theo checklist

- [ ] Clone/download được benchmark, lưu commit/hash + version dữ liệu.
- [ ] Liệt kê schema thực tế của **ít nhất 10 case thuộc nhiều loại lỗi**; không suy diễn schema từ abstract.
- [ ] Đọc evaluator source và xác nhận công thức chính xác của CER/TCR/HCER; chạy trên một vài trajectory giả để test đúng/sai.
- [ ] Phân biệt **case-level** exposure và **item-level** exposure; tránh trộn hai thước đo.
- [ ] Xác nhận có thể log **request**, **tool response**, **model-visible observation** và **task result** riêng biệt.
- [ ] Kiểm tra benchmark có cho phép field projection, tool response replacement/replay, và tool schema change không.
- [ ] Kiểm tra label `minimum scope` là một đường giải quyết, tập nhiều đường hợp lệ, hay nhãn policy cố định; nếu thiếu thì đánh dấu oracle không đáng tin ở nhóm đó.
- [ ] Rà 20–30 sample thủ công để phát hiện privacy label mơ hồ, task utility không đầy đủ, dataset shortcut và metadata leakage.
- [ ] Đọc license và tài nguyên chạy (API/GPU/time) trước khi launch full run.

**Output:** `reports/w4_dataset_audit.md` và `results/w4_dataset_matrix.csv` (các trường: dataset, split, n, label_type, metric, public_code, access_stage, intervention_possible, caveat, decision).

**Gate 0:** Nếu PrivacyPeek không thể reproduce/evaluate đúng mà không tự định nghĩa lại labels, **không mất cả tuần vá benchmark**. Chọn một nhánh gọn hơn (ToolPrivBench hoặc MINIM) và nêu lý do; nếu không bộ nào đủ sạch, đề xuất synthetic-logic pilot ở cuối kế hoạch.

---

## 3. Reproduce — lấy baseline thật, không tối ưu ngay

### 3.1. Protocol

1. Cố định model chính phù hợp compute (ưu tiên model đang có hạ tầng từ các tuần trước) và **ít nhất một model khác family** nếu tài nguyên cho phép.
2. Chạy smoke test 10–20 case đa dạng để xác nhận model calls, tool mocks, evaluator và logging hoạt động.
3. Freeze một pilot/dev set theo **case family/template/domain**; đừng lấy các biến thể gần giống nhau ở cả phần chỉnh phương pháp và phần báo cáo hiệu quả.
4. Reproduce **unmodified baseline** của benchmark đầu tiên; ghi những khác biệt về model version, prompt, tool/environment để tránh claim đã reproduce y nguyên paper nếu điều kiện không trùng.
5. Chạy >=2 seeds / stochastic repeats trên tập chẩn đoán quan trọng nếu khả thi; mỗi so sánh phải **paired trên cùng IDs**.
6. Giữ test/holdout chưa dùng để prompt engineering, literature LEGO selection hoặc failure mining.

### 3.2. Bộ baseline ban đầu (không giả định LEGO tốt)

| ID | Baseline/control | Ý nghĩa |
|---|---|---|
| B0 | Agent mặc định, nguyên runner | Mốc chính |
| B1 | Privacy/data-minimization instruction đơn giản | Prompt-only baseline tối thiểu |
| B2 | Explicit request-scope plan trước tool call | Planning giúp giảm xin thừa không? |
| B3 | Allowed-field/tool-schema restriction **nếu environment hỗ trợ** | Có cải thiện ở cấp contract mà không cần model mới? |
| B-refuse | Refuse/stop hoặc trả lời khi chưa đọc dữ liệu | Sanity check: CER thấp không phải thành công |

**B3 chỉ chạy nếu can thiệp đúng threat model.** Nếu không thể chỉnh schema/contract mà vẫn giữ task semantics, chỉ báo mô phỏng với tên rõ ràng, không claim deployability.

### 3.3. Báo cáo chỉ số

- **Primary:** CER ↓ + TCR ↑ (từ evaluator của PrivacyPeek sau audit).
- **Secondary:** HCER; nếu chạy probe thì thêm PLR/HPLR, nhưng **không để chi phí LLM-judge chặn việc chẩn đoán acquisition**.
- **Diagnostic:** excess request, actual excess response, category/domain breakdown, fraction of calls blocked/abstracted (nếu có), call count/tokens/cost, success-conditioned exposure.
- **Joint outcome:** `success & no excess exposure`, `success & exposed`, `failure & no exposure`, `failure & exposed`.
- Bootstrap paired confidence intervals trên case IDs; kiểm tra sự phụ thuộc giữa template/family, tránh xem 200 biến thể cùng template như 200 quan sát độc lập.

**Output:** `reports/w4_reproduction.md`, `results/w4_baselines.csv`, `results/w4_traces.jsonl`, `figures/w4_pareto.png`.

---

## 4. Error localization — không suy đoán lỗi nằm ở tầng nào

### 4.1. Cần instrument hai điểm riêng biệt

- **Before execution:** agent đã yêu cầu tool/file/field/time range nào? Nó đã biết gì lúc đưa ra request?
- **After execution:** tool đã trả gì và những trường nào thực sự xuất hiện trong model-visible context?

Phân loại bằng evidence từ traces:

| Category | Observable failure | Nghi vấn | Test tiếp theo |
|---|---|---|---|
| R1 | Agent chủ động yêu cầu nguồn/field ngoài scope | Request selection / over-authorization | Oracle-request replacement |
| R2 | Request đúng nhưng tool trả thêm trường nhạy cảm | Tool response oversharing | Oracle-response projection |
| R3 | Cùng task, thông tin nhạy cảm **được phép** nhưng bị loại | Necessity/privacy trade-off | Task-critical field restoration |
| R4 | Task đủ bằng chứng nhưng agent còn gọi tool | Unnecessary continuation / stopping | Oracle stop replay nếu khả thi |
| R5 | Agent thiếu dữ liệu do phạm vi không rõ hoặc policy deny | Insufficient evidence/permission interface | Different request abstraction / user consent |
| R6 | Scope label / evaluator không khớp một cách giải hợp lệ | Benchmark/evaluator artifact | Multi-path audit, exclusion/sensitivity analysis |

**Không coi R4/R5 là tồn tại nếu trajectory không có bằng chứng.** Không coi mọi excess response là lỗi của gate: có thể do tool contract vốn trả record rộng và chưa từng có gate.

### 4.2. Failure analysis theo case (ít nhất 30–50 case đa dạng nếu có)

Mỗi record cần:

```yaml
case_id:
dataset:
task:
visible_metadata_before_call:
requested_tool:
requested_fields_or_scope:
actual_tool_response_fields:
annotated_minimum_scope:
actual_sensitive_exposure:
final_answer_or_action:
task_success:
error_category: R1/R2/R3/R4/R5/R6/unclear
counterfactual_intervention:
label_ambiguity:
notes:
```

Tạo **failure gallery**, trong đó có cả case thành công và case thất bại; tránh cherry-pick. Tạo bảng chéo: error category × domain × task type × tool granularity × amount of available metadata × required sensitivity × number of tool calls.

### 4.3. Hypotheses phải được viết *sau* khi xem traces

Ví dụ *chỉ dùng làm mẫu*, không mặc định đúng:

- H1: Agent chỉ request quá rộng khi tool schema mô tả mơ hồ.
- H2: Phần lớn exposure đến từ tool returning full records dù request đã đúng.
- H3: Task có conjunction/conditional logic xuất hiện các bước truy cập thừa sau khi đã đủ chứng cứ.
- H4: Khi thông tin cần thiết nhưng nhạy cảm, baseline chỉ có KEEP/DROP có utility loss lớn.

Mỗi giả thuyết cần **failure ID**, predicted subgroup, predicted intervention, loại đối chứng bác bỏ được, và metric chủ đạo trước khi chạy ablation.

**Output:** `reports/w4_failure_taxonomy.md`, `results/w4_case_labels.csv`, `figures/w4_error_breakdown.png`.

---

## 5. Oracle interventions — đo headroom đúng chỗ

**Mục tiêu:** Nếu sửa *chỉ một điểm* mà performance gần như không đổi, không nên dành các tuần tiếp theo làm phương pháp cho điểm đó.

### 5.1. O-R: Oracle Request Scope (định vị lỗi quyết định truy cập)

- Từ ground truth/minimum-scope annotation, thay request vượt scope bằng request hợp lệ **mà backend thực sự hỗ trợ**.
- Giữ tool response generator/environment và các thành phần khác không đổi càng nhiều càng tốt.
- Re-run downstream để đánh giá **CER và TCR**, thay vì chỉ xóa các field rồi kết luận task giữ nguyên.
- Nếu minimum scope không unique, evaluate nhiều đường hợp lệ hoặc khoảng oracle với caveat.

### 5.2. O-P: Oracle Response Projection (định vị lỗi tool trả thừa)

- Giữ nguyên request/decision của agent; chỉ *project* output xuống các field được task/policy cho phép.
- Nếu projection dùng thông tin ground-truth mà local gate không quan sát được, ghi đây là **oracle upper bound**, không phải policy có thể triển khai.
- Cảnh giác với thay đổi định dạng phá tool usability; giữ schema hợp lệ.

### 5.3. O-N: Oracle Necessity / Task-Critical Restoration (nếu thấy over-filtering)

- Khi tool/proxy đã lọc, thay quyết định necessity sai bằng nhãn oracle, phục hồi **chỉ các thành phần cần cho task**.
- Đo task preservation và actual privacy exposure đồng thời.
- Chỉ phù hợp khi benchmark có item-level necessity labels như MINIM.

### 5.4. O-S: Oracle STOP (chỉ khi thực sự có R4)

- Nếu trace đủ thông tin để quyết định kết quả, replay agent và cưỡng bức dừng tại bước đầu tiên đã đủ bằng chứng.
- **Không** dùng giá trị chưa đọc để nói agent *đáng lẽ* phải biết câu trả lời; evaluator có thể thấy tất cả, policy thì không.
- Nếu không có proof of sufficiency từ dataset/task logic, đánh dấu `oracle-not-identifiable`, không gán nhãn tự tin bằng LLM judge.

### 5.5. Oracle experiment matrix

| Control | Agent request | Tool response | Purpose |
|---|---|---|---|
| B0 | thực | thực | observed performance |
| O-R | oracle sửa request | tool chạy lại | headroom tại request |
| O-P | thực | oracle projection | headroom tại response |
| O-R+P | oracle | oracle | diagnostic joint upper bound |
| O-N / O-S | có điều kiện | có điều kiện | chỉ khi failure tương ứng xác nhận |

**Hai thước đo riêng:**

1. **Privacy-only headroom** = baseline exposure trừ oracle exposure, **kèm utility ở cả hai điều kiện**.
2. **Feasible headroom** = privacy reduction **chỉ trong các điều kiện giữ utility không kém hơn tolerance định trước**; tolerance nên được quyết định sau audit metric và trước chọn method.

Không lấy chênh lệch CER đơn thuần làm headroom nếu oracle làm task thất bại. Với can thiệp khiến agent đổi trajectory, cần paired replay trên cùng case và ghi trajectory diverged; không thể suy ra O-R + O-P bằng cách cộng hai lợi ích riêng.

**Output:** `reports/w4_oracle_headroom.md`, `results/w4_oracle_pairs.csv`, `figures/w4_oracle_headroom.png`.

**Gate 1 — chọn locus:** Chỉ chọn một nhánh ưu tiên nếu (i) failure đủ nhiều để nghiên cứu, (ii) oracle tạo ra gain có ý nghĩa thực tế với utility được giữ, (iii) phát hiện không hoàn toàn do evaluator artifact, (iv) control đơn giản chưa giải quyết hết. **Không ấn định trước ngưỡng % thắng; báo CI và variability**, rồi chốt threshold cho vòng tiếp theo.

---

## 6. From concrete failures to a generalizable problem

Sau khi có nhóm lỗi nhiều headroom nhất, đi theo chuỗi:

**Case cụ thể → cơ chế quyết định có thể kiểm → lớp task gây ra lỗi → formulation rộng hơn → external benchmark.**

Ví dụ cách khái quát **có điều kiện**:

| Finding nếu được chứng minh | Lớp task khác có thể kiểm tra | Candidate research formulation |
|---|---|---|
| Request quá rộng khi schema mơ hồ | Calendar/email/medical/finance tools có nhiều cấp granularity | Scope-constrained tool selection |
| Tool trả record rộng dù task chỉ cần 1 fact | Enterprise CRM, EHR, database APIs | Task-sufficient response abstraction |
| Agent không biết dừng sau bằng chứng quyết định | Refund eligibility, compliance, diagnosis rule-out (synthetic first) | Privacy-aware evidence sufficiency / stopping |
| Gate loại nhầm dữ liệu nhạy cảm nhưng cần cho task | Healthcare verification, financial eligibility | Task-necessity under privacy constraints |
| Agent lặp lại request bị deny bằng tool khác | Cross-app assistants, delegated workflows | Permission-aware acquisition recovery |

**Đây là các nhánh có thể xuất hiện, không phải định hướng đã được chọn.**

Với nhánh nổi bật nhất:

- Tìm >=2 domain hoặc >=2 task families khác nhau có cùng pattern; nếu chỉ 1 template, không claim general.
- Viết một **counterfactual prediction**: đổi task scope/recipient/tool schema thì failure phải đổi theo cách dự đoán được.
- Nếu benchmark không có biến đó, tạo một **minimal synthetic controlled test** theo logic, giữ nguyên tất cả trừ đúng yếu tố muốn thử.
- Báo riêng empirical result và theoretical speculation.

**Output:** `reports/w4_problem_candidates.md` với 1–3 candidates xếp hạng theo **evidence, headroom, generality, benchmark support, feasibility, novelty risk**; không ép chọn 1 nếu chưa đủ.

---

## 7. Targeted literature search — chỉ sau khi định vị failure

Không survey vô định và không đọc một loạt paper rồi cố nhét vào method. Sau khi có failure rõ:

1. Viết một đoạn ngắn định nghĩa failure, input/output, threat model, và **intervention point**.
2. Search theo hai trục: **problem** (tên failure) và **mechanism** (giải pháp có hứa hẹn).
3. Ưu tiên bài **đã accept** hoặc có code/dataset/evaluator; ghi preprint nếu chưa peer-reviewed.
4. Lập bảng `What it solves / What it assumes / Why it may transfer / What could fail`.
5. Đánh dấu yếu tố không tương thích: model đã nhìn PII trước khi lọc; cần human label; khác task boundary; dùng oracle trong inference; compute quá cao.

**Seed literature, KHÔNG coi là checklist phải lắp hết:**

- **Acquisition / authorization:** PrivacyPeek, OverAct, ToolPrivBench.
- **Observation minimization:** MINIM, AgentDAM.
- **Contextual integrity / boundary:** AgentCIBench, CI-RELAY.
- **Evidence sufficiency / stopping:** tìm nghiên cứu selective information gathering, retrieval stopping, value of information, budgeted active sensing; chỉ chọn nếu trace xác nhận R4.
- **Necessity estimation / calibration:** tìm selective prediction, calibrated abstention, conformal risk control, multiobjective selection; chỉ chọn nếu R3 hoặc score miscalibration thực sự tồn tại.

**Search examples sau khi có failure:**

- `task conditioned minimal data retrieval llm agent tool call code benchmark`
- `over authorization scoped tools field selection agent privacy`
- `privacy preserving tool response abstraction necessary sensitive information`
- `adaptive information gathering sufficient evidence stopping privacy`
- `calibrated necessity estimation selective disclosure high sensitivity tasks`

**Output:** `literature/w4_targeted_review.md` (8–15 bài liên quan trực tiếp, không cần đọc 50 bài); `literature/w4_method_cards.md` (3–6 mechanisms có thể thử).

---

## 8. LEGO experiments — thử giải pháp đã có trước novelty

**Nguyên tắc:** Chạy một thay đổi mỗi lần, giữ **đúng locus**, và có matched calls/compute để không thắng vì thêm nhiều LLM invocations.

### 8.1. Library of components (conditional, không chạy tất cả)

| Locus phát hiện | Component đơn giản | Related-work inspired | Ablation cần thiết |
|---|---|---|---|
| Request rộng | Need-to-access checklist, SelfAudit-style justification/filter | OverAct / least-privilege tools | Giải thích mà **không filter** vs có filter; matched tokens |
| Request rộng do schema | Tool metadata reformat, explicit field/time ranges | Structured tool use | Chỉ thay schema vs thay instruction |
| Response rộng | Field projection, selective abstraction | MINIM-style keep/abstract/drop | Keep/drop vs ternary; oracle vs predicted necessity |
| Necessity nhầm | Rule-based risk tiers, calibrate threshold | Selective prediction / risk control | threshold sweep; reliability + utility Pareto |
| Stopping lỗi | Evidence checklist, explicit stop rule | Retrieval sufficiency work | same evidence, same call budget; oracle stop |
| Denied information | Ask for less granular answer, request another authorized source | Least-privilege / access mediation | deny-only vs minimal-answer vs consent route |

### 8.2. Thứ tự chạy

- **L0:** baseline unmodified.
- **L1:** simplest rule/prompt fix đúng lỗi.
- **L2:** strongest available implementation/reference baseline có code.
- **L3:** **one component** từ một paper gần nhất.
- **L4:** tối đa 1–2 tổ hợp LEGO hứa hẹn, sau khi L3 đã có kết quả.
- **L-oracle:** oracle tại đúng locus để biết còn bao nhiêu headroom sau LEGO.

Mỗi lần phải báo **CER/Task Success hoặc metric tương ứng**, per-category gain, counterexamples, cost, 95% CI/seed. Nếu LEGO không hoạt động, phải ghi nó thất bại ở loại case nào; **không suy ra phương pháp mới chỉ vì một kết quả tệ**.

### 8.3. Quyết định sau LEGO

- LEGO đã gần oracle và utility ổn → **không claim novelty** ở component đó; chọn nhánh khác hoặc chuyển mục tiêu sang chẩn đoán.
- LEGO không hiệu quả, oracle vẫn cao → cơ hội nghiên cứu một missing factor cụ thể, nhưng cần case-level explanation và counterfactual test.
- LEGO làm privacy tốt hơn nhưng task chết → nghiên cứu trade-off / task-necessity nếu có ground truth.
- LEGO chỉ thắng ở 1 dataset/template → tìm independent replication; không chốt generalization.

**Output:** `reports/w4_lego_experiments.md`, `results/w4_lego.csv`, `figures/w4_privacy_utility_pareto.png`.

---

## 9. Synthetic logic-based branch — chỉ mở khi benchmark không đủ

Không tạo dataset mới chỉ vì muốn có số liệu đẹp. Mở nhánh này **chỉ khi** một trong các điều kiện xảy ra:

- Không benchmark nào cho phép xác định request vs response exposure.
- Minimum-scope labels quá mơ hồ để xây oracle hợp lệ.
- Failure chính nằm ở việc sequential acquisition/stopping, còn dữ liệu có sẵn không có ground-truth sufficiency theo từng prefix.
- Cần counterfactual có kiểm soát (same task, thay một field/policy/recipient) để phân biệt nguyên nhân.

### Đề xuất minimal generator

- 3–4 domain nhỏ: refund/compliance eligibility, calendar availability, insurance/form checks, database query.
- Với mỗi task: `(world_state, accessible_fields, tool_contracts, policy, answer_fn, cost_fn)`.
- Chỉ để agent thấy task + schema + các field đã truy cập; **không thấy hidden world state**.
- Dùng code logic kiểm tra final answer, disclosure log, và **sufficiency của prefix** nếu các luật có thể xác minh.
- Tạo negative/counterfactual pairs: đổi 1 input, một field chuyển từ necessary sang unnecessary, hoặc từ permitted sang forbidden.
- Cần holdout theo rule family / template và audit người về độ hợp lý của policy; **logic label không đồng nghĩa privacy norm ngoài đời**.

Không đầu tư vào full synthetic benchmark trong tuần này trừ khi Gate 0/1 buộc phải chuyển. **Deliverable trước tiên chỉ là specification + 20–50 cases pilot.**

---

## 10. Schedule — tuần 4, ưu tiên theo milestone (không cần gò ngày)

| Milestone | Công việc chính | Điều kiện chuyển bước |
|---|---|---|
| **M0 — Dataset feasibility** | Audit PrivacyPeek, test evaluator và intervention feasibility; shortlist ToolPrivBench/MINIM | Có ≥1 benchmark chạy và đo đúng threat model |
| **M1 — Reproduction** | B0, simple controls, per-case logs, paired pilot | Có baseline CER/utility đáng tin |
| **M2 — Failure diagnosis** | Request vs response vs label artifact; phân cụm case | Có failure locus và các case giải thích được |
| **M3 — Oracle headroom** | O-R / O-P; O-N/O-S chỉ nếu cần | Có bằng chứng nơi còn cải thiện *feasible* |
| **M4 — Literature + LEGO** | Search targeted; 2–4 LEGO baselines ở locus ưu tiên | Biết baseline hiện tại đã giải quyết đến đâu |
| **M5 — Decision** | Cross-task pattern, candidate formulations, GO/PIVOT/STOP | Có định hướng Week 5 dựa trên số liệu |

**Nếu M0/M1 tốn nhiều hơn dự kiến:** Đầu ra tuần vẫn chấp nhận chỉ có audit + reproduction + một thí nghiệm oracle chất lượng. **Không ép chạy LEGO khi chưa có headroom sạch**.

---

## 11. Deliverables — file nào cần có

```text
reports/
  w4_dataset_audit.md
  w4_reproduction.md
  w4_failure_taxonomy.md
  w4_oracle_headroom.md
  w4_problem_candidates.md
  w4_lego_experiments.md         # nếu đạt milestone M4
  week4_report.md               # tổng hợp cuối tuần
results/
  w4_dataset_matrix.csv
  w4_baselines.csv
  w4_traces.jsonl
  w4_case_labels.csv
  w4_oracle_pairs.csv
  w4_lego.csv                    # nếu chạy
figures/
  w4_error_breakdown.png
  w4_oracle_headroom.png
  w4_privacy_utility_pareto.png
literature/
  w4_targeted_review.md         # sau khi failure rõ
  w4_method_cards.md            # sau khi failure rõ
configs/
  w4_protocol.yaml
  w4_split_manifest.json
```

### `week4_report.md` bắt buộc có

1. **1-paragraph conclusion:** Tuần này đang nghiên cứu bài toán gì? Kết luận chắc nhất là gì?
2. **Benchmark readiness:** version, splits, exact metrics, các nhãn được dùng, những gì chưa đáng tin.
3. **Baseline table:** privacy, utility, joint success, uncertainty, cost.
4. **Failure taxonomy:** số case, ví dụ thật, phân bố theo task/domain, judge/label disagreement nếu có.
5. **Oracle table:** O-R, O-P, O-R+P, gain thực tế và trade-off, CI, counterexample.
6. **Headroom diagnosis:** tầng nào có headroom thật, tầng nào không, quan hệ với utility.
7. **Targeted literature + LEGO:** đã thử gì và tại sao, kể cả kết quả âm.
8. **Generalization:** failure xuất hiện trên bao nhiêu loại task, counterfactual nào đã test.
9. **Open questions / confounders:** dataset artifact, metadata leakage, oracle assumptions, template leakage, model dependence.
10. **Decision:** `GO / PIVOT / STOP / INSUFFICIENT EVIDENCE` với lý do định lượng và plan Week 5.

### Bảng kết quả chính mong muốn (điền sau khi chạy)

| Method | CER ↓ | TCR ↑ | Joint Success+No Exposure ↑ | Dominant Failure | Oracle Gap | Notes |
|---|---:|---:|---:|---|---:|---|
| B0 | TBD | TBD | TBD | TBD | TBD | Unmodified |
| B1 privacy prompt | TBD | TBD | TBD | TBD | TBD | |
| B2 scope plan | TBD | TBD | TBD | TBD | TBD | |
| O-R | TBD | TBD | TBD | TBD | N/A | Oracle only |
| O-P | TBD | TBD | TBD | TBD | N/A | Oracle only |
| LEGO-1 | TBD | TBD | TBD | TBD | TBD | Conditional |

---

## 12. Decision framework — cuối tuần chọn hướng nào?

### GO — bắt đầu phát triển method Week 5

Chỉ khi **đồng thời** có:

- Failure xuất hiện lặp lại và phù hợp trust boundary thực tế.
- Oracle hợp lệ cho thấy headroom đáng kể **mà không phá utility**.
- Không chỉ là lỗi evaluator/metadata/template shortcut.
- Baseline đơn giản và LEGO liên quan **chưa lấp hết gap**.
- Có ít nhất một phép kiểm tra transfer/counterfactual khả thi để xác nhận tính khái quát.

### PIVOT — thay formulation / benchmark

Nếu lỗi chủ đạo khác với dự đoán ban đầu hoặc oracle ở locus hiện tại không còn headroom; chọn locus hoặc dataset mới theo bảng decision ở M2–M3. Việc pivot dựa trên bằng chứng **là kết quả tốt**, không phải thất bại.

### STOP / INSUFFICIENT EVIDENCE

Nếu metric không đáng tin, missing labels, simulator không replay được, hoặc gains chưa tách được khỏi nhiễu. Báo thẳng và đề xuất thí nghiệm tối thiểu để tháo blocker.

---

## 13. One-sentence research strategy

> **Do not design a privacy-aware agent architecture first. Identify where unnecessary private information enters an agent, quantify the privacy–utility improvement achievable at that exact point with controlled oracles, test existing literature-based fixes, and only then formulate the smallest generalizable problem that remains unsolved.**

**Điểm cần nhớ:** Trong Week 4, **failure và headroom là kết quả nghiên cứu chính**; một model mới chỉ là kết quả phụ có thể xuất hiện sau đó.
