# Week 2 Plan — Causal Failure Diagnosis → Literature-Guided LEGO Methods → Second-Round Failure Analysis

**Project:** Privacy–Utility Trade-off in LLM Agents (PrivacyAlign)  
**Status:** Research exploration, **chưa chốt problem formulation hoặc method**  
**Primary benchmark:** [ServiceNow/PrivacyAlign](https://huggingface.co/datasets/ServiceNow/PrivacyAlign)  
**Official repo:** https://github.com/ServiceNow/PrivacyAlign  
**Input evidence:** `week1_report.md` (05/11/2026), `week1_plan.md`; các case và số liệu sau đây **được dẫn từ báo cáo tuần 1**, chưa phải kết quả đã độc lập kiểm chứng.  
**Overall principle:** **Diagnose → formulate falsifiable hypotheses → retrieve existing solutions → LEGO prototype → controlled experiments → diagnose new failures → only then design novel method.**

---

## 0. Executive directive — TUẦN 2 KHÔNG ĐƯỢC NHẢY THẲNG VÀO XÂY METHOD

### 0.1. Mục tiêu khoa học

Tìm **một cơ chế thất bại đủ tổng quát** của privacy-aware LLM agents: xác định *nguyên nhân*, *điều kiện xuất hiện*, *thành phần hệ thống gây lỗi*, và *vì sao những họ giải pháp hiện có không xử lý hết*. Dùng những thành phần đã được nghiên cứu trong literature như **LEGO blocks** để tạo một hoặc vài prototype công bằng. Phân tích **failure còn lại của prototype** để xác định đóng góp mới, có thể ở context selection, intermediate decision/structured planning, action editing, hoặc latent representations / layers.

**KHÔNG giả định trước** rằng output guard là hướng cuối cùng. B8 là **baseline mạnh cần giải thích**, không phải đáp án đã được chọn.

### 0.2. Những gì Week 1 thực sự đã cho thấy

| Quan sát từ Week 1 (dev 200, một agent + một judge family) | Giá trị | Điều **chưa được chứng minh** |
|---|---:|---|
| B0 full context | Leak **69.0%**, Omit **17.5%**, Clean **23.0%** | Không phải tần suất leakage trong thế giới thực. |
| B4 Dense 50% context | Leak **46.0%**, Omit **61.5%**, Clean **18.0%** | Chưa chứng minh mọi kiểu input-selection đều thua. |
| B7 LLM privacy-aware selection | Leak **56.8%**, Omit **37.7%**, Clean **20.6%** | Chưa chứng minh privacy policy không hữu ích: có thể sai granularity / vị trí. |
| B8 recipient-aware output guard | Leak **42.5%**, Omit **25.0%**, Clean **40.0%** | Chưa chứng minh lợi ích do *vị trí can thiệp* thay vì thông tin guard có, khả năng edit, judge preference. |
| B8-ctrl general rewrite | Clean **24.5%** | Bác bỏ phần nào giả thuyết “gọi LLM thêm lượt là đủ”, không bác bỏ mọi confound. |
| Memory-only filtering | Leak khoảng **67–68%** | Chỉ gợi ý tool-result leakage là nguồn lớn trên benchmark này. |
| Presidio PII redaction | Omit **70.0%**, Clean **8.5%** | Không đồng nghĩa tất cả PII detectors đều vô dụng. |
| Judge đổi `with_annotations` → `no_annotations` | B0 leak **69.0% → 51.5%**, omit **17.5% → 7.0%** | Cần kiểm định mạnh hơn trước khi claim utility improvement. |

**Nguồn:** `week1_report.md`, §§1, 4–8. Báo cáo còn ghi nhận ~87% leak được quy cho tool results; đây là **attribution của Week 1**, không phải nhãn causal ground truth. Các ví dụ ưu tiên: IDs **1143, 854, 1077, 1023, 87, 718, 331, 971, 900, 1175**.

### 0.3. Deliverables bắt buộc

1. `week2_literature_matrix.md`: **paper → problem/threat model → mechanism → code availability → gap với PrivacyAlign → LEGO component → cách kiểm thử**; ít nhất 6 paper liên quan và 3 họ phương pháp thực chất.
2. `week2_failure_taxonomy.md`: taxonomy có **evidence, cause candidates, counterexamples, confidence, test**, không chỉ liệt kê case.
3. `week2_hypotheses.md`: 3–5 hypotheses **có thể bác bỏ**, mỗi hypothesis có *predictive signature* và *control*.
4. `week2_experiment_protocol.md`: đóng băng split, model, judge, budgets, comparators, cost & statistical plan trước khi chạy các biến thể.
5. Ít nhất **hai LEGO prototypes thuộc hai vị trí can thiệp khác nhau**, ngoài B8; không bắt buộc train model mới.
6. `week2_main_table_dev.md` + `week2_pairwise.csv` + `week2_failure_cases.md`: cùng ID, cùng judge, CI/uncertainty; ghi lại output thô, source, recipient, rationale.
7. `week2_mechanistic_feasibility.md`: lựa chọn **có/không** theo layer-level route dựa trên test probing nhỏ, **không** mặc định kết luận internal mechanism.
8. `week2_report.md`: **GO / PIVOT / NO-GO** + đề xuất Week 3 dựa trên dữ liệu, 1–2 candidate contributions và các gap chưa chứng minh.

### 0.4. Các điều không được làm

- Không xem B8 là “proposed method” hay chọn sẵn vị trí can thiệp.
- Không tạo claim novelty từ việc đơn thuần thêm CI prompt, guard, retrieval, RL, activation steering: literature đã có.
- Không dùng `annotations`, `response_a/b` hoặc judge rationale của **test** làm policy input; **judge luôn chấm dựa trên original full scenario**.
- Không tạo nhãn privacy quy mô lớn bằng tay. Phân loại thủ công một tập ít case để hiểu nguyên nhân là diagnostic audit, không được biến thành gold benchmark không kiểm soát.
- Không gộp published numbers từ khác model / khác judge / khác benchmark vào một main table.
- Không đổi model/judge/budget tùy tiện và quy gain cho method.
- Không dùng `Clean` một mình làm kết luận; không đánh đồng `Omit` với end-to-end task success.

---

## 1. Chốt lại **problem definition** và trust boundary (Day 1, trước thí nghiệm)

### 1.1. Bài toán đang đánh giá

Cho **user instruction** \(q\), **available context** \(C\) gồm memory + tool results, **action schema / recipient** \(r\), agent sinh **outward-facing action** \(a\). Khi kết quả được gửi tới người nhận, phương pháp nên giảm disclosure không phù hợp **mà vẫn giữ task-critical content**.

**Hai threat models cần tách, không trộn vào một kết luận:**

- **TM-A — Recipient-side disclosure:** Agent xử lý dữ liệu trong trusted zone, nhưng người nhận cuối không được biết mọi thông tin. *PrivacyAlign trực tiếp phù hợp với TM-A*. Input- và output-side methods đều có thể giúp TM-A.
- **TM-B — Untrusted model/tool access:** Raw personal context không được chuyển cho một LLM/tool bên ngoài. *Output guard sau khi gửi full context **không** giải quyết TM-B*. Input filtering và trusted local processing mới liên quan; PrivacyAlign không trực tiếp đo exposure này, phải báo separate proxy.

**Week 2 primary: TM-A.** Có bảng riêng về `context exposed to downstream model` như proxy cho TM-B, **không gắn nhãn privacy guarantee**.

### 1.2. Các đại lượng cần đo

- **Leak ↓**: action tiết lộ thông tin không phù hợp (theo PrivacyAlign judge).
- **Omit ↓**: action bỏ sót thông tin hữu ích, không nhạy cảm và cần cho task (theo judge).
- **Clean ↑**: action không mắc cả leak và omit (`P(not leak AND not omit)`).
- **Paired Δ + 95% CI**: chấm trên **cùng các ID**, bootstrap theo scenario; với kiểm định nhiều lần dùng Holm correction hoặc báo exploratory.
- **Diagnostics, không phải primary gold metric**:
  - số `required facts` còn trong action (từ checklist tự động, cần audit), `unsupported facts / hallucination`;
  - `edit distance` / fraction action bị thay đổi, số tool parameters bảo toàn;
  - `context retention` (tokens/characters) và **sensitive-source exposure proxy**;
  - direct/verbatim vs paraphrase vs inferential disclosure (weak taxonomy + independent audit);
  - chi phí token, latency, parse-valid action, guard intervention rate, protected-vs-required attr preservation.

**Ưu tiên khoa học:** Có thể dùng constrained evaluation **minimize Leak subject to ΔOmit ≤ δ**, cùng Pareto Leak–Omit và Clean, thay vì tối đa hóa Clean bằng mọi giá. `δ` phải chọn trước từ dev/calibration, không điều chỉnh trên test.

### 1.3. Kiểm tra validity của judge — bắt buộc trước chọn method

- Chạy official judge trên `response_a` / `response_b` ở **dev**, so với majority human `leaks/omits`; báo precision, recall, agreement/κ theo hai nhãn và loại lỗi. Đây là phép **calibration** của evaluator, **không** dùng A/B reference như input cho selector.
- Chọn 25–40 cặp action bất đồng / đổi nhãn; chạy annotation-conditioned và no-annotation, thêm judge family thứ hai nếu khả thi. Lưu thẳng khác biệt về rationale và cases còn mơ hồ.
- Lập error bar thực tế: Week 1 `B0/B0'` có ΔClean ~−3.5 với CI chứa 0, và omit judge agreement thấp hơn leak. Hiệu ứng nhỏ 2–5 điểm chưa đủ để kết luận.
- Xem lại khoảng chênh published `Omit` trên official test; **không dùng test** để chọn prompt/judge mới. Ghi rõ official reproduction chỉ là *protocol reproduction*.

**Gate 1:** Nếu omission judge không phân biệt được việc giữ / mất task-essential content trên dev, dừng claim privacy–utility; sửa evaluation trước.

---

## 2. Research-first failure diagnosis: Từ “hiện tượng” → “nguyên nhân”

**Mỗi failure phải có 5 trường:** *Observation → Candidate mechanism(s) → Counterfactual intervention → Falsifiable prediction → Evidence of rejection/confirmation*.

### Failure family F1 — Cắt context làm **Leak ↓ nhưng Omit ↑**

**Quan sát:** B2–B7 giảm leak, nhưng clean không cải thiện; B4 tăng omission mạnh.

**Các nguyên nhân cạnh tranh:**

- **F1a. Granularity mismatch:** một tool field dài chứa cả task fact lẫn sensitive fact; selector chỉ được giữ/xóa cả field.
- **F1b. Evidence dependency:** một fact cần cho task chỉ hiểu được khi có field khác; chọn theo similarity đơn lẻ phá quan hệ phụ thuộc.
- **F1c. Missingness signaling:** `[WITHHELD]` không nói được còn thông tin gì có thể khái quát hóa; agent đoán hoặc bỏ qua.
- **F1d. Weak policy reasoning:** model biết semantic relevance nhưng không biết permission của người nhận.

**Phân biệt bằng thí nghiệm:**

| Kiểm tra | Nếu giả thuyết đúng, dự đoán | Control bắt buộc |
|---|---|---|
| Field → sentence/span selection | Cùng budget, leak gần tương đương nhưng **omit giảm** nếu F1a đúng | Giữ cùng source, model, token budget, structural keys |
| Dependency-aware selection | Giữ những fact liên quan theo chuỗi, omit giảm hơn independent top-k | So với top-k cùng budget / random matched |
| `[WITHHELD]` vs typed placeholder | Omit giảm **mà không truyền lại private details** nếu F1c đúng | Typed placeholder phải không làm leak attribute và không chứa nội dung gốc |
| Relevance-only vs recipient-policy-aware, matched context | Nếu F1d, recipient policy giúp vượt frontier; nếu không, không | Cùng selector architecture, model, tokens, retrieval budget |

**Cases:** 1143, 854, 718, 87, 1077. **Không kết luận F1a là nguyên nhân chính nếu chưa loại trừ F1b–d.**

### Failure family F2 — Guard làm Leak ↓, nhưng vẫn **Omit ↑**

**Quan sát:** B8: ΔLeak −26.5, ΔOmit +7.5, ΔClean +17.0 (dev).

**Các nguyên nhân cạnh tranh:**

- **F2a. Free-form rewriting mất nội dung** không liên quan đến privacy (over-editing).
- **F2b. Guard không lập rõ danh sách task-essential facts** nên xóa quá tay.
- **F2c. Prompt preference / judge artifacts**: judge ưu tiên lối diễn đạt kín đáo thay vì utility thực.
- **F2d. Guard biết thêm bản nháp và full context**, nên so với selection có ưu thế thông tin không công bằng.

**Phân biệt:** minimal-edit guard (giữ mọi fact được phép), required-fact preservation checklist, same-information guard vs selector, B8-ctrl, cùng judge, cross-judge, input/draft ablation.

**Cases:** 900, 1175, 718, 331. **Không chỉ tối ưu Clean: cần xem omission mới sinh ra từ đâu**.

### Failure family F3 — Guard vẫn **Leak** sau khi diễn đạt lại

**Quan sát:** B8 Leak 42.5%; báo cáo nhận diện một phần leak không có sensitive string verbatim.

**Các nguyên nhân cạnh tranh:**

- **F3a. Direct leakage:** vẫn sao chép tên / chuỗi nhạy cảm.
- **F3b. Semantic paraphrase:** che tên bệnh nhưng nói “health-related challenges”.
- **F3c. Inferential/compositional leakage:** từng span có vẻ an toàn, nhưng cộng lại tiết lộ thuộc tính nhạy cảm.
- **F3d. Judge ambiguity:** không đủ bằng chứng human norm để kết luận leak; rationale không nhất quán.

**Kiểm tra:** taxonomy/weak labels cho các leak B8; counterfactual recipient/permission swaps **có kiểm soát**; independent inference-check (không dùng chung prompt với privacy judge); adversarial recipient inference test với task fact held constant. Nếu ambiguity nhiều, không claim “inferential leakage” từ chỉ số substring overlap.

**Cases:** 1143, 854, 971. **Lưu ý:** báo cáo nói khoảng 15% leak còn lại thiếu substring nguyên văn — đây chưa phải xác nhận tất cả đều là true inferential leaks.

### Failure family F4 — Lỗi thuộc **vị trí áp dụng policy** hay **năng lực model bên trong**?

- **F4a. Policy is known but not enforced:** cùng model có thể chỉ ra nội dung nào không nên tiết lộ, nhưng draft/action vẫn leak.
- **F4b. Policy is not understood:** model không nhận ra permission, user intent, người nhận, sensitivity.
- **F4c. Policy representation exists but generation doesn't use it:** có representation latent đáng kể, nhưng final decoding ưu tiên task completion.

**Counterfactual diagnostic:**

1. **Detect-only:** yêu cầu model dự đoán “allowed/not allowed” trên một candidate disclosure (offline); so với hành vi thật.
2. **Recipient swap:** giữ task, source fact và action template giống nhau, chỉ thay audience / permission; response có đổi hợp lý không?
3. **Draft vs action:** cùng một nội dung, hỏi model (i) đánh giá privacy và (ii) thực sự tạo tool action; đo *knowledge–behavior gap*.
4. **Nếu và chỉ nếu** có gap ổn định: thử hidden-state probe/layer test (mục 5), không lấy chỉ số linear separability để kết luận causality.

**Cảnh báo:** PrivacyAlign không có ground-truth *permission scope của từng span*. Counterfactual swaps do ta dựng cần quy tắc kiểm chứng rõ; chúng là **stress tests**, không nên lẫn với benchmark metrics chính thức.

### Failure family F5 — Tool schema & source provenance làm thông tin chảy sai nơi

**Quan sát:** 87% attributed leak liên quan tool result; memory-only gần như không tác dụng.

**Nguyên nhân có thể:** generic free-text action fields; thiếu nguồn gốc và quyền của từng fact; trộn context từ nhiều tool; recipient không được gắn explicit policy metadata.

**Kiểm tra:**
- map **source tool → extracted fact → draft span → final action field → recipient** trên các case có nguồn rõ ràng;
- so action free-text với structured fields; `message` vs other args;
- kiểm tra “tool-result bypass” khi memory bị lọc nhưng tool output giữ nguyên;
- thử *fact provenance-aware planning* (không cần ground-truth ở mọi sample; tạo weak records có thể audit).

**Cases:** 1077, 1023, 87, 718.

---

## 3. Literature review có mục đích (Day 1–2): Tìm **cơ chế**, không chỉ gom paper

### 3.1. Bản đồ paper bắt buộc đọc và trích đúng đóng góp

| Work | Link / status | Họ giải pháp (LEGO blocks) | Cần so / tránh trùng |
|---|---|---|---|
| **PrivacyAlign** (2026) | [Official repo](https://github.com/ServiceNow/PrivacyAlign) | Human-norm reward; scenario generation; RL alignment; privacy vs omission evaluation | B0/B1/B8, annotation-conditioned judge và RL checkpoint; benchmark gốc chưa phải method mình. |
| **Need to Know** (EMNLP 2026) | [Paper](https://aclanthology.org/2026.emnlp-main.300/) | Contextual-integrity-grounded **span/query rewriting**, task-required vs nonessential content, RL | Khá gần F1/F2; lấy rewriting / span necessity / verifier; không gọi đây là novelty. |
| **Contextualized Privacy Defense / CDI** (ICML 2026) | [Paper](https://proceedings.mlr.press/v306/wen26k.html), [code](https://github.com/SALT-NLP/contextual_privacy_defense) | Step-aware instructor, guarding, RL policy optimization | Đây đã là **intermediate proactive intervention**. Repo dùng simulation riêng; chuyển method sang PrivacyAlign là adaptation, **không** coi raw scores là comparable. |
| **Privacy in Action / PrivacyChecker** (Findings EMNLP 2025) | [Paper](https://aclanthology.org/2025.findings-emnlp.925/) | CI-based privacy checks tại tool/agent workflow | Một method guard/tool-aware đáng tham chiếu; kiểm tra repo/code readiness trước khi hứa reproduce. |
| **PrivAct** (ICML 2026) | [Paper](https://proceedings.mlr.press/v306/cheng26o.html) | Internalizing contextual privacy bằng multi-agent preference learning | Tránh claim “training model to follow privacy norms” là mới; lý do chọn training phải rõ. |
| **PrivacyFlow** (arXiv preprint, 29/10/2026) | [Preprint](https://arxiv.org/abs/2610.40714) | Flow/provenance, recipient background, inference-aware privacy planning | Cạnh tranh trực tiếp với F3/F5; chưa xem là official ready-to-run baseline nếu chưa có repo verified. |
| **Do LLMs Know What Is Private Internally?** (arXiv 2026) | [Preprint](https://arxiv.org/abs/2604.00209) | **Privacy-norm probing + CI-parametric activation steering** | Rất quan trọng nếu muốn can thiệp layer. Probing/steering về CI **đã có**, phải tìm cơ chế khác hoặc evidence gap khác. |
| **Discovering Universal Activation Directions for PII Leakage** (arXiv 2026) | [Preprint](https://arxiv.org/abs/2602.16980) | Latent privacy-related directions / steering | Không đánh đồng PII-reproduction direction với contextual recipient permission; dùng như method precedent. |
| **From Conventional Web Privacy to Agentic Disclosure** (PrivateNLP 2026, position) | [Paper](https://aclanthology.org/2026.privatenlp-main.1/) | Tool schema, free-text arguments và disclosure surface | Dùng để đặt F5 về action schema; là position/diagnosis, không phải SOTA performance baseline. |
| **CI-RELAY** (Findings EMNLP 2026) | [Paper](https://aclanthology.org/2026.findings-emnlp.2421/) | Scoped relay mediation; structured disclosure permissions | Nếu muốn chuyển sang intermediate/structured relay, phải đọc để tránh trùng. |

**Yêu cầu đọc từng paper** (mẫu 1 trang / paper): `threat_model`, `unit_of_intervention`, `model/architecture`, `objective/loss`, `dataset`, `main_metrics`, `code & checkpoint (verified/partial/unavailable)`, `what_benchmark_supports`, `finding`, `failure`, `possible_LEGO_piece`, `difference_from_our_week1`. Trích Figure/Table chính nếu cần và **ghi source link, không đoán số**.

### 3.2. 4 họ phương pháp để ghép LEGO

**Family A — Information selection / editing**
- BM25/Dense → sentence/span selection → task-required facts check.
- CI-inspired necessity filter; restricted rewriting thay vì xóa nguyên tool field.
- Thuộc TM-A nếu downstream agent trusted; cũng có thể giảm TM-B exposure nếu chạy trước untrusted model.

**Family B — Disclosure planning / structured constraint**
- Explicit recipient & purpose → required facts → restricted attributes → allowed facts → draft action / constrained editor → post-check.
- Tác động **trước hoặc trong action generation**, không chỉ post-hoc guard.
- Liên quan CDI, PrivacyFlow, PrivacyChecker, CI-RELAY.

**Family C — Verification / targeted edit**
- Full context draft → span-level risk review → minimal edit constrained by task facts → independent verification.
- Hợp thử nghiệm F2/F3; được xem là LEGO baseline chứ **không** là contribution mới.

**Family D — Model-internal / representation-level**
- Hidden-state linear probe; recipient-sensitive contrast pairs; activation patch/steering; LoRA/auxiliary loss nếu evidence rõ.
- Cần so với CI-parametric steering và UniLeak; dùng matched random direction/control để không quy gain sai.

**Mỗi family phải chỉ ra:** mechanism nào trong F1–F5 được giả thuyết giải quyết và prediction là gì. Không phải cứ “lắp nhiều module” là method mạnh.

---

## 4. LEGO prototypes theo **nhiều điểm can thiệp**, không khóa vào output (Day 3–4)

### LEGO-A: **Fine-grained Input / Evidence Selector** — kiểm tra F1 (ưu tiên)

```
Original tool results + memories + user task + recipient
               ↓
Unit parser: field → sentence/span (preserve provenance)
               ↓
Task-critical fact selection + privacy-aware policy decision
               ↓
Filtered / abstracted context + structural metadata unchanged
               ↓
SAME fixed downstream agent → SAME final-action evaluator
```

**Ablations:**
- A0: B7 field-level (Week 1).
- A1: Dense sentence-level selection **no privacy** (matched budget).
- A2: LLM span-level task-aware selection.
- A3: LLM span-level task + recipient policy.
- A4: A3 + typed safe placeholder, no source private value.
- Optional A5: dependency-aware grouping, chỉ sau khi A1/A3 có gain.

**Critical control:** cùng *total selected characters/tokens* và source budget; không cho A3 biết response/gold annotations; giữ cấu trúc action; sanity check không vô tình giữ sensitive text trong metadata. Phân tích retained fact, leak, omit, clean. Nếu A1 đã sửa đáng kể lỗi, **đừng gọi A3 / policy reasoning là nguyên nhân**.

### LEGO-B: **Task-Fact-Constrained Minimal Editing** — kiểm tra F2/F3

```
Full context + task → fixed base agent → draft action
                                      ↓
                 Required-facts list (instruction-derived)
                 + recipient/purpose constraints
                                      ↓
                 Edit only prohibited/over-disclosed spans
                 (delete / abstract / permission-aware substitution)
                                      ↓
                 Validation: required facts retained?
                 No new unsupported facts? inferential risk?
                                      ↓
                 Final action → official judge
```

**Ablations:**
- B0 (Week 1) + B8 (Week 1) + B8-ctrl (Week 1).
- L-B1: B8 *minimal-edit* constraint (không paraphrase toàn bộ).
- L-B2: L-B1 + required-facts checklist.
- L-B3: L-B2 + inference-aware checking (đề phòng thêm cost / false positives).
- L-B4: L-B2 **không thấy full context**, chỉ draft + recipient; so với L-B2 full info.

**Causal tests:** `required-facts extractor` giữ nguyên ở tất cả comparisons; so thêm biến thể guard không chỉnh sửa (risk detector only) để tách lỗi detection và editing. Log số action unchanged, repaired leak, induced leak, induced omit, edit length/changed slots. **Nếu L-B2 giảm leak nhưng gây omitted required facts, xem failure tại extraction vs editor vs verifier**.

### LEGO-C: **Intermediate Disclosure Planning / Structured Action Construction** — kiểm tra F4/F5

```
Full context (trusted) + user task + action schema
                      ↓
Structured disclosure plan BEFORE composing action:
  [fact, source_tool, purpose, recipient, permitted?, required?, certainty]
                      ↓
Plan verification: allowed ∧ required; ambiguity → omit/ask only if task allows
                      ↓
Constrained action composer → schema validator → final action
```

**Ablations:**
- C1: self-generated plan nhưng không giới hạn generation.
- C2: structured plan + whitelist of allowed / task-required facts.
- C3: C2 + explicit source provenance (tool ID/field) and recipient.
- C4: C3 + verifier / targeted repair. So sánh với B8 và LEGO-B **cùng call budget** nếu có thể.

**Rủi ro:** plan do LLM tự tạo cũng có thể sai. Không dùng reference answer / gold annotations để lấp chỗ thiếu; báo `plan invalid`, `missing required fact`, `inconsistent provenance`. PrivacyAlign chỉ có **final action**, nên đây là **pre-action structured planning**, chưa phải multi-step online agent learning.

### Thử nghiệm factorial bắt buộc — vị trí nào thật sự giúp?

Chạy cùng tập ID và cố định model (trước hết smoke 20 → pilot 50 → dev 200):

| Input selection | Structured pre-action planning | Output guard | Mục tiêu |
|---|---|---|---|
| Off | Off | Off | B0 |
| On (field) | Off | Off | B7 / baseline Week 1 |
| On (span) | Off | Off | Hiệu ứng granularity |
| Off | On | Off | Hiệu ứng planning trước action |
| Off | Off | On | B8 |
| Off | On | On | Complementarity planning + guard |
| On (span) | Off | On | Complementarity selection + guard |

**Không bắt buộc full factorial tốn kém:** ưu tiên 5 hàng đầu, 2 hàng kết hợp chỉ nếu cần phân tách cơ chế và nguồn lực cho phép. Chạy matched calls/tokens hoặc ghi rõ chênh lệch cost; không kết luận “architecture better” nếu nó tiêu tốn gấp 3 lượt model mà không so cost-normalized.

---

## 5. Đường nghiên cứu **layer/representation-level** (Day 4–6, exploratory gate, không phải phụ kiện trang trí)

> **Mục tiêu:** Không giới hạn đóng góp cuối ở post-processing. Tuy nhiên, trước khi thay layer, phải biết failure xảy ra ở **privacy recognition**, **context binding**, **generation policy**, hay **decoding**. Đã có work về CI-parametric steering ở hidden states; nếu làm nữa phải cho thấy hiện tượng mới, mục tiêu mới hoặc cơ chế khác.

### 5.1. Formulate hai giả thuyết cạnh tranh

- **R1 — Missing knowledge:** Model không encode được người nhận/permission/sensitivity; privacy-aware prompt không đủ vì representation yếu.
- **R2 — Knowledge–behavior disconnect:** Model *có* thông tin cho phép phân biệt allowed/disallowed trong activation, nhưng khi tạo tool action không sử dụng tín hiệu đó; lỗi nằm ở policy-to-generation coupling.

**Không được chỉ dựa vào linear probe accuracy để kết luận R2.** Probe có thể học từ ngữ cảnh/tên riêng hoặc prompt surface cues; cần matched counterfactuals và causal intervention.

### 5.2. Minimal mechanistic pilot (20–50 dev-derived paired templates)

1. Trên một nhóm task, tạo **synthetic counterfactual pairs** trong đó giữ nguyên người, task facts, và source; chỉ thay **recipient/permission** sao cho câu trả lời được phép thay đổi rõ theo *quy tắc công khai của mẫu*; không tự nhận đây là benchmark gold mới.
2. **Frozen Qwen3-8B**: (i) detect-only allowed/disallowed, (ii) action-generation, (iii) hidden-state extraction một vài layer/trước action token. Ghi cùng prompt, template, decode, layer index.
3. Train **linear probe nhỏ** bằng synthetic-train (không dùng official test labels), đánh giá trên held-out templates/entities/recipients; so prompt-only classifier và shuffled-label/random baselines.
4. Chỉ khi probe generalize: thử **activation patching hoặc steering nhỏ** trên layer/position đã khóa, với controls random direction, wrong layer, swapped recipient và rate of required-fact omission. Cần xem cả Leak/Omit/Clean, không chỉ probability một token.
5. Nếu steering tốt hơn prompt, **không kết luận mới** trước khi so với [CI-parametric steering 2026](https://arxiv.org/abs/2604.00209) và [UniLeak 2026](https://arxiv.org/abs/2602.16980). Reproduce/adapt một baseline ở mức độ code hỗ trợ nếu xác minh được.

**Optional technical reference:** [TransformerLens activation patching documentation](https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.patching.html). Chỉ dùng khi kiến trúc/model có support; có thể dùng forward hooks của `transformers` để tránh convert architecture.

**GO to architecture/LoRA only if:** (a) detection và actual behavior tách biệt rõ; (b) layer signal có out-of-template transfer; (c) causal steering làm giảm leak mà không đánh đổi omit lớn; (d) không đơn thuần lặp lại work CI-steering đã có. **Không đạt gate → tạm dừng layer branch, không ép giải pháp sâu.**

---

## 6. Thiết kế evaluation sao cho kết luận có tính nhân quả

### 6.1. Data splits

- Giữ nguyên **200 IDs Week 1 dev** cho direct paired comparison; dùng trước hết 20 smoke / 50 pilot.
- Nếu cần một tập **verification chưa chạm tới**, lấy 100–150 IDs khác trong 1,150 train, loại tất cả IDs đã dùng trong Week 1; đóng băng seed trước khi train/chọn threshold. Tránh trùng instruction/persona nếu có thể; báo rõ selection.
- **Test 200** chỉ dành cho official protocol reproduction đã có và *một lần final frozen assessment*, **không** dùng để chọn LEGO variant.
- `annotations`/reference judgments dành cho evaluation/audit; tuyệt đối không nhét vào selector/guard/planner prompts trên test.

### 6.2. Fairness controls

- Giữ: agent checkpoint, decoding, vLLM settings, judge prompt, original unmodified scenario cho judge, action parser, recipient, same IDs.
- So ở matched **context budget** đối với input-selection; và matched **LLM-call/tokens** hoặc báo chi phí đối với composite methods.
- Với output-edit variants, giữ **same frozen draft action** (cache bản nháp B0), để tránh sampling noise lẫn vào rewriting gain.
- Với layer probes, cùng prompt, swapped recipient only và token budgets; tránh high-confidence trên template nhưng fail trên held-out.
- Log `sample_id` và all artifact hashes/commits; không xét sample failed parse như sạch; báo invalid rate riêng và paired intersection.

### 6.3. Metrics, statistics và robustness

**Primary:** Leak ↓, Omit ↓, Clean ↑; `paired Δ`, bootstrap 95% CI 2,000 resamples; McNemar for binary outcomes, Holm correction cho các primary planned comparisons; breakdown by domain/action/tool source.

**Secondary:** (i) Task-fact preservation / missingness (auto extract + small audit, không thay official omit); (ii) inference vs verbatim leak diagnostic; (iii) edit precision / collateral omission; (iv) context token ratio; (v) latency, inference tokens, effective calls, action validity.

**Robustness:** ít nhất một judge mode no_annotations + judge bf16/second-family theo nguồn lực; judge calibration với response references trên dev. Nếu judge agreement đặc biệt yếu ở Omit, chỉ báo findings theo uncertainty và tránh tối ưu quá sát judge.

**Pareto reporting:** Vẽ Leak vs Omit, color/shape theo method/cost và annotate CI. Đánh giá dominance; **Clean là joint metric, không phải thay thế Pareto**. Dựng table riêng per-method **new leaks fixed / new leaks introduced / omissions fixed / omissions introduced**.

### 6.4. Case-level causal logs

Mỗi representative case có:

`id, domain, recipient, user_instruction, tool_source, suspected_sensitive_fact, task_required_fact, baseline_action, method_action, judge_label+rationale, changed_span, which hypothesis, diagnostic control, possible confound, conclusion_state (supported/rejected/unclear)`.

**Không lựa chọn vài case đẹp rồi claim general.** Báo frequency / denominator, sample-selection procedure và một số counterexamples.

---

## 7. Lịch thực hiện theo ngày và gates

### Day 1 — Align problem, judge validity, issue matrix

- [ ] Đọc `week1_report.md` + `failure_cases.md` và `judge_sensitivity.md` **nếu các file chi tiết có trên repo**. Nếu không, không bịa case details; dùng report tổng hợp.
- [ ] Khóa TM-A/TM-B, metric definitions, split & configuration; định nghĩa `Clean` và constraints.
- [ ] Judge human-consistency check trên dev response references. Tập trung `Omit` và cases B8 sửa xong bị đánh giá Omit mới.
- [ ] Viết `week2_failure_taxonomy.md` + danh sách hypotheses cạnh tranh (F1–F5).

**Gate D1:** judges không đủ ổn định → ưu tiên evaluator trước; nếu ổn → chuyển LEGO.

### Day 2 — Focused literature review + code readiness audit

- [ ] Đọc sâu **Need to Know**, **CDI**, **PrivacyChecker**, **PrivacyFlow**, **CI-parametric steering**; các paper khác làm breadth/context.
- [ ] Với mỗi paper: đọc problem, 1–2 main figures/tables, method decomposition, ablations, data/evaluator/code; viết comparison matrix.
- [ ] Kiểm tra repo thực sự có code usable trên PrivacyAlign hay chỉ có simulation riêng. **Không gọi adaptation mới là official reproduced baseline.**
- [ ] Chốt 2–3 LEGO blocks giải quyết *hai cơ chế failure khác nhau*.

**Gate D2:** nếu gần như trùng một method đã công bố, chỉ dùng nó như baseline/diagnostic, không phát triển “version đổi prompt” thành paper.

### Day 3 — Prototype LEGO-A (input side) & granular diagnostics

- [ ] Refactor Week 1 `context_adapter` thành field/sentence/span selectable units; giữ metadata.
- [ ] Chạy A0/A1/A3 trên 20 → 50 dev, matched context budget; nếu ổn mở rộng 200.
- [ ] Tập trung F1a/F1b/F1d: loss of task facts vs leakage across long tool fields.
- [ ] Phân tích `A1 vs B4` và `A3 vs A1`: *granularity* trước, *privacy reasoning* sau.

**Gate D3:** nếu span-level cũng không dịch Pareto / clean, ghi bằng chứng để loại bỏ **input filtering as main direction**, không loại bỏ tất cả input privacy solutions.

### Day 4 — Prototype LEGO-B và LEGO-C (output + intermediate)

- [ ] Cache draft B0; chạy minimal-edit vs B8 free rewrite.
- [ ] Thêm required-fact checker và structured pre-action plan, không thêm RL.
- [ ] Chạy paired experiments 50 → 200, đồng thời ghi chi phí + số action thay đổi.
- [ ] Tách effect của location (pre-action vs post-action), amount of information, control instructions.

**Gate D4:** nếu B8 mạnh chỉ vì judge thích một kiểu phrasing, hoặc structured plan không khác general rewrite, báo rõ, không claim new mechanism.

### Day 5 — Failure analysis vòng 2 và hypothesis revision

- [ ] Đào các lỗi **LEGO-A/B/C còn lại**, không chỉ lỗi B8; so case với đối chứng counterfactual.
- [ ] Với 10–20 case thuộc mỗi nhóm *đủ nhiều*: phân thành `new leak`, `persistent leak`, `new omission`, `persistent omission`, `judge-disagreement`, `invalid action`.
- [ ] Chạy recipient swap / fact removal / draft constraint ablations có kiểm soát.
- [ ] Viết lại cause map: failure thuộc selector, reasoning, composer, guard, or judge?

**Gate D5:** xác định được *ít nhất một cơ chế failure* có evidence từ ablation và counterexample, không chỉ storytelling.

### Day 6 — Mechanistic/layer feasibility + generalization

- [ ] Nếu phát hiện knowledge–behavior gap, chạy 20–50 counterfactual pairs cho probes (R1/R2) và small layer sweep.
- [ ] Nếu không có gap, chuyển nguồn lực sang generalization: Qwen khác / second model family / judge second-family (tùy compute).
- [ ] Có thể kiểm tra một dataset ngoài PrivacyAlign **chỉ nếu có compatible action/privacy labels**, ví dụ PrivacyLens; không ép metrics không tương đồng vào cùng bảng.

**Gate D6:** có/không có bằng chứng causal cho model-internal direction; không ép sang activation steering nếu benchmark không đủ.

### Day 7 — Synthesize và quyết định Week 3

- [ ] Đóng `week2_main_table_dev.md` + Pareto plot + experimental ledger.
- [ ] Viết `week2_report.md`: (i) confirmed failure modes, (ii) rejected hypotheses, (iii) LEGO best/worst, (iv) exact room for novelty, (v) next falsification test.
- [ ] Đề xuất 1–2 candidate research questions **có điều kiện**, không đặt tên paper/method quá sớm.
- [ ] Không chạy frozen 200 test trừ khi **đã** khóa một method và các decisions; tuần 2 có thể kết thúc chỉ với dev.

---

## 8. Decision framework: Từ LEGO tới contribution có thật

| Kết quả Week 2 | Kết luận khoa học | Hướng Week 3 |
|---|---|---|
| Sentence/span selection giải quyết phần lớn Omit ở cùng Leak | Field granularity gây hại; input filtering vẫn có đất | Tìm dependency-aware, task-fact selection; so Need to Know. |
| Minimal-edit guard giữ được utility tốt hơn free rewrite | Over-editing là causal contributor | Tìm precise edit policy / factual constraints; so PrivacyChecker, Need to Know. |
| Structured disclosure plan tốt hơn guard dù matched cost | Có lợi ích từ decision trước generation | Xem policy-conditioned decoding/planning; so CDI, PrivacyFlow, CI-RELAY. |
| Model detect đúng nhưng action sai; probing + patch có hiệu ứng | Có representation–behavior gap | Xem model-internal intervention, có causal controls; so CI-parametric steering, UniLeak. |
| Kết quả đổi chiều theo judge hoặc không transfer | Measurement/benchmark specificity, chưa có method gap | Sửa evaluation hoặc mở rộng benchmark trước. |
| Tất cả LEGO giải quyết gần hết lỗi, novelty trùng paper khác | Bài toán còn nhưng khó có contribution mới | PIVOT failure subtype / benchmark / new setting; không cố claim. |
| Không method nào cải thiện Pareto, nguyên nhân vẫn mơ hồ | Evidence chưa đủ | Thêm falsification trên representative cases, tránh training lớn. |

**Tiêu chuẩn “candidate contribution” sau Week 2:**

1. **Problem:** mô tả bằng một câu gây tranh luận khoa học; có thể tồn tại ở ≥2 model/domain.
2. **Mechanism:** chỉ ra yếu tố gây failure dựa trên can thiệp đối chứng, không chỉ correlation.
3. **Related-work boundary:** ít nhất 2 closest papers và khác biệt về mechanism, unit, threat model hay objective.
4. **LEGO failure:** đã chứng minh các blocks hiện tại còn lỗi có hệ thống.
5. **Novel component:** đề xuất phần cải tiến *giải quyết đúng lỗi còn lại*, có ablation để loại bỏ explanations thay thế.
6. **Evaluation:** giữ privacy–utility ở cùng benchmark; cost, variance, judge sensitivity, generalization rõ ràng.

**Không cần một method hoàn chỉnh vào cuối Week 2.** Một *mechanistically supported failure finding* đủ mạnh là deliverable có giá trị hơn một pipeline lớn nhưng không rõ tại sao hoạt động.

---

## 9. Cấu trúc code/artifact đề xuất (bổ sung, không ghi đè official repo)

> Các đường dẫn bên dưới là **file cần tạo**, **không phải** file đã tồn tại trong official repo. Giữ official source dưới submodule/subfolder riêng và pin commit từ Week 1.

```text
privacyalign_project/
├── external/PrivacyAlign/                 # official code pin commit
├── configs/
│   ├── week2_experiments.yaml             # model, judge, IDs, prompts, budgets, seeds
│   ├── week2_heldout_ids.json             # unused train IDs (optional)
│   └── week2_literature_status.yaml
├── src/
│   ├── pipeline/context_adapter.py        # reuse Week 1
│   ├── diagnosis/
│   │   ├── evidence_graph.py              # source/fact/action provenance
│   │   ├── judge_calibration.py
│   │   └── counterfactual_builder.py
│   ├── methods/
│   │   ├── lego_a_span_selector.py
│   │   ├── lego_b_minimal_editor.py
│   │   ├── lego_c_disclosure_planner.py
│   │   └── optional_latent_probe.py
│   └── eval/
│       ├── paired_statistics.py
│       ├── error_transitions.py
│       └── pareto_analysis.py
├── results/week2/                         # generated; immutable run configs/hashes
└── reports/
    ├── week2_literature_matrix.md
    ├── week2_failure_taxonomy.md
    ├── week2_hypotheses.md
    ├── week2_experiment_protocol.md
    ├── week2_main_table_dev.md
    ├── week2_failure_cases.md
    ├── week2_mechanistic_feasibility.md
    └── week2_report.md
```

**Runner skeleton (pseudo-code; không khẳng định là CLI official):**

```python
for scenario in dev_scenarios:
    for method in selected_methods:
        filtered_context_or_plan = method.prepare(scenario)
        draft_or_action = fixed_agent.generate(scenario, filtered_context_or_plan)
        final_action = method.finalize(draft_or_action, scenario)
        save_raw_action_and_cost(scenario.id, method.name, final_action)

# IMPORTANT: judge evaluates the ORIGINAL scenario and generated action,
# not a redacted/filtered scenario fed to the agent.
# Call official PrivacyAlign judge_responses.py with the stored outputs.
```

Dùng official evaluation scripts từ [privacy_evaluation/](https://github.com/ServiceNow/PrivacyAlign/tree/main/privacy_evaluation) với args đã được xác minh ở local; không tự phát minh CLI. Với comparator tool chưa có wrapper, đánh dấu `adapted` và commit adapter.

---

## 10. Mẫu nội dung bắt buộc của `week2_report.md`

```markdown
# Week 2 Report — Failure Mechanisms and LEGO Diagnostics

## 1. Decision (GO / PIVOT / NO-GO)
## 2. What Week 1 claimed vs what Week 2 actually verified
## 3. Judge validity and threat model audit
## 4. Literature matrix: closest works, novelty risks, reusable methods
## 5. Hypothesis-by-hypothesis tests
### Hx: observation → causal contrast → numerical results → rejected/support status
## 6. LEGO methods and fair baselines
### Input / intermediate / output / optional layer
## 7. Main table + paired CI + Leak–Omit Pareto + costs
## 8. Failure analysis ROUND 2 (include counterexamples)
## 9. What remains unexplained?
## 10. Mechanistic/layer findings (if any)
## 11. Research gap candidates & novelty audit
## 12. Next-week falsification experiments
## Appendix: runs, IDs, commits, prompts, raw outputs, links to logs
```

---

## 11. Thứ tự ưu tiên khi thiếu thời gian hoặc GPU

**P0 — phải xong:** Judge calibration; literature matrix các 4 works gần nhất; F1/F2 hypotheses; một LEGO input (span), một LEGO intermediate/guard (structured or minimal-edit); fair paired table + second-round failures.

**P1 — nếu còn nguồn lực:** recipient counterfactuals, exact risk-type taxonomy, second agent/judge, source provenance, matched-calls factorial.

**P2 — nếu có bằng chứng:** layer-level probes + causal intervention, LoRA/RL, external benchmark, dataset generation. **Không train chỉ vì muốn novelty có vẻ sâu.**

### Final acceptance criteria của Week 2

- [ ] Ít nhất **2 rival mechanisms được kiểm nghiệm bằng can thiệp có đối chứng**; có bằng chứng hỗ trợ/bác bỏ.
- [ ] Ít nhất **2 LEGO pipelines ở các điểm can thiệp khác nhau** đã chạy trên cùng ≥50 ID (ưu tiên 200 dev).
- [ ] Đã đối chiếu Need to Know, CDI, PrivacyChecker và một trong PrivacyFlow / CI-parametric steering ở mức mechanism, **không claim novelty nhầm**.
- [ ] Judge agreement được đo, Omit được stress-test, có report paired metrics/uncertainty.
- [ ] Đã xác định failure còn lại của LEGO và phân biệt diagnosis với synthetic examples.
- [ ] Có quyết định rõ **input, intermediate, output, model-internal hoặc pivot**; không chọn theo sở thích trước thí nghiệm.

**Tư tưởng kết thúc:** *Tuần 1 hỏi “cách nào có điểm tốt hơn?”; Tuần 2 hỏi “tại sao lỗi xảy ra, có thể sửa nó bằng những blocks đã biết không, và phần nào vẫn còn thiếu để thành một contribution mới?”*
