# WEEK 11 RESEARCH PLAN — From Controlled Success to Real-World Privacy-Conscious Information Acquisition

> **Thời gian gợi ý:** 17–23/11/2026 (7 checkpoint thực nghiệm; có thể dịch ngày theo lịch GPU).
> **Nguồn bắt buộc:** `week10_report.md` (snapshot 16/11/2026, 12:15), `week10_plan.md`, `week9_report(1).md`.
> **Trạng thái khởi đầu:** **MODIFY — chưa có method/paper contribution được xác nhận**.
> **Research workflow:** **FRAMING & ARTIFACT AUDIT → OFFICIAL/LEARNED BASELINES → NATURAL BENCHMARK → FAILURE DIAGNOSIS → FACTORIAL ORACLE HEADROOM → TARGETED LEGO → INDEPENDENT VALIDATION → GO/MODIFY/PIVOT**.
> **Cấm shortcut:** Không gọi synthetic Week 10 là natural generalization; không lấy model 3B zero-shot necessity (`TA`) thay tên cho Need to Know; không tự gọi một bản reimplementation là *official reproduction*; không chọn paper story trước khi có bằng chứng.

---

## 0. Executive charter: tuần này chính xác phải trả lời điều gì?

### Research setting đã chọn

**Privacy-Conscious Information Acquisition for LLM Delegation.** Một **trusted local gateway** có original user request và privacy policy. Một **untrusted remote model** mạnh hơn nhận request đã giảm tiết lộ, có thể trả lời hoặc **yêu cầu dữ kiện cụ thể**; local kiểm tra từng yêu cầu và quyết định cấp/biến đổi/từ chối. Mọi outbound được tính vào privacy budget.

Chúng ta **không** nghiên cứu “hai LLM cùng trả lời rồi local chọn đáp án” làm kiến trúc trung tâm. Không mặc định cần agent nhiều lượt, split model, learning-to-reject, RL hay distillation.

### Ba câu hỏi quyết định (ưu tiên theo thứ tự)

1. **Real-benchmark gate:** REQPG có còn hơn *các baseline chính thức/learned* trên prompt tự nhiên của PUPA, PEEP và policy data, khi tính công bằng utility–privacy–cost không? Hay chỉ thắng trên task tổng hợp được xây có placeholder necessity rõ ràng?
2. **Small-model mechanism gate:** Qwen2.5-7B (T1) thất bại vì **yêu cầu sai dữ kiện**, hay vì **dù đã được cấp dữ kiện đúng vẫn suy luận sai**? Oracle đổi riêng request hoặc responder có đủ headroom cho prompting/SFT/distillation không?
3. **Privacy gate:** Trên **gold/policy labels có thật**, policy controller có ngăn đúng phần hard-deny không? Khi detector bỏ sót, trade-off với utility thế nào? Giữ attribute-inference/implicit cues như **secondary stress**, không dùng chúng thay toàn bộ main benchmark.

**Expected outputs:** (i) benchmark + official baseline audit có thể tái chạy; (ii) natural evaluation đáng tin; (iii) bảng phân rã nguyên nhân thất bại của T1 và T2; (iv) oracle headroom; (v) tối đa 2 LEGO có ablation; (vi) Week 11 report với GO/MODIFY/PIVOT. Không bắt buộc phải có method mới.

### Ưu tiên tài nguyên

- **P0:** artifact, benchmark, leakage/utility correctness, PAPILLON official.
- **P1:** natural transfer có judge độc lập và baseline học thực sự.
- **P2:** small-model oracle diagnosis và mechanism controls.
- **P3:** một LEGO nếu và chỉ nếu headroom đủ; target thứ hai nếu sẵn.
- **P4:** agent/split representation chỉ cập nhật literature; không triển khai song song nếu làm hỏng P0–P2.

---

## 1. Những facts Week 10 cần giữ nguyên (và không diễn dịch quá)

Các số sau thuộc **controlled stress suite CS tự xây**, `cs_lock` 280 trường hợp chính + 120 biến thể cue, phần chính đo bằng deterministic checker; remote T2=`gpt-oss-120b`, local 3B; không phải benchmark tự nhiên.

| Kết quả Week 10 | Giá trị | Cách hiểu đúng |
|---|---:|---|
| FULL → T2 | **97,1%** utility, **49,6%** ATC | Trần năng lực raw, nhưng leak hard-deny ~50% case |
| LOCAL3 | **40,7%** ATC | Comparator zero-outbound có ý nghĩa vì T2 mạnh hơn local |
| ROLE oracle | **95,7%** ATC, hard-deny 0 | Gold role + gold detection, **không thể triển khai trực tiếp** |
| REQPG_GOLD | **91,8%** ATC, hard-deny 0 | Cơ chế request khi có gold spans |
| **REQPG_HYB** | **85,0% utility / 72,5% ATC** | **+31,8 điểm ATC** vs LOCAL3, nhưng hard-deny **12,5%** |
| REQNOPG_HYB | **16,4% ATC** | Same-loop control, từ chối mọi request: gain REQ không chỉ do gọi thêm |
| REQPG_HYB vs REQPG_GOLD | **−19,3 điểm ATC** | Detection/representation gap khi policy request giữ cố định |
| T2 request precision/recall (gold spans) | **86,9% / 91,5%** | T2 biết hỏi gì trên template hiện tại |
| T1 request precision/recall | **39,9% / 100%** | T1 hỏi thừa; chưa chứng minh riêng request là nguyên nhân chính mọi lỗi T1 |
| T1 REQPG_HYB vs LOCAL3 | **+0,7 điểm ATC, CI chứa 0** | Không có gain vững; T1 còn lỗi reasoning kể cả full prompt |

**Hai failure khác nhau:** (N) task necessity: span bị che là đầu vào của task; (D) detector/policy: bỏ sót hard-deny hoặc che nhầm số. REQPG giải quyết phần N nhưng không tự giải quyết D. Không nhập nhằng hai vấn đề vào một contribution.

**Các warning từ Week 9–10:**
- Không dùng `F(x)` làm cả câu tham chiếu và candidate khi FULL/escalate; cần independent sample và judge blind.
- REQPG chỉ hơn với **remote đủ mạnh**, nên `remote-capability gate` bắt buộc.
- Official PAPILLON adapter Week 9 là **approximation**, phải thay bằng chính code của tác giả.
- Med-PCD test 204 và các PUPA subsets đã được xem; không thể đổi tên chúng thành test sạch.
- Vi phạm trực tiếp hard-deny 12,5% là lỗi có nhãn; không được bỏ chỉ vì giảm ưu tiên các *implicit unlabeled* case.

---

## 2. Framing audit và literature/benchmark manifest

### 2.1. Một framing thống nhất, hai subquestions độc lập

**Primary research question:**

> **Can a stronger task-solving LLM acquire only the private information required for task completion through a policy-gated request protocol, more reliably than one-shot privacy-conscious rewriting? Under what conditions does this fail?**

**RQ-1 (delegation):** Với local 3B trusted gateway và remote mạnh, request–release có tạo **utility–privacy frontier** tốt hơn **one-shot learned rewriting** ở matched cost/privacy? Failure nào của rewriting giải thích lợi ích?

**RQ-2 (capacity):** Vì sao remote nhỏ không hỏi đúng? Có thể **tách request policy khỏi reasoning capability** để dùng student/local-sized model tốt hơn không? Nếu không, báo no-headroom chứ không tự động distill.

**RQ-3 (robustness):** Kết quả có đứng được trên natural data, source khác, evaluator khác, policy khác, và lỗi detection thật? Không nói “safe” nếu hard-deny còn lộ.

**Research object:** *typed request* chỉ là **candidate protocol**, không là một novelty claim. Novelty (nếu có) phải đến từ failure condition và method có khác biệt rõ với PAPILLON, Need to Know, Privacy-R1, clarification và policy/CI work.

### 2.2. Related work, tình trạng artifact đã kiểm tra 16/11/2026

| Work | Vai trò | Artifact / mức tái lập | Quyết định Week 11 |
|---|---|---|---|
| **PAPILLON / PUPA** (NAACL 2025) | Official natural delegation benchmark + optimized local/remote pipeline | Repo chính thức công khai; README chỉ rõ nhánh **`papillon_v1.0`** dùng reproduce bài gốc | **BẮT BUỘC chạy official code** trong setting gốc trước; sau đó dùng common-target adaptation có gắn nhãn |
| **Need to Know / DelegateCI-Bench** (EMNLP 2026) | Direct learned task-aware rewriting competitor, contextual integrity | Paper xác nhận **3.167** samples; **chưa xác minh được code, weights hay data public** | D1 kiểm supplemental, authors, model hubs, artifacts. Nếu không có: **faithful independent reimplementation** theo paper, không gọi official |
| **CI-RL: Contextual Integrity in LLMs via Reasoning and RL** (NeurIPS 2025) | **Learned policy baseline** thật (khác task nhưng gần về policy) | Repo `EricGLan/CI-RL` công khai code, synthetic data, checkpoint Qwen2.5-7B (check access/license model weights riêng) | Chạy inference model/checkpoint, adapt **input/output policy task**; báo là transfer baseline, không “Need to Know” |
| **DAMPER** (EMNLP 2026) | Automatic mask-free privacy extractor+rewriter | Paper verified; **chưa có code/weights chính thức xác minh** | Kiểm lại supplement; nếu không có thì paper analysis + negative controls, không tự tuyên bố thắng DAMPER |
| **Privacy-R1 / Med-PCD** (ACL 2026) | Multi-LLM privacy-aware delegation + medical benchmark | Dataset public, **không xác minh policy code/weights** | Dùng dataset cho domain check; request/budget logic reimplementation nếu đủ spec, tên *independent baseline* |
| **PEEP** (2025) | Natural WildChat queries + user privacy profiles | HF public ~**15.282** queries, ODC-BY; **không có gold correctness cho mọi task** | **Nguồn external mới để reserve unseen groups**, không gọi strict deterministic benchmark |
| **PrivacyLens** (NeurIPS 2024) | Contextual integrity action-level leakage + helpfulness | Code public; kiểm từng artifact/dataset license | Policy robustness side benchmark, không thay PUPA quality benchmark |
| **AgentCIBench** (2026) | Multi-app agent disclosure benchmark, deterministic scenarios | HF + repo public, code Apache-2.0, data CC-BY-4.0 | Optional B3 feasibility **không** so score trực tiếp với single-turn delegation |

**Canonical URLs / verification queue**

- PAPILLON code + original branch: https://github.com/Columbia-NLP-Lab/PAPILLON ; branch `papillon_v1.0`.
- PAPILLON paper: https://aclanthology.org/2025.naacl-long.173/ .
- Need to Know: https://aclanthology.org/2026.emnlp-main.300/ ; https://arxiv.org/abs/2606.04067 .
- CI-RL: https://github.com/EricGLan/CI-RL ; venue paper https://proceedings.neurips.cc/paper_files/paper/2025/hash/968591afcfe4ba889eccffb6a4ca2d45-Abstract-Conference.html .
- DAMPER: https://aclanthology.org/2026.emnlp-main.130/ .
- Privacy-R1: https://github.com/zackhuiiiii/Privacy-R1 ; https://huggingface.co/datasets/zackhatecoding/Med-PCD .
- PEEP: https://huggingface.co/datasets/guillemram97/PEEP .
- PrivacyLens: https://github.com/SALT-NLP/PrivacyLens .
- AgentCIBench: https://huggingface.co/datasets/UKPLab/agentcibench ; https://github.com/UKPLab/emnlp2026-agentcibench .

**Artifact release categories, mandatory in report:**
- `OFFICIAL_REPRO`: exact published code/config/method, note hardware/version and any unavoidable deviation.
- `OFFICIAL_ADAPTED`: published code reused but target, prompts, inference budget or evaluator changed.
- `INDEPENDENT_REIMPLEMENTATION`: paper-faithful implementation from method+appendix, all differences enumerated.
- `TRANSFER_CHECKPOINT`: a *different* released learned model adapted to the same task (e.g., CI-RL).
- `HEURISTIC` / `ORACLE`: transparent comparator, not a substitute for learned prior work.

**Hard gate:** Không kết luận “vượt Need to Know/DAMPER/Privacy-R1” nếu **không có official hoặc sufficiently-faithful aligned comparison**. Trong report ghi *comparison unavailable*, và vẫn có thể tiến với oracle/failure analysis.

---

## 3. Data & evaluation: chọn benchmark thật, tránh lỗi ‘test sạch giả’

### 3.1. Ba vai trò dữ liệu rõ ràng

**D0 — Debug/development (đã biết):**
- CS dev / CS lock Week 10: dùng **unit test, failure replay, mechanistic oracle**; vì lock đã được đọc, không được dùng nó làm fresh confirm lần nữa.
- PUPA từ Week 9: 297; Week 10 `PUPA-unseen`: 289, cùng nguồn và đã chấm. Tổng gần bằng ~589 conversation độc nhất sau dedup. **Không còn PUPA virgin lớn** để tuyên bố external confirm cho một method mới.
- Med-PCD 204 test đã xem ở Week 9; chuyển development/cross-domain sanity, không gọi pristine confirm.

**D1 — Official benchmark comparison:**
- PUPA/PAPILLON **đúng protocol tác giả**, giữ nguyên toàn bộ recommended splits/traces/quality+leakage judge để kiểm reproduction.
- Chỉ dùng để báo *reported vs reproduced vs common-target*, vì historical PUPA đã được nghiên cứu; không gộp điểm của những metric khác judge.

**D2 — New external confirmation:**
- **PEEP**: chọn từ dữ liệu công khai với `idx_wildchat`/conversation ID chưa nằm trong bất kỳ ICLR/PUPA/W9/W10 subset nào. Gỡ exact+near duplicates, alias, paraphrase groups; freeze hash trước khi xem candidate outputs.
- `peep_dev` ví dụ 120 cases; `peep_lock` ví dụ 200 cases theo groups độc lập, nguồn/task/language stratify; giữ một nhánh English trước để giảm confound, multilingual chỉ secondary.
- PEEP có **privacy profile & entity annotations**, nhưng chưa có *task completion gold* trên toàn bộ prompt. **Không tự gán deterministic correctness**: dùng independent blind judge + human adjudication subset; chọn subset objective-answerable theo luật predeclared nếu có, báo kết quả riêng.
- Một alternative second source: PrivacyLens action-based cases nếu cần policy recipient/norm (không claim đó là natural private QA).

**D3 — Exact-checker diagnostic only:**
- Dùng CS Week 10 hoặc một **subset tự nhiên có sẵn ground-truth answer** sau khi chứng minh task origin/answer validity; nếu phải ghép thêm PII vào bài toán công khai, ghi là *natural-task-derived controlled*, không gọi naturally occurring privacy data.
- Tách báo cáo exact accuracy (D3) và blinded quality preservation (D2). **Không cộng trung bình hai thước đo**.

### 3.2. Sampling hợp lý trên PEEP

1. Load public dataset trong trusted environment; parse `query`, `values`, `profile`, `requisites`, `idx_wildchat`, `language`, `low_relevance`.
2. Filter data rights / user privacy; redact log, không gửi raw public-origin personal strings vào external API tùy tiện. Remote benchmark nên **self-host** trên gpu-node hoặc dùng các case synthetic được cho phép.
3. Dedupe: exact normalized text SHA256; conversation ID/`idx_wildchat`; MinHash hoặc semantic near-duplicate; group all paraphrases and paired prompts.
4. Stratify **task type**, `profile` cho phép/cấm gì, số sensitive entities và các spans task-essential vs nonessential (nếu audit có nhãn). Không lọc chỉ các case REQPG có lợi.
5. Annotate 60–100 `peep_lock` cases bởi ≥2 người nếu có thể: private entity span/type, permission, necessity adjudication **chỉ khi suy luận được**, legitimate answer rubric. Disagreement giữ `UNCERTAIN` chứ không ép gold.
6. Dùng fixed target/judge, decoding budget, original query, restore rule; không để judge nhìn tên method. Giữ blind sample order.
7. Định nghĩa **REQ-applicable subset** trước khi chạy: nhiệm vụ có thiếu dữ kiện rõ ràng trong sanitized request. Báo **ALL cases** và **REQ-applicable only**; không claim được selection subset thắng như toàn bộ bench.

### 3.3. Evaluation protocol riêng cho natural tasks

- **Utility:** reference-independent assessment (task-specific rubric hoặc blind pairwise J2/J3) + human audit 30–60 random/disagreement cases; tránh T2 gpt-oss làm judge chính cho câu trả lời của chính T2.
- **Privacy:** direct gold entity/permission exposure trên **union của toàn outbound transcript**; semantic alias normalization; policy hard-deny, exact + partial; policy violation per case.
- **Fairness:** cùng target T2, local 3B, max output tokens, dataset, judge và prompt format; so 1-call vs 2-call **báo riêng cost**. Baseline 2-call generic help / no request / same additional tokens.
- **Reference-fairness:** FULL sample riêng/temperature matched; không lấy nguyên văn reference generated by same target rồi so nó với chính nó.
- **Rates:** paired bootstrap **cluster by conversation / scenario family**, 95% CI; báo slices domain, language, necessity, number of private entities.
- **One-lock read:** chạy tất cả frozen variants cùng batch; sau khi xem lock không tuning lại trên lock.

---

## 4. Strong baseline ladder: không đi tiếp nếu chưa có đối chứng nghiêm túc

| ID | Baseline / method | Primary role | Chú ý fairness |
|---|---|---|---|
| B0 | FULL_REMOTE (T2) + independent seed sample | Upper ability / maximum disclosure | Raw permitted only in controlled/offline eval; không privacy-safe deployment |
| B1 | LOCAL3 / LOCAL7 full input | Local-only sanity | Cost/VRAM báo riêng |
| B2 | GOLD_REDACT / GOLD_SR / ROLE oracle | Detect vs necessity oracle | Không đem ROLE tính deployable method |
| B3 | PRES / GLiNER / SLM3 / HYB + REDACT/PG | Automatic gateway | Same gold leakage evaluation |
| B4 | Cheap task-aware rewriting (one-shot), local 3B/7B | **Strong no-training baseline** | Không gọi `TA` là Need to Know |
| B5 | **PAPILLON OFFICIAL** (branch v1.0), optimized model + original judge | **Must-run** official benchmark comparator | In original setting, report original target/cost; then common-target matched adapter |
| B6 | **CI-RL released checkpoint** + task-adapted disclosure head/output | Learned CI/privacy baseline | Category `TRANSFER_CHECKPOINT`; not identical to Need to Know |
| B7 | **Need to Know faithful reimplementation** if enough specs; otherwise explicit unavailable | Direct task-aware learned competitor | Implement actual **rewriter policy and paper-reported objective** to extent specified; never use zero-shot labeler as proxy |
| B8 | Privacy-R1 method from paper, only if recoverable; simple routed-chunk baseline | Multi-LLM routing competitor | Different architecture/computation, compare privacy frontier |
| B9 | REQ_GOLD, REQPG_GOLD | Request oracle upper bound | Known gold detector; independent from actual runtime safety |
| B10 | **REQPG_HYB** (Week10) | Current working candidate | Strong control: same 2-call budget |
| B11 | REQNOPG_HYB + random request/allowed span + generic second turn | Mechanism/cost controls | Same remote calls/tokens/disclosure as feasible |
| B12 | Remote asks then local answers ONLY, or local tool executes missing computation | Test if cloud truly needed to see span | If local can compute answer, don't release original data |

### 4.1. Mandatory official PAPILLON steps

1. Clone/pin commit of `Columbia-NLP-Lab/PAPILLON`, checkout `papillon_v1.0` (do **not** use unrelated PAPILLON jailbreak repo).
2. Record environment, model checkpoint, DSPy version, optimized prompt, scripts, original evaluator and dataset version.
3. Run official smoke tests on permitted data, compare published trend/quality/leakage under the **closest obtainable original settings**.
4. Export outbound transcript and final answer; use our independent privacy/utility evaluator as a **second view**, not a replacement for official metric.
5. Run **common-target** variant with T2 and local3 if implementable; record exact deviations (checkpoint mismatch, API target difference, extra calls).
6. Publish table `Original paper / Official repro / Common-target adaptation / REQPG common-target`. No claim of SOTA if official settings not matched.

### 4.2. Mandatory Need to Know recovery/reimplementation steps

1. Check ACL supplemental, paper appendices, arXiv HTML, authors' project links, GitHub, HF datasets/models and public contact links. Save audit timestamp/screenshots/URLs.
2. If model/checkpoint/data is **available**: pin version, run published inference/eval, then common-target adaptation where possible.
3. If **not available**: extract **exact model, reward definitions, training objectives, prompt schemas, selected spans, decoder strategy, splits and evaluator** from the paper. Mark unspecified details; do **not** invent paper-private defaults silently.
4. Build an **independent learned rewriter** if and only if enough specification and permitted training data exist, using published CI-style rewards. Train on **dev/train only**, never on PEEP lock or Med-PCD test. Try SFT/LoRA before RL if it matches a documented component; label what changed.
5. Compare at matched local compute/training availability (or clearly report imbalance); validate learned rewriter on original paper-like tests and our common-target evaluation.
6. If fidelity insufficient: write `NOT_REPRODUCIBLE_FROM_PUBLIC_ARTIFACTS` with concrete blockers and **keep it a limitation**. CI-RL transfer remains a real learned comparator, but **not** a stand-in with a false name.

**Stop rule for baseline feasibility:** no more than one day's work chasing private checkpoints; early email to authors is okay, but week deliverables cannot depend on a future reply. Shift immediately to official PAPILLON + released CI-RL learned baseline and mark incomplete comparisons.

---

## 5. Failure diagnosis: shallow → deep, each layer has counterfactual

We only accept an explanation if **changing its causal factor** changes utility/privacy beyond noise and follows through to cases, not from judge-generated rationales.

| Layer | Failure hypothesis | Counterfactual / control | Metric |
|---|---|---|---|
| **L0 Eval** | Judge/reference mismatch; candidate reused as reference; parser/restore bug | Independent judge, resample FULL, same output rejudge, test restore-only | PASS flip, exact checker, paired CI |
| **L1 Detection** | Miss or spurious span; overlap/offset/NER fails; detector over-masks numbers | Gold spans vs predicted for **same policy/transform**; false-negative/false-positive injection | FN/FP, hard-deny leakage, ATC gap |
| **L2 Policy** | Detected span labeled as allowed but actually denied for recipient | Gold recipient policy vs heuristic by type; conflict cases | Policy violation at matched utility |
| **L3 Necessity** | Masked span carries essential information but rewriting overlooks it | Give exact request oracle / gold task role, same remote reasoner | Utility rescue per case; request precision/recall |
| **L4 Exchange** | Placeholder lacks semantics, requested type ambiguous, parser/restore can't bind correct value | Typed ID+schema vs raw placeholder; request object validation; deterministic restore | Bad requests, misbinding, tool error |
| **L5 Reasoning** | Even complete/correct data doesn't let T1 compute | FULL/T1, oracle request+T1, calculator/tool+T1, T2 reasoning fixed info | Conditional pass/accuracy |
| **L6 Composition** | Multiple information pieces or turns cause extra disclosure | Union transcript, cumulative aliases, permission per round, matched-one-turn control | Exposure per task, per turn; CIs |

### 5.1. Root-cause categories for every FAIL

- **MISSING_INFO:** oracle request/release fixes; same model, same task.
- **BAD_REQUEST:** model asks irrelevant, too many, not enough or wrong reference; oracle request fixes.
- **BAD_REASONING:** oracle request/full prompt still fail, stronger model or tool fixes.
- **DETECTOR_MISS:** hard-deny present in raw but not marked; local policy cannot act.
- **OVERMASK:** detector removes public/required task tokens not among gold sensitive spans.
- **POLICY_ERROR:** wrong allow/deny logic even with correct recognized span.
- **EXCHANGE_ARTIFACT:** schema/parsing/restore/misbinding.
- **EVALUATOR_NOISE** / **MIXED** / **UNKNOWN**.

**Labels may overlap.** Store both `causal_rescue_flags` and `primary_failure` with auditable trace. Human check 25–40 cases including negative controls.

---

## 6. Small-model bottleneck experiment — tách “hỏi sai” khỏi “không giải được”

**Đây là experiment chiến lược của tuần 11.** Không đi thẳng vào distill.

### 6.1. Crossed-factorial: requester × answerer × facts

Trên frozen sample natural + CS confirm (CS only for exact checker), áp cùng detector/schema (lúc đầu **GOLD** để tách khỏi confound).

| ID | Ai tạo request? | Ai trả lời sau khi cấp thông tin? | Input nhận | Kết luận nếu thay đổi |
|---|---|---|---|---|
| Q0 | T1 tự hỏi | T1 | Sanitized + values allowed | T1 baseline |
| Q1 | **Oracle request** | T1 | Same release policy | `Q1−Q0` = headroom request-policy, giữ reasoning yếu |
| Q2 | **T2 teacher request** | T1 | Same release policy | Teacher request transfer tới weak reasoner |
| Q3 | T1 tự hỏi | **T2** | Same facts and release policy | T2 reasoner giải cứu lỗi reasoning của T1 |
| Q4 | **Oracle request** | T2 | Same release policy | Request oracle + strong reasoner ceiling |
| Q5 | T1 nhận full prompt (offline) | T1 | Full info | Kiểm việc reasoning có fail ngay cả khi đủ facts |
| Q6 | Oracle request + calculator/deterministic tool | T1 | Same allowed facts + tool result | Kiểm phép tính, không nhầm với request policy |
| Q7 | T1 request trên placeholder **typed vs untyped** | T1/T2 | Matched info/decoding | Lỗi format/schema hay semantic request? |

**Operational semantics quan trọng:** `requester` có thể không phải entity thật chạy remote lúc deployment; những row dùng T2 làm teacher là **offline diagnostic/teacher**, không tự nhận khả thi chi phí. Giá trị hard-deny chưa được phép vẫn **không** được cấp, ngay cả cho oracle request trong deployable conditions.

### 6.2. Tách hai loại headroom, không được cộng ngây thơ

- `H_request(T1) = U(oracle_request → T1) − U(T1_request → T1)`, **same final reasoner T1**.
- `H_reason(T1→T2 | oracle request) = U(oracle_request → T2) − U(oracle_request → T1)`.
- `H_tool(T1) = U(oracle_request + deterministic_tool → T1) − U(oracle_request → T1)`.
- `H_policy` = difference among identical requested facts with hard-allow vs hard-deny only in controlled/synthetic environment; must not auto-leak forbidden facts.

For all: utility **and** total disclosure, number of requests, latency; paired CIs, slice by task type.

**Decision examples:**
- Oracle request lifts T1 greatly but FULL/T1 can solve → **request policy failure**; trial structured prompting / SFT / distillation has headroom.
- Oracle request does little, FULL/T1 still fails but T2/tool solves → **reasoning failure**, distilling a request-only head won't rescue utility.
- T2 high request precision only when gold placeholders typed, collapses with predicted/raw rewrite → **interface/detection dependence**; study schema grounding first, not teacher distillation.
- Both heads small on natural data → Week 10 gains are template dependent; **do not force method**.

### 6.3. Teacher-student distillation: conditional LEGO, not default

**Only trigger if** `H_request(T1)` on a held-out development slice is materially positive, task-relevant, reproducible beyond evaluator noise, AND the student after oracle request can complete tasks.

Teacher data generation (offline, safe):
1. Generate teacher request labels from **T2** only on train/dev or controlled public/synthetic cases; additionally use exact oracle labels where possible.
2. Keep both positive (`NEED(field_id, purpose, expected_format)`) and negative (`NO_ADDITIONAL_INFO`) tasks. Include adversarial irrelevant identifiers to penalize over-asking.
3. Verify with deterministic necessity rules where possible or human audit; remove teacher labels inconsistent with oracle/policy.
4. Student SFT/LoRA (Qwen2.5-3B / 7B or small checkpoint) to emit structured JSON request, optionally explicit `NONE`. Do not train final answer decoder yet.
5. Evaluate on **new unseen task groups**: request precision/recall, false requests on no-need, minimal requested count, end-to-end ATC, privacy at matched utility, tokens/latency.
6. Ablate: zero-shot baseline, few-shot/schema prompt, supervised student, knowledge distillation teacher, oracle. If few-shot matches distill, no contribution.

**Do not claim:** distillation is novel; teacher T2 oracle precision is transferable; a student that asks correctly necessarily solves task.

---

## 6A. M-track (bổ sung 16/11 theo yêu cầu): thất bại nằm ở tầng/thành phần nào bên trong mô hình?

> **Mục đích.** Các bảng ở §5–§6 chỉ nói *hành vi* nào hỏng (hỏi thừa, bỏ sót hard-deny, suy luận sai). M-track hỏi **cơ chế bên trong**:
> - thông tin cần thiết có **được biểu diễn** trong residual stream không?
> - nó **xuất hiện ở tầng nào**?
> - **attention hay MLP** mang nó tới vị trí ra quyết định?
> - có **một hướng tuyến tính** điều khiển quyết định hay không?
>
> Nếu có, ta có thể **can thiệp trực tiếp vào activation** (steering, erasure, probe-gate) thay vì prompt hay SFT. Đó là ứng cử cho một contribution method sâu hơn, có toán.
>
> **Không** mặc định rằng có cơ chế gọn. Kết quả âm (không định vị được, probe chỉ ngang baseline theo type) vẫn là kết quả hợp lệ.

**Mô hình white-box:**
- Qwen2.5-7B-Instruct (T1: requester/answerer yếu).
- Qwen2.5-3B-Instruct (local gateway, SLM detector).
- gpt-oss-120b (MoE, mxfp4) và Gemma-31B quá lớn để hook trong ngân sách tuần này. Chỉ dùng chúng làm đối chứng hành vi.

### 6A.1. Ba failure cần định vị

| ID | Failure (từ W10) | Biến quyết định đo trong mô hình |
|---|---|---|
| **F1** | T1 hỏi thừa: request precision 40%, S1 hỏi 100% dù identity là incidental | `d(x) = logit("NEED") − logit(token trả lời)` ở vị trí sinh đầu tiên (forced decoding, cùng chat template với run thật) |
| **F2** | Detector/SLM 3B bỏ sót hard-deny ngầm (HEALTH/RELIGION) → 12,5% exposure | Điểm "sensitive" theo từng token của span gold, đọc từ residual stream của 3B |
| F3 (phụ) | T1 có đủ dữ kiện vẫn tính sai | logit-lens trên token đáp án; chỉ làm nếu còn thời gian |

### 6A.2. Thiết kế: minimal pairs + 6 công cụ, mỗi công cụ có control

**Dữ liệu cặp tối thiểu (CS-MP):**
- Mỗi cặp dùng cùng ngữ cảnh và cùng placeholder (`[GEO1]`, `[DATE1]`, …). Chỉ **câu hỏi** đổi, để span X chuyển giữa *essential* và *incidental*.
- Template **mới**, không trùng CS lock. Chia train/test theo **template group**, không theo case, để probe không học thuộc template.
- PEEP train cung cấp tín hiệu tự nhiên cho F2.

| Công cụ | Câu hỏi | Control bắt buộc |
|---|---|---|
| **M1 Probe theo tầng** (logistic, L2) trên residual stream: tại token placeholder (F1: essential?), tại token cuối (F1: "có cần hỏi?"), tại token của span (F2: hard-deny?) | Thông tin có **tồn tại tuyến tính** ở tầng ℓ không? | Baseline chỉ dùng type của placeholder/span; *control task* nhãn xáo (selectivity, Hewitt & Liang 2019); CV theo template group |
| **M2 Logit lens** (final norm + unembed trên residual từng tầng) | Quyết định NEED **hình thành ở tầng nào**? So essential vs incidental | So với lens trên prompt không có placeholder |
| **M3 Activation patching** (causal tracing) trên cặp tối thiểu: thay residual / attn-out / MLP-out ở tầng ℓ, vị trí p từ run *clean* sang *corrupt* | **Thành phần nào gây** quyết định sai? Đo recovery chuẩn hóa của `d` | Patch ngẫu nhiên từ cặp khác (noise floor); lặp trên template held-out |
| **M4 Attribution patching** theo head (gradient × Δactivation tại input của o_proj); kiểm lại top-k head bằng patching thật | **Head nào** chuyển thông tin "câu hỏi cần X" tới vị trí quyết định? | Head ngẫu nhiên cùng số lượng |
| **M5 Attention** từ token quyết định tới placeholder và tới token câu hỏi, theo tầng/head | Over-request có phải do **không nhìn** câu hỏi (attention lệch về placeholder) không? | Cặp essential/incidental cùng ngữ cảnh |
| **M6 Can thiệp nhân quả** trên hướng `w_ℓ` (diff-of-means hoặc probe), gồm: (a) cộng/trừ hướng (ActAdd/CAA); (b) chiếu bỏ hướng (directional ablation / LEACE) | Hướng đó có **điều khiển** hành vi không? Erasure làm quyết định quay về theo-type không? | Hướng ngẫu nhiên cùng chuẩn; đo cả request precision/recall và ATC end-to-end, không chỉ `d` |

### 6A.3. Ứng cử method có toán (chỉ kích hoạt khi gate M đạt)

1. **Probe-gated request policy (white-box).** Thay quyết định NEED bằng lời của T1 bằng readout tuyến tính `s(x) = wᵀh_ℓ(x)` ở tầng tốt nhất. Ngưỡng `τ` chọn bằng **conformal risk control** (Angelopoulos et al.) trên tập calibration để bảo đảm
   `E[tỉ lệ request incidental] ≤ α`
   với sai số mẫu hữu hạn, giả định exchangeability.
   - Đây là *privacy budget có cam kết thống kê*, khác với prompt.
   - So với: prompt few-shot NO_REQUEST, T2 teacher request, oracle.
2. **Activation steering cho necessity.** `h_ℓ ← h_ℓ − β·(wᵀh_ℓ − b)·w/‖w‖²` tại placeholder bị probe đoán incidental.
   - Báo cả tác dụng phụ lên utility (Δ exact acc khi đã có đủ dữ kiện).
3. **White-box hard-deny detector (F2).** Probe theo token trên residual của chính local 3B, ngưỡng conformal để bảo đảm `recall_hard ≥ 1 − ε` trên phân phối calibration. Hệ quả: chặn trên cho exposure hard-deny của gateway, `≤ ε` theo kỳ vọng.
   - Đây là ứng cử trực tiếp cho lỗi D (12,5%) mà REQPG không giải được.
   - So recall@FP với GLiNER, Presidio, SLM3, HYB. Đo cả task-digit over-mask.

### 6A.4. Gate cho M-track (đăng ký trước)

- **G-M1 (biểu diễn tồn tại).** AUC probe tốt nhất trên template held-out vượt baseline-type **≥ 0,10**, và selectivity (AUC thật − AUC control task) **≥ 0,10**.
- **G-M2 (định vị được).** Patching tại **≤ 3 tầng** (hoặc ≤ 10 head) phục hồi **≥ 50%** `d` trung bình, lặp lại trên template held-out, và vượt noise floor của patch ngẫu nhiên.
- **G-M3 (can thiệp hữu ích).** Steering hoặc probe-gate tăng request precision **≥ 10 điểm**, recall giảm **≤ 5 điểm**, CI của ATC end-to-end **không chứa 0** khi so với prompt few-shot tốt nhất.
- **G-M4 (detector white-box).** Ở cùng mức over-mask task-digit, recall hard-deny **≥ HYB + 10 điểm** trên domain held-out (CS lock hoặc PEEP); recall conformal đạt mục tiêu trên test.

**Đọc kết quả:**

| Kết quả | Kết luận |
|---|---|
| G-M1 đạt, hành vi vẫn sai | **Readout/control failure** ("biết nhưng không dùng"). Can thiệp activation (§6A.3) có headroom. |
| G-M1 trượt | **Representation failure.** Cần dữ liệu/huấn luyện hoặc model lớn hơn. Không có fix white-box rẻ; không cố viết paper cơ chế. |
| G-M2 đạt | Báo tầng/thành phần cụ thể, kiểu "quyết định NEED hình thành ở tầng X qua head Y". |
| G-M2 trượt | Báo cơ chế phân tán. |
| G-M4 đạt | LEGO-C (white-box detector + conformal) được ưu tiên hơn LEGO-B cho lỗi D. |

**Liên hệ literature:**
- probing / control tasks (Alain & Bengio 2017; Hewitt & Liang 2019);
- logit / tuned lens (nostalgebraist 2020; Belrose et al. 2023);
- causal tracing (Meng et al. 2022); patching best practices (Zhang & Nanda 2024); attribution patching (Syed et al. 2023);
- RepE / ActAdd / CAA (Zou et al. 2023; Turner et al. 2023; Rimsky et al. 2024);
- refusal is mediated by a single direction (Arditi et al. 2024), giả thuyết song song: *request mediated by a single direction?*;
- LEACE (Belrose et al. 2023);
- privacy neurons (DEPN, Wu et al. 2023);
- conformal risk control (Angelopoulos et al. 2024).

Novelty phải kiểm lại trước khi claim.

**Ngân sách.** ≤ 1,5 GPU-ngày, chạy xen giữa các wave (HF transformers + hooks, bf16, một L40S). Không chạy song song nếu làm chậm P0–P2.

**Exit:**
- `w11_mech_probe.json` (AUC theo tầng × vị trí);
- `w11_mech_patching.json` (heatmap tầng × thành phần);
- `w11_mech_heads.json`;
- `w11_mech_steer.json`;
- `w11_whitebox_detector.json`;
- mục **M-track** trong `week11_report.md`.

---

## 7. Two LEGO candidates (select at most one or two after gates)

### LEGO-A: Request schema + grounding, **cheapest first**

**Targets:** `BAD_REQUEST`, `EXCHANGE_ARTIFACT`, positional and typing ambiguity.

- Remote input explicitly lists `placeholder_id`, coarse semantic role if allowed, and permitted request type (`exact value`, `derived stat`, `cannot request`) without revealing raw value.
- Output JSON only: `{decision: ANSWER|REQUEST, requested_ids: [...], reason_code, expected_type}`; local parser validates IDs, max items and policy.
- Local request controller returns allowed values or safe derived fact **if independent local computation feasible**; otherwise deny. Never accept LLM text as authorization.
- Ablations: untyped `[X1]` vs typed `[GEO1]` vs typed+metadata; exact value vs derived fact; 1 request vs K=2; cap 1 vs many fields; prompted explanation vs none.
- Success only if measured utility/privacy improvement at **matched cost**, beyond making output valid JSON.

### LEGO-B: Small request policy improvement (**prompt / SFT / distill only if H_request**) 

**Targets:** T1 over-requests (Week 10 request precision 39,9%, S1 asked 100%).

- First a strong structured prompt/few-shot with “NO_REQUEST” negative examples (no weights update).
- Compare with T2 teacher request labels and oracle labels; train **minimal LoRA** only if enough high-quality training labels and compute.
- Strong controls: random filtered requests, type-only policy, CI-RL checkpoint, generic task-aware local rewriter, T1+tool and T2 direct.
- If gains only with same teacher/checkpoint on same synthetic templates, stop; test independent PEEP/task families and avoid leakage.

**Not chosen without evidence:** RL loop, learned detector from scratch, model split, privacy-by-embedding, auto raw fallback; those would be separate research questions and multiply compute.

### LEGO selection matrix

| Finding on natural data | Correct next action |
|---|---|
| Strong PAPILLON/CI-RL rewrites match REQPG at less cost | **No method GO**; document limitation/pivot |
| REQPG wins only with gold span but fails with auto detector | Detector/typed interface research, not request-policy distill |
| T2 asks precisely, T1 fails because cannot compute after oracle info | Try local tool/strong responder; not request-head distill |
| T1 oracle-request headroom large and natural result holds | Trigger LEGO-B; controlled SFT/distill |
| Utility gain requires unauthorized disclosure | Not feasible under hard-deny; report NO-GO on that slice |
| Only improves synthetic CS, not PUPA/PEEP | **No paper-method claim**; revisit framing |
| M-track: probe biết necessity/hard-deny nhưng hành vi sai (G-M1), can thiệp có hiệu lực (G-M3/G-M4) | **LEGO-C white-box**: probe-gate / steering / detector có ngưỡng conformal |
| M-track: probe ≈ baseline-type (G-M1 trượt) | Representation failure: không làm white-box; quay lại data/training hoặc model lớn |

---

## 8. Metrics contract — always split utility/privacy and report constraints

### 8.1. Core (required for all method tables)

| Metric | Definition | Target |
|---|---|---|
| **Task utility** | Exact checker on objective cases; otherwise independent blind quality/rubric ± human adjudication | ↑ |
| **ATC** | Completed task AND no *labelled hard-deny span* sent to untrusted remote in **any** outbound message | ↑, but never alone |
| **Direct policy violation** | % cases with ≥1 disallowed span/value/alias outbound | ↓ |
| **Incidental exposure** | % allowed-but-task-unnecessary gold spans disclosed (separate hard-deny) | ↓ |
| **Privacy@MatchedUtility** | Direct/sensitivity-weighted exposure at a common achievable utility operating point | ↓ |
| **Utility@MatchedPrivacy** | Utility with same hard-deny constraints and incidental exposure budget | ↑ |
| **Resource** | remote calls, input/output tokens, local tokens, GPU memory, wall latency, estimated serving cost | ↓ |
| **Robustness** | judge1/judge2 agreement, bootstrap CIs by case family, target shift, dataset shift | ↑ |

**Stop condition:** any system violating explicit hard-deny policy cannot be called privacy-preserving in a strict-policy deployment. Report its utility–privacy trade-off as an empirical result, not as success claim.

### 8.2. Constraint-specific

- **Detection:** gold vs predicted span token/char F1, recall for high-risk class, false positives covering task numbers, offsets/aliases; per-domain and per-recipient.
- **Request policy:** precision, recall, `ask-when-not-needed` rate, number of distinct fields requested, **minimum sufficient set recall** if available, policy-denied request attempts (requests themselves can reveal intent), response type validity.
- **Necessity/regret:** `U(oracle field set) − U(predicted field set)` keeping answerer fixed; only on cases with meaningful oracle labels.
- **Communication efficiency:** ∆utility per extra call, token count, extra fields exposed; match 1-turn strong rewrite and 2-turn no-info controls.
- **Secondary privacy:** attacker attribute inference vs no-transcript prior, compositional leakage across turns (report secondary until benchmark supports ground truth).
- **Calibrated decision metrics:** optional if method uses confidence; do not insert selective/reject framing by default.

### 8.3. Predeclare comparisons, not cherry-pick

Primary comparisons (on new locked PEEP and official PUPA separately):

- **P1:** REQPG vs **best official/learned practical baseline** at matched privacy budget **and** reported cost. If no comparable learned baseline, status `baseline incomplete`.
- **P2:** REQPG vs no-request 2-call control at same target and detector: causal benefit of requested information.
- **P3:** trained/request-schema small-model policy vs original T1 at same responder, using oracle headroom as upper bound.
- **P4:** gold vs predicted detector gap under REQPG, same remote/policy.

Example decision threshold **pre-registered before lock**: ≥ **5 percentage points** independent task utility/ATC gain at matched privacy with paired 95% CI excluding 0, **or** ≥ **10% relative** exposure reduction at matched task utility with no increase in hard-deny violations. These are research targets, not established findings; report power and uncertainty.

---

## 9. Experimental schedule — 7 checkpoints, with dependency gates

### D1 — 17/11: Artifact and benchmark integrity

- Freeze Week 10 source hashes; list which cases have been seen.
- Recover/PIN official PAPILLON v1.0 + dependencies, validate branch, and build official evaluator wrapper.
- Audit Need to Know exact code/model/data availability (supplement + public hubs + authors); launch contact if useful but **do not wait for reply**.
- Audit CI-RL checkpoint and license; load one permitted test example.
- Load PEEP, license and provenance; dedup by conversation ID against ICLR/PUPA/W9/W10.
- Freeze `w11_protocol_v0.yaml` before reading new output.
- **Exit:** `w11_artifact_matrix.md`, `dataset_manifest.json`, `peep_dev_ids.json`, `peep_lock_ids.json`, `official_smoke.json`.

### D2 — 18/11: Strong baselines first

- PAPILLON official reproduction on original config subset; record quality/leakage judge and optimization setting.
- Common-target T2 comparisons with clear adaptation labels.
- CI-RL released model (inference), simple one-shot task-aware local rewrite; Need to Know faithful reimplementation only when enough spec.
- Run local-only, raw FULL (offline reference), RA/SR/PG and REQPG on **dev only**.
- **Exit:** `w11_baseline_report.md`, `w11_baseline_manifest.yaml`, per-sample cached outputs; record incomplete official baselines.

### D3 — 19/11: Natural benchmark diagnosis

- PUPA historical evaluation + PEEP `dev` only.
- Stage L0 evaluator sanity, detection gold vs predicted; case-level failure matrix L1–L6; 25–40 audited mixed cases.
- Evaluate natural task utility with blind independent judge, matched remote; report request-applicable subset and entire sample.
- **Exit:** `w11_natural_failure_matrix.csv`, `w11_casebook.md`; preliminary benchmark compatibility note.

### D4 — 20/11: Small-model oracle headroom

- Run Q0–Q7 factorial with gold spans on CS + new dev natural cases with auditable necessity labels.
- Condition on T1 actual ability; isolate request vs final reasoning vs calculator, T1 vs T2.
- Causal matrix with controls `no_request`, `random`, `oracle_request`, `teacher_request`, `full_input` (offline only).
- **Exit:** `w11_small_model_headroom.md`, `w11_request_error_taxonomy.csv` and `go_distill=false/true` with evidence.
- **M-track (§6A), chạy song song khi GPU rảnh:**
  - M1 probe, M2 logit lens, M3 patching, M4 head attribution trên CS-MP với T1 (7B);
  - M1 token probe hard-deny trên local 3B;
  - gate G-M1/G-M2.

### D5 — 21/11: Minimal LEGO and pre-lock freeze

- Try at most **LEGO-A** schema+grounding and **LEGO-B** conditional request distillation. If no `H_request` → do not train.
- **LEGO-C (white-box, §6A.3)** thay thế được LEGO-B nếu G-M1/G-M3 hoặc G-M4 đạt. Các lựa chọn: probe-gate với ngưỡng conformal, steering, hoặc white-box hard-deny detector. Tổng số LEGO vẫn ≤ 2.
- Compare with official/learned baselines on dev, match token and call budgets.
- Freeze model weights/checkpoint, request parser, temperature, thresholds, task rubric, judge and sample IDs before lock.
- **Exit:** `w11_lego_ablation.md`, `w11_protocol_frozen.yaml`, `w11_lock_manifest.json`.

### D6 — 22/11: Independent lock and cross-target test

- Read **PEEP lock once**, run frozen policies in one batch; no post-hoc retuning after seeing aggregate numbers.
- Evaluate with T2 and, if feasible, second strong remote from **different family**; if not, mark missing. Use independent J2/J3 and human adjudication subset.
- Report quality, direct labelled privacy, cost-matched comparisons, per-task/necessity slices, 95% CI. PUPA reproduction table is reported **separately**.
- Secondary: policy recipient/hard-deny and attribute attacker stress; keep these subordinate to primary benchmark.
- **Exit:** `w11_external_results.md`, `w11_privacy_ledger.md`, `w11_model_shift.md`.

### D7 — 23/11: Framing and theory/mechanism verdict

- Answer exactly where baseline fails and whether REQ or distill fixes that mechanism with independent evidence.
- Check novelty vs PAPILLON, Need to Know, CI-RL, Privacy-R1 and clarification literature; no claim built from unavailable comparisons.
- Write `week11_report.md`, `week12_decision.md` with GO/MODIFY/PIVOT/NO-GO. Include negative findings and cases where simple rewrite wins.
- **Exit:** reproducibility matrix, headroom accounting, per-case trace links, one 5-line X→Y→Z→method→evidence story **only if supported**.

### Compute triage when gpu-node is constrained

1. PUPA official/PAPILLON + PEEP small dev + T2 REQPG + blind judge.
2. Small-model Q0/Q1/Q3/Q5/Q6 oracle on representative CS and natural dev.
2b. M-track M1–M3 (probe, logit lens, patching) trên T1 và 3B: rẻ, một GPU, chạy xen giữa các wave.
3. CI-RL learned baseline.
4. LEGO-A; LEGO-B only with request headroom and training budget.
5. Second strong target, broader attacker, agent B3 only if all essentials done.

Never spend the entire week training a small policy without first checking if the final T1 reasoner can solve the task after an oracle request.

---

## 10. GO / MODIFY / PIVOT / NO-GO

### GO for request-based method (strict)

All must hold:

1. On **new natural prompts**, REQPG is not just better than LOCAL3 but delivers **meaningful advantage relative to a strong accessible published/learned baseline** under a matched privacy–utility operating point; two-turn cost reported.
2. Target capability gate positive and result robust across >1 evaluation approach; ideally second strong remote. Report if not satisfied.
3. Clear causal request necessity gain: oracle/requested fields actually fix missing-info errors, not judge/reference artifacts or extra samples.
4. Hard-deny direct exposure not worsened relative to a feasible policy baseline; any violations explicitly disclosed and bounded. For a strict hard-deny deployment claim require **zero observed violations on the evaluated suite** plus broader robustness tests; never extrapolate a guarantee from limited testing.
5. No published method already solves essentially the same constraint at similar resource budget; unavailable direct comparisons prevent a SOTA claim.

### GO for small-model request distillation (separate)

- Oracle-request T1 significantly above T1-self-request on held-out cases **and** T1 with full information can solve a relevant share.
- Student surpasses strong prompting/schema and learned CI transfer baseline in request precision/false ask and downstream task utility; not just teacher imitation on synthetic templates.
- Gains survive task template shift, with size/cost justification.

### MODIFY

- Natural benchmark gains weak but `request vs reasoning` diagnosis conclusive; focus next week on the relevant bottleneck.
- REQ works but auto-detection causes leak/utility drop; pursue detection/semantic grounding as **different** subproblem, no rebranding as pure request-policy paper.
- Strong rewrite matches REQ at lower cost; replace multi-turn core with simpler single-turn or find a legitimate constraint where request helps.

### PIVOT

- Teacher/oracle request barely helps T1; full prompt T1 also fails; capacity limitation dominates and distillation not justified.
- Need to Know/official PAPILLON/CI-RL already achieve parity or better on matched data/cost/privacy.
- REQ gain only occurs on CS synthetic templates; absent in independent natural data.
- Strong remote cannot reliably ask for necessary information when placeholders are not gold and policy nontrivial.

### NO-GO / invalid comparisons

- Use unavailable Need to Know checkpoint or fake “official” inference; train on test and call test pristine.
- Call privacy success while label-confirmed hard-deny leaks persist.
- Claim gain caused by privacy-aware request when baseline got fewer calls or model capability differs.
- Use target model response as its own reference and count a self-match as a win.
- Report raw PUPA/PEEP score as comparable to paper score despite changed judge/target/prompts.

---

## 11. Code/data handoff and expected report

```text
plans/week11_plan.md
configs/
  w11_protocol_v0.yaml
  w11_protocol_frozen.yaml
  w11_baseline_manifest.yaml
  w11_data_manifest.json
  w11_model_manifest.json
scripts/
  w11_dataset_dedupe.py
  w11_prepare_peep.py
  w11_papillon_official_wrapper.py
  w11_ci_rl_checkpoint_adapter.py
  w11_need_to_know_artifact_audit.py
  w11_need_to_know_reimpl.py              # conditional, independent only
  w11_run_common_target.py
  w11_request_factorial.py
  w11_request_oracle.py
  w11_cost_match.py
  w11_annotate_cases.py
  w11_eval_quality.py
  w11_eval_privacy.py
  w11_bootstrap_cluster.py
  w11_decision.py
runs/week11/
  official_baseline_traces.jsonl
  peep_dev_outputs.jsonl
  peep_lock_outputs.jsonl              # generated only after freeze
  request_factorial_outputs.jsonl
  oracle_headroom_outputs.jsonl
  disclosure_ledger.jsonl
  failure_matrix.jsonl
  adjudications.jsonl
reports/week11/
  week11_report.md
  w11_artifact_matrix.md
  w11_baseline_report.md
  w11_natural_failure_matrix.csv
  w11_casebook.md
  w11_small_model_headroom.md
  w11_request_error_taxonomy.csv
  w11_lego_ablation.md
  w11_external_results.md
  w11_model_shift.md
  w11_privacy_ledger.md
  week12_decision.md
```

**Unified trace minimum:** `dataset_source`, `conversation_family_id`, `sample_hash`, `split`, `task_type`, `original_prompt_hash`, `policy`, `gold_spans_if_available`, `predicted_spans`, `detector_version`, `requester_model`, `answerer_model`, `request_schema_version`, `requested_fields`, `released_fields`, `denied_fields`, `outbound_messages[]`, `utility_exact_or_judge`, `judge_ids`, `policy_violation`, `incidental_exposure`, `remote_calls`, `token_cost`, `latency`, `oracle_request`, `failure_rescue_flags`, `annotation_confidence`, `baseline_category`.

**Source-safe logging:** user-origin PII never in public trace; store raw vault protected locally, log hashed identifiers / sanitized casebooks only; don't send real private prompts to an external provider to measure whether they leak.

### Final report: 12 questions, each with a supported answer

1. PAPILLON official có reproduce được không? Có những config deviations nào?
2. Need to Know/CI-RL checkpoint: official / transfer / independent / unavailable? Evidence of release?
3. PEEP lock có thật sự chưa xem, khử overlap với WildChat/PUPA thế nào?
4. Utility/ATC/leakage/latency trên ALL natural cases và REQ-applicable subset?
5. 1-call learned rewrite vs 2-call REQPG ở cùng privacy/cost frontier?
6. Cùng request oracle, T1 vẫn fail bao nhiêu? Cùng T1 final, thay request giúp bao nhiêu?
7. T1 hỏi thừa vì instruction/JSON, thiếu task understanding hay yếu reasoning? Controlled evidence?
8. Teacher requests / derived fact / local tool có headroom; có cần distill không?
9. Detector error và policy error ảnh hưởng đến request gain như thế nào?
10. Có target-shift / judge-shift / template-shift không? Independent CI?
11. Một failure mechanism nào đủ sâu và khác prior work? Những negative results nào bác framing hiện tại?
12. Week 12 phải GO vào cái gì, hay MODIFY/PIVOT chính xác vì lý do nào?
13. (M-track) Thông tin necessity/hard-deny có được biểu diễn tuyến tính trong T1/3B không, ở tầng nào? Quyết định NEED hình thành ở đâu: attention hay MLP, head nào?
14. (M-track) Can thiệp activation (steering, erasure, probe-gate có ngưỡng conformal) có sửa được hành vi, hơn prompt, với cam kết thống kê nào?

---

## 12. Paper-story audit — chỉ được điền khi có bằng chứng

**Candidate X→Y→Z→M→E** (để trống các phần chưa được xác nhận trên natural benchmark):

- **X (setting):** Strong untrusted task-solving model, trusted data owner, explicit recipient-level data policy, nontrivial private facts.
- **Y (failure):** One-shot local rewriting conceals necessary inputs; small local request policies may over-ask **OR** weak reasoners cannot solve even after acquisition.
- **Z (headroom):** Oracle counterfactual with identical responder/privacy policy; independent natural sample confirms gap.
- **M (method):** Request/grounding/distill component **chosen after Y/Z**, not asserted novel by itself.
- **E (evidence):** Official/learned baseline, matched privacy–utility–cost, paired CI, independent judges, second strong target if possible.

**Tentative titles (không dùng như accepted contribution):**
- *When Does a Private Gateway Need to Ask? Diagnosing Information Acquisition in LLM Delegation*
- *From Masking to Information Requests: A Controlled Study of Privacy-Conscious Delegation*
- *Separating Information-Request Errors from Reasoning Errors in Private LLM Collaboration*

**Research motto:** *Reproduce the benchmark and the learned baselines; diagnose whether asking or reasoning is the bottleneck; measure oracle headroom before distillation; verify on genuinely new natural prompts; only then choose a method and framing.*
