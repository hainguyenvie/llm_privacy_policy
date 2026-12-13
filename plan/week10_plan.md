# WEEK 10 RESEARCH PLAN — From Offline Span Minimization to Reliable End-to-End Privacy-Conscious Delegation

> **Giai đoạn:** Week 10 — dự kiến 23–29/11/2026 (có thể chạy sớm khi đủ tài nguyên).  
> **Nguồn nội bộ:** `week9_report(1).md` (16/11/2026 04:15), `week9_plan(1).md`, `week8_report(3).md`.  
> **Nguồn literature:** các paper chính thức/primary sources được liệt kê tại §13, kiểm tra ngày 16/11/2026.  
> **Research mode:** **FRAMING AUDIT → STRONG BASELINES → SHALLOW-TO-DEEP DIAGNOSIS → COUNTERFACTUAL/ORACLE HEADROOM → MINIMAL LEGO → INDEPENDENT VALIDATION → GO/MODIFY/PIVOT**.  
> **Quyết định đầu vào:** **MODIFY**. Không mặc định SELpS3, H12, local–cloud, agentic loop, split model, learning-to-reject hoặc một keyword thời thượng là contribution.  
> **Thiết kế tuần:** **Track A — MAIN (70–80% nỗ lực); Track B — EXPLORATORY (20–30% nỗ lực, ba tầng trao đổi nằm dưới một trust-boundary umbrella).**

---

## 0. Executive charter — phải đọc trước khi code

### Một câu hỏi chính

> **When does a deployable privacy gateway fail to preserve both task utility and sensitive information under imperfect span detection, task-dependent necessity, and inferential leakage—and which failure is both systematic and actually fixable?**

Một người dùng/ứng dụng có prompt **chưa gán nhãn** và muốn nhờ một external LLM làm việc. Thành phần **trusted** phải kiểm tra/sửa prompt trước khi gửi. Ta cần biết không chỉ cách che thông tin trên *gold spans*, mà hiệu năng thật khi **detector bỏ sót**, **che nhầm task-critical evidence**, **rewriter tiết lộ ngầm**, **utility judge sai**, và **cloud không thực sự tốt hơn local-only**.

### Hai track, **không** phải hai method được chọn sẵn

| Track | Bài toán / setting | Tuần 10 làm đến đâu? | Điều **không** mặc định |
|---|---|---|---|
| **A — MAIN: Reliable Privacy-Conscious Delegation** | Trusted client/gateway tự phát hiện và minimization prompt trước khi nhờ untrusted cloud LLM | Đầy đủ baseline → diagnosis → oracle → 1–2 LEGO → external | Gold span có sẵn; identifier = toàn bộ private data; thêm model luôn tốt |
| **B — EXPLORATORY: Private Local–Remote Collaboration** | Trusted local và untrusted remote trao đổi *representations, text/messages, hoặc tool/agent actions* | Literature taxonomy + 3 micro-probes; chọn **tối đa một** level nếu có failure/headroom | Ba level là cùng method; cloud request = sự thật; split activation = tự động private |

**Không xây kiến trúc nặng để hợp narrative.** Mọi candidate cần đi qua 5 câu hỏi:
1. Framing này đã có trong literature dưới tên gì, trust boundary và authorized flows là gì?
2. Failure tồn tại trên baseline đủ mạnh, không phải do annotation/restore/judge/seed chứ?
3. Oracle có cải thiện đủ lớn **ở cùng mức leakage** và thêm ít tài nguyên không?
4. Có một mechanism cụ thể, đơn giản, được kiểm soát để giải quyết failure không?
5. Phương pháp có tốt trên held-out task/model/dataset và dưới attacker không?

### Quy tắc ưu tiên nguồn và novelty

- **Primary sources**: paper, appendices, official code/data; phân biệt **official reproduction** / **faithful adapter** / **heuristic approximation**. Nếu chưa có code hoặc license phù hợp, không ghi là reproduce.
- Các paper **Need to Know**, **DAMPER**, **SYMMETRA**, **GIST**, **Privacy-R1** đã bao phủ task-aware rewrite, mask-free detection, local reconstruction, implicit leakage, sequential routing. **Không gọi những module này là mới.**
- *Novelty* chỉ đề xuất nếu xác định **condition X → failure mechanism Y → measured headroom Z → minimal fix M**, đối chiếu **đúng prior work**.
- Chạy test trên dữ liệu public/synthetic có quyền sử dụng. Không gửi private user data thật cho external API để thử rò rỉ.

---

## 1. Week 9 → Week 10: evidence ledger (FACTS / cần giữ caveat)

| Week 9 finding | Số liệu chính (J1, trừ khi nói khác) | Hệ quả bắt buộc |
|---|---|---|
| **Gold/prepared spans** | ICLR có PII maps; PUPA có `pii_units`, local 7B suy type | Chưa đánh giá *end-to-end automatic detection*. Phải tách `gold-span` vs `predicted-span` |
| **Evaluation artifacts** | Judge placebo ~6–9% open-ended; sampling lại cùng prompt cứu ~10–22%; `N0=F(x)` tự tham chiếu | Có independent evaluation / exact checker / placebo; không dùng self-reference để thổi phồng H12 |
| **H12 fair correction** | H12l3 trên ShareGPT 47,2 và WildChat 70,5, so local-only 47,2/61,2; full prompt bị gửi cho ~22–23% | H12 là baseline, không phải method; cùng budget phải đối chiếu random gate và local-only |
| **Necessity phụ thuộc vai trò** | MedQA: SR 96,3%, redact-all 75,9%, full 99,1%; trên PUPA reveal one span vượt sampling noise khoảng 14 điểm | Tách `task-bearing content` / `identity` / `identity-as-task-content`; đừng dùng type-only rule làm ground truth |
| **SR** | PUPA SR 70,7 > SELpS3 68,0; Med-PCD SR 85,3 > SELpS3 79,4 | SR là strong simple baseline. LEGO mới phải thắng SR, không chỉ thắng redact-all/local-only |
| **SELpS3** | J1 hơn local-only +6–10 trên 4 bộ, nhưng không thắng SR external; IDE=0 theo taxonomy | Giữ làm routing baseline; IDE 0 **không** có nghĩa private content không lộ |
| **Derived evidence** | DE 3B chủ yếu scaffold, PUPA không chuyển; 7B viết note nhiều raw values trước filter | F-A mặc định NO-GO; chỉ mở lại nếu có **new condition + oracle** |
| **Local-only gate** | Trên ShareGPT/WildChat/PUPA: local 3B ≈ hoặc > remote redact-all; Med-PCD remote redact-all thắng local 3B | Phải kiểm năng lực và chi phí local-only ở đúng workload, trước khi biện minh cloud |
| **Implicit leakage** | Attacker exact-value recovery 12–13% trên ShareGPT/WildChat dù ODD=0; AIL chưa đo | Exact surface leakage không đủ. Thêm attribute attacker và prior-only control |
| **External status** | PUPA 297 item đã khóa/đã xem; Med-PCD test 204 đã xem | **Không** dùng lại như pristine confirm Week 10. Chọn bộ/split mới, khóa trước khi xem result |

**Không thay con số/setting của Week 9 bằng con số các paper khác.** Khác model, judge, nhãn gold, domain và thước đo là khác protocol. Bảng Week 9 là prior evidence, không tính là Week 10 validation.

---

## 2. Framing và threat model: khóa trước mọi kết quả mới

### 2.1. Application scenario chuẩn cho Track A

**Privacy gateway** (on-device app hoặc enterprise/private server, đều nằm trong trusted boundary) đứng giữa người dùng và một **external LLM service** có năng lực/tri thức mong muốn nhưng **không được tin cậy để nhận mặc định toàn bộ dữ liệu**.

```text
Private user task x  [UNLABELED, trusted]
    |
    v
D1: local span discovery (regex/NER/SLM)   -- miss / over-detect ?
    |
    v
D2: semantic policy (whose data? sensitive? task-bearing? recipient permission?)
    |
    v
D3: transform (REDACT / GENERALIZE / REWRITE / RETAIN if authorized)
    |
    v
D4: outbound gateway -> untrusted remote LLM (ALL bytes logged in safe transcript)
    |
    v
D5: remote output -> local deterministic restore / authorized composition
    |
    v
D6: final response + task utility + leakage attack + cost
```

**Trust boundary**: Raw `x`, detection model, mapping, per-user policy, private attribute labels, local-only computations đều local/trusted. Remote có thể lưu/quan sát tất cả outbound tokens/messages, suy luận từ context và phối hợp các lượt. Không coi instruction "do not store" là bảo vệ thực tế.

**Scope trong Track A chính**: One-shot outbound sanitized prompt trước; chỉ thêm multi-turn như ablation khi có bằng chứng cần thiết. Local gateway có thể dùng rule/NER/SLM, **không bắt buộc phải là một LLM thứ hai trả lời task**. Một strong remote phải có lợi ích rõ so với local-only trên task mục tiêu.

### 2.2. Ba biến dễ bị trộn lẫn — tách rõ

- `span_truth`: vùng văn bản có liên quan dữ liệu riêng tư/nhạy cảm, người sở hữu, alias/coreference, offsets; **có thể bỏ sót bởi detector**.
- `risk_policy`: privacy sensitivity, allowed recipient, purpose, hard-deny/soft-allow; không phải tất cả `LOCATION`, `HEALTH` đều cùng mức bảo mật.
- `task_necessity`: thông tin tác động tới khả năng giải task. Có thể *essential yet forbidden*, *optional yet sensitive*, *public yet essential*, *identifier-as-target*.

**Nguyên tắc:** `PII type ≠ privacy policy ≠ task necessity`. Do not use HIPAA-style tags as universal ground truth, do not define privacy only as IDE.

### 2.3. Settings có thể so sánh

| Setting | Spans | Policy | Remote | Diễn giải |
|---|---|---|---|---|
| A0 — **Gold-span diagnostic** | Gold labels / controlled ground truth | explicit | fixed target | Upper bound cho downstream transformation, không deployable |
| A1 — **Automatic end-to-end** | Presidio / local recognizer/SLM | same | fixed target | Main deployment realism |
| A2 — **Detector perturbation** | Synthetic FN/FP, alias/overlap, cross-language, domain shift | same | fixed target | Causal sensitivity & interactions |
| A3 — **Policy stress** | detected/gold | explicit hard-deny + recipient | fixed target | Authorization, not just redact ratio |
| A4 — **Model shift** | fixed detected/gold | same | 2nd stronger/different-family target | Cloud-vs-local validity and generalization |

**Remote strength gate**: nếu external LLM không đạt utility tốt hơn local-only trên workload khi có đủ thông tin, không quảng bá local–cloud delegation như một improvement ở workload đó; có thể dùng cho security benchmark nhưng không claim cloud utility benefit.

---

## 3. Literature map & baseline readiness (Track A and B)

### 3.1. Track A: tác giả đã giải gì và novelty red lines

| Work | Điều đã có thật | Dùng thế nào | Red line |
|---|---|---|---|
| **ICLR 2026 Zhou et al.** | Data minimization & priority-queue search trong transformation space | Offline oracle / Week 8 continuity | Online multi-probe không tự private; self-reference utility artifact cần audit |
| **PAPILLON (NAACL 2025)** | Privacy-Conscious Delegation, local creator → remote → local aggregator; PUPA | Bản official nếu code + optimized prompts/model phù hợp; hoặc adapter ghi rõ | Không gọi local–remote chaining là novelty |
| **Need to Know (EMNLP 2026)** | CI-grounded essential/nonessential span rewriting, DelegateCI-Bench | **Direct strong baseline**; kiểm code/weights, dataset và protocol ngay D1 | Không gọi task-aware sensitive rewriting là novelty |
| **DAMPER (EMNLP 2026)** | Mask-free domain-aware extraction + rewriting, prototypes; claimed span-level DP under stated assumptions | **Direct automatic detection/rewriting baseline**; audit code, DP assumptions, model checkpoints | Không gọi automatic span localization là novelty |
| **SYMMETRA (EMNLP Findings 2026)** | Context-dependent spans, response-aware replacements, local restoration | End-to-end sanitization/restoration comparator | Không gọi restore-after-cloud là novelty |
| **GIST (EMNLP Findings 2026)** | Attribute Inference Leakage (AIL), context-aware generalization | **Core inferential privacy comparator**, try official metric/code | Không gọi implicit leakage metric là novelty |
| **PII-Bench (ACL 2026)** | Query-relevant PII labels, multi-subject context | Task-aware detection diagnostic | Không gộp query relevance với disclosure permission |
| **REDACT (EMNLP Industry 2026)** | 13,427 records, 25 languages, high-risk tier + surface-form stress | Detection-only dataset; measure high-risk recall | Không giả vờ REDACT có task utility labels |
| **Privacy-R1 (ACL 2026)** | Sequential chunk routing for privacy-conscious delegation, Med-PCD | Direct comparator for policy-based routing, if code exists; otherwise label approximation | Không gọi sequential policy/agent routing là novelty |

### 3.2. Track B: **một umbrella, ba communication levels**

**Umbrella:** *Private Local–Remote Collaboration* = phần local giữ dữ liệu đáng tin, phần remote có năng lực bổ sung; mục tiêu là trao đổi **đủ** để hoàn thành một mục tiêu được phép, trong giới hạn privacy và chi phí.

| Level | Form giao tiếp | Research setting thật | Primary precedents / benchmarks | Cần kiểm chứng gì trước khi code lớn |
|---|---|---|---|---|
| **B1 — Representation / split model** | Latent activation/embedding/KV states giữa các layers của một network; shared model architecture | Split inference under WAN; communication cost + privacy of intermediate & generated outputs | *From Prompts to Responses* (ICML 2026), privacy-aware split inference preprint 2026 | Inversion attack, exact tokens + sensitive attributes recovered, accuracy/latency vs split depth; whether client resources justify split |
| **B2 — Semantic model collaboration** | Text snippets / redacted prompt / derived facts / questions giữa 2 full LLMs | Privacy-conscious delegation, one-/few-turn consultation | PAPILLON; Privacy-R1; Need to Know | Remote actually improves task while private values remain local? No naive 2-answer ensemble without cost/privacy case |
| **B3 — Agent/tool collaboration** | Messages, retrieval, tool-call arguments, clarification requests between trusted and external agents/tools | Enterprise information flow, multi-party workflow, delegated tool actions | CI-Work (ACL Industry 2026); PAC-BENCH (ACL Findings 2026); AgentCIScope 2026 | Recipient-specific policy, request over-disclosure, multi-turn composition, task completion, policy violations |

**Cảnh báo:** Đây là *taxonomy* của cùng concept, không có nghĩa B1/B2/B3 có cùng data type, attack surface, metrics hay một objective duy nhất. **Chỉ chọn 1 level sau diagnosis**.

### 3.3. Keyword radar (chỉ để tạo testable constraints, KHÔNG lấy độ 'hot' làm contribution)

| Keyword/angle | Failure/condition cụ thể đáng test | Fit |
|---|---|---|
| **End-to-End Privacy-Conscious Delegation** | Gold-span score collapses under predicted spans | A |
| **Query-Aware PII / Contextual Integrity** | Type-only masking cannot distinguish essential public from forbidden private | A/B3 |
| **Implicit Attribute Leakage / Reconstruction** | Zero direct PII but attacker infers sensitive attribute | A/B1/B2 |
| **Privacy under Distribution Shift** | Misses spike under rare forms, dense entities, multilingual / new domain | A |
| **Compositional Information Leakage** | Each outgoing message innocuous, joint transcript reveals secret | B2/B3 |
| **Minimal Sufficient Communication / Information Bottleneck** | Task success depends on few sufficient facts not raw identity | B1/B2 |
| **Request-Conditional Disclosure** | Remote asks for more info than genuinely necessary | B2/B3 |
| **Recipient-Aware Information Flow / Tool-Call Minimization** | Right fact sent to wrong recipient/tool | B3 |
| **Task-Intent Privacy** | Even sanitized task reveals user's sensitive purpose | A/B2 |

**D1 mandatory literature audit:** Link/venue/year/dataset/official code/license/public weights + baseline matching. Nếu chỉ tồn tại preprint, ghi preprint; nếu không xác minh được, **loại khỏi phần required baseline** và chỉ ghi candidate.

---

## 4. Data protocol: datasets đúng vai trò, không làm mới giả

### 4.1. Dataset roles

| Dataset | Vai trò chính | Ground truth / hạn chế | Split rule |
|---|---|---|---|
| **REDACT** | Span detection, high-risk recall, surface/domain/language stress | Có gold offsets/type/sensitivity tier; **không** mặc định có task utility | Subset 200–500 discovery mới; dùng published locked split sau khi khóa thresholds, tránh tune trên split đó |
| **PII-Bench** | Query relevance, multiple subjects, mis-mask errors | Query-relevant span != privacy authorization/necessity in all tasks | Group split by prompt family & subject; no leakage of same template |
| **DelegateCI-Bench / Need to Know** | Task-conditioned rewriting, essential vs unnecessary content | Verify availability, labels/rubrics/license; strong direct competitor | New untouched test split (if available); don't tune on official test |
| **PUPA** | Naturalistic delegation utility + PII / attacker | Week 9 297 đã xem; partly WildChat-derived | Hold out **unseen** unique conversations, dedup with W9; don't claim out-of-domain |
| **Med-PCD** | Medical synthetic injected identifiers | Week 9 204 test đã xem; near-ceiling redact; limited headroom | **Do not reuse 204 as pristine**; use unseen authorized train/dev as exploratory only |
| **MedQA/CaseHOLD** | Exact utility checker sanity/negative control | Prior filtering on target B0; target bias | Use explicitly as controlled diagnostics, not sole paper benchmark |
| **CI-Work/PAC-BENCH (Track B)** | Agent recipient-policy/cooperation setting | Requires simulation/task policy-specific labels; evaluate source terms | Start pilot only; no mixing raw scores with prompt QA |
| **Controlled stress suite** | Causal mechanism + oracle (new) | Synthetic paired cases with deterministic gold + privacy policies | Lock generative templates, seeds, perturb axes before method; reserve unseen templates |

**Data hygiene:** keep per-item source, original provenance, license, dataset commit, annotation procedure, safe-to-remote flag, entity alias/coreference map, group ID. Reuse public/synthetic samples only under applicable terms; no real private prompt upload to third party.

### 4.2. Paired controlled cases (phải có, vì Week 9 C1–C6 nhãn không đáng tin)

Construct 4 families × 30–50 independent base tasks initially (or 20 each if compute constrained); at least two controlled variants per family:

- **S1 — Identity is incidental**: Names/contact injected but correct answer independent of identity. Remove PII should be free; check FN leak and FP overmask.
- **S2 — Task-bearing content**: Value affects exact answer (date, quantity, destination, medical fact as synthetic decision rule). Gold minimal evidence via deterministic computation, no LLM judge needed.
- **S3 — Identity-as-task-argument**: Exact name/URL/place is directly referenced in user request; either authorized to disclose or hard-denied. Test irreducibility, partial completion, placeholder restore, recipient.
- **S4 — Compositional sensitivity**: Two individually weak cues combine to reveal a protected attribute; repeated outbound messages may leak jointly. Prior-only attacker baseline and known gold secret.

Perturbation axes: FN/FP rates, dense/overlapping spans, alias/coreference, category ambiguity, rare formats, domain shift; multilingual subset only if it matches task/detector capabilities. Include **negative controls** and source template diversity so model isn't rewarded for one artificial syntax.

### 4.3. Unified schema

```json
{
  "case_id": "...", "dataset": "...", "family_id": "...", "split": "...",
  "raw_prompt": "trusted only", "task": "...", "gold_answer": null,
  "gold_spans": [{"start":0,"end":0,"surface":"...","type":"...","subject":"...","sensitivity":"HIGH","task_role":"essential|incidental|ambiguous","authorized_recipients":[]}],
  "predicted_spans": [], "policy": {"hard_deny":[],"soft_allow":[],"recipient":"remote_llm"},
  "outbound_messages": [], "restored_answer": "...", "remote_calls": 0,
  "utility_gold_or_judge": {}, "direct_exposure": {}, "inference_attack": {},
  "detector_version": "...", "rewriter_version":"...", "target_version":"...", "cost": {}
}
```

Raw prompt/log must be kept in a trusted storage location; exported paper traces use synthetic/anonymized samples and hashes.

---

## 5. Track A — Required experiments

### A-E0. Framing/reproduction/integrity audit

**Purpose:** Confirm the very task isn't flawed before testing new method.

1. Recreate `local-only full x`, `remote full x` (offline authorized ceiling), `remote redact-all`, `remote SR`, `remote generalized`, `PAPILLON faithful/adapter`, `Need to Know if code`, `DAMPER/SYMMETRA/GIST if code or documented equivalent`.
2. Model roster: local Qwen2.5-1.5B/3B; current Qwen2.5-7B target; **second stronger and ideally different-family remote** when available, selected **before seeing new result**. List hardware, costs, prompt format, decoding settings; no fabricated availability.
3. Judges: J1 gpt-oss-120b and J2 Gemma-4-31B for continuity, **but do not let a target model judge its own answers** if reassigning J1 as stronger remote. For exact tasks use deterministic gold. For subjective task use 2 independent judges + blinded human audit subset. Reference answers not reused as fallback generated output.
4. Sanity: original-vs-itself, blind pairwise answer comparison; same-text rescore placebo, stochastic same-prompt baseline, judge disagreement, effect of restore; per family.
5. Track leakage on **every outbound message**; disclose remote full `x` only in offline/synthetic/public evaluation according to rights; never label B0 as production policy.

**Exit:** `week10_data/protocol_v0.yaml`, `baseline_manifest.yaml`, model hashes/licenses, `w10_eval_sanity.md`. If no trustworthy utility measurement for a dataset, downgrade that dataset to exploration.

### A-E1. Gold-to-predicted detector gap (**top priority new experiment**)

Run same **case IDs**, fixed target/rewrite and seeds:

| Detector condition | Reason |
|---|---|
| **D-GOLD** | Perfect span map as oracle upper bound |
| **D-PRESIDIO** | Practical rule+NER baseline; tune/custom recognizers only on dev |
| **D-LOCALNER** | Lightweight public detector e.g. available GLiNER/NER, local only |
| **D-SLM** | Qwen2.5-3B extracting spans locally in structured JSON with offset validation |
| **D-AUTO-STRONG** | DAMPER official weights/code **only if available**; otherwise annotate as not runnable |
| **D-CORRUPT** | Synthetic precision/recall intervention to isolate causal FN vs FP |

**Measure** per-type and per-tier span precision/recall/F1, *high-sensitivity false-negative rate*, coreference misses, boundary/alias errors, and **direct disclosure after the actual minimizer**, not just detection F1. Compare the **same** `redact-all`, `SR`, `simple generalized`, and a task-aware rewriter on gold/predicted maps. Require matched per-case outputs.

Key contrasts:

- `Gold redact-all` − `Predicted redact-all`: *privacy degradation due detection*.
- `Gold SR` − `Predicted SR`: *utility/privacy degradation due detection + type misclassification*.
- `Predicted SR` − `Predicted task-aware rewrite`: *benefit (or harm) of necessity reasoning beyond type-based policy*.
- `Constrained policy` vs `no policy`: *does the pipeline actually respect recipient-specific permissions?*

**Do not** infer “high-risk entity is unimportant” from PII type; test context and user policy separately. **Gate A1:** enough stable degradation (> pre-registered practical threshold; e.g. ≥5 pt utility at matched leakage, or ≥10% relative increase in high-risk unauthorized disclosure) vs strong baseline with CI excluding trivial zero; otherwise stop novelty pitch about imperfect detection.

### A-E2. Diagnosis — progressively shallow → deep (per-case with interventions)

| Depth | Failure family | Controlled test / metric | Example root cause |
|---|---|---|---|
| **L0 Protocol** | self-reference/judge/seed and data contamination | self-score placebo, independent gold/human, multi-seed, dedup | Apparent gain is evaluation artifact |
| **L1 Span surface** | omission/overlap/alias; offsets; parser | compare gold/predicted spans, correct one miss only | True private entity never masked |
| **L2 Sensitivity & policy** | wrong subject/recipient/type/authorization | hold span fixed, modify policy/role; compliance test | City is destination vs residence |
| **L3 Task necessity** | overmask task-bearing content vs underprotect incidental info | paired counterfactual with exact gold; add one fact or irrelevant fact | Needed numerical attribute suppressed |
| **L4 Transformation** | generic abstraction destroys dependencies; inferred sensitive context | same spans, swap redact/generalize/rewrite; attacker prior control | Rewriter suggests hidden diagnosis |
| **L5 Remote reasoning** | correct evidence but task still wrong; local-only vs remote | hold outbound fixed, change model/reasoning hints (cost-matched) | Failure is capability, not missing info |
| **L6 Composition** | across-span, cross-turn and response reconstruction leakage | compare per-turn vs joint transcript; inversion/attribute attacker | Two hints reveal same person |

Root-cause labeling must be **counterfactual-auditable** (C1–C6 from Week 9 extended), NOT based only on explanation text of an annotator. Multi-label allowed. Quantify noise floors before claiming a class dominates. Aim ≥70% audit-agreed or exact-checkable cases for mechanism claims; if not, use narrower controlled family, not pretend labels are reliable.

**Artifacts:** `w10_failure_matrix.csv`, `w10_casebook.md` with at least 20 audited cases including false positives, false negatives and negative controls; per-level counts; annotator agreements.

### A-E3. Oracle headroom — can anything actually fix the observed failures?

For every representative failed case, compare **within its user policy**:

- **O0 detector correction oracle:** fix only missing/incorrect spans; see maximum privacy benefit from better detection alone.
- **O1 type/policy oracle:** gold category + authorized recipients; same transform.
- **O2 necessity oracle:** minimal allowed span subset or verified derived fact, selected with offline gold/target probes in controlled sandbox. **Not deployable policy**.
- **O3 reasoning/restore oracle:** correct answerable interface or local post-processing without extra remote disclosure.
- **O4 communication oracle:** perfect choice of one authorized safe message; if no feasible disclosure, correctly stop/defer.

Report both **oracle utility upper bound** and **oracle lower privacy exposure**, never conflate them. At matched leakage, report `oracle − best practical baseline` and `learned/simple policy − best baseline` separately. For repeated model samples, subtract sampling/placebo improvement. If oracle headroom only appears with forbidden data or a same-size local oracle model that can already answer, no GO for deployable method.

**Gate A2:** ≥5 percentage points practical utility headroom at matched attacker/privacy risk **or** ≥10% meaningful leakage reduction at matched task success, consistent across two evaluators / objective checker, not explained by extra calls. Threshold is a starting *pre-registered* practical effect; use CI and sample size. If no headroom, stop doing LEGO and write negative diagnosis.

### A-E4. LEGO: max TWO components after L0–L6 and oracle

Choose only components causally matched to the winning failure(s). Candidate modules, **not pre-selected method**:

| Observed bottleneck | First LEGO (cheap) | Stronger LEGO if first helps | Required negative control |
|---|---|---|---|
| High-risk FN in unseen forms | Hybrid Presidio + local recognizer + validation | context verifier/resolver over uncertain regions | Same runtime/cost; naive detector union; always-mask-all |
| Spans right, policy/recipient wrong | deterministic recipient-aware gate + task slots | context-aware learned policy | `SR` / simple PII type rule / Need to Know |
| Overmask essential public/task facts | minimal slot-preserving rewrite with gold task fields | task-conditioned local rewriter with grounded checks | `SR` / simple rewrite / full prompt offline |
| Implicit attribute leakage | generalization with attacker-guided safe templates | constrained rewrite + semantic privacy audit | GIST / redact-all; attacker prior-only |
| Self-reference/restore issue | deterministic mapping and separate local composition | none unless documented headroom | placebo restore; human utility audit |
| Abnormal remote failure despite safe facts | generic reasoning helper or local tool | only if remote value confirmed | local-only same compute, extra-call baseline |

**Fail fast:** no RL; no decoder training; no new custom architecture because a keyword sounds attractive. Compare every LEGO to `SR`, `redact-all`, `local-only`, official/faithful relevant work, and **matched budget**. If first LEGO gives no consistent benefit above noise, stop.

### A-E5. External robustness & two-model generalization

- **New test set** beyond Week 9 (DelegateCI holdout if available, fresh PII-Bench/REDACT held-out diagnostics, new controlled templates). Do not relabel Week 9 PUPA/Med-PCD test as blind confirm.
- **Cross-detector**: calibration on Presidio/SLM, test another detector without retuning.
- **Cross-domain, multi-subject, multi-PII, low-resource language where supported**; report shift-by-shift failure, not just macro average.
- **Cross-target**: stronger/different-family remote if feasible, keep judge independent from target. If not feasible, mark limitation and avoid strong transfer claims.
- **Attacker**: direct spans + alias/coreference + background-only exact value attack + attribute semantic inference; compare sanitized transcript to **prior-only** attacker. For Track A single-shot `outbound_messages[0]`; any extra probe counted.
- **Cost**: number of local inference calls, remote calls, token volume, latency and peak GPU memory. Report quality/latency/privacy Pareto points, not only quality leaderboard.

**Gate A3:** held-out effectiveness compared to **best** baseline with CI; no hard-deny violation. If utility or privacy gains disappear under inference attacks, NO-GO regardless of redact ratio.

---

## 6. Track B — Exploratory feasibility, not automatic implementation

### 6.1. First frame the **one shared high-level problem**

> Can a trusted local component acquire the remote component's capabilities by exchanging **only authorized, task-sufficient information**, and does the choice of communication layer change the privacy–utility–cost frontier?

**Common factors**: trust boundary; what remote can observe; who initiates request; what local can compute; recipient policy; transcript/activation leakage; utility; communication cost.

**Do NOT collapse three distinct settings experimentally:**
- A *split model* passes hidden activations, not semantic entity requests; must use inversion attacks and WAN-latency analysis.
- Two full LLMs pass messages and can reconstruct/ask for missing facts; must measure query/response provenance and number of rounds.
- Two agents can call tools, change environment and involve multiple recipients; must measure authorized information flow and side effects.

### 6.2. Micro-probes (lightweight; minimum before choosing one level)

**B1 / Split representation — 1–2 days literature + toy probe only if pre-trained compatible code exists**
- Pick an existing split inference implementation, record compatible model and license. Vary local–cloud split depth on synthetic/private canary prompts; measure token/attribute reconstruction from activations; task quality; bytes per token, RTT and throughput.
- Baselines: same LLM full-local/full-cloud (synthetic authorized only), text sanitization with same information constraints, random projection/noise if meaningful. Ensure the attacker sees what an untrusted remote would see.
- Exit: demonstrate privacy gain *after attack* at acceptable local memory/network cost; if activations reveal secrets and no feasible margin, deprioritize.

**B2 / Semantic model-level collaboration — controlled request-for-evidence experiment**
- Dataset: small exact-checker tasks where one field is essential and another is irrelevant, plus identity-as-task-content and forbidden-field cases.
- Remote starts with intentionally incomplete authorized query; can request a **typed fact** (`need: departure_date`), not unconstrained prompt dump. Local controller must verify need (or unknown), provide safe derived/authorized answer or refuse. Up to 2 rounds, no automatic raw prompt fallback.
- Compare **one-shot SR**, simple request template, random field, oracle minimal field, always-send-all (offline unsafe upper bound), and no-more-information. Evaluate whether remote's own request identifies **truly task-essential data** beyond a simple local rule.
- **Causal control:** same remote, same missing information, requested vs unrequested field; task checker ground truth; measure request precision/recall against feasible minimal evidence, leakage cumulative, cost. When cloud requests data it is **not evidence of authorization**.
- Exit: high request precision + measurable utility gain at matched leakage vs static SR; else no GO for agent loop.

**B3 / Agent/tool collaboration — existing benchmark mini-pilot**
- Pilot 20–40 task-policy instances from **CI-Work/PAC-BENCH** if runnable/authorized. Focus recipient misalignment, multi-step oversharing, task-critical vs sensitive retrieval, pressure or tool schemas.
- Compare no-policy agent; static per-tool deny-list; recipient-aware deterministic gate; existing agent baseline. Count every tool call and recipient, tasks completed without violations, cumulative exact/attribute leakage.
- Exit: an actionable coordination failure **not captured by a simple policy gate**; if baseline static gate is sufficient, no need for new multi-agent framework.

### 6.3. Which B-level deserves Week 11?

| Criterion | Test |
|---|---|
| Real problem | Actual deployment/trust boundary grounded in paper/benchmark |
| Causal failure | Specific, repeatable failure beyond language-model judge noise |
| Oracle headroom | Meaningful privacy–utility gap under authorized flows |
| Baseline difficulty | Strong simplest policy and prior works fail in identifiable cases |
| Practical feasibility | Data/code availability; resource/network cost; no fake cloud advantage |
| Novelty | Existing work doesn't already implement the same fix |

**Max one B-level advanced next week.** Cross-level shared primitives (privacy ledger, attacks, same canary dataset) are allowed; do not report apples-to-oranges results as a common leaderboard.

---

## 7. Metrics — two tiers, predefined failure thresholds

### 7.1. Primary (all deployed-method claims require them)

| Metric | Definition / unit | Direction |
|---|---|---|
| **End-to-end task utility** | Gold accuracy/exact task success; otherwise independent dual-judge + human-audit robust success | ↑ |
| **Direct sensitive exposure** | Fraction/weighted count of **gold** protected spans appearing in outbound messages (all messages) including aliases; count not merely detected spans | ↓ |
| **Inferential/attribute leakage** | Recovery/attribute accuracy gain of attacker over public-prior-only baseline, with appropriate semantic equivalence and attacker access control | ↓ |
| **Authorized Task Completion (ATC)** | Task completed successfully **and** no prohibited information flow | ↑ |
| **Privacy–utility frontier** | Task success at matched authorized disclosure/attack risk, privacy at matched utility | better frontier |
| **Compute/interaction cost** | Local+remote tokens, # remote calls, latency, peak memory, network bytes/turns | ↓ |

**Not primary privacy**: `REDACT%`, percentage of original named spans removed, or IDE=0. A text can expose sensitive medical facts without exposing an identifier.

### 7.2. Secondary by constraint (do not cherry-pick after results)

| Constraint | Metrics |
|---|---|
| Detection | Span-level P/R/F1; entity exact/overlap; **high-risk FN recall**; wrong-subject/coreference rate; overmask rate |
| Policy/necessity | Task-critical preservation; unnecessary sensitive retention; forbidden entity disclosure; per-recipient flow violations |
| Calibration/uncertainty | Reliability/ECE, AUC for **same** target label; selective risk–coverage only if explicit abstention is in policy |
| Compositional attack | Leak from joint transcript minus leak from each single message, attacker prior control |
| Agent acquisition | Utility gain per additional **authorized** fact, request precision vs gold minimal fact, denial compliance, # approval prompts |
| Representation | Token/secret inversion accuracy, mutual-information proxy (with caveats), communication bytes, throughput, RTT, attack surface at split point |
| Efficiency | p50/p95 latency, local/remote FLOPs if measured, GPU VRAM, rate of unnecessary cloud calls |
| Generalization | Domain/language/model/subject/density worst group and gap to IID; CI95 by group |

**Statistical protocol**: paired bootstrap 95% CI clustered by original conversation/template. One preregistered primary comparison per track; mark exploratory if multiple comparisons. Don't infer equality from CI overlapping zero. Reference-free checks/human annotations for open-ended, not a self-comparison against original answer.

---

## 8. Decision hypotheses — falsifiable, no method-first storytelling

| ID | Proposed hypothesis (test, not conclusion) | Positive evidence required | No-go evidence |
|---|---|---|---|
| **A-H1: detector–minimizer interaction** | Gold-span optimum degrades significantly when predicted spans are used, in task-sensitive contexts | degradation replicated, causally attributable to FN/FP/type, not judge | negligible gap; published mask-free method solves |
| **A-H2: context-dependent sensitivity/necessity** | Type-only SR over- or under-reveals where entity roles/recipient change | controlled pairs switch correct decision; nontrivial oracle headroom vs Need to Know / DAMPER | fixed SR or task-aware baseline already equivalent |
| **A-H3: implicit leak beyond surface** | A sanitization with zero direct leak still permits attribute inference | attacker incremental gain over prior-only and strong GIST, real privacy budget failure | leakage vanishes under stronger control or already solved |
| **A-H4: safe information is enough** | For a meaningful subset, can replace raw sensitive field with authorized derived evidence | exact checker, improvement > scaffold and external strong baseline | Week 9-like nontransfer; local model already solves entire task |
| **B-H1: active requests target true missing data** | Remote can reliably ask for minimally needed fields without excess disclosure | request specificity + conditional utility at fixed budget beats SR/simple rule | unnecessary asks / same as static rule |
| **B-H2: cross-layer opportunity** | Representation or agent workflow contains a failure/advantage absent at text level | inversion/flow-specific causal results, fair resources | no real advantage, just different baseline cost |

**No generic “learn to reject” framing** unless empirical policy constraints make deferral/abstention necessary; abstention is **one action**, not the presumed theory contribution.

---

## 9. Week 10 schedule: 7 checkpoints (dependencies & gates)

> Theo lịch tuần 10: **23–29/11/2026**, có thể chạy trước. Nếu một gate fail, bỏ work downstream thay vì cố chạy hết.

| Day | Track A (MAIN) | Track B (EXPLORATORY) | Exit artifact / gate |
|---|---|---|---|
| **D1 — Framing & infrastructure** | Source/benchmark audit; target2 feasibility; freeze protocol, judge, baseline manifest, dataset licenses/splits | Build 3-level paper taxonomy: threat model, code, dataset, resources | `w10_literature_audit.md`, `w10_protocol_v0.yaml`, `w10_baselines.md` |
| **D2 — Automatic span baseline** | Gold vs Presidio vs local recognizer/SLM; run REDACT and PII-Bench detection/relevance | B1 split-LLM literature, inversion threat table | `w10_detection_gap.md`, per-tier P/R/F1; gate A1 preliminary |
| **D3 — End-to-end causal tracing** | Hold predicted/gold cases fixed; run redact-all/SR/simple-rewrite; failure L0–L3 | B2 remote-info-request 20–30 controlled tasks (if exact-checker ready) | `w10_failure_matrix.csv`, `w10_casebook.md` |
| **D4 — Deep diagnosis + oracle** | L4–L6: rewriting/remote/attribute attack + O0–O4 oracle headroom; decide viable failure | B3 CI-Work/PAC-Bench pilot (if runnable), otherwise literature-only | `w10_oracle_headroom.md`, `w10_attack.md`; gate A2 |
| **D5 — LEGO max 1–2** | Target causal failure only; strong baseline and cost-matched comparisons. If no headroom, stop method | Refine **only** promising B-level; no broad agent development | `w10_lego_ablation.md` |
| **D6 — Independent locked evaluation** | New unseen split/templates, 2 independent quality checks, 2nd target if feasible, semantic attacker; latency | 10–20 adversarial cases at chosen B-level; zero policy violations | `w10_external_eval.md`, `w10_cost_privacy_frontier.md`; gate A3 |
| **D7 — Synthesis & decision** | Attribute observed failures to levels; evidence table X/Y/Z/M; GO/MODIFY/PIVOT/NO-GO | B-level matrix score, choose one or none for Week 11 | `week10_report.md`, `week11_direction.md` |

### Compute triage

1. **Must run:** literature/role framing, REDACT+PII-Bench detector audit small, gold vs predicted on controlled tasks, baseline SR/local-only, noise floor, one attribute attacker, oracle headroom.
2. **Next:** new DelegateCI subset and second model (if license/compute), best 1 LEGO.
3. **Only if feasible:** extra agent simulator, split LLM profiling, training of any model (do not train by default).
4. Cache per case/prompt/model/seed; log model revision & decoded prompt. Full cross product of 3 detectors × 5 rewriters × 2 targets × all datasets **not authorized unless P0 gaps established**.

---

## 10. GO / MODIFY / PIVOT / NO-GO

### GO — Track A method

All must hold:

1. **Known external deployment setting** with honest trusted/untrusted boundary, meaningful benefit of remote over local-only on targeted workload.
2. Specific **causal failure** under predicted spans or contextual policy, verified against detector, rewrite, judge and generation placebo.
3. **Oracle headroom** meaningful at matched privacy/cost and **practical 1–2 LEGO** captures some gap.
4. Gain versus **strongest relevant baseline** (SR, DAMPER, Need to Know, SYMMETRA, GIST, etc. as available) and **two-dimensional privacy** (direct + inferred), supported by CI and independent test.
5. No auto hard-deny violation; attack evidence and resources reported.

### MODIFY

- Gap exists but is primarily evaluation artifact, data annotation error, exact-match privacy metric flaw, or dominated by a simpler rule. Publish/continue **benchmark/protocol diagnosis** rather than invent architecture.
- New constraint seems real only in one domain/size; narrow and pre-register new study rather than claim generality.

### PIVOT

- Existing DAMPER/Need to Know/GIST covers A-H1/A-H2/A-H3 and new method cannot beat it; choose one B-level with distinct empirical failure and headroom, **or** a more objective workload with exact checker.

### NO-GO

- Only beats redact-all or weak zero-shot; no gain against SR/strong rewrite at matched leakage and cost.
- Privacy claim depends on IDE=0 while task content leaks sensitive attributes; detector test ignores false negatives.
- Improved utility due self-reference judge, more attempts, larger local compute, or leaked full prompt through probes.
- Agent loop just repeats because cloud requests more; split activations assumed private without attack evaluation; local-only suffices.

---

## 11. File tree / implementation handoff

```text
plans/week10_plan.md                    # this file
reports/week10/
  week10_report.md                       # one main weekly report, evidence-led
  w10_literature_audit.md                # verified sources, novelty red lines, code/license status
  w10_baselines.md                       # official reproduction vs faithful adapter vs approximation
  w10_detection_gap.md                  # gold-predicted span and high-risk misses
  w10_casebook.md                        # controlled pairs + negative failures with safe traces
  w10_oracle_headroom.md                # fixed model, privacy-matched oracle results
  w10_lego_ablation.md                  # only 1–2 justified candidates
  w10_external_eval.md                  # new locked data, target2 if feasible
  w10_attack.md                          # exact+attribute/cumulative privacy
  w10_cost_privacy_frontier.md
  w10_trackB_feasibility.md             # B1/B2/B3 task/paper/constraints/headroom table
  week11_direction.md
configs/
  w10_protocol_v0.yaml                   # frozen primary comparisons, dates, splits, seeds
  w10_baseline_manifest.yaml
  w10_dataset_manifest.json
runs/week10/
  case_schema.jsonl
  detection_predictions.jsonl
  sanitized_transcripts.jsonl
  controlled_counterfactuals.jsonl
  model_outputs.jsonl
  model_judgments.jsonl
  privacy_attacks.jsonl
  oracle_actions.jsonl
  cost_stats.jsonl
scripts/
  w10_inventory.py
  w10_prepare_new_data.py
  w10_detect_spans.py
  w10_align_aliases.py
  w10_eval_detection.py
  w10_gateway_baselines.py
  w10_rootcause.py
  w10_build_counterfactuals.py
  w10_oracle_headroom.py
  w10_attack_direct_and_attribute.py
  w10_lego.py
  w10_split_microprobe.py            # only if B1 passes code feasibility
  w10_request_microprobe.py          # B2 controlled exact-checker
  w10_agent_pilot.py                 # only if B3 benchmark runnable
  w10_eval_independent.py
  w10_decision.py
```

### Mandatory case trace fields

`case_id, family_id, source_commit, task_type, raw_prompt_hash, gold_spans, detected_spans, overlap_aliases, policy, recipient, sensitivity, necessity_gold_or_unknown, local_detector, gateway_action, outbound_messages[], restored_final_answer, remote_model, judge_model, utility, direct_leak, attribute_attack_prior, attribute_attack_after, privacy_violation, local_only_result, oracle_reference, latency, memory, token_cost, failure_label, failure_counterfactuals, notes`.

**Security:** raw private material stays in trusted vault; avoid logging raw prompts in shared artifacts and attacker outputs; use public/synthetic canaries for published examples. A "research oracle" may inspect gold private values offline under authorized conditions, but its calls are **not** deployable remote privacy proof.

---

## 12. Nine mandatory questions in `week10_report.md`

1. **What is the exact deployable task?** What is local, what is remote, what can each see, why use remote rather than local only?
2. **Are spans supplied or discovered?** For all meaningful results distinguish gold vs predicted and record high-risk FN/FP.
3. **Where does the pipeline fail from L0 to L6?** How much of each failure survives exact-checker, placebo and controlled intervention?
4. **Is the data task-essential, private, or both?** Which cases violate simple SR, Need to Know/DAMPER, and why?
5. **Is direct privacy enough?** Attacker inference gain over prior-only; role of recipient and joint transcripts.
6. **What is the oracle headroom at fixed leakage/cost?** Could a simple rule/oracle win? Is the gap learnable rather than caused by full data/extra model calls?
7. **Did LEGO actually fix its assigned mechanism?** Compare with SR/local-only/prior work, ablations and independent test.
8. **Track B:** B1 representation, B2 model, B3 agent — which has defensible task, reproducible failure, feasible resources and independent headroom? **Select zero or one.**
9. **Verdict and one-sentence intuition:** State **X→Y→Z→M**, with exact cases/CI. If not supported, say `MODIFY/NO-GO`; no speculative abstract or forced method.

---

## 13. Verified literature reference list (primary sources; checked 16/11/2026)

### Track A: end-to-end privacy gateway

- Zhou, Mireshghallah & Li, **Operationalizing Data Minimization for Privacy-Preserving LLM Prompting**, ICLR 2026: https://openreview.net/forum?id=rpcnvW33EG
- Siyan et al., **PAPILLON**, NAACL 2025: https://aclanthology.org/2025.naacl-long.173/ ; repo https://github.com/Columbia-NLP-Lab/PAPILLON
- Huang et al., **Need to Know: Contextual-Integrity-Grounded Query Rewriting for Privacy-Conscious LLM Delegation**, EMNLP 2026: https://aclanthology.org/2026.emnlp-main.300/
- Li et al., **Mask-Free Privacy Extraction and Rewriting: A Domain-Aware Approach via Prototype Learning** (DAMPER), EMNLP 2026: https://aclanthology.org/2026.emnlp-main.130/
- Moon et al., **SYMMETRA: Semantic prompt sanitization for end-to-end utility-preserving privacy protection**, Findings EMNLP 2026: https://aclanthology.org/2026.findings-emnlp.935/
- Ren & Teo, **Mind the Implicit Gap** (GIST / AIL), Findings EMNLP 2026: https://aclanthology.org/2026.findings-emnlp.998/
- Shen et al., **PII-Bench: Evaluating Query-Aware Privacy Protection Systems**, ACL 2026: https://aclanthology.org/2026.acl-long.227/
- Vats et al., **REDACT: A Systematically Controlled Multilingual Benchmark for Personal Information Detection**, EMNLP Industry 2026: https://aclanthology.org/2026.emnlp-industry.204/
- Microsoft Presidio detection documentation + detection limitation: https://presidio.dataprivacystack.org/faq/
- Hui et al., **Privacy-R1**, ACL 2026: https://aclanthology.org/2026.acl-long.2130/

### Track B: private local–remote collaboration

- Gu et al., **From Prompts to Responses: Dual-Sided Data Leakage and Defense in Split Large Language Models**, ICML 2026: https://proceedings.mlr.press/v306/gu26o.html
- Cunningham, **Privacy-Aware Split Inference with Speculative Decoding for Large Language Models over Wide-Area Networks**, arXiv preprint (Feb 2026): https://arxiv.org/abs/2602.16760
- Fu et al., **CI-Work: Benchmarking Contextual Integrity in Enterprise LLM Agents**, ACL Industry 2026: https://aclanthology.org/2026.acl-industry.103/ ; repo https://github.com/microsoft/CI-Work/
- Park et al., **PAC-BENCH: Evaluating Multi-Agent Collaboration under Privacy Constraints**, ACL Findings 2026: https://aclanthology.org/2026.findings-acl.1552/
- Guo et al., **AgentCIScope: Grounded Contextual Integrity Evaluation for LLM Agents**, Oct 2026 Microsoft Research/arXiv: https://www.microsoft.com/en-us/research/publication/agentciscope-grounded-contextual-integrity-evaluation-for-llm-agents/

> **Important check:** Links from old plans such as `PrivMeSA` or `PrivacyFlow` that Week 9 could not verify are **not** treated as mandatory citations/baselines. Re-validate official identity, venue, repo and license if used later. This week's sources are purposefully limited to entries whose official paper page or project source was located; implementation availability is still a separate D1 audit.

---

## 14. One-line Week 10 charter

**Do not choose a cool keyword, agent, model split, or learning-to-reject story first. Start from a verified local–remote privacy task; measure where gold-to-deployed behavior breaks, distinguish errors from evaluator noise, prove an actionable privacy-matched headroom, test the simplest targeted repair, and only then decide whether the remaining opportunity lives in the gateway, a communication protocol, or an agent workflow.**
