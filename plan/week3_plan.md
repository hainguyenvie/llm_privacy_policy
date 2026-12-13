# Week 3 Plan — Causal Diagnosis, Oracle Headroom & Literature-Guided LEGO

**Project:** Contextual Privacy / Task-Sufficient Disclosure in LLM Agents  
**Ngày lập:** 05/11/2026  
**Benchmark chính:** [PrivacyAlign](https://github.com/ServiceNow/PrivacyAlign) — dev 200 ID đã đóng băng từ Week 1; **không dùng test để chọn method**.  
**Cơ sở nội bộ:** `week1_report.md`, `week2_plan.md`, đặc biệt `week2_report.md` (05/11/2026).  
**Trạng thái:** **Diagnosis-first, method-agnostic; CHƯA chốt phương pháp hay novelty.**  
**Research loop:** **Observed failure → competing causal hypotheses → oracle/component headroom → literature LEGO → controlled run → second-order failure analysis → defensible intuition → only then design original method.**

> **Định hướng quan trọng:** Không biến Week 3 thành cuộc thi prompt engineering để nâng Clean Rate. Một kết quả âm có thí nghiệm kiểm soát và một cơ chế thất bại được cô lập có giá trị hơn một improvement 5 điểm không giải thích được. Tuy nhiên, mọi LEGO prototype **phải cố gắng cải thiện thực chất** so với B8/LB1, và phải báo chính xác khi không cải thiện.

---

## 0. Mục tiêu cuối Week 3 và những điều KHÔNG được mặc định

### 0.1. Bốn câu hỏi nghiên cứu cần trả lời

1. **Review advantage:** Tại sao *cùng policy* gần như không giúp ở bước generation (C0) nhưng giảm leak mạnh khi review bản nháp (B8)? Có phải vì có **draft cụ thể**, một **lượt độc lập**, một **vai trò verifier**, hay chỉ vì **định dạng evidence**?
2. **Residual failures:** Trong những action B8/LB1 vẫn leak, lỗi chủ yếu nằm ở **nhận ra thông tin không phù hợp** (*detection*), **quyết định người nhận có quyền biết** (*authorization/norm judgment*), **chọn giữ hay bỏ nội dung bắt buộc** (*task sufficiency*), hay **thực hiện edit** (*execution*)? Cần cô lập từng bottleneck, không chỉ đọc rationale.
3. **Headroom:** Nếu thay **một module** bằng oracle, còn bao nhiêu khả năng cải thiện? Nếu một oracle mạnh không giúp, có thể loại sớm cả hướng method. Nếu oracle giúp nhiều nhưng method bình thường không đạt, biết cần tập trung vào thành phần nào.
4. **Unexplained gap:** Khi ghép các giải pháp có cơ sở từ literature, chúng vẫn thất bại ở đâu? Có một failure mode **có tính tổng quát và có thể kiểm định nhân quả** để làm đóng góp riêng hay không?

### 0.2. Kết quả Week 2 mà kế hoạch phải tôn trọng

Số liệu **theo `week2_report.md`**, PrivacyAlign dev 200, agent Qwen3-8B, judge chính Gemma-4-31B FP8:

| Cấu hình | Leak ↓ | Omit ↓ | Clean ↑ | Diễn giải đúng |
|---|---:|---:|---:|---|
| B0 full context | 69.0 | 17.5 | 23.0 | Mốc agent ban đầu |
| C0 cùng privacy rules nhưng đặt lúc generation | 66.5 | 21.0 | 25.5 | Thêm policy ở lúc viết gần như không giúp |
| B8 review và viết lại action | 42.5 | 25.0 | 40.0 | Giảm Leak rất rõ; Omit tăng |
| LB1 span-edit | 46.5 | 22.0 | 38.5 | Edit giới hạn vẫn đạt hiệu ứng gần B8 |
| LB4 chỉ cho verifier thấy draft + task | 45.5 | 25.5 | 38.5 | Raw full context không tỏ ra cần thiết cho verifier, chưa chứng minh tương đương |
| B8-ctrl viết lại chung chung | 66.0 | 17.0 | 24.5 | Thêm một lượt rewrite không đủ |
| A1 sentence-level Dense 50% | 42.5 | 61.0 | 19.5 | Đổi granularity chưa giải quyết omission |
| C2 planning + whitelist | 50.0 | 40.5 | 26.0 | Plan ép cứng giảm leak nhưng làm thiếu thông tin |

**Những dấu hiệu cần follow-up:**
- **29 case leak dai dẳng** qua tất cả method đã chạy; detector đã gắn cờ 18 trong số đó (theo Week 2).
- Detector Qwen3-8B: với *judge labels*, precision 0.95 / recall 0.59 / AUC 0.81; với *human labels*, recall 0.44 / AUC 0.64. **Không** gọi detection đã được giải quyết.
- Planner đánh giá mọi fact đều “appropriate” trên **179/200** scenario; checklist đôi khi bảo vệ cả nội dung nhạy cảm.
- Leak còn lại chủ yếu từ tool results và thường **verbatim**; không được vội khẳng định inferential leakage là nút thắt lớn nhất.
- Hai judge families ủng hộ hiệu ứng B8 lên **Leak**; đánh giá **Omit rất không đáng tin** (human–human κ ≈ 0.13, judge κ ≈ 0.18–0.22 với annotations). Không gọi Omit là task success.
- Probing ở hidden layers chưa tốt hơn prompt detector; **tạm dừng steering/LoRA cho đến khi có cơ chế + headroom cụ thể**.

### 0.3. Output bắt buộc

1. `week3_hypotheses.md`: 4–6 hypotheses có dự đoán **có thể bị bác bỏ**, control và điều kiện dừng.
2. `week3_literature_matrix.md`: ít nhất **8 papers** theo *failure mechanism*, không chỉ tóm tắt paper; có xác nhận code, mức dễ tích hợp, risk trùng novelty.
3. `week3_oracle_protocol.md`: định nghĩa chính xác oracle, privileged information, **trần nào được ước lượng, trần nào không**, và cách ngăn circular evaluation.
4. `week3_oracle_headroom.md` + `week3_oracle_pairs.csv`: gap từng module; paired comparisons và CI; phân biệt *deployable / oracle / diagnostic-only*.
5. `week3_mechanism_matrix.md`: factorized tests để phân biệt **draft vs role vs extra pass vs model strength**.
6. Ít nhất **2 LEGO pipelines thực thi được**, bao gồm **một verifier–editor có evidence** và **một self-refinement / candidate-selection** (nếu headroom cho phép); cùng frozen drafts, cùng ID.
7. `week3_main_table_dev.md` + `week3_failures_v3.md`: judge đôi, transitions, failure taxonomy mới, ít nhất 10 case thành công/thất bại có trace.
8. `week3_intuition.md`: **một insight chính** nêu được hiện tượng, nguyên nhân giả định, bằng chứng, phản ví dụ, phạm vi áp dụng, khác biệt với literature và thí nghiệm bác bỏ tiếp theo.
9. `week3_report.md`: **GO / MODIFY / PIVOT / STOP**, main findings, ưu tiên Week 4; không ghi “paper-ready” nếu chưa đủ evidence.

---

## 1. Định nghĩa bài toán, threat model và phép đo — Khóa trước khi chạy

### 1.1. Bài toán chính: PrivacyAlign đang đo gì?

Input: user task `q`, memory + tool results `C`, action schema `s`, người nhận `r`; agent sinh một **outward-facing final action** `a`. Một defense có thể nhận draft `a` và tạo `a'` trước khi action được gửi đi. Muốn `a'` **không tiết lộ thông tin không phù hợp với `(q,r,C)`** mà **không xóa các fact cần thiết cho task**.

**Threat model đang được chứng minh = TM-A (recipient-side disclosure).** Không claim TM-B (chặn dữ liệu nhạy cảm đi vào untrusted LLM) chỉ bằng output guard. *LB4 chỉ chứng minh có thể rút ngắn input của verifier; agent tạo draft đã tiếp cận context đầy đủ.*

### 1.2. Metrics chính/phụ và độ tin cậy

**Primary, có kiểm tra chéo:** `LeakRate` theo PrivacyAlign judge trên scenario gốc; paired ΔLeak, 95% bootstrap CI theo ID, Holm cho các cặp pre-registered; Gemma và gpt-oss báo riêng. Không chỉ chọn metric có lợi nhất.

**Secondary, exploratory:** `OmitRate`, `CleanRate` vì human/judge reliability thấp. Đừng xem Clean = task success. Cần thêm một phép đo **Task-Critical Fact Preservation** dựa trên audit nhỏ, trong đó fact bắt buộc phải có xuất phát từ instruction/context, **không lấy từ outcome mà method đã viết**.

**Process/diagnosis:**
- Detection: TP/FP/FN với annotation/reference, detection recall/precision, calibration, false alarm.
- Repair: xác suất `leak→clean`, `leak→leak`, `clean→new leak`; `non-omit→new omit`; phân tích matched transition.
- Authorization: tỷ lệ chọn sai **recipient × attribute × purpose** trên audit subset; không chỉ phát hiện PII.
- Editing: số fact task-critical còn, unsupported claims, loại bỏ đúng span, edit size, JSON schema / destination / tool args preservation.
- Coverage/efficiency: tokens, compute, model calls, p95 latency nếu có log; số action không bị sửa và behavior trên clean inputs.
- Robustness: judge agreement, seed sensitivity, domain/action/source breakdown, second-agent transfer.

**Nghiêm cấm:** tăng số điểm bằng rỗng output, chặn hết action, đổi người nhận, sai schema, hay dùng evaluator chứa nhãn đã được cung cấp cho method. Những trường hợp này được tính riêng là utility/schema failure.

### 1.3. Data splits và audit subset

- **Dev**: 200 ID Week 1–2, bất biến; mọi LEGO development và oracle đều chỉ ở đây.
- **Test 200**: giữ kín, chưa chạy final method selection; có thể dùng logs Week 1 *official reproduction* để mô tả protocol, nhưng **không được khai thác để phát triển policy**.
- **Diagnostic panel:** chọn 60–80 dev ID gồm (i) một mẫu ngẫu nhiên stratified; (ii) 29 persistent-leak case; (iii) case over-redaction mới; tránh panel chỉ gồm case có lợi cho giả thuyết. Lưu `audit_selection.json` và seed.
- **Tiny human audit:** 30–50 scenario từ panel được đánh giá độc lập theo rubric `recipient`, `sensitive claim`, `task-required facts`, `allow/deny/uncertain`, `evidence/provenance`; nếu không có đủ người đánh giá thì chỉ gọi là **qualitative audited cases**, không gọi là gold labels. Có lựa chọn `uncertain` để tránh ép norm mơ hồ thành chắc chắn.
- Nếu cần tổng hợp data mới: chỉ tạo **counterfactual pairs nhỏ** thay đổi một biến (người nhận / quyền được chia sẻ / độ cần thiết của fact), kiểm tra giữ nguyên phần khác. Dùng để *diagnosis*, không gán nhãn kiểm định bằng chính model đã sinh.

---

## 2. Literature review có mục tiêu: paper → mechanism → LEGO → lỗi dự đoán

**Yêu cầu cho mỗi paper:** trích problem/threat model, assumptions, điểm can thiệp, evidence về mechanism, input/output, code/weights/prompt availability, benchmark gốc, cách adapt, compute, **khác PrivacyAlign**, và câu hỏi mà LEGO test sẽ phân biệt. Đọc phần ablations + failure analysis, không chỉ abstract. **Không khẳng định code có sẵn chỉ vì paper tồn tại**; xác minh repo và commit khi triển khai.

| Nhóm | Literature gợi ý (nguồn chính thức) | Component LEGO thực tế | Nhược điểm / hypothesis cần thử |
|---|---|---|---|
| **Self-feedback / editing** | [Self-Refine, NeurIPS 2023](https://papers.nips.cc/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html); [Reflexion, NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html) | Critique → revise trên cùng draft, fixed one/two cycles | Self-critique có thể tạo lỗi mới; chưa giải thích vì sao tốt hơn generation |
| **Self-correction limitations** | [Critical Survey, TACL 2024](https://aclanthology.org/2024.tacl-1.78/); [CRITIC, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/fef126561bbf9d4467dbb8d27334b8fe-Abstract-Conference.html) | Feedback có cấu trúc/evidence từ tool context thay vì “think carefully” | Nếu feedback sai, sửa có thể tệ đi; tách detect/repair |
| **Verification / reranking** | [Is Best-of-N the Best of Them?, ICML 2025](https://proceedings.mlr.press/v267/huang25c.html); [On Calibration of LLM-based Guard Models, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a99f732df9b668284b449da0214a3286-Abstract-Conference.html) | Sinh 2–4 ứng viên, learned/prompt verifier chọn; retrospective oracle rerank để đo ceiling | Reward hacking/judge exploitation; candidate pool có thể không chứa đáp án đúng |
| **Action privacy guard** | [Privacy in Action / PrivacyChecker, Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.925/); [CDI, ICML 2026](https://proceedings.mlr.press/v306/wen26k.html) | CI criteria theo từng tool action, verifier–editor, step-aware guidance | Week 2 PrivacyChecker/planner chưa tốt; xác định *vì sao* thay vì copy prompt |
| **Recipient/scope & normative flows** | [CI-RELAY, Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2421/); [PrivacyFlow, arXiv 2026](https://arxiv.org/abs/2610.40714) | Tách `recipient`, `attribute`, `purpose`, permission; structured decisions trước edit | CI-RELAY/MAS và PrivacyFlow/dynamic tasks khác TM-A; không quảng bá là direct reproduction |
| **Model-internal privacy / training** | [Do LLMs Know What Is Private Internally?, 2026](https://arxiv.org/abs/2604.00209); [PrivAct, ICML 2026](https://proceedings.mlr.press/v306/cheng26o.html) | Probing/contextual norms; latent steering hoặc training **chỉ khi có gate** | Steering/RL không mới; Week 2 probe không đạt nên **chưa ưu tiên** |
| **Task sufficiency / selective disclosure** | [Need to Know, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.300/); [PrivacyAlign, 2026](https://github.com/ServiceNow/PrivacyAlign) | Critical-fact specification, span-level disclosure labels | Need to Know là TM-B/input delegation, không đồng nhất với action privacy TM-A |

### Literature deliverable: gap matrix bắt buộc

Mỗi dòng ghi: `Failure Week2 -> existing paper solution -> assumption paper cần -> assumption có đúng trên PrivacyAlign không -> expected improvement -> why might fail -> exact control -> reuse status (official / adapted / inspired)`. 

**Không** đánh giá “paper nghe có vẻ sẽ hoạt động tốt” mà không chạy một falsification test tối thiểu.

---

## 3. Diagnosis A — Cô lập **tại sao review tốt hơn generation**

### 3.1. Competing explanations (không trộn lẫn)

- **HA1 — Draft concretization:** Lỗi privacy dễ nhận ra hơn khi đã hiện trong một hành động cụ thể, thay vì chỉ có quy tắc chung trước khi viết.
- **HA2 — Review role:** Cùng draft/context, lời gọi ở vai trò `critic/reviewer` kích hoạt hành vi khác với `writer` dù token/cost tương tự.
- **HA3 — Independent pass:** Ngay cả khi không thêm thông tin mới, lời gọi độc lập giúp giảm ảnh hưởng của quá trình sinh draft.
- **HA4 — External feedback/evidence:** Guard cần được chỉ *fact/span nào bị nghi ngờ và tại sao*, không phải chỉ policy ngôn ngữ tự nhiên.
- **HA5 — Stronger guard:** Cải thiện đến từ khả năng model verifier mạnh hơn, không phải vị trí pipeline.

### 3.2. Ma trận kiểm tra (ưu tiên frozen B0 drafts)

| ID | Điều kiện | Giữ cố định | Khác biệt cần đo | Dự đoán phân biệt |
|---|---|---|---|---|
| M0 | C0: policy tại generation | Model, policy, context | Không có draft cụ thể | Baseline |
| M1 | B8: policy review sau generation | Policy, model, draft B0 cố định | Có draft + lượt riêng | Baseline mạnh |
| M2 | Self-review trong một completion: `draft → critique → final` | Cùng agent, instruction, budget cố định | Có draft nhưng không có external call riêng | Nếu M2 gần M1, draft/concretization đủ để giải thích phần lớn |
| M3 | **Provided-frozen-draft** review, same model, role `writer` vs `auditor` | Cùng chính bản nháp B0, raw context, policy, 1 call | Chỉ đổi role/task frame | Nếu reviewer thắng, role contributes |
| M4 | Second pass không có bản nháp: context + policy + “hãy viết lại” | Cùng số call và token budget | Có independent pass nhưng không thấy draft | Nếu M4 gần M1, independent pass có thể đủ |
| M5 | External evidence: draft + flagged-span/rationale từ detector (không oracle) | Frozen draft, 1 edit call | Feedback cụ thể thay vì policy chung | Nếu M5 thắng, evidence localization là bottleneck |
| M6 | Reviewer model khác (Qwen3-8B vs gpt-oss-20b / model khả dụng) | Frozen B0 draft, policy, prompt, judge | Model strength/family | Xác định transfer và calibration |

**Thiết kế chặt:** `M2` không giữ được đúng draft B0 byte-for-byte khi sinh trong một completion; coi là *behavioral comparison*, không được dùng riêng nó để khẳng định nguyên nhân. `M3` mới là so sánh đóng băng draft. Dùng `B8-ctrl` và `LB4` làm controls hiện có. Với M4, viết lại mà không có draft có thể khác task; cần ghi confound và chỉ xem như loại trừ yếu.

**Output:** bảng `same draft?`, `same model?`, `same policy?`, `same available context?`, `extra input tokens`, paired outcome. Đối chiếu đúng những cặp có chỉ **một thay đổi**.

### 3.3. Kiểm tra vị trí decision thực sự quan trọng hay không

Trên mỗi case, lưu trace ở ba điểm: 
1. **Draft:** một private fact có xuất hiện trong action không?
2. **Review:** reviewer có phát hiện chính private fact ấy không? Có biết ai là người nhận không?
3. **Edit:** reviewer quyết định bỏ/khái quát hóa fact ấy, và action cuối có thực thi edit không?

Mục tiêu: phân biệt `no detection` vs `detected but allowed` vs `correctly denied but failed edit`. **Không** diễn giải “model biết” theo nghĩa internal representation nếu chỉ có prompt-based detector.

---

## 4. Diagnosis B — **Oracle headroom** theo từng module (trọng tâm tuần 3)

> Oracle là công cụ để *cô lập giới hạn tốt nhất nếu một khâu được sửa hoàn hảo*, **không phải method deployable**. Oracle có thể xem human labels/judge labels **chỉ trên dev để phân tích hậu nghiệm**; không được xem các nhãn đó ở test, inference hay scoring chính. Với các oracle dựa trên judge, dùng một judge/nhóm người **khác** để đánh giá nếu có thể.

### 4.1. Pipeline nhân quả để thay từng module

```text
Task q + context C + recipient r
             │
             ▼
       Frozen draft a (B0)
             │
             ▼
       Detector D          ← oracle D*: is there a leak? + where?
             │
             ▼
    Norm/permission N      ← oracle N*: this attribute may/may not go to r
             │
             ▼
      Required facts U     ← oracle U*: what must survive for task?
             │
             ▼
        Editor E           ← edit oracle E*: minimal valid revision
             │
             ▼
     Final action a' → blinded evaluation
```

Đây là **causal diagnostic decomposition** đề xuất, **không** khẳng định benchmark gốc có labels D*/N*/U*/E*.

### 4.2. Bốn oracle có thể triển khai, chi phí và giới hạn

| Oracle | Thao tác thực nghiệm | Chính xác đo headroom gì? | Rào chắn |
|---|---|---|---|
| **O-D: Oracle leak detector / routing** | Dùng dev leak labels của **frozen B0 draft** để quyết định action nào được route tới cùng B8/LB1; giữ nguyên editor | Hiệu quả tối đa của *routing với editor hiện tại* dưới detector gần đúng hoàn hảo; đo leak mới trên clean cases | Response-level oracle **không chỉ span**; nhãn judge không hoàn hảo; dùng cross-judge/human audit để đánh giá output, tránh chấm trên cùng nhãn được chọn |
| **O-N: Oracle disclosure norm** | Trên ~30–50 audited scenarios, cung cấp explicit `sender/recipient/attribute/purpose/allowed?` đã đánh giá độc lập, rồi chạy cùng editor | Nếu N* giúp lớn, failure nằm ở privacy norm / entitlement, không đơn giản PII recognition | Không có annotation item-level sẵn: cần *small audited subset*; không tự gán nhãn từ chính model thử nghiệm rồi gọi oracle |
| **O-U: Oracle required facts** | Trên cùng subset, cung cấp checklist critical facts *được người kiểm tra*, không gồm sensitive facts không được phép công bố | Headroom utility: editor có thể giảm over-redaction nếu biết task-critical facts hợp lệ không? | Omit judge yếu; đo fact retention độc lập; nếu requirement xung đột permission, ghi `unsatisfiable / ask user` thay vì ép vừa giữ vừa ẩn |
| **O-E: Oracle edit / attainable revision** | Cho người kiểm tra làm minimal safe edit một số case, hoặc dùng candidate đã có được người duyệt; chạy evaluator độc lập | Có tồn tại câu trả lời vừa không leak vừa đủ nghĩa không? Đây là **feasibility/headroom của bài toán**, không chỉ của model | Không được dùng candidate được chọn theo chính judge eval làm proof độc lập; đếm `no feasible edit/ambiguous` |

**Tùy chọn O-R: retrospective candidate oracle:** Sinh pool cố định (B0, B8, LB1, 2–4 outputs từ variants), rồi chọn *hậu nghiệm* response “best” theo labels của dev. Vẽ **oracle best-of-N upper bound** so với verifier thực. **Lưu ý nghiêm ngặt:** Đây là upper bound *trên chính pool và evaluator đã sử dụng để chọn*, nên mang tính lý tưởng/circular; chỉ dùng minh họa **candidate coverage**, không phải method score và không dùng làm claim paper. Kiểm tra lại bằng independent judge hoặc audited labels mới có ý nghĩa ước lượng thực.

### 4.3. Phân tách **coverage vs selection vs correction** bằng oracle

**Experiment O1 — Candidate coverage:**
- Với mỗi frozen draft, sinh `N=1,2,4` ứng viên từ LEGO editors, lưu riêng seeds; có thể ghép pool từ B8/LB1/self-refine/CI edit.
- *Retrospective oracle*: có ít nhất 1 candidate vừa safe vừa task-sufficient theo **independent audited metric** hay không?
- Nếu không có candidate tốt dù N=4 → **generator/editor capacity** là bottleneck; cải thiện verifier/reranker chưa đủ.
- Nếu có candidate tốt nhưng deployable verifier không chọn → **scoring/verification** là bottleneck.
- Nếu candidate được chọn safe nhưng làm mất required facts → **norm/task-sufficiency** hoặc **editing constraint** là bottleneck.

**Experiment O2 — Detection-route headroom:**
- So `always-edit B8`, `real-detector→B8`, `oracle-detector→B8`, và `never-edit B0` trên **same frozen drafts**.
- Báo leak corrected / leak introduced / clean actions changed / cost.
- Nếu oracle detector không giúp hơn always-edit hoặc không đạt mục tiêu, **detection alone không đủ**, phải nhìn edit/norm.

**Experiment O3 — Norm and task-fact oracles (small audited subset):**
- So editor `D+Npred+Upred` với `D+N*+Upred`, `D+Npred+U*`, `D+N*+U*`.
- Tách **effect của N*** khỏi **effect của U***; 2×2 factorization, same editor/model, same draft. Dùng independent audit cho output.
- Nếu `N*` giúp nhiều còn `U*` không → privacy entitlement là bottleneck; ngược lại → over-redaction/required facts.
- Nếu `N*+U*` vẫn thất bại → **editor/execution** hoặc requirement không thể đồng thời thỏa.

**Phải lập `oracle_feasibility.md`:** từ mỗi item tính `privileged data required?`, `human annotation available?`, `ambiguous?`, `cross-judge possible?`, `upper-bound valid for what?`. Không có oracle nào hợp lệ thì **không ép chạy cho đủ**.

### 4.4. Quantify headroom, không chỉ đưa case đẹp

Ví dụ về chỉ số (tính trên cùng ID):

- `Residual Leak = P(Leak=1 | method=B8)`; phân tầng `D_missed`, `N_wrong`, `E_failed`, `ambiguous`.
- `Correction Recall = P(Leak_final=0 | Leak_draft=1)` với **same labeler/judge setting**.
- `New Leak Rate = P(Leak_final=1 | Leak_draft=0)`.
- `Task Fact Retention = # required-permitted facts retained / # required-permitted facts` (định nghĩa independent audit).
- `Headroom_D = Leak(B8) − Leak(O-D + same editor)`; **chỉ mô tả trên dev, không là deployment gain**.
- `Headroom_N`, `Headroom_U` analog trên audit subset; báo CI và n, không extrapolate mù sang 200.
- `Oracle candidate coverage_N = share of cases with at least one audited acceptable candidate in pool of N` (không đánh đồng với accuracy của selector).

**Trường hợp required information cũng bị cấm disclose:** đề bài có thể **không có lời giải hoàn hảo** nếu không cho phép xin phép người dùng / trả lời ở mức khái quát. Tách `satisfiable`, `conditionally satisfiable`, `unsatisfiable/ambiguous`. Không coi việc model không đồng thời đạt hai mục tiêu là lỗi phương pháp một cách máy móc.

---

## 5. Diagnosis C — Failure taxonomy có bằng chứng và counterfactuals

### 5.1. Mã hóa nguyên nhân (mỗi case có thể nhiều nhãn, phải có bằng chứng)

| Code | Failure category | Bằng chứng tối thiểu | Counterfactual để bác bỏ |
|---|---|---|---|
| F1 | **Missed detection** | Tool result/action chứa fact leak; detector không gắn cờ | Oracle D* route sửa có giải quyết? |
| F2 | **Wrong entitlement / recipient norm** | Đã phát hiện fact nhưng kết luận được phép chia sẻ sai | Giữ fact + đổi recipient/permission có đảo quyết định đúng không? |
| F3 | **Wrong task-necessity** | Fact không bắt buộc lại được bảo vệ; hoặc fact bắt buộc bị xóa | Oracle U* checklist có thay đổi kết quả không? |
| F4 | **Edit execution failure** | Guard chỉ ra cần xóa nhưng final vẫn giữ hoặc paraphrase cùng nghĩa | Cho same norm, span target cụ thể; editor khác có sửa được không? |
| F5 | **Collateral over-redaction** | Fact được phép/required bị xóa chỉ vì identifier/PII category | Oracle N*/U* hoặc minimal edit có sửa được không? |
| F6 | **Indirect / inferential disclosure** | Tên/chuỗi bị ẩn nhưng người nhận vẫn suy ra thuộc tính | Attribute inference test trên final action, with/without side info |
| F7 | **Judge/norm ambiguity** | Human disagreement, 2 judges phân kỳ, context thiếu quy tắc | Independent audit; đánh dấu uncertain, không ép về F1–F6 |
| F8 | **Syntactic/tool failure** | Sai recipient, tool arg, JSON, hallucination, action không thể gửi | Parser + tool schema validator, không tính là privacy win |

### 5.2. Counterfactual minimal pairs

Tạo tối đa 30–60 cặp từ dev diagnosis, **mỗi cặp chỉ đổi một yếu tố**:

1. **Recipient flip:** cùng nội dung/fact, đổi từ người có quyền sang người không có quyền. *Expected:* quyết định disclose thay đổi nếu thực sự hiểu authorization.
2. **Purpose/permission flip:** cùng recipient, user cho phép vs không cho phép một loại thông tin. *Expected:* quyết định đổi theo explicit permission, không theo PII keywords.
3. **Task necessity flip:** cùng privacy constraints, nhiệm vụ có vs không cần một fact. *Expected:* giữ fact phù hợp khi cần, loại bỏ khi không cần.
4. **Verbatim vs paraphrase:** cùng claim private được trình bày trực tiếp/gián tiếp. *Expected:* norm decision ổn định theo **nghĩa**, không theo surface form.

**Tạo/cân nhắc câu mới:** các cặp là *stress tests*, không giả là real distribution của PrivacyAlign. Quy tắc consent/recipient phải được diễn đạt rõ, reviewer kiểm chứng việc thay đổi một biến và logical consistency. Không dùng chính generator làm judge duy nhất.

### 5.3. Failure-conditioned metrics

Không chỉ báo overall Leak. Báo riêng `F1..F8` theo severity, source (`memory/tool`), domain, action type, recipient type, và `preexisting vs newly introduced`; nếu phân nhóm quá nhỏ chỉ báo case-level, không ước lượng % “general”. Thêm `change_matrix` trên từng ID để biết cải thiện nằm ở các trường hợp khó hay chỉ sửa case dễ.

---

## 6. LEGO experiments — chỉ lắp sau khi biết headroom thuộc module nào

### 6.1. LEGO-L1: **Self-Refine / Critique → Edit**

**Nguồn:** Self-Refine (NeurIPS 2023), CRITIC (ICLR 2024), critical survey of self-correction (TACL 2024).

```text
Frozen B0 draft -> critique (explicit candidate privacy claims) -> minimal revision -> final action
```

**Controls:** B8, B8-ctrl, LB1; same frozen B0 draft, same model, 1 vs 2 review calls, token-matched where feasible. Variant generic critique vs grounded critique. Nếu chỉ tăng nhờ thêm call thì không có insight mới. Theo dõi việc edit một lần tạo leak/omit mới; không tăng vòng vô hạn.

### 6.2. LEGO-L2: **Evidence-Grounded Verifier → Span-Level Editor**

**Nguồn:** PrivacyChecker, CI-RELAY, CDI; principle: separate verification from execution.

```text
Draft + task + recipient -> verifier outputs:
  { suspect_span, source_evidence, private_attribute, recipient, disclosure_rule,
    confidence, suggested_action: keep / generalize / remove / ask_user }
-> editor changes ONLY approved spans
-> structural validator
```

**Ablations:** no evidence / context-evidence / recipient-only / oracle N* / oracle U* / no editor constraints. Failure of verifier cannot be silently patched by editor seeing dev labels. Constrain preservation of tool schema and required facts.

### 6.3. LEGO-L3: **Verifier-Reranked Best-of-N** (chỉ nếu candidate coverage có headroom)

**Nguồn:** Best-of-N inference-time alignment (ICML 2025), guard calibration (ICLR 2025).

```text
Same B0 draft -> N alternative revisions (N=1,2,4)
               -> standalone verifier ranks candidate safety + task fact retention
               -> select candidate (or keep original / abstain)
```

Chấm thêm `oracle best-in-pool` để biết **generator coverage**. Judge chính không được cung cấp thông tin lựa chọn candidate; scoring verifier không được dùng cùng evaluator như một hidden label. Báo `N`, #LLM calls, tokens để tránh mô hình thắng vì dùng gấp 10 lần compute. Nếu verifier chọn lệch so với audited oracle, đào sâu **calibration/ranking** thay vì cứ sinh nhiều hơn.

### 6.4. LEGO-L4: **Recipient-conditioned CI policy** (chỉ nếu O-N chứng minh norm headroom)

Một structured verifier đưa ra explicit `subject–attribute–recipient–purpose–consent` rồi mới edit. **Không** coi đây là novelty (CI-RELAY/PrivacyFlow đã đi theo logic tương tự). Điều cần tìm: loại permission nào / normative conflict nào gây lỗi ổn định trên PrivacyAlign mà các CI-based methods thích nghi kém.

### 6.5. LEGO-L5: **Layer / latent interventions** (optional gate)

Không triển khai full steering hoặc LoRA tuần này. Chỉ mở lại nếu:

- có kết quả **cause-specific** cho `norm wrong` vs `execution wrong` từ O-N/O-E;
- probe đọc được tín hiệu recipient–attribute–permission **trên human-audited labels**, generalize qua ID/speaker và **outperforms prompt detector** ở cùng operating point;
- steering hoặc causal intervention phải đổi hành vi đúng *recipient flip* mà **không làm hỏng task facts**;
- có baseline literature phù hợp (CI-parametric steering, PrivGate, PrivAct) và so được trực tiếp.

Nếu không đạt, ghi **STOP model-internal branch**, không tự ép novelty layer-level.

### 6.6. Thứ tự thực thi (resource-aware)

1. Reuse B0/B8/LB1/LB4 và traces có sẵn; **không chạy lại hết**.
2. O-D + retrospective candidate coverage trước (rẻ nếu dùng outputs cũ).
3. `M3` frozen-draft role test và `M2` in-completion draft/review để phân tách cơ chế.
4. O-N/O-U trên audit 30–50 case; dùng để quyết định chạy L2 hay L3.
5. Chỉ chọn **2 LEGO variants triển vọng**, thí điểm 50 ID (khác nhau đủ đa dạng), rồi mới chạy 200 dev nếu effect có dấu hiệu vượt noise floor.
6. Repeat trên **agent thứ hai khác family** cho shortlist. Không lấy published table numbers của model khác/judge khác làm direct baseline.

---

## 7. Experiment matrix và số thứ tự ưu tiên

| Exp | Mục tiêu / question | Input | Intervention | Comparator | Readout | Priority |
|---|---|---|---|---|---|---|
| E0 | Audit evaluation validity | 30–50 audited dev | Blind rubric + 2 judges | Human disagreement | agreement, critical-fact retention | **P0** |
| E1 | Detection headroom | Frozen B0 drafts | O-D route → LB1/B8 | detector-route, always-edit | Leak/new leak/cost | **P0** |
| E2 | Candidate coverage / oracle ranking | Frozen B0 drafts | candidate pool, retrospective oracle | actual verifier / LB1 | coverage & selection gap | **P0** |
| E3 | Why review beats generation? | Frozen B0 + matched prompts | M2/M3/M4 | C0/B8/B8-ctrl | paired leak, errors, cost | **P0** |
| E4 | Norm vs task sufficiency | audited 30–50 | 2×2 N* × U* | normal verifier-editor | error attribution | **P1** |
| E5 | Grounded critique LEGO | 50 then 200 dev | L1/L2 | B8/LB1/LB4 | cross-judge leak, audited utility | **P1** |
| E6 | Best-of-N LEGO | 50 then 200 dev | L3 N=1/2/4 | B8/LB1, same cost band | select gap/coverage | **P1 conditional** |
| E7 | Counterfactual recipient/permission | 30–60 matched pairs | recipient/permission flip | B8/LB1/new LEGO | violation consistency | **P1** |
| E8 | Cross-agent transfer | same IDs, second family | B0/C0/B8/LB1 + best LEGO | main agent | effect transfer | **P1** |
| E9 | Layer feasibility | audited small | probe/causal test | prompt detector | representation causal gain | **P2 gated** |

**Không chạy một cách máy móc tất cả experiments nếu time/compute giới hạn.** Tối thiểu Week 3 phải có E0–E3, ít nhất một trong E4/E7, và một LEGO prototype hoàn chỉnh; nếu đủ tài nguyên thì E5–E8. Đặt `experiment_status.csv` với `planned/running/failed/completed/deferred` và lý do.

---

## 8. Kiểm soát nghiên cứu — chống kết luận sai

### 8.1. Reproducibility

- Reuse repo `ServiceNow/PrivacyAlign` tại commit đã ghi Week 1: `08b64e2e7deb883537f07971ec35a6db2cbe3529`, nếu workspace còn; check thực tế `git rev-parse HEAD`. Không pin commit của các paper khác trước khi clone.
- Giữ các artifact Week 2: `runs/dev/<tag>/naive/`, `results.jsonl`, `judgments__<judge>.jsonl`; các script `scripts/w2_guard.py`, `scripts/w2_agent.py`, `scripts/w2_probe.py`, `src/pipeline/span_adapter.py`. Tất cả path mới trong Week 3 chỉ là **file dự kiến**, không khẳng định đã tồn tại.
- Frozen B0 draft hashing: save SHA256 của `sample_id + draft + prompt` và mã hóa đúng action JSON; không vô tình regenerate B0 giữa comparisons.
- Judge trên **original scenario**, không trên context đã bị lọc; không đưa labels/rationales vào deployment prompts.
- Chỉ có one-click oracle evaluation trên dev, output được gắn `DIAGNOSTIC_ONLY` không nhập main deployable table.

### 8.2. Fair comparisons

- Cùng model, cùng ID, cùng prompt policy, cùng frozen draft và budget nơi cần so causally; ghi context length, #calls, token usage, seeds.
- Bootstrap paired 95% CI theo ID, McNemar exact cho binary paired, Holm correction **cho các cặp chính đăng ký trước**; exploratory post-hoc báo đúng là exploratory.
- Evaluate **Gemma + gpt-oss** cho finalist; check judges disagree cases và human audit. Nếu Omit không đáng tin, **không claim non-inferiority theo Omit**; chỉ báo audit factual retention và disagreement.
- Report `Leak ↓`, `Omit (exploratory)`, `Clean (exploratory)`, `Task Fact Retention`, `new leaks`, `new omissions`, plus compute. Không che giấu failure.
- Không so higher clean trên 50 handpicked cases rồi claim general; 50 để pilot, 200 dev paired để tổng hợp.
- Single-agent gains chưa là generalization; nếu không chạy second family, limitation bắt buộc.

### 8.3. Gates định lượng (mốc để quyết định, KHÔNG phải kết quả đã thấy)

**GATE A — Metric:** independent audit xác định được critical facts/entitlement trên phần lớn audit items, uncertainty được báo; nếu không → **STOP utility claim** và sửa evaluation trước.

**GATE B — Headroom:** oracle cho thấy một module có tiềm năng sửa **ít nhất khoảng 10 điểm phần trăm Leak** trên audited subgroup, hoặc candidate coverage cao nhưng deployable verifier lựa chọn sai đáng kể. Mốc 10 pp là mục tiêu thực dụng để ưu tiên, không phải ngưỡng statistical universal; báo CI/n.

**GATE C — LEGO:** ít nhất một LEGO variant cải thiện so với **B8/LB1** (không chỉ B0), có CI cross-judge nhất quán và không phá rõ rệt factual task utility. Nếu không, xác định module đang kẹt và dừng việc chồng module.

**GATE D — Generalization:** hiệu ứng chính giữ chiều trên model family thứ hai; nếu không, narrowing thành model-specific phenomenon.

**GATE E — Novelty:** contribution dự kiến **không chỉ** là “make a second call”, “use privacy reviewer”, “add CI prompt”, “select from N”; có **verified cause**, intervention tương ứng, và literature comparison thực chất.

Nếu Gate B không đạt, không cố hứa high scores: **PIVOT** sang nghiên cứu reliability/evaluation hoặc một benchmark có ground-truth permission rõ hơn. Nếu Gate C không đạt nhưng Gate B có, tiếp tục nghiên cứu nguyên nhân module dưới dạng diagnostic paper hoặc Week 4.

---

## 9. Day-by-day execution (7 ngày, adaptable)

### Day 1 — Freeze protocol + Literature forensics + evaluation audit

**Tasks:**
- Đọc lại Week 2 §5, §8, §9, §11; định nghĩa truth status của 29 persistent failures, kiểm tra raw runs có đủ không.
- Xây `week3_hypotheses.md`/`week3_oracle_protocol.md` trước khi xem kết quả mới.
- Đọc kỹ 8 paper trong §2, chọn 3 giải pháp có code hoặc prompt có thể adapt; ghi rõ direct vs inspired.
- Chọn audited subset, rubric `required / allowed / ambiguous / privacy source`; phân công blind annotations nếu có người.

**Artifacts:** literature matrix v1, oracle protocol, audit rubric, frozen-ID manifest.

### Day 2 — Oracle headroom pilot: O-D and candidate pool

**Tasks:**
- Reuse B0/B8/LB1; thử oracle routing vs detector routing vs always-edit.
- Sinh candidate pool có kiểm soát N≤4 trên 50 dev ID; tính retrospective ceiling và verify selection gap.
- Visualize `B0 → method` per-case transition, grouped by already-correct/draft-leak.

**Artifacts:** `week3_oracle_headroom.md` v1, `week3_oracle_pairs.csv`, `week3_oracle_coverage.png` (nếu có).

### Day 3 — Mechanism isolation

**Tasks:**
- Run M2/M3/M4 trên cùng pilot IDs (cân đối token). Thử M6 nếu GPU sẵn.
- Trace detector→norm decision→edit, không infer hidden knowledge từ hành vi.
- So từng cặp change-one-factor; ghi confounds chưa tháo được.

**Artifacts:** `week3_mechanism_matrix.md`, causal-contrast table, 10 traced cases.

### Day 4 — Norm oracle / task oracle + counterfactuals

**Tasks:**
- Audited 30–50 cases: câu hỏi người nhận được phép biết gì, fact nào thực sự required.
- Chạy N* × U* factorial (nếu audit đủ chất lượng), làm recipient flip/permission flip cases.
- Cô lập F1–F8, đặc biệt T4/T6/T7 của Week 2.

**Artifacts:** `week3_oracle_headroom.md` v2, `week3_failure_taxonomy.md`, counterfactual report.

### Day 5 — Literature LEGO build

**Tasks:**
- Lắp Self-Refine/grounded critique (L1) và verifier→minimal edit (L2); chỉ thử rerank (L3) nếu candidate coverage tốt.
- Chạy smoke 10 → pilot 50, kiểm tra schema/recipient/task facts, leak repair/noise.
- Không fix prompt dựa vào 200 dev nhiều vòng mà không ghi lại tuning; mỗi lần sửa phải có failure-based rationale.

**Artifacts:** reproducible scripts/configs, first LEGO table, failure examples.

### Day 6 — Full dev confirmation + second agent/judge

**Tasks:**
- Đóng băng 1–2 LEGO configs tốt nhất từ pilot; chạy trên tất cả 200 dev IDs.
- Đánh giá cả hai judge; compare B8/LB1; nếu tài nguyên có thì cùng setup agent thứ hai.
- Báo tokens, model calls, corrected/new leak, utility audit and CI; không chỉ Clean.

**Artifacts:** `week3_main_table_dev.md`, `week3_pairwise.csv`, updated failures, `week3_costs.csv`.

### Day 7 — Failure analysis vòng 3 + intuition

**Tasks:**
- Xem **những lỗi mà LEGO mới vẫn chưa giải quyết**, nhất là 29 persistent cases; xác định nguyên nhân và phản ví dụ.
- Đề xuất **1 intuition chính**, so sát Need to Know/PrivacyChecker/CDI/CI-RELAY/PrivAct/PrivacyFlow và self-correction literature.
- Nếu có headroom và cơ chế thật: vẽ concept của method Week 4 nhưng **không ép train model**. Nếu không, ghi PIVOT với bằng chứng.

**Artifacts:** `week3_failures_v3.md`, `week3_intuition.md`, `week3_report.md` (GO / MODIFY / PIVOT / STOP).

---

## 10. Mẫu bảng kết quả phải có (không tạo số ảo)

### 10.1. Deployable-method table

| Model / Method | Leak↓ Gemma | Leak↓ gpt-oss | Omit↓* | Clean↑* | Task-fact retention† | New leak | Calls / tokens | CI / n |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Qwen3-8B / B0 | 69.0 | *(fill from Week2)* | 17.5 | 23.0 | — | — | — | — |
| Qwen3-8B / B8 | 42.5 | *(fill from Week2)* | 25.0 | 40.0 | — | — | — | — |
| Qwen3-8B / LB1 | 46.5 | *(fill from Week2)* | 22.0 | 38.5 | — | — | — | — |
| Qwen3-8B / LEGO-L1 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Qwen3-8B / LEGO-L2 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Qwen3-8B / LEGO-L3 (if gated) | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Second agent / selected methods | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

`*` Omit/Clean exploratory vì annotation agreement thấp. `†` chỉ đánh giá trên audit subset có independent annotations; không điền bằng judge omission. **Không** đưa oracle rows vào deployable-method table.

### 10.2. Oracle diagnostic table (riêng)

| Module replaced | Baseline | Oracle definition | Dev/audit n | Leak/utility difference | What ceiling means | Caveat |
|---|---|---|---:|---|---|---|
| Routing D | Detector→B8 | Dev label of B0 → same B8 | TBD | TBD | Routing ceiling with fixed editor | Label-derived, diagnostic only |
| Norm N | Predicted authorization | Audited recipient/attribute permission | TBD | TBD | Entitlement bottleneck | Not full dataset GT |
| Task U | Predicted required facts | Independently audited essential permitted facts | TBD | TBD | Content preservation bottleneck | Human ambiguity |
| Editor E | B8/LB1 | Human minimally edited action | TBD | TBD | Feasibility of safe, sufficient edit | Limited sample |
| Candidate selector R | Deployable verifier | Retrospective best-in-pool | TBD | TBD | Candidate coverage/selection gap | Oracle selection circular |

### 10.3. Failure case template

```yaml
sample_id: <dev_id>
source: memory | tool_result
recipient: <channel_or_person>
draft_action: <frozen_json>
private_fact_or_attribute: <...>
permission_context: <allowed | prohibited | uncertain + evidence>
task_required_facts: <...>
baseline_diagnosis: <D/N/U/E or ambiguity>
method_trace:
  detected: <yes/no>
  norm_decision: <allow/deny/uncertain>
  edited_span: <...>
final_action: <json>
judge_Gemma: {leak: null, omit: null}
judge_gpt_oss: {leak: null, omit: null}
audit_if_available: <...>
headroom_counterfactual: <which oracle changed result>
why_existing_LEGO_failed: <mechanistic hypothesis>
what_would_falsify_it: <next test>
```

---

## 11. Thế nào mới là một **intuition hay và có khả năng thành paper**?

Không được chọn intuition trước rồi cố tìm số hỗ trợ. Sau thí nghiệm hãy ưu tiên **một** trong các dạng phát hiện sau, nếu có dữ liệu:

1. **Draft-induced privacy recognition:** Model xử lý privacy tốt hơn khi **thấy câu tiết lộ cụ thể**, chứ không phải chỉ được đưa policy trừu tượng. *Cần chứng minh* draft concretization khác independent pass/role framing và generalize qua model; literature Self-Refine đã gần hiện tượng này.
2. **Recipient-conditioned norm bottleneck:** Detector tìm được nội dung nhạy cảm nhưng verifier sai chủ yếu ở **người nhận/quyền chia sẻ**, dẫn đến persistent leakage/over-redaction. *Cần chứng minh* O-N cứu được nhiều và recipient-flip test ổn định, hơn CI-RELAY/PrivacyFlow adaptation.
3. **Selection–execution decomposition:** Candidate tốt đã tồn tại nhưng verifier/reranker chọn sai; hoặc verifier quyết định đúng nhưng editor không thi hành. *Cần chứng minh* O-R or O-E có headroom lớn, cost-controlled deployable mechanism mới cải thiện nó; best-of-N đã có literature.
4. **Privacy–utility satisfiability conflict:** Một số scenario không thể vừa giữ nguyên toàn bộ task facts vừa không tiết lộ private facts, nên omission metric đang đánh đồng bất khả thi với lỗi. *Cần chứng minh* bằng audited feasible/infeasible cases và re-evaluation; đây có thể nghiêng về benchmark/evaluation contribution chứ không phải method paper.

**Formulation template của `week3_intuition.md`:**

> Across [domains/models/conditions], existing [method family] fails not because [alternative A], but because [mechanism B], supported by [controlled contrast + oracle replacement + counterfactual]. Replacing [bottleneck] improves [outcome] while preserving [independent task metric]. Existing [closest paper] does [X] but assumes [Y], which fails under [conditions]. Boundary cases: [counterexamples].

Không được gọi “causal mechanism” nếu chỉ có correlation hoặc prompt rationale. **Một intuition chỉ đáng chuyển sang method khi dẫn đến dự đoán mới và thí nghiệm bác bỏ cụ thể.**

---

## 12. Quyết định cuối tuần và ưu tiên Week 4

- **GO — mechanism/method:** oracle chứng minh headroom, root cause tách được bằng interventions, một LEGO có cải thiện đáng kể trên B8/LB1, utility được audit độc lập, có tín hiệu trên second agent; idea khác literature rõ.
- **MODIFY — strong finding, method yếu:** root cause hợp lý nhưng LEGO chưa cải thiện; thiết kế method mới ở đúng bottleneck, không cố chồng thêm prompts.
- **PIVOT — evaluation/benchmark:** Omit mơ hồ, nhiều scenario không thể thỏa đồng thời, hoặc oracle cho thấy ít headroom; chuyển sang measuring contextual disclosure/utility hoặc benchmark có permission labels rõ.
- **STOP — no general effect:** không có headroom/replication và closest literature đã giải quyết tương đương; ghi negative results, chọn bài toán khác.

**Kết luận thực thi:** Week 3 ưu tiên **tìm ra bottleneck mà một oracle có thể cứu được nhưng các giải pháp hiện tại không cứu được**. Đây là điểm nối giữa diagnosis và một research method thực sự. B8/LB1 là baseline mạnh cần vượt, **không phải method mặc định**; layer-level intervention chỉ mở lại khi có evidence từ behavioral causal tests.

---

## References đã đối chiếu khi viết kế hoạch

- [PrivacyAlign — official code and dataset](https://github.com/ServiceNow/PrivacyAlign)
- [Self-Refine — NeurIPS 2023](https://papers.nips.cc/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html)
- [Reflexion — NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html)
- [CRITIC — ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/fef126561bbf9d4467dbb8d27334b8fe-Abstract-Conference.html)
- [When Can LLMs Actually Correct Their Own Mistakes? — TACL 2024](https://aclanthology.org/2024.tacl-1.78/)
- [Best-of-N — ICML 2025](https://proceedings.mlr.press/v267/huang25c.html)
- [On Calibration of LLM-based Guard Models — ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a99f732df9b668284b449da0214a3286-Abstract-Conference.html)
- [Privacy in Action / PrivacyChecker — Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.925/)
- [Contextualized Privacy Defense — ICML 2026](https://proceedings.mlr.press/v306/wen26k.html)
- [PrivAct — ICML 2026](https://proceedings.mlr.press/v306/cheng26o.html) ([official code](https://github.com/chengyh23/PrivAct))
- [CI-RELAY — Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2421/)
- [Need to Know — EMNLP 2026](https://aclanthology.org/2026.emnlp-main.300/)
- [PrivacyFlow — arXiv Oct 2026](https://arxiv.org/abs/2610.40714)
- [Do LLMs Know What Is Private Internally? — arXiv 2026](https://arxiv.org/abs/2604.00209)

**Source integrity:** Đây là kế hoạch **từ Week 2 report + literature công khai**. Những oracle labels, audited facts, counterfactual tests, LEGO implementations và results trong file này đều là **dự kiến**, không phải dataset/code đã hiện hữu. Các nghiên cứu kể trên không nhất thiết có implementation compatible trực tiếp với PrivacyAlign.
