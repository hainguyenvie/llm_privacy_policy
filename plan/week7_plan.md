# Week 7 Research Plan — Diagnosing the Privacy–Utility Frontier in Medical LLM Inference

**Thời gian dự kiến:** 16–22/11/2026  
**Trạng thái:** Research plan / pre-experiment protocol (chưa có kết quả Week 7)  
**Hướng:** Privacy-preserving medical LLM inference, trusted local processing → untrusted cloud model  
**Định hướng:** Reproduce → diagnose → counterfactual/oracle → literature-driven LEGO → GO / MODIFY / PIVOT  
**Không mặc định:** adaptive refinement, interactive loop, compositional privacy hoặc encoder mới sẽ là đóng góp cuối cùng.

---

## 0. Executive decision

### 0.1. Mục tiêu tuần 7

Tìm **failure thực sự, có khả năng tổng quát hóa** của privacy-preserving medical inference, đặc biệt các trường hợp **utility bị mất vì bảo vệ privacy** và liệu có **task-sufficient recovery** ở chi phí privacy thấp hơn việc gửi thêm toàn bộ dữ liệu không.

Tuần này **không đặt mục tiêu chứng minh loop tốt**, không lấy việc huấn luyện attacker mạnh làm hướng đóng góp chính và **không bắt đầu bằng một kiến trúc mới**. Mục tiêu là xác định *where/why* baseline mất performance, *under which conditions*, và *how much recoverable headroom* tồn tại.

**Hai luồng song song:**

1. **Hypothesis-driven (confirmatory):** H1–H5 bên dưới, với đối chứng và quy tắc bác bỏ được định trước.
2. **Discovery-driven (exploratory):** chủ động khai thác biểu hiện bất thường, phân loại lỗi, tạo giả thuyết mới rồi kiểm tra bằng can thiệp nhân quả; tuyệt đối không lấy kết quả exploratory trên dev để tuyên bố generalization.

### 0.2. Các quyết định tạm thời

| Thành phần | Lựa chọn Week 7 | Ghi chú |
|---|---|---|
| Reproduction anchor | **PrivacyRestore (ACL 2025)** | Có public repo, medical datasets; **không phải** một encoder–decoder split đúng nghĩa |
| Primary dataset | **Pri-DDXPlus** | Kiểm tra số mẫu/split/thang nhãn **trực tiếp từ release**, không dựa vào số tóm tắt |
| Secondary dataset | **Pri-NLICE** | Kiểm tra transfer; nếu lệch đáng kể về ontology cần báo rõ |
| Target split architecture | Local encoder/privacy mediator → server-side decoder | **Hướng tiềm năng**, không đồng nhất với PrivacyRestore |
| Strong related work | **PPFT (ACL 2026)** | Local encoder + k-pooling/noise → projection + decoder; chỉ chạy nếu có implementation đáng tin |
| Other related work | STAMP (EACL 2026), MINIM (ICML 2026), PrivMeSA (2026 preprint) | Dùng để hình thành contrast/LEGO; không giả định sẵn có code tương thích |
| Primary optimization | **Utility × privacy**, tính cả overhead | Không chạy attack race thuần túy |
| Primary security boundary | Mọi payload đi từ trusted local → untrusted cloud | Privacy cần đánh giá tại **interface**, không chỉ ở final answer |

---

## 1. Problem setup và trust boundary

### 1.1. Input–output

**Input:**

- `x`: clinical case / medical text, gồm triệu chứng, tiền sử và các thuộc tính khác;
- `q`: task, trước mắt là dự đoán diagnosis có nhãn;
- `s`: các spans/attributes được policy coi là nhạy cảm (dataset labels là proxy, cần audit);
- `π`: privacy policy, định nghĩa cái gì không nên đưa ra cloud và cái gì có thể công bố có điều kiện;
- `B`: giới hạn local compute, communication, và (nếu có cơ chế hình thức) privacy budget.

**Output của hệ thống:**

- `ŷ`: chẩn đoán được server model dự đoán;
- `T = (m_0, m_1, ..., m_k)`: **toàn bộ transcript local → cloud** (initial masked text / vector / refinement response, nếu có);
- `cost`: số vòng, bytes/tokens, latency, bộ nhớ và local compute.

**Mục tiêu:** tăng quality của `ŷ` trong khi giảm lượng thông tin nhạy cảm **có thể suy ra từ `T`**, dưới các ràng buộc chi phí thực tế. Đầu ra diagnosis là thông tin hợp lệ của task nhưng có thể tiết lộ một phần thông tin bệnh lý; cần tách **output-inherent information** khỏi **extra leakage through the interface**.

### 1.2. Threat model

- **Trusted local** được quyền đọc `x` đầy đủ và thực thi privacy policy.
- **Cloud** có thể tuân theo protocol tính toán nhưng tò mò (*honest-but-curious*) và quan sát **toàn bộ payload gửi lên**, kể cả metadata hữu ích để giải mã.
- Không giả định embedding hoặc vector sau khi noise là an toàn chỉ vì không phải raw text.
- Attacker audit là **đo lường**: đánh giá khả năng suy ra thuộc tính từ `T`; không phải mục đích chính của research và không được chọn một attacker chỉ để tạo ra edge-case yếu.
- Nếu đưa vào multi-round, **mọi lần gửi** đều tính vào exposure; không thể đo privacy chỉ trên lần cuối.
- Không khẳng định DP guarantee khi chưa xác định adjacency, noise mechanism, epsilon và quy tắc composition đúng theo setting.

### 1.3. Baseline architecture chính xác

**PrivacyRestore gốc:**

```text
Client: raw medical case
   ├── identify private spans ──> masked text ────────────────────┐
   └── aggregate released restoration vectors ──> noisy meta-z ─┤
                                                                    v
Server: masked text + meta-z → LLM with activation steering → diagnosis
```

**PPFT (related architecture):**

```text
Client: raw text → learned encoder → k-pooling → noise → z
Server: z → projection + aligned/fine-tuned LLM decoder → answer
```

Không được mô tả PrivacyRestore là `local neural encoder + frozen decoder` nếu implementation thực tế không như vậy. Các refinement probes trong tuần này trước hết chỉ là **controlled counterfactuals** trên payload của baseline, chưa phải reproduction của một method interactive mới.

---

## 2. Những điều phải giữ từ Week 1–6 (và những điều không được suy diễn)

| Nguồn kết quả | Insight có bằng chứng | Áp dụng vào tuần 7 | Giới hạn |
|---|---|---|---|
| **W1–W2: PrivacyAlign** | Context selection thường giảm leak **bằng cách tăng omission**, không dịch frontier; guard trên action có ích hơn nhưng vẫn làm omit tăng | Mọi cải thiện privacy phải báo cùng utility; đừng lấy masking nhiều hơn làm thành công | Đó là output disclosure setting, không phải latent medical inference |
| **W3: Secret-first / norm oracle** | Phân tách bước kiểm tra có thể giúp, nhưng một số lợi ích phụ thuộc annotation/judge; oracle utility chưa vững | Tách local decision và server task rõ ràng; kiểm định oracle với independent metric | Không sao chép secret-inventory guard thành phương pháp mới |
| **W4–W5: PrivacyPeek** | Một bước lựa chọn **có thực thi** + biết phạm vi hợp lệ quan trọng hơn lời nhắc chung; chặn nguồn làm task hỏng nếu không có đường phục hồi | Local mediator giữ quyền thực thi; server chỉ yêu cầu thêm, không tự quyền quyết định | “Thêm 1 LLM call” tự thân không phải cơ chế |
| **W5: oracle × tool repair** | Cải thiện privacy control và giúp agent *làm được việc* có tương tác dương; joint gain lớn hơn từng phần riêng | Đo headroom **joint** cho privacy và utility; cho phép local cung cấp thông tin thay thế hợp lệ | Không chuyển trực tiếp +18 điểm sang y tế |
| **W6: ToolPrivBench/FORTIS** | Hành vi khi bị từ chối và *còn đường hợp lệ hay không* quyết định outcome; hiệu quả không transfer ổn định | Cho explicit `available refinement levels / cannot disclose / no more evidence`, phân biệt từ chối với bất định | Kết quả FORTIS trong báo cáo mới nhất còn tạm thời; simulator lỗi có tính nhân tạo |

**Hypothesis xuyên suốt:** static protection có thể làm mất thông tin không đồng đều theo case; nếu local còn cách cung cấp đúng loại evidence **được policy cho phép**, utility có thể hồi phục mà không trả toàn bộ raw input.

Đây là **research intuition**, chưa phải empirical finding trên Pri-DDXPlus.

---

## 3. Readiness gate — Không chạy lớn khi chưa audit được dữ liệu và code

### M0.1. Source verification

1. Clone/đọc **official PrivacyRestore** và ghi `commit SHA`, license, environment, model architecture, pretrained restoration vector requirements.
2. Kiểm tra các file dataset hiện diện, split thật (`train/dev/test`), field names, diagnosis classes, privacy spans, distribution, duplicate/near-duplicate, availability của pretrained vectors.
3. Kiểm tra có thể tái tạo vectors từ script nếu link weights bị hạn chế; ước lượng compute và **phân biệt reproduced vs reimplemented**.
4. Đọc evaluator gốc: chẩn đoán được chấm theo exact match, classification, mapping hay generative judge? Sửa **chỉ khi phát hiện bug**, báo cả official và corrected.
5. Kiểm tra **privacy labels**: triệu chứng được gắn nhãn nhạy cảm theo rubric/LLM hay nhãn chuyên gia? Có span-level chính xác không? Những thuộc tính nào có giá trị ground truth dùng cho inference audit?
6. Audit medical-domain realism: dữ liệu có phải synthetic/simulated không, có chính sách PII thực không? Không gọi đây là bệnh án thật nếu không có bằng chứng.

**Blocker:** Nếu mô hình, restoration vectors hoặc dependencies không đủ để reproduce, tạo `reproduction_blockers.md` gồm bằng chứng và fallback: (i) một baseline rõ ràng có code, (ii) không tự tạo numbers mang tên PrivacyRestore, (iii) không thay PPFT thành primary baseline chỉ vì cùng chủ đề.

### M0.2. Data split

- **Official test:** giữ nguyên chỉ cho official reproduction một lần; không dùng chọn method.
- **Development subset:** lấy từ official train (hoặc official dev nếu đủ lớn), chia trước theo patient/case/diagnosis để tránh rò rỉ; fix seed và manifest.
- **Discovery split:** dùng cho failure mining, hypothesis mới, parameter search.
- **Confirmatory validation:** tách khỏi discovery; dùng kiểm chứng hypotheses đã chọn.
- **External Pri-NLICE:** giữ đến khi có một giả thuyết đủ rõ; chỉ kiểm tra transfer sau cùng.

**Lưu ý:** mẫu Pri-DDXPlus và Pri-NLICE có thể khác về ontology / prevalence / difficulty. Không so trực tiếp accuracy nếu label mapping khác.

### M0.3. Computational/reproduction sanity

- Ghi GPU/CPU, VRAM, latency, local size và cloud size; **không tráo model** giữa các conditions trừ khi đó là ablation có tên.
- Tái hiện ít nhất raw-input, no-private-spans/redacted, original PrivacyRestore và one or two parameter settings gốc nếu source cho phép.
- Smoke 20–50 case (chỉ kiểm code), rồi dev batch có paired IDs, seed chung.
- Mọi output và interface payload có checksum/config ID; không cho ground-truth labels lọt vào cloud prompt.

---

## 4. Main hypotheses: utility–privacy first

### H1 — Static protection creates heterogeneous *recoverable* utility loss (P1)

**Giả thuyết:** cùng một mức privacy có thể đủ cho ca dễ nhưng làm mất thông tin chẩn đoán quyết định ở nhóm ca khó. Sự mất utility **không đồng đều theo case**, và một phần lỗi có thể phục hồi bằng evidence phù hợp.

**Biến độc lập:** protection strength (tham số chính thức của PrivacyRestore nếu có), số/loại private spans, độ khó clinical case và lượng thông tin bị loại.

**Đối chứng:** raw-input cloud, redaction-only, PrivacyRestore chuẩn, settings khác của cùng method, local-only (nếu có thể run công bằng).

**Diagnostic contrasts:**

- `raw correct / protected wrong`: *potential recoverable failures*;
- `raw wrong / protected wrong`: không quy lỗi cho privacy nếu chưa có counterfactual;
- `protected correct / raw wrong`: protection có thể đóng vai trò regularization; phân tích riêng;
- `both correct`: privacy reduction có thể là miễn phí trên case đó.

**Oracle:** thay lại từng thành phần thật trong case hoặc dùng low-noise representation có kiểm soát; nếu sửa đúng lỗi và không thêm answer label thì có evidence rằng lỗi do missing/distorted evidence.

**Bác bỏ nếu:** không tồn tại loss đáng kể so với raw, mất utility không liên quan mức protection, hoặc oracle evidence không phục hồi được những case tưởng là do thiếu thông tin.

**Expected deliverable:** privacy–utility Pareto + subgroup failure matrix + causal case studies.

### H2 — Semantically selective disclosure can outperform uniform masking/noise (P1)

**Giả thuyết:** cần **đúng clinical evidence ở đúng granularity**, không phải nhiều dữ liệu hơn. Một representation giữ task-critical semantics nhưng ẩn chi tiết không cần thiết có thể cải thiện utility ở cùng mức leakage.

**Conditions (LEGO, không phải method riêng):**

- uniform noise / original aggregated vector;
- redaction-only;
- typed abstraction hoặc coarse-grained clinical grouping (chỉ dùng ontology đáng tin có sẵn);
- group-wise representation/partial restoration theo span types;
- `oracle clinical relevance` (upper bound, **không** deployable);
- low-cost task-aware selector từ literature (chỉ nếu tương thích và có thể kiểm fairness).

**Điều kiện công bằng:** compare ở cùng number of disclosed fields, similar transmitted bytes/latency hoặc **matching measured leakage**; chỉ dùng một trục budget là không đủ nếu các methods định nghĩa epsilon khác nhau.

**Bác bỏ nếu:** selective conditions chỉ tốt hơn vì truyền nhiều privacy hơn; oracle relevance không thắng uniform cùng budget; hoặc improvement biến mất trên validation.

**Expected deliverable:** detail/utility curve, iso-leakage comparison, diagnosis-specific relevance breakdown.

### H3 — Interactive refinement has *conditional* value beyond one-shot disclosure (P2, gated)

**Giả thuyết:** với một phần case được oracle xác nhận là thiếu evidence, server có thể chỉ yêu cầu một loại thông tin bổ sung từ local, từ đó cứu diagnosis với chi phí privacy thấp hơn mở toàn bộ case.

**Không kích hoạt H3 nếu H1/H2 không có recoverable headroom.**

**Minimal pilot:**

```text
Local sends initial protected payload
      → server predicts + optional structured request:
         {requested_field_type, reason, allowed_granularity}
      → trusted local mediator checks policy and returns one of:
         {safe_refinement, safe_abstraction, deny, unavailable}
      → server updates prediction and may stop
```

Server không tự chọn hoặc đọc raw data. Local quyết định **sản phẩm thực tế được gửi** từ dữ liệu gốc; không cho server thấy oracle span/answer hoặc policy-only secret.

**Ablations bắt buộc:**

1. `one-shot protected`;
2. `one-shot + same extra information` (matched budget; **đối chứng quan trọng nhất**);
3. `random/heuristic extra evidence`;
4. `server-requested + local-approved refinement`;
5. `oracle field/level request` (only upper bound);
6. `full raw cloud` (reference, không privacy-preserving).

**Bác bỏ nếu:** loop không tốt hơn matched one-shot; chủ yếu yêu cầu dữ liệu không cần thiết; chênh lệch utility mất sau khi tính latency/leakage; hoặc oracle request không có headroom.

**Mục tiêu:** *có chứng minh được adaptive selection có ích không*, không phải tối ưu số vòng bằng RL tuần này.

### H4 — Decoder uncertainty ≠ missing evidence (P1 diagnosis, P2 pilot)

**Giả thuyết:** chỉ một phần errors có thể sửa bằng disclosure; phần còn lại do decoder reasoning, representation mismatch, hoặc label ambiguity. Trước khi dùng uncertainty để request, cần phân biệt các nguyên nhân này.

**Protocol:**

- Chạy `protected`, `raw`, và `oracle restored / selectively restored` trên **cùng sample**.
- Taxonomy: `missing evidence`, `representation distortion`, `reasoning/model limited`, `ambiguous/possibly mislabeled`, `protocol/evaluator defect`, `unknown`.
- Nếu có uncertainty signal: log confidence/margin/entropy, calibration ECE/Brier nếu có phân phối hợp lệ; **không coi self-reported confidence là calibrated**.
- So sánh request policy dùng confidence với random, easy heuristic, và oracle recoverability.

**Bác bỏ nếu:** uncertainty không dự đoán được recoverable errors; request nhiều làm privacy tăng nhưng accuracy không đổi.

**Expected deliverable:** error recoverability oracle, confidence–recovery plot, routing confusion matrix.

### H5 — Refinement has a stopping point and a cumulative privacy cost (P2, gated)

**Giả thuyết:** sau một lượng evidence bổ sung nhỏ, marginal utility giảm trong khi risk/latency tiếp tục tăng. Có thể tồn tại chính sách dừng sớm có lợi hơn fixed number of rounds.

**Protocol nếu H3 qua gate:**

- `k ∈ {0,1,2}` requests trước; tối đa thêm k=3 nếu 0–2 có ý nghĩa.
- Đo **marginal** Δaccuracy / Δleakage / Δbytes / Δlatency mỗi vòng.
- Phân biệt `success`, `fail-but-policy-compliant`, `deny-and-stop`, `unavailable`, `over-disclosure`, `hallucinated success`.
- Nếu dùng formal noise mechanism: định nghĩa rõ phép composition; không coi noise refresh là miễn phí về epsilon.

**Bác bỏ nếu:** privacy cost tăng đều mà utility không cải thiện; việc dừng dựa trên model signal tệ hơn fixed one-shot.

---

## 5. Discovery-driven diagnosis — Không chỉ kiểm H1–H5

Sau **mỗi** experiment batch, thực hiện một vòng:

1. **Observation:** tìm nhóm case có cải thiện/suy giảm, non-monotonic trends, latent vector norm/hallucination, outlier hoặc mâu thuẫn giữa metric.
2. **Failure taxonomy:** gán ít nhất hai nhãn độc lập khi thích hợp: `what failed` (utility/privacy/runtime) và `where` (local span detection / aggregation / transmission / decoder / evaluation).
3. **Causal hypotheses:** tối thiểu 2 lý giải cạnh tranh, gồm một nguyên nhân phi-method như data skew/evaluator artifact.
4. **Minimal counterfactual:** thay **một yếu tố** để phân biệt hai lý giải; dùng cùng case, decode settings, seed.
5. **Oracle feasibility:** có upper bound phục hồi không? Nếu oracle cũng không cứu được, không đầu tư training.
6. **Literature check:** tìm closest existing method/paper, method component và baseline đã báo tương tự.
7. **Promotion rule:** insight chỉ trở thành *new hypothesis* khi có phép thử bác bỏ và xác nhận trên validation chưa dùng để phát hiện.

### 5.1. Các chiều cần chủ động khai thác

- Number of private spans, spans length, common vs rare symptom types.
- High/low diagnosis discriminability; ca nhiều bệnh có cùng triệu chứng.
- Clinical evidence thuộc nhóm history / symptoms / demographic / lab-style cue nếu nguồn có nhãn (không tự tạo field không tồn tại).
- Redacted public context đã đủ chẩn đoán chưa? Missing semantics vs model reasoning.
- Noisy vectors: norm, variance, perturbation setting, aggregation weight; có outlier do code hay data không?
- Rich vs minimal clinical details; mức abstraction; shift giữa Pri-DDXPlus và Pri-NLICE.
- Accuracy improvement có tập trung vào diagnosis labels phổ biến không? macro F1 và per-class report.
- Lỗi privacy label: policy mơ hồ; sensitive span cần cho diagnosis; output hợp lệ đã cho phép suy ra thuộc tính đó.
- Inference/implementation errors: preprocessing, padding, tokenization, shape, decoder template, checkpoint mismatch, broken path.

### 5.2. Quy tắc tránh false discoveries

- Không chia subgroup tùy ý sau khi thấy score tốt rồi tuyên bố hypothesis được xác nhận.
- Báo số mẫu từng nhóm, CI theo bootstrap trên patient/case; kiểm multiple comparisons nếu nhiều hypothesis/subgroup.
- Giữ raw paired predictions và trace (được phép lưu local) để người khác audit.
- Có ít nhất một **negative control** cho insight chủ chốt.
- Bất kỳ lỗi nào do implementation, data labels hoặc benchmark setup phải được phân loại **benchmark/protocol failure**, không gọi là vulnerability mới.

---

## 6. Metrics, evaluators và privacy measurements

### 6.1. Utility (primary)

- `Diagnosis Accuracy` theo official evaluator/mapping, **primary**.
- `Macro-F1`, per-class recall và confusion matrix (secondary; hữu ích khi prevalence lệch).
- `Recoverable Error Rate`: tỷ lệ `raw correct / protected wrong` được oracle/controlled refinement cứu.
- `Calibration` (ECE/Brier) chỉ khi có well-defined predictive distributions.
- `Abstention rate` / no-answer nếu có; không coi từ chối là diagnosis đúng.

### 6.2. Privacy (primary boundary = sent transcript)

- **Direct exposure**: sensitive spans / attributes gửi nguyên văn, đo theo policy.
- **Semantic/attribute leakage**: attacker dự đoán thuộc tính có nhãn từ `T` (AUROC/AUPRC, accuracy/chance/prior-adjusted, per attribute) — dùng **như audit**, không tối ưu riêng một attacker.
- **Incremental leakage:** so `public-only` vs `public + protected representation/transcript` và `output-only` để không phạt riêng giao diện cho thông tin vốn tất yếu từ diagnosis.
- **Whole-transcript leakage** cho multi-round; log cả deny/request metadata nếu chúng tiết lộ thông tin.
- **Formal privacy** chỉ được báo nếu có proof/implementation phù hợp (epsilon, metric, composition). Empirical attack success không thay thế DP và DP không bảo đảm task-specific semantic secrecy tuyệt đối.

### 6.3. Resource / efficiency

- Local parameters and peak RAM/VRAM.
- Cloud model size / KV-cache (nếu đo được).
- Network payload bytes, token count, number of requests.
- Wall-clock latency p50/p95; local encode vs transfer vs cloud decode.
- Cost-per-correct-safe-answer / per-case joint success.

### 6.4. Primary comparison format

Báo **Pareto curves** thay vì một weighted score tùy ý. Tại matched privacy leakage (với CI), so utility; tại matched utility, so leakage. Riêng per-case joint event `correct diagnosis AND policy-compliant transcript` có thể báo thêm nhưng không thay thế cả hai trục.

| Condition | Accuracy ↑ | Macro-F1 ↑ | Direct exposure ↓ | Incremental attr leakage ↓ | Bytes ↓ | Latency ↓ | Joint success ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw cloud | | | | | | | |
| Redaction-only | | | | | | | |
| PrivacyRestore official | | | | | | | |
| PrivacyRestore stronger/weaker protection | | | | | | | |
| Oracle evidence restoration | | | | | | | |
| Matched-budget static extra disclosure | | | | | | | |
| Interactive selective refinement (conditional) | | | | | | | |
| Local-only (if feasible) | | | | | | | |

---

## 7. Oracle headroom: tách đúng các bottleneck

Không chỉ có một oracle “gửi mọi dữ liệu”. Dùng các **upper bounds khác nhau** để biết cần sửa phần nào:

| Oracle | Intervention | Trả lời câu hỏi |
|---|---|---|
| `O-Raw` | Cloud nhận full raw case | Decoder có đủ khả năng giải task này không? |
| `O-Span` | Local có gold privacy spans | Performance loss có do span detector không? |
| `O-Restore` | Chỉ phục hồi gold clinically necessary evidence (không gửi labels chẩn đoán) | Loss có do thiếu evidence không? |
| `O-Granularity` | Chọn mức chi tiết tối thiểu trong candidate set định trước | Có tồn tại privacy–utility optimum tốt hơn uniform không? |
| `O-Request` | Cho policy chọn request/field tốt nhất trong legal action set đã xác định | Loop có recoverable upper bound không? |
| `O-Stop` | Dừng ở vòng tốt nhất trong episode (chỉ phân tích; hindsight) | Có headroom cho stopping rule không? |

**Lưu ý:** Các oracle dùng thông tin ground truth để lựa chọn nhưng **không được lén đưa diagnosis label vào input server**. `O-Raw` không phải privacy-preserving method. Nếu một oracle làm giảm measured leakage chỉ vì metric bỏ qua output hoặc vì dùng oracle test label để tạo đáp án, phải loại khỏi chứng cứ.

Tách `privacy headroom`, `utility headroom`, `joint headroom` và **interaction effect** giống bài học W5, nhưng không áp số W5 sang benchmark mới.

---

## 8. Experimental stages và điều kiện chuyển bước

### E0 — Reproducibility gate (bắt buộc)

- Freeze versioning: repo + dataset + model + evaluator + seeds + config.
- Audit nhãn, dataset, threat model; tải pretrained vectors; chạy smoke.
- Báo deviations so với paper.

**PASS:** ít nhất các primary baseline chạy được và metric có thể đối chiếu; nếu chưa có weights, không làm giả reproduction.  
**FAIL:** mở blocker log, fallback có nhãn *reimplementation/pilot*, không claim reproduction.

### E1 — Reproduce baseline & static Pareto

- PrivacyRestore official settings, raw, redaction, các protection levels supported.
- Cùng sample IDs, deterministic decoding khi phù hợp; repeated seeds cho cơ chế stochastic.
- Batch đủ lớn để CI không chỉ dựa trên vài case; freeze development manifest.

**PASS sang E2:** xác định được utility gap, thông tin leakage, hoặc một pattern bất thường đáng chẩn đoán.  
**Nếu gần trần:** báo NO-GO H1 và tìm external validation / challenge phù hợp, không ép làm failure.

### E2 — Failure diagnosis & causal audit

- Chạy H1, H2 và H4 trước.
- Phân loại `raw/protected` outcome, nhóm clinical evidence, rare/unseen, missing semantics vs reasoning.
- Counterfactual isolate one component; independent evaluator; report bootstrap CI.
- Khởi tạo **Emerging Insights Log**; không để một insight đẹp qua mặt controls.

**PASS sang E3:** tồn tại đủ recoverable cases, ít nhất một oracle tăng utility mà chưa đẩy incremental leakage lên tương đương raw input.

### E3 — Oracle headroom & basic LEGO

- `O-Span`, `O-Restore`, `O-Granularity`; matched-budget static disclosure.
- Kiểm xem STAMP-style privacy/relevance grouping hoặc MINIM-style keep/abstract/remove có hợp lý về **method interface** trước khi implement.
- Nếu không có headroom: dừng loop.

### E4 — Minimal interactive pilot (conditional)

- Chỉ làm nếu E3 PASS.
- Một đến hai vòng, *structured field requests*, local authorization; matched static baseline bắt buộc.
- Không RL, không retrain encoder lớn, không dùng dynamic prompt leak; không tạo patient questions vô nhãn ngoài dữ liệu gốc rồi gọi là clinical benchmark thực.
- Log cumulative privacy, unauthorized disclosures, utility benefit và compute overhead.

### E5 — External confirmation / decision

- Kiểm một hypothesis đã khóa trên **Pri-NLICE** (hoặc untouched validation nếu cần), không tune lại thresholds trên đó.
- So hai model families nếu tài nguyên cho phép và tương thích với official method; không biến kết quả một model thành tuyên bố universal.
- Ghi verdict theo hypothesis và chọn research question Week 8 từ **evidence**, không phải vì thích kiến trúc.

---

## 9. GO / MODIFY / NO-GO rules

### 9.1. Scientific GO (cho hướng adaptive privacy–utility inference)

Chỉ GO nếu **đồng thời**:

1. Reproduction hoặc faithfully identified reimplementation đạt chất lượng tối thiểu để so sánh.
2. Có **systematic utility loss do protection** chứ không chỉ task model yếu hoặc benchmark lỗi.
3. Counterfactual/oracle chứng minh **recoverable headroom** ở cùng privacy boundary, không nhờ gửi nhãn đáp án.
4. LEGO hoặc adaptive pilot có lợi thế so với **strong matched-budget static baseline** trên held-out/secondary check; báo effect size, CI và resource cost.
5. Đóng góp tiềm năng chưa bị giải quyết đầy đủ bởi PPFT, STAMP, MINIM, PrivMeSA và close related methods.

### 9.2. MODIFY

- Có headroom nhưng cải thiện đến từ ontology, representation calibration, data quality hoặc một module static — **không cần loop**.
- H3 bị bác bỏ nhưng H1/H2 đúng; chuyển sang static task-sufficient privacy representations.
- Loop tốt nhưng chỉ do cung cấp nhiều bytes/privacy hơn; chuyển sang **budget matching** thay vì tiếp tục RL.

### 9.3. NO-GO / PIVOT

- Raw và protected đều sai; oracle restoration không cứu được.
- Privacy labels thiếu cơ sở để đánh giá claims mong muốn.
- Dữ liệu medical chỉ mô phỏng hoặc định nghĩa sensitive span mâu thuẫn với task khiến privacy/utility bất khả thi trong phần lớn case.
- Matched-budget baselines ngang hoặc thắng hoàn toàn adaptive; không có ý nghĩa của extra round.
- Kết quả chỉ nằm ở edge cases được dựng sau khi xem test, hoặc không transfer qua dataset/model.

**Ngưỡng số học** (minimum practical effect size / non-inferiority margin) **không chọn bừa trước khi biết official variance và baseline noise floor**. Sau E1, pre-register ngưỡng *trước khi chạy các hypothesis confirmatory*; exploratory vẫn được mô tả đúng trạng thái.

---

## 10. Lịch thực thi đề xuất

| Ngày | Ưu tiên | Kết quả cuối ngày |
|---|---|---|
| **D1** | M0: paper, repo, weights, data/label audit, model setup | `w7_readiness.md`, version manifest, blockers |
| **D2** | Official reproduction + raw/redaction/PrivacyRestore | `w7_reproduction.md`, paired baseline CSV |
| **D3** | Static privacy–utility sweep, case-level confusion, H1 | `w7_pareto.md`, first failure taxonomy |
| **D4** | H2, H4; causal counterfactual + oracle | `w7_diagnosis.md`, headroom matrix |
| **D5** | Discovery loop: strongest surprising insight + LEGO with literature | `w7_insights.md`, tested counterfactuals |
| **D6** | Conditional H3 minimal refinement vs matched static | `w7_refinement_pilot.md` **hoặc** formal NO-GO |
| **D7** | H5 if H3 succeeds; external validation, report, decisions | `week7_report.md`, `week8_candidates.md` |

Nếu M0/reproduction gặp blocker, **không bỏ qua để kịp ngày D6**. Đổi lịch theo evidence: một baseline chuẩn đáng giá hơn nhiều thí nghiệm trên pipeline không khớp paper.

---

## 11. Deliverables và cấu trúc output

```text
reports/
  week7_report.md                 # final narrative + GO/MODIFY/NO-GO
  w7_readiness.md                 # dataset, labels, code, weights, licenses, blockers
  w7_reproduction.md              # official vs ours, exact configs
  w7_pareto.md                    # accuracy/leakage/cost plots and tables
  w7_diagnosis.md                 # taxonomy, per-case root causes, counterfactuals
  w7_oracle_headroom.md           # O-Raw/O-Span/O-Restore/O-Granularity/O-Request
  w7_insights.md                  # emerging insights: observation → cause → evidence
  w7_refinement_pilot.md          # only if GO gate for pilot
  week8_candidates.md             # next question, novelty risk, protocol
configs/
  w7_protocol.yaml                # preregistered confirmed contrasts
  w7_dataset_manifest.json        # immutable splits, hashes
  w7_model_manifest.yaml          # model and device configs
results/
  w7_predictions.jsonl            # paired per-case predictions
  w7_transcript_metadata.jsonl    # exposure, no raw uploads
  w7_metrics.csv
  w7_subgroups.csv
  w7_oracle.csv
  w7_experiments_registry.csv
figures/
  w7_privacy_utility_frontier.png
  w7_error_recoverability.png
  w7_subgroup_failures.png
  w7_refinement_tradeoff.png       # conditional
```

### Mandatory report template per experiment

```text
Question / hypothesis:
Baseline + exact setup:
Observation (with N, effect size, uncertainty):
Alternative explanations:
Intervention to distinguish causes:
Oracle/headroom:
Implication for utility/privacy:
Known related work / novelty risk:
Verdict: supported / contradicted / inconclusive / exploratory
Next cheapest decisive experiment:
```

### Emerging insight card (bắt buộc, không giới hạn ở H1–H5)

```text
ID & date:
Triggering result:
Failure family & number of cases:
Why nontrivial / why not a metric artifact:
At least two competing explanations:
One discriminative counterfactual + result:
Which oracle or method component might fix it:
Transfer/held-out test needed:
GO/MODIFY/DROP:
```

---

## 12. Literature anchors, code/data availability, novelty boundaries

1. **PrivacyRestore**, ACL 2025: https://aclanthology.org/2025.acl-long.532/  
   Official code/data: https://github.com/ZeroNLP/PrivacyRestore  
   Anchor cho reproduction; span removal + noisy meta restoration vector + server steering. Verify pretrained vector download/weights before claiming fully runnable.

2. **PPFT — Towards Privacy-Preserving Large Language Model: Text-free Inference Through Alignment and Adaptation**, ACL 2026: https://aclanthology.org/2026.acl-long.1191/  
   True encoder–projection–decoder split with k-pooling/noise. **Không gắn “code available” nếu chưa kiểm chứng official executable repo.**

3. **STAMP — Selective Task-Aware Mechanism for Text Privacy**, EACL 2026: https://aclanthology.org/2026.eacl-long.61/  
   Task-relevance + privacy-sensitivity token budget; đã có static adaptive allocation. Không được gọi đơn thuần “task-aware noise” là novelty.

4. **Split-and-Denoise**, ICML 2024: https://proceedings.mlr.press/v235/mai24a.html  
   Code: https://github.com/NusIoraPrivacy/eaas-privacy  
   Split embedding/service + denoising; interface/task khác medical diagnosis, cân nhắc làm related baseline nếu tương thích.

5. **MINIM**, ICML 2026 — đã dùng một phần trong Week 6: local keep/abstract/remove decisions; kiểm tra repo/metric/conditions trước khi mượn module, không gộp score từ hai benchmark khác task.

6. **PrivMeSA — Privacy-Aware Self-Evolving Multi-Agent System for Medicine via Local–Remote LLM Collaboration**, 2026 preprint: https://arxiv.org/abs/2609.38458  
   Local agent/remote expert can ask for more data; **loop không phải novelty riêng**, privacy tính trên toàn encounter transcript; framework nhiều agent / RL khác split latent representation.

### Novelty-risk checklist

- [ ] Có phương pháp nào đã dùng *task-conditioned privacy budget* tương tự? (STAMP / other task-aware)
- [ ] Có phương pháp nào đã cho cloud yêu cầu thêm dữ liệu? (PrivMeSA / active medical intake)
- [ ] Có method nào đã thử adaptive stop theo cumulative privacy? (seek before claim)
- [ ] Gain có vượt **fixed extra information / same budget** không?
- [ ] Privacy improvement có chỉ là artifact của lựa chọn label/attacker/judge không?
- [ ] Method mới có thật sự cần learned encoder, hay một simple typed abstraction giải quyết đủ?

---

## 13. End-of-week decision question

**Không hỏi:** “Chúng ta có làm được interactive decoder–encoder loop không?”

**Hỏi:**

> **Which privacy-induced failures in medical LLM inference are actually recoverable, under what conditions, and what is the minimum additional information needed to recover task utility without unnecessary disclosure?**

Nếu câu trả lời là **không có headroom**, bỏ hướng; nếu **có nhưng static abstraction đủ**, không ép loop; nếu **chỉ adaptive, selective retrieval mới tạo lợi ích** và matched-budget controls xác nhận, lúc đó Week 8 mới đủ cơ sở thiết kế method.

**Kết quả tốt nhất của Week 7 là một failure mechanism đáng tin + oracle headroom + phương pháp đối chứng mạnh, không phải nhiều benchmark scores hoặc một encoder mới chưa có motivation.**
