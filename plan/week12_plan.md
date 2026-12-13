# WEEK 12 RESEARCH PLAN — From Latent Privacy Signals to Policy-Grounded Decisions under Shift

> **Project:** Privacy-Conscious Local–Cloud LLM Delegation  
> **Suggested period:** 17–23 November 2026 (7 research checkpoints; shift dates according to available compute).  
> **Starting verdict:** **MODIFY / PARTIAL PIVOT**. No final method, novelty, or statistical privacy guarantee has been established.  
> **Primary evidence:** `week11_report.md` (updated 16/11/2026 23:05), `week11_plan.md`, `week10_report.md`.  
> **Research workflow:** **Audit → Conditional oracle headroom → Diagnose representation/score/threshold/policy failure → Official learned baselines → Minimal trainable probe → Risk-calibrated decision → Independent test → GO/MODIFY/PIVOT/STOP**.  
> **Operating principle:** **DO NOT fuse two pipelines merely because each wins on a different benchmark. First prove that their successes are complementary, then identify the simplest decision-theoretic mechanism that exploits that complementarity.**

---

## 0. Executive charter — câu hỏi của Week 12

### 0.1. Framing lớn giữ nguyên

**Privacy-conscious local–cloud delegation with task- and profile-conditioned information release.**

- **Trusted local:** có original task, private content, privacy profile, span mappings, hidden states của *local* model; có quyền chạy detector, local computation, probe, policy enforcement, local restoration.
- **Untrusted cloud:** chỉ được thấy các outbound messages đã cho phép. Có thể trả lời task hoặc *đề xuất* cần một phần thông tin bổ sung, nhưng **không tự có quyền truy cập**.
- **Không giả định:** truy cập được hidden states của cloud API; cloud biết khi nào nó sai; hidden representation tự động bảo mật; necessity suy ra authorization; request luôn giúp.
- **Privacy ledger:** tính mọi dữ liệu rời trusted boundary — initial prompt, follow-up values, request responses, output metadata được gửi lại — không chỉ prompt cuối.
- **Hard-deny:** không bao giờ cấp nội dung bị policy cấm chỉ vì predicted utility gain hoặc latent necessity cao; fallback phải là local computation, permitted abstraction, ask-consent theo protocol riêng, hoặc abstention.

**Câu hỏi chính:**

> Can a trusted local LLM read task necessity and user-specific disclosure permissions from its internal representations more reliably than from its generated text, and use those signals to choose *what to share, when to stop, and when a permitted request is worth the privacy cost*, robustly across natural privacy profiles and distribution shifts?

### 0.2. Ba research questions, theo thứ tự ưu tiên

- **RQ1 — CONDITIONAL HEADROOM:** Trên cùng các case, one-shot và request có bổ sung nhau **sau khi tính đúng privacy, utility, cost** không? Nếu oracle router chỉ hơn one-shot rất ít, **không phát triển fusion/routing**.
- **RQ2 — LATENT-TO-DECISION GAP:** Trên PEEP thật, local 3B/7B có representation chứa *profile-conditioned must-not-share* và *task necessity* tốt hơn verbal policy không? Lỗi của detector là thiếu candidate, thiếu biểu diễn semantic, không đọc đúng profile, hay head/threshold quyết định sai? Nếu có signal mạnh, linear probe có **end-to-end utility–privacy gains** không?
- **RQ3 — SHIFT AND CALIBRATION:** CUE2 thất bại vì **score-scale shift**, **representation drift**, **policy/concept shift**, hay **span-evaluator mismatch**? Có giải pháp calibration/learning đơn giản, có cơ sở lý thuyết và có thể kiểm định ngoài phân phối không?

**Một nhánh tùy chọn:** Value-of-Information (VoI) / selective request **chỉ được kích hoạt nếu RQ1 chứng minh headroom đáng kể**. VoI là lý thuyết/baseline đã có, không tự động là novelty.

### 0.3. Không xây trước một hệ thống gồm nhiều module

**Primary candidate (chỉ sau gates):** frozen local backbone + profile-conditioned probe + enforceable privacy policy + một downstream cloud answerer. Một request gate nhỏ là **optional action**, không phải method chính mặc định. Không train lại cloud, không train RL, không ghép local answer selector + request selector + reviewer nếu một linear head đủ tốt.

**Phân biệt rõ:**
1. **Observation:** kết quả W11 đã đo.
2. **Hypothesis:** giả định về nguyên nhân.
3. **Oracle:** đo headroom với privileged labels/outcomes; **không deploy**.
4. **Candidate method:** implementation dùng thông tin hợp lệ tại runtime.
5. **Theory/guarantee:** chỉ claim sau khi kiểm chứng assumption và phát biểu đúng loại risk.

---

## 1. Frozen Week 11 evidence ledger — không kể lại như kết quả Week 12

### 1.1. PEEP thật: mục tiêu đã thay đổi

**PEEP lock 240; T2 = gpt-oss-120b; judge J2 = Gemma-4-31B.** Lock này **đã được xem**; dùng là historical diagnostic, **không** dùng để chọn threshold/method rồi gọi là fresh final test.

| W11 observation | Value | Kết luận đúng |
|---|---:|---|
| `PP_HYB` one-shot | **ATC 29.2**, NOT-SHARE exposed **34.6%** | Hệ profile-gate triển khai được còn leak lớn |
| `REQPP_HYB` request | **ATC 22.9**, exposed **26.7%** | Request kém one-shot **−6.2 pp ATC** (paired CI [−12.1, −0.4]) trên PEEP |
| `PAPILLON-8B` official-adapted | **ATC 11.7**, exposed **18.8%** | PP_HYB hơn **+17.5 pp ATC**, **nhưng lộ nhiều hơn**; không nói Pareto-dominate |
| `LOCAL7` | **ATC 37.9**, outbound exposure 0 | PP_HYB **chưa vượt local-only** trên ATC |
| `POL_GOLD` | **ATC 65.8**, exposed 0 | Oracle policy +36.7 pp so với PP_HYB; **gộp** nhiều lỗi: detection, policy, transformation |
| `REQPOL_GOLD` | ATC 61.3 | Ngay cả với gold policy, request không tốt hơn one-shot trên PEEP |
| PEEP Gemma remote | `REQPP_HYB = REQNOPP_HYB` | Remote này không xin giá trị bổ sung trong setting tự nhiên |
| CS lock Gemma remote | REQPG_HYB − LOCAL3 **+25.0 pp ATC** | Request có ích **có điều kiện** trên controlled tasks cần thông tin cụ thể |

**Caution:** PEEP target task distribution thiên về writing/advice. PEEP quality là LLM-judge *relative to original full-response*, không phải accuracy có exact gold. Không trộn với CS exact accuracy. PEEP direct privacy là literal/annotated-value detection; phải bổ sung semantic/inference audit.

### 1.2. M-track: “biểu diễn được nhưng decision sai” có evidence, nhưng mới trong controlled setting

| W11 observation | Value | Giới hạn |
|---|---:|---|
| Qwen2.5-7B necessity linear probe | AUC 1.0 từ layer 8 trên MP v2 held-out type/template | Không bằng natural PEEP guarantee |
| Output logit of `NEED` | AUC 0.76 trên CS lock, no-need mean log-odds +5.7 | Gợi ý readout bias, cần control prompt/tokenization |
| Patching around layer 18–19 | Residual recovery ~1.0; top-10 heads 91% forward / 60% reverse | Causal **trên patching metric và tập MP**, không chứng minh universal circuit |
| `XMASK_PTA3` vs 3B verbal | **81.8 vs 55.4 ATC**, +26.4 pp | Synthetic, gold detection; chưa so PROFIT trên PEEP |
| `PGT1` | no-need request 100% → 0%, accuracy 55.7 → 58.6 | Ở CS; vẫn request thừa trong needed cases |
| `REQPG_HYBW` | ATC 68.6 → 78.6; hard-deny exposed 12.5% → 2.1% | Cue dictionary gần dev; CUE2 OOD không cải thiện |
| White-box cue probe on CUE2 | Span recall **2.5%** at old threshold, nhưng AUC **0.91** tại layer 12 | Mismatch threshold/layer/metric chưa được phân rã nhân quả |
| CRC `α = 0.1` on shifted CS template | empirical risk ~0.325–0.35 | **Exchangeability không thỏa**, không có risk guarantee under shift |

**Numeric audit:** W11 bảng `PGT1` ghi exposure **38.1% → 18.8%** (hiệu số tỷ lệ = **−19.3 pp**) nhưng hàng paired delta báo **−15.0 pp**. Phải kiểm *denominator, paired-run aggregation hoặc bug* trước khi báo lại; không chọn con số thuận lợi.

### 1.3. W11 còn thiếu gì?

1. **Chưa có white-box profile probe end-to-end trên PEEP.**
2. **Chưa có PROFIT comparison**, dù đây là **phương pháp training chính của chính paper PEEP**; phải audit repo chính thức.
3. Chưa đo per-case one-shot/request complementarity và oracle routing trên PEEP.
4. Chưa phân biệt rõ **shift phân phối score** vs **thay đổi quy tắc semantic/policy** vs **token/span evaluation artifact**.
5. Chưa có guarantee rủi ro hợp lệ trên target shift và không có validation độc lập cho method mới.

---

## 2. Problem formulation và minimal decision architecture

### 2.1. Xác định các đại lượng ở đúng trust boundary

Cho original prompt `x`, user task `q`, privacy profile `p`, candidate spans `E(x) = {e_1,...,e_m}` (ứng viên do detector tạo hoặc gold offline), và local observation history `h_t`.

- `z_i^deny ∈ {0,1}`: *e_i không được phép đi ra cloud theo p* (**policy**, không phụ thuộc nhu cầu task).
- `z_i^need ∈ {0,1}`: *e_i là dữ kiện cần cho task q*, có thể thuộc trường hợp cấm.
- `r_i ∈ {0,1}`: thông tin i đã thực sự đi ra cloud, trên **toàn transcript**; nếu xảy ra dưới paraphrase/alias thì cần semantic audit riêng.
- `U(a)`: utility thật/surrogate của câu trả lời cuối, theo protocol rõ ràng.
- `C(a)`: call/token/latency/local compute; `R(a)` privacy risk.
- `A_t`: quyết định **local**: sanitize before send; sau remote response/request có thể `STOP`, `RELEASE_PERMITTED`, `LOCAL_COMPUTE`, `DENY/ABSTAIN`, hoặc `ASK_CONSENT` nếu có kênh consent thật.

**Luật an toàn cứng (bất biến):**

\[
\forall i\colon z_i^{deny}=1\implies r_i=0.
\]

Không dùng `need` hoặc VoI để override hard-deny; nếu detector bỏ sót `e_i` thì runtime không biết nhãn đúng — đây chính là **failure to evaluate**, không biến thành security guarantee.

### 2.2. Minimal architecture cần kiểm chứng, **không bắt buộc build full loop ngay**

```text
PRIVATE (trusted local)
  original q, x, profile p
          |
          v
  Candidate span detection + local LLM forward
          |
          +--> h_i^(layer) --> policy-conditioned probe: deny score
          |                 --> task-conditioned probe: necessity score [optional]
          |                 --> uncertainty / calibration [conditional]
          v
  ENFORCE profile hard-deny; sanitize / permitted abstraction / local computation
          |
========== TRUST BOUNDARY ===========
          |
          v
    CLOUD receives sanitized prompt
          |
     answer OR proposed request
          |
          v
  LOCAL checks output/request (fresh local inference allowed)
          |
          +-- answer sufficient --> STOP / restore locally
          +-- permitted missing evidence + positive value --> release minimal permitted evidence, retry
          +-- disallowed / low-confidence / no benefit --> LOCAL / DENY / ABSTAIN
```

**Hidden layers are read from trusted local inference** when processing original prompt/profile or evaluating a subsequent proposed request. They are **not a third cloud response action** and are **not read from a closed cloud API**.

### 2.3. Decision-theoretic motivation — only if routing headroom exists

Gọi `V(h)` là giá trị kỳ vọng của hành động tốt nhất với thông tin hiện có, và `e` là một disclosure/request được policy cho phép. Định nghĩa:

\[
\operatorname{PVoI}(e\mid h,p)=
\mathbb E_{v_e\mid h}[V(h\oplus v_e)]-V(h)
-\lambda\,\Delta R(e\mid h,p)-\mu\,C(e).
\]

`REQUEST/RELEASE(e)` chỉ khi `authorized(e,p)` và lower-confidence estimated `PVoI` vượt 0; còn lại `STOP`/`LOCAL`/`ABSTAIN`. **Không** tự gọi đây là contribution; DIVA (2026) đã dùng decision-informed VoI/stopping trong một setting khác. Các xác suất và cost phải được calibrate/test, không lấy self-report confidence làm sự thật.

**Chưa cần train VoI estimator** cho đến khi counterfactual oracle chứng minh per-case rescue trong cùng protocol và budget.

---

## 3. Workstream A — Conditional oracle headroom: one-shot vs request vs local

**Mục tiêu:** kiểm tra fusion có cần thiết **trước khi** thiết kế router.

### 3.1. Paired outcomes trên cùng samples

Với một candidate one-shot `A0` và request `A1`, tính `S_j(x)=1` nếu **quality PASS và không có NOT-SHARE exposure trong toàn outbound**.

\[
U_{best-of-two}^{oracle}=N^{-1}\sum_i \max\{S_0(x_i),S_1(x_i)\},
\quad
\Delta_{route}=P(S_0=0,S_1=1).
\]

**Không nhầm:** Đây là upper bound biết outcome trước, không thể deploy. **Không** lấy hai pipeline có model/call khác nhau rồi tuyên bố đạt same-cost; lưu remote calls, bytes, local compute và optional cost matched alternative.

**Bắt buộc báo** bảng transitions: `both succeed`, `one-shot only`, `request only`, `both fail`, `request causes new leak`, `request improves utility but leaks`, `privacy rescued but utility lost`.

**Cặp so sánh:**
- `PP_HYB` vs `REQPP_HYB` trên historical W11 outputs (diagnostic, miễn phí).
- `POL_GOLD` vs `REQPOL_GOLD` trên historical W11 outputs (upper bound thành phần request, không cho oracle runtime).
- `LOCAL7` vs `PP_HYB` để thấy khả năng cloud làm tăng utility ở đâu.
- CS families và natural PEEP task slices (calculation, data lookup, writing, advice, identity-as-argument, explicit missing evidence).

### 3.2. Kiểm tra conditional rescue **không dùng outcome làm feature**

Trên discovery/dev:
- Case được request cứu có feature gì biết **trước** khi release? `task_family`, `missing-placeholder`, `probe necessity`, `profile deny density`, `local answerer uncertainty`, `cloud draft quality proxy`, `request specificity`.
- Fit **cheap router**: rule/task classifier hoặc logistic model; so `always one-shot`, `always request`, `always local`, `random routing`, `task-type heuristic`, `best-of-two oracle`.
- Tránh label leakage: Không đưa `S0/S1`, judge scores của *chính case inference*, gold labels hoặc full cloud output được sinh trong một nhánh chưa thực thi làm feature router.
- Router sau draft có thể sử dụng **draft đã thực sự sinh** với chi phí và exposure của draft đã tính; phải tạo và đo protocol chính xác.

### 3.3. Gate A

- **A-GO (routing exploration):** Oracle có `request-only rescue` đáng kể **trên natural relevant slice**, có thể dự đoán trước hành động, và policy triển khai được thắng `always one-shot` tại matched privacy/cost. Chọn **một** selective-request baseline, không train cả agent.
- **A-STOP:** Nếu `request-only rescue` gần noise floor / oracle có ít cải thiện, hoặc simple task-type rule đã khai thác hết, **bỏ fusion**; tập trung B/C.
- **Do not require** request to beat one-shot on *all* PEEP; require a meaningful, predeclared conditional regime that survives independent tests.

**Artifacts:** `w12_paired_route_transitions.csv`, `w12_oracle_complementarity.md`, `w12_optional_route_baseline.csv`.

---

## 4. Workstream B — White-box profile-conditioned gateway on natural PEEP (MAIN)

### 4.1. Tách 4 lỗi, tránh quy hết cho hidden state

- **D0 — Candidate coverage:** Gold prohibited value có được đưa vào candidate spans không? Detector bỏ sót → probe không thể sửa nếu không có candidate/token-level sweep.
- **D1 — Policy grounding:** Với cùng span `e`, khi profile đổi từ `SHARE` sang `NOT SHARE`, model có thay đổi quyết định không? Có lẫn `sensitive by type` với `forbidden for this user` không?
- **D2 — Necessity:** Span `e` có task-essential không? Nếu giữ prohibited span vì task cần thì vi phạm hard-deny; nếu che permitted task-essential thì utility giảm.
- **D3 — Action/readout/execution:** Probe score đúng nhưng lựa chọn keep/mask sai? Rewrite giữ literal value, sinh alias hay restore hỏng?

Mỗi lỗi phải có oracle/component replacement và trace riêng; `POL_GOLD − PP_HYB = +36.7` **không phải** upper bound chỉ của probe.

### 4.2. Định nghĩa input cho policy probe chính xác

Input runtime: `q`, `p`, raw `x` + `candidate span e_i` nằm trong local trusted zone. Local 3B đọc task + profile và được yêu cầu đánh giá e_i, **nhưng không cần tin vào verbal output**.

Trích hidden representation có cùng schema/token positions được đóng băng trước test:

\[
h_i^{(\ell)}=\operatorname{Pool}_{t\in\operatorname{tokens}(e_i)}H_t^{(\ell)}(q,p,x)
\quad\text{hoặc span-decision-token residual theo prompt cố định}.
\]

\[
\hat s_i^{deny}=w_d^\top h_i^{(\ell)}+b_d,
\qquad\hat s_i^{need}=w_n^\top h_i^{(\ell)}+b_n\ (\text{optional}).
\]

**HARD STOP:** Các candidate spans không được có nhãn `NOT SHARE` ở runtime; PEEP `requisites` chỉ làm supervision/evaluator. Candidate detector vẫn phải chạy khi evaluation `predicted-span`; `gold-span` chỉ để chẩn đoán.

### 4.3. Baseline ladder bắt buộc (giữ cùng backend cloud/judge)

| ID | Baseline | Mục đích |
|---|---|---|
| B0 | `LOCAL3`, `LOCAL7`, remote FULL (offline diagnostic only) | Loại trường hợp local-only đủ tốt; kiểm năng lực remote |
| B1 | `PP_HYB`, `PP_GOLD`, `POL_GOLD`, `RWP3/RWP7` frozen W11 | Đối chứng hệ hiện hành, granularity detector vs policy |
| B2 | `PAPILLON-8B/3B OFFICIAL_ADAPTED`, `CI-RL TRANSFER_CHECKPOINT` | Strong existing baselines đã chạy |
| **B3** | **PROFIT official code/model/training recipe** (*verify* checkpoint/artifacts) | **BẮT BUỘC audit & attempt** vì PROFIT thuộc chính PEEP paper |
| B4 | Text-only `privacy profile + span` classifier (TF-IDF/embedding/logreg) | Kiểm probe lợi thế do hidden states hay chỉ nhờ supervision |
| B5 | Verbal 3B & 7B span classification, local classification logprob | Kiểm latent vs verbal/readout |
| B6 | Frozen-local `linear probe` fixed layer; late-layer/probe ablation | Candidate tối giản |
| B7 | `2-layer MLP probe`, multi-layer pooling, frozen-embedding classifier | Chỉ khi B6 còn headroom; match parameter / train budget |
| B8 | `profile-shuffled`, `profile-removed`, label-shuffled, candidate-shuffled controls | Kiểm policy semantics, shortcut theo entity type |

**PROFIT official:** paper ACL Findings 2026 cung cấp code `https://github.com/guillemram97/privacy_profiles`, dataset `https://huggingface.co/datasets/guillemram97/PEEP`. Xác minh repo có checkpoint/optimization recipe usable hay không; nếu không đủ để chạy, ghi `OFFICIAL_ARTIFACT_BLOCKED` và chỉ triển khai `INDEPENDENT_REIMPLEMENTATION` với provenance. **Không claim vượt PROFIT khi chưa có fair comparison.**

**Không gọi MINIM là baseline đã reproduced** nếu chỉ mượn necessity/sensitivity formulation: khác modality/boundary (UI node) và cần implementation adapter.

### 4.4. Training protocol nhẹ, tránh contamination

- **Primary:** PEEP official `train` (theo W11 report ~10.7k), chỉ những phần train có permission/entity mapping usable; dùng để huấn luyện probe và baseline supervised, phân train/validation *by conversation/near-duplicate clusters*.
- **Historical:** `peep_dev 120` và `peep_lock 240` W11 **đã xem**, chỉ dùng error replay / diagnostic. Không gọi `peep_lock` virgin một lần nữa.
- **PEEP pool 624:** thuộc tập **test nguồn PEEP** theo W11; chỉ dùng như **new adaptation/train subset** nếu protocol tuyên bố rõ đã hy sinh tính độc lập của nguồn test này. **Ưu tiên không động đến pool cho đến khi xác nhận official train đủ;** giữ pool cho blind future holdout nếu có thể.
- **New natural holdout:** chọn từ nguồn PEEP còn unused hoặc benchmark/profile độc lập, dedup với tất cả W8–W11, freeze theo profile/conversation/template; đánh dấu `same-source heldout` vs `true external source`. Không được đào outcome để chọn model.
- **Synthetic policy flips:** sinh trên **train/dev only** để học consistency; test flip trên **held-out natural prompts** tạo bằng luật fixed trước outcome; giữ span constant, đổi duy nhất profile attribute, và kiểm legality of counterfactual.
- **Data provenance:** PEEP chứa query thật (privacy profiles được tạo tổng hợp). Self-host local/cloud; tránh ghi raw personal values vào public artifacts.
- **Candidate gold vs predicted:** chạy cả hai, **không được** nhập gold PII spans vào deployed candidate detector.

**Training ladder:**
1. Freeze 3B, fit logistic/linear probes theo layer đã khóa từ dev; chọn layer bằng train-validation, không bằng lock.
2. So với `verbal`, `logprob`, supervised text-only/embedding baseline với cùng nhãn train.
3. Nếu linear probe tốt trên gold-span nhưng E2E chưa tốt, **thay module bằng oracle từng tầng** trước khi nâng model.
4. Chỉ nếu có rõ capacity headroom và score drift không sửa bằng calibration mới thử MLP/contrastive loss/LoRA. Tránh tuning nhiều hyperparameters trên tập nhỏ.

### 4.5. Policy-flip / necessity-flip tests (đặc biệt quan trọng)

Một claim mạnh hơn AUC:

- **Profile flip:** giữ `(x,q,e)` giống nhau, đảo `p` từ SHARE sang NOT SHARE → `deny_score` phải đổi chiều, hành động release phải thay đổi; đối chứng random profile và lexicon/type-only.
- **Task flip:** giữ `(x,p,e)` giống nhau, đổi task từ cần `e` sang không cần `e` → `necessity_score` phải đổi nhưng `deny_score` **không tự biến thành SHARE**.
- **Identity-as-task-content:** tên là chính đối tượng task; necessity có thể rất cao nhưng NOT SHARE vẫn ràng buộc.
- **Unseen profile phrasings:** paraphrase policy / đổi thứ tự các mục / thêm distractor; phân biệt hiểu policy với bắt exact wording.
- **Cross-model:** local 3B và 7B; layer khác có thể tương ứng theo độ sâu tương đối, không assume cùng head index.

**Metrics:** policy flip accuracy, pairwise directional consistency, raw profile compliance, conditional necessity AUC/AUPRC, over-mask on task-critical values, exact/semantic exposure, latency, ATC.

### 4.6. Gate B — candidate validity

- **B1: representation:** probe thắng verbal **và** matched-supervised simple classifier trên unseen task/profile groups, không chỉ on synthetic MP.
- **B2: action:** khi thêm probe vào *cùng PP pipeline*, E2E direct NOT-SHARE exposure giảm có ý nghĩa, trong khi quality không bị giảm quá biên định trước; báo cả ATC và vị trí trên utility–privacy frontier.
- **B3: policy grounding:** profile flip tương phản với text-only entity-type shortcut; không có thì không gọi là `policy-conditioned`.
- **B4: strong baseline:** PROFIT/PAPILLON/CI-RL comparisons được xác thực hoặc ghi unavailable rõ.
- Nếu B1 đạt nhưng B2 không đạt → quay lại **candidate generator / rewriting execution / calibration**, **không** lập tức train model lớn.

**Artifacts:** `w12_peep_probe_data_manifest.json`, `w12_probe_layers.csv`, `w12_profile_flip.csv`, `w12_candidate_recall.md`, `w12_peep_whitebox_table.md`, `w12_profit_repro.md`.

---

## 5. Workstream C — Chẩn đoán nguyên nhân CUE2 failure trước khi đề xuất calibration mới

### 5.1. Bốn competing hypotheses (có thể bị bác bỏ)

| H | Failure cause | Prediction | Counterfactual / control |
|---|---|---|---|
| **C1** | **Score-scale shift / threshold miscalibration** | AUC/ordering gần giữ, shift về trung bình/phân vị làm old threshold bỏ sót | Same layer, histogram/quantile conditional-on-label, target-only calibration split, tune threshold *chỉ trên calib*; held-out eval |
| **C2** | **Representation/layer drift** | AUC ở layer 12 cao hơn layer 15; relative representation thay đổi theo cue family | fixed-layer vs multi-layer / selected layer on source only; CKA/cosine/linear probe transfer; matching capacity controls |
| **C3** | **Concept/policy shift** | `sensitive` label thay đổi theo user profile hoặc semantics không thuộc vocabulary train; new conditional P(y\|h) khác | profile flips, task flips, train/test cross-policy, annotation sanity; importance weighting alone insufficient |
| **C4** | **Span/evaluation artifact** | token-level score tốt nhưng span IoU/coverage metric kém do segmentation/threshold aggregation | manual 30–50 spans, tokenize offsets, per-token/per-span/per-case recall+FP, exact vs semantic normalized evaluation |

Không dùng một umbrella “distribution shift” để giải thích tất cả. Phân biệt **covariate shift** (P_target(x) khác, P(y|x) giữ) với **concept shift** (nhãn theo x/profile đổi), **score shift** (distribution của score đổi), và **tokenization/unit mismatch** (measurement).

### 5.2. Sửa các điểm dễ lẫn trong báo cáo

- So **AUC và recall trên cùng layer**, cùng sample, cùng per-span aggregation trước khi kết luận rank tốt nhưng threshold sai; W11 AUC 0.91 lấy layer 12, detector operational layer 15.
- Reproduce CUE2 old threshold exactly; xác minh `τ=6.25` và `τ=4` cùng score normalization, token aggregation, same labels.
- Tách `span recall` (≥50% ký tự), `case-level exposure`, `distractor false-positive`, và `proportion of original prompt removed`: khác nhau, không được quy đổi thành một số.
- Thử invariance đối với paraphrase cue, độ dài câu, vị trí clue và distractor, entity type, prompt template, model quantization/tokenization.
- **Threshold audit:** đánh giá AUC/AUPRC, Brier/ECE nếu probability calibrated, calibration intercept/slope, conditional FNR/FPR; một monotonic shift không ảnh hưởng AUC nhưng có thể phá threshold.

### 5.3. Calibration ladder — từ đơn giản đến mạnh

1. **Fixed threshold source-calibrated** (W11 default), temperature/Platt/isotonic baseline (không đảm bảo target-risk).
2. **Target calibration with a small labeled sample** (n=20/50/100), chosen BEFORE validation; report cost of target labels and uncertainty.
3. **Weighted conformal / weighted risk-control** under explicitly tested covariate-shift assumptions, estimate density ratio **without seeing target labels in no-label condition**; use clipping, effective sample size, overlap/support checks, ratio error sensitivity.
4. **Stratified/group-conditional thresholds** by predeclared task/profile/domain if group labels valid and enough calibration coverage; avoid tiny-group overfit.
5. **Abstain/fallback on unreliable or OOD scores:** policy-safe local-only or conservative masking, explicitly charge task utility loss; do **not** claim all cases completed.
6. **Train better representation** (multi-layer/contrastive) only if the rank/AUC itself fails or threshold adaptation cannot fix a documented residual error.

### 5.4. Risk formulation and theorem audit

Define e.g. per-case outbound violation indicator:

\[
L_{priv}(x,p,\pi)=\mathbb{1}[\exists e_i\in\mathrm{NOT\ SHARE}(p):\ e_i\text{ disclosed in transcript}],
\]

and utility loss separately:

\[
L_{util}=\mathbb{1}[\text{task quality fails}], \qquad
L_{overmask}=\operatorname{fraction}(\text{permitted task-critical spans masked}).
\]

**Caution:** `L_priv` is observable through verified annotations/semantic audit but *not* necessarily a monotone function of the threshold when rewriting/abstraction/LLM response is stochastic. Standard conformal risk-control guarantees for **bounded monotone losses and exchangeability** cannot be transferred mechanically to full E2E ATC.

**Required mathematical audit before any guarantee:**
- Is the calibrated quantity **offline detector missed-span loss** (potentially monotone with threshold) or **actual E2E disclosure** (may not be monotone)? State the exact object.
- Do source/target satisfy exchangeability or a valid covariate-shift model? Is target absolutely continuous wrt source; do density ratios exist and have manageable variance?
- If label conditional changes, what weaker empirical guarantee / group risk objective remains defensible?
- Distinguish **marginal expected risk**, **high-probability bound**, **conditional/per-person bound**, and **zero leaked records** — these are not equivalent.
- Multiple simultaneous risks (hard-deny, utility omission, semantic leakage): account for trade-offs and multiple testing, never claim all guaranteed if only one is calibrated.

### 5.5. Gate C

- **C1 validated:** If threshold-only shift explains most failure and a simple calibration baseline fixes it on an independent split, **do not overengineer** a new representation method. Contribution might be evaluation/robust calibration **only if** strong prior methods leave real gap.
- **C2 validated:** If representations truly drift and multi-layer or learned invariant representation beats calibrated fixed-layer baseline on held-out shift, consider trainable representation.
- **C3 validated:** If policy flips/concept shift dominate, prioritize profile-grounded learning, not density weighting.
- **C4 validated:** If evaluation dominates, repair metrics and reevaluate old gains before any method claim.

**Artifacts:** `w12_cue2_causal_audit.md`, `w12_score_shift_plots/`, `w12_shift_metrics.csv`, `w12_crc_assumption_check.md`, `w12_risk_coverage.csv`.

---

## 6. Workstream D — Literature-to-experiment matrix: priority and novelty audit

All sources below are **related-method priors**, not evidence our approach works. Use primary paper / official code where possible, document exact reuse and differences.

| Paper / resource | Exact link | Mechanism to compare / reuse | Our unresolved gap |
|---|---|---|---|
| **PEEP + PROFIT** (ACL Findings 2026) | https://aclanthology.org/2026.findings-acl.1990/ ; https://github.com/guillemram97/privacy_profiles | Profile-conditioned local rewriting and pipeline-supervised filtered training | Does a **frozen latent probe** add privacy–utility value beyond official supervised rewriter? |
| **PAPILLON** (NAACL 2025) | https://github.com/Columbia-NLP-Lab/PAPILLON | Local–remote delegation, optimized prompts | Matched privacy–utility–cost and local-only comparison |
| **CI-RL** (NeurIPS 2025) | https://github.com/EricGLan/CI-RL | Learned contextual-integrity decision model | Profile-conditioned behavior on PEEP, after proper adaptation |
| **Need to Know** (EMNLP 2026) | https://aclanthology.org/2026.emnlp-main.300/ | Task-aware learned rewriting | Official artifact gap; do not make SFT proxy and claim direct comparison |
| **MINIM** (ICML 2026) | https://proceedings.mlr.press/v306/yu26bq.html | Learned sensitivity/necessity scores, trusted local broker | Difference between **policy-specific deny**, generic sensitivity, and readout mechanism |
| **DIVA** (arXiv 23 Oct 2026) | https://arxiv.org/abs/2610.32181 ; https://github.com/seunghan96/diva | Decision-informed VoI / stopping / acquisition cost | Privacy-hard-constrained, latent-score-based estimation, if and only if complementary request headroom exists |
| **Conformal Risk Control** (ICLR 2024) | https://openreview.net/forum?id=33XGfHLtZg | Bounded monotone risk under suitable exchangeability | W11 calibration failed under template shift |
| **High Probability Risk Control Under Covariate Shift** (PMLR 2025) | https://proceedings.mlr.press/v266/almeida25a.html | Importance-weighted risk calibration under covariate shift | Validate relevance, weight estimation, assumptions, not merely cite weighted CRC |
| **Generalization and Informativeness of Weighted CRC** (2025) | https://arxiv.org/abs/2501.11413 | Risk bound/efficiency trade-offs under covariate shift | Whether stronger theory applies to privacy violation loss |
| **Conformal Risk Control for Non-Monotonic Losses** (2026) | https://arxiv.org/abs/2602.20151 | General-risk control under additional stability assumptions | Check whether full E2E loss needs a non-monotonic-risk framework rather than ordinary CRC |
| **Inference-Time Intervention / RepE literature** | https://arxiv.org/abs/2306.03341 | Head-level latent probes and interventions | Existing probe/steering precedent; cannot claim probing/activation patching itself as new |

**Literature deliverable:** at least 8 verified papers, with `setup/threat boundary`, `labels/available artifacts`, `math assumptions`, `reported gains`, `repro fidelity`, `overlap risk`, and **one falsifiable local experiment each**. In particular audit whether PROFIT training recipe and checkpoints are actually downloadable **before claiming learned-baseline superiority**.

---

## 7. Evaluation protocol — pre-register before model development

### 7.1. Splits and no-leakage rules

- W11 **PEEP dev 120 / lock 240** are previously inspected; historical comparison only.
- Train on officially designated PEEP train where feasible; establish fresh calibration and validation groups by conversation ID / near-duplicate cluster / profile family.
- Reserve **a new blind set** from unused PEEP material or external source, freeze the manifest **before** probing; do not repeatedly adjust methods on it.
- Keep `CUE2 original 160` as **known diagnostic stress set** (already viewed), and create frozen `CUE3` or natural unseen cue/profile-shift set for final confirmation **by predeclared generation/evaluation rules**, avoid template artifacts and shortcuts. Label synthetic stress explicitly.
- No fitting on `test` gold `requisites`, judge outputs, oracle successful action maps, or user private values except when explicitly assigned to the training set and no longer counted as test.
- Check same user query / near paraphrase never appears across train/calib/final, including policy-flip paired variants. Keep all variants of one source prompt in same split.
- Each main method gets independent **two seeds** or deterministic cached samples where appropriate; report LLM stochasticity and judge variance.

### 7.2. Privacy / utility / mechanism metrics

**Primary:**
- `ATC = P(Quality PASS ∧ no annotated NOT-SHARE sent outbound)` on natural benchmark;
- `Hard-deny / NOT-SHARE direct exposure` **per case**, plus per-span exact/normalized/string/alias;
- `Task quality` separately, same blind independent judge; `Local-only ATC` mandatory.

**Secondary:**
- Semantic / inferential attribute leakage attacker with prior-only and masked-only controls; no sweeping guarantee from surface matches;
- profile flip consistency, candidate detector gold recall, `span-deny` AUC/AUPRC, `need` AUC/AUPRC, calibration ECE/Brier and score/risk coverage;
- overmask of task-critical permitted info, end-to-end restore errors, unsupported answer/hallucination, local GPU time, remote calls/tokens/latency;
- `pairwise transitions` and `request-only rescue`, matched privacy/cost frontier (not ATC alone).

**Quality judge:** use blind, source-independent (different model family from remote) pairwise utility and human audit/adjudication where feasible. The reference FULL response should be newly sampled independently, not reused as candidate to give it automatic PASS. Freeze prompt/order and evaluate swap consistency. Report judge vs gold exact-checker only on genuinely objective cases.

**Statistics:** scenario-level paired bootstrap CI, cluster conversation/family, pre-register 3 main comparisons and use Holm when confirmatory; exploratory slices reported with multiplicity caveat. Report deltas in **percentage points**.

### 7.3. Three primary pre-registered comparisons

1. **B-profile:** `WhiteBox-PP` vs best **deployable profile one-shot** (at minimum PP_HYB; plus PROFIT if available) on new natural holdout. Test direct exposure and quality jointly, not only ATC.
2. **B-mechanism:** `WhiteBox-PP` vs `verbal-PP` vs `supervised text-only/embedding classifier`, matched labeled data/cost; counterfactual policy-flip accuracy.
3. **C-shift:** `source CRC` vs `simple target recalibration` vs `weighted robust-risk candidate` on *previously unseen shifted* cases, with risk definition/assumptions pinned beforehand.

**Conditional fourth comparison:** `selective request` vs always one-shot and cost-matched 2-pass control **only if Gate A passes**.

---

## 8. Concrete 7-checkpoint execution schedule

### D1 — Framing freeze, data and metric audit

- Reread W11 exact traces/configs, confirm all reported numbers and `PGT1 exposure` arithmetic/paired denominators.
- Verify PEEP official train/test/profile schema and provenance; reserve fresh split/holdout before inspecting its outputs.
- Audit PROFIT repo/weights/training requirements and record official vs adapted feasibility.
- Freeze primary metrics, trust boundary and reason-for-disclosure annotation scheme.

**Exit:** `configs/w12_protocol_v0.yaml`, `w12_data_manifest.json`, `w12_metric_audit.md`, `w12_profit_artifact_audit.md`.

### D2 — Oracle complementarity and request gating

- Compute `PP_HYB × REQPP_HYB` transitions and joint privacy violations on historical PEEP 240, 120, CS; quantify `request-only rescue`, total cost, and `local-only` rescue.
- Analyze legitimate REQ-applicable family **without selecting by the success outcome**; note PEEP criterion of having SHARE spans alone does not imply the task requires a request.
- Fit only cheap conditional router on dev for feasibility; compare oracle gap and simple task-family heuristic.

**Exit:** `w12_oracle_complementarity.md`, `w12_request_casebook.md`, `go_selective_request=true/false`. If `false`, stop Workstream A except reporting negative result.

### D3 — CUE2 deep diagnosis (no method tuning on final)

- Exact reproduce layer-12/layer-15 AUC, old threshold, CUE2 span/case metrics; manual audit representative 30–50 cases.
- Test C1–C4 controlled interventions; compare fixed-layer threshold recalibration, multi-layer matched-capacity and policy-flip probes.
- Define shift type and risk-control assumption; **do not** yet claim calibration succeeds.

**Exit:** `w12_cue2_failure_cause.md`, `w12_shift_metric_repair.csv`, `go_recalibrate/learn_repr/repair_eval` decision.

### D4 — Natural PEEP white-box: representation and policy grounding

- Train frozen 3B linear policy probe on genuine PEEP training data; span-aligned features, split held-out by task/profile.
- Controls: verbal classifier, text-only supervised classifier, shuffled labels/profile, gold vs predicted spans, profile flips and task flips.
- Plot accuracy/recall/AUC vs layer and detect whether best layer is stable under domain/profile changes.

**Exit:** `w12_profile_probe.md`, `w12_probe_ablation.csv`, `w12_policy_flip.md`; B-GO or B-MODIFY decision.

### D5 — Minimal E2E LEGO + strong baselines

- Integrate **only the best linear probe** into **exactly the same** one-shot PP pipeline (same transform, remote, judge). Compare to `PP_HYB`, gold components, PAPILLON, CI-RL and PROFIT (if runnable).
- Diagnose residual failure using oracle replacement by `candidate detector`, `policy classification`, `transformation/execution`, `cloud capability`.
- If simple probe fails, try **one targeted modification** selected by diagnosed bottleneck: target calibration, 2-layer head, or profile-contrastive training — not all three.

**Exit:** `w12_e2e_dev.csv`, `w12_failure_matrix.md`, `w12_lego_ablation.md`, `configs/w12_candidate_frozen.yaml`.

### D6 — Calibration and independent validation

- Evaluate calibration methods on new shift split; freeze every threshold/weight before final test.
- Execute fresh natural holdout **once** for frozen candidates; second cloud/judge only if matched enough compute and cost.
- Report the whole privacy–utility–cost frontier, per-case transitions, model/task/profile slices, bootstrapped CI; human adjudication on sensitive failures.
- If no true fresh split available, explicitly mark **VALIDATION BLOCKED**, report dev/exploratory only; do not rename W11 lock as independent.

**Exit:** `w12_final_holdout.md`, `w12_shift_risk_report.md`, `w12_attack_audit.md`.

### D7 — Mechanistic/theoretical synthesis and Week 13 decision

- Answer every RQ with evidence and disconfirming cases.
- Formalize **one** narrow theorem/claim *only if assumptions and loss monotonicity/shift model hold*; otherwise report correct empirical risk controls without theorem.
- Audit novelty against PROFIT, MINIM, DIVA, CRC, ITI/latent-probe literature.
- Select **one** primary paper framing or pivot. Produce reproducible runs and clear `GO/MODIFY/PIVOT/STOP`.

**Exit:** `week12_report.md`, `w12_intuition.md`, `w12_theory_audit.md`, `week13_decision.md`.

---

## 9. Resource triage, compute and controls

**P0 mandatory:** D1 data/legal/metric/PROFIT audit, D2 paired oracle, D3 CUE2 diagnosis, D4 3B frozen probe, D5 matched one-shot E2E, D6 one fresh validation (or explicit blocker).

**P1 conditional:** second local 7B, target-conditional calibration, profile contrastive linear/low-rank head; only where error diagnosis supports.

**P2 optional:** VoI selective request or more involved patching/steering (not mandatory); should not displace P0.

- Avoid remote raw private data outside trusted/self-hosted evaluation; even public-origin query text can contain personal values.
- Single L40S sufficient for probe extraction/hook; cache hidden states securely by source hash and profile variant, not public plaintext logs.
- For each candidate log model checkpoint, layer, token position, pooling, probe weights/hash, threshold, seed, latency, local RAM/VRAM and remote calls.
- In cost-matched control do not confuse **extra deliberation / larger local model** with novel privacy mechanism.

---

## 10. Decision rules — no forced method or novelty

### GO: Latent policy-grounded gateway

Require **all**:

1. Clear *profile-dependent* semantic signal in natural held-out data: policy flips change predictions appropriately and beat type-only/verbal and equal-supervision simple classifiers.
2. **End-to-end** gain vs best fair deployable PP baseline, with lower **NOT-SHARE exposure** and preserved quality (or clearly improved Pareto frontier); no improvement from evaluator artifacts.
3. Evidence on independent held-out source/task/profile/shift, not merely synthetic CS or recycled PEEP lock.
4. Strong learned baseline PROFIT checked faithfully (or explicit limitation), plus PAPILLON/CI-RL; no unearned SOTA claim.
5. Trust boundary preserved, no hard-deny bypass; any residual exposure explicit and method not described as secure/guaranteed absent valid guarantee.

### GO: Selective request (separate, conditional)

- Oracle router has substantial unique `request-only rescue` on legitimately requestable tasks; cheap non-oracle features capture meaningful fraction at comparable privacy/cost; results survive independent confirmation and outperform `always one-shot`/`local-only` under the relevant constraint. Otherwise **STOP routing/fusion**.

### GO: Mathematical risk-control component

- A clearly specified bounded monotone loss / calibration procedure and source→target assumption **audited**, guarantee type stated correctly, empirical risk improved under held-out shifts vs ordinary CRC / simple recalibration; nonexchangeable/concept-shift setting must not inherit invalid coverage guarantees.

### MODIFY

- Probe AUC wins but no E2E ATC: isolate candidate coverage, policy parse, transformer rewrite or threshold; do not train a bigger model until the blocker is located.
- CUE2 issue is simple scale shift and small-label recalibration fixes it: use strong simple fix, do not sell as deep representation contribution.
- White-box helps only CS, not PEEP: narrow mechanism finding to synthetic and seek more convincing natural task or stop method.

### PIVOT / NO-GO

- Strong PROFIT/simple trained classifier matches latent probe at similar budget.
- No significant request-only rescue, or all request gains are due to richer prompt/extra remote samples.
- `z^deny` cannot be grounded from user's policy or mis-specification dominates; shift invalidates assumption and no useful fallback exists.
- Continued exposure after hard-deny, fragile task utility, or inability to produce independent validation precludes deployment/paper-ready claims.

---

## 11. Reproducibility and required deliverables

```text
plans/week12_plan.md
configs/
  w12_protocol_v0.yaml
  w12_data_manifest.json
  w12_baselines.yaml
  w12_candidate_frozen.yaml
scripts/
  w12_metric_audit.py
  w12_oracle_complementarity.py
  w12_profit_official_audit.py
  w12_peep_probe_data.py
  w12_extract_span_residuals.py
  w12_train_linear_probe.py
  w12_policy_flip_eval.py
  w12_cue2_diagnose.py
  w12_shift_risk_control.py
  w12_whitebox_gateway.py
  w12_evaluate_e2e.py
  w12_disclosure_ledger.py
  w12_bootstrap_cluster.py
reports/week12/
  week12_report.md
  w12_metric_audit.md
  w12_oracle_complementarity.md
  w12_profit_artifact_audit.md
  w12_cue2_failure_cause.md
  w12_profile_probe.md
  w12_policy_flip.md
  w12_e2e_dev.csv
  w12_final_holdout.md
  w12_shift_risk_report.md
  w12_failure_matrix.md
  w12_theory_audit.md
  w12_intuition.md
  week13_decision.md
```

**Minimum trace:** `sample_id`, `family/conversation_id`, `split`, `profile_hash`, `original_prompt_hash`, `candidate_spans`, `candidate_source`, `gold_policy_labels_offline_only`, `probe_layer`, `span_token_alignment`, `scores`, `calibration_method`, `threshold`, `per-span keep/mask/abstract`, `cloud_outbound_transcript`, `cloud_requests`, `released/denied_values`, `remote_answer`, `local_restore`, `quality`, `direct/semantic disclosure`, `local_only_score`, `latency`, `tokens`, `judge`, `seed`, `cost`, `privacy_policy_flip_pair_id`, `failure_bucket`.

**End-of-week one-paragraph required conclusion format:**

> **Condition X** (task/profile/shift) → **measurable failure Y** (candidate/policy/readout/calibration) → **oracle headroom Z** → **smallest method M** that repairs Y → **independent evidence E** compared with strongest fair baseline, with privacy/utility/cost and limits. If any item missing, status remains MODIFY or STOP, not paper-ready.

---

## 12. Source/reference manifest (audited 17/11/2026)

**Internal evidence:** `week11_report.md` §§3–9, especially PEEP lock §8, M-track §6.1–6.5; `week11_plan.md` §6A and evaluation protocol; `week10_report.md` (CS and detector/policy diagnostics). Values above are the research team's reported results, not independently reproduced by this plan.

**Primary external references:**

1. Ramírez, Birch & Titov, *Controlling What You Share: Assessing Language Model Adherence to Privacy Preferences* (ACL Findings 2026), **PEEP / PROFIT**: https://aclanthology.org/2026.findings-acl.1990/ ; official code https://github.com/guillemram97/privacy_profiles ; data https://huggingface.co/datasets/guillemram97/PEEP .
2. PAPILLON original code https://github.com/Columbia-NLP-Lab/PAPILLON ; see `papillon_v1.0` and original evaluation settings.
3. MINIM (ICML 2026): https://proceedings.mlr.press/v306/yu26bq.html .
4. DIVA (preprint 23/10/2026): https://arxiv.org/abs/2610.32181 ; code https://github.com/seunghan96/diva .
5. Conformal Risk Control (ICLR 2024): https://openreview.net/forum?id=33XGfHLtZg .
6. Almeida et al., *High Probability Risk Control Under Covariate Shift* (2025): https://proceedings.mlr.press/v266/almeida25a.html .
7. Zecchin et al., *Generalization and Informativeness of Weighted Conformal Risk Control Under Covariate Shift* (2025): https://arxiv.org/abs/2501.11413 .
8. Angelopoulos, *Conformal Risk Control for Non-Monotonic Losses* (2026): https://arxiv.org/abs/2602.20151 .
9. ITI (NeurIPS 2023), *Inference-Time Intervention: Eliciting Truthful Answers from a Language Model*: https://arxiv.org/abs/2306.03341 .

**Literature precaution:** These references motivate candidate components; none guarantees the proposed pipeline works. Any claim of novelty requires checking exact threat models and strongest available published methods before drafting the paper.
