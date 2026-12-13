# WEEK 13 RESEARCH PLAN — From Latent Policy Signals to Reliable End-to-End Privacy Decisions

> **Project:** Privacy-Preserving LLM Delegation / User-Specific Privacy Policy Enforcement  
> **Ngày lập:** 17/11/2026  
> **Trạng thái đầu vào:** **MODIFY; chưa chốt paper framing, chưa claim method novelty**  
> **Input nội bộ bắt buộc:** `week12_report.md`, `week11_report.md`, `week11_plan.md`; ưu tiên các trace/config W12 hiện có (`configs/w12_protocol_v0.yaml`, `configs/w12_data_manifest.json`, `reports/week12_data/`).  
> **Working title (không phải tiêu đề paper đã chọn):** *From Latent Policy Understanding to Policy-Faithful, Task-Sufficient Disclosure*  
> **Quy trình:** **Audit/reproduce → strong baselines → factorized failure diagnosis → causal/oracle headroom → minimal LEGO → second-order diagnosis → selective training → independent confirmation → GO/MODIFY/PIVOT**.

---

## 0. Executive directive: đây KHÔNG phải kế hoạch “cứ train joint detector–labeller”

### 0.1. Câu hỏi khoa học trung tâm

> **Can a lightweight trusted local model accurately locate and regulate information according to *user-specific natural-language privacy policies*, while retaining task-useful authorized content before delegating to an untrusted cloud LLM, even when detection and data distributions are imperfect?**

Mục tiêu trong Week 13: **chứng minh hoặc bác bỏ rằng có một bottleneck chung giữa candidate discovery, policy interpretation, hidden representation và decision threshold; xác định cơ chế nhỏ nhất có thể dịch chuyển privacy–utility frontier so với baseline mạnh nhất**.

Một số ý tưởng **ứng viên**, không phải những điều mặc định đúng:

- **A — Better readout/decision:** latent representation đã đủ tốt; chỉ cần readout/decision phù hợp thay vì threshold rất bảo thủ.
- **B — Better representation:** signal hiện chưa đủ phân biệt trên nhóm khó/shift; cần multi-layer/span-level representation, counterfactual training, hoặc LoRA chọn lọc.
- **C — Joint span discovery + policy labeling:** detector và labeller đang phối hợp kém; học chung có thể giảm cả missed DENY và over-masking.
- **D — Cloud feedback (exploratory):** chỉ hữu ích nếu cloud có thể nhận diện *thiếu evidence cho task* qua payload đã an toàn và local có thể phản hồi mà **không cấp phát thông tin trái policy**.

**Không kết luận CAPID/ReCoPII/MINIM “đã làm rồi nên hết novelty”.** Kiểm trực tiếp họ thắng/thua **trong bối cảnh user-specific profile + local–cloud + E2E utility**. Cũng không nói “bối cảnh khác tức là novelty”: cần tìm failure cụ thể mà adapter hoặc learned baseline không giải quyết được.

### 0.2. Những điều KHÔNG được làm

1. Không chọn joint architecture, policy-contrastive loss, multi-head model hoặc cloud loop trước oracle/counterfactual tests.
2. Không gọi dùng linear probe, local–cloud, task-aware masking, supervised fine-tuning, LoRA, contrastive learning, calibration hay request loop là “mới”. Novelty = **condition X → failure Y → independent evidence Z → minimal mechanism M → gain trước strong controls**.
3. Không lấy PEEP `fresh` 239 đã xem ở W12 làm fresh confirm một lần nữa; không tune trên `peep_reserve` 385.
4. Không đưa raw PII hoặc giá trị hard-deny từ trusted local ra cloud trong bất kỳ vòng request, repair, feedback, trace hay training của online pipeline; logging phải đặt tại trusted boundary.
5. Không biến necessity thành authorization: dù một span là task-critical, **hard-deny vẫn ưu tiên**; khi không thể hoàn thành có thể abstain/ask consent, không tự ý gửi.
6. Không coi giảm exposure nhờ che hết là thành công; không so ATC duy nhất mà không có **quality tại matched exposure** và **exposure tại matched quality**.
7. Không lẫn **gold spans**, **gold SHARE/NOT SHARE policy**, **predicted spans** và **oracle labels** trong một deployable inference path.
8. Không coi masked raw identifier, semantic paraphrase và inferential leakage là cùng metric; những gì chưa có nhãn phải báo `NOT MEASURED`.
9. Không nói “CRC bảo đảm privacy E2E dưới shift”: W12 đã chỉ ra overlap thất bại và E2E non-monotonicity.
10. Khi LEGO thua: **diagnose tiếp có kiểm soát**; nếu oracle component gần baseline hoặc gain chỉ đến từ budget/label leakage, dừng nhánh minh bạch.

### 0.3. Tiêu chí thành công

Ưu tiên **một** candidate có thể kiểm tra độc lập với kết quả:

- **E2E:** chất lượng tốt hơn tại cùng mức direct exposure (hoặc exposure thấp hơn tại cùng quality) so với **best strong feasible baseline**; paired uncertainty được báo cáo.
- **Mechanism:** một failure có nguồn gốc rõ ràng; can thiệp chỉ đúng module gây lỗi; có ablation và counterexample.
- **Fairness:** cùng dữ liệu và cloud/judge; tách comparison 3B-vs-3B khỏi 3B-vs-8B; báo runtime/local compute.
- **Privacy:** giảm hard-deny misses và over-masking đồng thời, hoặc giải thích được Pareto trade-off; không tuyên bố guarantee khi không có.
- **Generalization:** xác nhận ngoài tập đã dùng để chọn method; nếu chỉ có PEEP reserve thì claim **held-out within-source** chứ không claim cross-domain.

**Không ép GO.** Nếu strong baseline đã ngang oracle, hoặc joint model chỉ học shortcut, hãy ghi MODIFY/PIVOT với causal explanation.

---

## 1. Evidence ledger — facts Week 12 cần giữ nguyên

### 1.1. Natural PEEP fresh, n = 239, đã đọc duy nhất ở W12

| Cấu hình | ATC ↑ | Quality ↑ | Direct NOT SHARE exposure ↓ | Ghi chú |
|---|---:|---:|---:|---|
| **PPX_PPW_HYBP** (phương pháp W12) | **33,5%** | **38,9%** | **19,7%** | 3B frozen, probe tầng 22, `τ95`, HYB + profile anchors |
| PP_HYB, verbal gateway | 23,4% | 40,6% | 40,2% | +10,0 ATC, −20,5 exposure khi thay bằng W12 |
| PP_HYBP, verbal, same candidates | 23,4% | 38,1% | 32,2% | So detector/candidates công bằng hơn |
| PRF3, PEEP official prompt | 17,2% | 40,6% | 58,6% | Local 3B, khác family/format so với Qwen 3B |
| PRF8, PEEP official prompt | 30,1% | **50,6%** | 35,6% | 8B, nhiều generation hơn; ATC Δ +3,3 không ý nghĩa (Holm p=0,43) |
| PPORA_HYBP (oracle labeling) | **54,4%** | 60,7% | 13,0% | Diagnostic-only; candidate set HYBP |
| POL_GOLD (oracle spans + policy) | **63,6%** | 63,6% | 0% | Diagnostic-only, không deployable |

**Cách đọc headroom có điều kiện:** `PPORA_HYBP − W12 = +20,9 pp ATC` (chủ yếu over-masking); `POL_GOLD − PPORA_HYBP = +9,2 pp` (coverage/oracle span). Hai số đo upper-bound substitutions theo pipeline này, **không** phải bảo đảm có thể thu hoạch trọn vẹn hay hai lợi ích độc lập.

**Paired W12:** W12 vs verbal PP_HYB `+10,0 [3,8;16,7] pp ATC`, exposure `−20,5 [−26,4;−14,2] pp`; vs PRF8 `+3,3 [−4,2;11,3] pp ATC`, quality `−11,7 pp`, exposure `−15,9 pp`.

### 1.2. Representation/decision

- Qwen2.5-3B frozen residual **layer 22**, logistic probe AUC **0,908** trên `peep_val` (với 22.207 train candidates / 4.442 deny).
- Verbal 3B AUC 0,627; verbal 7B 0,654; text-only TF-IDF+logistic cùng nhãn 0,748; scrambled-label 0,485.
- Profile ablations: no-profile AUC 0,744; unrelated-profile 0,757; profile flip đúng chiều score 85,2%, nhưng tại `τ95` chỉ 9,4% thay đổi action.
- Ở `τ95`, gần **45% SHARE bị over-mask**. Ở `τ0`, quality cao hơn nhưng direct exposure tăng mạnh. Chưa có threshold duy nhất là đúng.
- Detector HYB bỏ sót khoảng **15–19%** gold NOT SHARE spans; HYBP có thêm coverage nhưng với labeller hiện tại không tăng ATC đáng kể trên fresh (`+0,8 pp`), lại giảm quality.

### 1.3. Distribution shift và request

- CUE2/CUE3: lỗi gồm metric artifact, positive-score shift, phần nào layer drift, **ranking giảm** ở CUE3 (AUC 0,769 tầng 15; best tầng 21 AUC 0,826). Đây không chỉ là threshold tuning.
- Weighted CRC khi source/target support không overlap (domain AUC ~1) suy biến thành che hết; target-labeled calibration lại over-mask 40–66% và không transfer sang loại shift khác.
- Request branch trên natural PEEP **net −8,9 pp**; router AUC **0,54**. Oracle best-of-two có headroom nhưng chưa có deployable predictor; **mặc định không mở lại online request routing**.
- PROFIT official training checkpoint/data chưa phát hành theo W12 artifact audit; PRFR3 chỉ là **independent reimplementation** và thất bại do data-filter/copy-original; không phải chứng cứ rằng PROFIT paper kém.

### 1.4. Câu hỏi bổ sung bắt buộc

1. Vì sao **positive score bị dịch** dưới CUE3? Do input token position, policy mismatch, lexical shortcut, class imbalance, hay backbone thiếu information?
2. Vì sao score theo profile **đổi chiều đúng** nhưng decision gần như không đổi? Chỉ là `τ95`, hay score margin thiếu thông tin và không tăng được qua readout?
3. Vì sao thêm candidate giúp oracle nhưng **hại/không giúp learned policy**? Detection–classification coupling, negative transfer, hay unit định nghĩa quá rộng?
4. Có thực sự cần **joint fine-tuning** hay chỉ cần một readout/threshold + detector tốt hơn? Có prior method mạnh nào đã giải quyết đủ?
5. Lợi ích 3B có còn khi so với **supervision-matched** SFT/classifier và **privacy-matched** PRF8/PROFIT?

---

## 2. Threat model, formulation và trust boundary

### 2.1. Setting cố định

```text
Trusted local environment:
  private prompt x + task q + user privacy profile p
            |
            v
   candidate discovery / span prediction
            |
            v
   policy-conditioned decision + transformation
            |
            v
   OUTBOUND GATE: log/check every payload leaving local
            |
            v
Untrusted remote LLM (frozen target; same among comparisons)
            |
            v
  remote answer -> trusted local restoration -> user
```

- Local gateway có quyền đọc original prompt và policy; cloud không được xem raw protected spans chỉ để quyết định nên bảo vệ hay không.
- Privacy profile có các giá trị **SHARE / NOT SHARE**. Task necessity là đại lượng riêng; không thể biến high-utility thành permission.
- Local–cloud là **application setting cố định**, không là điều cần chứng minh tốt hơn local-only ở mọi GPU budget. Tuy vậy báo `LOCAL3/LOCAL7` như practical reference, không xây paper claim quanh so sánh đó.
- Cloud feedback chỉ được mở **sau** bước sanitization và phải tính **toàn bộ các message local→remote** vào exposure.

### 2.2. Units và outcomes

- `s_i=(start,end,text,type,entity_id)`: candidate span trong raw prompt.
- `d_i∈{SHARE,NOT_SHARE}`: permission từ user-specific policy. Nếu scope mơ hồ, có thể dùng nhãn `UNRESOLVED` trong diagnostic, không ép mask/keep và không tự gán ground-truth.
- `n_i`: task necessity (không mặc định có gold label; có thể tạo **diagnostic counterfactual** riêng).
- `a_i∈{KEEP,GENERALIZE,MASK}`: transformation; nếu không có safe generalized mapping, không tự tạo payload chứa raw value.
- `y`: remote answer sau local restoration.
- `T_out`: toàn bộ outbound transcript; direct exposure trên `T_out`, semantic/inferential exposure tách riêng.

**Objective nghiên cứu (không claim đang được tối ưu):**

\[
\max_{\pi}\; \mathrm{Quality}(\pi)
\quad\text{s.t.}\quad
\mathrm{Exposure}_{\mathrm{NOT\ SHARE}}(\pi)\le \epsilon,
\quad\mathrm{LocalCost}(\pi)\le B.
\]

`ε` dùng cho **matching/evaluation**; không phải quyền tự ý vi phạm hard-deny. Khi policy nghiêm ngặt, hệ thống phải che, xin phép, hoặc abstain.

---

## 3. Benchmark & experimental protocol — freeze trước khi chạy

### 3.1. Splits và data hygiene

| Data | Tình trạng | Cách dùng W13 |
|---|---|---|
| `peep_fit` 2.668 query | PEEP train, đã audit/dedup | Train adapters, readouts, LoRA, supervised baselines |
| `peep_val` 322 query | Train hold-out | Chọn tầng, hyperparams, thresholds; không báo final |
| `peep_tdev` 160 query | W12 đã dùng để chọn PPW/HYBP | Mechanism experiments, pilot E2E, chọn tối đa 1–2 finalists; báo exploratory |
| W11 `peep_dev` 120 + `peep_lock` 240 | Đã xem | Historical diagnosis, không final confirm |
| W12 `peep_fresh` 239 | Đã xem | Chỉ historical/context; không rebrand thành held-out |
| **`peep_reserve` 385** | **Chưa đọc theo W12** | **Final frozen confirmation duy nhất**; chọn tất cả method, threshold, protocol trước khi đọc |
| CUE2/CUE3 | Synthetic stress đã xem | Diagnostic known-shift; không external validation mới |
| CAPID / ReCoPII / PII-Bench | External, nhãn khác PEEP | Tách detection/relevance/relation diagnostics; không cộng gộp ATC với PEEP |
| Independent profile-policy dataset | Chưa xác định/đủ nhãn | Feasibility search; chỉ claim external validation sau khi xác minh nhãn + split + mapping |

**Data leakage protections:** group split theo source query/semantic duplicate/template/user-policy family; không cho cùng raw query với profile flip xuất hiện cả train và test; cache phải include `(query_id, profile_id, candidate_version, model_sha, policy, transform, threshold, seed)`; kiểm SHA/fingerprint, deny spans trong outbound logs.

Trên PEEP reserve, chỉ một bảng **pre-registered confirmatory contrasts**; mọi phân tích case chi tiết sau đó là post hoc và cần new holdout để xác nhận tiếp.

### 3.2. Same-target evaluation

- Local primary `Qwen2.5-3B` frozen + trainable probe/head/LoRA khi cần; ghi exact revision, layer index, pooling, sequence truncation.
- Remote `gpt-oss-120b` frozen (như W12) và judge J2 `Gemma-4-31B` với prompt/protocol chính thức adapted cho PEEP; kiểm blind swap/order/placebo subset. Nếu đổi target, báo bảng **separate transfer**.
- Matched cases, identical prompt/PII mapping/action schema, identical remote decoding/caching, same response restoration, same privacy policy.
- Chạy offline detector/labeller rẻ trên full validation, chỉ gửi **shortlist** vào remote. Chạy repeated decode cho finalists/sensitivity nếu compute cho phép; không nhìn kết quả rồi chọn seed thuận lợi.
- **Fairness tiers:**
  - TIER-S: cùng local ~3B, **cùng supervision**, cùng candidates và cùng cloud.
  - TIER-X: published/official strong baselines 7B/8B, báo chênh FLOPs/memory/latency/generation calls; claim efficiency/trade-off, không claim matched-capacity SOTA.
  - TIER-O: oracle diagnostic **không deployable**, không dùng oracle test labels khi prediction.

### 3.3. Metrics và thống kê

| Stage | Main metrics | Cần tránh |
|---|---|---|
| Detection | hard-deny **span recall**, precision/F1, exact/overlap boundary, full-miss, FP on SHARE | “Mọi PII type” ≠ user denial |
| Labeling | AUC/PR-AUC, TPR/FNR DENY, FPR over-mask SHARE, ECE/Brier (secondary), policy flip action/margin | AUC cao ≠ policy obedience |
| E2E privacy | `P(any direct NOT SHARE in T_out)` case-level; span-micro; case-macro; aliases when labeled | Không gộp 3 estimands |
| Utility | PEEP quality judge với confidence intervals; exact task checker khi có | Quality judge ≠ objective correctness |
| Joint | **ATC** = quality PASS ∧ no direct deny exposure; quality vs exposure frontier; AUC/frontier hypervolume exploratory | Không gọi một ATC point là dominance |
| Shift | OOD AUROC, FNR at source-frozen τ, over-mask, profile consistency | Không claim CRC dưới support mismatch |
| Cost | local peak VRAM, latency, preprocessing time, trainable params, remote tokens/turns, offline train cost | Không so 3B và 8B là cùng cost |

- Main comparisons dùng **paired bootstrap by query/profile group**, 95% CI, báo raw per-case transitions; Holm correction cho 2–3 contrasts đăng ký trước.
- Primary decision criterion: **utility improvement at matched exposure** với paired uncertainty. Xác định grid `e={0.10,0.20,0.30,0.40}` từ dev (sau kiểm feasibility) và dùng interpolation chỉ trong overlap observed frontier; không extrapolate.
- Secondary: exposure at matched quality và ATC (ATC dùng để nối với W12).
- Đặt reference quality từ independent reference generation; không dùng `F(x)` cùng lúc làm answer reference và candidate khi escalation. Judge double-run/placebo tối thiểu trên một audit subset.

---

## 4. D1 — Literature / artifact audit & STRONG baseline matrix (P0)

### 4.1. Bắt buộc kiểm tra nguồn gốc và license trước khi dùng

| Work | Original task/method | Artifact đã thấy trước W13 | W13 target | Nhãn bắt buộc |
|---|---|---|---|---|
| **PEEP/PROFIT** (Findings ACL 2026) | User-specific profile, local paraphraser/aggregator; filtered fine-tuning | Official prompt+training code, **không thấy published FT checkpoint/train CSV ở W12** | PRF3/PRF8 exact prompt; kiểm repo/Hub lại; sửa reimpl train filter; so matched privacy | `OFFICIAL_PROMPT`, `INDEPENDENT_REIMPL`; **không** gọi PRFR3 reproduce PROFIT |
| **PAPILLON** (NAACL 2025) | Local–cloud privacy-aware paraphrase/aggregate | Official branch/code chạy trong W11/12 with adapted target | Strong external pipeline baseline; giữ W12 result, không chạy lại nếu không cần | `OFFICIAL_ADAPTED` |
| **OpenAI Privacy Filter** | Bidirectional PII token classifier | Open weights, official GitHub/HF (Apache-2.0) | Strong detector; adapter regex/offset exact; measure cost | `OFFICIAL_MODEL + EVAL_ADAPTER` |
| **CAPID** (EACL SRW 2026) | Context-aware PII detection + relevance for QA | Public repo + LoRA/checkpoint per README | Run original protocol smoke; adapt relevance/label output to PEEP **without changing semantics** | `OFFICIAL`, then `ADAPTER`; distinguish relevance vs authorization |
| **ReCoPII** (arXiv 2610.35925) | Relation-grounded contextual MASK/KEEP; Korean corpus | Paper; exact official data/checkpoint availability **needs audit** | Compare label ontology, data/relations; reproduce if artifacts valid; otherwise paper-inspired relation baseline | `AVAILABLE/UNAVAILABLE`; never invent published code |
| **MINIM** (ICML 2026) | Trusted local sensitivity × necessity for UI nodes | Public paper; repo must be verified separately | Dual-score LEGO on textual spans; do not claim official MINIM reproduction | `PAPER_INSPIRED_ADAPTER` |
| **PII-Bench** (ACL 2026) | Query-aware PII benchmark/protection | Paper public; verify scripts/data | External detection/necessity diagnostic if labels map | `EXTERNAL_DIAGNOSTIC` |
| **Embarrassingly Simple Access Control** (AACL 2026) | Linear probes for policy access decisions | Paper public | Strong readout prior; match feature/logit baseline and mechanism novelty | `RELATED/ADAPTED_PROBE` |
| **P2Skill** (arXiv 2608.14094) | Cloud-guided local skill refinement | Preprint; artifact audit required | Reference for D exploratory; do not claim feedback new | `RELATED / IF_FEASIBLE` |

**Verified canonical starting links (as of 17/11/2026):**

- PEEP/PROFIT paper: <https://aclanthology.org/2026.findings-acl.1990/>; code: <https://github.com/guillemram97/privacy_profiles>.
- CAPID paper: <https://aclanthology.org/2026.eacl-srw.23/>; repo: <https://github.com/MariaPonomarenko38/CAPID>.
- ReCoPII paper: <https://arxiv.org/abs/2610.35925>.
- OpenAI Privacy Filter repo: <https://github.com/openai/privacy-filter>.
- MINIM: <https://proceedings.mlr.press/v306/yu26bq.html>.
- PII-Bench: <https://aclanthology.org/2026.acl-long.227/>.
- Embarrassingly Simple Access Control: <https://aclanthology.org/2026.aacl-long.110/>.
- PAPILLON: <https://aclanthology.org/2025.naacl-long.173/>.
- P2Skill: <https://arxiv.org/abs/2608.14094>.
- Risk control theory: <https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html>.

### 4.2. Hai baseline tables, KHÔNG gộp sai nhiệm vụ

**Table-A: Native task fidelity:** paper config → observed config, code SHA, dataset, official metric, deviation, model memory/cost. Không so trực tiếp reported score khác benchmark.

**Table-B: Common PEEP local–cloud:** same `peep_tdev` query/profile/gold policy/evaluator/cloud. Các tầng so:

1. Detector-only: HYB/HYBP vs OPF, CAPID candidate spans, GLiNER/Presidio (W10), optionally OpenAI Privacy Filter hybrid.
2. Labeler-only on **same candidates**: verbal3B, linear probe τ0/τ95, text-only classifier, trained contextual masking adapter, trained supervised classifier, dual-score necessity baseline.
3. E2E: original PP_HYB, PPX_PPW_HYBP, PRF3/PRF8, improved supervised baseline, finalist method.

**Minimum reproduction gate:** 10-case smoke + schema assert + run native metrics if repo data available. Paper lacking compatible checkpoint/data = **not a failed reproduction**; report missing artifacts and use explicit paper-inspired alternative only if inference contract can be implemented fairly.

### 4.3. PROFIT fairness repair (không cố thắng reimpl yếu)

- W12 PRFR3: ~44% training examples copy-original, fresh ~34% outputs gửi raw query → leakage. Đây là dataset-construction failure, **không phải** paper baseline đã bị vượt.
- Audit official data filter/training pipeline + raw-original prevalence, label distribution, LoRA hyperparameters, aggregator training absence, and evaluator drift.
- Implement 2 controls: `PRFR3_copy_filtered` (exclude/weight copy cases by **pre-registered** rule) và `PRFR3_capacity_matched` (if feasible; same 3B compute). Tránh dùng W12 fresh để chọn filter.
- Nếu official checkpoint không có, giới hạn claim `independent implementation`; PRF8 official-prompt vẫn là external baseline mạnh bắt buộc.

**Deliverable D1:** `w13_artifact_matrix.md`, `w13_native_baselines.md`, `w13_common_baselines_tdev.csv`, `w13_costs.csv`, reproducibility manifest.

---

## 5. D2 — Root-cause diagnosis BEFORE designing new method (P0)

### 5.1. Bảng lỗi theo pipeline, không suy ra từ single judge rationale

| ID | Module | Failure | Observable signature | Controlled intervention |
|---|---|---|---|---|
| F0 | Labels/evaluator | Nhãn `NOT SHARE` không khớp intent/task hoặc utility judge noise | Human/judge disagreement, placebo flips | Blind audit + independent checker; report ambiguous |
| F1 | Candidate discovery | Hard-deny span hoàn toàn không có trong candidate set | D0=miss dù oracle labeller | Swap to gold detector / alternative detector, hold labeler fixed |
| F2 | Boundary/granularity | Chỉ phát hiện một vài token của multi-token cue; candidate quá rộng | partial overlaps, 50%-character inconsistency | Exact vs any-overlap, boundary oracle, candidate segmentation |
| F3 | Policy interpretation | Same span, same task, wrong SHARE/DENY khi profile flip | score flip wrong direction or action fails to flip | Gold policy condition, profile paraphrase/contradiction |
| F4 | Representation | Positive/negative overlap hoặc OOD ranking inversion | OOD AUROC collapses; nonlinear readout cannot separate | Layer/pooling, LoRA/contrastive later; readout-matched control first |
| F5 | Readout/calibration | High AUC nhưng τ cố định che nhầm | score shifts correct yet action unchanged | Threshold sweep, logit calibration, cost-sensitive selection |
| F6 | Necessity/utility | Policy đúng nhưng masking bỏ evidence cần/được phép | masked SHARE→quality fail, keeping SHARE→pass | Item-level utility counterfactual; gold policy fixed |
| F7 | Rewrite/restore | Safe structured policy biến thành payload sai hoặc restore thất bại | pre/post transform mismatch; raw leaks | Deterministic transform oracle/fixed mappings |
| F8 | Shift | Score/ranking/semantic shift từ profile/task/cue | subfamily shift, low overlap, lexical shortcut | Frozen-source threshold; new family stress with prior-only control |
| F9 | Cloud interaction | Cloud hỏi chưa đủ/không hữu ích, tăng turns/cost | request-only loss > rescue | Oracle needed-field, one-turn feedback vs no-feedback matched-cost |

**Tách ba estimands trong tất cả bảng:** (i) micro fraction of denied spans exposed, (ii) per-case average fraction, (iii) case-level any direct exposure. W12/W11 từng có nhãn lẫn nhau.

### 5.2. Factorial oracle — đặt đúng nguyên nhân

Trên `peep_tdev` chọn các scenarios mà W12 `W12-vs-oracle` khác nhau, chạy ma trận:

| Detector | Policy labeler | Transformation | Trả lời câu hỏi gì? |
|---|---|---|---|
| Current HYBP | Current PPW | W12 transform | Reference |
| **Gold spans** | Current PPW | Same | Pure detection replacement effect (with possible distribution shift in candidates) |
| Current HYBP | **Gold policy** | Same | Pure policy decision replacement effect |
| Gold spans | Gold policy | Same | Conditional ceiling of detection+labelling |
| New detector | Current PPW | Same | Better recall translates to E2E? |
| Current HYBP | New readout | Same | Improve decision without changing detector? |
| New detector | New readout | Same | Interaction/synergy vs sum of separate improvements |
| Same as above | Same | Fixed deterministic transform | Is rewriting/restore causing extra loss? |

**Quan trọng:** Khi detector thay đổi, số lượng/chiều dài candidate thay đổi, nên direct main effects không luôn additive. Báo interaction `Δjoint − Δdetector-only − Δlabeler-only` **và CI**, không gọi interaction causal khi không match exact input units; xây thêm fixed-candidate comparison.

### 5.3. Mechanistic diagnosis trên representation

Trên cùng 3B backbone, cùng supervised training IDs/labels:

- Hidden `h_i^(ℓ)` tại last candidate token, span-mean, span-max, boundary start/end, attention-weighted pool (nếu triển khai), multiple layers.
- Compare `logit margin` của constrained verbal `SHARE/NOT_SHARE` với linear probe, calibrated logits, MLP; **same-label supervised controls**.
- Test controlled toggles: original profile, no profile, unrelated profile, only one SHARE↔NOT SHARE flip, semantically paraphrased profile, reordered profile, contradictory profile (mark ambiguous), task replacement.
- For shift, freeze source threshold; separate **score shift** (calibration), **ranking loss** (representation), **boundary mismatch** (granularity), **label mismatch** (task definition).
- Check representation-label correlation within each PII type and each user/profile family, not just pooled AUC. Probe can learn type prior or lexical shortcut.
- Only if non-linear / alternative readout still cannot separate hard cases do **local LoRA / representation interventions** become justified.

### 5.4. Evidence for over-masking cost

For SHARE candidates selected for MASK:

1. Counterfactual `keep this allowed span` vs `mask this span`, other spans fixed.
2. Remote model/judge matched seed and independent answer reference; sample a second decode for robustness.
3. Label `utility-critical`, `utility-neutral`, `ambiguous/judge-noisy` as *diagnostic labels*, not new privacy gold.
4. Count change in quality, type, task family, semantic relationships; if keeping SHARE does not help, do not claim over-masking is causal for that case.
5. Cross-check that keeping it doesn't entail another NOT SHARE via aliases/inference; log as secondary risk.

**Deliverable D2:** `w13_failure_taxonomy.md`, `w13_oracle_matrix.csv`, `w13_hidden_layer_diagnosis.md`, `w13_utility_counterfactuals.csv`, casebook ≥20 balanced cases including negative examples.

---

## 6. D3 — Minimal LEGO, decision-focused first (P1)

### 6.1. L0: frozen representation controls

Do not immediately train joint model. Run:

- `L0a`: W12 linear τ95, τ0, and swept source-val threshold (never tuned on test).
- `L0b`: calibrated constrained-output logits; bias correction/isotonic/logistic on logits **with identical labeled data**.
- `L0c`: linear probe multiple-layer/span feature; select via val only.
- `L0d`: MLP probe, matched training data and token compute.
- `L0e`: type-sensitive threshold, only if enough support and no per-type leakage in train/val.
- `L0f`: asymmetric-cost / constrained risk decision on **source**: minimize over-mask loss subject to empirical DENY-miss budget; report frontier, not nominal guaranteed privacy.
- `L0g`: supervised local text classifier/SFT classification head on 3B with same training examples; balanced comparison with probe.

**Stop condition:** If L0 methods recover most of the oracle labeler gap and dominate learned/official baselines at matched privacy, do not add encoder training. If improvement collapses on held-out shifts or source-only type frequencies, reopen representation diagnosis.

### 6.2. Gate for advancing to representation training

Proceed only if at least one of the following is supported on dev:

- High FNR/false MASK concentrated in **profile counterfactuals** even after val calibration;
- AUC/PR-AUC collapse on new task/profile type, not repairable by non-linear/pooled readout;
- A causal test finds missing policy binding or sensitivity to candidate order/position;
- Detector and policy labeler interfere on new candidates with measurable positive joint oracle headroom.

Reject vague conclusions like “model không hiểu privacy” without evidence. If source/target support mismatch, do not attribute solely to model architecture.

### 6.3. Quantified checkpoint

Report `ΔATC`, `Δexposure`, `Δquality`, `Δfalse MASK`, frontier and compute vs W12 and best supervised controls on `peep_tdev`. Include paired CI and failed cases, not just aggregate positive numbers.

**Deliverable D3:** `w13_readout_controls.csv`, `w13_threshold_frontier.csv`, `w13_representation_gate.md` (`GO_TRAIN`/`NO_TRAIN` with tests).

---

## 7. D4 — Two competing minimal prototypes, only if gate passes (P1)

### 7.1. Prototype J — Joint Span Localization + Profile Policy Labeling

**Hypothesis J:** two-stage candidate selector loses task/policy-conditioned information and causes a measurable negative interaction; joint supervision repairs **more than** using the best detector and best labeler separately.

**Architecture levels:**

- `J0`: strong detector + strong standalone classifier, train separately; the essential control.
- `J1`: shared frozen local 3B features, separate trainable span/head classifiers; no backbone updates.
- `J2`: same as J1, fine-tune selected local layers via LoRA only if J1 has headroom and supervision/compute comparable.
- `J3` (optional): structured span–action decoder if token boundaries demonstrably block J2; not preauthorized.

Candidate objective, **not assumed novel**:

\[
\mathcal L_{J}=\lambda_s \mathcal L_{\mathrm{span}}
+\lambda_p \mathcal L_{\mathrm{policy}}
+\lambda_c \mathcal L_{\mathrm{consistency}}.
\]

- `span`: token-level BIO/boundary detection; check subword, overlapping spans, entity/coref mapping.
- `policy`: SHARE/NOT SHARE conditional on `user profile`, not type-only sensitivity.
- `consistency`: optional only if profile flip failures verified; do not add because it sounds novel.

**Ablations:** 1) span-only, 2) policy-only, 3) shared vs separate backbone, 4) gold vs predicted candidates, 5) no policy input, 6) same span under flipped profile, 7) matched tokens/params/labels.

**Necessary diagnosis when J fails:** Did it miss spans due to boundary noise? Overfit policy keywords? Merge unrelated entities? Gradient conflict between heads? Increase recall by masking everything? Does optimal standalone + best detector already beat J? For each, run **one controlled intervention** before deciding stop.

**Success signature:** at fixed direct exposure, ↑utility plus ↓false MASK, no material missed-DENY increase; new behavior attributable to interaction rather than extra labels/compute.

### 7.2. Prototype P — Policy-Conditioned Contrastive Readout / LoRA

**Hypothesis P:** hard cases under profile shift lack a stable relative representation of “this particular user allows this particular span”; learning *counterfactual policy binding* improves decisions with less over-masking.

Only use clean controlled pairs:

- Same `(task, raw prompt, candidate span)` with a single changed policy clause (`SHARE↔NOT SHARE`) and all unrelated clauses unchanged.
- Preserve cases where same PII type has opposite permissions; include paraphrases/reorders without label changes.
- Separate training and evaluation by base query/template, not only by profile variant.

Candidate objective:

\[
\mathcal L_P = \mathcal L_{\mathrm{supervised}}
+\lambda_f \mathcal L_{\mathrm{flip}}
+\lambda_i \mathcal L_{\mathrm{unrelated\ invariance}}
\]

Check that “unrelated spans” truly are unaffected by changed clause. No invariance constraint across dependent entities.

**Matched controls:** conventional LoRA/SFT same examples, oversampled minority/augmented data without contrastive loss, fixed-head MLP, multi-layer pooling, supervised contrastive with no policy counterfactual. Same seed, local model size, training compute.

**Required causal claim if successful:** under held-out profile flip, decision changes in correct direction **and unrelated decisions stay fixed**, with exposure no worse at matched quality. AUC increase alone insufficient.

**Failure analysis if P loses:** inspect flip margin by type, entropy/confidence, negative mining, lexical shortcut, data group imbalance; compare new representation with frozen probe. If normal SFT catches up, claim should narrow to efficient training or no new method.

### 7.3. Branch selection (do NOT blindly combine J+P)

| Observation | Next action |
|---|---|
| J captures most improvement; P adds nothing | Keep J; stop P |
| P captures most improvement without detector update | Keep P + strong standalone detector; stop J |
| Both independent and each has residual headroom | **One** controlled J+P combination + component ablation; compare to same-cost monolith |
| Both fail while oracle headroom remains | Deep diagnosis of annotation/model capacity, or seek different formulation; do not keep adding modules |
| Combined method gains only from more train labels/params | Downgrade novelty to engineering, match resources and rerun |

**Deliverable D4:** 2 concise experimental implementations max, `w13_joint_ablation.csv`, `w13_policy_flip_ablation.csv`, `w13_second_order_failures.md`.

---

## 8. D5 — Second-round failure analysis, shift and constrained over-masking (P1)

### 8.1. Mandatory round 2 on a losing/best method

After each J/P/L0 finalist, select balanced cases of: (i) newly fixed leak, (ii) newly introduced leak, (iii) recovered utility, (iv) newly lost utility, (v) both unchanged. For each group:

1. Reproduce case and raw candidate timeline (local-only trace).
2. Determine earliest failing module, compare gold/prediction.
3. Run *single-component* oracle and control.
4. Assign cause `CONFIRMED`, `PLAUSIBLE`, or `UNKNOWN` with counterexample.
5. Decide: `targeted_fix`, `alternate_method`, `NO_HEADROOM`, `MEASUREMENT_ARTIFACT`.
6. Re-run **same** tests with cost-matched controls after fix; do not rewrite narrative around a few wins.

No unlimited repair loop: at most 2 targeted fixes per branch on development data, then freeze or stop.

### 8.2. Shift diagnosis, NOT shift-guarantee hunting

Measure separately:

- `P1`: paraphrased/reordered policies, negation and exception scopes.
- `P2`: same span type but reversed SHARE/NOT SHARE, multiple users/data subjects.
- `P3`: long prompts, many candidates, distant policy↔span binding.
- `P4`: novel names/locations/rare entities vs known types.
- `P5`: semantic cues/health/religion (CUE2/CUE3): **secondary threat model** beyond direct verbatim exposure.
- `P6`: true domain/task family shift only when independent real source can be assembled.

Compare source-frozen threshold, target-labelled recalibration (diagnostic only), and learned representations. Diagnose loss of AUC vs shift in scores vs boundary/candidate shift. Weighted CRC **not appropriate** when overlap absent; target CRC cannot promise across new family.

### 8.3. Constrained over-masking

Evaluate cost-sensitive decision rule on same scored candidates:

\[
\min_a\;\mathbb{E}[\mathrm{FalseMaskCost}(a)]
\quad\text{s.t.}\quad \mathbb{E}[\mathrm{DeniedDisclosure}(a)]\le\epsilon.
\]

This is a **development optimization**, not a proof of per-user privacy. Report whether cost weights come from valid necessity counterfactuals or only from heuristic; no use of test labels at runtime.

Compare to tuned global threshold, type-threshold, fixed candidate budget, all-mask, keep-all, simple 2-score necessity×sensitivity (MINIM-inspired). If performance improvement is only threshold interpolation, **do not claim new representation learning**.

**Deliverable D5:** `w13_ood_matrix.csv`, `w13_risk_coverage.md`, `w13_falsemask_utility_cases.md`, `w13_failure_v2.md`.

---

## 9. D6 — Cloud feedback branch (P2 optional; NOT mandatory method)

### 9.1. Why optional

W12 natural PEEP request is net **−8,9 pp** and router AUC 0,54. Existing cloud-local work (e.g., P2Skill) uses cloud guidance. Thus **“add feedback loop” alone is not an insight**. Only run if local-first experiments identify concrete utility failures recoverable by *permitted* feedback.

### 9.2. Micro-probe, no raw-secret round trip

On a small prespecified dev cohort with `gold policy fixed`:

- `D0`: one-shot sanitized prompt + remote answer.
- `D1`: remote returns **typed missing-evidence request** using only sanitized prompt; trusted gateway replies with authorized `KEEP/GENERALIZE`, or `DENY/ASK_CONSENT` (no secret values after DENY).
- `D1-ctrl`: extra remote pass / generic rewrite, same token budget, but without typed evidence policy.
- `D-oracle`: remote told **which permitted evidence is task-critical** by offline oracle, never receives hard-deny content; diagnostic upper bound only.

**Metrics:** rescued quality, new exposure across **full transcript**, number of turns, cost, request precision/recall on allowed evidence, hallucinated completion after denial.

**Go condition:** D1 rescues a statistically supported subset vs D0 and same-cost D1-ctrl, without raising hard-deny exposure, AND a deployable router identifies that subset above chance on held-out dev. Otherwise leave for future work.

### 9.3. Offline teacher alternative

If cloud feedback cannot operate safely online, use it only as offline supervision from **public/synthetic data**. Train local policy/necessity estimator, compare with same amount of supervised data produced without cloud teacher, and count teacher cost. Do not say “model trained by cloud is privacy preserving” without checking training inputs.

**Deliverable D6 (if activated):** `w13_cloud_feedback_probe.md` and cost/leakage trajectories; otherwise a one-page **NO-GO** with evidence.

---

## 10. D7 — Freeze, validation and paper-framing decision

### 10.1. Before opening `peep_reserve` (n=385)

Freeze:

- Best **one** main method (`J`, `P`, `L0` or simple baseline) plus one explicit ablation.
- Official/strong baselines for comparisons: W12 PPW, PRF3 (same approximate size), PRF8 (strong external) and **best supervised budget-matched comparator**; add OPF/CAPID-style detector variant if strongest on dev.
- Exact trained checkpoints, detector candidate version, thresholds, helper prompts, all seeds, cloud decode and judge config, metric implementations.
- Primary comparisons **pre-register max 3**: (1) vs W12 at same local backbone, (2) vs strongest 3B supervised method at matched exposure, (3) vs PRF8 matched exposure where overlap exists.
- Qualitative failure taxonomy and target shift tests **predefine** before reserve; no model selection from reserve.

If no method improves trade-off on dev beyond a stronger simple baseline and the expected confidence interval is wide, **do not spend reserve as a ritual**. Record MODIFY/NO-GO and preserve it.

### 10.2. Held-out evaluation

1. Run each frozen method on all reserve cases with same remote/judge.
2. Paired bootstrap 95% CI by query/family; Holm only for registered primary contrasts.
3. Report `quality`, `direct exposure (case/micro/macro)`, `ATC`, false MASK/deny miss, cost and matched-exposure frontier.
4. Report full category breakdown plus at least 10 false positives/negatives without exposing user content in paper figures.
5. New case discoveries from reserve are **exploratory**; do not re-tune method and then cite reserve as untouched final test.
6. If possible, independent policy/profile dataset as separate external validation (own frozen mapping and caution about different label semantics).

### 10.3. GO / MODIFY / PIVOT

**GO (narrow, method candidate)** only when ALL important conditions hold:

- An independently confirmed, causal bottleneck and a targeted solution with ablation.
- A **meaningful** privacy–utility frontier improvement on held-out vs strongest *comparable* baseline (not just weak W12 verbal), with uncertainty reported.
- Hard-deny violation not hidden behind aggregate quality, reproducible gains across candidate/group splits, cost accounted for.
- Prior-work difference stated at algorithm/learning-objective level (or strong empirical/mechanistic contribution), not “we use hidden layers”.

**MODIFY** if gain is real only vs W12 gateway or same-source data, but not vs supervised/official baselines; if model helps only one family with valid evidence, narrow formulation to that family.

**PIVOT/STOP** if best simple matched baseline is near oracle; gains vanish with proper control; labels/utility are too noisy to validate; or privacy improvement comes only by sacrificing utility without frontier gain.

**Possible paper contributions to decide AFTER results:**

- `C-A`: policy-conditioned joint span model produces a new interaction benefit, reducing detector misses and false masking.
- `C-B`: counterfactual policy representation learning converts latent policy knowledge into stable end-to-end disclosure decisions under new profiles.
- `C-C`: principled constrained decision rule exploits reliable risk/necessity signal beyond fixed thresholds and learned rewrites.
- `C-D`: cloud-conditioned refinement **only in demonstrably recoverable task cases**, with privacy budget enforced end-to-end.

Do not claim all four. One main mechanism + supporting diagnosis + independent validation is stronger than a large unmotivated system.

---

## 11. Checkpoint schedule / priority, not a rigid 7-day waterfall

| Checkpoint | Focus | Must finish | Stop/branch condition |
|---|---|---|---|
| **1 — M0** | Repo/version/license/data/metric audit | Frozen manifest, OPF/CAPID/PEEP smoke, ReCoPII availability | Without fidelity, label `UNAVAILABLE/ADAPTER`, not a failed paper |
| **2 — B0** | Fair strong baseline table | Native vs common-target scores, fairness tiers, cost | If strongest baseline near oracle, narrow contribution |
| **3 — F0** | Failure localization + oracle | Factorial oracle, ≥20 paired cases, readout vs encoder diagnosis | Establish which module has recoverable headroom |
| **4 — L0** | Cheap LEGO first | calibrated logits, pooled/MLP probe, better detector, cost-sensitive policy | If simple fixes suffice, don't train heavy |
| **5 — J/P** | At most two targeted prototypes | J and/or P with supervised/compute controls, ablation | Stop branch after two controlled repairs if no headroom conversion |
| **6 — F1/D** | Second failure diagnosis, shift, optional cloud | OOD matrix, negative result explanations; cloud micro-probe only with clear headroom | If no deployable router or worsened privacy, cloud NO-GO |
| **7 — FINAL** | Freeze + confirmation | Reserve/independent test once, paired table, novelty verdict | GO / MODIFY / PIVOT |

**Priority/resource split:** P0 audit/baseline/diagnosis **40%**; P1 readout/joint/representation + shift **50%**; P2 cloud exploratory **≤10%**, **0% if Gate D fails**. Nếu thời gian ngắn, hoàn thành P0+P1 sâu, không rút ngắn diagnosis để kịp thêm cloud.

---

## 12. Suggested configs, directory and reproducibility artifacts

### 12.1. Minimal protocol file (illustrative, freeze values before runs)

```yaml
project: w13_policy_disclosure
status: exploratory_before_freeze
source_reports:
  - reports/week12_report.md
  - reports/week11_report.md
local_backbone: Qwen2.5-3B  # pin exact model/revision from W12 manifest
remote_target: gpt-oss-120b # pin exact serving/decoding config
primary_judge: Gemma-4-31B # keep W12 judge prompt/version
train: peep_fit
validation: peep_val
development: peep_tdev
historical_only: [peep_w11_dev, peep_w11_lock, peep_fresh_w12]
final_holdout: peep_reserve
final_holdout_n: 385
forbidden_uses:
  - reserve_hyperparam_tuning
  - oracle_labels_at_runtime
  - unapproved_sensitive_data_to_remote
primary_metrics: [quality, case_direct_exposure, atc, quality_at_matched_exposure]
secondary_metrics: [span_deny_recall, overmask_share, policy_flip, ood_auc, latency, vram]
main_baselines: [PPX_PPW_HYBP, PP_HYB, PRF3, PRF8, supervised_3b]
method_candidates: [L0_readout, J_joint, P_counterfactual]
cloud_feedback_branch: conditional_only
```

### 12.2. Suggested output paths

```text
plan/week13_plan.md
configs/w13_protocol_v0.yaml
configs/w13_data_manifest.json
configs/w13_baseline_manifest.yaml
reports/week13_report.md
reports/week13_data/
  artifact_audit.csv
  baselines_native.csv
  baselines_common_peep.csv
  detector_pairs.csv
  readout_probe_pairs.csv
  oracle_matrix.csv
  failure_taxonomy.csv
  joint_ablation.csv
  policy_flip_ablation.csv
  ood_matrix.csv
  matched_privacy_frontier.csv
  per_case_transition.csv
  compute_costs.csv
  holdout_final.csv
  cloud_feedback_probe.csv     # only if Gate D permits
figures/
  stagewise_headroom.png
  privacy_utility_frontier.png
  policy_flip_margins.png
  distribution_shift_scores.png
  joint_interaction.png
```

### 12.3. Standard per-case logging

```json
{
  "case_id": "example_id",
  "group_id": "source_query_group",
  "user_policy_hash": "...",
  "task_family": "...",
  "model_revision": "...",
  "method_id": "...",
  "candidate_version": "...",
  "candidate_spans": [{"start": 0, "end": 4, "type": "...", "deny_score": null, "action": "MASK"}],
  "gold_policy_available_to_evaluator_only": true,
  "outbound_redacted_preview": "...",
  "outbound_sha256": "...",
  "quality_pass": null,
  "direct_exposure_case": null,
  "overmask_count": null,
  "latency_ms": null,
  "local_tokens": null,
  "remote_tokens": null,
  "cost_proxy": null,
  "failure_stage": "UNKNOWN",
  "diagnosis_level": "NOT_VERIFIED"
}
```

Keep raw sensitive traces **only on trusted infra**, access-controlled; exported/published records should contain hashes/overlapping offsets or policy-safe examples, not raw personal content.

---

## 13. Required Week 13 report format

`week13_report.md` must have these sections, in order:

1. **Verdict (GO / MODIFY / PIVOT)** — one paragraph and exact condition.
2. **Reproduction & artifact audit** — official vs adapter vs paper-inspired; missing implementation and license limitations.
3. **Main common-target comparison** — full table, same setting, matched privacy frontier, confidence intervals.
4. **Where did W12 fail?** — stagewise errors, oracle headroom, interaction and measurement caveats.
5. **Method candidate(s) and motivation** — only after stagewise evidence; math objective + architecture.
6. **Ablations + strong supervision/cost controls** — what component explains what gain?
7. **Second-order failures** — at least 10 new failures and 10 fixed cases with controlled tests.
8. **Distribution shift, over-mask, and calibration** — no unsupported guarantee.
9. **Cloud feedback decision** — tested/NO-GO and why.
10. **Final holdout / independent evaluation** — if opened, state one-time frozen test and exact cohort; otherwise leave reserve untouched.
11. **Novelty matrix** — compare specifically with PEEP/PROFIT, CAPID, ReCoPII, MINIM, access-control hidden probe, and P2Skill if cloud.
12. **Next direction** — single highest-leverage unresolved failure + headroom + falsifiable hypothesis.

### Final one-paragraph claim template (fill only from measured results)

> **Condition:** [deployment boundary / task/profile family]. **Failure:** [measured stage with paired examples]. **Root cause:** [controlled counterfactual evidence]. **Method:** [minimal actual intervention]. **Outcome:** [Δ quality at matched exposure, CI, cost; external confirmation]. **Limit:** [hard-deny violations, shift, unavailable baselines, judge uncertainty]. **Novelty relative to:** [specific prior work and exact difference].

---

## 14. Gate summary — what should Week 13 actually decide?

- **Gate 0 (measurement):** Are direct exposure and quality scores trustworthy under same protocol, and is the comparison fair by supervision and model capacity?
- **Gate 1 (representation):** Is most false MASK due to threshold/readout or genuinely missing representations?
- **Gate 2 (joint learning):** Can joint detection–policy learning outperform best separate training and strong external baselines **at matched exposure**?
- **Gate 3 (policy shift):** Does policy counterfactual learning improve new-profile consistency without turning into lexical shortcut or “mask everything”?
- **Gate 4 (cloud):** Is a safe extra interaction a *selective* utility rescue, rather than net harmful as in W12?
- **Gate 5 (paper):** Does the surviving method contain one non-trivial mechanism and independent proof of utility–privacy advantage?

**Kết luận định hướng:** Bảo toàn latent readout của Week 12 như một strong starting point, không bị trói vào nó. Phải sẵn sàng kết luận một detector mạnh + decision đơn giản tốt hơn joint LoRA, hoặc joint policy representation thật sự thắng — tùy bằng chứng. **Chỉ thêm step/model/constraint khi nó sửa một failure đã được cô lập và có oracle headroom.**
