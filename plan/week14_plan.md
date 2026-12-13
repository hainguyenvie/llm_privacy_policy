# WEEK 14 RESEARCH PLAN — Mechanism-Guided and Minimalist Privacy Disclosure Learning

> **Project:** Privacy-Preserving LLM Delegation / User-Specific Privacy Policy Enforcement  
> **Ngày lập:** 18/11/2026  
> **Đầu vào gốc:** `week12_report.md`, `week13_plan.md`, `week13_report.md`  
> **Trạng thái đầu vào:** **MODIFY**. Có improvement E2E thực nghiệm mạnh trên PEEP nhưng chưa chứng minh novel mechanism hoặc cross-source generalization.  
> **Mục tiêu tuần:** **(i)** so công bằng với trained rewriter; **(ii)** chẩn đoán sâu *vì sao* LoRA SFT hơn frozen readout; **(iii)** thử joint detection–policy learning thực sự; **(iv)** dựa vào diagnosis để thử targeted representation intervention hoặc structured objective; **(v)** **sau các thử nghiệm chính**, mở một nhánh nhỏ các giải pháp đơn giản, cô đọng, có intuition và có thể tạo improvement đáng kể.  
> **Working titles (chưa chốt):** *Mechanism-Guided Policy-Conditioned Disclosure for Private LLM Delegation* / *Minimal Safe Disclosure under User-Specific Policies* / *Learning Where and What to Reveal Before Cloud Delegation*.  
> **Nguyên tắc:** Evidence → failure → oracle → minimal intervention → strong controls → second-order failure analysis. **Không lấy độ phức tạp hay số công thức làm đóng góp.**

---

## 0. Executive directive: kết quả dẫn dắt architecture, không phải ngược lại

**Research question lớn:**

> *Can a lightweight local model make fine-grained, user-policy-faithful disclosure decisions before sending a request to an untrusted cloud LLM, with high task utility, low privacy exposure, and robustness to changes in policy, surface forms and domains?*

### 0.1. Ba trục cần phân biệt

1. **Empirical advantage:** tại mức direct exposure bằng nhau, chất lượng có thực sự cao hơn các baseline supervision-matched, hay chỉ nhờ mạnh hơn về supervision/compute?
2. **Mechanism:** LoRA đã thay đổi biểu diễn nào, tại tầng/vị trí nào? Thay đổi có *causal* đối với policy decisions không? Có thể khai thác một cách targeted hơn SFT thường không?
3. **Problem formulation:** Bài toán nên là *classifier trên candidates*, *joint span–action inference*, *minimal authorized disclosure* hay *privacy-constrained task support*? Không mặc định phải joint hoặc multi-head.

### 0.2. Những kết quả Week 13 phải dùng đúng, không sửa diễn giải

**PEEP reserve n=385 (đã mở; chỉ historical/post-hoc, không là final holdout mới):**

| Method | Quality ↑ | ATC ↑ | Case-level verbatim NOT SHARE exposure ↓ |
|---|---:|---:|---:|
| SFT 3B @0.95 (LoRA r16 + head, HYBP) | **51.9%** | **42.6%** | **16.4%** |
| Frozen MLP @0.95 | 48.3% | 39.2% | 17.7% |
| W12 frozen probe | 42.1% | 34.5% | 17.9% |
| PEEP official-prompt PRF8 (zero-shot 8B) | 44.7% | 28.6% | 30.6% |
| Oracle policy on HYBP candidates | 59.0% | 53.2% | 9.4% |
| Full gold span + policy oracle | 67.8% | 67.8% | 0% |

**Pre-registered tests Week 13:** SFT vs W12 **+11.2pp quality** at matched W12 exposure; SFT vs frozen MLP **+4.5pp** on reported matched-exposure grid (CI [0.2, 8.6], close to zero; frontier construction requires audit); SFT vs PRF8 zero-shot **+17.0pp quality** at matched PRF8 exposure. **Not a win against official trained PROFIT.**

**Known failure evidence:**

- On tdev, oracle removing false masking from W12 adds **+21.9pp ATC** vs fixing missed-deny candidate labels **+2.5pp**. Over-masking was W12's principal bottleneck *on tdev*.
- On reserve, SFT→oracle labeller on same HYBP candidates **+10.6pp ATC**; that oracle→full oracle **+14.6pp**. The latter mixes span coverage, boundaries, granularity and gold-policy handling, **not pure detector recall**.
- On val at recall target 0.95, over-masking: W12 47.7% → frozen MLP 32.0% → SFT 19.1%; **a target on val is not a deployment recall guarantee**.
- Profile flips: SFT changes decision appropriately far more often than W12; but unrelated-span invariance gets worse and the injected global `share everything` override is largely ignored (no ground-truth for that perturbation).
- SFT's distinct error includes D1 false-allow on candidates it sees; oracle HYBP still exposes forbidden values via D0/boundaries.
- W13 J1 frozen joint token tagger is over-conservative; **J2 (joint LoRA) NOT tested**. SFT Week 13 **is not a joint detector–labeller**.
- W13 P pairwise hinge/invariance is **worse than BCE control**. Do not relaunch unchanged.
- W13 cloud request/refinement branch remains NO-GO; synthetic CUE transfer ≠ natural OOD evidence.

### 0.3. Two report QA flags, must audit before using statistical claims

- Reported R2 matched-exposure interpolation involves e=0.30, while the **displayed** reserve MLP operating points only reach 0.234 case exposure; verify additional stored MLP thresholds and actual common support. **Never extrapolate and call it interpolation.** If unsupported, rerun R2 only within verified overlap and mark as corrected/post-hoc.
- Second-order case-state table presents counts 32+9+8+6+59+50=164 for n=160. Verify overlapping categories vs partition; repair the denominator and document mutually exclusive group definitions before causal interpretation.

These audits are protocol repairs, not permission to re-optimize models on reserve.

### 0.4. Hard privacy boundary

```text
TRUSTED LOCAL: raw request x + task q + profile p + private annotation/evaluation
              ↓ detector / joint encoder / policy decision / safe transform
CLOUD-BOUND: sanitized authorized request z ONLY
              ↓ remote model response
LOCAL RETURN: optional restoration using local mapping (never upload that mapping)
```

- User `NOT SHARE` is a **hard policy constraint**, not something task relevance can override. Only a user-authorized abstraction may go to cloud; otherwise mask/withhold/ask user locally.
- **No raw private examples, embeddings revealing raw values, hidden-state traces with private content or forbidden values in cloud calls/training.** Synthetic/public/policy-authorized data for external teachers only.
- Exact-string leak remains the primary backward-compatible metric; partial, paraphrase/semantic and inferential leak **must be separately measured or marked NOT MEASURED**. No privacy guarantee under shift.

---

## 1. Literature-to-experiment map: only papers informing a runnable hypothesis

| Research area | Closely relevant work, verified public URL | Transferable component | Question it does **not** answer for us |
|---|---|---|---|
| Personalized privacy delegation | [PEEP / PROFIT, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1990/) | Profile-conditioned local rewriting, trained rewriter | Does a matched-supervision rewriter beat our span-level local gate on our protocol? |
| Delegation + task need | [Need to Know, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.300/) | Task-necessity-aware sanitization | How to respect independently changing user-defined **authorization** while preserving necessary context? |
| Local PII detector and relevance | [CAPID, EACL SRW 2026](https://aclanthology.org/2026.eacl-srw.23/) | Detect spans and query relevance | Relevance is not policy authorization; on PEEP CAPREL exposes many NOT SHARE values. |
| Contextual MASK/KEEP | [ReCoPII, arXiv 2026](https://arxiv.org/abs/2610.35925) | Contextual masking + joint training | Does relation-based masking transfer to free-form per-user policies and a local/cloud privacy boundary? Artifact not verified public in W13. |
| Privacy minimization | [MINIM, ICML 2026](https://proceedings.mlr.press/v306/yu26bq.html) | Sensitivity and task-necessity scores | A two-score formula is not itself new; need an identifiable, policy-specific failure and strong control. |
| Representation adaptation | [ReFT/LoReFT, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/75008a0fba53bf13b0bb3b7bff986e0e-Abstract-Conference.html); [LoFiT, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/122ea6470232ee5e79a2649243348005-Abstract-Conference.html) | Intervene in low-rank residual subspace or localized attention heads | Which policy variables are causally localized and does targeted intervention beat ordinary LoRA? |
| Causal methodology | [DAS, CLeaR 2024](https://proceedings.mlr.press/v236/geiger24a.html); [Activation Patching Best Practices, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html) | Interchange intervention, causal controls | Is a detected feature the *cause* of an authorization decision or merely linearly decodable? |
| Permission control | [REPAIR/P3Bench, Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1540/) | Attention-head intervention and personalized policy evaluation | Controlling answer/refusal is not equivalent to selecting *which spans leave local*. |
| Joint structured spans | [Structured Span Prediction, UM-IoS 2022](https://aclanthology.org/2022.umios-1.1/) | Global nonoverlap decoding for span-level decisions | How to assign user-policy-specific disclosure actions and resolve masking vs contextual utility? |
| Multitask optimization | [PCGrad, NeurIPS 2020](https://papers.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html) | Detect/resolve conflicting gradients | Would joint detection–policy training fail by negative transfer? |
| Additional evaluation/framing audit | [PrivacyAlign](https://privacyalign.github.io/); [SYMMETRA, Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.935/); [DiSan, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1052/); [Adaptive Text Anonymization, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.401/) | External scenarios, semantic sanitization, alternative privacy/utility framings | Must inspect tasks, data, artifact and label compatibility before running; do **not** invent matching SHARE/NOT SHARE labels. |

**Literature policy:** Do not dismiss a related paper because it has similar words; actually adapt/run it when feasible and pinpoint its **measured** weaknesses in this setting. Equally, do not claim a novelty for `LoRA + BCE`, `linear probe`, `joint detection`, `ReFT`, `PCGrad` or `threshold search` alone. A potentially valid contribution must come from a specific problem formulation or coupling that solves a demonstrated failure under fair controls.

---

## 2. Data protocol / evaluation / leakage audit (M0 — freeze first)

### 2.1. Dataset roles

- **Train:** `peep_fit` dedup 2,668 prompts (candidate labels checked; train only), plus perturbations derived **only from training samples**.
- **Validation:** `peep_val` n=322 for hyperparameters, thresholds, checkpoint selection, and deciding exploratory branches. Avoid treating in-sample threshold fit as external proof.
- **Development/diagnosis:** `peep_tdev` n=160, previously seen in W12 and W13, **exploratory only**. W11 lock / W12 fresh 239 / W13 reserve 385 are **historical analysis**. Can inspect to debug, but never call them unseen tests or pick the final method based on them.
- **New clean holdout:** establish before any W14 training. Prefer an *independent source* with user-policy-level and span-level annotations, held fully locked. If unavailable, commission/curate a small independent **naturalistic** set with verified policies and boundary offsets; separate source/template/profile groups, creators and annotators. Mark synthetic policy conversions separately; no claim of natural OOD transfer from converted templates.
- **Optional external diagnostics:** P3Bench for request-level policy obedience (not gold spans), PrivacyAlign for leak/omit/preferences, DelegateCI for task necessity. Adaptation must preserve the annotation semantics and be clearly flagged `AUXILIARY`, not silently scored as PEEP span gold.

### 2.2. Gold label semantics must be checked first

A candidate not overlapping an annotated forbidden span is **not automatically guaranteed to be an affirmative user-authorized SHARE label**. Document the PEEP annotation protocol and enumerate:

- `DENY_VERIFIED`: span/value explicitly forbidden by policy and gold mapping.
- `ALLOW_VERIFIED`: span/value explicitly covered by a positive authorization or verifiable entailment.
- `UNSPECIFIED`: policy ambiguous or unannotated. Do not force into negative/positive labels for new joint objectives; compare with W13's original derived negatives in ablation.
- `HARD_DENY`: overrides utility relevance; if necessary, local consent/abstention instead of outbound disclosure.
- `SPAN_BOUNDARY`: exact character offsets vs fuzzy overlaps vs aliasing; distinguish detection from reconstruction and postprocessing.

Generate `w14_label_audit.md` and label coverage statistics before training anything joint. Any new human labels must not depend on observing candidate method predictions.

### 2.3. Core metrics and uncertainty

Primary: `Quality @ matched case-level direct exposure`, `Exposure @ matched quality`, `ATC`, separately `hard-deny recall/FNR`, `SHARE false-mask`, `D0 (no candidate)`, `D1 (candidate but false allow)`, partial/semantic leak if valid labels.

Secondary: span P/R/F1 by exact, any-overlap and ≥50% character; profile-flip directional consistency + non-target invariance; AUROC/AUPRC; selectivity/abstention coverage; latency **full gateway** (Presidio+GLiNER+SLM3+3B classifier+transform+cloud); GPU-hours, VRAM, tokens and trainable parameters; quality judge repeatability.

Statistical rules:

1. Use **paired case-level bootstrap**, stratified/group-aware if correlated profiles; resample the whole case with all candidate spans. Report 95% CI; pre-register the primary family and apply Holm when doing multiple confirmatory tests.
2. Matched-exposure frontier must use **observed overlapping range** in each bootstrap; no extrapolation from MLP 23.4% to 30% unless additional stored operating points are documented. If support absent, mark `NOT ESTIMABLE`.
3. The prior W13 judge/remote showed ~4pp ATC variability on duplicate decode; for shortlist close wins, run controlled repeat seeds on the same subset (label as sensitivity, not invented independence).
4. Any `threshold recall ≥ 0.95` is **validation target, not mathematical guarantee under OOD**; do not claim CRC/conformal E2E risk guarantee.
5. Freeze one new holdout and one external-source evaluation **before** W14 candidate results; no adaptive re-use after opening.

### 2.4. Protocol artifacts

Pre-create `configs/w14_protocol_v0.yaml`, `configs/w14_data_manifest.json`, `configs/w14_metric_spec.yaml`, `reports/week14_data/case_taxonomy.csv` and `reports/week14_data/run_registry.csv`. Every row must store `source_model`, `data_split`, `supervision`, `backbone`, `trainable_params`, `detector`, `readout`, `transform`, `cloud_calls`, `eval_mode`, and `prior_art_category`.

---

## 3. Workstream A — Supervision-matched rewriter and minimal baselines (P0, must run)

**Question:** Does a gate that decides disclosure per span fundamentally outperform a supervised rewriter, or was W13's advantage mainly due to access to gold labels and different compute?

**A0: audit PROFIT reproduction.** W13 PRFR3c retained just 201 training items after filtering; cannot infer true PROFIT failure. Note missing official trained checkpoint/corpus separately from runnable prompt. Reimplement target construction cleanly rather than recycling a broken 201-sample training set.

**A1: train direct supervised rewriter.** Same Qwen2.5-3B, same `peep_fit`, same profiles and policies, same gold forbidden spans. Construct safe target prompt by deterministic gold-mask/placeholder transformation; train a generative LoRA rewriter to produce that sanitized prompt. Add a *copy-based* baseline that simply masks oracle spans (diagnostic, not deployable). **Do not give the learned rewriter extra gold metadata at inference.**

**A2: equalized controls.** Compare:

| ID | Model | Training, supervision | Inference |
|---|---|---|---|
| A-SFT | W13 SFT 3B span gate | Gold-derived candidate-level BCE; LoRA+head | HYBP → decision → sanitizer |
| A-RWR | Direct rewriter 3B | Same examples and policy, gold sanitized target sequence | Raw prompt/profile → generated safe prompt |
| A-PROFIT | PROFIT-inspired train, corrected filtering | Official recipe when recoverable, otherwise `INDEPENDENT_REIMPL` | Generative rewriting |
| A-REDACT | Deterministic mask + known spans | No train | Gold spans is oracle; detector spans deployable |
| A-FROZEN | W13 frozen MLP gate | Same supervised candidate labels | Same HYBP candidates |
| A-ZS | Official prompt PRFq3/PRF8 | No train | Historical external reference |

Match **training examples and label access**, provide SFT updates/tokens and GPU-hours. Because generation and classification differ, also show deployment wall time, forward/decoded tokens and **whole-pipeline** rather than claiming perfectly equal compute.

**Failure analysis:**
- If RWR wins: identify whether gate loses because detector D0, boundary errors, inability to rewrite, or overfragmentation; try a simple hybrid *only if* a specific failure supports it.
- If gate wins: inspect rewriter errors (`verbatim forbidden retained`, `paraphrase leaks`, `answer-bearing content removed`, `malformed transformation`, `copy-original`), paired oracle substitutions and false-mask/deny trade-off.
- If close: repeat judge/decodes, report equivalence bounds; **do not claim a win at Δ smaller than noise without evidence**.

**Deliverable:** matched-supervision quality–exposure curves, failure taxonomy and a clear `GATE_WINS / REWRITER_WINS / EQUIVALENT / INCONCLUSIVE` statement.

---

## 4. Workstream B — Mechanistic diagnosis of LoRA: what was learned, where, and why? (P0)

**Do not ask only** “which layer has the highest probe AUC?”. Ask whether LoRA (i) improves policy-sensitive representation, (ii) mainly increases margins / changes calibration, (iii) enables a shortcut on PEEP templates, or (iv) relocates evidence to a few modules.

### B1. Matched-capacity layer/feature controls

For paired samples `x, p_ALLOW, p_DENY` with the same user request, candidate spans and all unrelated policy clauses fixed:

- Capture hidden states at every layer for frozen Qwen 3B and W13 LoRA SFT.
- Use *same probe capacity, same supervision, same train/val split and same candidate aggregation* to measure AUROC, AUPRC, margin distributions and calibration.
- Compare raw layer features, pooled span features, last-token features, standardized and length-normalized feature baselines. Equalized parameter controls for MLP vs linear where possible; do not call MLP > linear a mechanism discovery.
- Quantify ∆ representation (`CKA`, normalized cosine and class-conditional margin) but treat representational similarity as descriptive, not causal.
- Break down by type, policy complexity, prompt length, rare/seen surface forms, multi-entity and profile-flip pairs. Include **no-profile, wrong-profile and clause-permutation** controls.

### B2. Locate causal policy-sensitive components

For profile pair with one flipped clause, fixed token alignment and span offsets:

\[
\Delta_{\ell,i} = s_i(\operatorname{Patch}_{\ell}(p_B \leftarrow p_A)) - s_i(x,p_B).
\]

Patch residual/attention outputs for candidate token positions at candidate layers, plus controls:
- opposite direction; random layers/heads; unrelated spans; same-profile shuffle;
- patch locations with equal token positions; length-matched policy paraphrases (avoid token alignment confound);
- compare frozen vs LoRA at identical causal sites;
- score change **and** discrete action/utility change; sanity-check for off-manifold artifacts and choice of corruption/metric (ICLR 2024 patching best practices).

**Minimum mechanistic threshold:** stable causal effect across held-out profile flips, localization beyond random controls, and an identifiable predictive failure mode. An isolated attention heatmap or activation patch score is not sufficient.

### B3. An actionable, falsifiable diagnosis table

| Observation | Explanation to test | Next action |
|---|---|---|
| Frozen features already separate, SFT mainly shifts logit margin | Decision calibration / head geometry | Try compact corrected decision (late simple branch) |
| Only a few layers/heads causally drive profile flip | Localized policy representation | Targeted LoReFT/LoFiT-like intervention |
| LoRA effect diffuse across many modules | General capacity / supervised task adaptation | Prefer standard LoRA / better loss, avoid fake mechanistic claim |
| Profile-sensitive but inconsistent on unseen policy clauses | Template/lexical shortcut | Add verified independent policies, structure-aware supervision |
| Sensitivity rises but false-allow remains | Privacy decision vs authorization rule mismatch | Structured constraints / selective abstention |

**Deliverable:** `w14_lora_mechanism.md`, layer/head causal maps with negative controls, and a go/no-go for localized representation adaptation.

---

## 5. Workstream C — Actually joint detection + policy labeling (P1, after A/B minimal diagnostics)

**Important:** Week 13 SFT ≠ joint. J1 was a **frozen** token-level joint attempt, not a test of joint LoRA. Do not transfer J1's failure to J2 without checking whether the failure is due to frozen representations, label construction, or objective imbalance.

### C0/C1/C2 matched architecture ladder

```text
C0  Separate: HYBP detector → W13 SFT policy classifier → sanitizer
C1  Shared encoder: joint LoRA Qwen3B → span head + policy head → sanitizer
C2  Structured joint: policy-conditioned Qwen3B → score(start,end,action)
                      → globally valid span/action decoding → sanitizer
C3  Hybrid: C2 proposes uncertain spans; explicit HYBP hard-deny safeguard
           or safe profile-anchored fallback (only if an identified error needs it)
```

Action set `a ∈ {KEEP, ABSTRACT, MASK}` with authorization semantics; **ABSTRACT never permitted for a forbidden item unless user policy explicitly allows the abstraction**. For initial ablation use `{KEEP, MASK}` for direct comparison.

Possible structured span-action score:

\[
S_\theta(i,j,a\mid x,p,q) = g_\phi(h_i,h_j,\operatorname{Pool}(h_{i:j}),h_p,h_q,a),
\]
\[
\hat{Z}=\arg\max_{Z\in\mathcal Z}\sum_{(i,j,a)\in Z}S_\theta(i,j,a),
\]

where `𝒵` enforces non-overlap/compatible overlap, token boundaries, and masking precedence. Structured span decoding is prior art; the testable new ingredient is **policy-conditioned span–action coupling** rather than simply combining heads.

### C1/C2 objective ladder and gradient conflict

- **L0:** joint span localization loss + policy BCE on verified candidates. Baseline supervised recipe.
- **L1:** add span–action consistency (matched span emitted must have a compatible disclosure action; score only well-defined labels).
- **L2:** add **minimal disclosure distortion** on verified SHARE spans, under a separate forbidden-disclosure cost; use no pseudo-labels for `UNSPECIFIED`.
- **L3 (optional):** group-level preservation if evidence shows *combined masking* rather than isolated crucial spans drives utility. Use verified task groups, not arbitrary proximity.
- **Gradient interference:** measure cosine similarity of detection and policy losses. If substantial negative transfer, try PCGrad or gradient balancing as a **baseline/tool**, not a novelty claim.

Suggested diagnostic objective (not assumed optimal):

\[
\mathcal{L}=\mathcal{L}_{\mathrm{span}}
+\lambda_p\mathcal{L}_{\mathrm{policy}}
+\lambda_u\mathbb E\left[\sum_{i:y_i=\mathrm{ALLOW}}c_i P_\theta(\mathrm{MASK}\mid i)\right].
\]

Do not optimize one combined scalar and then claim guaranteed privacy: hard-deny permissions need explicit validation and a policy-safe fallback. Compare to equally weighted BCE, class-weighted BCE and plain LoRA SFT.

### Factorial oracle/ablation that decides joint synergy

1. Candidate fixed HYBP + policy head trained separately.
2. Same HYBP + policy head trained with shared joint encoder.
3. Learned joint detector + oracle policy per predicted candidate (diagnostic).
4. Gold spans + learned policy (diagnostic).
5. Learned joint detector + learned policy.
6. Global structured decoder vs independent per-span argmax on **same learned scores**.
7. Perturb uncertain boundaries, multi-entity, unseen profile policy; compare with independent models.

**Fail-diagnose-repair:** if J2 weak, isolate (a) missing gold candidates, (b) false boundary, (c) class semantics, (d) negative-transfer, (e) impossible gold supervision, (f) thresholds. Allow ≤2 targeted repairs with explicit controls. No unbounded hyperparameter fishing.

**Go forward only when:** joint model moves the **matched-exposure frontier** beyond W13 SFT and A-RWR, or substantially reduces missing-deny at no utility penalty, with correctly specified labels and reproducible result.

---

## 6. Workstream D — Targeted representation adaptation (P1/P2; conditional, not mandatory)

Trigger: B2 provides robust localized policy signals or identifies a specific representation failure not solved by well-trained C/A baselines.

Compare:

- **D0:** full W13 LoRA + linear head.
- **D1:** LoRA on only causally relevant layers/modules, matched parameter count controls + random layer LoRA.
- **D2:** plain LoReFT or LoFiT (faithful implementation; frozen backbone, learned low-rank intervention / localized head offsets).
- **D3:** policy-conditioned low-rank intervention, only if standard D2 cannot control relevant user-policy flips.

One candidate hypothesis (do not call new until validated):

\[
h'_{\ell,i}=h_{\ell,i} + U_\ell\, g_\phi(U_\ell^\top h_{\ell,i},\,h_p,\,h_q), \qquad \operatorname{rank}(U_\ell)=r\ll d.
\]

If evidence warrants, regularize off-target policy stability:

\[
\mathcal L_{\mathrm{locality}}=\mathbb E_{j\notin A(p\to p')}
\big\|s_j(x,p)-s_j(x,p')\big\|_1,
\]

where `A(p→p')` is the independently annotated set of spans affected by the changed policy. Avoid reusing W13's failed hinge/invariance loss without a changed, falsifiable mechanism.

Controls: LoRA same trainable parameter budget, random module selection, learned subspace with no profile conditioning, same input order and supervision, control tasks, correct/incorrect profile. Measure profile-flip error, off-target stability, matched-exposure frontier, OOD profile robustness, latency and added complexity.

**Stop when** targeted intervention only ties standard LoRA and has no interpretability/efficiency gain. No mandatory „theory“ if simple SFT explains the data better.

---

## 7. LATE-STAGE WORKSTREAM E — Minimalist high-intuition solutions and alternate framings

**Explicit scheduling rule:** run this branch **after** A/B's primary diagnostic results and the first C/D feasibility reads, or when one diagnosis shows a simple fix is likely enough. It must not be swallowed by mechanistic experiments. Allocate a deliberate small set of quick controlled tests, not a giant new training project.

Core insight from W13: the system's job is **not to detect every possible private string and mask it**, but to **minimally edit a request so that no unauthorized information leaves local, while retaining enough permitted context to help cloud complete the task**. This creates room for powerful simple methods that do not look like conventional joint NER.

### E1. Conservative-deny + high-confidence allow rescue (small decision correction)

**Intuition:** W12/W13 calibration targeting high recall creates excessive masking on many permitted spans; SFT may still contain reliable *allow evidence* on specific subsets. Restore **only verified policy-allowed candidates** with strong local evidence; never override an explicit NOT SHARE rule.

Prototype: for each detected span, apply a strict policy authorization check `A_i(p) ∈ {DENY, ALLOW, UNKNOWN}` and a learned score `r_i`; then

```text
if DENY                 -> MASK
elif ALLOW & high-confidence -> KEEP (or authorized ABSTRACT)
else                    -> conservative baseline / LOCAL REVIEW
```

Compare against plain SFT threshold tuning, two-threshold abstention, class-weighted training, and policy rule postprocessing. Key failure: many PEEP spans have no independently verified ALLOW; then E1 cannot rescue them and must report coverage, not infer authorization. Evaluate exposure–quality frontier *within comparable coverage*.

### E2. Boundary repair and conflict-aware merging (no new large model)

**Intuition:** gold/oracle gap may stem from awkward span boundaries, overlaps and multiple candidates rather than semantic capacity. Try normalized offsets, overlap resolution, safe longest-match for forbidden aliases, and minimal non-overlapping cover **without masking neighboring permitted words**.

Use deterministic weighted interval scheduling / span-global decoding with policy priority; compare exact same model logits before and after postprocessing. Check incomplete masking (partial forbidden value), false-mask character count and semantic context retention. No invented authorization: aliases and word boundaries validated locally.

### E3. Profile-first localization rather than detector-first (cheap reordering / anchoring)

**Intuition:** if user explicitly writes “do not share my workplace,” the local gateway can first extract that forbidden attribute and search its expressions, instead of asking an overly general detector to nominate everything. This could fix D0 with fewer nuisance candidates.

Run profile clause parsing (regex/simple parser vs tiny model), then grounded string/alias search; HYBP is already a strong anchor baseline, so the improvement must be measured *beyond* HYBP on boundary, paraphrase and indirect descriptions. Hard-negative analysis: common words mistaken as identities/attributes.

### E4. Minimal-change prompt edit / copy-preserving sanitizer

**Intuition:** a rewriter might remove useful context; a masking gate might remove too much. Reframe transformation as **minimum authorized edit**:

\[
\min_{z\in\mathcal Z_{\mathrm{authorized}}(x,p)}
\;d(x,z) + \lambda\,\widehat{\Delta U}(x,z,q),
\]

where `d` is edit distance/number of masked permitted tokens and `\widehat{\Delta U}` is an optional local estimate of task damage. **Membership in authorized set is a predicted operational constraint, not a formal privacy guarantee**. Begin with deterministic `d` only; add task-damage estimator only if diagnostic supports it. Compare with copy-plus-mask, SFT, supervised rewriter, and structured decoder. This is an alternative *framing*, not a theorem or an already validated innovation.

### E5. Cumulative context rescue / group-aware masking (compact hypothesis)

**Intuition:** W13 found single permitted-span restoration mostly neutral, while restoring many permitted spans together yields large quality gain. Try a tiny group-level penalty or postprocessor that avoids simultaneously suppressing multiple independently allowed task-supporting facts.

Counterfactual group tests first (restore sets of 2/3/5, ablate near vs semantic grouping). If no synergy beyond additive mask count, stop. Compare simple total-allowed-token budget with group-aware score; no need for complicated graph model without evidence.

### E6. Selective second-pass on locally uncertain cases only (practical fallback)

**Intuition:** one pass for easy cases; a second local policy check only for uncertain/contradictory candidates may outperform expensive joint training on a subset. Never send raw data to cloud for this decision.

Route using calibrated local disagreement between SFT and rule/profile anchor or ambiguous margin, then apply a small local verifier. Compare to random routing and local verifier on all cases; measure error reduction per additional compute, privacy and full-system latency. W12 request-to-cloud routing failed; **this is entirely local** and must not be misrepresented as revisiting remote request routing.

### E7. Safe abstraction as a distinct action, if user authorization permits

**Intuition:** full MASK can destroy task context. A permitted generalized description (e.g., profession category without workplace) may preserve utility without disclosing an identity. This is only authorized when the user policy explicitly permits that level of abstraction; it is not an excuse to release semantic/inferential secrets.

First run on a **small policy-verified** group annotated for permissible abstraction; compare KEEP/MASK versus KEEP/ABSTRACT/MASK and attack-based semantic leakage. If authorization ambiguity or inferential risk cannot be measured, do not deploy/claim.

### E8. Decision rule from task-critical policy groups (optional small new framing)

Model **authorization** and **task support** as two different concepts. Keep policy veto hard; among authorized items, prioritize preserving groups that support task completion. Compare binary gate vs simple constrained group selector, then compare against MINIM-inspired dual-score methods. A trivial product of sensitivity × necessity is already prior work; the possibility of a contribution is in *per-user policy veto + group-level task support under local/cloud delegation*, if demonstrated with fair ablations.

**Late-stage screening table (every idea needs one page):**

| Candidate | Specific motivating failure | Expected strongest competing baseline | Cheapest falsification | Verdict |
|---|---|---|---|---|
| E1 allow rescue | Over-masking despite policy sensitivity | Calibrated SFT / type-wise threshold | Val risk–coverage + hard-deny audit | GO / STOP |
| E2 boundary repair | Partial masks / overlaps, oracle span gap | HYBP+SFT postprocessing | Same logits, span offsets, no retrain | GO / STOP |
| E3 profile-first | D0 contextual/alias miss | HYBP / CAPID augment | Candidate coverage + nuisance FPs | GO / STOP |
| E4 minimal edit | Quality loss from removing useful context | Copy-mask / trained rewriter | Edit-cost + quality/exposure paired | GO / STOP |
| E5 group rescue | Cumulative masking effects | Global false-mask penalty | Group restoration counterfactual | GO / STOP |
| E6 local fallback | Hard cases / D1 uncertain false allow | Full second pass / random route | Coverage–risk–cost | GO / STOP |
| E7 authorized abstraction | Mask hurts utility | Binary gate, safe baseline | Policy-labelled pilot + semantic attack | GO / STOP |
| E8 policy veto + task support | Necessity conflicts with authorization | MINIM-inspired / constrained selector | Gold-policy contrast experiment | GO / STOP |

**How to pick a concept:** short, falsifiable intuition; minimal additional supervision; benefit under **matched exposure**; robust to unseen policy wording; no extra privacy violation. If an E-series idea works best, **allow it to replace** the more elaborate C/D method; do not insist on a mechanistic framework for aesthetics.

---

## 8. Focused residual failure and shift analysis (P0/P1 across all branches)

### 8.1. Exact case-level taxonomy (diagnose in trusted local)

`D0` no candidate; `DB` wrong boundary/alias; `D1` candidate correctly proposed but policy false allow; `FP` false mask of authorized item; `UX` poor utility despite preserving all authorized content; `PCTX` missing/misread user profile; `PSHIFT` unseen/policy paraphrase; `SEMLEAK` forbidden attribute inference or paraphrase not detected by verbatim metric; `JNOISE` remote/judge instability; `UNKNOWN` after controls.

For each method: break down case overlap and transitions (repaired vs newly failed), separating privacy failure from quality failure, with mutually exclusive *earliest root cause* if used as a partition; otherwise mark multiple labels explicitly. Show 10–20 anonymized examples per important type and list counterfactual ablations.

### 8.2. Residual privacy oracle ladder (do not abuse reserve)

On development data only, compare:

1. Finalist SFT as-is.
2. Force-mask **all gold-deny candidates** while keeping detector fixed (D1 oracle).
3. Gold spans + learned SFT policy (span oracle; report labeling semantics).
4. Gold spans + gold policy (full oracle).
5. Boundary-only correction on same predicted candidate set.
6. Permitted-share restoration oracle, and small group-restoration oracle.

Report ΔExposure, ΔQuality and ΔATC for each with paired CI. Study why SFT → oracle HYBP gap remains, and the separate full-oracle gap. Never call both simply “detector headroom”.

### 8.3. Distribution shift: no unsupported guarantee

- Structured policy paraphrase/negation/precedence, profile flip, no-profile, conflicting clauses; annotate authorization and rule priority rather than invent labels for `share everything` injection.
- Rare entity names and unseen domains/types; cross-user profile swaps; prompted long contexts; multi-valued spans/aliases.
- Synthetic CUE2/CUE3 remains stress diagnostics (already explored); natural implicit cues require separately labelled and realistically authored examples.
- Measure **calibration failure** vs **ranking/separability failure** vs **coverage/boundary failure**. If support overlap is absent, calibration-only CRC cannot give non-vacuous target guarantees (W12 finding).

**No adaptive model selection on previously opened W13 reserve.**

---

## 9. Experimental schedule as decision gates (not calendar-driven GPU spend)

| Gate | Priority | Task | Go condition / fallback |
|---|---|---|---|
| G0 | P0 | Fix R2/second-order QA, label semantics, protocol + new locks | No statistical or annotation ambiguities remain |
| G1 | P0 | A: rewriter supervision parity & end-to-end comparison | Establish trained rewriter strongest baseline; no free win against zero-shot only |
| G2 | P0 | B: LoRA representation readout + causal patching | Diagnose margin vs representation vs shortcut; document causal controls |
| G3 | P1 | C: actual joint LoRA J2 + structured decoding ladder | Only keep if frontier or D0 improves against A-SFT/A-RWR |
| G4 | P1/P2 | D: targeted ReFT/LoFiT conditional | Only if localized causal evidence supports it |
| **G5** | **P1** | **E: deliberately test compact, high-intuition alternatives E1–E8** | Try strongest 3–4 selected by measured failures; a simple method can win outright |
| G6 | P0 | Freeze 1–2 finalists and evaluate on **new** holdout / independent source | No tuning after lock; paired CI + full cost/privacy + limitation report |

**Compute discipline:** Start with local-only diagnostics and offline counterfactuals, then small tdev remote pilots; spend full remote/judge budget only after the method and decision thresholds are frozen. Separate evaluation repeats from model-selection runs. Prefer strong simple controls over a large sweep of architectures. Use a reproducible run registry and deterministic seeds.

### Minimum experiment matrix

| Dimension | Baseline | Candidate | What is isolated |
|---|---|---|---|
| Supervision | A-RWR with gold safe targets | A-SFT with same gold policy | Generation vs span decision |
| Feature adaptation | Frozen MLP/linear readout | LoRA + same head | Encoder adaptation vs readout capacity |
| Mechanism | Random/head/layer patch | Causally selected patch / intervention | True localization vs arbitrary offset |
| Coupling | C0 separate | C1 shared / C2 structured | Joint learning, with same labelled data |
| Utility loss | BCE / class-weighted BCE | Structured/minimal/group cost | Real gain vs masking fewer tokens by accident |
| Postprocess | SFT default | E1/E2/E4 | Simple fix vs large model |
| Generalization | PEEP val/tdev exploratory | W14 new locked benchmark | Within-source tuning vs transfer |

---

## 10. Success criteria, failure-analysis rules, and decision outcomes

### 10.1. What is an interesting result?

**Strong GO candidate** should satisfy all relevant claims:

- Beats the **strongest** W13 SFT / newly trained rewriter comparison on an overlapping exposure frontier, not only a weaker zero-shot 8B baseline. A pre-specified target of about **≥5pp quality at matched exposure** can guide prioritization; smaller effects may still matter if robust and resource-efficient, but must not be overclaimed.
- Does not sacrifice hard-deny handling (case-level leak, D1, D0); if a trade-off, explicitly plot entire frontier and abstention/coverage.
- Identifiable mechanism or well-motivated new disclosure formulation, not just `LoRA+loss label`.
- Confirms on at least one **new locked** evaluation not seen in W12/W13; cross-source generalization must be claimed only if the evaluation actually changes data origin/profile/source.
- Transparent training supervision, compute/latency for **whole gateway**, and no leaked private content to cloud.

**MODIFY** if it improves in PEEP dev but trained rewriter ties, external fails or gains disappear under matched exposure. **PIVOT** if all methods tie when supervised or the task requires stronger privacy semantics/labels than PEEP supplies.

### 10.2. Mandatory second-order diagnosis for every branch (positive or negative)

Report `observation → most likely mechanism → falsification → minimal fix → result → residual failure → next decision`. Allow at most **two targeted repairs per branch** before freezing or parking. An early failure can still support a novel method when it identifies a *specific, reproducible, and tractable* gap; don't convert any difference of context into a novelty claim without evidence.

If a simple E-branch produces a clean win, reorganize the paper around **minimal safe disclosure** or **policy-constrained context preservation** rather than calling it a minor appendix to mechanistic work.

### 10.3. No false certainty about theory

A constrained optimization expression formalizes assumptions; it is not a proven privacy guarantee. If a formal theorem is developed, state assumptions (label correctness, calibrated risk, exchangeability/shift, exact privacy threat model), prove only what follows and test those assumptions. Prefer a concise method with a strong insight to complex losses without causal benefit.

---

## 11. Deliverables

1. **Protocol:** `configs/w14_protocol_v0.yaml`, `configs/w14_data_manifest.json`, `configs/w14_metric_spec.yaml`; locked eval policy and audit status.
2. **Statistical QA:** `reports/week14_data/w13_claim_audit.md` (R2 interpolation, 160/164 counts, repeated judge sensitivity).
3. **Baseline:** trained rewriter recipe, checkpoints, full cost, supervision parity table and paired privacy–utility comparisons.
4. **Mechanistic report:** layer/module/patch localization, frozen-vs-LoRA matched-capacity controls and falsifiable mechanism explanation.
5. **Joint model study:** J2 shared encoder and C2 structured decoder, label audit, gradient interference, oracle ladder and ablations.
6. **Targeted representation prototype, if justified:** ReFT/LoFiT baseline and a policy-conditioned intervention; negative controls.
7. **Minimalist methods sheet:** at least three cheap E-series controlled pilots *after* primary diagnosis; retain both positive and negative results. Include insight, complexity, strong control and follow-on failure.
8. **Generalization:** independent-source evaluation (if labeled/usable), partial/semantic leakage audit, matched-exposure CIs and full-system efficiency.
9. **Weekly report:** `week14_report.md` with (a) baseline readiness; (b) main result and honest limitations; (c) why LoRA works or why still unknown; (d) evidence for a new method or failure to find one; (e) next-week GO/MODIFY/PIVOT.

### Required Week 14 report tables

- `Baseline / supervision / trainable parameters / input evidence / disclosure actions / cloud calls / Quality / ATC / Direct exposure / Partial exposure / matched-exposure CI`.
- `Failure class / occurrence / detector oracle effect / labeller oracle effect / evidence / targeted fix / residual errors`.
- `Layer, module / baseline readout / LoRA readout / patch causal effect / control patch / confidence interval`.
- `Joint vs separate / same labels? / same backbone? / same compute? / boundary F1 / false mask / hard-deny FNR / E2E`.
- `Minimal method / intuition / extra cost / strong baseline / positive & negative counterexamples / verdict`.
- `Within-source / genuinely cross-source / synthetic OOD / natural OOD` (do not conflate).

---

## 12. Final scientific framing checkpoint

At the end, choose **one** evidence-led story, not a mandatory combined architecture:

**Framing F1 — Structured, policy-faithful joint disclosure**  
If C2 outperforms separate SFT and trained rewriting by repairing detector–policy error propagation and boundary inconsistency, claim coupling/structured objective and demonstrate its necessity by removing it.

**Framing F2 — Mechanism-guided representation adaptation**  
If causal policy-sensitive subspaces are identified and targeted interventions beat ordinary LoRA while localizing the effect, claim representation-to-decision mechanism with verified causal ablations; don't claim novelty for ReFT itself.

**Framing F3 — Minimal authorized disclosure**  
If a compact policy-constrained decision or minimal-edit procedure preserves more task context and reduces leakage at matched quality, frame privacy preservation as **least destructive authorized transformation**. A simple, compelling method is acceptable when the novel constraint, operationalization or integration produces measurable gains over trained baselines.

**Framing F4 — Systematic finding/negative result**  
If matched training eliminates the advantage and interventions do not transfer, present a rigorous empirical study of supervised vs generative disclosure, failure modes and privacy–utility frontier. Don't force a new method narrative.

**One-sentence commitment:**

> Week 14 seeks **the smallest verifiable mechanism that closes a real policy/utility/privacy failure** in a local–cloud gateway; deep representation surgery and simple decision rules are competing hypotheses, not steps to stack unconditionally.

---

## References and audit links (public)

- [PEEP / PROFIT — Findings ACL 2026](https://aclanthology.org/2026.findings-acl.1990/)
- [PAPILLON — NAACL 2025](https://aclanthology.org/2025.naacl-long.173/)
- [Need to Know — EMNLP 2026](https://aclanthology.org/2026.emnlp-main.300/)
- [CAPID — EACL SRW 2026](https://aclanthology.org/2026.eacl-srw.23/)
- [ReCoPII — arXiv 2026](https://arxiv.org/abs/2610.35925)
- [MINIM — ICML 2026](https://proceedings.mlr.press/v306/yu26bq.html)
- [ReFT — NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/75008a0fba53bf13b0bb3b7bff986e0e-Abstract-Conference.html)
- [LoFiT — NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/122ea6470232ee5e79a2649243348005-Abstract-Conference.html)
- [DAS — CLeaR 2024](https://proceedings.mlr.press/v236/geiger24a.html)
- [Activation Patching Best Practices — ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html)
- [REPAIR / P3Bench — Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1540/)
- [Structured Span Prediction — UM-IoS 2022](https://aclanthology.org/2022.umios-1.1/)
- [PCGrad — NeurIPS 2020](https://papers.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)
- [PrivacyAlign](https://privacyalign.github.io/)
- [OpenAI Privacy Filter](https://openai.com/index/introducing-openai-privacy-filter/)
- [SYMMETRA — Findings EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.935/)
- [DiSan — EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1052/)
- [Adaptive Text Anonymization — Findings ACL 2026](https://aclanthology.org/2026.findings-acl.401/)
