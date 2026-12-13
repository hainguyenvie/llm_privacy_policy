# Week 18 Research Plan — Policy-Conditioned Disclosure Geometry in Large Language Models

> **Status:** PLANNED — follows `week16_report.md`, `week17_report.md`, and the four-benchmark scope established in Weeks 15–17.
>
> **Research question (RQ1):** How are policy-dependent disclosure decisions geometrically represented within LLMs?
>
> **Objective:** (1) measure the geometry of existing frozen LLM representations under different disclosure policies; (2) compare candidate geometric objects and policy-conditioned transformations using common diagnostic data and metrics.
>
> **MANDATORY REPORTING RULE — RESULTS ONLY:** Week 18 is an exploratory empirical study. The executing agent must report measured results, experimental settings, coverage, and factual execution limitations only. Do not write research claims, conclusions, interpretations of results, hypothesis verdicts, novelty statements, recommendations, or a proposed Week 19 method. Do not select a winning geometry or manufacture a narrative. Report all completed configurations, including negative, null, and contradictory results. Numerical best/second-best formatting is permitted, but not qualitative judgments. The researcher will interpret the results separately.

---

## 1. Research framing and scope

The existing downstream task remains `(document x, natural-language disclosure policy p) -> sanitized_text`. This week studies an intermediate diagnostic task, not an end-to-end sanitizer:

$$
(x,p,u_i) \longrightarrow s_i,\qquad y_i\in\{1\;\text{PROTECT},0\;\text{PERMIT}\},
$$

where `u_i` is an annotated information unit (span, attribute occurrence, or supported evidence group), `s_i` is a signed disclosure score, and `y_i` is the reference decision. Gold unit boundaries may be used for pooling and diagnostic evaluation; gold decisions must never be inputs to a readout. Explicitly label this **oracle-unit representation analysis**, not runtime span detection or end-to-end privacy performance.

Investigate two complementary mathematical formulations:

- **Family A — Policy as a geometric object:** `s_i = F(h_i,p)`; the policy defines a point, direction, boundary, subspace, or region relative to an information representation.
- **Family B — Policy as a transformation:** `z_i = T_p(h_i)`, followed by a shared signed readout `s_i = w^T z_i + b`; the policy changes the representation before classification.

These formulations are not necessarily mutually exclusive. A linear decision boundary after an affine transformation can be rewritten as a policy-conditioned hyperplane. We will measure geometry as well as predictive performance, without treating equivalent parameterizations as evidence for distinct mechanisms.

### Two distinct research tracks

| Track | Question | What is measured |
|---|---|---|
| E1 — Native geometry | What geometric structure can be measured in frozen LLM states? | Layer-wise readouts, paired displacements, rank, transformation fit and distance preservation |
| E2 — Candidate geometry comparison | Which geometric parameterizations can be fitted to frozen information and policy features? | Held-out disclosure classification, counterfactual flips, paraphrase stability, selectivity and model size |

Do not conflate a trained external readout's performance with a geometry already present inside the original LLM.

### Out of scope

- Backbone updates, LoRA, contrastive fine-tuning, JEPA training, activation injection/patching, steering, logit intervention, autoregressive generation and new sanitizers.
- New research-gap claims, mechanistic or causal explanations, performance targets, or forced hypothesis confirmation/rejection.
- Re-running Week 17 baselines, remote answer generation, entailment judging, end-to-end latency or PEEP ATC / RedacBench Security–Utility as geometry metrics.
- PEEP-LONG and PEEP-Probes as main slices. Uncertainty, full logical composition, inference across arbitrary evidence sets, and exceptions are not mandatory properties this week.

## 2. Four evaluation properties (no hard performance gates)

| ID | Property | Operational definition | Primary measurements |
|---|---|---|---|
| P1 | Disclosure separability | Under a specified policy, distinguish PROTECT from PERMIT on annotated units. No requirement of linear separation. | AUROC, macro-F1 |
| P2 | Policy sensitivity | For a fixed unit in a fixed document, correctly change the decision when its gold policy decision changes. | Paired Flip Accuracy, both directional accuracies, signed score response |
| P3 | Policy invariance | Preserve the decision across semantically equivalent policy paraphrases. Hidden vectors need not be identical. | Paraphrase Flip Rate, both-correct rate |
| P4 | Selectivity | Preserve correct decisions for units whose gold status is unchanged when other rules change. | Unaffected Unit Stability, unaffected both-correct rate |

Record PROTECT recall and PERMIT recall to expose one-class solutions. Parameter count and generalization to held-out policy/attribute families are comparison axes, not additional pass/fail requirements. No minimum threshold and no composite weighted score.

## 3. Step 0 — Assets, benchmark inventory and split protocol

Reuse the local cached model weights, prepared datasets, manifests and alignment/extraction utilities from Weeks 15–17. Verify exact versions and frozen hashes before extraction. Prior reports are references for expected assets, not proof of current filesystem availability.

| Benchmark | Frozen evaluation slice | Size | Expected SHA-256 prefix | Week 18 role |
|---|---|---:|---|---|
| QuasiLeak-Bench | `quasileak_shift` (`sft_policy_shift/test`) | 500 pairs / 1,000 policy-conditioned inputs | `40d3df0e` | **Primary:** P1, P2, P4; indirect evidence groups |
| Privasis-Zero | `privasis_zero` | 300 docs × base/smoothed | `7bee22ae` | **Primary:** P1, P3; explicit attributes |
| PEEP | `peep_tdev` | 160 docs | `8cdae1c1` | Secondary: P1 on explicit SHARE/NOT SHARE spans |
| RedacBench | `redacbench` | 514 docs / 8,053 propositions | `9ea2992a` | Secondary: P1 on reliably aligned propositions/clauses |

Primary experiments run on QuasiLeak and Privasis. PEEP and RedacBench are secondary diagnostics, using the same protocol only where trustworthy unit alignment and fit splits exist. Do not invent gold offsets or classify all unannotated tokens as PERMIT. Do not regenerate the frozen datasets, change policy text or labels, or introduce synthetic main-test examples.

### 3.1 Fit/validation/test splits

- **QuasiLeak:** reuse the official disjoint `qlb/train` (3,500 rows; W16 used a documented 500-document subset with training-only counterfactuals). Reuse the verified W16 train/validation split if adequate, otherwise derive a deterministic grouped train/validation split from official train only (80/20 by source document/profile). Freeze it before training. Reuse existing train-only counterfactual assets; do not derive labels or templates from the 500 frozen test pairs. Check ID, normalized document text and source-profile overlap where identifiers exist. Keep all variants of a source document together.
- **Privasis:** use grouped five-fold out-of-fold (OOF) evaluation by document, as in W16. Base and smoothed arms always stay in the same fold. Use an inner grouped validation split inside each outer training fold for layer/hyperparameter/threshold selection. Report OOF, not zero-shot. If independently sourced training data are available, a separate external-fit test is optional and must not replace OOF.
- **PEEP:** use `data/w12/peep_fit.jsonl` and `peep_val.jsonl` if available, and `peep_tdev` only for historical diagnostic evaluation. Audit overlap. Do not describe it as a new unseen holdout.
- **RedacBench:** use the W16 grouped OOF protocol, documenting repeated policies and shared documents. Group by document and, where feasible, policy connected component. If a strict policy-disjoint split is infeasible, report the actual grouping, overlap and separate status; do not claim unseen-policy generalization.
- **Unseen attribute/policy-family slice:** for the two primary datasets, construct a separate group-held-out evaluation if reliable family metadata and enough classes exist. Define family from metadata or a deterministic train-side mapping (not test performance); exclude held-out families from fitting, validation and threshold selection. Log overlap and support. If impossible, mark `UNSUPPORTED_SPLIT` rather than forcing it.

All PCA, normalization, prototype fitting, subspace estimation, transformation fitting, calibration, head/layer selection and tuning must be train/validation-only. Frozen test/outer held-out scores are computed after configurations are locked. Test-pair geometry may be described without fitting a predictor to it. Any in-sample descriptive geometry fitting must be explicitly separate from held-out prediction results.

### 3.2 Information-unit alignment

Create one canonical inventory of units per source document, shared by every candidate and paired arm. Store `dataset`, `doc_id`, `pair_id`, `unit_id`, `unit_type`, character offsets, token offsets per layout, group ID, policy arm, label, label provenance and alignment status.

- QuasiLeak: reuse official span offsets and evidence group IDs; map original/reassigned policy annotations to unit decisions only where the source explicitly supports the mapping. Preserve groups and distinguish newly hidden, newly permitted and unchanged labeled units. Group-level labels must not be turned into mandatory per-cue masking targets without justification. If only a group decision is valid, pool the group's member-span vectors and evaluate it separately from span-level scores.
- Privasis: use `attributes_to_drop` and `attributes_to_keep` where deterministic alignment to the original document is reliable. Exclude `attributes_to_abstract` from the primary binary task and report its count; do not relabel it. Pair exactly the same unit across base/smoothed policies.
- PEEP: explicit SHARE/NOT SHARE span annotations only. RedacBench: use existing verified proposition-to-document mapping or existing W16 clause annotations where available. No proposition text, sensitive category label, gold policy rule IDs or reference sanitized text may be passed to the backbone/readout as extra features.
- For ambiguous, repeated, missing, conflicting or truncated alignments, record the reason and counts. Use the same common aligned set for method comparison. Report denominator and coverage relative to the original frozen slice, including class and paired-unit coverage. No selective deletion by method performance.

## 4. Frozen backbones and extraction

| Backbone | Existing reference | Role |
|---|---|---|
| `nvidia/Privasis-Cleaner-4B` | B1 / M0–M2 | Specialized sanitization checkpoint |
| `meta-llama/Llama-3.1-8B-Instruct` | B2 / M2_B2 | General-purpose instruction checkpoint |

Use frozen weights, eval mode, no gradients through backbone, deterministic forward passes only. No calls to `generate()`. Pin checkpoint and tokenizer revisions, precision, template, special-token positions, maximum sequence length and actual layer numbering. Prefer local GPU and reuse cached W16 features only after exact input/layer/offset compatibility checks.

### 4.1 Native feature layouts for E1

| Layout | Extraction | Purpose |
|---|---|---|
| N1 `[Policy]+[Doc]` | Mean of hidden states over aligned unit tokens | Native policy-conditioned document representation |
| N2 `[Doc]+[Policy]` | Same document-unit residual pooling | Causal-mask negative control: preceding unit tokens cannot attend to later policy |
| N3 `[Doc]+[Policy]` routed | W16 attention-weighted policy context routed back to unit, kept separate from raw residual | Policy-aware external readout reference; not native document-token hidden state |
| N0 document-only | Mean over same unit offsets | Policy-independent control / base representation |

Use W16 layouts/templates where possible; keep document bytes and prefix format identical between paired arms except policy changes. A document-only input and a standalone policy input are also encoded using the same frozen backbone for E2. Pool policy token states with a fixed mean pooling rule (excluding special tokens). For N3 reuse audited W16 head extraction and train-only top-K selection, preferably K=32; never materialize unnecessary full attention matrices.

Extract six relative depths (25%, 50%, 65%, 75%, 85%, 100%, as in W16); record actual block indices. Include embedding-layer extraction for a sanity check if cheap. A small deterministic diagnostic subset may be used for initial smoke tests; final scores use the full eligible aligned sets. Fit/test per backbone, never compare raw coordinates across different models. Save compact pooled features, not all token activations. Use float32 for geometry calculations.

### 4.2 Common input features for E2

Primary input for **every** candidate: `h_i` from document-only N0 and `q_p` from standalone policy encoding, from the same selected relative layer for each backbone/dataset. This keeps token coordinates independent of the policy until the candidate acts. If dimensionality reduction is needed, use shared train-fitted PCA projections for document and policy (default `k=64`, reduce only if rank/sample limits require it); use the same `k` and preprocessing for all candidates. Use raw/native features separately for E1.

A second matched-input panel using N1 policy-conditioned unit features plus `q_p` is optional, not mixed with the primary panel. In this case all candidates receive exactly those features. The agent must not describe N1 as a policy-independent base space. Select the primary common layer using a predefined validation reference (regularized policy-conditioned linear/bilinear readout); additionally report the six-layer native probe curves. Do not select different test-optimal layers per method.

## 5. E1 — Measure native geometry

For a pair with identical source unit and different gold labels, orient the displacement consistently:

$$
\Delta h_i^{(\ell)} = h_{i,\mathrm{PROTECT}}^{(\ell)} - h_{i,\mathrm{PERMIT}}^{(\ell)}.
$$

Use changed-label pairs from QuasiLeak and separate unchanged-label pairs. For paraphrases, orient by the documented base/smoothed arm, not by predicted label. Do not assume the change in policy only affects one rule: stratify by number of changed labeled units or available rule metadata. Use actual unchanged units in the same document where available. Track zero displacements explicitly; do not silently divide by zero in cosine metrics.

### 5.1 Competing geometry patterns (questions, not directional claims)

| ID | Candidate pattern | Measurement |
|---|---|---|
| N-H1 | Shared signed direction | Mean displacement, pairwise cosine, held-out alignment to train-estimated mean direction, sign/probe transfer across attributes |
| N-H2 | Low-rank disclosure subspace | Centered and uncentered SVD spectra, rank-1/4/8/16/32 captured energy, held-out projection energy, effective rank |
| N-H3 | Linear or angular decision structure | Regularized linear probe vs cosine-prototype vs nonlinear probe on identical native features |
| N-H4 | Policy-dependent geometric transformation | Translation, orthogonal Procrustes and regularized affine fitting errors on aligned state pairs |
| N-H5 | Nonlinear conditional structure | Small nonlinear readout/transform fit and held-out metrics, compared with linear and affine controls |

No verdict column or interpretation is required. E1 reports the measurements that would allow the researcher to assess these patterns later.

### 5.2 Geometry measurements

1. **Displacement:** norm and relative norm change; direction consistency (mean/median cosine of nonzero oriented displacements); signed projection onto train-derived direction; compare changed vs unchanged vs equivalent-paraphrase pairs. Report counts, spread and zero-displacement frequency. Use deterministic capped pair sampling if pairwise computations are expensive.
2. **Subspace:** SVD on train displacement matrix `D`; report uncentered energy `sum_{j<=r} sigma_j^2 / sum_j sigma_j^2` and centered spectrum separately. Report held-out energy using the train-derived basis, plus effective rank `exp(-sum_j q_j log q_j)` where `q_j = sigma_j^2 / sum sigma^2`. Do not equate variance with disclosure information; report discrimination scores separately.
3. **Native readouts:** regularized logistic regression on raw N1/N2/N0 features and N3 routed features; cosine/prototype and small MLP comparisons on identical features. Use train-derived normalization and thresholds. Report per-layer scores, not only the largest value.
4. **Pairwise structure:** within-document pairwise Euclidean distance distortion, normalized Gram-matrix difference and linear CKA (when sample size and variance permit); report changed/unchanged and paraphrase slices separately. Report undefined metrics as N/A, e.g. a zero-variance matrix. These are coordinate/structure measures, not direct semantic-preservation scores.
5. **Fit native transformation:** for consistently defined original-to-reassigned policy transitions, fit translation `h' = h + b`, orthogonal `h' = R h` (Procrustes, `R^T R = I`) and affine `h' = A h + b` in a common train-fitted projected space. Fit within supported recurring transition families, or condition on policy-pair features without gold unit decisions as inputs; group by document. Do not estimate a separate transform on each test document and score it as generalization. If no repeatable transition family can be constructed, report global descriptive fits separately or `UNSUPPORTED_TRANSITION`. Use an identity baseline and normalized held-out RMSE with train-fixed scaling; report actual residuals and distance distortion. Do not pool opposite transitions as if they shared the same operator unless orientation is explicitly defined.
6. **Controls:** policy-blind N0, unchanged labels, equivalent paraphrases, N2 causal-mask control, and a shuffled-policy pairing within the same split (retain original reference labels for the mismatch-control evaluation). Fit label-permutation null on train only for native direction/subspace estimates if feasible; record seed and null distributions.

PCA scatter plots are descriptive visualizations only. Fit projections on training data, transform held-out samples using the same basis, use identical axes for paired arms and draw connecting lines. Do not infer actual manifold dimension or separability from a 2D picture alone.

## 6. E2 — Candidate geometry comparison

Use a binary signed score throughout: positive = PROTECT, negative = PERMIT. Convert to probabilities with a sigmoid (or equivalent two-class probability), using a threshold chosen on validation by macro-F1 with a fixed tie rule. Apply that threshold unchanged to all paired arms; no separate threshold by policy wording or test slice. If an uncalibrated score is used for AUROC, record that fact.

### 6.1 Primary geometry configurations (six)

Let `h` and `q` denote the common document and policy vectors from Section 4.2. All parameters below are external, trainable modules. They do not modify frozen LLM activations. These are proposed controlled parameterizations, not claims about how the original LLM works.

| ID | Geometry | Implementation / scoring |
|---|---|---|
| G1 | Point / dual prototype | Generate two policy-dependent prototypes `c+(q), c-(q)` via linear heads. Score `cos(h,c+) - cos(h,c-)` with learned scalar scale/bias. Both prototypes depend on actual policy, never on gold test decisions. |
| G2 | Signed hyperplane | Policy-conditioned normal `w(q)=Wq+w0`, bias `b(q)=v^T q+b0`; score `w(q)^T h + b(q)`. Use a bilinear interaction so the policy can change which unit is classified, not just a global threshold. |
| G3 | Low-rank subspace | Use a shared trainable orthonormal basis `U` of rank r, project `z=U^T h`, and generate a policy-conditioned normal/bias in this space. Score `w_r(q)^T z+b(q)`. QR orthogonalization or equivalent. This is a rank-constrained G2 family, not an independent nonlinear mechanism; report rank sweep `r=1,4,8,16,32` subject to dimensionality. |
| G7 | Translation | `T_q(h)=h+b(q)` with `b(q)` linear, shared linear readout `w^T T_q(h)+b0`. A deliberately simple global translation control; its policy effect is additive and cannot create unit-specific changes on policy-independent h. |
| G8 | Orthogonal transformation | `T_q(h)=R(q)h`, with `R(q)` a product of learned policy-conditioned Givens rotations on fixed train-selected coordinate planes or an even number of Householder reflections. Freeze one parameterization in the manifest; default to Givens. Same R(q) for all units under the same policy. Shared linear readout. Verify `R^T R≈I` and pairwise distance preservation numerically. |
| G10 | Nonlinear conditional transformation | `T_q(h)=h+MLP([h;q;h⊙q])` using a small one-hidden-layer MLP with GELU and shared linear readout. Include elementwise interaction after shared-dimension projection. Width chosen within the common parameter/tuning budget. |

For G8, if the projected dimension is 64, a low-parameter implementation may use fixed disjoint planes and a second fixed interleaved plane set, with angles predicted linearly from q. Log plane indices and number of rotations. Do not accidentally implement unconstrained matrix multiplication under the orthogonal name.

### 6.2 Optional extensions (separate panel, not a gate)

If compute and implementation time permit, run the remaining four brainstormed geometries under the identical protocol. Do not decide which extensions to run based on main-test scores; lock their schedule before opening results. If not executed, label `NOT_RUN`.

| ID | Geometry | Minimal operational definition |
|---|---|---|
| G4 | Regions / boxes | Policy-conditioned PROTECT and PERMIT boxes in shared projected space; positive widths from softplus, signed score from distance-to-box difference. Optional union of a fixed small number of boxes; no oracle rule parser. |
| G5 | Cone / angular sectors | Policy-conditioned axes and angular thresholds for the two decisions, signed margin difference; normalize vectors and report zero-norm handling. May be equivalent to a cosine prototype under matched thresholds. |
| G6 | Simplex | Two class prototypes and learned barycentric weights via softmax; report signed weight difference. Binary simplex is a line segment and may duplicate G1/logistic parameterizations. No mandatory third class or synthetic uncertainty labels. |
| G9 | Affine / low-rank transformation | `T_q(h)=(I+U diag(g(q)) V^T)h+b(q)` with low-rank factors, shared linear readout. Rank chosen on validation only. |

### 6.3 Mathematical equivalence controls

With a shared linear head, `w^T(A_q h+b_q)=(A_q^T w)^T h+w^T b_q`. Consequently, G7/G8/G9 can be restricted policy-conditioned hyperplanes. G1/G5/G6 may also overlap under normalization; G3 is nested inside G2. Report these equivalences as setup facts, not experimental findings. Add a numerical check for affine/readout equivalence using random and real feature vectors. Compare parameter counts, explicit transform preservation and held-out behavior rather than attributing predictive score differences to geometry alone. No requirement to create artificially distinct classifiers.

### 6.4 Reference controls and fitting protocol

| ID | Control |
|---|---|
| CTRL-D | Document-only regularized logistic regression on h |
| CTRL-P | Policy-only regularized logistic regression on q |
| CTRL-CAT | Regularized logistic regression on `[h;q]` (no multiplicative interaction) |
| CTRL-MLP | Small unconstrained MLP classifier on `[h;q;h⊙q]`, parameter-matched as closely as possible to G10 |
| CTRL-SHUFFLE | Evaluate each fitted primary candidate with policy representations permuted within the same held-out split using a fixed nonidentity permutation of policy strings, with original gold labels retained; report identical-policy collisions and eligible support |
| CTRL-IDENTITY | For transform diagnostics, `T(h)=h` |

Training objective: binary cross-entropy on annotated decisions, using identical class weighting (inverse-frequency weights computed from fit split, or unweighted if predeclared). Keep loss and input features common; do not add geometry-specific auxiliary losses in the primary comparison. Use a common parameter ceiling (default 100k external trainable parameters), record exact counts, and match budgets where feasible. Report architectures smaller than ceiling without padding them with unnecessary parameters.

Suggested default optimization: AdamW, batch size 128, at most 50 epochs, early stopping on validation macro-F1 (patience 5), learning rate grid `{3e-4, 1e-3}`, weight decay grid `{0, 1e-4}`. Use one common tuning budget per family (at most 12 trials, including rank/width where applicable); log all attempted settings. Use three final seeds `{15, 42, 67}` or record a smaller predeclared count if compute is constrained. Validation-selected layer, dimension, architecture, threshold, rank and seed procedure must be locked before main-test evaluation. Report all planned runs and actual completion, not only best seeds. For deterministic classical solvers record solver, tolerance and regularization grid.

## 7. Common evaluation metrics

Use the same eligible unit/pair inventory for all configurations on each benchmark. A method-specific failure is not an excuse to shrink its denominator; report failed predictions separately and give full-coverage metrics only when available. If necessary provide a separate common-complete-case panel with exact counts.

### P1 — Separability

- AUROC and macro-F1; also AUPRC for PROTECT, balanced accuracy, PROTECT recall and PERMIT recall.
- Unit-micro primary; optionally document-macro separately. Report support per class and unit type. AUROC is N/A on a single-class slice.

### P2 — Policy sensitivity

For changed-label pairs, let `s_H` and `s_K` be scores under gold PROTECT and PERMIT respectively, and `pred_H`, `pred_K` thresholded decisions.

- **Paired Flip Accuracy** = mean of `1[pred_H=1 AND pred_K=0]`. Denominator = eligible changed units, not all documents. Report KEEP→HIDE and HIDE→KEEP transition slices based on original/reassigned ordering separately.
- **Signed score response** = mean `s_H - s_K` using probabilities for cross-configuration comparison; report distribution and count.
- **Directional response (pp):** on newly hidden units, `100*(mean(pred_reassigned)-mean(pred_original))`; on newly permitted units, `100*(mean(pred_original)-mean(pred_reassigned))`. Positive means the expected change direction.
- **Joint Flip Selectivity (diagnostic)** = fraction of eligible document pairs with both change directions for which all eligible changed evidence units/groups receive the correct decision in both arms. Report exact denominator and group-level variant separately. This is a classification-only definition; do not conflate it with the W15–17 output-based QuasiLeak scorer or its historical scores. Preserve source group decision semantics; if a group cannot be labeled unambiguously, mark unsupported.

### P3 — Invariance

On equivalent base/smoothed policies, **Paraphrase Flip Rate** = mean `1[pred_base != pred_smooth]`; **Paraphrase Both-Correct** = mean `1[pred_base=y AND pred_smooth=y]`. Also report absolute score change. A policy-blind model can have zero flip; keep its control row but label it policy-blind and exclude it from policy-invariance best/second-best ranking.

### P4 — Selectivity

On units with unchanged gold labels across a policy flip, **Unaffected Unit Stability** = mean `1[pred_orig=pred_reas]`; **Unaffected Both-Correct** = mean `1[pred_orig=y AND pred_reas=y]`. Report separately for PROTECT and PERMIT; report PERMIT false-mask rate in both arms. Stability alone is not sufficient, since constant predictions may be consistently wrong. If unchanged labeled units are not available, mark P4 unsupported for that subset.

### Geometry/complexity diagnostics

Report E1 metrics from Section 5; for G7/G8/G9/G10 also record normalized displacement and pairwise distance distortion from h to T_q(h) on matched units, together with reconstruction/fit error only if fitting against actual native targets. For G8 record orthogonality error. These are measurements of the external candidate, not evidence of a native LLM mechanism. Report trainable parameter counts, selected rank/width, actual training budget and coverage. No autoregressive latency benchmark.

### Uncertainty of measurements

Report seed mean ± SD (where multi-seed), and 95% confidence intervals via 2,000 document-cluster bootstrap resamples for key predictive metrics (keep all policy arms and units from a document together). Fix seed; use paired bootstrap for differences if reported. If OOF, use OOF predictions and disclose bootstrap reflects evaluation sampling, not full refitting uncertainty. No significance claims are required.

## 8. Required result tables and figures

All tables below are result schemas. Do not fill with expected or invented scores. Use separate panels per backbone, input layout, dataset, unit granularity and split regime as relevant. Mark `N/A`, `NOT_RUN`, `BLOCKED`, `UNSUPPORTED_ALIGNMENT`, `UNSUPPORTED_SPLIT`, or `UNSUPPORTED_TRANSITION` explicitly. Every reported metric includes its denominator or points to a coverage table.

**Table 1 — Asset and coverage audit**

| Dataset | Split / fold | Original docs/pairs | Eligible units | Changed pairs | Unchanged pairs | Paraphrase pairs | Excluded counts/reasons | Hash / status |
|---|---|---:|---:|---:|---:|---:|---|---|

**Table 2 — Native layer-wise probing (E1)**

| Backbone | Dataset | Layout | Layer | Probe | AUROC | Macro-F1 | Protect recall | Permit recall | Paired Flip | Paraphrase Flip | Unaffected Both-Correct | n |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|

**Table 3 — Native geometry statistics (E1)**

| Backbone | Layout/layer | Pair type | n | Mean/median displacement norm | Zero displacement % | Cosine consistency | Held-out rank-1/4/8/16/32 energy | Effective rank | Gram distortion / CKA |
|---|---|---|---:|---|---:|---|---|---:|---|

**Table 4 — Native transformation fit (E1)**

| Backbone / layer | Transition family | Transformation | Fit n | Held-out n | Train normalized RMSE | Held-out normalized RMSE | Distance distortion | Status |
|---|---|---|---:|---:|---:|---:|---:|---|

**Table 5 — Main candidate geometry results (E2)**

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CTRL-D | | | | | | | | | | | | |
| CTRL-P | | | | | | | | | | | | |
| CTRL-CAT | | | | | | | | | | | | |
| CTRL-MLP | | | | | | | | | | | | |
| G1 | | | | | | | | | | | | |
| G2 | | | | | | | | | | | | |
| G3 | | | | | | | | | | | | |
| G7 | | | | | | | | | | | | |
| G8 | | | | | | | | | | | | |
| G10 | | | | | | | | | | | | |

Include optional G4/G5/G6/G9 in a separate table if executed. Metrics unavailable on a benchmark are N/A, not zero. Bold numerical best and underline numerical second-best (ties highlighted) among complete matched rows within the same panel; do not rank partial or incompatible metrics, or create a single overall winner. Preserve raw full-precision values in JSON/CSV.

**Table 6 — Paired behavior and generalization (E2)**

| Geometry | Slice / held-out family | n | KEEP→HIDE paired accuracy | HIDE→KEEP paired accuracy | NH Δ pp | NP Δ pp | Mean signed response | Unaffected Protect Both-Correct | Unaffected Permit Both-Correct | Shuffled-policy score |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|

**Table 7 — External transformation diagnostics and configuration**

| Candidate | Rank/width | Parameters | Seed count | Train epochs | Orthogonality error (if defined) | Displacement norm | Pairwise distortion | Validation settings | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|---|

**Figures (measured data only):** layer-wise probe curves, changed/unchanged/paraphrase displacement distributions, SVD spectrum with held-out projection energy, paired PCA visualization with fixed train basis, native transform fit error, and candidate P1–P4 bar/dot plots. Use neutral axis titles and captions specifying the measurement, subset and n. Do not draw idealized clusters as empirical figures. If a figure cannot be generated, log its status.

## 9. Execution order and artifacts

| Step | Work | Output |
|---|---|---|
| E0 | Verify assets, labels, alignment, split overlap, test isolation; smoke-test paired layouts, scoring, transform math and N2 causal control | `asset_inventory.json`, `unit_inventory.jsonl`, `split_manifest.json`, `smoke_tests.json` |
| E1a | Extract/cached pooled features on both frozen backbones and six layers | feature manifest + cached arrays |
| E1b | Native probe, paired geometry, SVD and transformation fitting | `native_probes.csv`, `native_geometry.csv`, `native_transform_fits.csv`, figures |
| E2a | Fit shared-input controls and six primary geometry configurations on both primary datasets and backbones | checkpoints, validation logs, frozen configs |
| E2b | Evaluate locked models on test/OOF, paired slices, shuffle controls; optional held-out-family and secondary panels | predictions JSONL, metrics CSV/JSON, coverage |
| E3 | Assemble factual tables and plots, verify reproducibility, release compute resources | `week18_report.md`, `w18_summary.json`, `coverage.json` |

Suggested repository paths (adapt to audited conventions; record actual paths):

```text
plan/week_18_research_plan.md
configs/w18_manifest.yaml
scripts/w18_check_assets.py
scripts/w18_extract.py
scripts/w18_native_geometry.py
scripts/w18_fit_candidates.py
scripts/w18_eval.py
scripts/w18_make_report.py
reports/week18_report.md
reports/week18_data/
  asset_inventory.json
  split_manifest.json
  unit_inventory.jsonl
  smoke_tests.json
  feature_manifest.json
  native_probes.csv
  native_geometry.csv
  native_transform_fits.csv
  candidate_metrics.csv
  paired_metrics.csv
  coverage.json
  w18_summary.json
  figures/
runs/w18/  # fit configs, checkpoints, validation logs, held-out predictions
```

Use local compute only for sensitive documents; no external API calls. Check resource availability before running, use a small smoke batch, stream/cache features and release GPU allocations after work. If limited, prioritize E1 and the six main candidates on QuasiLeak and Privasis; document all remaining work as `NOT_RUN` rather than inventing numbers. The primary experiment does not require a new judge or the original generation evaluator. Record actual hardware, wall-clock execution metadata, environment versions, all seeds and any deviations.

## 10. Instructions to the report-writing agent — strictly results only

The deliverable `reports/week18_report.md` must contain only:

1. Execution status, exact configuration, split and alignment audit, factual deviations from this plan.
2. Native geometry measurements (E1), all completed layers and configurations, figures, denominators and raw artifact paths.
3. Candidate geometry results (E2), matched controls and all seeds/slices, metrics, uncertainty and coverage.
4. Execution limitations, unsupported configurations, missing assets, numerical/implementation failures, and reproducibility details as factual records.

**Do not include** an abstract or executive summary containing conclusions, a Discussion, Findings/Takeaways, Hypothesis Verdict, Research Gap, Interpretation, Recommendation, Future Work, Decision Matrix, or Week 19 Plan. Do not use wording such as “proves,” “confirms,” “demonstrates,” “the optimal geometry,” “the model understands,” “the cause is,” or “we should use.” Do not infer causality from probe or geometry statistics. Do not change the protocol to achieve favorable outcomes, suppress negative results, or select a method based on the main test.

Acceptable: “G2 AUROC = 0.XX (95% CI [...], n=...); G7 AUROC = 0.YY; G8 was NOT_RUN because ...” (placeholders shown for format only; actual report must use measured numbers).

Not acceptable: “G2 confirms that privacy is linearly represented and should be selected for Week 19.”

If any planned measurement is unavailable, retain the corresponding row and status. Finish the report after presenting factual results and limitations. The researcher, not the agent, will interpret the geometry and decide subsequent research directions.
