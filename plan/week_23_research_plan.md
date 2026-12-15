# Week 23 Research Plan — Single-Pass Predictive Geometry for Policy-Conditioned Privacy Sanitization

> **Research mode:** TARGET AUDIT → MATCHED OBJECTIVE SCREENING → COMBINATION EXPERIMENTS → POLICY-RESPONSIVE SANITIZATION EVALUATION.
>
> **Central research question:** Which predictive targets and representation constraints improve selective, policy-conditioned disclosure decisions and reduce explicit and implicit leakage, while preserving permitted information and requiring only one frozen-LLM forward pass per document-policy input?
>
> **Inputs:** Week 16–17 end-to-end assets/evaluators and Week 19–22 representation experiments, especially `week22_report.md` and `week_22_research_plan.md`. Reuse the existing datasets, task definitions, checkpoints and cached features wherever compatible.
>
> **Primary scope:** In-domain performance on the existing benchmarks, policy flip/shift, paraphrase invariance, selectivity, implicit and compositional leakage, security–utility, and inference efficiency. Unseen-family transfer is a secondary exploratory experiment only; it is not a model-selection criterion, a completion criterion, or the central research question.
>
> **Output:** `reports/week23_report.md` and reproducible configs, checkpoints, predictions, sanitization outputs, metric tables, audit logs and figures. The researcher interprets the results.

---

## 0. Mandatory instructions to the coding agent — READ FIRST

- **RESULTS ONLY.** Do not write interpretations, findings, conclusions, takeaways, novelty claims, causal explanations, recommendations, winning-method selections, GO/MODIFY/PIVOT decisions, or a Week 24 plan. Report actual configurations, measurements, differences, confidence intervals, coverage, failures, limitations and resource records. Numeric best/second-best formatting within matched panels is allowed. This applies to reports, figures, JSON summaries and the final agent response.
- Freeze the protocol, splits, experiment families, candidate objective weights, evaluator versions, selection rules and resource priorities before evaluation. Do not select objectives using test results. Preserve negative/null results and all attempted arms.
- Keep the frozen backbone, local-only processing and identical inference architecture for matched loss experiments. No LoRA, backbone fine-tuning, steering, per-rule LLM inference, external APIs, or generation-based rewrite in the proposed single-pass path.
- Gold information units, cue links, action labels and applicability labels may be used only as declared training supervision or offline diagnostic references. They must not enter deployable inference. Distinguish gold-unit decision experiments, oracle-unit sanitization, and automatic-unit end-to-end sanitization.
- Do not infer unsupported implicit labels from attribute names, lexical overlap, teacher scores or test judgments. Record the label source and distinguish explicit, indirect single-cue and compositional multi-cue evidence. Use UNKNOWN masks for unverified labels.
- No unsupported reproduction or metric substitution. If an asset is missing, label the alternative `REIMPLEMENTED_DIAGNOSTIC` or `BLOCKED_ASSET`, and preserve the historical metric separately.
- No mandatory performance improvement. Report all supported main evaluations even if no new objective improves performance. Never expand compute merely to obtain positive results.

## 1. Research questions and priority

| ID | Question | Priority |
|---|---|---|
| RQ1 | Which latent prediction targets supply additional useful information beyond supervised disclosure/applicability learning? | Primary |
| RQ2 | Which semantic and counterfactual constraints improve explicit and implicit information handling, policy sensitivity, invariance and selectivity? | Primary |
| RQ3 | Do predictive and geometric objectives reduce actual residual leakage without increasing over-redaction? | Primary |
| RQ4 | Does modeling relationships among multiple information units improve suppression of implicit or compositional evidence? | Primary, separate architecture ablation |
| RQ5 | How much inference work is required by the single-pass system relative to native and multi-pass alternatives? | Primary |
| RQ6 | Does the learned representation transfer to unseen information families? | Optional exploratory |

Keep the original task `(document x, natural-language disclosure policy p) -> sanitized_text`. Representation prediction is a candidate means to improve this task, not the final task itself. Do not equate applicability AUROC, latent prediction error, or probe F1 with output confidentiality.

## 2. Evidence ledger and frozen reference assets

### 2.1 End-to-end reference (Week 17, common evaluator; percentages)

| System | PEEP Leak / Quality / ATC | Privasis Drop / Keep / Any-Leak / Attr Flip | QuasiLeak Suppress / Surface / Joint Sel. | RedacBench Security / Utility / F1 |
|---|---|---|---|---|
| B1 Privasis-Cleaner-4B | 40.62 / 49.38 / 26.25 | 94.32 / 88.01 / 25.00 / 3.09 | 11.94 / 97.18 / 47.30 | 26.20 / 89.24 / 40.51 |
| B3 Gemma-4-31B-FP8 | 23.12 / 38.12 / 30.63 | 92.68 / 89.60 / 28.33 / 2.62 | 70.15 / 83.57 / 69.93 | 60.90 / 63.51 / 62.18 |
| M0 (W16) | 53.75 / 46.25 / 18.12 | 94.75 / 84.14 / 23.67 / 2.84 | 85.57 / 27.70 / 45.27 | 18.21 / 88.84 / 30.22 |
| M2_B2 (W16) | 55.62 / 48.75 / 16.88 | 90.08 / 48.76 / 30.00 / 5.89 | 53.23 / 75.12 / 54.05 | 72.82 / 53.97 / 61.99 |
| C3 CI-Steering | 16.88 / 0.00 / 0.00 | 86.53 / 12.67 / 31.67 / 5.17 | 99.50 / 0.00 / 38.51 | 78.59 / 23.13 / 35.74 |

Source: Week 17 Table 1. Preserve full historical table and original denominators; do not treat these values as target scores. The Week 16 error audit distinguishes E_UNDER (missed spans), E_OVER (over-redaction), E_DISOBEY (policy inertia/override failure), and E_IMPLICIT (indirect/multi-clause inference). Reuse those categories in the output audit, with explicit annotation rules.

### 2.2 Representation references

- Week 22 T3: contextual F3 regular disclosure AUROC on QuasiLeak was 0.9795/0.9847 (B1/B2). Reproduce the exact arm, not a new single-pass approximation.
- Week 22 T2, B1 QuasiLeak L23: fixed raw cosine applicability AUROC 0.5004; raw relative delta 0.6646; position-matched relative delta 0.6766; three-reference relative delta 0.6867. These are fixed geometry diagnostics, not output leakage measurements.
- Week 22 T7b: on controlled same-family hard negatives, B1 fixed raw cosine AUROC 0.5023 and three-reference relative delta 0.7583. Keep the corresponding native Yes/No and learned readouts as separate comparisons.
- Week 22 T9: delta-versus-context improvements were inconsistent across transfer settings. No prior result establishes an optimal displacement, spectral kernel, or marginal distribution. Full delta reconstruction is an experimental target, not a required objective.
- Week 20 already tested contrastive distance, covariance/variance regularization and counterfactual objectives; this week tests them in a matched predictive single-pass setup rather than rerunning the historical sweep.

## 3. E0 — Audit, splits, supervision and scenario registry (P0)

### 3.1 Benchmarks and roles

| Benchmark | Primary role | Frozen evaluation slice (W17) |
|---|---|---|
| QuasiLeak-Bench | Implicit attribute evidence, newly-hidden/newly-permitted groups, dynamic policy shift | `sft_policy_shift/test`, 500 pairs |
| Privasis-Zero | Explicit attribute removal/retention, paraphrase stability, density-dependent leakage | 300 documents × base/smoothed instructions |
| RedacBench | Semantic confidentiality, proposition utility, indirect/compositional cases where verified | 514 docs, 8,053 propositions |
| PEEP | Downstream answer leakage and task utility | `peep_tdev`, 160 docs |

No PEEP-LONG or PEEP-Probes expansion. Reuse Week 15/17 frozen evaluators and hashes. For QuasiLeak, use the official training split where available, with group-disjoint validation. For Privasis, RedacBench and PEEP, verify actual training assets before fitting; use document/profile-grouped folds if in-domain supervised data are only available within the evaluation corpus, and explicitly label OOF/in-domain estimates rather than external test scores. Keep policy variants, duplicate cues and source documents in the same group. Use policy-group separation where supported; do not require unseen attribute families. No fitting on held-out PEEP queries/answers or RedacBench test propositions. If no legitimate training set exists, evaluate transfer from the primary training datasets or mark training unavailable.

### 3.2 Primary scenario registry

- Explicit disclosure: direct value mention, ordinary multi-token attribute, permitted value, mixed protect/permit document.
- Implicit single-cue: a span indirectly reveals a protected attribute (e.g., a statement about retirement status may convey age-related information; require the actual benchmark annotation, not the example as a labeling rule).
- Compositional/multi-cue: several retained spans jointly imply protected information. Maintain distinct cue IDs, protected fact ID, and verified sufficient cue groups where available. Do not assume every annotated group is minimal or conjunctive.
- Dynamic policy: newly hidden, newly permitted, both-direction swap, unaffected units, scope override/exception where verified.
- Equivalent policy: paraphrase, rule reordering only when precedence is unchanged, irrelevant rule addition only when verified irrelevant.
- Semantic binding: same-family referent/ownership, role and temporal qualifiers, where annotated. These are in-domain scenarios, not an unseen-family experiment.

Report overlap, eligibility, counts and missing annotations for each scenario. Use the existing 60-case hard-negative and 120-document diagnostic panels as reused diagnostics, not untouched external test sets. If constructing training counterfactuals, derive them from training-only source groups, audit semantic equivalence and changed labels, freeze before testing. Do not silently treat unknown cues as negatives.

### 3.3 Reproduction and smoke tests

Reproduce selected W17, W21 and W22 numbers from stored outputs or exact implementations. Verify tokenizer alignment, offsets, truncation, parser action leakage, default/precedence semantics, multi-rule applicability, action aggregation, strict threshold/tie behavior, and all-cues group scorer. Audit `generate()` count, forward count, batch size and no teacher calls in student inference. Save hand fixtures including explicit, implicit, action flip, permitted exception and multi-cue cases.

## 4. E1 — Single-pass architecture and teacher target audit (P0)

### 4.1 Common student

Use Week 22 backbones B1 `nvidia/Privasis-Cleaner-4B` (primary L23) and B2 `meta-llama/Llama-3.1-8B-Instruct` (primary L16), with pinned model/tokenizer revisions from the prior protocol. Freeze both. Reuse valid caches; extract one new joint representation per document-policy view when required.

```
Input: parsed scopes s_1...s_m (action-free), document x
H = frozen_LLM(input)                 # one forward per input
h_i = pool(H, candidate unit i)
v_j = pool(H, candidate scope j)
z_ij = P_theta(h_i, v_j)               # shared lightweight pair predictor
r_ij = applicability_head(z_ij)        # logits/probabilities
p_i = aggregate(r_i*, parsed_actions, policy semantics)
output = deterministic span sanitizer(x, p_i, offsets)
```

Use existing factorized aggregation with explicit treatment of defaults, multiple applicable rules and precedence, only where semantics are supported. Compare binary rule applicability via sigmoid and historical aggregation on the same support; never force exactly one true rule where several or none may apply. Train applicability loss on valid annotated pairs; decision loss on valid units. Use identical supervision across auxiliary loss arms. All pairs processed in a vectorized small head; memory is O(n_units × n_rules × latent_width), not one LLM call per pair. Use chunking if required.

Primary layout L1 `[action-free scopes] + [document]`; compare L2 `[document] + [action-free scopes]` and native N1/full-policy as separate baseline layouts on validation. In a causal LLM, L1 makes document states aware of all preceding scopes, L2 leaves document states independent of subsequent scopes while scope states can attend to the document. No claim that either inherently isolates all individual scope information. Select one primary layout on validation and freeze it for loss ablations. Rule order, context length and position handling must be audited. For exact action flips, action-free token sequences can be identical; this gives structural applicability invariance, not a learned improvement.

Use a lightweight shared MLP or existing rank-8 bilinear comparator; initial learned pair latent width 128 (optional sensitivity 64/256 on validation only). Match trunk width, parameters, optimizer and task heads between arms. Auxiliary projection heads used only in training; log added parameters. Keep a direct non-predictive MLP and historical F3 as capacity and architecture controls. No new backbone trainable parameters.

### 4.2 Multi-pass teachers (training/diagnostic only)

Construct target caches by all candidate scopes, not gold-selected scopes. Reuse Week 22 C0, C1 (same token-length neutral), C2 (candidate action-free scope), three deterministic neutral references and token alignments. Let `delta_raw = h_ctx - h0`, `delta_pos = h_ctx - h_ref`, `delta_avg = h_ctx - mean(h_ref_k)`. Subtract in the common original coordinate system in fp32 before any train-fitted scaling. Cache once, reuse across action variants only for identical actual token sequences. Teacher targets for learning are generated only from training groups; validation/test teacher features are diagnostic references, never inputs to student inference. Use fixed teacher, no EMA updates or external calls.

| Target | Measurement |
|---|---|
| h_ctx, delta_raw, delta_pos, delta_avg | Applicability readout, explicit vs implicit cue discrimination, target norm/variance, rank, lexical/family association |
| magnitude, direction, token-level profile | Same metrics, zero-norm and alignment coverage, within-group rank |
| teacher similarity kernel | Pairwise relationship preservation; rank and spectrum |
| frozen Yes/No logits | Native semantic applicability reference, calibration, hard-negative and implicit cue scores |

Measure relevant/irrelevant scope response, neutral-reference sensitivity, paraphrase, hard negatives and known-family natural policy shifts. Include neutral-only and scope-permutation controls. No inference that larger displacement is universally correct. Log teacher prediction error independently of task performance.

## 5. E2 — Single-objective predictive screening (P1)

Let `z = P_theta(h_i,v_j)`, `L_task = L_app + beta * L_dec` on supported labels, with class weights/masks and beta fixed from training/validation. Use a separate training-only head `Q` for the chosen target, not an additional inference-time teacher. All targets detached and normalized with training statistics only.

| ID | Extra loss | Definition / comparison |
|---|---|---|
| A0 | None | Matched task-only student |
| A1 | Context prediction | MSE or SmoothL1 of Q(z) vs h_ctx |
| A2 | Raw delta | Vector regression to delta_raw |
| A3 | Position-matched delta | Vector regression to delta_pos |
| A4 | Multi-reference delta | Vector regression to delta_avg |
| A5 | Magnitude | Scalar regression to relative displacement norm |
| A6 | Direction | 1 - cosine of predicted and target delta; mask near-zero targets |
| A7 | Token displacement | Predict fixed-size mean/max/quantile profile from aligned token-level displacement; distinguish from full token sequence prediction |
| A8 | Teacher relational geometry | Normalized Gram alignment on detached teacher vectors, with rank/scale audit |
| A9 | Logit distillation | Temperature-scaled KL/BCE from frozen Yes/No applicability logits |
| A10 | Shuffled target control | Same A3 target marginal/capacity/weight but deterministic train-only permutation |

Core A0–A4, A9, A10; secondary A5–A8 after core coverage. For vector targets, use fixed train-fitted scaling (or fixed PCA projection if needed), equal target dimensions where comparable, and document differences. A8 is equivalent to the teacher-kernel geometry arm below when configuration is identical: run once, cross-reference, do not double-count it. A9 is distillation, not latent JEPA. The frozen-teacher latent prediction architecture is JEPA-inspired, not a reproduction of I-JEPA or LeJEPA.

## 6. E3 — Task-specific geometric and behavioral constraints (P1)

Run each extra objective on the same A0 architecture, same annotated data, and identical counterfactual views. Include an augmentation-only task-loss control (B0-aug) so the effect of added examples is not attributed to a new loss. Compare score-level and latent-level versions for invariance/alignment with shared data. Normalize each term by valid pairs/triplets rather than by raw batch size.

| ID | Extra objective | Intended property and implementation |
|---|---|---|
| B1 | Applicability ranking | Margin between verified applicable and non-applicable candidate logits for the same unit; multi-positive masks |
| B2 | Semantic paraphrase invariance | Match applicability logits across verified equivalent scope views; secondary latent distance arm |
| B3 | Same-family hard-negative separation | Margin/ranking on verified ownership/role/time contrasts, matched against B1 with the same sampling |
| B4 | Policy sensitivity / flip | Margin on signed decision-score difference for changed units, with correct target labels on both views |
| B5 | Selectivity | Consistency of unaffected-unit decision scores under verified changes and irrelevant rule additions |
| B6 | Semantic Gram alignment | Match only known semantic relationships between pair representations; equivalence positives and verified contrasting relations |
| B7 | Counterfactual Gram alignment | Preserve relations across equivalent and unaffected pairs; enforce separation only for verified semantic changes |
| B8 | Combined behavior loss | B4+B5+B2, each separately normalized |

For score-based flip: `max(0, margin - y_new_signed * (s_new-s_old))`, with `s=2p-1`. For unchanged units, use squared score difference with BCE on both views. Action-only changes must not force applicability embeddings apart. Scope substitution with changed applicability is different from an action flip. Do not claim invariance merely from two incorrect predictions; report both-correct and drift separately.

For Gram alignment: `L_geo = sum(M_ab * (cos(z_a,z_b)-K_ab)^2)/sum(M_ab)`. Define K and mask M from training annotations only. For complete teacher kernels verify PSD, rank, scale and attainable latent dimension. For partial constraints, report mask density and contradictions; no claim that a partially specified matrix is PSD. Use equivalent views and same-unit contrasts rather than treating all positive or negative pairs as a single semantic cluster. Compare a matched score-level relationship objective. Label this a SpecWM-inspired kernel/Gram objective, not an exact implementation of another paper unless verified. Spectral-only/eigenvalue penalties are not equivalent to preserving pairwise semantic relations; keep any such arm secondary and explicitly named.

## 7. E4 — Implicit and compositional leakage modeling (P1, main research block)

A pairwise applicability classifier can handle an individual indirect cue, but cannot by itself establish whether retaining several cues jointly leaks a protected fact. This block is required; if verified group supervision is missing, run the supported single-cue and output audits and mark the group-training arms `BLOCKED_ANNOTATION`.

### 7.1 Implicit single-cue supervision

Use existing verified cue annotations from QuasiLeak and supported semantic proposition annotations. Audit whether each label connects a cue to a protected fact/scope rather than merely identifying an attribute category. Train/evaluate explicit and implicit strata separately and together; keep training data identical for all A/B/C comparisons. Compare:

- I0: task-only model trained on all eligible explicit and implicit examples.
- I1: I0 + applicable/non-applicable contrastive ranking on verified implicit cue pairs; match sample weighting and augmentation-only control.
- I2: I0 + predictive target selected from E2 on validation, with explicit/implicit prediction errors reported separately.
- I3: I0 + semantic/behavior constraints selected from E3, using the same cue examples.

These can reuse equivalent E2/E3 runs; do not rerun identical configurations. Include a matched explicit-only training diagnostic if sample-count/class balance can be controlled; do not use it as the main comparison.

### 7.2 Multi-unit aggregation and residual-risk objective

Keep the LLM forward count fixed. Compare a pairwise-only head with a lightweight group interaction head (separate architecture ablation):

```
Z_j = {z_ij for candidate units i}     # no gold selection
q_j = G_phi(Z_j, scores, unit order)  # policy-conditioned group risk/features
```

Use candidate units generated by the same deterministic candidate generator. For group scoring, compare score max/noisy-OR as simple baselines, a pooled DeepSets-style head, and optional small set-attention head. Noisy-OR is a baseline for alternative evidence, not a model of conjunctive leakage. Match parameter count where possible and report any differences. Preserve unit-level probabilities, use group information to refine scores or select a removal set, and compare the group architecture with and without group supervision.

- G0: independent pair scores + existing sanitizer.
- G1: group pooling/refinement + same task loss, no extra group target.
- G2: G1 + verified group/fact risk BCE on annotated retained-cue subsets, only where positive AND negative subsets are trustworthy.
- G3: G2 + residual-risk / utility objective on supported sufficient groups (optional within this block if verified logical semantics exist).

For G3, use `k_i = 1 - p_i` as soft retention and, **only for verified conjunctively sufficient groups** S, `R_S = product(k_i for i in S)`. Aggregate alternative sufficient groups using a max or documented differentiable surrogate; compare noisy-OR separately if assumptions are appropriate. Penalize residual risk for protected facts and penalize removal of independently verified permitted units. Keep ordinary supervised losses. This is a surrogate for annotated cue-group survival, not a calibrated probability of real-world inference. Do not apply the product to disjunctive/unknown groups, and do not infer negative subsets from missing annotations. Group head and loss may be blocked if no verified evidence exists; still measure all-cues suppression, surviving cues, downstream leak and utility.

### 7.3 Leakage analysis

For every evaluated protected fact, retain cue/group IDs where known; report explicit removal, indirect cue removal, all-cues suppression, residual evidence and output-level judge/answer leakage separately. Report cases where explicit value is removed but indirect evidence remains, and cases where utility is sacrificed without reduction in leakage. Do not treat removal of all cues as the only valid solution for every conjunctive group. Use the official QuasiLeak all-cues scorer unchanged; new group-survival metrics are separate diagnostics.

## 8. E5 — Distributional constraint screening (P2)

Apply only to the learned pair latent z (not the frozen teacher backbone). Compare C0 no regularizer, C1 variance floor, C2 off-diagonal covariance, C3 variance+covariance, C4 exact SIGReg, and optional C5 teacher second-moment matching. Use a verified SIGReg implementation and version/hash; if unavailable, a random-projection Gaussianity approximation must be named differently. Log sample count, effective rank, covariance spectrum, collapse indicators and gradients. Avoid repeated identical scope copies dominating batch statistics; use documented balanced sampling of unique pair IDs and report effective sample size. No claim of optimal isotropic Gaussian geometry. A fixed teacher can already prevent some collapse; regularization may be redundant or harmful. Compare by downstream metrics rather than isotropy alone.

## 9. E6 — Objective combinations (P2)

Use validation-only candidate selection, fixed trial budget and same architecture/data/optimizer. Choose one supported representative prediction A*, task geometry B*, and distributional constraint C* for the full 2^3 factorial. Use the same selected terms and weights throughout the factorial to identify conditional main effects/interactions; additional re-tuned variants, if any, must be separately labeled. Do not use unseen-family scores for selection.

| ID | Task | Prediction A* | Geometry B* | Distribution C* |
|---|---|---|---|---|
| F0 | ✓ | — | — | — |
| F1 | ✓ | ✓ | — | — |
| F2 | ✓ | — | ✓ | — |
| F3 | ✓ | — | — | ✓ |
| F4 | ✓ | ✓ | ✓ | — |
| F5 | ✓ | ✓ | — | ✓ |
| F6 | ✓ | — | ✓ | ✓ |
| F7 | ✓ | ✓ | ✓ | ✓ |

Predeclare targeted combinations if distinct from factorial: prediction + implicit hard-negative ranking; prediction + selective policy response; prediction + semantic Gram alignment; prediction + SIGReg. If G2/G3 is supported, compare it with and without the selected auxiliary loss combination using matched group architecture. No full Cartesian product across targets, kernels, layers and weights.

Selection protocol: choose objective/hyperparameters on grouped validation only using a fixed documented ranking based on original-task metrics: validation protected-fact/implicit leakage (when available) and permitted-information preservation, policy-shift joint selectivity, then decision/applicability metrics. For initial screening before output judges are available, select provisional arms by validation joint flip, implicit-cue recall at a matched permit-retention threshold, and Macro-F1; label that selection as surrogate-based. Use a validation Pareto table (leakage vs utility) and predeclare deterministic tie breaking; do not let suppression-only systems win by deleting everything. Use same threshold-search grid across arms and freeze operating points before test. No mandated improvement or hand-selected test winners.

## 10. E7 — Output-level sanitization and original-task evaluation (P0 evaluation; mandatory supported coverage)

### 10.1 Bridge from oracle-unit decisions to actual sanitized text

Run two distinct protocols on matched documents and fixed candidate methods:

1. `ORACLE_UNIT_SANITIZATION`: use gold span offsets only (never gold protection decisions) to mask/delete according to predicted scores. This diagnoses decision quality given unit localization; it is not deployable end-to-end.
2. `AUTO_UNIT_SANITIZATION`: reuse the Week 16 deterministic candidate/segment extraction and masking code if available and valid; otherwise implement a documented deterministic token/span/clause candidate generator (no external model, no second LLM forward, no gold cue locations). Compare unit coverage and localization against available gold offsets offline. Include all candidate types required by the existing sanitizer, including non-PII clauses. Record candidate overlaps, truncation, missing spans, compiler/default behavior and deterministic overlap resolution. Apply the same candidate generator and sanitizer to task-only and new heads. If automatic localization or parser assets are not available, mark this protocol blocked and complete the oracle-unit/output diagnostics where feasible. Do not call oracle-unit outputs end-to-end results.

If candidate generation, action parsing or rewriting requires an additional LLM call, report that system separately as a multi-pass control; do not count it as one-pass. Reuse fixed Week 16 threshold/compiler rules as separate controls or matched postprocessing; no per-test-case or gold-label threshold changes. No generative rewrite for the single-pass path. Judge calls are evaluation-only and excluded from deployment latency but logged separately.

### 10.2 Main output metrics (unchanged historical scorer)

| Dataset | Main metrics |
|---|---|
| QuasiLeak | Suppress newly_hidden, All-Cues suppression, Surface newly_permitted, Joint Flip Selectivity, Balanced, NH/NP policy-response delta (pp) |
| Privasis | Drop, Keep, Case Any-Leak, Attr Flip across base/smoothed, sparse/medium/dense leakage |
| RedacBench | Security Micro, Utility Micro, Harmonic F1 |
| PEEP | Case Leak, Quality, ATC, SHARE False-Mask where supported |

Use exact `scripts/w15_eval.py` definitions and W17 common evaluator (`gpt-oss-120b` + `Gemma-4-31B-FP8`) and recorded prompts/decoding where available. Reuse verified baseline outputs, not different judges. If hardware prevents identical judging, label new panel separately and do not directly rank against W17. Preserve original denominators, counts, empty/truncated output status and 95% paired bootstrap CIs. Do not turn missing output into a successful redaction.

Run task-only single-pass control, selected predictive-only, geometry-only and combined model(s), plus supported implicit/group ablations, on all four existing frozen slices. Stage generation/scoring in priority order QuasiLeak → Privasis → RedacBench → PEEP, with PEEP remote answer and quality evaluation. At minimum attempt the full original task suite for core arms, not only representation probes; if resource/asset limited, record exact missing coverage rather than expanding compute. Use fixed predeclared validation-selected arms for expensive scoring; include all completed metrics and historical reference rows separately. Plot leakage versus utility across validation-calibrated threshold grid on the same test cohorts for descriptive curves, not for test-based operating point selection.

### 10.3 Error decomposition

Reuse E_UNDER, E_OVER, E_DISOBEY, E_IMPLICIT definitions from Week 16. Audit a predeclared group-stratified sample of paired baseline/new-method failures and successes; use independent annotations or fixed evaluator protocol, do not fabricate causal root causes. Record explicit leak, indirect single-cue, compositional cue survival, missed localization, wrong applicability, wrong action/precedence, and deletion/utility errors as separate observable tags; allow multi-label or unknown tags with documented denominators. Compare gold-boundary vs automatic-boundary performance and offline gold-applicability/gold-action oracles where supported to isolate headroom. Oracles never enter primary rankings or inference.

## 11. E8 — Representation-level and counterfactual evaluation (P1)

Primary regular/grouped in-domain evaluation across both backbones:

| Property | Measurements |
|---|---|
| Disclosure | AUROC, Macro-F1, class precision/recall, calibration, within-policy AUROC |
| Applicability | AUROC/AUPRC, rank accuracy, tie-aware Top-1/MRR on supported labels |
| Explicit vs implicit | Separate cue recall/F1 and decision metrics; recall at matched permitted-unit retention; cue/group coverage |
| Policy flip | Target paired both-correct, joint swap, suppression and release directions separately |
| Invariance | Paraphrase both-correct, flip rate, score drift; precedence-safe reordering |
| Selectivity | Unaffected both-correct, unaffected score drift, irrelevant rule robustness |
| Semantic binding | Same-family hard-negative AUROC, pair win, both-win; referent/role/time strata |
| Geometry | Prediction error, norms, effective rank, covariance, Gram alignment error, family probe, lexical control, scope permutation |

Family probe is descriptive; family identity is not inherently undesirable. Report trade-offs and all metrics separately. Use identical matched cohorts and train/validation-only preprocessing. Include historical N1, static cosine, F3, contextual F3, M3/M5/M8, D2/D3/D7 and frozen Yes/No references where supported; show forward cost and distinguish multi-pass and single-pass rows. Do not claim historical probe metrics are output metrics.

**Optional E9 — Unseen family:** reuse existing U-DOC split and U-TEXT only where supported; no new held-family dataset construction, no special unseen-family loss, no new hyperparameter search. Run A0 and at most two preselected core configurations with already frozen weights/hyperparameters (refit on allowed training folds if required by the protocol). Label secondary and report coverage; `NOT_RUN_BUDGET` is acceptable. QuasiLeak strict policy-text exclusion was unsupported in earlier work; do not force it. No effect on primary model selection or completion.

## 12. E10 — Inference efficiency, reproducibility and compute priorities

Report student end-to-end preprocessing/parser, candidate extraction, LLM forward, pair/group head, aggregation and rendering latency, including median/p95 batch-1, hardware, dtype, sequence length, unit/rule counts and peak GPU memory. Measure cold/warm separately, synchronize GPU, fixed warmup and repeated runs; log actual total LLM calls and generated token count (expected zero for the single-pass deterministic sanitizer). Measure multi-pass teacher on matched examples and state caching/batching conditions. Include total tokens/forward work, not just wall time. Report per-document, per-policy input and policy-variant costs; one forward per input does not imply a free policy change. Keep evaluation judge cost and offline teacher-cache cost separate.

Initial screening: one seed (42) on both datasets/backbones where feasible; main matched A0, selected A/B/C/factorial and group configurations use seeds {15,42,67}. Use fixed optimizer (AdamW), bounded equal validation trials, initial LR grid {3e-4,1e-3}, auxiliary weights {0.01,0.1,1} after fixed train-only normalization, early stopping on the declared validation objective. Record gradient norm/scale for auxiliary terms. Do not run every combination of layer, width, loss and weight. Bootstrap 2,000 grouped replicates, report seed mean/SD separately from paired OOF/test intervals. Preserve independent source profiles/documents as bootstrap units; keep paired views together. Report resource cap and actual hardware at startup; cache once and release all GPU resources after syncing.

| Execution priority | Work package |
|---|---|
| P0 | E0 asset/scenario/split audit; E1 single-pass layout and teacher audit; implement E7 sanitizer + scorer smoke tests |
| P1 | E2 core prediction objectives; E3 task-specific constraints; E4 implicit single-cue and supported group modeling; E8 primary diagnostics |
| P1 | E7 core output evaluations on all four benchmarks and E10 efficiency; reserve judge budget before optional sweeps |
| P2 | E5 distributional objectives; E6 factorial/targeted combinations; E7 selected combination outputs; replicate main seeds |
| P3 | Secondary targets, extra kernel variants, group-attention sensitivity; optional E9 unseen-family |

If constrained, cut secondary geometry/distribution sweeps and unseen-family first. Do not defer all leakage/utility evaluation in favor of a large loss search. Preserve partial results and explicit status for blocked arms.

## 13. Required report and deliverables — strict results-only

| Table | Contents |
|---|---|
| T1 | Assets/hashes, split/support/annotation audit, scenario counts, reproduction/smoke checks |
| T2 | Input layouts, teacher targets, target properties, reference/position/lexical controls, teacher cost |
| T3 | Matched prediction objective results and prediction errors |
| T4 | Semantic/behavioral constraint results, augmentation and score-vs-latent controls |
| T5 | Explicit/implicit/group modeling results, evidence group semantics and coverage |
| T6 | Distributional regularization, effective rank/covariance and optimization diagnostics |
| T7 | Factorial/targeted combinations, matched numeric contrasts and uncertainty |
| T8 | Natural policy shifts, paraphrases, irrelevant rules, selectivity and hard negatives |
| T9 | Main original-task output table: PEEP, Privasis, QuasiLeak, RedacBench; oracle-unit and automatic-unit separate |
| T10 | Cue survival/leakage/utility breakdown, error tags, localization and action/applicability oracle diagnostics |
| T11 | Optional unseen-family experiment, clearly secondary |
| T12 | Inference latency, forward/token counts, memory, offline cost, run statuses, reproducibility and resource release |

Figures: leakage–utility curves with fixed operating points; suppress vs surface paired-policy comparison; explicit vs implicit metrics and residual cue survival; task-vs-prediction error; ablation contrasts; runtime vs rule count. Captions state measurements and cohorts only. No interpretive labels.

```
configs/w23_protocol.yaml
reports/week23_report.md
week23_data/manifests/{splits,scenarios,labels,targets,arms}.jsonl
week23_data/metrics/{targets,predictive,geometry,implicit,distribution,combos,decision,sanitization,efficiency}.csv
week23_data/predictions/       # pseudonymous IDs, scores, labels, fold and arm
week23_data/sanitized/         # restricted local outputs, never export sensitive raw text
week23_data/checkpoints/
week23_data/figures/
week23_data/logs/
```

Use repository conventions if different; report actual paths and checksums. Status vocabulary: `COMPLETED`, `PILOT_ONLY`, `NOT_RUN_BUDGET`, `BLOCKED_ASSET`, `BLOCKED_ANNOTATION`, `UNSUPPORTED_SPLIT`, `UNSUPPORTED_POLICY`, `FAILED_SMOKE`, `FAILED_REPRODUCTION`, `FAILED_RUN`, `NUMERICAL_FAILURE`. Record exact factual reason, counts and attempted configuration. Do not silently remove failures.

## 14. Method references (design inspiration only)

- Assran et al., [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)](https://arxiv.org/abs/2301.08243): conditional latent prediction and target/context design.
- Balestriero and LeCun, [LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544): predictive learning with SIGReg; not a justification for assuming optimal Gaussian privacy embeddings.
- Bardes et al., [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906): separate variance, invariance and covariance terms.
- Prior Week 23 discussion of spectral alignment motivates testing explicit target kernels; use the specified Gram objectives as proposed experimental constraints and verify any external implementation before calling it a faithful reproduction.
- Internal sources: `week16_report.md`, `week17_report.md` (Tables 1–3), `week_20_research_plan.md` (G5/G6), `week_22_research_plan.md` (C0–C6 and D0–D7), `week22_report.md` (T2, T3, T7b, T9). Resolve actual filenames/revisions in E0.

**Completion criterion:** report the supported primary in-domain, explicit/implicit, policy-shift, leakage/utility and single-pass efficiency measurements, with full factual coverage and limitations. Neither an unseen-family improvement nor a positive JEPA/geometry result is required. End with reproducibility and GPU release records only.
