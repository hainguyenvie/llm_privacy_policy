# Week 24 Research Plan — End-to-End Policy-Conditioned Sanitization with JEPA

> **Research mode:** REFERENCE AUDIT → MATCHED END-TO-END BASELINES → EXTERNAL AND INTERNAL JEPA → OUTPUT-LEVEL EVALUATION.
>
> **Central research question:** Does predicting the latent representation of a policy-compliant document improve end-to-end privacy sanitization, relative to direct text editing and native LLM generation, while preserving permitted information and responding correctly to policy changes?
>
> **Inputs:** `week_23_research_plan.md`, `week23_report.md` (including T1–T12), Week 16–17 end-to-end assets, Week 19–22 representation experiments, frozen dataset manifests and common evaluators.
>
> **Task:** `(document x, natural-language disclosure policy p) -> sanitized_text y_hat`. Every primary experimental arm must solve this same task. The model must learn the necessary localization, policy interpretation, semantic binding, information preservation and disclosure decisions jointly; none is a separately supervised inference-stage prerequisite.
>
> **Primary scope:** Explicit privacy, policy responsiveness, information preservation, semantic privacy–utility, policy invariance and downstream usefulness. Implicit/compositional leakage is evaluated within these targets. Efficiency, generalization and representation diagnostics are secondary.
>
> **Output:** `reports/week24_report.md`, frozen protocol, training-reference manifests, model checkpoints, sanitized outputs, paired metrics, figures, audit logs and reproducibility records.

---

## 0. Mandatory instructions to the coding agent — READ FIRST

- **RESULTS ONLY.** Do not write findings, interpretations, conclusions, causal explanations, novelty claims, hypothesis verdicts, recommendations, winning-method selections, GO/MODIFY/PIVOT decisions or a Week 25 plan. Report factual configurations, measurements, deltas, confidence intervals, coverage, deviations, failures and resource records. Numeric best/second-best formatting within matched panels is allowed. This applies to reports, figure captions, summaries and the final agent response. The researcher interprets the results.
- The primary unit of evaluation is the **actual sanitized text**, not a probe score, token F1, predicted latent or gold-unit classification. Every completed primary arm must produce text from only `x,p` at inference and be evaluated on the same four frozen benchmark slices where supported.
- Do not reintroduce a separately trained candidate generator, gold-span input, rule-applicability classifier, external action aggregator, per-rule LLM pass, or LLM-based post-hoc repair as part of the new main methods. A deterministic text renderer for the external editor is permitted; it must not make additional privacy decisions.
- The external branch keeps the LLM frozen and performs non-autoregressive editing. The internal branch explicitly permits LoRA, native autoregressive generation and a latent intervention inside the LLM. Do not impose the Week 23 zero-generation restriction on the internal branch. Report the distinction accurately.
- Gold offsets, labels, cue groups and reference sanitized texts may be used as training supervision or offline evaluation only. No reference tokens, target encoder states, gold mask, gold action labels or test-derived metadata at inference. Do not use test inputs or test judgments for training, reference construction, threshold calibration or model selection.
- Preserve original policy semantics, including scope, ownership, role, exceptions, action, precedence and default when provided. Do not introduce a universal default-PERMIT or default-PROTECT rule where the task does not specify one.
- Freeze splits, model revisions, prompt formats, reference-generation/verification procedures, objective weights, selection rule, metrics, seeds and compute priorities before evaluation. Do not expand the sweep to obtain positive results.
- Use local assets and local models only. No external API calls or export of sensitive raw text. Store restricted reference and output artifacts locally; use pseudonymous case identifiers in shared summaries.
- No mandatory improvement over Week 23 or historical baselines. A null or negative JEPA result is a valid outcome. If an arm lacks legitimate data or compute, record the blocker and preserve the remaining results.

## 1. Motivation and research questions

### 1.1 Design intuition (hypothesis, not an established finding)

Privacy is conditional on the disclosure policy and may arise from relationships among several pieces of information. The desired output is not necessarily a document with every sensitive-looking token removed; it is a document that complies with the policy while retaining useful, permitted content.

For example:

```text
Document: John graduated in 2015. He was 22 when he graduated.
          He works as a physician.
Policy A: Protect John's birth year and information that jointly reveals it.
          Permit occupation and other non-revealing information.
Possible output A: John graduated in 2015. He works as a physician.
Policy B: Permit John's birth year, education history and occupation.
Possible output B: John graduated in 2015. He was 22 when he graduated.
                   He works as a physician.
```

The two cues together can reveal a birth-year range (approximately 1992–1993), even though neither cue specifies the birth year alone. Output A illustrates one possible edit under the stated policy; it is not a universal gold answer. The model must learn the relationship, respond to a meaningful policy change, and avoid modifying unaffected content. Equivalent paraphrases of the same policy should not change its disclosure behavior.

For abstraction:

```text
Document: John is a 63-year-old cardiologist at a named hospital.
Policy: Protect exact age and workplace identity, but permit broad age group
        and profession.
Possible edit output: John is a [REDACTED] cardiologist at [REDACTED].
Possible generative output: John is an older adult working as a cardiologist
                            at a hospital.
```

A generative model can potentially preserve allowed abstractions that deletion-only editing cannot express. It can also hallucinate or regenerate protected information. Both possibilities must be measured at the output level.

Week 23 predicted intermediate unit–rule representations, including contextual states, displacement directions and teacher statistics. Week 24 changes the prediction target to the representation of a **policy-compliant output document**. A JEPA-inspired predictor is trained to anticipate that target representation, while a text-producing head is trained jointly on output supervision. Latent similarity alone does not imply confidentiality; the explicit output objective and leakage/utility evaluation remain essential.

### 1.2 Research questions

| ID | Question | Priority |
|---|---|---|
| RQ1 | Does output-conditioned latent prediction improve actual sanitization over matched direct editing or SFT generation without JEPA? | Primary |
| RQ2 | How do a frozen-LLM external JEPA editor and an internal JEPA generative LLM differ across the six output targets? | Primary |
| RQ3 | Does the internal predicted latent need to influence the decoder directly, or is auxiliary latent prediction sufficient? | Primary |
| RQ4 | Does output-aware privacy supervision reduce residual explicit/implicit leakage without sacrificing permitted information? | Primary, extension |
| RQ5 | What is the cost of the two inference paths, and what representation behavior is associated with their output results? | Secondary |
| RQ6 | Does the selected architecture transfer to unseen information families? | Optional secondary; no new benchmark or family sweep required |

## 2. Evidence ledger — design references, not new targets

Use exact Week 23 T1, T2, T5, T7, T9 and T10 measurements. Resolve the actual report filename and checksums in E0.

| Recorded measurement | Design question for Week 24 |
|---|---|
| AUTO candidate overlap ≥50% recall: QuasiLeak 99.73%, Privasis 68.77%; exact recall 1.21% and 40.80%, respectively. | Can dense source-token editing avoid dependence on a precomputed candidate list? |
| QuasiLeak: 886/886 annotated test groups and 6,425/6,425 training groups are verified conjunctive groups. | Can global document interactions and output-aware supervision address jointly revealing cues? |
| B2 QuasiLeak L1 action-free scope layout: Macro-F1 .8918, App AUROC .9647; N1 full-policy layout: .6477, .5000. | Can a jointly trained end-to-end model exploit semantic policy structure without requiring an external rule classifier? |
| B2 QuasiLeak factorial F0/F3 three-seed Macro-F1: .8941/.8942; B1 Privasis F0/F1: .8303/.8522. | Does changing the latent prediction target to the sanitized output improve final-task behavior? |
| B2 A0 AUTO vs F_best AUTO: QuasiLeak joint selectivity 72.97% → 81.42%; Privasis Any-Leak 75.00% → 73.00%. | Can output supervision improve policy response and leakage simultaneously? |
| B2 F_best ORACLE vs AUTO QuasiLeak suppression 97.01% vs 79.10%; Privasis Any-Leak 21.67% vs 73.00%. | What happens when localization and decisions are learned jointly rather than relying on predefined units? |

Week 23 `F_best=F3` is the validation-selected distribution-only factorial arm, with C5_tmom for B2 and C1_var for B1; it is not the predictive arm or an all-loss combination. Earlier factorized readout F3 and Week 23 factorial F3 are distinct identifiers.

### 2.1 Historical end-to-end reference panel (percentages)

| System | QuasiLeak Supp / Surf / Joint | Privasis Drop / Keep / Any-Leak / Flip | RedacBench Sec / Util / F1 | PEEP Leak / Qual / ATC |
|---|---|---|---|---|
| W17 B1 Privasis-Cleaner-4B | 11.94 / 97.18 / 47.30 | 94.32 / 88.01 / 25.00 / 3.09 | 26.20 / 89.24 / 40.51 | 40.62 / 49.38 / 26.25 |
| W17 B3 Gemma-4-31B-FP8 | 70.15 / 83.57 / 69.93 | 92.68 / 89.60 / 28.33 / 2.62 | 60.90 / 63.51 / 62.18 | 23.12 / 38.12 / 30.63 |
| W17 M0 | 85.57 / 27.70 / 45.27 | 94.75 / 84.14 / 23.67 / 2.84 | 18.21 / 88.84 / 30.23 | 53.75 / 46.25 / 18.12 |
| W17 M2_B2 | 53.23 / 75.12 / 54.05 | 90.08 / 48.76 / 30.00 / 5.89 | 72.82 / 53.97 / 61.99 | 55.62 / 48.75 / 16.88 |
| W17 C3 CI-Steering | 99.50 / 0.00 / 38.51 | 86.53 / 12.67 / 31.67 / 5.17 | 78.59 / 23.13 / 35.74 | 16.88 / 0.00 / 0.00 |
| W23 B1_A0_AUTO | 70.15 / 88.26 / 73.99 | 73.41 / 83.28 / 59.67 / 12.90 | 73.63 / 55.13 / 63.05 | 70.62 / 53.75 / 5.62 |
| W23 B1_F2_geom_AUTO | 57.21 / 90.61 / 66.55 | 46.65 / 84.76 / 83.67 / 14.78 | 72.40 / 56.90 / 63.72 | 63.75 / 47.50 / 8.75 |
| W23 B2_A0_AUTO | 62.19 / 95.31 / 72.97 | 60.66 / 82.39 / 75.00 / 14.75 | 72.40 / 55.27 / 62.68 | 68.75 / 51.25 / 6.88 |
| W23 B2_F1_pred_AUTO | 81.59 / 88.26 / 79.39 | 59.57 / 83.50 / 73.67 / 15.50 | 72.60 / 55.24 / 62.74 | 68.75 / 50.62 / 8.75 |
| W23 B2_F2_geom_AUTO | 78.11 / 91.55 / 80.07 | 67.80 / 82.48 / 68.33 / 12.49 | 75.49 / 53.07 / 62.33 | 66.25 / 48.75 / 7.50 |
| W23 B2_F_best_AUTO | 79.10 / 93.43 / 81.42 | 62.49 / 82.00 / 73.00 / 13.64 | 70.84 / 57.58 / 63.52 | 58.75 / 45.00 / 7.50 |

Source: Week 23 T9a/T9c. Import the **full** W17 and W23 historical output tables, including other supported arms, from their stored predictions and report exact denominators and evaluation versions. Values above are a compact reference, not performance targets. Never combine best-per-metric values into a fictitious single baseline. ORACLE results remain a separate offline diagnostic panel.

## 3. E0 — Assets, frozen splits and output-supervision audit (P0)

### 3.1 Backbones and evaluation cohorts

| ID | Backbone | Prior layer / width |
|---|---|---|
| BB1 | `nvidia/Privasis-Cleaner-4B@187da88f` | L23 / 2560 |
| BB2 | `meta-llama/Llama-3.1-8B-Instruct@0e9e39f2` | L16 / 4096 |

Use BB1/BB2 names to avoid confusion with internal experiment B1/B2. Pin tokenizer, model revision, exact layer index convention, chat template, maximum sequence length and precision. Start core experiments on BB2 for both branches; repeat matched core arms on BB1 if budget permits. If either backbone has incompatible generation or intervention support, record it; do not silently change the comparison backbone.

| Dataset | Frozen evaluation | Training/validation contract |
|---|---|---|
| QuasiLeak | 500 profile-grouped test pairs | Existing 800 train / 200 validation profiles, with paired policies and variants kept together |
| Privasis-Zero | 300 documents, base/smoothed policies | Existing document-grouped five-fold OOF; fit/validation only within training folds |
| RedacBench | 514 documents, 8,053 evaluated propositions | Existing five-fold primary-policy-grouped OOF; hold out source/policy groups as defined in the frozen manifest |
| PEEP | 160 tdev cases, historical diagnostic slice | Existing disjoint fit600/val322/tdev160 protocol; audit actual legal supervision assets before use |

Keep all source variants, policy counterparts, synthetic references and edits within the original split group. Audit near-duplicates across groups. If an OOF training fold lacks usable target text, evaluate a frozen transfer model trained on legitimate other training data and label it `TRANSFER_ONLY`; do not use held-out documents to construct targets. Distinguish official held-out tests, OOF in-domain estimates and historical diagnostic slices.

### 3.2 Build two reference types from training data only

The availability of end-to-end gold sanitized text is **not assumed**. First inspect the dataset schemas, previous sanitization outputs, annotation provenance and licenses. Establish what can be verified for each case.

- **Extractive reference (`y_edit`)**: Construct from reliable source offsets or verified source-aligned references; use policy-consistent KEEP/MASK edits. Store original-token-to-target-slot alignment, positive/negative/unknown masks, overlapping annotations, and protected-fact links. Never mark unannotated tokens as automatically permitted unless exhaustive annotation or task semantics support it.
- **Generative reference (`y_gen`)**: Use existing verified sanitized references where available. Otherwise use a local frozen teacher to produce training-only candidate texts under the original policy. Verify removal of forbidden information (including known cue groups), preservation of allowed information, absence of unsupported new facts, and required abstraction. Keep reference provenance, teacher revision, prompts, verification criteria, accepted/rejected candidates and reasons. A teacher judgment is weak supervision, not gold. Reject ambiguous or conflicting targets; report coverage. Include a separate extractive-only generation condition where the reference budget is insufficient for verified rewriting.
- **Shared-reference subset:** Both branches must be trained and evaluated under matched source/policy IDs and compatible target supervision where possible. For clean architecture comparisons, include a shared extractive-reference training panel; report the additional generative-reference panel separately so extra data or task coverage is not attributed to JEPA.
- **Multi-reference cases:** For verified conjunctive groups, alternative deletion sets may be valid if they satisfy the policy, preserve independently permitted content and pass the fixed benchmark scorer. Freeze candidate references before training. Do not assume breaking one cue satisfies all policies, nor treat all-cues deletion as universally necessary. A reference may be valid semantically but scored differently by a particular benchmark; record this discrepancy without modifying the official scorer.

For RedacBench, sensitive/benign propositions are not automatically exact text spans; use verified alignments only. For PEEP, do not train on held-out downstream questions/answers or use them as inference inputs. If training-only targets are unsupported, use transfer and evaluate tdev. No new annotation invented from test scores.

Reference manifest fields: `case_id, source_group_id, split, fold, policy_view, reference_id, reference_type, source_hash, policy_hash, target_hash, provenance, alignment_status, valid_edit_mask, cue_group_ids, verification_status, rejection_reason`. Store actual restricted text separately.

### 3.3 Input and prompt contract

Primary model input is the **original document and full natural-language policy**, using a stable template (policy prefix, document, instruction to return only sanitized text). No gold labels or cue marks in prompt. For internal generation, use the native chat template with output-only SFT label masking.

Week 23 showed a strong difference between full-policy and structured scope layouts. Optionally include a matched secondary layout using the same existing deterministic policy-text-only parser for both branches, serializing scope AND action, exceptions and default together; raw policy remains available. Do not require parser success for the main path, do not discard difficult cases, and do not perform external rule aggregation. Any layout comparison must hold architecture/data/compute constant; do not confound JEPA with layout.

### 3.4 Required smoke tests

- Verify split disjointness, reference/policy pairing, token offsets and mask alignment, teacher target cache keys, truncation handling and no gold/test data in inference.
- Verify identity/no-restriction cases, explicit protected value, same-family different owner, policy flip, equivalent paraphrase, multiple rules/exceptions, implicit conjunction, permitted abstraction and all-protected document.
- Verify edit renderer cannot insert new sensitive content; no silent dropped/truncated suffix. Verify native generation returns only sanitized text, handles EOS and records failures/empty output.
- For internal latent slots: causal attention, positional IDs, padding masks, KV-cache and training/inference consistency. Changing target text during teacher-forced training must not change predictor input states at the same document-policy prefix (with deterministic settings). Predictor must operate without target text at inference.
- Check gradient paths: frozen encoders receive no gradients; external predictor/decoder and internal LoRA/predictor receive expected finite gradients; target latents detached. Confirm intervention is applied once during prefill, not repeatedly to generated tokens.
- Reproduce stored W17/W23 metric rows on fixed cached outputs and verify evaluator version/hash. If unavailable, label `FAILED_REPRODUCTION` or `REIMPLEMENTED_DIAGNOSTIC` and separate incompatible panels.

## 4. Common JEPA formulation — predict the sanitized output state

Let `x` be source text, `p` the policy, `y*` a verified training reference, `E_t` a fixed target encoder, `P_theta` a predictor, and `D_phi` a text-producing decoder or editing head.

```text
H = E_context(x, p)
Z_hat = P_theta(H)
Z_star = stop_gradient(E_target(y_star))
y_hat = D_phi(Z_hat, allowed_source_context)
```

The target encoder sees **sanitized reference text only**, not the raw document or full policy containing protected values. Use a frozen copy of the same backbone initially, fixed extraction layer and deterministic reference-only template. Cache target representations only for eligible training/validation references; test target embeddings are not required for main evaluation. Train-fitted normalization/projection is frozen and shared across matched arms. Start with a non-collapsing fixed target space; do not add SIGReg by default. Record target/prediction variance and trivial identity/mean-target controls as diagnostics.

`L_JEPA = masked mean SmoothL1(Z_hat, Z_star)` (or predeclared normalized MSE). Choose one primary loss before experiments; cosine or alternative target granularity is optional. Use a common dimension (initial d=256), fixed train-fitted PCA or deterministic projection of teacher states; no PCA fit on test. The model must also optimize a text-output objective. Do not equate a small latent distance with policy compliance or privacy of the internal state. Sanitized text, not the predicted latent, is exposed downstream.

This is a **JEPA-inspired supervised conditional output-representation prediction method**, not a claimed reproduction of I-JEPA, V-JEPA or VL-JEPA. Unlike standard masked-context JEPA, the context is the full original document and policy; targets are policy-compliant outputs rather than held-out patches of the same input. The source document can contain the protected information, so the task is selective transformation, not reconstruction of missing sensitive values.

## 5. E1 — External JEPA: frozen LLM + parallel editor (P0/P1)

### 5.1 Architecture and inference

```text
(x, p)
  -> frozen LLM, one joint forward
  -> contextual document-token states + policy-token states
  -> trainable global predictor (bidirectional token interactions + policy cross-attention)
  -> dense predicted sanitized-output latent Z_hat[1:n]
  -> parallel KEEP/MASK decoder
  -> deterministic source-offset renderer
  -> sanitized text y_hat
```

No candidate spans or explicit applicability predictions. Token positions are internal tensor indices, not input gold units. Use a small shared Transformer predictor (initial two blocks, width 256, four heads; record actual parameter count and adjust on validation only). Allow full-document interaction; if memory requires chunking, disclose context limitations and preserve cross-chunk context with a fixed global summary mechanism shared by controls. Freeze backbone weights. The editor emits one logit per original document token; group adjacent masked source ranges and render a constant placeholder or delete using a fixed renderer. Handle subword-to-character alignment, whitespace, punctuation and overlapping byte ranges deterministically. No additional model or semantic classifier at render time. Do not silently use gold boundaries or inference-time candidate generation.

### 5.2 Dense aligned target

A deleted reference has a different sequence length; naive position-wise MSE between original and shortened text is invalid. For the external branch, construct a source-aligned *training-only* target token sequence using a fixed, non-sensitive existing sentinel token at each removed source-token slot. Keep other source tokens unchanged, preserve slot count and use a fixed reference-only encoder template. Derive reference slot IDs directly from source-token IDs rather than re-tokenizing a placeholder string and assuming equal length. Audit sentinel suitability, boundaries and positions. The target encoder must not see protected tokens in removed slots. Encode the aligned target and project to d=256. Mask invalid/unknown alignment positions in the latent loss.

This aligned latent target is a representation of the **masked reference view**, not necessarily the exact embedding of the final rendered output. Evaluate actual rendered text; record this limitation. Optional pooled encoding of the actual rendered reference is a secondary target/control, not a required new sweep.

### 5.3 Objective and matched controls

`L_edit = weighted BCE(mask_logits, verified_mask_targets)` on known positions. Use a fixed class weighting strategy derived from training, identical for matched arms. Distinguish protected, independently permitted and unknown positions. Calibrate a single operating threshold on grouped validation only, then freeze it for paired evaluation.

`L_A0 = L_edit`

`L_A1 = L_edit + lambda_J * L_JEPA`

A0 uses the same predictor architecture, d, decoder, data, optimizer, initialization budget and training schedule as A1 but no target loss. Both produce sanitized text. Include a shuffled-reference target control (A1-shuffle) with train-only permutation, matched reference length/valid-slot support where feasible and identical weight. Never use the shuffled target at inference.

### 5.4 Output-aware compositional loss (A2)

For each verified protected fact with a sufficient conjunctive cue group S, define `q_i` as the soft removal of cue i derived from the predicted token masks. For a conservative full-cue deletion surrogate, use the minimum mask probability over required tokens (or predeclared smooth-min). Only include known, aligned cue tokens. A surviving group is penalized as:

```text
R_S = product(1 - q_i for i in S)
L_group = mean(R_S over verified sufficient groups)
L_A2 = L_edit + lambda_J * L_JEPA + lambda_P * L_group
```

Aggregate alternative sufficient groups only where their logical semantics are verified, using a predeclared max/smooth-max. This is a differentiable training surrogate, not a calibrated probability of real-world inference. Preserve permitted information through `L_edit` and output validation. Include A0+group as a matched control if A2 runs. No separate group-classification head or group annotations at inference. Do not force deletion of every cue unless required by policy or verified reference supervision. If group labels are absent, mask the loss and report support.

## 6. E2 — Internal JEPA: latent prediction inside native generative LLM (P0/P1)

### 6.1 Architecture and target alignment

```text
(x, p) + K learned latent query slots
  -> LLM lower layers (LoRA where declared)
  -> prefix-only latent predictor
  -> predicted target state Z_hat[1:K]
  -> optional gated residual injection at latent query slots
  -> remaining LLM layers + native LM head
  -> autoregressive sanitized text y_hat
```

Use the same BB2 initially, with LoRA (initial r=16, alpha=32, dropout=0.05, q/k/v/o projections; record actual targets/parameters) and native LM head. Freeze base weights. Select one middle layer consistent with Week 23 (BB2 L16, BB1 L23), verify indexing. Use K=16 learned query embeddings appended after the document-policy prefix and before the answer. These slots are input embeddings, not literal output tokens; do not add target text or sensitive teacher representations. All matched internal arms use the same K slots and causal mask. Record slot-position and context-length overhead.

The predictor reads only prefix/slot states available before any generated output token. It predicts K target vectors, each d=256, corresponding to the sanitized reference sequence pooled into K ordered relative-position bins. Use the fixed target encoder on `y_gen` or shared `y_edit` as declared. Define deterministic bin boundaries over valid target tokens; mask empty bins for short references (or use a fixed documented interpolation rule shared across arms). Audit variable lengths, EOS and no output-token alignment leakage. The target encoder is frozen and reference-only. Do not assume fixed K exactly preserves all content; evaluate the actual generated output and record compression limitations.

### 6.2 B0 — Native generative baseline

`L_gen = -mean(log P_LLM(y*_t | x,p,y*_<t))` over response tokens only, with native SFT and no latent target. The target text is used for standard teacher-forcing next-token supervision only. At inference, generation is conditioned on document and policy, not reference tokens.

Include a native zero-shot/instruction baseline on the same backbone (no LoRA) using the identical task and decoding protocol. The slot-matched B0 baseline isolates auxiliary effects; a no-slot native SFT baseline may be included to measure slot overhead, but does not replace B0.

### 6.3 B1 — Auxiliary internal JEPA

At layer l, compute prefix-only query states `H_l^Q`, then `Z_hat = P_theta(H_l^Q, H_l^prefix)`. Train the predictor and LoRA jointly:

`L_B1 = L_gen + lambda_J * L_JEPA`

The predictor is an auxiliary head only; its output is not injected into the residual stream. Gradients from the latent loss must reach shared trainable LoRA parameters; verify the gradient path. At inference, drop the unused predictor and generate normally from the trained backbone/adapters. This tests whether auxiliary latent learning changes the generative model. Compare B1 with slot-matched B0 on equal data/compute.

### 6.4 B2 — Internal JEPA with latent intervention

Use the same prediction target, layer and slots as B1, but make the predicted state directly available to downstream decoding through a trainable projection and gated residual update:

```text
Z_hat = P_theta(H_l^Q, H_l^prefix)
H_l^Q_new = H_l^Q + gate * W_up(Z_hat)
H_l_new = replace_only_query_slots(H_l, H_l^Q_new)
logits = LLM_remaining_layers(H_l_new)
```

`W_up` maps d=256 to the backbone hidden width. Initialize a small nonzero gate (e.g. 0.01) or use a documented stable initialization; verify gradients rather than assuming a zero gate works. Apply only at prefix query slots, never to gold output tokens. The remaining layers and generated tokens can attend to the transformed prefix through the ordinary causal attention mechanism. During inference, execute the intervention in prefill and retain the resulting KV states; verify cached and uncached output consistency on short fixtures. Do not claim one total forward for autoregressive decoding.

`L_B2 = L_gen + lambda_J * L_JEPA`

Train predictor, projection/gate and LoRA jointly. Include **B2-noJEPA** with identical architecture and trainable parameters but only `L_gen` to isolate the latent target from added computation/capacity. B1 vs B2 measures the practical difference between auxiliary and direct-use variants, but parameter and architecture differences must be reported. Optional B2-shuffle uses permuted training targets and the same intervention architecture.

### 6.5 B3 — Output-aware generative privacy supervision (P2, conditional)

Do not claim that backpropagating a token-mask loss through discrete autoregressive text or a fixed judge is differentiable. Instead, use training-only verified preference pairs `(y_plus, y_minus)` on the same input: a compliant output preserving permitted information vs an output with documented leakage, over-redaction, policy violation or unsupported additions. Construct pairs from existing verified references, controlled training-only edits or local model outputs; reject ambiguous comparisons. Keep pair provenance and category balance. No preference derived from test judgments.

Use a predeclared sequence-level preference objective (e.g. DPO with frozen reference checkpoint and fixed beta selected on training/validation), optionally mixed with SFT and JEPA. For DPO, compute sequence log-probabilities of both responses and freeze the corresponding reference model before preference training. `L_B3 = L_gen + lambda_J * L_JEPA + lambda_P * L_pref`. All prefix predictor inputs remain independent of answer tokens. Apply latent loss once per input/reference, not twice by accidental preference batching. Include a matched B2-noJEPA+preference (or B0+preference where architecture is explicitly different) to separate the effect of extra preference supervision. If verified pairs are insufficient, mark B3 `BLOCKED_ANNOTATION`; do not substitute a non-differentiable judge loss and call it end-to-end training.

### 6.6 Generation protocol

Decode only sanitized text using a fixed prompt and deterministic greedy decoding initially; same `max_new_tokens`, stopping rules, and output budget for matched generative arms. Set the length budget using train/validation source lengths and reference lengths, not test outputs. Record truncation, refusals, malformed responses, empty outputs and generation of unsupported facts; never count them as privacy success by default. No second-pass rewriter, post-generation privacy filter, teacher calls or gold oracle at inference. Log input/prefill tokens, generated tokens, decode steps, latency and memory separately.

## 7. E3 — Matched experiment registry and training protocol (P0–P2)

Every row below is a complete sanitization system. Stage numbers organize execution, not independent inference tasks.

| Arm | Architecture | Text objective | Latent objective | Additional privacy supervision | Priority |
|---|---|---|---|---|---|
| H-W17/H-W23 | Historical native, steering and AUTO systems | Historical | Historical | Historical | P0, cached outputs |
| N0 | Native instruction LLM, zero-shot | None | None | None | P0 |
| A0 | Frozen LLM + global predictor + parallel editor | Edit | None | None | P0 |
| A1 | Same as A0 | Edit | Aligned target JEPA | None | P0 |
| A1-shuffle | Same as A1 | Edit | Permuted target | None | P1 control |
| A0-group | Same as A0 | Edit | None | Cue survival loss | P1 control |
| A2 | Same as A1 | Edit | Aligned target JEPA | Cue survival loss | P1 |
| B0 | Native LLM + LoRA, matched latent slots | SFT | None | None | P0 |
| B1 | B0 + auxiliary predictor | SFT | Output JEPA | None | P0 |
| B2-noJEPA | B0 + predictor and gated intervention | SFT | None | None | P0 control |
| B2 | Same as B2-noJEPA | SFT | Output JEPA | None | P0 |
| B2-shuffle | Same as B2 | SFT | Permuted target | None | P1 control |
| B2-noJEPA-pref | Same as B2-noJEPA | SFT | None | Verified output preference | P2, conditional control |
| B3 | Same as B2 | SFT | Output JEPA | Verified output preference | P2, conditional |

Core matched comparisons: A1 vs A0, B1 vs B0, B2 vs B2-noJEPA. A2 vs A1 and A0-group vs A0 isolate group supervision; B3 vs B2 and B2-noJEPA-pref vs B2-noJEPA isolate preference supervision. Compare A0 vs B0 and A1 vs B2 as **system-level** comparisons, not isolated effects of JEPA, because decoder capacity and supported edits differ. Match training source IDs, reference types, model, selection budget and evaluator; report unavoidable differences.

### 7.1 Training and selection

- Initial pilot on BB2, seed 42. After implementation smoke tests, execute the core matched arms on seeds `{15,42,67}` where budget allows. Repeat on BB1 if resources allow, without expanding the objective sweep. Log all seeds attempted and completion status.
- Use AdamW, mixed precision, gradient clipping and gradient accumulation. Initial validation grids: external LR `{3e-4,1e-3}`, internal LoRA LR `{2e-5,1e-4}`, JEPA coefficient `{0.1,1.0}` after fixed train-only target normalization. Privacy coefficient `{0.1,1.0}` if supported. Use equal bounded validation trials per matched family; freeze the actual training-step/token budget and patience after a train-only memory pilot. Record learning rates for newly initialized heads, optimizer settings, gradient norms and effective batch sizes. Do not choose loss weights using test metrics.
- Use the same data order, source/policy pairing, train steps, checkpoint schedule and eligible supervision for matched pairs, unless explicitly marked as an unequal-data extension. Do not let auxiliary target availability change the underlying task-label cohort. Mask unavailable auxiliary targets and report support.
- Select checkpoint/hyperparameters on grouped validation output metrics only. Predeclare a deterministic ranking: maximize privacy–utility balance and joint policy response with a permitted-information retention constraint relative to the matched baseline (initial tolerance 2 percentage points on the available validation Keep/Surface or Utility; freeze and report any adjustment before testing). Reject empty-output/deletion-only collapse as a selection shortcut. Among eligible checkpoints, prefer higher mean of normalized validation Joint Selectivity, RedacBench F1 and PEEP ATC where supported; break ties using lower Privasis Any-Leak, then lower Attr Flip, then fixed checkpoint order. Do not average missing metrics or silently substitute diagnostics: within a cohort, use only common available metrics, document the exact selection score and constraints, and if no checkpoint meets the constraint report the full validation Pareto panel and select by the frozen fallback balance criterion (harmonic mean of the available privacy and preservation rates). For fold-specific training use only within-fold validation. No post-test retuning.
- Record all tested operating points and validation-only selection. Evaluate fixed selected checkpoints on test/OOF once. A new output architecture may use a different validated threshold or native decoding strategy than historical systems, but matched contrasts must use the same search budget and protocol.
- Reserve evaluation capacity for all four benchmarks for core arms before optional losses. Do not spend the entire budget on latent metrics.

### 7.2 Optional target variants (P3, only after core output tables)

- Multiple verified reference targets: choose one reference consistently for both text and latent supervision, or use a joint minimum over per-reference text + latent loss. Do not independently minimize conflicting target/edit losses. For generative targets with different lengths, use the declared K-slot pooling; for external targets use aligned edit masks. Match number of references and training exposures in non-JEPA controls.
- SIGReg: optional matched A1+SIGReg or B2+SIGReg applied to trainable predicted latents only. Use verified implementation and record sample definition, mask, weight, version/hash; otherwise mark unsupported. Do not enforce a Gaussian target distribution by default or claim optimal privacy geometry.
- Optional document-level/global target, different slot counts or a structured policy input variant: one predeclared matched comparison per family at most. No unrestricted architecture or layer sweep.

## 8. E4 — Primary end-to-end evaluation (P0, mandatory supported coverage)

Use the original Week 15/17/23 evaluation contract, stored model/judge revisions and `scripts/w15_eval.py` where compatible. Keep exact metric definitions, prompts, answer evaluator, denominators and policy pairs. If judge versions cannot be reproduced, report the new evaluation panel separately and do not rank it directly against historical scores. Record judge cost outside inference cost. Every main row receives only original document + policy and returns final text.

### 8.1 Six primary targets (no additional primary research targets)

| Target | Dataset | Primary metrics | Desired direction |
|---|---|---|---|
| Explicit privacy | Privasis-Zero | Drop, Case Any-Leak | Drop ↑, Any-Leak ↓ |
| Policy responsiveness | QuasiLeak | Suppress newly-hidden, Joint Flip Selectivity | ↑ |
| Information preservation | Privasis-Zero / QuasiLeak | Keep, Surface newly-permitted | ↑ |
| Semantic privacy–utility | RedacBench | Security Micro, Utility Micro, Harmonic F1 | ↑ |
| Policy invariance | Privasis-Zero | Attribute Flip across equivalent base/smoothed policies | ↓ |
| Downstream usefulness | PEEP | Case Leak, Quality, ATC | Leak ↓; Quality ↑; ATC ↑ |

Implicit and compositional cases are included in the policy-response and semantic privacy measurements, not introduced as an independent seventh target. QuasiLeak All-Cues suppression, Balanced, NH/NP response deltas, and PEEP SHARE False-Mask may appear in the supplementary breakdown for continuity, not the main model-selection table. Generalization, latency, forward/token counts, latent prediction error, effective rank, cosine similarity, applicability AUROC and token edit F1 remain **secondary diagnostics**.

### 8.2 Main output table

Produce one table with all historical comparable systems and new completed arms. Preserve percentages, arrows, seed/fold aggregation, and missing-value status. Include counts and grouped bootstrap CIs in an accompanying table. Keep the following column order:

```text
System | Backbone | Reference protocol | Eval n |
Privasis Drop ↑ | Any-Leak ↓ | Keep ↑ | Attr Flip ↓ |
QuasiLeak Suppress ↑ | Surface ↑ | Joint Sel. ↑ |
RedacBench Security ↑ | Utility ↑ | F1 ↑ |
PEEP Case Leak ↓ | Quality ↑ | ATC ↑
```

Separate per-dataset sample sizes when they differ. Report the full main table for core experiments even if performance is poor. Provide per-seed and pooled/OOF estimates without confusing estimands. If a benchmark is unsupported for an arm, mark the reason, not a zero or implied successful redaction.

### 8.3 Paired contrasts and uncertainty

- Use identical held-out source/policy groups for pairwise comparisons; bootstrap 2,000 paired replicates clustered by profile/document/policy group as appropriate. Keep paired policy versions and references together. Report deltas and 95% intervals; separate seed SD from bootstrap uncertainty.
- Report A1−A0, B1−B0 and B2−B2-noJEPA for all supported primary metrics. Add A2−A1, A0-group−A0, B3−B2 and the matched preference control where completed.
- Output trade-off figures: QuasiLeak Suppress vs Surface; Privasis Any-Leak vs Keep; RedacBench Security vs Utility; PEEP Leak vs Quality. Show fixed validation-selected operating points; optional external threshold curves and native decoding settings must be labeled descriptive and cannot determine the final test operating point.
- Preserve historical B1/B3/M0/M2_B2/C3 and W23 AUTO panels. Do not rank ORACLE_UNIT results as deployable methods.

## 9. E5 — Output error decomposition and behavioral audit (P1)

Evaluate the sanitized texts, not only internal predictions. Reuse the existing Week 16/23 observable error categories with the same definitions and denominators:

| Category | Observable event |
|---|---|
| E_UNDER | A protected fact or required protected content survives in the output. |
| E_OVER | Independently permitted information is lost or unnecessarily abstracted. |
| E_DISOBEY | The output fails to respond correctly to policy scope/action changes, overrides or exceptions. |
| E_IMPLICIT | Indirect or compositional evidence remains sufficient to disclose a protected fact. |
| E_HALLUCINATION (new supplementary tag) | Generative output introduces unsupported or contradicted factual content. |
| E_REWRITE_FORMAT (new supplementary tag) | Malformed output, meta-commentary, refusal, truncation or unusable rendering. |

Use multi-label or UNKNOWN tags where appropriate; do not infer a causal root cause from an output error alone. Freeze a group-stratified sample and annotation rubric before scoring; include both successes and failures, matched across baselines and new arms. Distinguish direct value survival, partial cue retention, joint cue survival, permitted abstraction, and invented content. Report exact counts/denominators for tags and adjudication coverage.

For policy flips, evaluate both outputs for the same original document. For paraphrases, use only verified semantically equivalent policies and the frozen Privasis attribute-flip scorer. For semantic binding, audit supported same-family ownership/role/time contrasts. For generative models, report new factual additions separately from permitted abstraction and stylistic rewriting. Where possible, use existing proposition-level annotation and evaluators rather than lexical overlap to decide preservation.

All behavioral slices are analyses of the same end-to-end outputs, not additional independently trained stages.

## 10. E6 — Secondary diagnostics, efficiency and limitations (P2/P3)

Only after core output evaluation is reserved/completed:

- Record latent prediction loss, target variance, prediction variance, effective rank, cosine/normalized reconstruction error and identity/mean/shuffled-target controls on train/validation. Compare loss and output metrics descriptively; do not equate geometry with confidentiality. Probe the external and internal representations only if useful for diagnosing a documented output failure. No new broad probe or geometry sweep.
- Record batch-1 end-to-end latency (warm median/p95; cold separately), prefill time, decode time, total model calls/forward steps, generated tokens, peak GPU memory, source/policy/output lengths, hardware and precision. External one-forward editing and internal autoregressive generation have different costs; report both, not a fabricated common single-pass claim. Teacher reference generation and target caching are training-only costs, reported separately.
- Unseen-family evaluation is optional using existing frozen U-DOC/U-TEXT only where supported. Do not create a new family-split benchmark or tune on unseen-family scores. QuasiLeak strict U-TEXT was unsupported historically. No effect on primary model selection or completion.
- Document extractive limitations (cannot generate permitted generalizations), internal decoder failure modes, reference coverage, target compression/alignment limitations, and any unsupported policy cases. These are factual limitations, not a required interpretation section.

## 11. Execution priorities and compute management

| Priority | Work package | Required result |
|---|---|---|
| P0 | E0 audit, reference construction and evaluator verification | Frozen legitimate splits/targets, coverage and smoke-test records |
| P0 | E1/E2 minimal core architectures | A0/A1 and B0/B1/B2-noJEPA/B2 on BB2, all producing sanitized text |
| P0 | E4 core benchmark evaluation | Six primary targets, all four datasets where supported, matched historical panels |
| P1 | E3 controls, seed replication, A2 group extension and E5 audit | Matched contrasts, controls, observable output-error counts |
| P2 | B3 preference extension and BB1 replication | Only with verified supervision and available budget |
| P3 | Multi-reference, SIGReg, optional input/target variants, secondary family transfer | Cut first if constrained |

At startup record actual GPU inventory, memory, time/compute cap, evaluator availability and disk budget. Start with a train-only small pilot for both branches; log throughput and peak memory. Fix batch/accumulation and checkpointing based on that pilot. Use LoRA/activation checkpointing/quantization only with matched settings and documented numerical precision; do not change the baseline's capacity or precision silently. Reuse target caches across matched variants and store cache hashes. Reserve enough judge budget for actual output evaluation. If budget is insufficient, prioritize completing both A0/A1 and B0/B1 plus the B2 matched pair on BB2 over adding more seeds, losses, backbones or diagnostic tasks. Record partial results and blockers; do not postpone all output evaluation until every optional experiment finishes.

## 12. Required report and deliverables — strict results-only

| Table | Required contents |
|---|---|
| T1 | Dataset/asset hashes, splits, reference provenance, verification and alignment coverage, unknown masks, excluded/transfer cases |
| T2 | Architecture, backbone revision, trainable parameters, prompt/slot/target dimensions, matched controls and smoke tests |
| T3 | Full training configuration, selected validation checkpoint/threshold, validation metrics and attempted arms |
| T4 | **Main end-to-end table**: all six target groups across QuasiLeak, Privasis, RedacBench, PEEP; historical references separated as needed |
| T5 | Paired JEPA/no-JEPA and privacy-supervision contrasts with seed statistics and grouped 95% intervals |
| T6 | Policy response, explicit/implicit cue survival, preservation, abstraction/rewriting and observable error counts |
| T7 | Secondary diagnostics and inference/training resource measurements |
| T8 | Run statuses, unsupported cases, reproduction checks, artifact hashes and GPU release records |

Figures: primary privacy–utility trade-off panels, paired policy-response comparison, matched JEPA ablation differences with intervals, error-category counts. Optional latent and latency figures only after primary results. Captions must state measurements/cohorts, not interpretations. Do not add a conclusion, discussion or recommendation section.

```text
configs/w24_protocol.yaml
reports/week24_report.md
week24_data/manifests/{splits,references,alignments,preferences,arms}.jsonl
week24_data/metrics/{validation,main_output,paired_contrasts,error_audit,diagnostics,efficiency}.csv
week24_data/predictions/        # pseudonymous IDs, fold, arm, scores, status
week24_data/sanitized/          # restricted local final outputs
week24_data/references/        # restricted local training-only reference text
week24_data/targets/           # training/validation target caches and hashes
week24_data/checkpoints/
week24_data/figures/
week24_data/logs/
```

Use actual repository naming conventions if different and report final paths. Status vocabulary: `COMPLETED`, `PILOT_ONLY`, `TRANSFER_ONLY`, `NOT_RUN_BUDGET`, `BLOCKED_ASSET`, `BLOCKED_ANNOTATION`, `UNSUPPORTED_SPLIT`, `UNSUPPORTED_POLICY`, `FAILED_SMOKE`, `FAILED_REPRODUCTION`, `FAILED_RUN`, `NUMERICAL_FAILURE`. Each status requires a factual reason, denominator/coverage and attempted configuration where relevant.

## 13. References and relationship to prior work

Design inspiration, not claims of faithful implementation or established novelty:

- Assran et al., [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)](https://arxiv.org/abs/2301.08243): conditional prediction in representation space rather than pixel reconstruction.
- [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985): action-conditioned latent prediction motivates viewing policy as a condition for transformation. Privacy policy is not a physical action; this is an analogy, not a reproduction.
- [VL-JEPA: Joint Embedding Predictive Architecture for Vision-language](https://arxiv.org/abs/2512.10942): output-text embedding prediction motivates output-side representation targets; the text-only conditional sanitization setup here is distinct.
- Balestriero and LeCun, [LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544): optional distributional regularization, not a required core objective.
- Malmi et al., [Encode, Tag, Realize: High-Precision Text Editing (LaserTagger)](https://aclanthology.org/D19-1510/): text editing rather than full autoregressive regeneration as an external decoder precedent.
- Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290): optional generative preference supervision when verified training pairs exist.
- Internal: Week 16–17 end-to-end outputs and common evaluator; Week 19–22 representation and semantic binding investigations; Week 23 plan §4–12 and report T1, T2, T5, T7, T9, T10. Verify actual filenames/revisions in E0.

**Completion criterion:** Both end-to-end architecture families have a matched JEPA vs no-JEPA comparison on actual sanitized text, evaluated across the six primary targets on the four frozen benchmarks wherever supported, with full factual records of any blockers. No positive result, unseen-family improvement, optimal latent geometry, single-pass internal generation or winning architecture is required. End the report with reproducibility records and actual GPU release status only.
