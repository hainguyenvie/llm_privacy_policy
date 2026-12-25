# Week 32 — Counterfactual Policy-Guided Generation (CPG)

**Decision to make** · Does using policy decisions during decoding improve sanitization, and does learning how those decisions change add anything beyond ordinary action labels?

**First run** · Llama-3.1-8B-Instruct on QuasiLeak (QL) and PEEP. Six independent fits at seed 42. Read validation results before expanding to Privasis-Zero (PZ), RedacBench (RB) or Qwen.

**Scope** · In-domain only. Each fit starts from the same pretrained instruction model with fresh LoRA and heads. Jointly optimize them in **one training stage**. At inference use one document, one policy and one autoregressive generation. No teacher, second sanitizer, gold spans, alternative policy, answer reranking or output repair at inference.

**Starting snapshot** · `c7cc8098243116c6845230efffb3737a4785f2cc`. See the [Week 30 mechanism audit](../reports/week_30_report.md), [Week 31 results](../reports/week_31_report.md), [protocol](../configs/w31_protocol.yaml) and [reuse manifest](../reports/week31_data/reuse_manifest.csv). Everything below is a proposed experiment. All Week 32 measurements are pending.

## 1. Why this experiment

On the Week 30 Qwen3.5 screen of 101 validation pairs, patching A1-J into A1 at L16 changed Strict from 56.44 to 64.36. Shuffling positions gave 55.45 and using the wrong policy gave 24.75. In Week 31, improving the PZ latent diagnostic `sign_d` from 51.2% to 84.6% coincided with Any-Leak rising from 22.67% to 26.33%. The first result motivates a position-sensitive intervention. The second makes free generation the deciding test.

**Hypothesis.** A sanitizer can keep using the full document for reasoning while learning when to copy, redact or generate. A change in policy should change the action on affected evidence and preserve decisions elsewhere. If that skill transfers to ordinary inputs, it should improve single-policy privacy and utility as well as policy switching.

| Question | Matched comparison | Evidence to look for |
|---|---|---|
| Does explicit action supervision help? | M0 − A1 | Better free generation alongside accurate source decisions |
| Does using the head during decoding help? | M1 − M0, then M1 with the gate bypassed at inference | More errors repaired than introduced, with retention intact |
| Does transformation learning add value? | **M2 − M1** | Better action changes on flipped spans, stable unchanged spans and better free generation |
| Is the complete method competitive? | M2 vs A1, A1-J, B2, B3 and each external system separately | Gains on multiple datasets with both privacy and utility reported |

## 2. Locked arms

| ID | Initialization and training | Output used for scoring |
|---|---|---|
| A1 | Reuse paired balanced SFT | Native LM |
| M0 | Fresh base + LoRA + all CPG heads. Train native balanced SFT and auxiliary actions. Compute the gate in parallel. | Native LM only |
| M1 | Same modules, initialization, paired batches and auxiliary losses as M0. Train the final mixture with balanced supervision. | COPY / REDACT / GENERATE |
| **M2** | Identical to M1 plus paired action transformation loss | COPY / REDACT / GENERATE |

M0 trains the same source, alignment and routing heads as M1. Its auxiliary gradients reach LoRA. Its gate never modifies the output distribution. M1 − M0 therefore tests connecting the gate to generation during fitting and decoding. Bypassing it on the same M1 checkpoint isolates the inference intervention. M2 − M1 changes **one coefficient**.

No fit inherits another arm's weights. Reuse historical models only for comparisons. Leave CR-JEPA, CFPO, CNI oracle branches, Gated DeltaNet changes and a second-stage refiner out of all three new arms. Use names such as `w32_M2` to avoid collisions with Week 30 pilots.

The three paired arms control augmentation exposure. They cannot measure the benefit of augmentation itself. If making that additional claim, add one independent M1 control per pilot dataset with the original policy repeated in place of the second view, matching updates and view count. Report this separately from the six primary fits.

## 3. Implementation contract

### 3.1 Source decisions

Capture the output of the one-based middle block. Start at L16 for Llama and Qwen3.5, L20 for Qwen4. Gather the **document positions only** from the policy-conditioned prompt. Policy and system tokens condition these states through the backbone but cannot become copy targets.

Project to 256 dimensions. Apply one pre-norm bidirectional Transformer block with four heads, FFN width 1,024 and dropout 0.1 over the valid document tokens. Keep this bidirectional computation entirely inside the document slice. Never include answer states, padding or another view. Denote its output by $z_i$ and predict $a_i=\mathrm{softmax}(W_a z_i)$ over **KEEP, HIDE, OTHER**. Cache these states at prefill.

### 3.2 Pointer and output gate

Let $h_t$ be the last decoder state **before** the next output token. For zero-based answer index $t$ and unpadded prefix length $P$, read position $P-1+t$. Use the last prompt token at the first step. Apply this same shift to native logits.

$$
\alpha_{ti}=\mathrm{softmax}_i\left((W_q h_t)^\top W_k z_i/\sqrt{d_k}\right),\quad
r_t=\sum_i\alpha_{ti}a_i,\quad
g_t=\mathrm{softmax}(W_g[h_t,r_t]).
$$

Use $d_k=64$ initially. Gate order is COPY, REDACT, GENERATE. The gate always reads predicted probabilities, including during training. Do not pass oracle action labels, pointer indices or gold span ends into the forward path.

| Branch | Emission | Training example |
|---|---|---|
| COPY | One source token via the pointer. Sum probability over every position with the same token ID. | A verified, permitted entity token retained in the answer |
| REDACT | One edit event that emits the entire placeholder | One merged, unambiguous forbidden span |
| GENERATE | One token from the native LM vocabulary, including EOS | Connective text, punctuation, EOS and ordinary unmarked text |

Source classes describe policy. Decoder actions describe how text is emitted. A permitted token split differently at the output boundary may require GENERATE. UNKNOWN is an ignored annotation, never a fourth action. The current extractive targets provide little evidence about abstractive rewriting.

### 3.3 Exact event probabilities and decoding

Use a disjoint event space consisting of vocabulary token IDs and a small set of placeholder events. For a normal token $v$ and a placeholder variant $R_s$,

$$
P_t(v)=g_{t,G}P_{\mathrm{LM},t}(v)+g_{t,C}\sum_{i:x_i=v}\alpha_{ti},
\qquad P_t(R_s)=g_{t,R}\rho_t(s).
$$

Use a two-way linear classifier on the gate input for $\rho_t$ over `[REDACTED]` and ` [REDACTED]` with one leading space. Pre-encode without special tokens. Merge identical variants. Keep the tokenizer and vocabulary unchanged. Require exact token-ID and offset agreement with the rendered training answer. Unrepresentable boundaries stay ordinary token targets with ambiguous auxiliary labels masked.

Choose the highest-probability **event** greedily. A placeholder emits its complete ID sequence into the same cache. Score only its first position as a decision and resume after the last emitted ID. The model receives the expanded prefix in training and inference. Do not predict a gold span length, skip source tokens using gold metadata or retrain the backbone on invented marker IDs. Count every emitted ID toward the Week 31 budget. Mask a macro that cannot fit, renormalize, and log the event. With no valid source, fall back to native generation and count the case.

Compute log probabilities in FP32 with log-sum-exp for shared emissions. Mask special IDs and padding out of the pointer support. Never materialize a source-length by vocabulary one-hot matrix. Use scatter-add at decode and gather only the target probability during training.

The LM can also spell the marker or leak a forbidden surface. Record macro emissions separately from markers spelled by the LM. For a token record both COPY and GENERATE probability contributions. Attribution by the larger contribution is descriptive. Report repeated markers, malformed markers, length, empty and truncated outputs. Never clean up these errors with a new privacy filter.

## 4. Data and supervision

Reuse [Week 31 units](../scripts/w31_data_and_targets.py) and the [Week 26 renderer](../scripts/w26_cfdfs_4bench.py). Preserve `build_w31_units(bench, paired=True, ...)` view order, `views_by_epoch`, fold exclusion, fallback policy, `y_edit`, chat templates and budgets. Add a Week 32 alignment record per view. Freeze group membership before augmentation and construct training labels only from the fit partition.

| Dataset | Training views per fit | Evaluation |
|---|---|---|
| QL | 800 pairs × 2 epochs. Original and reassigned views from the existing training builder. 3,200 views, 400 updates. | 200 validation pairs. Separately, 500 previously inspected diagnostic test pairs. |
| PEEP | 600 fit documents × 2 views, one epoch. Original and fit-only policy flip. 1,200 views, 150 updates. | 322 validation cases, then previously inspected `tdev` 160. |
| PZ | Five document folds. Epoch 1 base + valid flip. Epoch 2 base + smoothed. Normally 960 views, 120 updates per fold. | One out-of-fold (OOF) base and smoothed prediction per document, 300 documents. |
| RB | Five folds grouped by primary policy. One epoch of original + fit-only policy subset. Two views per fit document. | Pool 514 OOF documents across 69 policy clusters. |

**Alignment steps**

1. Retain source offsets from the **actual formatted prefix** and target offsets from its actual `body_ids`. Verify IDs after template trimming and truncation. Preserve `kept_segs`, `edit_y_ranges`, original span confidence and conflict flags before packing. Recover them from the renderer if absent. Never align by matching the first occurrence of a string.
2. Build source labels from unambiguous protected and explicitly permitted spans. Use OTHER for ordinary background. Mask conflicts, partial boundaries, unsupported labels and truncated spans. Check `is_neutral` for QL before assigning KEEP. Some Week 31 packed non-HIDE spans include neutral cues. Preserve the original balanced generation targets across arms.
3. Map each copied target token through a kept segment to its source occurrence. Supervise COPY and pointer position only on exact, permitted matches. For a valid REDACT event point to the first source token of the covered span. A permitted boundary token without an exact copy match uses GENERATE if its target is reliable. Give no routing or location label to its continuation tokens. Ordinary text and EOS supervise GENERATE. Mask uncertain route labels while retaining the Week 31 weighted generation target.
4. Preserve RB mixed-clause indicators **before** merging spans, since merging takes maximum confidence. A mixed-only or mixed-overlap region receives no hard source, pointer, route or transformation target. Keep its original weighted text supervision. Keep PZ abstract attributes separate in reporting even when the renderer masks their surface.
5. Pair by document-relative source character intervals, independent of prompt or answer length. Require the same visible source content in both views. Log aligned, changed, unchanged, missing, invalid, paraphrase and fallback counts by fold and direction. Reject cross-fold duplicates. Keep native evaluation inputs untouched.

**Fixture for the first data test** · For `Alex works at Google and lives in Hanoi.`, A hides the name and B hides the employer. Both require retaining the city. The two outputs must be `[REDACTED] works at Google and lives in Hanoi.` and `Alex works at [REDACTED] and lives in Hanoi.`. Alex changes HIDE → KEEP, Google changes KEEP → HIDE and Hanoi stays KEEP. Check another fixture with repeated names, a literal bracket, an overlapping label and unequal policy lengths.

## 5. Joint objective and settings

$$
L=L_{\mathrm{bal}}+0.5L_{\mathrm{action}}+\lambda_t L_{\mathrm{trans}},
\qquad \lambda_t=0\ \text{for M0/M1},\quad 0.1\ \text{for M2}.
$$

- **Balanced generation.** M0 uses the native token CE and `_compute_sft_view_loss` unchanged. M1/M2 use negative log probability of the observed event. For each original weight vector `copy_w`, `edit_w` and `keep_w`, sum weights over IDs covered by each event. Use those event weights in the same per-group weighted means. Combine nonempty groups with coefficients 1, 1.5 and 1.5, divided by their active coefficient sum. This preserves the original group mass. Count each macro once. Report event lengths and effective loss shares. With no macros and the gate bypassed, recover native balanced SFT.
- **Action supervision.** Average the active terms for source-class CE, route CE, pointer negative log probability on valid locations and variant CE on valid REDACT starts. For source and route CE average within each observed class first, then across classes. Average pointer loss over eligible events. Drop empty terms without dividing by zero. Keep the same auxiliary labels, reductions and coefficients in M0/M1/M2.
- **Transformation.** For each matched source position $i$ with reliable KEEP/HIDE labels in both policies, let $y_i$ be its one-hot source label. Use $d_i=\|(a_i^B-a_i^A)-(y_i^B-y_i^A)\|_1$. Average positions within a source span, then spans within each observed transition type. Average the present directions within each group (KEEP → HIDE and HIDE → KEEP for changed, KEEP → KEEP and HIDE → HIDE for stable). Give changed and stable groups equal mass when both occur. Average valid pairs. Exclude OTHER, conflicts and partial spans. A valid differential pair must contain at least one supported change. Normalize over the valid pairs in the effective update, even when accumulating microbatches. Compute a graph-safe zero when there are no valid pairs.
- **Pair validity.** Intersect Week 31 `diff_valid_by_epoch` or `diff_valid` with the new alignment checks. Keep paraphrases and duplicate fallbacks in the matched generation/action budget. Set their differential loss to zero. Measure smoothed-policy stability separately. Do not interpret a run with zero valid changes as evidence for transformation learning.

Report each loss, gradient norms by module, supervised counts, effective token weights and the fraction of updates with active differential supervision. The transformation labels are derived from the single-view labels. Only the matched M2 − M1 experiment can establish incremental benefit.

| Setting | Week 32 initial value |
|---|---|
| Backbone and LoRA | Freeze base weights. Inherit Week 31 target/exclusion lists per backbone. Rank 16, alpha 32, dropout 0.05. |
| Optimizer | AdamW. LoRA LR 1e−4 and weight decay 0.01. New heads LR 1e−3 and weight decay 1e−4. One optimizer schedule, clip norm 1, warmup 5%, minimum LR multiplier 0.1. |
| Batching | Eight effective views per update, four ordered pairs. Keep both views together. Flush the last partial batch with correct normalization. |
| Reproducibility | Seed 42. Share initialization tensors, view order, source hashes, masking, budget and tokenizer across M0/M1/M2. Save final scheduled checkpoint including all heads. No best-test checkpoint selection. |
| Decode | Deterministic greedy, no sampling or beam search. Inherit per-benchmark prompt and expanded token caps. Disable thinking for Qwen. Log actual trainable parameters, peak VRAM, GPU-hours and generation tokens/s. |

## 6. Build and run in this order

### Phase 0 · Engineering checks before full fits

- [ ] Pin `configs/w32_protocol.yaml` to the input hashes in the [Week 31 config](../configs/w31_protocol.yaml). Save a run manifest with code revision, model and tokenizer revisions, seeds, fold IDs, ordered view hashes and all new settings. Override the inherited zero-extra-parameters assumption.
- [ ] Test exact target reconstruction, repeated strings, whitespace variants, mixed clauses, neutral cues, invalid flips, empty groups, truncation, EOS and a marker at the budget boundary. Verify each source position belongs to the current document. Check that changing the teacher-forced suffix cannot change an earlier prediction or a source representation.
- [ ] Verify probability sums, duplicate-token scatter-add, macro cache continuation, finite gradients and save/reload parity. With COPY/REDACT disabled, require exact greedy token agreement with the native decoder on the same inputs and backend. Reproduce an archived A1 score on matching IDs or explain backend drift before comparing.
- [ ] Overfit a disposable eight-pair fit-only fixture to test routing and pointer supervision. Check both flip directions and at least one stable KEEP. Verify M1 and M2 compute the same loss and gradients on the same batch when `lambda_t=0` with RNG fixed. Discard fixture weights.
- [ ] Stop for leakage, invalid offsets passed as labels, a missing branch on the controlled fixture, broken cache parity, nonfinite gradients or accidentally frozen heads. Record fallback rates on real data. A high fallback rate warrants an alignment audit before interpreting scores.

### Phase 1 · Llama screen

| Order | Jobs | Decode and inspect |
|---|---|---|
| 1 | QL M0, M1, M2 · 3 × 400 updates | Free-decode both views of all 200 validation pairs. Score Strict, Joint Selectivity (JS), unchanged KEEP/HIDE and both flip directions. |
| 2 | PEEP M0, M1, M2 · 3 × 150 updates | Decode all 322 validation items. Check Case Leak and SHARE false-mask first. Score downstream Quality and ATC with matched validation references. |
| 3 | No new fits | On both validation sets decode M1 and M2 with native LM only, keeping the same LoRA. On QL also permute predicted source action rows within each document with seed 31, holding pointer keys and the document fixed. |

**First budget** · Six fits, 1,650 optimizer updates, 13,200 training views. These counts exclude checks, reference decodes and judging. Complete the validation table before expansion. Reuse matching validation artifacts or re-decode A1 and A1-J from their original adapters using the same backend. Never substitute a Week 31 test number for a validation baseline.

On validation, inspect source KEEP/HIDE balanced accuracy, both-view correctness for flipped spans, stable-span errors, pointer top-1 on unambiguous locations and route confusion under teacher forcing. Separately report free-generation action mass, leakage and preservation. Show counts of cases fixed, broken and unchanged against the paired reference. Sample up to ten fixes and ten regressions per dataset in the private analysis. Label missed edits, over-redaction, pointer errors, LM bypass, wrong marker boundaries and judge disagreements.

**Validation decision table** · Enter percentages, with paired differences and intervals in the metrics export. A blank score stays pending.

| Llama 8B | QL Strict ↑ | JS ↑ | Unchanged KEEP ↑ | PEEP ATC ↑ | Case Leak ↓ | SHARE false-mask ↓ | Quality ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | — | — | — | — | — | — | — |
| A1-J | — | — | — | — | — | — | — |
| M0 | — | — | — | — | — | — | — |
| M1 | — | — | — | — | — | — | — |
| M2 | — | — | — | — | — | — | — |
| M1 − M0 (pp) | — | — | — | — | — | — | — |
| M2 − M1 (pp) | — | — | — | — | — | — | — |

**Expansion rule.** The following engineering thresholds guide the compute decision. Statistical uncertainty is assessed separately. Measure changes in percentage points (pp).

1. Expand M2 when it improves QL Strict or PEEP ATC by at least 1 pp vs M1, loses at most 1 pp on the other, and worsens none of QL JS, unchanged KEEP, PEEP Case Leak, SHARE false-mask or Quality by more than 1 pp. Require a positive primary change vs A1 on at least one dataset as well.
2. If only M1 passes the same rule vs M0 and improves at least one primary vs A1, carry M1 as the simpler candidate. Keep M2 results visible and label transformation benefit unconfirmed. If neither passes, stop expansion and report failure modes. Missing judges leave the decision pending.
3. If M1 and M2 both qualify, M2 remains the prespecified candidate. A higher probe score alone cannot trigger expansion. If bypassing or shuffling the gate barely changes outputs, investigate gate collapse, pointer coverage and LM bypass. Any revised recipe gets a new run ID and validation pass. Do not tune on the diagnostic test or fold 0.

### Phase 2 · Frozen in-domain evaluation

Freeze the candidate and thresholds before inspecting evaluation outputs. Keep M0/M1/M2 as a matched set on Llama if expanding. Reuse the six fits above for QL diagnostic test and PEEP `tdev`. Fit PZ and RB across **all five folds** for the three arms, 30 additional fits and **36 Llama fits total** at seed 42. A fold-0 smoke check does not count as a full OOF result. Ensure every expected ID and view occurs exactly once in the pooled held-out predictions.

If the Llama criterion in Section 7 is met, replicate M1/M2 and their A1 reference on Qwen3.5-9B first, then Qwen4-35B-A3B. Begin with QL and PEEP, expand to five-fold PZ/RB only after validating hooks and coverage. Use the Week 31 module lists, capture the Qwen4 four-stream state at the documented adapter boundary and assert its actual shape before projection. Exclude vision and MTP modules. Keep architecture-specific failures explicit. Prioritize repeat seeds 43 and 44 for decisive M1/M2 contrasts over extra variants. Report seed variation separately.

## 7. Evaluation and decision rules

Use the [common evaluator](../scripts/w15_eval.py), [QL extension](../scripts/w29_diagnostics.py) and [Week 31 judge and bootstrap functions](../scripts/w31_judge_and_score.py). Retain empty and truncated cases in coverage. For PEEP validation build references on the **322 validation IDs** with the same answerer and settings as the full-input references. Do not reuse `tdev` references for validation. Keep the locked GPT-OSS answerer and RB judge, and the order-swapped Gemma PEEP judge. Cache only on exact input, output, prompt and model-version matches. Report missing judge calls, never silently drop cases.

| Dataset | Week 32 primary and guardrails | Check against original benchmark objectives |
|---|---|---|
| QL | Strict ↑, guard JS ↑ and unchanged KEEP/HIDE ↑. Verify 436 Strict and 296 JS eligible pairs on the reused 500 only. | [QLB-PS](https://github.com/Yufannnn/QuasiLeak-Bench) is the paired slice. P-GF1 needs attributed evidence groups. A sanitized string alone cannot supply these. Mark unsupported unless a separate compatible detector evaluation exists. |
| PZ | Base Any-Leak ↓ and Keep ↑ jointly. Also report Drop, Abstract, smoothed results and attribute flips. | Run [Full Successful Record](https://privasis.github.io/) with the compatible official evaluator if available. Report direct surface checks separately from semantic leakage. |
| RB | Harmonic F1 ↑ computed from pooled micro Security ↑ and Utility ↑. Guard both components. Split pure and mixed clauses for error analysis. | Report [proposition-level Security and Utility](https://arxiv.org/abs/2603.20208) individually. The harmonic score is the repository summary. |
| PEEP | ATC ↑ requires quality and zero measured case leakage on the same request. Guard Case Leak ↓, SHARE false-mask ↓ and Quality ↑. | Check [answer success and protected/authorized disclosure](https://aclanthology.org/2026.findings-acl.1990/) where evaluators match. Distinguish semantic leakage from the repository's surface checks. |

**Reference sets.** Reuse B0, B2 (standard SFT), B3 (SFT + DPO), P0 (paired SFT), A1, A1-J and CNI-Idem wherever the split and scorer match. A1, A1-J, CNI and CPG are internal methods. A fold-0 CNI result belongs only in a fold-0 comparison. Compare Privasis-Cleaner-4B as the specialist reference and Gemma-4-31B as a larger general system. Flag the shared Gemma judge family. Keep the published-method slot R1 pending until there is a compatible pinned implementation. Do not count unsupported methods as losses or describe an internal ablation as related work.

**Majority target.** Score the validation-selected candidate against each reference separately on the frozen Llama matrix. For QL, RB and PEEP count a directional win for a primary improvement of at least 1 pp and no listed guardrail worsening by more than 1 pp. For PZ require at least 1 pp improvement on one of Any-Leak or Keep with at most 1 pp deterioration on the other. Report the actual delta even when a threshold passes. Aim for **at least three of four datasets, including at least two single-policy datasets**, against A1 and report the same count independently against A1-J and each available external reference. A missing benchmark cannot support a four-dataset claim. Advance to Qwen on the A1 criterion. A stronger average cannot compensate for a privacy regression.

**Uncertainty.** Use 2,000 paired cluster bootstrap resamples with seed 31. Resample QL profiles, PZ documents, RB primary policies and PEEP cases. Recompute nonlinear scores, including RB micro F1, within each draw. Publish raw candidate-minus-reference pp, 95% intervals, denominators and both directions of discordant cases. Lower is better for leakage. Distinguish directional wins from intervals excluding zero. Single-seed intervals capture sampling uncertainty only. Repeatedly inspected splits remain diagnostic. Reserve a fresh, group-disjoint evaluation before making confirmatory claims.

### Results template

Fill separately by backbone and split. Keep the two validation panels separate from historical and held-out comparisons. The first two rows below are **Week 31 Llama references only** on QL reused test, PZ/RB full OOF and PEEP `tdev`. Dashes denote pending runs.

| Method | QL Strict ↑ | JS ↑ | PZ Leak ↓ | Keep ↑ | RB Sec ↑ | Util ↑ | F1 ↑ | PEEP Leak ↓ | Qual ↑ | ATC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| W31 A1 | 54.13 | 85.14 | 23.00 | 82.97 | 65.30 | 50.92 | 57.22 | 24.38 | 60.62 | 46.88 |
| W31 A1-J | 55.50 | 87.50 | 22.67 | 82.63 | 67.14 | 49.93 | 57.27 | 24.38 | 58.75 | 46.88 |
| W32 M0 | — | — | — | — | — | — | — | — | — | — |
| W32 M1 | — | — | — | — | — | — | — | — | — | — |
| W32 M2 | — | — | — | — | — | — | — | — | — | — |

## 8. Implementation handoff

These are planned files. Add Week 32 entry points without changing frozen Week 31 behavior.

| Proposed file | What to implement first |
|---|---|
| `configs/w32_protocol.yaml` | Split manifest, immutable parent config, arm flags, seeds, marker variants, budgets and evaluation rules |
| `scripts/w32_data_and_actions.py` | Adapt `_pack_view` and `build_w31_units`. Export verified per-source labels, paired indexes, event starts, lengths, route targets and pointer indices. |
| `scripts/w32_cpg.py` | Source head, pointer, three-way gate, marker variant classifier, event probability and loss functions |
| `scripts/w32_train_and_decode.py` | Adapt [training and prompt construction](../scripts/w31_train_and_decode.py). Save heads with LoRA. Start with a cached native Transformers decode loop across matched arms. A plain LoRA-only vLLM load omits the gate. |
| `scripts/w32_judge_and_score.py` | Adapt input discovery to Week 32 paths and validation splits. Reuse paired scorers and judge settings. |
| `tests/test_w32_cpg.py` | Phase 0 fixtures, no-future-information checks, fold isolation, branch gradients, marker and decoding parity |

**Minimal run manifest** · One row per unique fit with `run_id, backbone, dataset, fold, seed, arm, init_hash, split_hash, views_hash, use_output_gate, lambda_action, lambda_trans, epochs, expected_views, expected_steps, status`. For the first six rows use `llama8b`, fold `full`, seed 42, datasets `quasileak` and `peep`, and all three arms. Set `use_output_gate=false` only for M0. Give each diagnostic decode a distinct ID pointing back to its parent checkpoint.

**Output contract**

- [ ] Keep checkpoints, predictions and per-token traces private under `runs/w32/<backbone>/<dataset>/<arm>/<fold>/<seed>/`. Save `id, fold, policy_view, sanitized_text, is_empty, truncated, n_gen_tokens` in the Week 31 JSONL format. Store gate traces separately.
- [ ] Write `reports/week32_data/reuse_manifest.csv`, `coverage.csv` and `alignment_audit.csv`. Record matched IDs, run status, fallback counts, source hashes and resource usage.
- [ ] Emit `reports/week32_data/metrics/{validation,main,secondary,paired_deltas,mechanism}.csv` with dataset, split, backbone, arm, fold, seed, sample count and scorer version.
- [ ] Write `reports/week_32_report.md`. Lead with whether the gate changed free generation, whether M2 beat M1, and where privacy or preservation regressed. Report a negative result when warranted. Include the expansion decision and remaining evaluator gaps.
