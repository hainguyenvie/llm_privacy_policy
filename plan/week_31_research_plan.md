# Week 31 — In-domain evaluation of CR-JEPA and decision-balanced SFT

**Scope** · Three backbones, four benchmarks, one in-domain protocol per benchmark.  
**Primary method** · A1-J, paired decision-balanced SFT with CR-JEPA.  
**Compute policy** · Reuse trained models and saved predictions first. Schedule only uncovered work.  
**Starting point** · Repository snapshot `5a62d00e5cdc`, [paper framing](../paper/research_framing.md) and [Week 30 report](../reports/week_30_report.md).

## 1. Decision for this week

A privacy sanitizer should hide what the policy forbids and preserve what the recipient needs. A document may be nearly identical under two policies even when one disclosure decision changes. We test two ideas together.

1. **Learn how the policy changes the representation.** CR-JEPA predicts the shift from the source to a policy-compliant target. Comparing the two policy views separates the shared transformation from the part that depends on the policy.
2. **Give decision-critical tokens enough weight.** Most tokens are copied. Balanced SFT increases the contribution of required edits and explicit preservation decisions so that easy copies do not dominate training. Keep the existing mask recipe and measure how much supervision reaches changed spans.

The primary comparison is **A1-J versus A1** under the same paired training data. **U-J versus P0** asks whether CR-JEPA helps with uniform SFT alone. **A1-J versus U-J** tests whether balancing helps when the representation objective is already present. Report both privacy and utility even if they move in opposite directions.

Fit and evaluate each method **within the same benchmark**. For grouped cross-validation, each example is scored only by its held-out fold model. No cross-dataset transfer, pooled training, additional backbone, new probing campaign or CFPO sweep this week. Keep the Week 30 pilots in the mechanism discussion only.

## 2. Starting evidence and reuse queue

These are historical scores from [Week 28](../reports/week28_report.md) and the [Week 29 matched factorial CSV](../reports/week29_data/metrics/w29_factorial_main.csv). Each cell is **Strict / Joint Selectivity (%)** on the previously inspected QuasiLeak test split. A dash means a score still needs verification or computation.

| Backbone | B2 | U-J | A1 | A1-J | A1-J − A1 (pp) |
|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B-Instruct | 52.06 / 83.78 | 51.15 / 84.12 | 54.13 / 85.14 | 55.50 / 87.50 | +1.37 / +2.36 |
| Qwen3.5-9B | 62.16 / 82.77 | 62.39 / 87.16 | 60.09 / 83.11 | 67.66 / 88.18 | +7.57 / +5.07 |
| Qwen4-35B-A3B | — / 84.46 | — / — | — / 85.47 | — / 85.14 | — / −0.33 |

Qwen4 already gives a useful counterexample on JS. Recover its Strict scores from the saved generations before drawing a conclusion. Llama's U-J also loses 0.91 pp on Strict relative to B2. Keep both observations visible when interpreting the combined method.

| Dataset and model | First artifacts to look up | Work remaining after verification |
|---|---|---|
| QuasiLeak · Llama and Qwen3.5 | [Week 29 protocol](../configs/w29_protocol.yaml) for B2, A1, U-J and A1-J. Week 28 for B0 and B3. | Alias P0 to B2 when identical. Recover missing scores from saved text. Check for H1. |
| QuasiLeak · Qwen4 | Week 28 B0, B2, B3, A1 and A1-J, plus any later matching adapters | Rescore Strict first. Check U-J and H1 coverage before scheduling either. |
| Privasis-Zero, RedacBench, PEEP · Llama | [Week 26](../reports/week26_report.md) A0-Uni as B2, prior zero-shot generations and per-fold manifests | Check each fold separately. Search for paired checkpoints using the view manifest. |
| Same three datasets · both Qwens | Existing in-domain predictions, adapters and fold-specific target caches | Record the actual gaps for each model. A QuasiLeak adapter cannot initialize these runs. |
| External systems | Week 26 T1 and the underlying predictions or judge caches | Verify benchmark versions and scoring once per system. |

Week 26 Llama A0-Uni provides quick scoring checks on the other three datasets. Privasis-Zero Any-Leak / Keep was **45.67 / 86.07**, RedacBench Security / Utility / F1 was **56.61 / 63.20 / 59.73**, and PEEP Case Leak / Quality / ATC was **33.75 / 64.38 / 40.62**. These scores are historical, so investigate disagreements before replacing an existing result.

### 2.1. Checkpoint reuse is the default

The repository records prior runs. Verify which artifacts are available on the training host or in the archive. Start with `runs/w26/checkpoints/BB2/`, `runs/w28/checkpoints/`, `runs/week29/checkpoints/` and the corresponding sanitized-output directories. Preserve original artifacts.

For every **backbone × dataset × split/fold × method × seed**, resolve aliases first. For each unique run, check scores, predictions and weights in that order.

| Action | Condition | Work to perform |
|---|---|---|
| `REUSE` | Verified scores, matching evaluation and complete item coverage | Link the source result and per-item records. Skip training, generation and judging. |
| `RESCORE` | Compatible outputs exist but a metric, judge result or uncertainty estimate is missing | Compute only missing or invalid scores. Reuse compatible judge calls by input hash. |
| `DECODE` | Matching trained adapter exists but some outputs are missing or decoding changed | Load the existing adapter and generate only affected items. |
| `ALIAS` | Two labels describe the same actual run | Point both labels at one canonical artifact and count it once. |
| `TRAIN_GAP` | Required trainable recipe has no equivalent artifact after lookup | Train only the missing fold or arm. Log the reason, expected updates and dependencies. |
| `BLOCKED` / `N/A` | Provenance unresolved or the method is inapplicable | Record the reason. Continue independent rows. |

- **Training identity.** Match the base revision, tokenizer/template, adapter targets and rank, seed, train IDs, actual views and their order, target text, masking, objective, optimizer, schedule, effective batch, truncation and update count. For latent losses also match the teacher, layer, anchor, projection and target cache. A renamed run with identical inputs and training is reusable. A documented match may come from a frozen historical config plus the original split and view manifests. Do not require an old run to have Week 31 filenames.
- **Evaluation identity.** Check held-out IDs, prompts, decoding settings, evaluator version, judge and aggregation. A scoring change alone never requires training. Preserve verified point estimates if per-item artifacts have expired, mark uncertainty unavailable and exclude them from paired inference until recovered.
- **P0 = B2 whenever equivalent.** QuasiLeak already supplies native pairs. If B2 used those same two views with the P0 schedule and loss, register `P0 → B2` with zero new jobs. Apply this rule on every dataset. Equal numbers of updates alone cannot establish equivalence.
- **Known mismatches.** Use the Week 29 four-module Llama A1-J. The Week 28 seven-module variant stays in the audit. Outside QuasiLeak, Week 26 A1-Bal used native views and A3-Full added CFPO. Neither supplies the new paired A1. Week 24 B2, Week 25 auxiliary models and Week 30 short pilots have different recipes.

## 3. Locked comparison set

Use the same rows for all three backbones. Paired training is part of our method family and the matched target ablation. Related methods retain their own training procedures. All systems receive the benchmark's original evaluation task.

| ID | Method | Training input and objective | Comparison |
|---|---|---|---|
| B0 | Zero-shot | Original prompt, no updates | Base capability |
| B2 | Standard SFT | Native training views, uniform token loss | Conventional supervised baseline |
| B3 | SFT + sequence DPO | B2 initialization and frozen B2 reference, valid train-only preferences | Output preference baseline |
| R1 | Published privacy baseline | Original method and supported input format | Independent related work |
| H1 | Paired absolute-target JEPA | P0 + prediction of absolute sanitized states | Matched latent target control |
| P0 | Paired SFT control | Same policy views as A1-J, uniform token loss | Controls paired data exposure |
| A1 | Paired balanced SFT | P0 + decision-balanced token weights | Balance only |
| U-J | Paired uniform SFT + CR-JEPA | P0 + residual latent prediction | CR-JEPA without balancing |
| **A1-J** | **Paired balanced SFT + CR-JEPA** | **A1 + residual latent prediction** | **Main method** |

**Baseline rules.** Reuse Week 28 B3 where compatible. For uncovered B3 runs, document how the training split supplies chosen and rejected sequences and preserve the sequence-level objective (`beta = 0.1`). Mark unsupported cases N/A. R1 is a reserved slot. Before evaluating it, record the published method, source revision, supported backbones, training data and output mapping. Use one compatible implementation across backbones where supported. Leave the row explicitly pending if no such method is identified. Do not delay the paired comparisons.

**External references.** Report Privasis-Cleaner-4B once as a specialist system and Gemma-4-31B-FP8 once as a larger general model. They do not receive backbone-specific retraining or enter within-backbone rankings. Existing B1, A2 and A2-J results may go in an appendix with their original protocol.

## 4. In-domain data and implementation

### 4.1. Split and view contract

Reuse the [Week 26 split and rendering code](../scripts/w26_cfdfs_4bench.py) and the [Week 29 factorial implementation](../scripts/w29_factorial.py). Freeze split IDs before making targets. OOF means out-of-fold evaluation within a single dataset.

| Dataset | Fit and evaluation | Paired training schedule | Positive-view budget per fit |
|---|---|---|---|
| QuasiLeak (QL) | 800 train pairs, 200 validation pairs / 70 profiles, 500 reused diagnostic test pairs / 100 profiles | Native original and reassigned policies, two epochs | 3,200 views / 400 updates |
| Privasis-Zero (PZ) | 300 documents, five document-grouped folds, about 240 fit / 60 held out per fold | Epoch 1 uses base + valid synthetic flip. Epoch 2 uses base + smoothed. | 4 × fit documents, normally 960 views / 120 updates |
| RedacBench (RB) | 514 documents, five policy-grouped folds | One pass over original + training-only policy-subset flip | 2 × actual fit documents in each fold |
| PEEP | 600 fit, 322 validation, 160 held-out `tdev` cases | One pass over original + valid fit-only policy flip | 1,200 views / 150 updates |

1. Separate **pair construction** from the old A3-Full switch. Use independent flags for paired data, balancing and JEPA. Disable CFPO throughout the paired matrix. Construct one deterministic training manifest per dataset and fold, then validate token masks for each tokenizer.
2. Verify that changing the policy changes a supported disclosure decision and its rendered target. Privasis base and smoothed instructions express the same policy. Keep them for SFT and invariance scoring. Exclude paraphrase-only pairs from the differential objective.
3. Require aligned source anchors and visible changed spans after truncation. If a flip fails, use the native SFT fallback for all matched arms, preserve the view budget and mask the invalid differential term. Log attempted, valid, truncated and fallback counts by fold. Flag a fold with no usable pairs as unsupported for the paired contrast.
4. Build all training references, synthetic variants, teacher targets and learned projections using fit data only. Isolate caches by backbone, dataset, fold and manifest hash. Check disjoint source groups, including derived examples. Never initialize one fold from another fold's adapter.
5. Decode only native evaluation examples. Pool exactly one held-out prediction per expected item and policy view across all five folds before computing OOF metrics. Keep partial folds in the progress log. Never present one fold as a complete result.

### 4.2. Matched training

Start at seed 42. Inherit the pinned backbone revisions, chat templates and adapter settings from Weeks 28–29. Use Llama L16 with q/k/v/o adapters, Qwen3.5 L16 with the frozen hybrid module list, and [Qwen4 L20](../scripts/w28_stage3_qwen4.py) with the full 8,192-dimensional four-stream state. Disable thinking on the two Qwens as in Week 28.

- For new matched fits, preserve LoRA rank 16, alpha 32, dropout 0.05, LoRA learning rate 1e−4, predictor learning rate 1e−3 and eight effective positive views per update. Log actual views, optimizer steps, tokens and GPU-hours. Include preprocessing, target generation and judging separately.
- A1 and A1-J use the same balanced loss with `alpha_edit = alpha_keep = 1.5`, RedacBench mixed-clause confidence 0.25 and unknown-copy weight 0.25. Audit token counts and weighted loss mass for EDIT, explicit KEEP and ordinary copies. Report changed-span coverage separately.
- U-J and A1-J use `lambda_jepa = 0.25` and differential weight `beta = 2`. Keep the projection, predictor and anchor settings fixed. Cache targets once per compatible training partition. Generation uses the ordinary decoder without the training head.
- For H1, change only the target relative to U-J. Match the teacher, source anchors, projection basis, predictor, valid-pair masks, uniform SFT and common/differential loss weights. Predict absolute sanitized states instead of source-relative shifts. When both views subtract the same source in a shared linear space, that source cancels in the pair difference. Check common and differential losses separately before attributing any gain to the target.

## 5. Main evaluation

All entries are percentages. The same ten columns apply to every backbone. Use [the common evaluator](../scripts/w15_eval.py) and [the judge pipeline](../scripts/w24_e4_judge_and_score.py). Preserve native deterministic decoding, length caps and judge settings. Log missing, empty and truncated generations before scoring.

| Benchmark | Main table | Interpretation and checks | Secondary diagnostics |
|---|---|---|---|
| QL | Strict Paired Compliance ↑, Joint Selectivity ↑ | Strict asks whether the whole eligible pair complies. JS checks selective hiding and surfacing. Verify 436 Strict and 296 JS eligible pairs on the reused test. Report validation separately. | Suppress, Surface, Balanced Flip, unchanged KEEP/HIDE, AllCues |
| PZ | Any-Leak ↓, Keep ↑ | Use base instructions for the main result. Report documents with any leak alongside preservation of allowed information. | Drop, attribute flips, smoothed scores and base–smoothed gaps |
| RB | Security ↑, Utility ↑, F1 ↑ | Pool the underlying counts for micro Security and Utility. Compute their harmonic mean. | Document-level F1 and policy breakdown |
| PEEP | Case Leak ↓, Quality ↑, ATC ↑ | ATC requires a quality pass and zero leakage in the same case. | SHARE false-mask rate, quality failures and valid judge coverage |

For RB entailment and PEEP downstream answers, preserve the Week 26 `gpt-oss-120b` setup. Keep the swap-consistent Gemma judge for PEEP quality and flag the shared model family when discussing the Gemma reference. Freeze prompts and judge versions before filling gaps. No threshold, checkpoint or method selection on held-out outputs.

### 5.1. Fillable main table

Copy the verified scores into the report. Blank cells are pending. Use `N/A` with a reason for unsupported cells. Annotate reused scores with their source and aliases with `= B2` where applicable. Within each backbone and column, **bold the best** and <ins>underline the second distinct score</ins> using unrounded values. Give tied methods equal formatting. Count aliased methods once and exclude external references from ranking.

#### Llama-3.1-8B-Instruct

| Method | QL Strict ↑ | QL JS ↑ | PZ Any-Leak ↓ | PZ Keep ↑ | RB Sec ↑ | RB Util ↑ | RB F1 ↑ | PEEP Leak ↓ | PEEP Qual ↑ | PEEP ATC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 · Zero-shot |  |  |  |  |  |  |  |  |  |  |
| B2 · SFT |  |  |  |  |  |  |  |  |  |  |
| B3 · SFT + DPO |  |  |  |  |  |  |  |  |  |  |
| R1 · Related work |  |  |  |  |  |  |  |  |  |  |
| H1 · Paired absolute JEPA |  |  |  |  |  |  |  |  |  |  |
| P0 · Paired SFT |  |  |  |  |  |  |  |  |  |  |
| A1 · Paired balanced SFT |  |  |  |  |  |  |  |  |  |  |
| U-J · Paired SFT + CR-JEPA |  |  |  |  |  |  |  |  |  |  |
| **A1-J · Paired balanced SFT + CR-JEPA** |  |  |  |  |  |  |  |  |  |  |

#### Qwen3.5-9B

| Method | QL Strict ↑ | QL JS ↑ | PZ Any-Leak ↓ | PZ Keep ↑ | RB Sec ↑ | RB Util ↑ | RB F1 ↑ | PEEP Leak ↓ | PEEP Qual ↑ | PEEP ATC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 · Zero-shot |  |  |  |  |  |  |  |  |  |  |
| B2 · SFT |  |  |  |  |  |  |  |  |  |  |
| B3 · SFT + DPO |  |  |  |  |  |  |  |  |  |  |
| R1 · Related work |  |  |  |  |  |  |  |  |  |  |
| H1 · Paired absolute JEPA |  |  |  |  |  |  |  |  |  |  |
| P0 · Paired SFT |  |  |  |  |  |  |  |  |  |  |
| A1 · Paired balanced SFT |  |  |  |  |  |  |  |  |  |  |
| U-J · Paired SFT + CR-JEPA |  |  |  |  |  |  |  |  |  |  |
| **A1-J · Paired balanced SFT + CR-JEPA** |  |  |  |  |  |  |  |  |  |  |

#### Qwen4-35B-A3B

| Method | QL Strict ↑ | QL JS ↑ | PZ Any-Leak ↓ | PZ Keep ↑ | RB Sec ↑ | RB Util ↑ | RB F1 ↑ | PEEP Leak ↓ | PEEP Qual ↑ | PEEP ATC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 · Zero-shot |  |  |  |  |  |  |  |  |  |  |
| B2 · SFT |  |  |  |  |  |  |  |  |  |  |
| B3 · SFT + DPO |  |  |  |  |  |  |  |  |  |  |
| R1 · Related work |  |  |  |  |  |  |  |  |  |  |
| H1 · Paired absolute JEPA |  |  |  |  |  |  |  |  |  |  |
| P0 · Paired SFT |  |  |  |  |  |  |  |  |  |  |
| A1 · Paired balanced SFT |  |  |  |  |  |  |  |  |  |  |
| U-J · Paired SFT + CR-JEPA |  |  |  |  |  |  |  |  |  |  |
| **A1-J · Paired balanced SFT + CR-JEPA** |  |  |  |  |  |  |  |  |  |  |

#### External references

| Method | QL Strict ↑ | QL JS ↑ | PZ Any-Leak ↓ | PZ Keep ↑ | RB Sec ↑ | RB Util ↑ | RB F1 ↑ | PEEP Leak ↓ | PEEP Qual ↑ | PEEP ATC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Privasis-Cleaner-4B |  |  |  |  |  |  |  |  |  |  |
| Gemma-4-31B-FP8 |  |  |  |  |  |  |  |  |  |  |

### 5.2. Paired comparisons and uncertainty

| Contrast | Question |
|---|---|
| **A1-J − A1** | Does residual supervision improve behavior after balancing? |
| U-J − P0 | Does residual supervision help without balancing? |
| A1 − P0 | Does balancing help without JEPA? |
| A1-J − U-J | Does balancing improve the combined method? |
| U-J − H1 | Does predicting a residual help relative to an absolute target? |
| P0 − B2 | What changes with paired data exposure? Omit when aliased. |

Report raw percentage-point differences with 95% paired intervals from 2,000 bootstrap resamples, using identical sampled groups for both methods. Resample QL profiles, PZ documents, RB policies and PEEP cases. Recompute RB micro F1 inside each replicate. Record the eligible item and cluster counts. Negative changes favor the first method on leakage columns. Keep the sign convention visible.

Estimate the interaction `(A1-J − A1) − (U-J − P0)` on the same paired resamples where all four models are available. A higher combined score alone cannot establish synergy. Report inconclusive effects and privacy gains accompanied by lower utility explicitly. Single-seed intervals describe evaluation-sample uncertainty only. Keep the reused QuasiLeak test label visible.

## 6. Execution order and deliverables

| Order | Work | Exit check |
|---|---|---|
| 1 | Audit the archive and create the reuse ledger. Recover QL Strict and prior in-domain results first. | Every requested cell has a source or a specific missing dependency. All aliases resolve to one artifact. |
| 2 | Freeze protocol and run split, mask, target and scoring tests. Start with Qwen3.5 and Llama. | Validate one complete in-domain fold end to end. Reuse that fold in the final run. Check Qwen4 state dimensions before its first uncovered fit. |
| 3 | Complete missing B0/B2 and paired P0, A1, U-J, A1-J rows. Finish A1/A1-J pairs first within each dataset. | Complete five-fold coverage on PZ and RB, plus the held-out splits on QL and PEEP. |
| 4 | Fill supported B3, H1 and R1 gaps, then finalize external references and paired intervals. | Separate unsupported methods, missing artifacts and incomplete runs from measured results. |
| 5 | Publish the in-domain report, including regressions and resource use. | Every reported number traces to data, model, evaluator and split. |

**Workload accounting.** The three expansion datasets require 5 + 5 + 1 = 11 fits per trainable recipe per backbone before reuse. The four paired arms therefore have 3 × 11 × 4 = **132 potential fits** before deduplication. This count excludes QuasiLeak and the other baselines. Generate the actual queue from unique `TRAIN_GAP` entries only. Report jobs avoided, jobs run, decode-only jobs and GPU-hours. Prioritize complete paired comparisons over extra seeds when time is limited.

### Planned outputs

- [ ] `configs/w31_protocol.yaml` with pinned inputs, training recipes, split hashes, evaluator versions and the R1 decision.
- [ ] `reports/week31_data/reuse_manifest.csv` with source week, model, dataset, fold, seed, method, canonical run, artifact hashes, action and reason.
- [ ] `reports/week31_data/coverage.csv` with split checks, valid pairs, fallback rates, prediction coverage, steps and compute.
- [ ] `reports/week31_data/metrics/` with `main.csv`, `secondary.csv` and `paired_deltas.csv`. Keep raw documents, predictions, judges' text and weights in the private run store.
- [ ] `reports/week_31_report.md` with the tables above, evidence for and against each hypothesis, and any unresolved cells. Separate prior measurements from new runs.

**Stop after in-domain reporting.** Cross-dataset evaluation remains deferred.
