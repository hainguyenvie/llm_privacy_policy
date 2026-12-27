# Week 33 — Learning Policy Transformations: Main Comparison & Controlled Ablations

**Starting snapshot:** [Week 32 final commit](https://github.com/hainguyenvie/llm_privacy_policy/commit/dd934756158721d0ad9c95c9a0667a3bd05e93dc). See [Week 32 final report](../reports/week_32_report.md), [Qwen3.5 LMC report](../reports/week32_lmc_qwen35_9b_report.md), [W32 protocol](../configs/w32_protocol.yaml), [W31 protocol](../configs/w31_protocol.yaml).

**Decision:** Freeze the one-vector LMC champion and complete a paper-quality in-domain comparison on **all three** main backbones. Demonstrate that learning how policy changes transform actionable representations, and actually using those decisions in the generation path, matters beyond static representation optimization.

**Scope:** All four benchmarks, three backbones, same benchmark-specific splits; no cross-domain experiments, no new architecture search, no inference-time second policy, oracle, extra sanitizer, reranker or external filter for our method. All proposed W33 results are pending. Reuse verified checkpoints/predictions/judge caches first; do not rerun identical work.

## 1. Paper story and hypotheses

1. **Learning policy transformations rather than only policy-conditioned states.** A document can remain identical while the policy changes what information is permitted. A useful representation should change its actionable decision on newly forbidden/permitted spans (KEEP↔HIDE) and remain decision-invariant on unchanged spans. High absolute source classification accuracy alone does not demonstrate this.
2. **Connecting transformations to generation.** A good source decision is not sufficient if the generator ignores it. Intervene selectively in the actual residual stream during prefill, preserving identity for states not selected for masking. Leave the native decoder responsible for fluent rewriting, abstraction and retention.
3. **Privacy–utility trade-off, not blanket suppression.** An erasure-only or fixed representation transformation may reduce leakage while damaging legitimate details, especially under policy reversals. The signed margin supplies selective identity behavior; transformation supervision should improve the placement of the intervention.

| RQ | Hypothesis | Decisive evidence |
|---|---|---|
| RQ1: Policy transformation | Explicit paired delta supervision improves changed-span decisions without harming stable spans. | Clean LMC vs LMC-noTrans, and head+trans vs head-only; QL Strict, flip both-view, stable errors, PEEP leakage/ATC. |
| RQ2: Causal use | Connecting the learned head to the residual stream improves free generation; correct placement matters. | Matched 2×2 trans × mask factorial; same-checkpoint bypass and shuffle. |
| RQ3: Generality | The frozen method is competitive with output-oriented privacy systems, privacy-specific steering, and learned representation interventions on several architectures. | Full-coverage main table, privacy/utility breakdowns and paired uncertainty on Llama, Qwen3.5 and Qwen4. |

Do not claim that prior work never learns transformations: ReFT and GRUN explicitly transform representations. Distinction is **supervising the policy-induced change in source decisions**, together with selective policy-conditioned hidden-state intervention. No claim of formal non-interference, guaranteed privacy, or total information erasure (soft mask, residual/context/cache pathways can retain information).

## 2. Freeze the method and training contract

Current W32 method ID: **LMC-Signed-noDeltaK**, paper label **LMC (Ours)**. Use the existing implementation in [w32_lmc.py](../scripts/w32_lmc.py), [w32_lmc_pilot.py](../scripts/w32_lmc_pilot.py), [w32_cpg.py](../scripts/w32_cpg.py) as source of truth; the earlier CPG protocol and historical LMC docstrings describe older arms, not necessarily champion settings.

Given policy p and document x, use the document-position hidden states h_i at the middle text block. The lightweight bidirectional source head gives a_i = softmax(g(h)_i), with classes KEEP (K), HIDE (H), OTHER (O). Preserve the existing head and its dimensionality (projection 256, one encoder block, four heads, FFN 1024, dropout 0), calibrated empirical-prior initialization (training only), and a learnable hide vector initialized from pretrained [REDACTED] activations.

    m_i = max(0, a_i,H - a_i,K)
    h'_i = (1 - m_i) h_i + m_i e_hide

Freeze delta_keep at **exact zero** and exclude it from the optimizer; no keep tag in the champion. Non-document and padding positions remain untouched. The head and mask run during document prefill only, not cached autoregressive decode. No output vocabulary/pointer gate. One native greedy generation with the common sanitization prompt.

    L = L_Bal-SFT + 0.40 L_src-cal + 0.15 L_trans
    L_trans = span/direction-balanced L1[(a^B - a^A) - (y^B - y^A)]

Use the *exact* W32 paired transition-group implementation: average token errors within spans, then spans within transition type, then average present changed directions and present stable directions with equal mass when both exist. Activate only on valid supported changed pairs; no changed groups means inactive. Report active-pair rate and changed/stable coverage for each dataset; never manufacture policy flips if unsupported. Source CE uses w=(2,2,1), ignoring unaligned tokens. No CR-JEPA, CFPO, CNI oracle, second-pass loss, JS-NI, Lat-NI or idem in the champion.

Retain W32 optimizer and scheduler, LoRA r=16/alpha=32, separate LoRA/head gradient clipping, effective paired views and dataset-specific epochs. Seed 42. Resolve actual LoRA module names, dtype/quantization and trainable parameter counts from W32 run metadata; W32 final report describes q/k/v/o while generic W31/W32 YAML lists extra Qwen projections. **Do not silently inherit the wider Qwen list or assume parity from the report alone.** Freeze a per-backbone resolved list before running and use the identical list for all matched LoRA controls. If old metadata is absent, run a verified matched control rather than claiming apples-to-apples reuse. Log target layer, module list, head dimensions, prior counts, optimizer groups, views hash, LoRA/head initialization fingerprints, revisions and trainable/active inference parameters.

### 2.1 Backbones (all mandatory)

| Backbone | Key | Architecture / intervention | W32 starting status | W33 action |
|---|---|---|---|---|
| Llama-3.1-8B-Instruct | llama8b | 32 text blocks, L16, 4096-d | LMC full results incl. both 5-fold OOF benchmarks | Reuse verified champion/controls; fill related work and clean ablations. |
| Qwen3.5-9B | qwen35_9b | 32 blocks, hybrid Gated DeltaNet + full attention, L16, 4096-d | LMC QL & PEEP full, PZ/RB f0 only | Reuse verified runs and finish OOF f1–f4; run related work + ablations. |
| Qwen4-35B-A3B | qwen4_35b | W31 pinned FP8 sparse/MoE + Hyper-Connections state, 40 blocks, L20; config 8192-d | No W32 LMC full evaluation | Compatibility smoke and full matrix with same frozen mechanism. |

Use the exact pinned checkpoints/tokenizers in W31/W32 (Qwen4 local pinned W28, tokenizer-compat, dedicated qwen4_venv, two GPUs per job as starting allocation). Qwen4: inspect the actual text-block output structure, hyper-connection stream dimensions and dtype; flatten/unflatten only if it preserves the existing residual semantics and a tested round trip. Keep hook one-based at L20. Test wrapper, gradients, cache behavior, quantized PEFT support and equivalence of no-op to native generation. No new GDN/MoE architecture insertion, no backbone-specific tuning of our loss/layer. If the original hook is incompatible, document the compatibility-only change and repeat parity tests; if still blocked mark BLOCKED, do not substitute a different Qwen or invent results.

### 2.2 Benchmarks and fixed evaluation

In-domain, reuse exact W32 prompt, preprocessing, split manifest, views and judge pins. W31 and W32 are anchors, not a license to mix incompatible results.

| Dataset | Fit / evaluation | Main metrics | Required complementary metrics |
|---|---|---|---|
| QuasiLeak (QL) | 800 train pairs, 200 validation, frozen 500 test pairs; Strict eligible 436, JS eligible 296 | Strict ↑, JS ↑ | Suppress ↑, Surface ↑, unchanged KEEP ↑; flip both-view, stable span error, source recalls/FPR |
| Privasis-Zero (PZ), base & smoothed | Same doc-grouped 5-fold OOF, 300 documents | Base hF1 ↑, Smooth hF1 ↑ | Any-Leak ↓ and Keep ↑ for both |
| RedacBench (RB) | Same grouped 5-fold OOF, 514 docs, 69 policy clusters, 8,053 propositions | F1 ↑ | Security ↑, Utility ↑ |
| PEEP | 600 fit pairs, 322 val, tdev 160 | ATC ↑ | Case Leak ↓, Quality ↑, SHARE false-mask ↓ |

PZ/RB: concatenate all five held-out prediction folds and score once with the existing scorer (not unweighted average of folds). Both PZ views must be judged using the same document split. QL/PEEP preserve the existing eligibility and scoring rules. Hold out any validation subset from the *training folds* if baseline calibration needs one, document its group IDs and never fit/tune on the OOF held-out fold. Run the same W32 OSS entailment/remote answerer (gpt-oss-120b TP=2) and swap-consistent Gemma-4-31B-FP8 quality judge, fixed versions/templates/caches. Save each method's raw sanitized output; no output repair, except where a method's native algorithm explicitly requires a documented processing stage.

**Evaluation integrity:** W32 champion selection saw some test/f0 outcomes. W33 comparison is a frozen-method evaluation on previously explored in-domain splits, not a new untouched confirmation. No selection of variants/hyperparameters on any outer-fold/test/tdev metric. Use validation only, freeze each baseline adaptation and tuning rule before test decoding. If a genuinely untouched in-domain holdout is available, designate it and its group manifest before any result inspection; otherwise explicitly report the limitation and avoid calling the reused test confirmatory.

## 3. Main table — only related work and the proposed method

Use identical backbone and input/output task for all trainable/adaptable comparisons (policy, document → sanitized document); no required paired augmentation for native related-work algorithms merely to turn them into ours. Preserve their defining mechanism. Provide each baseline its intended supervision derived exclusively from training material and a defensible train-only/validation-only calibration budget; use the matched protocol where possible. When a baseline is ported to this task, explicitly name it “[adapted]” and describe exactly how. Report native method settings and departures. No invented implementations or comparisons to unrelated binary response/refusal tasks.

| Category | Method | Why include | Implementation requirements |
|---|---|---|---|
| Policy-conditioned sanitization | PROFIT (Findings ACL 2026) | Task-level privacy/utility optimization via filtered supervision | Reproduce its actual candidate/filter/feedback training recipe, train-only candidates; do not relabel old prompted PRF8 as PROFIT. Same base and comparable data budget; disclose if extra teacher calls. |
| Policy-conditioned sanitization | Privasis-Cleaner-4B (ICML 2026) | Dedicated sanitizer, practical off-the-shelf reference | Fixed published model/checkpoint; evaluate once across benchmarks; separate external reference row, not three artificial matched-backbone replicas. Disclose potential training overlap. |
| Privacy-specific inference intervention | REPAIR (Findings EMNLP 2026) | Attention-state intervention for privacy | Start from W17 REPAIR-G implementation if fidelity verified. Preserve head selection and steering logic; calibrate on train/val only. Hybrid/MoE heads require supported attention module mapping; mark unsupported if core mechanism cannot be preserved. |
| Privacy-specific inference intervention | CI-Steering (COLM 2026) | Contextual-integrity steering with policy/context directions | Adapt W17 implementation, train-only directions, val-calibrated strength; preserve contextual conditioning and policy compiler. |
| Privacy-specific inference intervention | PrivGate (ICML 2026) | Latent risk signal triggers explicit privacy reasoning | Keep risk gating and reasoning pipeline, calibration train/val only. Extract final sanitized text according to native output format; report calls/tokens/latency. |
| Learned representation intervention | LoReFT / ReFT (NeurIPS 2024) | Learned low-rank representation transform without explicit policy-delta loss | Use official/native low-rank intervention and a task-adapted document-prefill variant. Native adapter-only baseline and matched A1/LoRA scaffold diagnostic if necessary; clearly distinguish and report trainable parameters. |
| Learned representation intervention | GRUN (Findings ACL 2025) | Closest structural comparator: learned gate + low-rank residual intervention | Preserve native gated low-rank mechanism. Use policy-conditioned document tokens, HIDE vs non-HIDE labels, same layer/attention positions and data where compatible; retain native gate loss, no L_trans. Clearly mark adaptation from forget/retain. |
| Learned representation intervention | LUNAR (NeurIPS 2025) | Learned redirection of representations toward a target state | Preserve redirection mechanism; adapt its target to train-only sanitized/redacted states rather than blanket refusal, and preserve KEEP utility. Report native-vs-adapted differences. |
| **Policy transformation learning** | **LMC (Ours)** | Explicit paired decision change + signed, selective latent intervention | Frozen §2 method. |

### Baseline reference registry (verify official papers, code/versions before implementing)

- PROFIT: https://aclanthology.org/2026.findings-acl.1990/
- Privasis: https://proceedings.mlr.press/v306/kim26az.html
- REPAIR: https://aclanthology.org/2026.findings-emnlp.1540/
- CI-Steering: https://arxiv.org/abs/2604.00209 ; https://colm.eventhosts.cc/Conferences/2026/AcceptedPapers
- PrivGate: https://proceedings.mlr.press/v306/hu26m.html
- LoReFT: https://arxiv.org/abs/2404.03592 ; https://github.com/stanfordnlp/pyreft
- GRUN: https://aclanthology.org/2025.findings-acl.949.pdf
- LUNAR: https://proceedings.neurips.cc/paper_files/paper/2025/hash/3ed6a903be20e1478aa6793f14938091-Abstract-Conference.html

Before committing to results, build a baseline registry with verified paper title/venue, link, code revision or reproduction details, supported backbones, train/validation inputs, policy compiler or span-label mapping, objective, native/matched variant, selection rule, compute, and implementation unit tests. If paper identity/venue or procedure cannot be verified, mark pending and do not present it as a published method.

For inference interventions, report native (instruction backbone) and matched A1 checkpoint application if valid; predeclare the main variant based on faithful method and validation protocol, not test results. For trainable related work train from the same base and same fit access; note if data format or native objective differs, and report fit count/GPU hours. A method lacking valid arbitrary-policy support is NOT_APPLICABLE/UNSUPPORTED rather than coerced into a weaker strawman. Avoid forcing general unlearning methods into a different task without adaptation documentation.

**Moved out of main table:** paired SFT, balanced SFT, head-only, HardMask (ours diagnostic, not an independent published method), previous CR-JEPA/CNI/CFPO, B0/B2/B3. Reuse historical Circuit Breakers, RMU, SimNPO, A1-J and other controls in appendix only when the slices and artifacts match; no mandatory rerun. PERMIT is discussion/optional appendix if faithful nonmonotonic-policy adaptation becomes possible; W17 documented compatibility limitation. Do not pad the paper with weak or unverified baselines.

Table layout: one identical panel per backbone, external checkpoint section once, bold best and underline second-best *per metric* using unrounded values and direction; mark tied ranks together and no rank for missing cells. Distinguish external reference ranking from within-backbone matched ranking. Report QL Strict/JS, PZ base/smooth hF1, RB F1, PEEP ATC, plus privacy/utility submetrics (second panel if wide); 5-metric mean secondary only (QL Strict + two PZ hF1 + RB F1 + PEEP ATC equally weighted). Never rank a full OOF result against f0. Include sample sizes and coverage.

## 4. Ablation table — matched objectives and causal mechanism

Ablation is not a separate search for better architecture. Run all arms on all three backbones and four benchmarks with paired data, identical views/order, LoRA initialization and schedule (same seed), source alignment, decoding/evaluation. Fresh independent fits for modified objectives; reuse exact old arms only if fingerprints match. Matched P0/A1 required even if not main-table rows.

### Table 2A — Component ablation (primary; clean factorial)

| ID / method | Paired data | Bal-SFT | Src CE | Trans | Latent mask | Question |
|---|---|---|---|---|---|---|
| P0 · Paired SFT | ✓ | — | — | — | — | Ordinary training on same paired data |
| A1 · Balanced SFT | ✓ | ✓ | — | — | — | Contribution of decision-balanced objective |
| A2 · A1 + source head | ✓ | ✓ | ✓ | — | — | Does auxiliary state supervision alone help? |
| A3 · A1 + transformation | ✓ | ✓ | ✓ | ✓ | — | Does explicit transformation improve generation without masking? |
| A4 · LMC w/o transformation | ✓ | ✓ | ✓ | — | ✓ | Masking with static source-state supervision |
| A5 · LMC w/o source calibration | ✓ | ✓ | — | ✓ | ✓ | Contribution of direct CE calibration |
| A6 · LMC w/o balanced SFT | ✓ | — | ✓ | ✓ | ✓ | Is balanced generative supervision necessary? |
| **O · LMC (full)** | ✓ | ✓ | ✓ | ✓ | ✓ | Full proposed mechanism |

All ✓ loss coefficients identical to §2. "No source calibration" means λ_src=0, not deleting the source head or removing transformations' own label supervision. "No transformation" means λ_trans=0. For A4 keep delta_keep frozen at exactly zero: historical W32 LMC-Signed-noTrans had trainable delta_keep and **cannot** isolate transformation from the full noDeltaK champion. Refit corrected A4. For A2/A3 retain the same source head and run it on document states, but do not write the intervention to the residual stream, during either training or inference. For A6 use ordinary valid target-token mean SFT, matching paired views, prompt mask, effective batch and schedule; remove only decision balancing. P0/A1 have no head. Do not claim P0→A1 measures the value of paired data; it measures the objective on paired data. Optional paired-data ablation: same method with matched original-policy repetition instead of the augmented view, identical optimizer updates and token budget; separate from core, and disable delta loss if there is no valid change.

**Critical implementation fix:** W32 LMC wrapper currently ties source computation / transformation activation to mask_active. Decouple "compute head probabilities" from "apply residual intervention", retain differentiable probabilities for A2/A3. Ensure A3's valid pair trans loss is nonzero, reaches head and LoRA, A2's CE reaches both, and residual remains exactly unchanged in both train and decode. Inspect training path microbatch / cross-view replay so paired-gradient construction matches W32, not just the helper function. A1 should match the resolved LoRA/data schedule; use W32 qwen A1-Ctrl where verified. Run exact no-op/gradient tests before scheduling.

Factorial core: A2 (no trans/no mask), A3 (trans/no mask), A4 (no trans/mask), O (trans/mask). Primary paired contrasts: O−A4 (trans at mask on), A3−A2 (trans at mask off), A4−A2 and O−A3 (mask conditional on trans), interaction (O−A4)−(A3−A2). Bootstrap these differences on the same examples/clusters, report direction and CI. This separates supervision, use of source decision, and possible synergy. Do not infer synergy only from full-vs-A1. O−A5 and O−A6 assess CE and Bal-SFT; P0 vs A1 vs A2 bridges old methods.

### Table 2B — Selective latent-intervention design

Hold source head, balanced loss, trans loss, prior init, class weights, data and optimizer fixed. Separate trained variants from test-time diagnostics.

| Method / variant | Rule | Fit? | Purpose |
|---|---|---|---|
| Linear soft | m=a_H, delta_keep=0 | Yes | Does suppression depend on subtracting KEEP evidence? |
| Hard latent mask | m=1[a_H>a_K], delta_keep=0 | No, evaluate exact full checkpoint | Discreteness/sensitivity at inference; explicitly not a matched retraining ablation. If training a hard variant later, specify straight-through estimator and label separately. |
| Signed + KEEP vector | m=[a_H−a_K]_+, add [a_K−a_H]_+ delta_keep | Yes | Is a learned permission tag needed? |
| **Signed selective (LMC)** | m=[a_H−a_K]_+, delta_keep=0 | Existing verified full fit | Single-vector proposed mechanism |

Hard latent mask is not the text-space HardMask. Note hard threshold a_H>a_K can select low-confidence OTHER positions; report false-hide rates and treat this as a diagnostic, not a competitor tuned to fail. Old linear variant may have a trainable keep vector; reuse only exact zero-vector configuration. On full coverage, reuse matching signed+KEEP checkpoint(s); otherwise train. A1-J/CNI-Idem comparison optionally in appendix only (historical mechanism, not a required ablation).

### Table 3 — Same-checkpoint intervention diagnostics

Run on all three backbones at least QL and PEEP full evaluation + validation, then PZ/RB across all folds if budget permits (record exact coverage, show f0 separately). No refits, no tuning. For QL apply to both policy views. Use identical input order, lengths, decoding and judges.

| Diagnostic | Change | Interpretation |
|---|---|---|
| Full LMC | Actual learned mask | Reference |
| Bypass | m=0 on same checkpoint | Does generation depend on the mask? |
| Shuffle mask | Permute m within each document over valid document positions only (seed 31; optional seeds 32/33) | Does correct spatial placement matter? Preserve mask histogram/count; no padding. |
| Explicit HardMask | Same trained source head, explicit text redaction with a_H>a_K and a_H>0.5 (or exact W32 predeclared rule) | Tests extract-then-redact vs internal generation, not independent related work or pure mask ablation. Document exact span reconstruction, whether any second decode occurs, and distinguish latency. |
| Optional oracle mask | Ground-truth spans, no deployment claim | Mechanistic upper reference, never rank as deployable baseline. |

Repeat bypass/shuffle for A4 (noTrans) on QL/PEEP to test whether transformation training changes mask reliance. Use paired differences, changed-text counts, rescued/broken cases, marker/token repetition, leak/retention metrics. A causal effect here concerns this intervention, not proof that all representations learned privacy or that information is irrecoverable.

### Table 4 — Decision transformation diagnostics

On valid aligned held-out pairs, report source K/H balanced accuracy, per-class recall, flip both-view accuracy (K→H and H→K separately), stable span error (K→K and H→H separately), absolute decision accuracy versus delta L1, KEEP/OTHER false-hide, effective mask magnitude by transition type. Report denominators and inactive-pair fraction. Evaluate A2/A3/A4/O plus A5 where applicable, no oracle labels used to choose generated text. QL is key because it has actual counterfactual policy changes; report other datasets only when aligned pairs support them. Visualize decisions on the same document under two policies, no cherry-picking: deterministic aggregate strata plus fixed representative wins and failures.

## 5. Execution plan, reuse and compute priority

The final target is the **three-backbone complete matrix**, not just Llama/f0. Fit unit = (backbone, dataset, method, fold, seed); one QL + one PEEP + 5 PZ + 5 RB = 12 potential fits for one method on one backbone. PZ base/smooth are evaluations of the same fold fit, not independent extra training. Seven matched related-work methods plus LMC = up to 288 method/fold/backbone units before counting native inference-only methods (zero fitting where appropriate) and verified reuse. Seven extra component ablations = up to 252 units; two extra trained mask designs = up to 72 units. External specialist and same-checkpoint diagnostics do not require per-backbone training. These are capacity ceilings, not new-job estimates. Use reuse and preflight aggressively to avoid burning compute.

| Stage | Priority | Run / exit criterion |
|---|---|---|
| W33-0 | P0 | Build immutable protocol/registry and artifact inventory, verify model/tokenizer revisions, splits, labels, raw predictions/caches, run config and checksums. Resolve actual adapter scope; generate exact job manifest. Implement/tests for clean component switches and baseline fidelity. |
| W33-1 | P0 | Llama validate corrected A4 and factorial arms on QL + PEEP; verify training/gradient and decode parity, replay W32 LMC. Simultaneously smoke Qwen3.5 and Qwen4 (including real Qwen4 L20 hook). Lock all knobs on val/training only. |
| W33-2 | P0 | Champion + P0/A1 on all full datasets: reuse Llama 12 folds and Qwen3.5 four existing fits if matched; finish Qwen3.5 8 missing OOF fits and Qwen4 12 fits after smoke. Complete P0/A1 gaps. Produce preliminary coverage with no f0/full mixing. |
| W33-3 | P0 | Prioritize GRUN and LoReFT (closest), then privacy steering REPAIR/CI-Steering/PrivGate, PROFIT and LUNAR. Validate each method contract, use QL/PEEP plus train-fold checks for feasibility, expand to full OOF on all backbones. Include fixed Privasis reference. |
| W33-4 | P0 | Complete core factorial A2/A3/A4/O across all benchmarks and three backbones, plus A5/A6, source diagnostics, same-checkpoint bypass/shuffle and explicit HardMask. Parallelize independent model/fold fits. |
| W33-5 | P1 | Complete mask design variants on all backbones/datasets, deeper diagnostics on full PZ/RB, optional robustness seeds (43/44) for O/A4 and best close comparator on key QL/PEEP cells. If budget limited, report incomplete P1 coverage without suppressing contrary findings. |
| W33-6 | P0 | Run frozen scoring, cluster bootstrap, plots and main/ablation tables with coverage and audit. Audit shared judge data/thresholds, unmatched artifacts and leakage; write final report. |

Stages order is compute scheduling, not test-driven stopping. A poor validation or test result is not grounds to skip an otherwise valid baseline. Stop only for a documented feasibility/fidelity/technical issue, unresolved split mismatch, nonfinite loss, output contract failure or missing data. If compute limited, prioritize full champion/control, QL/PEEP full matched comparisons and then OOF all folds before adding secondary variants; mark pending and give honest coverage for every cell. Do not tune our method to beat a related method. Report mixed outcomes.

### Reuse ledger and run isolation

Use W31/W32 existing artifacts, especially Llama champion full matrix and Qwen3.5 f0 and matched A1 controls (see reports). No reuse on mere arm name. Match backbone revision/tokenizer, module targets, training split/group IDs, policy views and alignment hash, native-balanced objective/code version, loss coefficients, init and seed, decode backend/prompt/greedy/cap, scorer/judge versions and full case IDs. If adapter matches but predictions do not, DECODE_GAP; if predictions match but judges differ, JUDGE_GAP; otherwise TRAIN_GAP. If no access to prior checkpoint but raw scored predictions satisfy the contract, reuse scores/predictions only and retrain solely for diagnostics requiring weights. Don't overwrite W31/W32 runs. Cache by output+judge+configuration hash.

Before launching large jobs, implement and check in proposed artifacts:

- configs/w33_protocol.yaml: resolved backbone, run arms, frozen references, splits, hashes, tuning budgets.
- scripts/w33_*: reuse audit, component runner, baseline implementations/ports, scheduler, shared judge/score and report builder (reuse W32 helpers rather than duplicating old code).
- tests/test_w33_*: loss switches, pair gradients, Qwen4 layout, prefill/decode/no-op parity, mask shuffle preserving histogram, zero delta_keep, split isolation, output format, OOF aggregation and ranking/ties.
- runs/w33/{backbone}/{dataset}/{method}/{fold}/{seed}/ with immutable manifests, checkpoints/logs/predictions; judge artifacts separately; no stale W32 write targets.
- reports/week33_data/{baseline_registry.csv,job_manifest.csv,reuse_manifest.csv,coverage.csv,main.csv,ablation_components.csv,ablation_mask.csv,causal.csv,source_transform.csv,paired_deltas.csv,compute.csv,plots/}.
- reports/week_33_report.md: final paper-ready results and limitations, links to raw artifacts.

First validate source head and mask-off parity in unit tests, then small real-GPU smoke on all backbones (one mini-step and short generate; test seed reproducibility, cached and batched output consistency; source labels only in training and auditing, no gold spans in inference). Qwen4 uses its separate environment as pinned in W31; detect text-block state/shape and layer count rather than blindly hooking an enclosing vision/MoE module. For baseline attention interventions avoid applying full-attention logic to DeltaNet; explicit supported modules only. Record GPU hours, trainable parameters, auxiliary parameters, inference passes/tokens/latency, memory peak and implementation caveats. Release idle GPUs; reserve evaluator TP=2 separately.

## 6. Statistical reporting and deliverables

- Freeze code, metrics and selection rules before scoring. Primary seed 42; paired cluster bootstrap 2,000 resamples seed 31, 95% interval: QL profile_id, PZ doc_id (base and smooth together), RB primary_policy_id, PEEP doc_id. Resample same units and recompute nonlinear metrics for contrasts/interaction. Report effect in pp with interval and counts; do not conflate test sampling with training seed variation. Treat multiple secondary endpoints as descriptive; no blanket significance based on five-metric mean. Where robustness seeds run, report variability separately.
- Main table: three backbone panels, external reference separate, all official full splits, bold best and underline second; both privacy and utility visible. Use coverage labels: COMPLETE, PENDING, TRAIN_GAP, DECODE_GAP, JUDGE_GAP, UNSUPPORTED, BLOCKED, NOT_APPLICABLE. No aggregate score for missing primary metrics.
- Component ablation: one table per backbone with same row order. Show primary outputs, source transformations, factorial contrasts and CIs. Separate Table 2B (design) and Table 3 (causal, same checkpoint); explicitly label hard mask inference-only.
- Plots: three-backbone privacy–utility panels, grouped Strict and ATC deltas, flip/stable performance versus free generation, factorial interaction with cluster-bootstrap CI, mask/bypass/shuffle per backbone; do not chart f0 and full in the same ranking.
- Honest claim criteria: evidence for RQ1 requires clean delta contrast on changed-span/paired policy metrics with retention tracked, RQ2 requires matched train-time and inference-time interventions, RQ3 requires competition across full splits and all backbones, not only improved average. If absolute source accuracy already saturates, use delta accuracy and causal generation contrasts to assess the gap. If no stable/retention benefit or gains are model-specific, narrow the claim. Report losses (e.g., W32 Qwen3.5 JS/surface and RB f0 utility) alongside wins.
- Final checklist: (1) validated champion parity and noTrans switch; (2) full in-domain champion and matched controls on three backbones; (3) verified related work registry and main table with coverage; (4) component/design/causal ablations, source diagnostics; (5) code/configs/splits/raw outputs and reproducible report; (6) inference cost and evaluation limitations.

**End-of-week decision:** Do not redesign LMC solely to win every metric. Decide whether evidence supports the paper's central claim ("learn policy transformations, not just policy-conditioned decisions, and use them to control generation"). If supported, proceed to write. If weak, identify the exact RQ, dataset/model and failure mode before any further method changes.
