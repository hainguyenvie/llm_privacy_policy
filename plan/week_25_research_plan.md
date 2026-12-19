# Week 25 Research Plan — Internal Counterfactual Residual JEPA for Policy-Conditioned Sanitization

**Status:** Proposed protocol; not executed.  
**Working method name:** CR-JEPA (Counterfactual Residual JEPA).  
**Execution contract:** Run E0 first. If E0 passes, train only M0 and M3 on QuasiLeak, seed 42. Stop for review after the validation results and causal interventions. All later arms require a new decision; do not launch them automatically.  
**Primary question:** Does predicting policy-induced latent transformations improve actual sanitized text beyond a parameter-matched SFT model?

## 1. Motivation and scope

Task: given a raw document `x` and a natural-language privacy policy `p`, generate a sanitized document `y` that protects prohibited information and retains permitted information. The output may mask, abstract, paraphrase, or rewrite. The inference path must be one native LLM invocation (one prefill plus autoregressive decoding), with no external detector, explicit span extraction, policy parser, textual privacy plan, additional LLM call, gold annotation, or reference document. Ordinary tokenization and internal pooling are allowed. Training-only annotations and paired policies are allowed.

### 1.1 Evidence motivating the design

| Evidence | Implication |
|---|---|
| W19–W23: factorized applicability/action and relative displacement are useful in selected representation experiments; W23 automatic localization leaves substantial end-to-end headroom. | Learn policy-sensitive transformations internally; do not restore the explicit span pipeline. |
| W24 external QuasiLeak A1 validation SmoothL1 0.4250 vs zero-target 0.4104 and identity 0.0341. | Absolute source-aligned target prediction may be dominated by unchanged content; audit rather than assume. |
| W24 internal B2 on QuasiLeak: predicted/target variance 0.042/0.955, effective rank 38.3/243.2, cosine 0.2110. | Severe variance attenuation; test whether the new target is predictable and policy-sensitive. |
| W24 internal relative-position bins divide reference text independently; edits may shift correspondence. | Use shared source-derived anchors and explicitly audit alignment. |
| W24 B2 vs B2-noJEPA: +2.03 pp Joint Selectivity, 95% CI [0.00, 4.39]; vs B2-shuffle: +0.68 pp, CI [-1.97, 3.31]. | No conclusive isolated JEPA benefit. A matched no-JEPA control and later target-shuffle control are mandatory. |
| W24 B2 gate 0.0141 on QuasiLeak. | Measure actual injection norm and causal effects, not gate scalar alone. |
| W24 B0 SFT substantially improves QuasiLeak and PEEP versus N0, but privacy trade-offs remain. | Retain strong output-only SFT and evaluate both privacy and utility. |

Source: `reports/week23_report.md` (T2, T9) and `reports/week24_report.md` (T1–T5, T7); code: `scripts/w24_common.py`, `scripts/w24_cache_targets_and_context.py`, `scripts/w24_train_internal.py`. Historical results are diagnostic references, not fresh confirmatory evidence.

## 2. Research hypotheses

| ID | Falsifiable hypothesis | Required evidence |
|---|---|---|
| H1 | A shared-anchor residual target carries predictable policy-specific information. | Held-out validation displacement prediction beats zero/mean/policy-blind controls and passes alignment audit. |
| H2 | Emphasizing the counterfactual component improves end-to-end responsiveness without material loss of retention. | M3 vs M0 on matched validation outputs. |
| H3 | Predicted latent content influences native decoding in a policy-specific way. | Correct vs zero and wrong-policy latent interventions with identical input. |
| H4 (deferred) | The benefit is specific to correctly aligned residual/counterfactual prediction rather than capacity, extra loss, or generic regularization. | M1, M2, M3-shuffle and beta=1 controls, independent seeds and fresh evaluation. |

The contribution is a hypothesis, not an established result. Residual prediction alone is an algebraic reparameterization under an unrestricted predictor; the proposed inductive bias comes from shared source anchors, explicit counterfactual weighting, and the internal intervention. No formal privacy guarantee or guaranteed baseline improvement is claimed.

## 3. Method

### 3.1 One internal architecture

```text
Raw document + raw policy
           |
Native LLM lower layers (LoRA)
           |
K source-anchored query states + contextual prefix states
           |
Small internal predictor -> predicted residual R_hat
           |
Bounded, normalized residual injection at query states
           |
Native LLM upper layers + autoregressive decoder
           |
Sanitized document
```

Reuse BB2 Llama-3.1-8B-Instruct at the W24 pinned revision; L16, LoRA rank 16, K=16 slots, predictor width 256 / 2 blocks. Preserve the native chat template, output-only SFT, and the W24 generation budget. The internal predictor sees only prefix states, never teacher-forced answer tokens. It executes once per prefill. The reference encoder and latent target cache are offline training infrastructure only.

### 3.2 Shared source anchors (not extracted semantic spans)

Use the following initial implementation; it is deliberately deterministic and cheap.

1. Obtain the frozen source-only token states `H0(x)` and frozen reference-only token states `Hy(y)` using the same checkpoint, layer, tokenizer and encoding convention. Exclude special/padding tokens consistently.
2. Partition source token positions into K deterministic contiguous bins and mean-pool each valid bin to get anchor queries `a_j(x)`. These are numerical pooling regions, not semantic spans. Use the same anchors for every policy/reference of the same document.
3. For the first implementation, construct reference pooling using the existing verified W24 source-to-edit alignment when available (including aligned sentinel replacements). Pool reference states assigned to each source bin. If alignment is unavailable, mark that bin/pair UNKNOWN; do not silently use independent relative-position bins. A deletion-only anchor with no corresponding reference state is invalid for this target (unless a verified sentinel exists). Do not treat missing target as a zero residual.
4. The trainable student has K query slots indexed by those same source bins. At the internal hook, pool source-position states from the live policy-conditioned prefix and add a learned query embedding or bias to initialize each predictor query. Keep input document boundaries using tokenizer offsets, not a detector. The predictor may cross-attend to the entire live prefix. Its output has shape `[B,K,d]` and is injected at the K native query slots, with invalid padding slots masked. No frozen source-only forward is required at inference.
5. On training pairs verify exact normalized source identity AND consistent token sequence, shared anchor indexing, alignment coverage and nontruncated source/target correspondence. For E0, compare W24 independent relative-position pooling with shared-anchor pooling on matched valid support. If verified alignment is insufficient for QuasiLeak, stop and repair the target construction before full training. A soft source-anchor attention/OT matching extension for unrestricted rewriting is deferred; it is not assumed to be reliable.

Training-only alignment does not restrict the native decoder to masking. However, the first pilot is supervised by the existing W24 edited references; it cannot establish generalization to free-form rewriting or abstraction by itself.

### 3.3 Residual target and shared projection

Let `u_j(x)` and `v_j(x,p)` be the aligned source and sanitized reference states. Use one shared fixed projection `P` for both; fit all statistics on training only. Define

\[
r_j^*(x,p)=P^\top(v_j(x,p)-u_j(x)).
\]

Use train-fitted PCA on residuals as the default (d=256; if the rank is insufficient, use the largest valid rank). For numerical stability use a single shared train-estimated RMS scale per target family (or a floored per-dimension scale, selected in E0 and frozen). Do not separately center/standardize each source and reference, and do not normalize every residual to unit norm; true zero residuals must remain zero. Store projection, scale, valid masks and hashes. When comparing absolute vs residual prediction, use identical shared coordinates and reconstruct `z_hat = z0 + r_hat` to compare errors in the same target space; raw losses in separately fitted spaces are not comparable.

### 3.4 Counterfactual decomposition (main mathematical mechanism)

For a verified pair of policies `p1,p2` on the same document and common valid anchors:

\[
r_1^*=Z_1^*-Z_0,\qquad r_2^*=Z_2^*-Z_0,
\quad m^*=\frac{r_1^*+r_2^*}{2},\quad d^*=\frac{r_1^*-r_2^*}{2}.
\]

The student predicts each residual independently: `r_hat_i = F_theta(x,p_i)`. Define `m_hat,d_hat` analogously. With squared Euclidean norm,

\[
\frac{\|\hat r_1-r_1^*\|^2+\|\hat r_2-r_2^*\|^2}{2}
=\|\hat m-m^*\|^2+\|\hat d-d^*\|^2.
\]

Proposed normalized loss (mean over common valid slots and latent dimensions):

\[
L_{PC}=\frac{2}{1+\beta}\left(\|\hat m-m^*\|^2+\beta\|\hat d-d^*\|^2\right).
\]

Set beta=2 for the first pilot. Beta=1 is exactly the ordinary paired MSE, not a new mechanism. The factor `2/(1+beta)` keeps the sum of component coefficients fixed across beta values; it does not guarantee identical gradient magnitudes. For a single-view valid sample use ordinary residual MSE, but only if included identically in all arms. The main pilot uses complete verified QuasiLeak pairs.

Equivalent form: a normalized combination of per-view residual prediction error and an explicitly upweighted policy-difference error. It requires no paired policy at inference and no explicit applicability/action classifier. Pair-order swap must negate `d` and preserve the scalar loss. Train on verified semantic flips; if paraphrase pairs are later added with equivalent targets, the desired difference is zero. Do not assert invariance from QuasiLeak flip training alone.

### 3.5 Optional policy-sensitive geometry (E0 only initially)

On frozen, shared-coordinate training displacements define uncentered second moments `C_flip` for policy-semantic flips and `C_nuis` for independently verified meaning-preserving transformations, at matched source anchors. Solve

\[
C_{flip}w=\lambda(C_{nuis}+\epsilon I)w.
\]

Use a symmetric whitening/eigendecomposition in FP32/64 with ridge regularization, pre-reduced rank if needed, and deterministic eigenvector sign conventions. Compare top k={32,64,128,256} with residual PCA at the same rank. Fit matrices, ridge/scale candidates on training only; select on validation. Report flip and nuisance energy separately, held-out predictability, downstream oracle-unit diagnostic probes (not runtime claims), and random-projection controls. A near-zero nuisance matrix due to duplicate reference strings is not evidence of invariance. If independent verified nuisance pairs are unavailable on the same training regime, record `UNSUPPORTED_NUISANCE`; do not fit this projection using Privasis evaluation folds or test labels. Default to residual PCA in M0/M3. Adopt the alternative only if E0 demonstrates a clearly better validated signal and the choice is recorded before training.

### 3.6 Injection and total objective

Use the same bias-free up-projection `W_up` and bounded positive learned gain `g` in both arms. Let `V = W_up r_hat`. Inject at query states only:

\[
H'_Q=H_Q+g\,\operatorname{clip}_{RMS}(V; c\,\operatorname{RMS}(H_Q)).
\]

RMS clipping means `V * min(1, c*RMS(H_Q)/(RMS(V)+eps))`, with detached scale and a safe floor. It caps large corrections without forcing small residuals to become large. Zero residual produces zero injection exactly. Initial proposal: `g=0.1` via a bounded parameterization, `c=1`; inspect actual norm ratio on the first 10–20 train batches before freezing configuration. The residual target and injected hidden correction need not be the same physical coordinate system; `W_up` is learned through SFT. No oracle substitution is valid until a decoder/up-projection has been trained.

M0: `L = L_SFT`.  
M3: `L = L_SFT + lambda_J * L_PC`, starting `lambda_J=0.1`, `beta=2`.  
Use equal pair weights and output-token normalization consistently across arms. Log separate loss and gradient norms (LoRA, predictor, up-projection, gain). No DPO, group loss, explicit classification loss, SIGReg/VICReg, or external verification in the initial two arms.

## 4. Data and evaluation integrity

| Dataset | Frozen W24 regime | Role this week |
|---|---|---|
| QuasiLeak | 800 train / 200 val / 500 test profiles/pairs (two views); verified 2,000 train/val references | E0 + E1 + E2 only on train/val; 500 historical test pairs locked during pilot |
| Privasis-Zero | 300 docs x base/smoothed, 5-fold doc-grouped OOF; 600 fold-only references (396 FULL / 204 PARTIAL) | Deferred; paraphrase invariance and explicit privacy |
| RedacBench | 514 docs, 8,053 propositions, policy-grouped OOF; 84 cross-fold repeated texts, weak refs | Deferred; semantic privacy–utility; add document-grouped evaluation if supported |
| PEEP | 600 fit / 322 val / 160 historical tdev; verified train/val refs | Deferred; downstream usefulness; tdev is not a fresh holdout |

Reuse W24 shared `y_edit` references and exact split manifests, verifying SHA prefixes from T1. The pilot must not use historical test predictions for selection or train any component on test labels. QuasiLeak's old test has been examined repeatedly in previous weeks: treat it as `REUSED_DIAGNOSTIC` for W25, not a new blind test. Before a confirmatory paper evaluation, obtain a fresh profile-disjoint holdout or explicitly report its absence. No new dataset collection is included in the initial run.

No independently generated policy paraphrases or cross-benchmark training in the initial stage. Any fresh validation-only counterfactual construction must be predeclared and separated from the official metric panel. Use no external API calls; judge locally if later required.

## 5. E0 — Mathematical feasibility and implementation audit (run first)

**No end-to-end LoRA training and no test inference in E0.** Cache frozen states, fit lightweight predictors, and produce the following tables.

| ID | Experiment | Minimum output |
|---|---|---|
| E0.0 | Reproduce selected W24 target diagnostics and check source identity, anchor correspondence and coverage | Valid pairs/slots, exclusions, truncation, overlap, checksums; no silent sample drops |
| E0.1 | Relative-position vs shared-anchor target; absolute vs residual parameterization | Identity/zero/mean/policy-blind/ridge and small MLP controls; identical held-out support and common-coordinate reconstruction error |
| E0.2 | Decompose common and differential residuals | Target energy `E||m||²`, `E||d||²`; distribution by edited vs unchanged slots; prediction skill and displacement cosine |
| E0.3 | Residual PCA vs policy-sensitive projection (if supported) | Rank, held-out skill, flip vs nuisance energies; random projection control; chosen fixed dimension |
| E0.4 | Policy mismatch controls | Within-document policy-swap vs correct predictions; policy-blind predictor; distinguish real vs equivalent policy changes only where labels permit |
| E0.5 | Implementation smoke tests | Pair swap symmetry, beta=1 identity, zero residual, gradient flow, causal prefix independence, cache consistency, padding, source-only anchoring |

### Diagnostic metrics

- Per-view normalized MSE skill = `1 - SSE(model)/SSE(best predeclared trivial control)` on identical held-out units and shared coordinates. Report each control separately; for residuals the zero baseline is the identity reconstruction baseline.
- Differential skill `S_d = 1 - sum||d_hat-d*||² / sum||d*||²` (zero-difference baseline); compare to train-mean and policy-blind controls too. If denominator near zero, mark undefined and report coverage.
- Counterfactual direction cosine, signed agreement and wrong-policy margin on nonzero target displacements. Report denominator and low-energy exclusion rule fitted on training.
- Variance ratio, effective rank, per-dimension std, edited/unchanged norms, and error by target energy. Use both aggregate and changed-anchor slices. Low variance alone is not proof of collapse when targets are legitimately sparse or uncertain.
- Oracle-unit probes may be used offline on train/val annotations to test information content, with the same supervision and capacity across projections. Never use these probes to produce inference output.

### E0 decision (predeclared operational gates)

PASS only if all smoke tests pass, no split contamination is detected, verified complete-pair coverage is at least 90% of eligible train/val pairs (report raw and eligible denominators), and a lightweight policy-conditioned predictor has positive validation residual skill over the best trivial control and differential skill >=0.05. Require differential direction agreement above a within-document policy-swap control, with bootstrap intervals and coverage reported. These numeric gates are proposed screening thresholds, not theoretical guarantees.

If coverage or predictability fails: stop, inspect alignment, target scale, unchanged-content dominance and policy-pair semantics. Fix one issue at a time on train/val, record protocol revisions. Do not proceed with full training merely because raw MSE is small. Geometry extension can be skipped if unsupported; E0 can still pass on residual PCA.

## 6. E1 — Initial end-to-end training: exactly two model arms

| Arm | Model architecture | Text objective | Predictive objective |
|---|---|---|---|
| M0 | Shared-anchor internal predictor + bounded residual injection + LoRA | Output-only SFT | None |
| M3 | Identical M0 architecture | Output-only SFT | Counterfactual residual loss, beta=2 |

**Run order:** E0 PASS -> freeze protocol/manifest -> M0 and M3 (can run on two GPUs in parallel with independent logs). Use seed 42 only. Do not run M1, M2, M3-shuffle, additional seeds, DPO, second backbone or other benchmarks yet.

| Parameter | Initial setting |
|---|---|
| Backbone / layer | Llama-3.1-8B-Instruct @0e9e39f2 / L16 |
| LoRA | r=16; reuse W24 target modules, alpha/dropout |
| K / d | 16 / 256, or train/val-selected d from E0 |
| Predictor | 2 blocks, width 256, 4 heads, FFN 1024 (W24) |
| LoRA LR / head LR | 1e-4 / 5e-4 (W24 QuasiLeak defaults) |
| Effective batch | 8 views = 4 complete policy pairs; microbatch 2 views if memory permits |
| lambda_J / beta | 0.1 / 2.0 (M3); 0 / N/A (M0) |
| Initial gain / RMS cap | 0.1 / 1.0, identical in both arms |
| Epochs, max length, schedule, decoding | Exact W24 QuasiLeak settings, copied into W25 protocol before execution |

Both arms share the same parameter count, initialization seed, source/reference IDs, pair batches, training order, optimizer, total updates, token budget, checkpoint schedule and native greedy decoding. Record actual values, not merely intended values. Use a common final checkpoint at fixed budget for the primary pilot; any earlier selected checkpoint is reported separately and chosen by the same validation rule. Do not quietly retune M3 more extensively than M0. If OOM, reduce microbatch for both and preserve effective batch; record changes. Do not claim the first two arms isolate each component: they isolate the complete predictive objective under one architecture.

### Primary validation endpoints

QuasiLeak native evaluator from W15/W24: Joint Selectivity (primary), Suppress, Surface. Also report All-Cues Suppress, Balanced Flip, NH/NP delta, neutral/unchanged policy behavior where supported, exact sample counts, empty/refusal/truncation rate, character retention ratio and output-length distribution. Use the frozen evaluator definitions rather than redefining a metric. Report paired cluster-bootstrap 95% CI (2,000 resamples, profile ID cluster, fixed seed 25) for M3-M0. Include qualitative error audit on a fixed validation-only sample of improved, degraded and unchanged cases; categorize implicit group leakage, permitted content loss, policy inertia, hallucination and output formatting.

### E1 provisional GO threshold

M3 improves Joint Selectivity by >=3 pp relative to M0, and neither Suppress nor Surface declines by >2 pp. Report uncertainty; if the point estimate clears the margin but CI crosses zero, mark `PROMISING_UNCERTAIN` and consider only a controlled replication, not a confirmed improvement. A clearly negative CI or large retention loss is a MODIFY signal. If improvement is <3 pp but uncertainty is broad, do not equate this with proof of no effect. Do not select based on test results. Thresholds are operational pilot targets and may be revised only before a new untouched evaluation.

## 7. E2 — Causal decoder audit (same checkpoints, validation only)

After E1, run the following interventions on M3 without retraining. Also run correct/zero and swap where feasible on M0 to distinguish ordinary internal adapter use from policy-specific JEPA use.

| Arm at inference | Intervention |
|---|---|
| Correct | Normal predicted residual under the input policy |
| Zero | Replace residual with zero before bias-free injection |
| Wrong-policy | Swap residual from the other policy view of the same document, keeping document and input policy fixed |
| Shuffled | Swap residuals across compatible validation documents (match valid masks and length; report any norm differences) |
| Oracle diagnostic (optional) | Replace predicted residual with aligned reference residual in the same scaled coordinate system, using validation references only |

Use identical greedy decoding and prefill behavior. All wrong/shuffle/oracle substitutions are diagnostic, not deployed methods. Wrong-policy diagnostics can use two offline prefill computations; normal deployment must still use one. Compare actual injected RMS/hidden RMS, gain, change in output logits on a fixed teacher-forced prefix (optional diagnostic), generated text metrics, and paired CIs. A norm-matched wrong-policy control helps distinguish magnitude from information content. An oracle benefit is evidence of possible utilization/headroom, not an achievable runtime score; no oracle benefit alone does not prove the latent target is useless.

Mechanism evidence: correct residual outperforms zero and wrong-policy with policy-aligned changes rather than generic degradation or longer outputs. Pilot target: >=2 pp correct-vs-wrong Joint Selectivity improvement, direction-consistent paired effects, no large retention loss. If absent, inspect actual injection norm, gradient and upper-layer attention; do not claim causal JEPA use solely from a nonzero gain.

**Mandatory stop point:** Produce a validation report and request review after E2. Do not unlock test or launch E3 without approval.

## 8. Decision tree and deferred experiments (not authorized initially)

| Pilot outcome | Next action after review |
|---|---|
| E0 fails | Repair alignment/target scaling or consider a more predictive target; no full-model runs. |
| E0 passes, E1 improves, E2 supports utilization | Run M3-shuffle (within-document target swaps on verified flips, same loss budget), then M2 (beta=1) to isolate counterfactual weighting; M1 absolute target if needed. Replicate top arms across seeds. |
| E1 improves but E2 shows no utilization | Test auxiliary-only JEPA and inspect injection; improvement may be a training regularizer. |
| E1 fails, oracle intervention helps | Predictor/target bottleneck: inspect differential prediction; try one targeted change (e.g., geometry selected by E0 or covariance matching). |
| E1 fails, oracle also fails | Inspect decoder interface and target compatibility; do not add more JEPA losses until evidence supports it. |
| Both arms outperform W24 on validation with little separation | Architecture may explain the gain; report as such and retain M0 as the stronger baseline. |

Deferred controls:
- M1: absolute target prediction in same coordinates, same decoder interface (convert `z_hat` to residual before injection), ordinary paired MSE, identical capacity/budget. Tests residual parameterization.
- M2: residual prediction, beta=1. Tests policy-differential weighting against M3.
- M3-shuffle: pair-preserving within-document target swaps on semantically changed pairs; log target permutation and nonchanged pairs. Same architecture, examples and objective magnitude budget; this is distinct from inference-only wrong-policy intervention.
- Optional anti-collapse: target covariance matching `||Cov(R_hat)-Cov(R*)||_F²/d²` on matched valid train slots; only if diagnostics show excessive attenuation relative to predictability. Do not impose isotropy by default; monitor prediction skill and gradient variance. Compare against no regularizer.
- Optional DPO: M0+DPO vs M3+DPO with matched verified preference data, after isolating JEPA benefit.
- Group/compositional modeling, independent paraphrase pairs, and arbitrary rewrite target alignment are later hypotheses, not Week 25 pilot requirements.

## 9. Deferred full benchmark and paper gates

After architecture/objective and hyperparameters are locked: evaluate historical QuasiLeak test once under W25, label diagnostic; confirm on a fresh profile-disjoint holdout when available. Then expand with matched M0 and target-shuffle controls to Privasis, PEEP and RedacBench. Use seed 15/42/67 and second backbone when resources allow. For Privasis and RedacBench fit targets/projections entirely within each inner training fold; retain UNKNOWN masks; report OOF vs fresh evaluation separately. Use dataset-specific primary metrics and fixed local judge/evaluator revisions. Report macro/micro conventions, case counts, bootstrap clusters, and matched privacy-utility trade-offs. Predeclare confirmatory comparison family and Holm adjustment, report per-seed results and uncertainty.

Historical reference points below are from W24 T4 and W23 T9, not a single system's Pareto frontier and not necessarily the global best across every past slice.

| Metric | Historical reference | Aspirational W25 target (not pilot gate) |
|---|---:|---:|
| QuasiLeak Joint Selectivity | W23 BB2 F_best_AUTO 81.42; W24 B2 76.69; W24 B3 79.39 | >=85 |
| QuasiLeak Suppress / Surface | W24 B3 84.08 / W23 BB2 F_best_AUTO 93.43 | >=90 / >=94 |
| Privasis Drop / Keep | W17 B1 94.32 / 88.01 | >=95 / >=90 |
| Privasis Any-Leak / Attr Flip | W17 M0 23.67 / W17 B3 2.62 | <=20 / <=2.5 |
| RedacBench F1 | W23 B1 F2_geom_AUTO 63.72 | >=67 |
| PEEP ATC | W24 B0 44.38 | >=50 |
| PEEP Case Leak | W24 B3 30.00; W17 B3 23.12 (different utility operating point) | <=25 with strong ATC |

A paper-level JEPA claim requires improvement vs matched M0, beta=1 and shuffled targets, reproducibility across seeds, evidence of decoder utilization, and meaningful output-level results beyond QuasiLeak. Historical references should be rerun or re-scored on an identical panel where necessary; no guarantee of surpassing every metric simultaneously. Record latency, prefill count, decode passes, peak VRAM, parameter count, and output length. No claim of one total forward pass for native autoregressive generation.

## 10. Execution artifacts and reporting contract

Proposed repo paths (new files, no overwrite of W24):

```text
plan/week_25_research_plan.md
configs/w25_protocol.yaml
scripts/w25_common.py
scripts/w25_cache_anchors_targets.py
scripts/w25_e0_target_audit.py
scripts/w25_train_internal.py
scripts/w25_e2_interventions.py
scripts/w25_make_report.py
tests/test_w25_math_and_causality.py
runs/w25/{targets,checkpoints,sanitized,logs}/
reports/week25_report.md
reports/week25_data/{metrics,manifests,logs,figures}/
```

Reuse W24 helpers and W15 evaluation code wherever possible; avoid maintaining an independent evaluator. Save exact commit hashes, environment, seed, split IDs, target projection/hash, reference provenance, unknown/valid masks, training logs, model checkpoints, raw outputs and per-case metrics. Do not save raw private data to public services. Mark every skipped/failed arm explicitly. No test target cache. Log GPU memory and release resources after stage completion; use at most two GPUs for this pilot if available. No fixed runtime estimate without profiling.

Required report tables (one report, no separate narrative files):

| Table | Content |
|---|---|
| T1 | Dataset/split/provenance, anchor and pair coverage, exclusions, smoke checks |
| T2 | E0 absolute vs residual and common vs differential target diagnostics, trivial controls and projection audit |
| T3 | Architecture, trainable parameters, frozen hyperparameters, actual steps and resource logs for M0/M3 |
| T4 | Validation outputs: all QuasiLeak primary and supplemental metrics, paired deltas, 95% CIs |
| T5 | Intervention effects, injection norm/gain, gradient and variance diagnostics |
| T6 | Matched success/failure case audit with denominators and error tags |
| T7 | E0/E1/E2 status, decision gates, next recommended single experiment, GPU release |

`week25_report.md` should be a factual record: measured values, sample counts, confidence intervals, configurations, status and artifacts; separate interpretations/hypothesis verdict from measurements. Do not fabricate missing results. No further experiment is triggered automatically by the report.

## 11. Immediate execution checklist

- [ ] Freeze W25 protocol, copy W24 QuasiLeak settings, inspect reference alignment availability.
- [ ] Run E0 only; save audit and PASS/MODIFY verdict.
- [ ] If PASS: lock source anchors, projection, scales, and initial model settings; run M0 and M3 only (QuasiLeak, seed 42).
- [ ] Evaluate on validation, run E2 interventions, audit matched success/failure cases.
- [ ] Save `reports/week25_report.md` and release GPU resources.
- [ ] STOP for review. No additional arms or test access until approved.

**Core principle:** A new JEPA loss is valuable only if correct predictive information improves the actual privacy–utility outcome beyond a matched decoder and can be causally linked to the output. Do not add modules merely to increase mathematical complexity.
