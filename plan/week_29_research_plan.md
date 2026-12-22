# Week 29 Research Plan — Symmetric Complementarity & Mechanism Diagnosis: Output-Space CFPO vs. Hidden-Space CR-JEPA

**Date:** 21 December 2026  
**Starting point:** Week 28 cross-architecture matrix; Week 26 balance trade-offs; Week 27 representation interventions  
**Research mode:** Hypothesis-driven symmetric ablation and mechanism diagnosis, not a new leaderboard sweep.

## 1. Research objective and framing

We study policy-conditioned document sanitization: given a source document x and an explicit disclosure policy p, a single LLM generates a sanitized document y while preserving permitted information. The same source document can require different outputs under different policies. At inference, the model receives only x and p, performs native autoregressive decoding, and needs no oracle labels, detector, extra predictor, or additional generation stage.

Two principles motivate the current methods:

1. **Decision-aware supervision.** Tokens and source evidence that determine a disclosure decision should receive more useful learning signal than routine copying or formatting tokens.
2. **Counterfactual policy-change learning.** Rather than learning only what a rewritten token looks like, learn how a change in policy changes what information may be disclosed, both at the output and within the model.

Balanced SFT is an existing implementation of the first principle in output supervision. CFPO implements the second principle in output-space contrastive supervision. CR-JEPA implements the second principle in the hidden space through paired policy-conditioned representations. They are not necessarily three indispensable contributions.

The Week 29 question is symmetric: how do output-space counterfactual supervision (CFPO) and hidden-space counterfactual representation supervision (CR-JEPA) relate—does one act as the primary driver while the other complements it (either JEPA primary + CFPO auxiliary, or CFPO primary + JEPA auxiliary), do both provide mutual two-level complementarity, or do they largely overlap so that a simpler single-objective method (paired with an honest side-by-side analysis) is preferable?

### Primary vs. Secondary Metric Priority

- **Primary decision metrics (balanced privacy–utility):** `JointSel` (Joint Flip Selectivity, JS), `Suppress` and `Surface` evaluated jointly side-by-side, `Balanced Flip Pair` (`bal_pair`), and `Strict Paired Compliance` (Section 5.1, which requires both full forbidden removal and permitted/unchanged retention).
- **Explicit de-emphasis of `AllCues`:** `AllCues` is a suppression-only diagnostic that rewards over-redaction (e.g., Week 28 `B3` achieves `78.11%` `AllCues` on Qwen3.5 while collapsing `Surface` to `69.95%` and `JS` to `78.04%`) and is ambiguous on utility. Log `AllCues` only as a minor secondary/appendix diagnostic; **never use `AllCues` as a primary RQ2 focus, gate, or arm-selection criterion**.

### Research questions

- **RQ1 — Necessity of balance:** Can uniform SFT + CFPO (and/or CR-JEPA) match or exceed Balanced SFT without a privacy/utility trade-off on `JS`, `Suppress`/`Surface`, and `Strict Paired Compliance`?
- **RQ2 — Symmetric complementarity:** Comparing `CFPO-only`, `CR-JEPA-only`, and `CFPO + CR-JEPA` on the primary balanced metrics (`JS`, `Suppress`/`Surface`, `Strict Paired Compliance`), do the two objectives rescue different failure cases—testing **both directions** (`+JEPA` on top of `CFPO` AND `+CFPO` on top of `JEPA`, plus direct `CFPO-only` vs `JEPA-only` disagreement)—or do they mostly solve the same cases?
- **RQ3 — Symmetric causal mechanism:** Which supervision (`CR-JEPA`, `CFPO`, or both) builds policy-dependent hidden states that causally support output decisions, and how do their gradients interact? All outcomes are equally valid: (a) JEPA primary + CFPO complementary, (b) CFPO primary + JEPA complementary, (c) mutual two-level synergy, or (d) substantial overlap/no clear additive benefit (in which case simplify and analyze both honestly).

Do not assume any answer or directional hierarchy in advance. A well-supported simplification or negative complementarity finding is a valid Week 29 result.

## 2. Evidence motivating the experiments

### 2.1 Week 28 QuasiLeak results

Values below are **reported measurements**, not new Week 29 runs. Joint Selectivity (JS), percentage points; columns are the reported backbone configurations. Means are unweighted architecture means, rounded to two decimals.

| Arm | Llama | Qwen3.5 | Qwen4 | Mean |
|---|---:|---:|---:|---:|
| B2 — Standard SFT | 83.78 | 82.77 | 84.46 | 83.67 |
| A1 — Balanced SFT | 85.14 | 83.11 | 85.47 | 84.57 |
| A2 — Balanced SFT + CFPO | 87.16 | 88.85 | 88.18 | 88.06 |
| A1-J — Balanced SFT + CR-JEPA | 89.19 | 88.18 | 85.14 | 87.50 |
| A2-J — Balanced SFT + CFPO + CR-JEPA | 88.51 | 87.84 | 90.88 | 89.08 |

| Paired JS contrast (pp) | Llama | Qwen3.5 | Qwen4 |
|---|---:|---:|---:|
| A1 − B2 (balance alone) | +1.36 | +0.34 | +1.01 |
| A1-J − A1 (JEPA without CFPO) | +4.05 | +5.07 | −0.33 |
| A2-J − A2 (JEPA with CFPO) | +1.35 | −1.01 | +2.70 |

Differences above use rounded displayed values; use raw per-example data for inference. Week 28 paired JS intervals for A1 − B2 and A2-J − A2 include zero across architectures. JEPA without CFPO had positive intervals excluding zero for Llama and Qwen3.5. Qwen4's paired suppression increment with JEPA on top of CFPO was +4.36 pp (95% interval [1.69, 7.60]); this is not a significant JS result.

Note on secondary `AllCues` diagnostic (non-primary, over-redaction-sensitive):

| Arm | Llama AllCues | Qwen3.5 AllCues | Qwen4 AllCues |
|---|---:|---:|---:|
| B3 (over-redacting DPO) | 74.63 | 78.11 | 77.61 |
| A2 | 65.67 | 65.17 | 64.68 |
| A1-J | 71.14 | 77.11 | 78.11 |
| A2-J | 65.17 | 67.66 | 71.14 |

Although `A1-J` exceeds `A2-J` on `AllCues` and on the reported latent differential diagnostic `S_d` (Llama .274 to .215; Qwen3.5 .342 to .294; Qwen4 .168 to .112), `B3` also scores high on `AllCues` despite severe surfacing collapse (`69.95%` on Qwen3.5, `78.40%` on Qwen4). Therefore Week 29 treats `AllCues` purely as an auxiliary check and bases RQ2/RQ3 decisions on balanced/joint privacy–utility metrics (`JS`, `Suppress` + `Surface`, `Strict Paired Compliance`) and causal interventions.

### 2.2 Earlier results that must not be ignored

- Week 26: balancing reduced Privasis AnyLeak from 45.67 to 20.67 while Keep decreased from 86.07 to 82.08. On PEEP, leakage fell from 33.75 to 23.12 while the reported quality measure fell from 64.38 to 56.25. Do not remove balance universally based on QuasiLeak alone.
- Week 27: a runtime intervention into CFPO at L12 with alpha=.5 increased validation JS from 90.50 to 91.50, suppression from 98.11 to 98.74, surface retention from 85.47 to 86.32, and AllCues from 79.25 to 79.87. The donor M3 also differed in its output objective. A split-layer intervention tied JS and improved surface retention by 4.67 pp, while suppression declined. These motivate a **matched**, not confounded, hidden-state intervention.

### 2.3 Competing hypotheses

| Hypothesis | What should be observed? |
|---|---|
| H1: Balance is largely redundant once CFPO and/or JEPA is present | Uniform variants retain `JS`, `Suppress`/`Surface`, and `Strict Paired Compliance` relative to balanced variants without privacy/utility regression |
| H2a: Mutual complementarity (or CFPO primary + JEPA auxiliary) | Adding JEPA to matched CFPO produces positive net rescues on `JS` and `Strict Paired Compliance`, and matched JEPA→CFPO patching improves failed pairs via policy-specific hidden signal |
| H2b: JEPA primary + CFPO auxiliary | JEPA-only already captures strong `JS`, `Surface`, and hidden policy-shift structure; adding CFPO mainly sharpens output decision margins/suppression or trades surfacing for suppression |
| H3: CFPO and JEPA mostly overlap (no clear additive winner) | Both work well individually over SFT, pairwise disagreement is small/symmetric, net rescue of combining them is near zero, and matched interventions show weak incremental benefit—supporting selecting the simpler method and analyzing both honestly |
| H4: Joint training dilutes or conflicts with useful hidden/output signal | Reduced `S_d`, adverse gradient cosine alignment in shared lower trainable layers, or surfacing/suppression trade-off when both losses run jointly |
| H5: Optional targeted refinement (gated Phase 3 only) | Only if Phase 1–2 shows clear hidden signal diluted by uniform anchor weighting, a decision-aware JEPA loss improves the combined arm over uniform and shuffled controls without harming `Surface` |

H3 and H4 may coexist; gradient disagreement or reduced S_d alone is insufficient to establish either.

## 3. Phase 0 — Audit and freeze the experimental protocol

**Blocking; complete before training.**

1. Pin repository commit, dataset hashes, exact model IDs/revisions (use Week 28 aliases only as shorthand), split/profile IDs, tokenizer, LoRA configuration, optimizer, LR schedule, gradient accumulation, max length, precision, generation settings, evaluator version, random seed, and the previous checkpoints.
2. QuasiLeak uses the existing 800/200/500 train/validation/test protocol. The test set has already been examined in earlier weeks: label it **reused diagnostic test**, not a fresh confirmatory holdout. Use validation for Week 29 design, tuning, and gate decisions. Do not tune against the reused test. If a new profile-disjoint panel is available, reserve and hash it before selection; otherwise explicitly state the absence of independent confirmatory evidence.
3. Audit the Week 28 CFPO code paths in scripts/w28_cross_arch_matrix.py and scripts/w28_stage3_qwen4.py. In particular, inspect the hard-coded use_bal=True in the CFPO positive-view SFT path and the arm-derived use_bal flag. Introduce independent configuration booleans for balancing, CFPO, and JEPA. Verify that disabling balance actually disables it for every supervised positive-view CE calculation, while leaving CFPO's own contrastive decision mask intact.
4. Use the same forward teacher-forcing targets and policy views as the matched controls. For CFPO, score the same target under the alternate policy over the decision-delta mask; skip undefined/empty masks, record counts, and do not accidentally substitute the alternate target in the contrastive score.
5. Keep the paired JEPA target construction and source mapping unchanged for the factorial experiment: 16 source anchors, 256-dimensional train-only fitted target projection, beta=2, lambda_CFPO=.5, lambda_JEPA=.25, gamma=1 and margin=.5 (verify exact parameter names/values in the pinned configs). Use the architecture-specific tap layer from the corresponding baseline. No target SVD fitting on validation/test.
6. Verify that the JEPA hook takes only source/policy prefix representations at the intended tap, not answer tokens. Predictor and reference targets are training-only; do not inject predictor outputs into native generation. Check which LoRA parameters actually receive gradients from the tapped representation. A train-only target may use references, but none may become inference inputs.
7. Unit tests: uniform loss equals the unweighted CE mean over valid supervised tokens for both policy views; old balanced loss still reproduces its reference; masks/anchor counts and padding are correct; zero-change examples are handled; CFPO-only, JEPA-only, and combined flags work independently; no reference/answer leakage into the inference prefix. Run one small smoke batch per architecture and check finite losses, gradients and generation.

Use the same two epochs, positive views, and optimizer steps as matched Week 28 arms. Report actual forward/backward counts, tokens, wall time, and memory; CFPO has extra negative-policy computation, so matching updates does not imply equal FLOPs. Existing runs may be reused only if config, seed, split, and evaluation provenance match. Document any deviations or stop for a matched control rerun.

## 4. Phase 1 — Complete the factorial ablation

The existing matrix cannot determine whether balance is needed in the presence of CFPO and/or JEPA. Fill only the missing cells first.

| ID | SFT weights | CFPO | CR-JEPA | Action |
|---|---|---|---|---|
| B2 | Uniform | Off | Off | Reuse matched control |
| U-C | Uniform | On | Off | **New** |
| U-J | Uniform | Off | On | **New** |
| U-CJ | Uniform | On | On | **New** |
| A1 | Balanced | Off | Off | Reuse matched control |
| A2 | Balanced | On | Off | Reuse matched control |
| A1-J | Balanced | Off | On | Reuse matched control |
| A2-J | Balanced | On | On | Reuse matched control |

### Execution budget and order

- Start with Llama and Qwen3.5, seed 42 if it matches the Week 28 controls: U-C, U-J, U-CJ per backbone = **six planned new training jobs**.
- Use validation as the primary Week 29 decision set. Evaluate existing checkpoints on identical validation examples if needed.
- Qwen4, further seeds, and new objectives are gated, not automatically queued. If the matched historical controls use a different seed/protocol, reconcile before proceeding and report any additional jobs.
- Do not launch a full parameter sweep. Keep objectives and hyperparameters frozen in Phase 1.

### Required outputs

For each arm, report JS, suppression, surface retention, AllCues, strict paired compliance (section 5), eligibility counts, quality/format validity, compute, and generation failure counts. Keep original evaluator definitions and denominators. Include privacy and utility side-by-side; never select an arm from JS alone.

The central comparisons, separately per backbone, are:

- Balance marginal effect at each matched objective combination: A1 − B2; A2 − U-C; A1-J − U-J; A2-J − U-CJ.
- JEPA incremental effect with uniform SFT: U-J − B2 and U-CJ − U-C.
- JEPA incremental effect with balanced SFT: A1-J − A1 and A2-J − A2.
- CFPO x JEPA interaction within each weighting condition:
  
  I = JS(CFPO+JEPA) − JS(CFPO) − JS(JEPA) + JS(SFT).

Report point estimates and 95% paired profile-cluster bootstrap intervals (at least 2,000 resamples; use the same resampled profiles for all four arms of the interaction). Repeat for other key metrics where denominators permit. A negative interaction indicates subadditivity on that metric/scale, not necessarily harmful optimization. Bootstrap uncertainty describes sample variability, not training-seed variability.

### Selection rule for balance

Use pre-declared **practical screening margins**, not universal scientific thresholds: flag a possible utility loss if `Surface` or `Strict Paired Compliance` falls by more than 2 pp, and a material `JS` loss if more than 1 pp; inspect `Suppress` and `Surface` jointly (do not screen on `AllCues`). If a uniform variant has no material observed loss and comparable or better strict compliance/retention, retain it as the simpler candidate for confirmation. If intervals allow meaningful harm, label the conclusion uncertain. If there is a measurable trade-off, keep both conditions for the mechanism stage. Do not claim non-inferiority merely because p > .05.

Before a cross-dataset claim that balance can be removed, validate the selected uniform/balanced CFPO pair on Privasis-Zero, RedacBench, and PEEP using their existing partition, policy semantics, native metrics, and valid pair construction. No synthetic counterfactual labels where the dataset cannot support them. This extension is a gated confirmation, not part of the six initial jobs.

## 5. Phase 2 — Symmetric Diagnosis: What Do CFPO and CR-JEPA Each Add?

These analyses are more important than another aggregate score table. Run on validation and use existing or Phase 1 checkpoints; no new training required for the basic diagnostics.

### 5.1 Symmetric pair-level rescue/harm analysis

Evaluate **all three symmetric comparisons** on identical source/profile and policy pairs using `JS` and `Strict Paired Compliance` (plus `Suppress`/`Surface` breakdown; `AllCues` logged only in appendix):
1. **Adding JEPA to CFPO** (`A2 → A2-J`, `U-C → U-CJ`) and **adding JEPA to SFT** (`A1 → A1-J`, `B2 → U-J`).
2. **Adding CFPO to JEPA** (`A1-J → A2-J`, `U-J → U-CJ`) and **adding CFPO to SFT** (`A1 → A2`, `B2 → U-C`).
3. **Direct head-to-head (`CFPO-only` vs `JEPA-only`):** `A2` vs `A1-J` and `U-C` vs `U-J` — measuring how many pairs *only* CFPO solves vs *only* JEPA solves.

| Model A (base) | Model B (added / alternate) | Meaning |
|---|---|---|
| Fail | Pass | Rescue by B |
| Pass | Fail | Harm by B (or solved only by A) |
| Pass | Pass | Both succeed |
| Fail | Fail | Remaining headroom |

Report counts, rescue rate among base failures, harm rate among base successes, net rescue on all eligible pairs, and the oracle union of passes as a **diagnostic upper bound**, never as a deployable method. Contrast `JS` with `Strict Paired Compliance` and explicit `Suppress` / `Surface` trade-offs.

The strict metric (`Strict Paired Compliance`) must require both views to satisfy all annotated forbidden cue removals **and** permitted/unchanged group retention where verifiable labels exist—preventing over-redaction from inflating scores (unlike `AllCues`). Preserve the original `JS` implementation and name. Strict compliance is benchmark-label compliance, not a guarantee against all possible semantic or inferential privacy leakage.

Inspect cohort results by train-fixed bins of policy flip direction (`HIDE→KEEP` vs `KEEP→HIDE`), unchanged contexts, number of affected cues, spread across source anchors, and cue type when supported. Record counts and overlaps; explicitly label unsupported cohorts. Show representative anonymized rescue and harm examples for **both** directions (`+JEPA` and `+CFPO`), with exact policy differences and evaluator decisions, not just successful cherry-picked cases.

Use paired profile bootstrap intervals and report actual validation denominators; the previously reported 296 eligible diagnostic test pairs must not be silently used as the validation count. Distinguish per-view marginal metrics from pair-weighted metrics.

### 5.2 Symmetric matched representation intervention (diagnostic only)

The Week 27 donor comparison did not isolate a single objective. Correct that confound **in both directions**:

- **JEPA-donor → non-JEPA host (isolates hidden effect of JEPA):** `A2-J → A2`, `A1-J → A1`, and `U-CJ → U-C`.
- **CFPO-donor → non-CFPO host (isolates hidden effect of CFPO):** `A2-J → A1-J`, `A2 → A1`, and `U-CJ → U-J`.
- Match architecture, training setup, and SFT weighting condition in every pair.
- Use native hidden residual stream states from the same policy/source prefix, not JEPA prediction-head outputs. Interpolate host and donor states only at the exact matching source prefix positions; do not patch output tokens, padding, unrelated positions or arbitrary mismatched sequences.
- Primary alpha=.5. Use L12 and L16, plus L24 as a later comparison if valid in the architecture. Verify layer indexing/native semantics and tensor dimensions. Include unpatched host, self-patch, source- and policy-matched donor, wrong-policy donor from the same source, and shuffled/norm-matched donor controls where mapping is valid. Record mismatches/exclusions.
- Verify alpha=0 and self-patch reproduce clean decoding. Patch prefill only with ordinary cache handling, then perform the same native greedy generation and frozen evaluation. Choose layers before observing Week 29 results; treat layer-specific comparisons as exploratory.
- At each layer measure `JS`, `Strict Paired Compliance`, `Suppress`, `Surface`, and teacher-forced signed policy margins on the same targets (log `AllCues` only as appendix). Compare donor benefit on baseline-failed versus successful pairs. Report wrong-policy signed effects and controls, not merely absolute changes.
- Report memory/runtime overhead for this diagnostic. Never present the patch as an inference-time requirement of the proposed single-model method.

A matched correct-policy donor effect larger than self/shuffled controls, combined with wrong-policy sensitivity, provides direct causal mediation evidence for whichever objective (JEPA, CFPO, or both) produced those hidden states. Comparing both patch directions reveals symmetrically whether hidden representation gains come primarily from JEPA, from CFPO, from both, or from neither.

### 5.3 Gradient and representation diagnostics

The existing paired CR-JEPA objective can be written schematically as:

L_J = 2/(1+beta) * (L_m + beta * L_d),

where L_m supervises shared/mean content and L_d supervises differential policy-conditioned change over valid common source anchors. Uniform L_d does not explicitly prioritize source anchors responsible for changed decisions.

- On fixed training diagnostic minibatches with no optimizer updates, measure per-loss gradients for SFT, CFPO and JEPA over **the same shared trainable lower-layer LoRA parameters**. Measure raw and loss-coefficient-weighted norms and cosine similarity; omit undefined zero-gradient comparisons and count them.
- Log layers separately or fixed bands (e.g., 1–8, 9–12, 13–16 and through the actual backbone-specific tap), both objectives' valid gradient support, and global/clipped norms where available. Use matched early/middle/late snapshots if available; if not, mark endpoint-only diagnostics. Do not compare parameters that are outside JEPA's gradient path as if they shared signal.
- Compare the distribution of CFPO-JEPA alignment, not just a single mean, and relate it to source cue cohorts and rescue/harm examples. Do not choose an arbitrary universal cosine cutoff.
- Reproduce S_d and the existing latent diagnostics on the same evaluation examples and target basis. Add within-document correct-policy vs wrong-policy separation and unchanged-anchor stability diagnostics. Fit any new probes/projections only on training data.
- If joint arms have reduced S_d, verify whether this accompanies worse strict compliance/AllCues, fewer rescues, and a negative interaction. Treat gradients and latent separability as associative evidence unless validated by intervention.

## 6. Phase 3 — Optional improvement: connect decision-aware CFPO and CR-JEPA

**Do not implement/train this phase blindly.** It is justified if Phases 1–2 suggest that JEPA retains useful differential information, but its uniform anchor loss misses decision-relevant evidence or is diluted during joint training.

### 6.1 Candidate A: Decision-aware CR-JEPA

Unify the first and second principles at the hidden level, instead of treating them as independent losses.

Derive q_k in [0,1] for source anchor k from the fraction of verified source tokens/attributes at that anchor whose disclosure status differs between the two policies. Use the source mapping in both views, including both hide-to-keep and keep-to-hide changes; do not infer alignment from raw output token indices. Non-overlap, missing labels, and no-change pairs require explicit handling. Use training labels only.

Let w_k = 1 + alpha*q_k, alpha=1 in the first experiment, normalized to mean one over valid common anchors per document. Apply the weights to the differential error only:

L_d^DA = sum_k(w_k * e_d,k) / sum_k(w_k).

Keep the shared/mean component, beta and other hyperparameters fixed. Do not force unchanged-anchor hidden changes to zero: context may legitimately change. Uniform weights recover the existing objective; if no verified changed evidence is available, fall back to uniform weights or the original valid-mask behavior. Inference remains unchanged.

Train on the selected weighting condition and one backbone first:

| Arm | Differential anchor weighting | Purpose |
|---|---|---|
| Matched CFPO + uniform CR-JEPA | Uniform | Existing control |
| Matched CFPO + DA-CR-JEPA | Decision labels | Proposed treatment |
| Matched CFPO + shuffled DA-CR-JEPA | Within-document shuffled weights | Control for weighting distribution |

The shuffle must preserve valid anchors, weight multiset and count. Report number of documents where shuffling is nontrivial. Reuse the matched baseline if valid. An optional beta=1 paired-MSE identity control can distinguish change-specific weighting from generic paired reconstruction, but is not in the initial run.

### 6.2 Candidate B: Decoder-sensitive differential JEPA (alternative, gated)

Only if the diagnosis indicates source decisions and decoder sensitivity are misaligned, consider weighting by detached CFPO margin sensitivity at the same valid source anchors:

q_k proportional to RMS norm of gradient of M_CFPO with respect to h_k.

Use the actual tapped source representations and fixed source alignment; cap extreme sensitivity using a training-only rule and normalize per document, record zero/undefined cases, detach weights to avoid second-order derivatives, and use matched uniform and within-document shuffled controls. This scalar measures sensitivity, not the direction of the desired hidden-state change.

If instead the dominant evidence is persistent gradient conflict, evaluate a single documented conflict-mitigation alternative (e.g., projection on shared parameters when gradients oppose) as a separate hypothesis. Do not combine all variants and search for the best test result.

No Candidate B jobs without review of Candidate A or a clear Phase 2 reason for selecting B over A.

## 7. Gates, confirmation and paper positioning

| Gate | Proceed if | Otherwise |
|---|---|---|
| Phase 0 → 1 | Config/mask/unit-test/provenance checks pass | Fix or stop; no invalid ablation |
| Phase 1 → 2 | Matched controls exist and valid pair metrics are available | Reconcile controls and evaluators |
| Phase 2 → 3 | Complementary failures or matched hidden intervention provide a plausible mechanism, and observed weakness motivates a specific fix | Report redundancy/uncertainty; do not invent a new method |
| Pilot → extra backbones/seeds | Validation effect is meaningful, retention/strict compliance supported, and controls favor the mechanism | Keep as exploratory, or simplify method |
| Final confirmation | Freeze chosen arms/protocol; confirm across Qwen4, additional seeds (e.g., 43 and 67), and held-out profiles/appropriate datasets | Restrict claims to the tested setting |

Select on validation under the frozen metric contract; evaluate the selected frozen configurations on the reused diagnostic test at most once for the Week 29 audit if needed. Clearly distinguish that audit from fresh confirmation. Require per-seed results, paired uncertainty, and independently held-out profiles for a strong generalization claim. Document unavailable fresh data or unsupported dataset metrics rather than filling them with imputed values.

### Possible paper narratives (symmetric — choose strictly after evidence)

1. **Mutual two-level complementarity (`CFPO + CR-JEPA`):** output CFPO and intermediate CR-JEPA rescue complementary failure modes on `JS` / `Strict Paired Compliance`, with matched hidden-state intervention verifying policy-specific mediation.
2. **Hidden-first (`CR-JEPA` primary, `CFPO` secondary/auxiliary):** `CR-JEPA` drives the core generalization and surfacing/suppression balance at ~1× SFT cost, while `CFPO` acts as an optional output-margin sharpener (or is unnecessary once `CR-JEPA` is present).
3. **Output-first (`CFPO` primary, `CR-JEPA` secondary/diagnostic):** `CFPO` explains most robust output-level gains, while `CR-JEPA` is an auxiliary enhancer (especially on larger MoE models) or retained as a mechanistic diagnostic.
4. **Overlapping / regime-dependent alternatives (honest comparative analysis):** neither objective adds a clear universal increment over the other across architectures; simplify to the cleanest single-objective method and analyze both mechanisms (compute cost, privacy–utility balance, architecture sensitivity) transparently as a scientific finding.
5. **Balance as a conditional training choice:** if uniform SFT matches balanced SFT under CFPO/JEPA, move balancing to ablation rather than a core contribution; if balancing protects a specific privacy/utility regime (e.g., Privasis/PEEP), report that trade-off honestly.

Do not claim that the method learns policy semantics from an aggregate benchmark score alone; relate paired changes, retention of unchanged information, controlled interventions and robustness.

## 8. Deliverables and execution contract

Proposed paths (adapt to repository conventions rather than overwrite unrelated files):

- configs/w29_protocol.yaml — pinned data, model, flags, budget and gates.
- scripts/w29_factorial.py — independent SFT weighting/CFPO/JEPA switches.
- tests/test_w29_objectives.py — loss parity, independence, masks, prefix leakage and gradients.
- scripts/w29_diagnostics.py — pair-level transitions, bootstrap, cohort audit, hidden patch and gradient probes (separate scripts are acceptable).
- runs/week29/ — immutable per-arm run metadata, checkpoints/references, raw predictions, pair IDs, logs, timing and failures. Store large artifacts externally if required; commit reproducible manifests rather than model weights.
- reports/week29_report.md — current baseline matrix, factorial effects/interactions with intervals, rescue/harm and strict-compliance tables, matched intervention controls, gradient evidence, resource usage, decision log, and recommended paper framing.

Required figures: factorial delta matrix; CFPO-to-CFPO+JEPA rescue/harm transitions; layerwise matched donor/control effects; and gradient alignment by layer if valid. For all figures, label measured, exploratory, and proposed components separately.

**Start next:** audit Phase 0; run the six Phase 1 jobs under the matched protocol; compute Phase 2 diagnostics; write the results and stop for review. Reserve Qwen4, further seeds, fresh external confirmation, and any new JEPA variant until the evidence and resource budget are reviewed. Checkpoint each completed job; record failed/restarted jobs and release unused GPUs. The plan does not authorize undisclosed architecture or split changes.
