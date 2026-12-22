# Week 30 — Final mechanism audit and gated small-scale pilots

**Status:** proposed; do not launch full-scale training from this plan.  
**Starting point:** Week 29, repository snapshot 71ac25b322c32de537fb3b70cbc99dfae63552aa.  
**Purpose:** resolve the remaining hidden-to-output question, test only two small method directions, and then freeze the paper's method. Negative results are an acceptable and useful endpoint.

## 1. Motivation and falsifiable questions

Balanced SFT (A1) is the foundation; A2 adds CFPO; A1-J adds CR-JEPA; A2-J combines all three. Keep the Week 29 definitions and evaluation protocol. CFPO optimizes policy-dependent output preferences; CR-JEPA supervises counterfactual changes in the latent representation. Neither objective alone guarantees that the decoder uses its policy information appropriately.

Week 29 observations (measured, not claims of mechanism):

| Qwen3.5-9B, Val 200 | A1-J | A2-J | Difference |
|---|---:|---:|---:|
| Strict Paired Compliance | 66.0% | 57.0% | -9.0 pp |
| Joint Selectivity (JS) | 91.5% | 93.0% | +1.5 pp |
| Unchanged KEEP | 72.34% | 91.49% | +19.15 pp |
| L16 CF SNR | 2.436 | 2.085 | -0.351 |

The A2-J versus A1-J Strict difference has a reported 95% paired CI of [-15.00, -3.03] pp; the JS contrast is less conclusive ([-1.49, +4.50] pp). Llama's A1-J and A1 tie on Strict (59.5%), so a universal Strict improvement is not established. The L16 ridge probe and SNR do not monotonically predict output quality. An A2-J donor patched into an A1-J host at L12 gave +3.5 pp Strict on Qwen (relative to the patching harness host baseline, 66.5%, not the standalone 66.0%); the L16 intervention gave -3 pp. Llama showed smaller positive L12/L16 effects. A1-J into A1 at L16 gave +7 pp on Qwen but -2.5 pp on Llama. These are intervention observations, not proof of clean causal mediation or a fixed lower/upper layer division.

Reported positive mean gradient cosines at shared layers argue against pervasive average gradient conflict, but cannot exclude individual conflicts or objective imbalance. A large teacher-forced log-likelihood contrast is not itself evidence of excessive output confidence. The original patching implementation also needs stronger identity and seed controls. Do not presume CFPO is best at lower layers, JEPA best at upper layers, or that a hybrid must beat both.

**Questions for Week 30**

- H1 (representation): does either objective add *selective, transferable* policy information at specific layers, rather than simply larger hidden-state perturbations?
- H2 (use): can correct policy information from an alternative checkpoint improve decoding while holding the host and input fixed, beyond ordinary cross-seed mixing and generic ensembling?
- H3 (learning): can direct latent-to-decision supervision or different timing of the two losses reduce the JS–Strict trade-off in a single checkpoint?

Null outcomes: no reliable layer localization; no advantage beyond ensemble; representation–output gap not explained by the proposed mechanism; or no pilot that improves the existing Pareto trade-off. Any of these can justify stopping rather than adding complexity.

## 2. Scope and compute rules

| Item | Week 30 scope |
|---|---|
| Primary backbone | Qwen3.5-9B only; reuse existing Llama results as external context, not another training grid |
| Existing checkpoints | A1, A2, A1-J, A2-J, frozen; optional other arms only when cached |
| Existing evaluation | Fixed ~100-pair Val screen, selected by whole profile groups from original Val 200; record manifest/hash and actual N. Reuse full cached results when available. |
| Pilot training | 200 counterfactual pairs sampled deterministically from original Train 800, stratified by cue count / flip type where feasible; both views stay together; no validation/test examples. |
| Pilot optimization | 2 epochs, effective batch 8 views (4 pairs), 100 optimizer steps with 200 pairs, seed 42 unless seed control requires 43. Same examples, order per seed, adapters, optimizer/LR schedule, masks, generation parameters and fixed validation screen for all arms. |
| JEPA | Reuse W29 L16 anchor convention (16 anchors, d=256, beta=2), fixed training-only target projection/basis; if retaining basis fitted on original Train 800, explicitly report this exposure and use the identical basis in all pilots. No val/test information used to fit targets or probes. |
| CFPO | W29 full-dose lambda_C=0.50, gamma=1, margin=0.50. JEPA full-dose lambda_J=0.25. Balanced SFT unchanged. Match W29 Qwen LoRA target modules and effective batches exactly. |
| Budget | At most 9 new 100-update jobs, at most 2 GPUs and a provisional overall 16 GPU-hour ceiling (track actual costs; stop early if exceeded). No hyperparameter grid. |
| Promotion | At most one selected candidate, evaluated with matched mini baselines on remaining/full Val 200 after the pilot screen. Full Train 800, additional seeds, other datasets/models and final test are a separate review decision. |

This is a **cheap directional screen**, not an independently held-out validation or a replacement for the full Week 29 experiment. Val 200 has already been used in prior weeks; the newly selected screen and its remainder are not pristine holdouts. The 200-pair pilots must never be compared to 800-pair checkpoints as if their training budgets were equal.

## 3. Stage 0 — Audit and close unnecessary branches using existing artifacts

**Run first; no new training.** Review W29 report, diagnostic and factorial scripts, protocol YAML, relevant W15 metric/evaluation implementation, committed CSVs and (if available on lab storage) per-example raw outputs/logs.

1. Recompute paired rescue/harm and error decomposition for A1, A2, A1-J, A2-J: changed cue vs unchanged cue, KEEP vs HIDE, forbidden surface leakage, preservation failures, 4+ cues and 3+ anchors. Track denominators (pairs versus cues) and profile groups. Use the same scorer across all checkpoints. Check if JS successes are masking Strict failures (JS is weaker than full paired lexical compliance).
2. Inspect W29 gradient direction and norm trajectories separately for shared and upper layers; report median and distribution, not just overall cosine. If only historical summary measurements exist, identify missing measurements rather than reconstructing them. W29 probe-restored endpoint head does not establish all earlier training dynamics.
3. Audit hidden intervention correctness: same tokenizer, exact matched source document token identity and positions, padding/attention mask/position IDs and batching, layer numbering (L1 = first block output), residual tap position, generation length cap and EOS behavior. Donor forwards are prompt-only; never leak reference answers into donor states. Use eval mode, deterministic greedy decoding, no dropout.
4. Establish a reproducibility floor: unpatched repeat, alpha=0 active hook, and same-checkpoint same-policy self patch with identical aligned tokens. Require matching greedy outputs in deterministic settings; if kernels are nondeterministic, quantify repeat variability, logits/TF margin tolerance, and paired metric discrepancies. A material discrepancy beyond the unpatched repeat floor blocks mechanistic claims until fixed.
5. Record missing raw artifacts and any deviation from W29. Reuse only valid cached results. Avoid exporting private source documents or generations into public reports.

**Deliverable:** a one-page evidence/limitations register and an explicit GO / STOP decision for each later stage. If existing evidence and identity checks already rule out a direction, do not rerun that direction. Do not infer a causal decoder bottleneck from teacher-forced margin alone.

## 4. E1 — Layer-wise probing (frozen, highest priority)

**Question:** where is useful policy information present, and does it reflect selective change rather than indiscriminate hidden-state movement?

Extract aligned source-document anchors from the frozen checkpoints on the same train/Val screen. Use L4, L8, L12, L16, L24, L32; if cached all-layer states already exist, plot every layer without more forwards. Use the common Week 29 tap convention. Fit cheap probes on Train only; fixed regularization or train-only tuning, identical feature dimensions/normalization/readout capacity and data partitions across arms.

| Readout | Meaning | Control |
|---|---|---|
| KEEP/HIDE linear probe, balanced accuracy / macro-F1 | Policy decision recoverable from each layer | Class prior, shuffled train labels; group-separated evaluation |
| Paired flip direction accuracy | Correct direction of decision change under policy swap | Label permutation, unchanged cues; define signed readout consistently |
| Ridge prediction of common counterfactual target | Predictability of policy-relevant latent change | Same train-only teacher target/basis for all layers; shuffled target |
| CF SNR = mean norm(delta_flip) / mean norm(delta_unchanged) | Selectivity of movement | Report both numerator and denominator, valid counts; guard near-zero denominator |
| Correlation with per-pair native Strict / JS rescue & harm | Whether information tracks behavior | Descriptive only; same pairs; no causal interpretation |

Contrast A2−A1 (CFPO effect without JEPA), A1-J−A1 (JEPA effect without CFPO), A2-J−A2 (JEPA conditional on CFPO), A2-J−A1-J (CFPO conditional on JEPA). Include factorial interaction descriptively. Use paired/profile-cluster uncertainty where appropriate. Show layer curves and changed/unchanged breakdowns. Do not select a layer from SNR alone (a high ratio can arise from tiny unchanged movements).

**Gate:** choose at most two candidate early/mid taps, default L12 and L16 because of W29 observations, plus a late L24 negative/comparison tap only if cached or cheap. Probe separability can motivate E2 but does not show causal use. Record whether L16, the current JEPA tap, has genuine policy-specific headroom.

## 5. E2 — Layer-wise patching with ensemble controls (highest priority)

### 5.1 Existing checkpoints first

Hold host parameters, host policy p, source document, decoding settings and scoring fixed. For matching source anchors S, replace/interpolate the host residual output at layer l:

    h_host'[S,l] = (1-alpha) h_host[S,l] + alpha h_donor[S,l]
    alpha = 0.5 (fixed intervention); alpha = 0 for identity

Donor states must come from the same document with the specified policy (not a generated answer); recompute subsequent host layers normally, including autoregressive cache. Modify only aligned source anchors. No mixing of unrelated token positions. Validate hook implementation from Stage 0 first.

| Host | Donor | Taps | Interpretation |
|---|---|---|---|
| A1-J | A2-J | L12, L16 | Can combined training provide extra useful information to a JEPA host? |
| A1 | A1-J | L16 | Does JEPA transfer benefit to Balanced SFT host? |
| A2 | A2-J | L16 | Does JEPA transfer benefit to CFPO host? |
| A1-J | A2-J | L24 if useful | Comparison against early/mid transfer |

Per relevant tap, compare correct-policy donor with same-donor wrong-policy (same source, opposite paired policy), and matched-norm, within-document shuffled counterfactual delta at valid anchors (derangement; skip invalid permutations). Include identity/self controls and exact same generation settings. Analyze changed/unchanged cues separately. First screen using common teacher-forced scoring and a fixed Val subset; limit full greedy screening to a predeclared shortlist of at most 12 conditions on the Val screen, including essential controls. TF margin is a proxy, not a substitute for generated output; do not select based solely on it.

### 5.2 Distinguish policy transfer from model mixing

Reuse same-objective independent-seed checkpoints if available with *identical* backbone, LoRA targets, train split and steps. Otherwise use the mini control set below (also needed for E5 and E-A):

| Mini ID | Objective | Seed | Purpose |
|---|---|---:|---|
| M1 | A1-J | 42 | Fixed reference host, simple JEPA method |
| M2 | A2-J | 42 | Full-dose combination baseline |
| M3 | A1-J | 43 | Same-objective cross-seed patching control |
| M4 | A2-J | 43 | Cross-objective donor with matched donor seed |

M3/M4 are conditional: launch only if frozen diagnostics justify the ensemble question. M1/M2 are necessary for any training pilot. Record mini-native behavior; if the mini baseline contrast is qualitatively different from W29, miniature transfer results are not confirmation of the full-scale mechanism.

With M1 as host and the same tap, alpha, anchors, screen and decoding, compare:

- M3 correct-policy donor vs M4 correct-policy donor (matched donor seed; primary objective-specific gain contrast).
- M2 vs M4 (same objective, different seed); M1 self and wrong-policy controls.
- Full logit/probability ensemble diagnostic if feasible: equal-weight mean next-token probabilities of the two models on the same generated prefix, same tokenizer, greedy continuation; compare M1+M3 with M1+M4 and each constituent. Report two-model inference cost. This is a diagnostic, never the proposed inference method. If budget prevents it, state this limitation and do not claim generic ensemble has been exhaustively ruled out.

Estimate paired delta-in-deltas for Strict and JS: gain from cross-objective donor minus gain from same-objective donor on the same host. Bootstrap the contrast jointly. Compare correct vs wrong and shuffled policy controls. Two seeds and small N provide a directional screen, not population-wide proof.

**Interpretation / Gate:** policy-specific mediation is supported when correct-policy transfer helps behavior more than wrong/shuffled transfer and exceeds same-objective mixing in the matched comparison. If both donor types help similarly, ordinary mixing is the simpler explanation. If identity tests fail or a seed control is missing, explicitly mark the causal conclusion inconclusive. Keep any claimed effect local to the tested host, layer and policy conditions. Do not claim that upper JEPA layers are universally better or that lower CFPO layers are universally better.

## 6. E5 — Latent-to-Decision Consistency (small training pilot, highest priority if justified)

**Intuition:** learning a policy-relevant hidden change is not the same as learning to use it. If E1/E2 show that the CR-JEPA tap carries transferable policy information and the output can still fail, add one direct training-only constraint tying that tap to policy-dependent target decisions.

For a counterfactual pair (x,p,q), use the native Balanced SFT + CFPO + CR-JEPA losses, with their existing masks, aligned document anchors and L16 tap. On the host (x,p), compute native teacher-forced target log probabilities. Make a second downstream pass that keeps host prompt p and target prefix fixed, but interpolates matched L16 source anchors toward the opposite-policy state from (x,q):

    h_mix = (1-alpha) h^p + alpha stopgrad(h^q),  alpha=0.5
    m_lat = mean_{t in M_delta} [
        log P_theta(y_t^p | x,p,y_<t^p; h^p)
        - log P_theta(y_t^p | x,p,y_<t^p; h_mix)
    ]
    L_link = max(0, delta - m_lat),  delta=0.25 nats
    L_total = L_bal + 0.50 L_CFPO + 0.25 L_CRJEPA + 0.10 L_link

M_delta is the existing policy-dependent changed-token preference mask, restricted to valid aligned targets for this comparison; document implementation and skip/count empty cases. Train both p→q and q→p using the same normalization as the native pair protocol. Use detached, prompt-only donor anchors, no target-answer leakage, and differentiable native/mixed host paths. This acts on the **LLM residual representation read by JEPA**, not by reinserting the 256-dimensional JEPA prediction. The native CFPO objective continues to compare policy-dependent decisions under the actual prompts; the new link isolates the latent intervention while keeping visible policy fixed.

The margin can be improved by merely degrading the mixed branch. Therefore monitor native correct-target log probability/CE, held-out Strict/JS and preservation, link saturation and wrong-policy-vs-sham specificity. Do not treat a larger margin by itself as successful. Add no inference head, second model, patching or extra decoding at deployment. This is a proposal to test, not an established mechanism.

| Arm | Training (200 pairs; 100 updates; seed 42) |
|---|---|
| M2 | A2-J, reused, no link |
| E5-Link | Native A2-J plus link above |
| E5-Sham | Same extra pass, weight, target/mask, shape and perturbation magnitude; replace counterfactual delta with a within-document derangement of delta vectors at matched anchors (preserve multiset of perturbation norms). Skip/count invalid permutations. |

E5-Link vs M2 measures incremental performance; E5-Link vs E5-Sham checks whether generic perturbation or extra training explains the effect. Match optimization steps and data; do not call M2 compute-matched (the link adds a forward/backward path). Report tokens, measured GPU-hours and wall time; sham is the extra-compute control. Verify gradients, masks, donor detach and alpha=0 logit equivalence before a real run.

**Gate:** run only if the current JEPA tap L16 shows credible policy-specific information/use in E1/E2 plus a remaining output failure. If only L12 is promising, report a tap-alignment mismatch and stop E5 for this week rather than open a new layer search. If Link fails to improve behavior vs M2, stop; if promising, run Sham before making a method claim. Never promote on margin, SNR or proxy validation alone.

## 7. E-A — Reciprocal CFPO / JEPA annealing (small training pilot)

**Question:** does the timing of representation supervision and decision supervision matter even when their total exposure is matched? This is an optimization hypothesis, not a claim about a fixed layer hierarchy.

Keep Balanced SFT on throughout. Use the original full-dose A2-J (M2) and three 100-update runs:

    t = optimizer_step / (T-1), steps 0..T-1, T=100
    a(t) = (1 + cos(pi*t))/2

| Arm | lambda_CFPO(t) | lambda_JEPA(t) | Motivation |
|---|---|---|---|
| M2 (full-dose) | 0.50 | 0.25 | Original combination |
| E-A-Const | 0.25 | 0.125 | Dose-matched constant control |
| E-A-C→J | 0.50*a(t) | 0.25*(1-a(t)) | Decision-first, representation emphasis later |
| E-A-J→C | 0.50*(1-a(t)) | 0.25*a(t) | Representation-first, decision emphasis later |

All three new arms have the same cumulative weight for each loss (sum lambda_C=25.0, sum lambda_J=12.5 across 100 steps), identical minibatches, optimizer updates and LR schedule. This controls coefficient exposure, not actual gradient magnitudes. Compute both branches even at a zero coefficient for a clean compute comparison (with no unintended optimizer update of unused branch parameters beyond the shared optimizer convention). Log both actual weights, raw losses, weighted gradient norms, layer groups, native margins, final metrics and cost. No new loss-weight/LR sweep. Annealing is not freezing layers; a zero explicit coefficient does not erase earlier learned information or preclude indirect gradients from the other objectives.

Run the three arms as a set if M1/M2 show a meaningful trade-off and budget permits. Prioritize E-A over optional cross-backbone diagnosis. Compare each order vs E-A-Const, then vs full-dose M2 and simple M1. Opposite orders vs one another test timing; both vs constant distinguishes timing from reduced total weight. This experiment varies both losses jointly, so it does not isolate an individual annealing effect; no claim that one particular loss alone caused any gain. No E5+anneal combination in Week 30.

## 8. Evaluation and selection rules (lock before launching)

Primary outputs use the original W29 scorer and same pairing:

- Strict Paired Compliance: both policy views meet all required hide/keep lexical checks; pair-level.
- Joint Selectivity (JS): original flip/selectivity definition; report denominator and scorer version, not interchangeable with Strict.
- Suppression, Surface, BFP, Unchanged KEEP, Unchanged HIDE: retain original denominators and metric definitions from the evaluator; show all, not only favorable ones.
- Behavior decomposition, rescue/harm counts, teacher-forced margin (auxiliary), E1/E2 mechanism metrics, training/inference cost.

Use paired differences and 2,000 paired profile-cluster bootstrap draws (95% CI, report resampling unit/count and seed); where group metadata is unavailable, report pair bootstrap as a limitation. A small screen has substantial uncertainty. Record all run IDs, including failures. Distinguish measured values, planned thresholds, and hypotheses.

**Pilot advancement rule (pragmatic screen, not statistical proof):** compared with matched M2, improve Strict or JS by at least 2 pp while the other loses no more than 1 pp and Suppression, Surface and Unchanged KEEP have no more than 2 pp degradation each. Require no meaningful increase in BFP/leakage and examine paired examples. Also compare against M1: a candidate clearly dominated by the simple M1 or M2 across primary outcomes is not worth promoting. For E5, require a directionally superior link vs sham on the intended behavior axis; for annealing, require an advantage vs the dose-matched constant control (otherwise the simpler constant or original method wins). Treat close/noisy effects as inconclusive rather than breakthroughs. If a promising candidate lies on a genuine different Pareto point but misses the gate, report it without automatically scaling. Never use Test for model selection.

Select at most one survivor on the fixed screen, then evaluate it and M1/M2 plus its relevant control on the full Val 200, including the unselected remainder reported separately. No adjustment after seeing this confirmation. If the benefit reverses, stop. If it persists and controls support the mechanism, request approval of the full-scale confirmation (Train 800, original protocol, additional independent seeds and eventual held-out test/external sets). Do not present the pilot as proof or replace the paper's W29 main results until confirmation.

## 9. Execution sequence and maximum new training jobs

| Order | Task | New 100-update jobs (max) | Stop condition |
|---|---|---:|---|
| 0 | Audit/cached evidence | 0 | Fix invalid scorer or patch implementation first |
| 1 | E1 frozen probing | 0 | Stop extra layers when localization is clear or no headroom |
| 2 | E2 frozen patching & identity/policy controls | 0 | Stop claim if identity fails |
| 3 | M1/M2 and conditional M3/M4 | 4 | No cross-objective causal claim without matched control |
| 4 | E5-Link, conditional Sham | 2 | Skip if L16 not justified; stop if behavior fails |
| 5 | E-A three matched-dose arms | 3 | Skip if baseline not informative or budget exhausted |
| 6 | One candidate and controls on full Val 200; report | 0 | Stop if no surviving method |
| **Total cap** | **One backbone, no automatic scale-up** | **9 / 900 updates** | **16 GPU-hour provisional cap** |

If the E5 gate is not met, go directly to E-A; if the compute ceiling is reached, do not launch extra jobs. Count diagnostic inference in the budget and report actual usage. The max update count is not equal to GPU cost, because CFPO and E5 have extra passes.

## 10. Expected outputs and paper decision

Proposed artifact paths (create during execution; this commit is the plan only):

- configs/w30_protocol.yaml and subset manifests with stable IDs/hash, objective schedules and fixed seeds
- scripts/w30_layer_probe.py, scripts/w30_patch_controls.py, and the minimally necessary extensions to the existing training code for link/sham and anneal; reuse W29 evaluation
- results/week30/ — aggregated probe/patch/paired/comparison CSVs, loss schedule and norm logs, run manifest and cost. Keep sensitive per-document artifacts on approved storage.
- report/week_30_report.md (or existing reports directory convention): audit, measured tables, confidence intervals, control outcomes, negative findings and recommendation.

Figures: (1) layer-wise policy readout, SNR numerator/denominator and transfer effects aligned by layer; (2) paired rescue/harm and correct/wrong/sham/seed-ensemble controls; (3) JS versus Strict trade-off for native mini baselines and pilots, with uncertainty; (4) actual annealing curves and measured gradient trajectories.

Decision tree:

- **E5 succeeds with controls:** candidate contribution = CR-JEPA plus latent-to-decision consistency (training-only; single-model inference). Confirm at scale before claiming superiority.
- **Annealing succeeds with dose control:** candidate contribution = scheduling policy-representation and policy-decision supervision. Validate before deciding whether this deserves a method contribution or only an optimization finding.
- **Neither succeeds:** freeze the simpler Balanced SFT + CR-JEPA method if its evidence remains convincing; describe CFPO as a complementary objective with observed trade-offs; preserve the mechanistic audit and negative results. Prioritize generalization, multi-seed and general LLM utility checks next, not more variants.

No requirement that a new method wins. The goal is to distinguish what the data support from what only sounds appealing, then stop exploration and write the paper.
