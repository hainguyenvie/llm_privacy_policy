# Week 20 Research Plan — Exploratory Geometry Learning for Policy-Conditioned Disclosure

> **Status:** PLANNED — continuation of `week_19_research_plan.md` and `week19_report.md`.
>
> **RQ1 (retained):** How are policy-dependent disclosure decisions geometrically represented within LLMs?
>
> **Week 20 question:** Can explicit geometric objectives, structured unit–rule interactions, or combinations of existing representations improve policy-conditioned disclosure behavior under matched experimental conditions? Which information is accessible to alternative probes before and after optimization?
>
> **Objective:** Screen competing geometry-learning hypotheses without assuming an optimal geometry. Measure representation/readout headroom, audit Week 19 failure cases, fit small external projectors/readouts under controlled objectives, and record predictive and geometric measurements. This is an exploratory experiment week, not a finalized method proposal or a confirmatory paper experiment.
>
> **MANDATORY REPORTING RULE — RESULTS ONLY.** The executing coding agent must report numerical measurements, exact configurations, definitions, denominators, coverage, run statuses, reproducibility records, and factual implementation limitations only. **Do not write interpretations, opinions, discussion, conclusions, findings/takeaways, causal or research claims, novelty claims, hypothesis acceptance/rejection, recommendations, winning-method selections, or a next-week plan.** Do not explain why one method is better or worse; do not infer an optimal geometry. Do not convert a numerical association into a mechanism claim. Include negative, null, contradictory, unsuccessful, and incomplete results. Numerical best/second-best formatting within matched panels is allowed; it is not a method verdict. There is no required performance improvement, no target score, and no obligation to outperform all baselines. Interpretation and research decisions belong exclusively to the researcher.

---

## 1. Scope and recorded Week 19 references

Downstream task remains `(document x, natural-language disclosure policy p) -> sanitized_text`. Week 20 retains the diagnostic task `(x,p,u_i) -> s_i`, where `u_i` is an aligned information unit and PROTECT = 1 / PERMIT = 0 on supported binary cases. Gold unit boundaries are available for representation pooling. Gold decisions are never inputs. This is **oracle-unit representation analysis**, not sensitive-span discovery or end-to-end sanitizer evaluation.

Do not assume privacy is an intrinsic binary property of an information embedding, a single direction, a fixed region, or any other preselected shape. Test explicit constraints on unit–rule representations, their relationships, and their response to policy changes. Preserve the original RQ; learned external geometry is distinct from geometry naturally present in a frozen LLM.

### 1.1 Reference measurements (not new Week 20 results)

| W19 panel | Recorded configuration | B1 | B2 |
|---|---|---:|---:|
| T6 QuasiLeak regular | P3/F3 factorized, N0, k=256, independent scope encoding, seed-mean AUROC | .942 | .968 |
| T6 QuasiLeak unseen unit-label | Same configuration, AUROC | .502 | .517 |
| T7 Privasis | F3 applicability Top-1 | .230 | .232 |
| T7 Privasis | F3-direct applicability Top-1 | .327 | .389 |
| T7 Privasis | Text-derived rule action accuracy (F3) | .986 | .986 |
| T8 QuasiLeak | F3 ensemble AUROC / paired flip / unaffected both-correct | .950 / .845 / .879 | .975 / .896 / .915 |
| T8 Privasis | N1 full logistic AUROC / paraphrase both-correct | .993 / .951 | .908 / .813 |
| T8 Privasis | F3 within-policy AUROC / paraphrase flip rate | .554 / .231 | .537 / .255 |
| T9b QuasiLeak synthetic | P2 target flip / swap joint flip / unaffected both-correct | .557 / .270 / .640 | .585 / .440 / .660 |
| T9b QuasiLeak synthetic | F3 target flip / swap joint flip / paraphrase flip | .500 / .000 / .823 | .500 / .000 / .685 |
| T4b QuasiLeak B1 L18 | Native N1 SVD raw rank-1 vs supervised rank-8 probe AUROC | .497 vs .741 | — |

Keep seed-mean, ensemble, OOF, original and synthetic metrics separate. W19 T2 and T8 report different B2 Privasis N1 AUROCs (.920 vs .908); reproduce/audit exact panels, not silently reconcile them. W19 oracle-binding on QuasiLeak reports AUROC 1.000 but Macro-F1 .729 and paired flip .548; verify threshold, ties, eligibility, IDs and scoring before using it as a diagnostic reference. Do not infer a bug solely from these numbers.

### 1.2 Fixed boundaries

- Frozen backbones; deterministic forward passes, no `generate()`, external API calls, LoRA, backbone updates, activation injection, steering, or end-to-end generation. Train small external projectors, auxiliary heads, relevance scorers and fusion readouts only. A JEPA-style predictor is not required; covariance/Gaussianity objectives here are external representation regularizers, not evidence of JEPA training.
- Primary data: QuasiLeak-Bench and Privasis-Zero. No PEEP-LONG/PEEP-Probes. Do not expand to secondary benchmarks by default.
- Keep N1, F3, P2 and G3 as distinct baselines. Oracle arms are diagnostic references only. F3-direct uses extra train-time applicability labels, not gold inference-time rules.
- No claim that external learned geometry is the native mechanism of an LLM; no deployment claim while gold unit boundaries are used.

## 2. E0 — Asset, split, parser and counterfactual audit

### 2.1 Assets and split protocol

| Item | Reference configuration |
|---|---|
| B1 | `nvidia/Privasis-Cleaner-4B` @187da88f, 36 layers, D=2560, primary L23 |
| B2 | `meta-llama/Llama-3.1-8B-Instruct` @0e9e39f2, 32 layers, D=4096, primary L16 |
| QuasiLeak | `quasileak_shift`, SHA prefix `40d3df0e9dfa`; W19 frozen evaluation panel 500 source pairs, 1,772 eligible group-arms under historical binary mapping |
| Privasis | `privasis_zero`, SHA prefix `7bee22ae48c9`; 300 docs, 1,410 aligned paired units in common panel |
| W19 artifacts | `w19_manifest.yaml`, split/feature manifests, rule parse audit, predictions, checkpoints, counterfactual manifest, scoring scripts |

Verify hashes, revisions, exact input templates, precision, pooling, offsets, layer indexing and cache compatibility. Reuse compatible cached features; preserve W19 assets read-only. Reproduce F3, N1 and P2 on a small fixed panel before new fitting; include saved-prediction rescoring and one fitting sanity check where feasible. Record differences and tolerance. Keep original binary mapping and explicit PROTECT/PERMIT panel distinct; do not relabel neutral units or unsupported rule cases.

- QuasiLeak: reuse the profile-grouped W19 train/validation/test inventory and four leave-two-attributes-out folds. Audit held-out family appearance in training unit labels, document context and policy clauses; label unit-label held-out separately from strict family exposure. Do not report strict policy-text exclusion when unsupported (W19 policies include the held-out scopes). Record `UNSUPPORTED_SPLIT` where necessary.
- Privasis: reuse five document-grouped outer OOF folds and supported strict document-family-exclusion panels. Both paraphrase arms remain in the same fold. Inner grouped validation only for every fitting decision. Do not describe OOF as zero-shot.
- W19 original and synthetic test results have already been inspected. Treat them as reused diagnostic panels, not untouched confirmatory evidence. Do not fit on them, select settings from them, or create train augmentations using their documents. If an actually untouched official holdout exists, reserve and identify it; otherwise report that no new untouched holdout was available.
- Lock run matrix, seeds, validation rules and resource limits before scoring. Group all variants and repeated units by source document/profile. All projections, normalization, thresholds, hyperparameters, anchor parameters and candidate selection must be trained/selected on the fit/validation partitions only.

### 2.2 F3 implementation and score-path audit (required before geometry screening)

For W19 F3, let `h_i` be the N0 document-only representation; `k_j=Enc(scope_text_j)`; `a_j=+1` for PROTECT, `-1` for PERMIT. Relevance logits and final scores are:

```
l_ij = (U_h^T h_i)^T (U_k^T k_j) + b_R
R_ij = sigmoid(l_ij)                   # applicability diagnostic
alpha_ij = softmax_j(l_ij)             # across parsed rules, not gold-masked
s_i = sum_j alpha_ij * a_j
p_i = (s_i + 1)/2
```

Audit actual W19 implementation against this definition; record any deviations. On fixed units, check the following with tiny hand-computable examples and saved original/synthetic cases:

| Check | Required logged quantities |
|---|---|
| Action-only flip | Raw policy, parsed scope strings and IDs, action vector, scope feature hashes, N0 feature hash, logits, alpha, final score |
| HK ↔ KH swap | Two different units and scopes, weight vectors, opposite signed responses, per-unit correctness, joint correctness |
| Equivalent paraphrase | Parsed scope/action consistency, scope feature changes, relevance distribution change, score and decision changes |
| Irrelevant rule addition | Existing logits/weights, new-rule mass, normalization effect, score response |
| Parser and matching | Rule count/order, duplicates, no-match/default cases, exceptions/conflicts, unsupported cases, gold mapping coverage (evaluation only) |
| Threshold and metric | Probability conversion, exact ties, shared threshold across paired arms, oracle fixed-threshold results, score sign, alignment IDs, metric denominators |

On identical scopes and fixed N0 features, verify whether action flips leave the relevance logits invariant. For a single action flip with all weights fixed, check `Delta s_i = alpha_ij * Delta a_j` numerically. For rule addition, softmax renormalization may change previous weights even if their logits are unchanged; log it rather than assuming invariance. Verify non-finite values and accidental constant or broadcasted scores across units. Audit the W19 F3 zero joint-swap and high paraphrase-flip panel, and the oracle metric discrepancy from Section 1.1.

Do not fix results in-place. If a reproducible implementation error is found, preserve original metrics, record code diff and reproduction test, version the correction and run all affected comparison arms consistently. Otherwise record exact observed checks. No diagnosis narrative in report.

## 3. E1 — Headroom probing before new geometric learning

### 3.1 Common probe targets and feature layouts

| ID | Input | Purpose / measurement |
|---|---|---|
| N0 | Document-only pooled unit states | Policy-independent information access |
| N1 | `[Policy]+[Doc]`, pooled document-unit states | Native policy-conditioned access |
| N0+S | N0 unit feature + independently encoded action-free scope | Pairwise rule applicability |
| NS-all | `[All action-free scopes]+[Doc]`, pooled unit states, independent scope vectors | Contextual scope-conditioned applicability without actions in input |
| NS-pair (optional) | `[One action-free scope]+[Doc]`, pooled unit states | Per-rule contextual matching; record extra forward passes |

NS-all scope ordering must be independent of action values. Strip actions without inserting gold family names or labels; preserve scope text/context needed to determine applicability. Audit whether scope-only construction changes semantics or exposes polarity via retained wording. Mark unsupported for cases that cannot be faithfully factorized. N1 applicability probes may access action context; report separately from action-free probes.

Probe two targets separately: (a) disclosure decision, using only eligible unit labels; (b) rule applicability, using independently annotated relevant/non-relevant unit–rule pairs where supported. Do not infer applicability from agreement with PROTECT/PERMIT. Distinguish multi-applicable pairs and unresolved/no-match cases. Unlabeled pairs are not automatically negatives.

### 3.2 Probe matrix (no full Cartesian product)

| Probe | Representation | Fitted component |
|---|---|---|
| Q0 | Original pooled features | Fixed cosine/distance; train-only calibration if used |
| Q1 | N0/N1 or concatenated N0+S features | Regularized logistic linear probe |
| Q2 | N0+S | Low-rank bilinear relevance probe (F3-type) |
| Q3 | Same features as Q2 | Parameter-matched nonlinear pair MLP |
| Q4 | N0+S, full raw widths | Regularized linear / low-rank pair readout; compare k=64,256,full |
| Q5 | NS-all | Same bilinear relevance scorer as Q2 |
| Q6 (optional) | Token-level unit/scope states | Max/mean token similarity, shallow attention pooling |
| Q7 (optional) | NS-pair | Same small pair classifier; extraction cost recorded |

Use middle layers for main comparisons; for layer headroom probe three depths (25%, middle primary, 85%) with exact indices recorded, then use validation-only selection if any additional layer is chosen. Avoid dense full-width pair matrices: use factored rank-8 maps. Linear-on-concatenation is an additive control, not a general interaction model. Compare matched feature width and parameter budget wherever feasible; label unmatched panels. Include random frozen projector and train-label permutation controls on a small subset if feasible. No assumption that probe accuracy identifies causal use by LLM generation.

For each probe report applicability AUROC/AUPRC, Top-1, Recall@k, MRR, per-family coverage and train/validation/test metrics; report disclosure P1–P4 after applying the same text-derived actions where the probe outputs rule relevance. Include Q0 and F3-direct in the annotated-training subset. Oracle binding/action are separate diagnostics, not selectable methods.

## 4. E2 — Common geometry-learning scaffold and supervision regimes

Primary scaffold: F3 on N0+S, frozen backbone, independent action-free scope encoding, shared projectors `z_i=f_theta(h_i)`, `v_j=g_phi(k_j)`. Use k=256, rank/latent width r=8 as initial matched setting; k=64 sensitivity panel where budget permits. Raw/full-width experiment separate. Use same preprocessing, training support, classification loss and scoring convention for loss-only variants. Start from the same seeded projector initialization per matched arm; if adding nonlinear capacity, include a matched-capacity BCE-only control.

```
L_total = L_decision + lambda_app * L_app + lambda_geo * L_geo
```

- W (weak regime): `L_decision` is unit-level BCE only; no gold applicability for fitting. Geometry objectives requiring true positive/negative rule pairs are not valid in this regime. Counterfactual pairs with known unit-decision labels, exact action-free scope identity, verified equivalent scope paraphrases, or unsupervised regularization may be used when permitted below. Do not create pseudo applicability from test labels or decision agreement.
- A (annotated regime): `L_app` uses audited train-only rule applicability labels (binary relevance BCE or multi-positive contrastive objective); common annotated subset for all matched arms. Compare against `F3-direct` reproduction and a matched `BCE+L_app` control with identical labels, examples and parameter count. Keep results from W and A separate; report annotation cost/coverage. If no reliable labels, mark unsupported rather than inventing them.
- C (counterfactual-training regime): build paired variants from fit sources only, with verified decision labels and scope/action provenance. Each candidate has a matched BCE-only augmentation control trained on exactly the same examples. No W19 test sources, policy variants or test-derived anchors. Validation variants originate from validation sources only.

For loss-only experiments retain F3's relevance logits and action aggregation at inference. Architecture/scorer changes have separate controls; do not call them pure loss ablations. All losses normalized by valid pair/sample counts; log raw and weighted terms, gradient norms on a small audit batch, training curves, and numerical stability. No hidden use of gold rule masks or learned per-family IDs at inference.

### 4.1 Common training settings

Use seeds `{15,42,67}`. Initial default W19 settings: AdamW, batch 128 (document/pair grouped for pair objectives), max 50 epochs, patience 5, LR `{3e-4,1e-3}`, WD `{0,1e-4}`. If constrained, use one predeclared shared LR/WD from W19 reproduction and log choice. Geometry loss weights `{0.01,0.1,1.0}` after fixed train-only scale normalization; keep validation trial budget comparable. Rank sensitivity `{8,16,32}` only on a small predeclared subset, not a Cartesian sweep. Temperature/margin fixed initial settings below; optional small validation sweep with equally bounded controls. All calibrations fit validation only, with shared threshold across paired arms. Use validation macro-F1 as default predictive selection criterion, with a documented deterministic tie rule; separate applicability selection panel optional. No weighted composite of P1–P4 or target improvement. In screening, select hyperparameters within each method, not a research winner.

## 5. E3 — Single-objective geometry screening

The following are competing hypotheses to test, not predicted findings. Use distinct experiment IDs W20-G0…G8 (not W18 G1–G10). Retain all attempted rows including failed training or unsupported data. Priorities are execution-budget choices, not scientific rankings.

### G0 — Controls (required)

Reproduce F3-W, F3-direct/A, P2 rule-set, N1 full logistic, G3 k64 and k256, CTRL-P (policy only), CTRL-D (document only), uniform/cosine F1/F2, and matched-capacity CTRL-MLP as available. Oracle O1/O2/O3 separate. Use cached predictions if compatible and clearly marked; otherwise rerun. All new variants compared against their supervision- and representation-matched controls.

### G1 — Minimum-distance / contrastive alignment (required, A)

Question: Does an explicit unit–scope distance constraint change applicability, transfer or policy-conditioned metrics relative to the same label-supervised F3?

For verified positive pair set P and negative pair set N, use normalized latent vectors for auxiliary distance only, `d_ij = ||normalize(z_i)-normalize(v_j)||_2`:

```
L_dist = mean_P d_ij^2 + mean_N max(0, m-d_ij)^2
```

Initial margin `m=1`. Compare against multi-positive InfoNCE/listwise contrastive alignment with temperature 0.1, masking unknown/multi-applicable negatives correctly, and the no-geometry A control. Include hard negatives of similar scopes when independently verified, with fixed sampling shared across applicable arms. Do not define positive pairs by shared PROTECT/PERMIT label. Report both relevance metrics and distance distributions. The normalization control uses identical normalized scoring if normalization is also added to the decision path.

### G2 — Common intersection / semantic anchor (required, A)

Question: Does requiring relevant unit–scope connections to approach a common semantic anchor change binding or invariance relative to point-distance alignment?

For distinct relevant pairs of the same semantic relation, let `d=v-z`, and an action-independent anchor `c=A_psi(k_ref)` predicted from a canonical scope text available without gold unit labels. Canonical views must be independently verified equivalents of the rule; never use a family-specific learned lookup or test-group centroid. Use the same anchor mapping for unseen scopes. If canonical reference text is unavailable, use the scope's own embedding through a separate shared anchor map and record that variant. Multiple independent source units and rule views per group are needed; report actual group support. Exclude degenerate zero-length segments from the segment calculation, count them and penalize collapse separately.

```
t* = clip(((c-z) dot d)/(||d||^2 + eps), 0.2, 0.8)
D_seg = ||c - (z+t* d)||^2
L_intersect = mean_P D_seg + mean_N max(0, m_c - sqrt(D_seg+eps))^2
```

Use bounded/normalized coordinates and initial `m_c=0.5`. The interior restriction avoids satisfying the loss solely at one endpoint. Compare `G2-segment` to `G2-midpoint` (`t*=0.5`) and a parameter-matched anchor head without intersection regularization if feasible. Train all anchors/maps only on training data; at inference generate them from rule text if used for scoring. Primary variant keeps F3 scoring unchanged (auxiliary constraint only). Optional separate anchor-distance scorer must have its own matched control. Include a small, fixed anti-collapse variance floor on unnormalized projections, shared with the corresponding control, and report segment lengths, anchor variance, near-zero segment count, endpoint/interior distribution, positive/negative distances and effective rank. Do not treat a trivial shared endpoint, a collapsed anchor, or a visually crossing 2D projection as evidence of a meaningful intersection. Do not require anchors to follow a Gaussian in this first ablation; test separately in G5 or a predeclared combination.

### G3 — Gaussian scope geometry (required, W; optional A mirror)

Question: Does a rule-conditioned distribution give different measurements than a point-based relevance scorer?

Generate `mu_j` and, for the diagonal variant, `logvar_j` from action-free `k_j` using shared small maps. Represent the unit as point `z_i`. Compare point Euclidean logits, fixed isotropic Gaussian logits, and learned diagonal Gaussian logits:

```
l_ij = -0.5 * sum_d ((z_id-mu_jd)^2 / var_jd + log(var_jd))
var_jd = exp(clip(logvar_jd, -4, 4))
```

Use latent width r=8, bounded variance, finite-value checks; optionally regularize log variance toward zero with fixed small weight (report exact setting). Fixed unit-variance Gaussian and negative squared-distance scores differ only by scale/additive constants; keep temperature matched and do not present them as independent geometric evidence. Include matched extra-capacity control for learned covariance map. No per-family Gaussian lookup, no unconstrained full covariance, no mixture in required runs. Report variance quantiles, covariance condition proxy, likelihood/logit ranges, relevant vs irrelevant distance/likelihood, calibration and P1–P4. A learned covariance is not automatically calibrated epistemic uncertainty.

### G4 — Relational displacement (secondary, A)

Question: Does the geometry of `d_ij=z_i-v_j` carry usable information beyond the dot product?

Construct pairs of independently verified relevant relations within the same scope-equivalence group (different source documents/views where possible). Compare `L_rel = mean ||d_ij-d_i'j'||^2` plus a margin between verified relevant and irrelevant displacement examples, to the matched distance baseline. Include normalized displacement direction or low-rank relational subspace only as a separate optional ablation. No universal displacement assumption; report norm, cosine, spectrum and transfer by group. Hold unit–scope embeddings separate from native policy-induced state difference `h(p')-h(p)`; these are different objects. Use matched anti-collapse regularization and report zero-length rates.

### G5 — Representation distribution regularization (required, W)

Question: Does shaping the marginal latent distribution affect usable unit–scope interactions?

Fit baseline F3 with either variance/covariance regularization or a Gaussianity objective. Compute statistics on unique projected units and unique scope views separately, not repeated copies of identical scope tokens. Use sufficient sample count per batch; report effective sample sizes.

```
L_var = mean_d max(0, 1 - sqrt(Var(z_d)+eps))
L_cov = mean_{d!=e} Cov(z)_{de}^2
L_vc  = L_var(z)+L_cov(z)+L_var(v)+L_cov(v)
```

Use epsilon `1e-4` and log exact weighting. Optional mean/covariance matching `||mean(z)||^2 + ||Cov(z)-I||_F^2/r` is a distinct second-moment arm, not a test of Gaussianity. Optional SIGReg-style arm only with a verified implementation of the actual objective; if using an empirical random-projection characteristic-function Gaussianity penalty, label it explicitly as a separate approximation, document directions/grid/weighting, and do not call it exact SIGReg. Use BCE-only same projector and initialization; no train-time gold applicability required. Log variance, off-diagonal covariance, mean norm, effective rank, and optional projected Gaussianity statistic with fixed train-independent evaluation directions. Distinguish global marginal regularization from G3 per-scope distribution scoring. Do not assume isotropy or normality is inherently desirable.

### G6 — Counterfactual geometry / behavior constraints (required, C)

Question: Can explicit constraints on responses to policy changes modify P2–P4 without assuming a particular latent shape?

Build verified training-only counterfactuals from independently annotated source units: single action flip, balanced HK↔KH action swap, equivalent scope paraphrase, independently irrelevant rule addition. Include paired BCE-only augmentation control. Record how many train/validation pairs of each type exist, and how labels were established. Do not use unsupported exceptions, invented paraphrases or arbitrary inferred neutral labels. Use action-free scope identity for exact action flips; preserve semantic scope and rule priority. Use fixed templates and deterministic generation if trustworthy; no external LLM judge/API.

With signed score `s=2p-1`, `y' in {-1,+1}` and verified changed-unit pairs:

```
L_flip = mean_changed max(0, m - y'*(s'-s))    # m=0.5 initially
L_inv  = mean_equivalent (s'-s)^2
L_sel  = mean_unaffected (s'-s)^2
L_cf   = L_flip + L_inv + L_sel                 # average each valid term separately
```

Keep BCE on both arms; if a pair type is unsupported, omit only its loss arm with explicit status/coverage. Compare single-term variants and combined G6 if feasible. Optional swap-direction margin for eligible two-unit pairs, with BCE on both units. Optional relevance-level consistency only between independently verified aligned scope distributions; do not equate weights when a new rule changes the denominator. For N0 exact action flips, relevance invariance may be structural; log whether the proposed term is identically zero rather than counting it as extra training signal. Scores/representations are external; no native-state intervention.

### G7 — Token-level alignment / optimal transport (secondary, budget dependent)

Question: Does pooling discard information accessible to token-level scoring?

Extract aligned token states for information units and scope phrases at the same frozen layer, with context as in baseline. Cache only required token features and lengths; no full attention matrices. Use shared projectors, consistent token/special-token masks. Run mean-pooling control, max/mean pairwise cosine and simple trainable token-attention pooling before optional OT. For unit tokens a and scope tokens b, cost `C_ab=||normalize(z_a)-normalize(v_b)||^2`; balanced entropic OT with uniform token masses as a control, then partial or unbalanced Sinkhorn transport permitting unmatched tokens. Predeclare entropy regularization and transport-mass/penalty parameters on validation; ensure positive transported mass, report marginal residuals, convergence, cost normalization by transported mass and failures. Score relevant pairs by transport cost with train-only scale; apply same action aggregation. Record token lengths, truncation, latency, memory, transport mass and all relevant metrics. Do not assume token-level alignment captures implicit evidence; report explicit vs indirect groups separately.

### G8 — Native + structured interaction (required core variant, W)

Question: Do action-free contextual features or combined native/structured scores provide complementary accessible information?

- G8a (core): replace N0 unit features with NS-all from E1; keep independent action-free scope vectors, F3 scorer and external action aggregation. Match projector dimensions/parameters; compare N0 F3 and N1 logreg. Report action-blind construction coverage and extraction cost. Optional NS-pair with separate compute panel.
- G8b (secondary): calibrated late fusion `p=beta*p_N1+(1-beta)*p_F3`, `beta in {0,.25,.5,.75,1}` selected on validation. N1 encodes full policy; F3 sees N0+S. Do not assume fusion preserves action-factorization properties. Compare endpoints and fixed 0.5 control. Cost includes both branches.
- G8c (optional): P2 learned per-rule signed logits + F3 explicit-action score via matched small fusion. Use validation-only weights; keep P2 and F3 endpoints. N1→F3 distillation optional only if using out-of-fold teacher predictions on training sources (never test predictions as targets), with standalone student and matched BCE control.

## 6. E4 — Predeclared combinations (secondary; no agent-selected winner)

If resources permit, run the following fixed combinations after single-objective screens, regardless of test outcomes. Do not choose combinations because a W19/W20 test metric improved. Skip with explicit reason if a component is unavailable. If a new combination is desired after inspection of results, it belongs to a researcher-approved later experiment, not autonomous agent work.

| ID | Combination | Required comparison |
|---|---|---|
| C1 | G1 distance + G6 counterfactual | Same A+C labeled/augmented data: BCE+app, G1-only, G6-only |
| C2 | G2 midpoint/segment + G5 variance-covariance | Same A regime, anchor and capacity controls, each loss alone |
| C3 | G3 diagonal Gaussian + G6 invariance | Same C training pairs; Gaussian-only and invariance-only controls |
| C4 | G8a NS-all + G1 distance | Same A regime; N0+G1, NS-all BCE+app, N0 BCE+app |

Use the previously validation-selected hyperparameters of component arms or predeclared equal normalized weights, not test-based retuning. Log any extra parameter/extraction cost. No requirement to execute all combinations; do not substitute unregistered variants to produce better scores.

## 7. E5 — Post-training probes and descriptive geometry

Freeze each trained external projector. Fit identical fresh probe families (linear, bilinear, small matched MLP, fixed cosine/distance and optional kNN) on train-only transformed embeddings; evaluate regular and held-out panels. Compare against original features and BCE-only projected features, with matched latent width/rank and comparable input information. For pair probes use the same applicability annotations and split. Keep probe training separate from projector fitting. Report performance by probe capacity; no claims about causal reasoning or discovery of an optimal manifold.

For each required geometry arm report supported diagnostics:

| Measurement family | Metrics |
|---|---|
| Representation health | Per-dimension variance, mean/norm quantiles, covariance eigenvalues, effective rank, near-zero norms, non-finite counts |
| Relevance geometry | Relevant/irrelevant pair distance, cosine/logit distributions, scope-view stability, nearest-rule accuracy, Top-1/MRR |
| Intersection | Interior closest-point parameter, anchor and segment length distributions, positive/negative anchor distances, collapse controls |
| Gaussian | Variance distribution, Mahalanobis distance and log-likelihood, optional held-out projected Gaussianity statistic |
| Transfer | Per-family held-out probe metrics, seed/fold SD, shared-projector subspace angles where coordinate systems are comparable |
| Counterfactual | Relevance distribution changes, action-aligned score changes, target/unaffected response distributions and paired metrics |

Use train-fitted PCA or other predeclared projection for optional scatter plots; plot held-out features with fixed axes across variants within a common coordinate system where justified. If spaces differ, use separate panels, no false coordinate alignment. Do not infer high-dimensional geometry from 2D appearance. Compare before/after projector learning, not before/after changes in frozen LLM activations. Save measured distributions and plots even if overlap is large or no improvement occurs.

## 8. Evaluation protocol — P1–P4, practicality and uncertainty

Reuse audited W19 metric definitions and eligible sets. Keep original and synthetic counterfactual panels separate, and regular vs unseen-unit-label vs strict-doc-exclusion separate. Report full eligible and common unambiguous/annotated subset panels; include exclusion coverage. Do not hide difficult or unsupported cases. Report paired metrics only when both arms are valid and log denominators.

| Property | Required metrics |
|---|---|
| P1 Separability | AUROC, Macro-F1, AUPRC, PROTECT/PERMIT recall, within-policy macro AUROC, balanced AUROC |
| P2 Sensitivity | Paired flip (both decisions correct), direction-specific KEEP→HIDE / HIDE→KEEP, signed probability response, same-document joint swap/flip |
| P3 Invariance | Paraphrase flip rate, paraphrase both-correct, mean absolute probability change; equivalent scope relevance change |
| P4 Selectivity | Unaffected stability AND both-correct by true class, false-mask rate on PERMIT units, target-vs-unaffected score changes / DiD |
| Binding | Applicability AUROC/AUPRC, Top-1, Recall@k, MRR, action accuracy, relevant/irrelevant counts, unsupported parser coverage |
| Generalization | All supported P1–P4 on held-out families, per-fold support, exact training exposure, delta from matched regular panel |
| Practicality | Trainable parameters, input/latent width, feature cache size, number of LLM forward passes, extraction/fitting/readout latency, peak memory, annotation requirements, parser coverage |

For shortcut controls retain policy-only, document-only, uniform rules, matched policy shuffle and same-document mixed-label/balanced metrics as in W19. Run on core new arms where supported; zero paraphrase flips from policy-blind models are not evidence of useful invariance. Do not treat a shuffled policy as a valid alternate-policy gold example. Score all mandatory variants on identical fixed eligible test panels. No composite score, no minimum score, no required wins. A method with lower regular AUROC may have different P2–P4 or cost measurements; report all without deciding the preferred trade-off.

Report per-seed values, seed mean ± SD, and ensemble point estimate + matching 95% CI as distinct estimands. For main matched contrasts use paired cluster bootstrap (2,000 replicates, fixed seed), grouped by source profile for QuasiLeak where applicable and by source doc for Privasis; all paired units and arms stay together. Report raw deltas, CIs, matched support and fold/seed coverage. OOF bootstrap is held-out sampling uncertainty, not full refit uncertainty. Do not add significance narrative or causal claims.

## 9. Execution schedule and budget

Use available local lab compute; verify hardware rather than assume prior pod exists. Reuse cached pooled features; new GPU extraction only for scope-only contextual or optional token-level features. Small external heads may be fitted on CPU or GPU; log actual resource use. No full geometry × layer × rank × loss-weight Cartesian grid.

| Priority | Work package |
|---|---|
| 0 | E0 audit, W19 baseline reproduction, F3 score-path/counterfactual checks, metric smoke tests, freeze manifest |
| 1 | E1 pooled headroom probes (Q0–Q5), primary B1/B2 middle layers, both datasets; record supervised coverage |
| 2 | E3 G0 controls; G1 distance, G2 intersection/midpoint, G3 Gaussian, G5 variance-covariance, G6 paired constraints, G8a scope-context |
| 3 | E5 same fresh post-training probes and descriptive geometry; fixed regular/unseen/counterfactual panels and paired deltas |
| 4 | Secondary G4 displacement, G7 token pooling/OT, G8b fusion and predeclared C1/C2 combinations if budget permits |
| Optional | Remaining combinations, verified Gaussianity/SIGReg arm, additional ranks/layers, NS-pair, distillation |

Start with both backbones and both datasets on fixed middle layers where feasible. For a resource-limited screen, predeclare a reduced run manifest (e.g., B2 first on both datasets, k256, seed 42; extend to B1 and three seeds in priority order), label pilot vs full results separately. Do not use early test performance to choose which method receives additional compute. If a required supervision/feature asset is missing, run supported W-regime controls and other valid arms instead; no fake labels. Do not expand scope or replace a method based on measured test outcomes. Save completed checkpoints/predictions after each stage; release GPU resources after syncing.

Run status vocabulary: `COMPLETED`, `PILOT_ONLY`, `NOT_RUN_BUDGET`, `BLOCKED_ASSET`, `UNSUPPORTED_SPLIT`, `UNSUPPORTED_PARSE`, `UNSUPPORTED_APPLICABILITY`, `UNSUPPORTED_COUNTERFACTUAL`, `UNSUPPORTED_ALIGNMENT`, `UNSUPPORTED_ORACLE`, `NUMERICAL_FAILURE`. Record exact factual reason and affected coverage; use N/A rather than guessed scores.

## 10. Required report and artifacts — STRICT RESULTS-ONLY CONTRACT

Write `report/week20_report.md` in English, matching W19 factual report style. Tables below are schemas, not expected results. No interpretation section, no conclusion. Use exact metric definitions, units and data provenance. W19 reference rows clearly labeled; compare only matching estimands and supports.

| Table | Required content |
|---|---|
| T1 Asset/split/coverage | Hashes, versions, split/fold counts, training exposure, unit/pair/label support, parser/annotation support, reproduction differences |
| T2 F3 score-path audit | Check ID, source panel, scope/action/feature identity checks, logits/weights/score deltas, threshold/ties, pass/fail of numerical invariants, code version, denominators |
| T3 Headroom probes | Backbone, dataset, layer, layout, width, probe, supervision, parameters, regular/unseen scores, applicability/decision metrics, support |
| T4 Single-objective screen | G0–G8 ID, regime, control ID, exact loss/scoring/config, rank, parameters, P1–P4, within-policy metrics, train/val/test coverage, seed SD |
| T5 Training-only counterfactuals | Train/validation pair type, source group, label provenance, verified support, unsupported reasons, augmentation control, loss terms |
| T6 Transfer | Regular vs held-out panels, fold/family exposure, P1–P4, applicability metrics, matched deltas, coverage |
| T7 Original and synthetic tests | Separate panels, target flip, joint swap, unaffected stability/both-correct, paraphrase flip/both-correct, signed responses, DiD, rule-count strata, n |
| T8 Post-training probes | Original/BCE-only/new projector, same fresh probe config, latent width, target, regular/unseen results, n |
| T9 Geometry measurements | Rank/spectra, norms/covariance, pair distances, anchor metrics, Gaussian/OT statistics, counterfactual relevance changes; each applicable panel only |
| T10 Combinations | C1–C4, component and matched-control IDs, actual training setting, P1–P4 and costs; unsupported/not-run rows included |
| T11 Statistical comparisons | Per-seed values, mean ± SD, ensemble point + CI, paired bootstrap deltas, support |
| T12 Resources/run inventory | Configurations, trainable parameters, extraction calls, timing/memory, annotation budget, failures, resource-release status |

Required figures (measured data only): probe-capacity/width comparison; regular vs unseen scores by matched arm; P1–P4 comparison panels; relevant vs irrelevant distance distributions; effective-rank/covariance spectra; counterfactual target/unaffected response distributions; anchor residual/segment length plots and Gaussian variance plots when those arms run. Figures have factual titles/legends, counts, units and metric directions. No interpretive captions or annotations such as “best geometry”, “robust”, “proves”, “solves”, “fails because”. Conceptual diagrams must never be presented as observed latent structure. Mark unavailable figures explicitly.

Save under `runs/w20/` and `report/week20_data/` (adapt repository paths and document mapping):

- `w20_manifest.yaml`, `asset_inventory.json`, `split_manifest.json`, `coverage_audit.json`, `reproduction_audit.json`, `f3_scorepath_audit.jsonl`, `smoke_tests.json`, `run_status.json`.
- `headroom_probe_metrics.csv`, `geometry_screen_metrics.csv`, `training_curves.csv`, `counterfactual_train_manifest.jsonl`, `transfer_metrics.csv`, `counterfactual_metrics.csv`, `posttraining_probe_metrics.csv`, `geometry_diagnostics.csv`, `combination_metrics.csv`, `bootstrap_deltas.csv`, `resource_metrics.csv`.
- Predictions with source profile/doc/pair/unit/rule IDs, split/fold, policy variant, config/seed, eligibility, gold evaluation labels, raw logits/score, calibrated probability, threshold, predicted class; retain rule relevance/action arrays on supported samples. No gold rule applicability supplied as an input to non-oracle inference.
- Fitted projectors/readouts/anchors, preprocessing metadata, validation settings/trials, commands, source code/version, software/hardware details and hashes. Respect data-handling restrictions; do not export credentials or unnecessary raw private text.
- `figures/`, `w20_summary.json` containing measured values and run statuses only.

### Mandatory agent self-check before submitting report

- [ ] All requested report sections are factual tables, plots, metric definitions, exact implementation notes, or factual execution records.
- [ ] No executive summary with a research takeaway, findings narrative, discussion, conclusion, opinion, hypothesis verdict, causal explanation, novelty/SOTA claim, recommendation, proposed method selection, or Week 21 plan.
- [ ] No sentences asserting “the geometry is optimal”, “the method generalizes because…”, “the results demonstrate/prove…”, “the main bottleneck is…”, or any equivalent interpretive language.
- [ ] Numerical best/second-best formatting only within strictly matched panels, using **bold** and `<u>underline</u>`; no ranking oracle vs non-oracle, mismatched supervision, missing metrics or unequal panels.
- [ ] Negative/null/contradictory results, failed attempts, unsupported coverage and all deviations included; no forced result and no silently changed protocol.
- [ ] No test-derived tuning or training examples, no gold inference inputs outside separate oracle arms, and no invented measurements.
- [ ] End with artifact index and resource-release status. Stop there. Do not provide research advice in the report or in the agent's final completion message; completion message may list files and factual run statuses only.

**Week 20 deliverable: reproducible measurements for headroom probing, geometric objective screening, fixed combinations and post-training representation analysis. All interpretation, claim formulation, geometry selection and subsequent research planning are reserved for the researcher.**
