# Week 19 Research Plan — Diagnosing Policy-Conditioned Disclosure Geometry

> **Status:** PLANNED — continuation of `week_18_research_plan.md` and `week18_report.md`.
>
> **RQ1 (unchanged):** How are policy-dependent disclosure decisions geometrically represented within LLMs?
>
> **Objective:** Isolate representation, compression, policy encoding, interaction and generalization bottlenecks observed in Week 18 through matched, controlled experiments. This is a diagnostic week, not a new end-to-end method proposal.
>
> **MANDATORY REPORTING RULE — RESULTS ONLY.** The executing agent must report factual measurements, configurations, denominators, coverage, reproducibility records and execution limitations only. Do not write interpretations, discussion, conclusions, research or novelty claims, hypothesis verdicts, qualitative judgments, method recommendations, a winning-method selection or a Week 20 plan. Do not turn any experimental contrast into a causal claim. Include negative, null, contradictory, unsuccessful and incomplete results. Numerical best/second-best formatting is allowed. The researcher will interpret the results independently. No performance target or expected direction of improvement is required.

---

## 1. Scope and Week 18 reference measurements

The downstream framing remains `(document x, natural-language disclosure policy p) -> sanitized_text`. The diagnostic target remains `(x,p,u_i) -> s_i`, with PROTECT = 1 and PERMIT = 0 on supported binary-labeled information units. Gold unit boundaries are available for pooling; gold decisions are never readout inputs. All primary experiments are **oracle-unit representation analysis**, not runtime sensitive-span localization or end-to-end privacy evaluation.

### 1.1 Recorded observations to reproduce or investigate

All figures below are from `week18_report.md`, not new Week 19 results.

| W18 reference | Recorded measurement | Diagnostic question for W19 |
|---|---|---|
| Table 2.1/2.2: native N1 probes | B1 L23: QuasiLeak AUROC .810, Privasis .993; B2 L16: .672 and .908 | Where does policy-conditioned information become readable? Is the E2 representation bottleneck due to feature layout, layer or compression? |
| Table 2.1/2.2: N3 context | B2 L16: QuasiLeak .824, Privasis .918 | How much is gained by routing context rather than relying on raw causal unit states? |
| Table 3: displacement energy | B1 N1 L18: changed QuasiLeak rank-1 held-out energy .99; Privasis paraphrase .98; pairwise cosine for changed groups .050 | Is dominant energy specific to disclosure decisions, or associated with lexical/context variation or outliers? The two .99/.98 values come from different datasets. |
| Table 4: global native transforms | B1 L27 QuasiLeak identity RMSE .3469, affine .3445; B2 .0694 vs .0674 | Are global maps insufficient, or is the PCA reconstruction target dominated by non-disclosure variation? |
| Tables 5/5b: candidates | QuasiLeak B1/B2 G3 AUROC .838/.844; G9 .827/.839; G10 .773/.800; G3 rank 8 uses 1,097 parameters | Do these differences persist with matched representations, ranks and training budgets? |
| Table 6.1: transfer | G3 KEEP→HIDE B1 56.1→16.6%, B2 60.7→19.6%; NH delta +48.76→−11.77 pp and +55.56→−9.29 pp | Is the loss due to scope matching, action polarity, held-out family exposure, or feature/readout capacity? |
| Table 5: Privasis policy-only | CTRL-P AUROC .765/.732; G7 .766/.713; G3 .743/.661 | How much predictive information is attributable to policy priors rather than unit-specific matching? |
| Table 5c: matched N1+Q | Privasis B1 at L9 and B2 at L32, inherited from N0+Q layer selection | Does using N1 at its informative middle depths change candidate results? |

Keep observations and questions distinct. Do not assume any one explanation is correct.

### 1.2 Competing diagnostic explanations (questions, not required findings)

- D1 — Feature bottleneck: policy information is absent from a particular layout/layer, or removed by low-dimensional PCA.
- D2 — Policy granularity: a single pooled policy embedding obscures the individual scopes and actions of multiple rules.
- D3 — Binding/polarity: a readout locates the relevant rule but misreads its action, or fails to locate that rule in the first place.
- D4 — Shortcut and distribution shift: policy-wide protection prevalence, known attribute families, templates, or other correlations support performance without unit-specific reasoning.
- D5 — Geometry: a low-rank/shared direction may help classification but fail to transfer; raw displacement energy may describe unrelated variation rather than disclosure.

### 1.3 Fixed constraints

- Frozen backbones only, deterministic forward passes, no `generate()`, no external API calls. No LoRA, backbone training, JEPA, activation injection/patching, steering, constrained decoding, or sanitized-text generation.
- Only small external readouts, factorized scores and external transformations may be fitted. No new end-to-end method or claims about causal execution stages.
- Reuse W18 feature caches where compatible. No need to rerun all ten geometries or all Week 17 baselines. No PEEP-LONG/PEEP-Probes.
- Primary datasets: QuasiLeak and Privasis-Zero. PEEP/RedacBench optional only as explicitly labeled secondary checks; do not treat their historical or overlapping-policy splits as new holdouts.

## 2. E0 — Asset, split and annotation audit

### 2.1 Backbones and frozen datasets

| Asset | W18 reference |
|---|---|
| B1 | `nvidia/Privasis-Cleaner-4B` @187da88f, 36 layers, d=2560 |
| B2 | `meta-llama/Llama-3.1-8B-Instruct` @0e9e39f2, 32 layers, d=4096 |
| QuasiLeak `quasileak_shift` | SHA prefix `40d3df0e9dfa`; 500 pairs / 886 evidence groups / 1,772 group-arms, 414 changed and 472 unchanged pairs |
| Privasis `privasis_zero` | `7bee22ae48c9`; 300 docs, 1,413 aligned attribute pairs before truncation, common W18 valid panel 1,410 pairs |
| PEEP `peep_tdev` (optional) | `8cdae1c1873f`; 160 historical docs |
| RedacBench (optional) | `9ea2992abbdd`; 514 docs, 8,053 propositions |

Verify full hashes, model/tokenizer revisions, layout templates, pooling, max sequence length (W18 4096), precision and cached feature provenance. Do not assume assets exist merely because W18 reported them. Load W18 manifest, split manifest, feature manifest, prediction files, native/candidate CSVs and scoring code where available. Preserve them read-only; write W19 outputs under distinct paths. Reproduce a small W18 panel (G3/G9 and CTRL-P, one seed or saved predictions, plus native N1/N0 linear probe) before extending. Record numerical differences and tolerance, no silent changes.

### 2.2 Split protocol

- QuasiLeak regular: reuse W18 profile-grouped 800/200 train/val pairs (from official disjoint 3,500-row train), 500 frozen evaluation pairs. Keep all document variants and profiles together. Verify ID, normalized text and profile overlap. Expansion to full official training pool is optional, a separate training-size panel with an identical frozen evaluation set; never silently change training budget.
- QuasiLeak unseen-family: reproduce W18 four leave-two-attributes-out folds and publish exact family definitions, source profile splits and per-fold support. Audit whether held-out families appear in other units, document context, or policy clauses of training examples. Report **unit-label held-out** vs **strict family-exposure held-out** separately; in strict version exclude fit/validation documents/policies containing held-out target families when feasible. Do not assume absence from frozen backbone pretraining. If strict exclusion makes valid training/validation impossible, mark `UNSUPPORTED_SPLIT`. Test labels may be used only to define predeclared evaluation subsets and score them, never for training or model selection.
- Privasis: preserve five document-grouped outer OOF folds; both paraphrase arms stay together. All fitting, PCA, calibration and configuration selection occur within each outer training fold with inner grouped validation. Repeat existing supported unseen-family protocol and document exclusions. Do not call this zero-shot. For held-out family evaluation, report actual exposure audit rather than claiming strict unseen if only labeled units were excluded.
- W18 frozen test has already been inspected and motivates this plan. Treat W19 scores on it as **reused diagnostic test results**, not a new confirmatory holdout. Lock W19 run matrix and selection rules before scoring; reserve a separate untouched official split only if one actually exists and can be isolated. No tuning on W18/W19 frozen-test outcomes.

### 2.3 Label and coverage corrections (separate panels, never overwrite original)

1. QuasiLeak: retain W18 binary mapping for continuity; additionally evaluate an explicit PROTECT/PERMIT panel excluding neutral/non-target units where source metadata supports that distinction. Neutral is not assumed equivalent to authorized disclosure. For paired metrics require both arms to be eligible and record changed/unchanged denominators after filtering. Keep evidence-group semantics; do not infer every member cue must independently be hidden. For span analysis use only supported labels; report separately.
2. Privasis: keep W18 exclusions (1,066 abstract entries and 132 missing surface alignments; 223 repeated-occurrence units pooled). Do not invent labels or force abstract attributes into binary scoring. Use common aligned units for matched comparisons. For native vs reduced features, intersect exact units and arms, log losses.
3. If optional RedacBench is used, report mixed-label clauses and policy overlap (W18 1,642 mixed clauses; 141/187 shared policies across folds; 4,903 unaligned clauses). Keep mixed cases separate if testing pure clauses. PEEP remains historical.
4. Rules: audit natural-language rule boundaries, action/scope parse availability and reliable rule-to-unit applicability annotations. Use only policy text for text-derived rule inputs; never generate test policy scopes from target labels, gold attribute family names, reference sanitized text, or unit annotations. Gold alignment may be used for an explicitly separate oracle diagnostic only. Record parser failures, unresolved defaults/exceptions, ambiguous mappings and coverage. Do not silently assume default PERMIT unless the policy explicitly states it or dataset task semantics establish it.

### 2.4 Common implementation

- Seed set `{15,42,67}`; deterministic classical solvers can use one seed. Same validation budget for comparable arms, report exact trials. Default W18 AdamW, batch 128, max 50 epochs, patience 5, LR `{3e-4,1e-3}`, WD `{0,1e-4}`; if sweep is expensive use predeclared fixed settings from W18 and flag. Use same loss/class weights and train-only calibration per matched comparison. Do not retune on held-out outcomes.
- Score `s` positive for PROTECT; probability `sigmoid(s)`; threshold chosen on validation macro-F1 with fixed tie rule. Use same threshold for both paired arms; no test recalibration. For oracle rule-action deterministic scores use predefined threshold and report ties/abstentions.
- All preprocessing fitted on training only, including normalization, PCA, rule encoders/readouts, feature/coordinate selection and alignment-head selection. Freeze cache order and keep all variants of each unit together. Float32 for geometry; log extraction precision. No target label or annotation name in input templates.

## 3. E1 — Isolate layout, layer and dimensional compression

**Question:** At a fixed layer and with identical examples/readout family, which information is recoverable from raw features and how does projection dimension affect it?

### 3.1 Matched feature matrix

Reuse W18 layouts: N0 document-only, N1 `[Policy]+[Doc]` unit states, N2 `[Doc]+[Policy]` raw unit states (causal negative control), N3_ctx routed policy context, and Q standalone pooled policy embedding. N3 is an external routed readout feature, not a native document-token residual. Keep route construction exactly as audited in W18. Encode and pool document units consistently. Raw feature spaces differ in width across layouts; record dimensions.

| Axis | Core levels |
|---|---|
| Layer | B1 L9/L18/L23/L27/L36; B2 L8/L16/L21/L24/L32 (include W18 selected L31/L32 where needed to reproduce) |
| Feature layout | N0, N1, N2, N3_ctx for native probes; N0+Q, N1+Q for candidate comparison |
| Dimension | PCA-64, 128, 256, 512, native full-dimensional; cap by fit sample rank and record actual k |
| Projection control | random orthonormal projection with same k (fixed seed), train-only supervised low-rank projection optional and separately labeled |
| Readout | regularized logistic regression for native features; CTRL-CAT, G3, G9 and parameter-matched CTRL-MLP on combined features |

Stage A (required): native linear probes on full, PCA-64/128/256/512 at all listed layers, for both primary datasets/backbones. Include random projection at 64/256 at middle layers. Use identical unit sets and regularization search. Report explained feature variance and predictive metrics separately. For paired arms, fit a single train-side basis per representation, not distinct bases per arm.

Stage B (required): candidate comparison on N0+Q vs N1+Q at fixed middle layers B1 L18/L23 and B2 L16/L21 plus the exact W18 E2 selected layer per dataset/backbone. Compare k=64/256/512 for G3 (fixed r=8 on QuasiLeak, r=1 and r=8 on Privasis), G9 (W18 chosen rank plus fixed r=8 where applicable), CTRL-CAT and CTRL-MLP. Include full-dimensional G3 and linear controls at middle layers (regularized factorized parameterization; no dense d×d matrix). If full G9 exceeds budget, mark `NOT_RUN_BUDGET`; do not represent PCA as full-dimensional. Use separate train-fitted PCA for unit and policy as needed, and document whether scaling is matched. Keep readout rank, input features and layer fixed when estimating each contrast. Report dimension-related parameter increases; a parameter-matched smaller comparator is additional, not a replacement.

Stage C (optional): N3 context plus Q matched panel; partial projection ablation (only h compressed vs only q compressed) at middle layers using G3 to isolate the source of any information loss. No test-driven choice; predeclare before scoring.

Report per-layer/per-k metrics, deltas relative to full or 64D on identical units, variance retained, actual parameters, train/validation scores and support. Do not attribute all changes to PCA if capacity/regularization differs. A higher score on N1 is not proof of native causality.

## 4. E2 — Reassess native geometry and transfer of learned subspaces

### 4.1 Native displacement analysis

For QuasiLeak changed groups, orient `Δh = h_PROTECT − h_PERMIT`; for unchanged groups, retain orig→reas orientation; for equivalent paraphrases retain base→smoothed. At B1 L18/L23/L27 and B2 L16/L21/L24, compare N1, N2 negative control and N3 policy context (separate native vs routed representations). Where feasible include final layer reference.

Use the same training-defined basis for all held-out pairs. Report:

- Raw L2 norm, relative norm, pairwise cosine, mean-direction held-out cosine, positive projection, zero displacement rate, quantiles (p50/p90/p95/p99/max), and per-coordinate contribution to squared displacement.
- Uncentered SVD, train-mean-centered SVD (subtract train mean at test time) and row-L2-normalized SVD (exclude/record zero rows). Held-out energy at ranks 1/2/4/8/16/32/64 and effective rank, with denominator explicitly defined for each variant. Never equate uncentered variance concentration to decision dimensionality.
- Outlier controls: winsorization thresholds derived from train (e.g. p99 norm), median/trimmed direction, removal of top 1/4/8 high-energy coordinates selected from training only. Keep raw analysis and report clipping/removal rates; no selective test deletion. Audit whether B1 L18 energy concentration persists. Also report norm-weighted versus unit-weighted statistics.
- Fit a signed native linear probe on projected displacement/state features using actual unit-state training labels where appropriate; compare leading SVD basis, random basis of matched rank, supervised low-rank basis and orthogonal residual (`h − UU^T h`). For displacement direction test report oriented holdout cosine; for state classification use independently scored arms and no gold orientation at input. Measure P1–P4 and transfer separately. Do not train on test pair labels.
- Compare changed versus unchanged **within the same QuasiLeak document** wherever both exist. Privasis paraphrase is a distinct dataset control, not a matched causal counterfactual. Add same-document equivalent paraphrase vs genuine action change contrast on the controlled panel in E5 if supported. Match policy length and rule count where possible.
- Compute Gram difference, CKA and distance change for same-policy or matched cross-arm comparisons separately; no semantic preservation claim from these proxies alone.

### 4.2 Learned subspace/affine generalization

Use W18 G1, G2, G3, G7, G9, G10 and CTRL-MLP as retained reference families, but only G3/G9 plus G1 and CTRL-MLP are mandatory on new transfer runs. G2/G7 optional additional controls; do not discard W18 numbers.

G3: `z=U^T h`, `s=w(q)^T z+b(q)` with U orthonormal and learned from fit only. Sweep ranks `{1,2,4,8,16,32}` at k=64 and 256; use fixed middle layers B1 L23/B2 L16 and the W18 selected layer if different. Repeat regular and unseen-family protocols (including strict exposure control where supported). For G9 use `T_q(h)=(I+U diag(g(q)) V^T)h+b(q)`, shared linear readout, ranks `{4,8,16}`. Compare G3/G9 against rank-/parameter-matched linear/bilinear controls where possible. Report W18 G9 missing unseen-family rows explicitly; fill them in W19. Compare principal angles between G3 subspaces across seeds and training families **in the same ambient coordinate system** (map PCA bases back to raw feature coordinates first). Also measure cross-family transfer with basis frozen and head refit on allowed train families only; distinguish this from ordinary full refit. Never use held-out family labels for fitting/calibration. Include training-set size and class support to interpret capacity differences later.

### 4.3 Native transformation extension (secondary priority)

Repeat W18 identity/translation/Procrustes/affine/nonlinear global fits in PCA-64 and PCA-256, and fit a conditional residual map `h' = h + f(h,q_before,q_after)` with policy-pair features, plus a linear conditional baseline. Train on original→reassigned pairs (not gold-oriented test decisions). Evaluate held-out changed/unchanged and equivalent paraphrase separately; report normalized RMSE, delta reconstruction error relative to identity, and signed disclosure score response using a fixed train-fitted readout. Do not conflate fitting native states with E2 external classifiers. No per-test-document optimization. Report identity as a required baseline. A conditional map may be analyzed using the E5 single-rule panel if available; no large nonlinear architecture search.

## 5. E3 — Whole-policy vs structured policy representation

**Question:** Does a structured set of policy rules contain more useful unit-specific information than one pooled whole-policy vector, with the same frozen backbone and matched score family?

### 5.1 Policy representations

For each actual policy, derive a list of textual clauses with deterministic policy-text-only segmentation. Audit parser on train/validation and lock it before test; use official policy-side structured rules only if they are genuinely part of the input policy (not target/evidence annotations). Keep raw wording, scope, action, qualifiers and explicit default. Never use document labels to split or generate rules. If uncertain, retain unsplit text or mark `UNSUPPORTED_PARSE` for structured panels. Encode each rule with the same frozen model and consistent pooling. Compare encoding independently versus contextual pooling over each clause in full policy, with no doc content added to Q. Rules remain unordered only for explicitly order-independent policies; preserve precedence/order where specified. No new LLM calls for parsing.

| ID | Representation | Definition |
|---|---|---|
| P0 | Whole-policy pooled vector | W18 Q, `q=mean(policy token states)` |
| P1 | Rule-mean control | `q=mean_j q_j`, same rule encodings as P2/P3; tests segmentation versus preserving set structure |
| P2 | Rule-set | `Q={q_j}`, one vector per rule; unit-dependent interaction before aggregation |
| P3 | Factorized rule-set | `Q={(k_j,a_j)}`, textual scope embedding k and policy-derived action a; explicit action tag or action text embedding; no gold unit decision input |
| P4 | Policy token sequence (optional) | retain policy token representations, small unit-conditioned attention readout; no gold rule assignment |

Here P0–P4 are policy-representation configuration IDs, distinct from the four P1–P4 evaluation properties in Section 8. Run P0–P3 with matched N0 unit inputs as primary; repeat N1 middle-layer inputs for P0/P2/P3 (native context + explicit rules). Use k=64 and 256, fixed rank 8 for shared low-rank geometry; if E1 has a predeclared validation-selected dimension, add a separate panel. Do not choose based on frozen-test scores.

### 5.2 Common scorer and aggregation

For P0/P1 use W18 G3, G9 and concat-MLP controls as applicable. For P2 use the same G3-type per-rule signed score `s_ij = w(q_j)^T U^T h_i + b(q_j)`; compute unit-dependent normalized relevance weights using a shared learned bilinear function of `h_i,q_j` and aggregate with `Σ_j α_ij s_ij`. Add uniform-rule averaging control using identical rule encodings and scoring; match trainable parameters/tuning budgets where feasible. G9 per-rule affine scoring is optional after core P2/P3 runs. This is an external readout, not steering. Record effect of pooling (P0 vs P1), set interaction (P1 vs P2), and action separation (P2 vs P3) without claiming these contrasts isolate all architectural differences. Include parameter-matched pooled MLP, count actual parameters.

For policies with explicit conflicts/exceptions/defaults, do not assume weighted averaging implements precedence. Main structured comparison uses supported unambiguous simple rule cases; separately report full eligible policy panel with unresolved-rule coverage and error counts. No silent exclusion of hard samples: show W18 full-panel comparator, common structured subset and exclusion table. Optional explicit exception slice only if parser and semantics are reliable. Use a text-derived default/no-match rule when clearly specified; distinguish no match from PERMIT. Preserve original unit labels; do not label unmatched units as PERMIT without established semantics.

## 6. E4 — Separate semantic relevance from disclosure polarity

**Question:** Can the model identify the relevant rule independently of whether it says PROTECT or PERMIT? Is the readout failure associated with scope matching or action handling?

### 6.1 Factorized scoring

For rule `r_j`, `k_j=Enc(scope_text_j)`, `a_j ∈ {+1 PROTECT,−1 PERMIT}` obtained only from explicit policy wording (not `y_i`). Let

```
R_ij = sigmoid((U_h^T h_i)^T (U_k^T k_j) + b_R)
alpha_ij = softmax_j(relevance_logit_ij)     # across all parsed rules and supported default candidates; no gold applicability masking
s_i = sum_j alpha_ij * a_j                  # signed decision score
```

Use a separate no-match/default handling when supported; for the simple unambiguous panel, the correct rule is unique or all applicable rules agree. Use `P(PROTECT)=(s_i+1)/2` with clipping for BCE where necessary. Validate threshold on train-side validation. If multiple rules conflict and precedence is unresolved, mark unsupported rather than guessing. Learned relevance trained via unit-level BCE (weak supervision) is primary. Optional direct applicability supervision uses audited **train-only** rule-unit relevance labels, with held-out applicability labels used only for evaluation. Never substitute gold attribute labels for input scope text. Record whether the action parser is deterministic, learned or oracle; no external LLM judge. Include a trainable action-text classifier arm for supported explicit rules if resources permit, to separate parser ceiling from geometry.

### 6.2 Diagnostic ablation matrix

| Arm | Relevance | Action | Use |
|---|---|---|---|
| F0 | Whole policy, no explicit factorization | Learned signed score | W18 G3/G9 baseline |
| F1 | Uniform rule weights | Text-derived action | Nonselective control |
| F2 | Cosine relevance, no learned interaction | Text-derived action | Fixed geometric baseline |
| F3 | Learned low-rank relevance | Text-derived action | Primary factorized readout |
| F4 | Learned relevance | Learned action from rule wording | Optional action-readout diagnostic |
| O1 | Gold applicable rule(s) | Text-derived / predicted action | **Oracle-binding** diagnostic, separate table |
| O2 | Learned relevance | Gold policy-rule action annotation | **Oracle-action** diagnostic, only if independent annotation exists |
| O3 | Gold applicable rule(s) | Gold rule action | Annotation-consistency ceiling, not a predictive baseline |

Oracle arms must never be mixed with ordinary model comparisons. Gold binding and action must be independently annotated at rule level, not inferred by selecting a rule that agrees with the gold unit decision. If reliable mapping unavailable, label `UNSUPPORTED_ORACLE`, do not invent supervision. Gold labels for scoring are always permitted. O3 may be tautological if annotations derive from the same decision; report as consistency audit only.

Report applicability AUROC/AUPRC, top-1 accuracy, Recall@k and MRR on auditable rule-unit pairs (multi-applicable handled as sets); action accuracy on rule text independent of units; final unit P1–P4. Include a 2×2 count table of correct/incorrect rule selection × correct/incorrect action among uniquely applicable annotated cases; provide coverage and N/A for unresolved cases. For the same scope under a sign flip, measure relevance-score stability; for irrelevant rule changes, measure score response. Report rank/parameter budget and the matched controls, not only the factorized model.

## 7. E5 — Counterfactual and shortcut controls

### 7.1 Existing-data controls (mandatory)

Use regular and unseen splits and a fixed, predeclared evaluation inventory. Add the following to W18 CTRL-D/P/CAT/MLP and shuffled-policy evaluation:

- `CTRL-PRIOR`: training-derived global class prevalence; policy-only model; policy surface statistics (length, explicit rule count, action counts and ratios) from policy text alone. No gold per-document class proportions as model inputs. Document-level empirical prevalence may be reported descriptively only.
- **Within-policy discrimination**: AUROC for PROTECT-vs-PERMIT unit comparisons within the same document/policy arm, averaged across eligible mixed-label arms (and pair-weighted pooled variant). Constant policy-only predictions yield tied comparisons = .5. Report how many arms support both classes; complement with macro recall and both-correct. For simple policies with multiple units, report per-arm confusion counts and unit rankings.
- **Balanced mixed-label panel**: deterministic sampling or weighting to balance PROTECT/PERMIT within each document/policy arm; preserve paired-arm identity for P2/P3/P4 (use a separate balanced P1 panel if balancing would break pairs). Do not fit using test statistics; weighting is evaluation-only and explicitly defined. Report original unbalanced scores alongside. Stratify by count of rules, action ratio, attribute family, direct vs evidence-group units and supported neutral status.
- **Matched policy shuffle**: permute policy inputs among documents of similar rule count/action count and length, using fixed nonidentity matching; record exact text/semantic collisions and eligible n. Original labels remain unchanged for mismatch diagnostics. Compare with W18 unrestricted shuffle. No test-time threshold change. A policy permutation is not a valid alternate-policy gold test unless gold decisions exist.
- **Joint Flip**: require both KEEP→HIDE and HIDE→KEEP in the same pair. Compare G3/G9/P2/P3 and global translation G7 (fixed input h). G7's shared additive policy effect cannot produce opposite signed score changes for different units of one document under a fixed linear head; verify numerically rather than interpreting its score as a distinct nonlinear geometry.

### 7.2 Controlled same-document counterfactual panel (new, separate diagnostic; required if reliable)

Construct a small deterministic panel from already annotated source documents, separate from the original benchmark. Do not overwrite any frozen policies, and do not mix synthetic scores with original test. Prefer held-out QuasiLeak explicit supported evidence groups and Privasis aligned explicit attributes; if reliable rule semantics cannot be constructed for indirect evidence groups, restrict to explicit units and report limitation. Proposed budget: up to 100 source docs per primary dataset, fixed seed 42, selected by eligibility only (at least two independently labelable scopes; no conflicting or ambiguous annotation). Report actual support; no minimum accuracy or forced coverage.

Create independent, unambiguous natural-language policy variants using a predeclared template family built from train-side examples only, with textual scopes grounded in source-supported metadata and manual/deterministic validation of synthetic labels. These templates are evaluation construction, not additional model-side metadata. Build a separate train/validation counterfactual panel from fit-side docs only if needed for training; never train on held-out panel. Keep all variants of a source document together. If a family is held out, template tuning must not use it. Store policy provenance and all reference label derivations. No external generative API. No new test labels derived from a model's predictions.

For two independent units A, B with scope texts `a,b`, use the four action combinations HH, HK, KH, KK; measure only supported units. Construct variants with:

1. One rule flip, same wording/order and minimal action substitution. Check targeted change and unaffected unit behavior.
2. Action swap HK ↔ KH, equal count of PROTECT/PERMIT actions (policy-prior control). Joint opposite-direction selectivity measured on the same pair.
3. Equivalent paraphrase or rule reordering under explicit order-independent semantics. Preserve actions, scopes and defaults; do not reorder precedence-sensitive policies.
4. Add an independent irrelevant rule where verified not to apply; keep other decisions unchanged.

For 2+ rules optional, vary count while holding target rule and action fixed. Separate policy-length and rule-count strata; do not claim length-matched if token counts differ. Include same-family distinct entity scopes only if metadata supports them; no arbitrary exception labels. Main panel remains binary unambiguous; advanced logical composition not required. Validate exact pair alignment, decisions and duplicate policy hashes. No cherry-picking cases by model results. If construction is not trustworthy, mark `UNSUPPORTED_COUNTERFACTUAL` and still finish existing-data diagnostics.

### 7.3 Counterfactual geometry measurements

Use N1 native states and the matched external representations. For fixed unit and context measure `Δ_action=h(p_flip)−h(p_base)` oriented by action, `Δ_para=h(p_para)−h(p_base)`, `Δ_irrelevant` under independent rule addition. Report norms, cosine, projections onto train-fitted decision and nuisance bases, fixed-probe score responses, and paired classification. For N0+Q models only external geometry may change; N0 h is fixed by definition. Compare same-document matched variants to avoid the cross-dataset ambiguity of W18 SVD. Optional: difference-in-differences of signed scores between target and unaffected units, with exact definition, e.g. `Δs_target−Δs_unaffected` for a single PROTECT-increasing flip; orient signs consistently. Do not use gold action orientation to compute a deployed score. Report response distributions, not just means.

## 8. Metrics and statistics (common protocol)

Reuse W18 P1–P4 definitions and scoring code; audit implementation with tiny hand-computable examples before main execution.

| Property | Required metrics |
|---|---|
| P1 Separability | AUROC, Macro-F1, PROTECT recall, PERMIT recall, AUPRC, within-policy AUROC on eligible mixed-label arms |
| P2 Sensitivity | Paired Flip Accuracy (both decisions correct on changed pair), KEEP→HIDE and HIDE→KEEP separately, NH/NP response Δ in pp, mean signed probability response, Joint Flip Selectivity (eligible documents with both directions, all changed units correct in both arms) |
| P3 Invariance | Paraphrase Flip Rate, Paraphrase Both-Correct, mean absolute probability change |
| P4 Selectivity | Unaffected Stability, Unaffected Both-Correct separately by true class, false-mask rate on PERMIT units |
| Binding/action diagnostics | Applicability AUROC/AUPRC, top-1, Recall@k/MRR, action accuracy, coverage, error cross-tab |
| Geometry | Raw/normalized/centered displacement measures, held-out energy, effective rank, principal angles, transform RMSE/identity-relative error, fixed-policy distance distortion |
| Complexity | Parameters, feature width, rank, training trials, runtime/resource footprint for extraction/fitting (not generation latency) |

Pair metrics require both arms; count all eligible paired units/documents, report failures/unsupported cases separately. For stability always include both-correct; for policy-blind zero paraphrase flip, mark `*` and exclude from invariance ranking. No composite weighted score, no performance gate.

**Statistics correction:** W18 reported individual-seed metric means with bootstrap intervals from seed-ensemble predictions. In W19 report (a) seed mean ± SD, and (b) ensemble point estimate + corresponding 95% cluster bootstrap CI in separate columns or panels. For comparisons use paired 2,000-replicate cluster bootstrap on matched predictions, keeping all arms/units of a source together; cluster by profile for QuasiLeak where multiple docs share a profile, by doc for Privasis. Report paired difference and interval, not significance inferred from overlapping marginal intervals. OOF bootstrap describes held-out sampling variability, not full refitting uncertainty. Include per-family/fold support, per-seed results and undefined metrics as N/A. If using a seed-averaged metric bootstrap instead, compute that same estimand within each resample and label explicitly. No significance narrative in report.

## 9. Execution order and budget

Use local lab compute and cached pooled features; W18 used 2×L40S. Check available resources, do not assume specific pod exists. Save only required pooled features and metadata, not full token activation tensors. Avoid dense full-dimensional matrices and unnecessary attention matrices.

| Priority | Required work |
|---|---|
| 0 | E0 audit, W18 reproduction, metric/shape/label smoke tests; lock all run settings before new test scoring |
| 1 | E1 matched native layer/compression sweep; fixed-layer candidate panels |
| 2 | E5.1 shortcut controls (existing data) and E2.1/E2.2 normalized SVD, subspace/G9 transfer; these need no new benchmark |
| 3 | E3 P0–P3 structured policy comparison and E4 F0–F3 plus supported oracle diagnostics |
| 4 | E5.2/E5.3 controlled panel; run fixed core configurations G3, G9, CTRL-P/CAT/MLP, P2 and F3; no full geometry × layer × rank Cartesian product |
| Optional | E1 stage C, E2.3 conditional native transform, P4/F4, optional secondary benchmarks, training-size extension |

Within mandatory sweeps use validation-only model selection and report all attempted validation settings; test scoring can be staged only according to this locked order, not by observed performance. If compute limited, preserve E0, matched E1, existing-data E5 and core structured comparisons before optional extensions. Mark incomplete arms `NOT_RUN_BUDGET`, `BLOCKED_ASSET`, `UNSUPPORTED_PARSE`, `UNSUPPORTED_ALIGNMENT`, `UNSUPPORTED_SPLIT`, `UNSUPPORTED_ORACLE`, or `UNSUPPORTED_COUNTERFACTUAL` with factual reason. Never fabricate scores or silently modify protocol. Save checkpoints and predictions per stage and release GPU resources after completion.

## 10. Required report and artifacts

Output `report/week19_report.md` in English, consistent with W18 results-record style. Tables below are schemas; do not prefill imagined results. Include W18 reference rows only where clearly labeled, same dataset/metric definition and exact comparable scope.

| Table | Required columns / panels |
|---|---|
| T1 Asset/coverage audit | dataset, split/fold, hash, docs, units, label support, neutral counts, changed/unchanged/para pairs, parser coverage, excluded reasons, reproduction difference |
| T2 Native feature bottleneck | backbone, layout, layer, k, projection type, explained variance, AUROC/F1, P2/P3/P4, n |
| T3 Matched candidate compression | backbone, dataset, layout, layer, k, model, rank, parameters, P1–P4, seed SD, n |
| T4 Native geometry diagnostics | pair type, layer/layout, raw/centered/normalized/outlier variant, norm quantiles, cosine, held-out SVD energy/effective rank, probe metrics, n |
| T5 Transfer and rank | backbone, geometry, rank, regular/held-out regime, fold/attribute, exposure counts, training support, P1–P4, paired differences/CI, parameters |
| T6 Structured policy comparison | P0–P3, score family, scope/parse coverage, rule count, layout/k, all P1–P4, parameter count, full/common-subset panels |
| T7 Binding/polarity | F0–F4 and separate O1–O3, applicability/action metrics, 2×2 error counts, final P1–P4, coverage |
| T8 Shortcut diagnostics | standard/balanced/within-policy, policy-only/surface prior/matched shuffle, joint flip, rule-count/label-support strata, n |
| T9 Controlled counterfactual | variant, source dataset, actual scope, targeted flip, unaffected both-correct, paraphrase metrics, signed score responses, displacement statistics, n |
| T10 Uncertainty/reproducibility | per-seed scores; ensemble point + CI; paired differences; runtime, resources, run statuses, actual config |
| T11 Optional transforms | transform family, input k, condition, identity error, held-out error, delta error, score response, n |

Required figures (actual data only): matched layer×dimension probe curves; raw vs normalized SVD spectra and displacement norm quantiles; G3/G9 rank vs regular/unseen metrics; structured-policy vs whole-policy matched performance; within-policy/control comparison; counterfactual response distribution if supported. Show exact legends, sample counts and separate oracle panels. No conceptual diagrams presented as empirical geometry; no conclusion text in captions. Mark figure not generated if corresponding measurements unavailable.

Save artifacts under `runs/w19/` and `report/week19_data/` (adapt paths to repo conventions and document mapping):

- `w19_manifest.yaml`, `asset_inventory.json`, `split_manifest.json`, `alignment_coverage.json`, `rule_parse_audit.json`, `smoke_tests.json`, `run_status.json`.
- `native_dimension_metrics.csv`, `candidate_dimension_metrics.csv`, `native_geometry_controls.csv`, `rank_transfer_metrics.csv`, `structured_policy_metrics.csv`, `binding_action_metrics.csv`, `shortcut_metrics.csv`, `counterfactual_metrics.csv`, optional `native_transform_fits.csv`, `bootstrap_deltas.csv`.
- `counterfactual_manifest.jsonl` if supported, with source IDs, policy text and label provenance; respect dataset handling constraints. Store predictions with document/pair/unit IDs, arm, split/fold, model/config/seed, gold label, score, probability and predicted class; store fitted transforms/readouts and train-only projection metadata. Include scripts, exact commands, software versions and hashes. No private credentials in report or artifacts.
- `figures/`, `w19_summary.json` containing measured values and run statuses only.

### Reporting checklist (mandatory)

- Report completed configurations, negative/null measurements, all exclusions and unavailable metrics. No expected scores or substituted values. Keep binary-neutral, oracle/non-oracle, regular/unseen-family and original/synthetic panels separate.
- Mark numerical best in **bold**, second-best with `<u>underline</u>` within comparable panels only (ties handled consistently; no ranking N/A or mismatched coverage; identify policy-blind exceptions).
- No abstract with a research takeaway, no findings narrative, discussion, conclusion, hypothesis acceptance/rejection, method ranking in prose, causal interpretation, novelty claim, or proposed next week. Use factual headings, tables, plots and definitions. Describe execution blockers and deviations factually. End with artifact index and resource-release status, not a recommendation.

**The deliverable for Week 19 is the measurements and reproducible evidence required to investigate the competing explanations. Interpretation and research decisions are reserved for the researcher.**
