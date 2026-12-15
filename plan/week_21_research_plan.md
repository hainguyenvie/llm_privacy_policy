# Week 21 Research Plan — Representation Bottlenecks, Generalization, and Selective Policy Response in Frozen LLMs

> **Research mode:** DIAGNOSE → MATCHED CONTROLS → FACTORIAL INTERVENTIONS → MEASUREMENT RECORD. No new method is selected.
>
> **Inputs:** Week 18–20 reports, especially W19 T2/T3/T7/T8/T9/T11 and W20 T1/T2/T3/T6/T7/T8/T9/T11; reuse the W17 end-to-end results as background only.
>
> **Task scope:** Oracle-unit representation analysis, not end-to-end text sanitization. Frozen local LLMs; gold unit boundaries used for pooling/evaluation only. No cloud calls, no generation-based sanitizer, no backbone updates.
>
> **Output:** `reports/week21_report.md` — factual experimental record only. The researcher, not the coding agent, will interpret results and choose the next direction.

---

## 0. Mandatory instructions to the coding agent — READ FIRST

The agent's role is to implement, execute, audit, and record measurements. The questions and hypotheses in this plan are instructions for experimental design, **not findings to prove**.

### 0.1 Reporting contract (strict)

- **Do not write interpretations, opinions, conclusions, takeaways, discussion, research findings, claims, implications, recommendations, novelty assessments, GO/MODIFY/PIVOT verdicts, or suggestions for Week 22.** Do not decide whether an approach is promising or whether a hypothesis is supported/rejected. Do not tell a research story in the report, figure captions, table captions, summary JSON, or final agent message.
- Report only experimental configurations, definitions, actual measured values, paired numerical differences, confidence intervals, denominators, sample coverage, seeds, run times, implementation deviations, failures, and reproducibility records. Numeric best/second-best formatting is allowed only within genuinely matched panels; it is not a recommendation.
- Do not write causal statements such as “PCA destroys privacy semantics,” “F3 learns a shortcut,” “attention is responsible for policy understanding,” or “our method generalizes.” A measurement can be recorded as `AUROC 0.947 vs 0.762; Δ=...; 95% CI=...; n=...` without any accompanying interpretation.
- Record negative, null, and positive values equally. Do not hide failed runs, unsupported panels, excluded examples, or inconvenient metrics. Do not impute missing results, reuse an incompatible metric, or silently change a historical result.
- Use status codes: `COMPLETED`, `NOT_RUN_BUDGET`, `UNSUPPORTED_SPLIT`, `UNSUPPORTED_LABEL`, `BLOCKED_ASSET`, `FAILED_SMOKE`, `FAILED_REPRODUCTION`, `FAILED_RUN`. Supply factual technical reasons and counts, not speculative explanations.
- Freeze protocol, split manifests, metric definitions, model IDs, comparison families, and execution priority before reading new evaluation outcomes. Do not add new arms in response to test performance. Any necessary repair is versioned and logged, and affected arms are rerun under the same corrected protocol.
- No invented new labels, no access to evaluation labels during feature extraction or inference, no fitting on evaluation partitions, no manual selection of easy test cases, and no use of diagnostic tests to select a final method. Gold applicability/action oracles, where used, must appear in a separate offline diagnostic panel.
- Final agent response: artifact paths, run statuses, and factual blockers only. The report ends with reproducibility and resource-release records, not a conclusion section.

### 0.2 Scope and execution priority

| Priority | Workstream | Required output |
|---|---|---|
| P0 | E0 audit + E1 representation bottleneck | Matched layout, pooling, dimensionality, preprocessing and readout comparisons |
| P1 | E2 generalization failure | Family-held-out and training-size-matched controls; applicability/decision separation |
| P2 | E3 selective policy response | Matched counterfactual state, relevance, and decision measurements |
| P3 | E4 optional mechanistic localization | Layer/head patching with matched controls, if E0–E3 are complete and budget permits |
| P4 | E5 optional minimal diagnostic extensions | Predeclared simple interventions only; no method search |

Do not repeat the full W20 G0–G8 or C1–C4 loss sweep. Do not start JEPA, contrastive pretraining, Gaussian regularization, new geometric losses, LoRA, or a new sanitization architecture. This week does not require a new method or improvement.

---

## 1. Research questions and competing hypotheses (for design only)

**RQ1 — Representation bottleneck:** At which stage, if any, does the information useful for policy-conditioned disclosure become less accessible: independent encoding, token pooling, PCA, learned projection, relevance scoring, or action aggregation?

**RQ2 — Generalization:** What changes when the supervised training set excludes an attribute family? Are the observed differences associated with learned applicability, family identity, training-set support, decision priors, or the representation/readout interface?

**RQ3 — Selective policy response:** When one rule changes, how do the document states, unit–rule relevance scores, and final decisions change for affected and unaffected units? How do these measurements compare with meaning-preserving policy paraphrases and irrelevant edits?

| ID | Competing hypothesis | Required controlled comparison |
|---|---|---|
| H1 | Pooling reduces accessible token-level evidence | Same token cache, width, scorer and units; pooling/readout changes only |
| H2 | Dimension reduction changes native geometry | Same cosine and aggregation; full vs shared PCA/random subspace at matched k |
| H3 | Learned matching changes native geometry or overfits | Same width/input/aggregation; cosine vs learned scorer; inspect before/after embeddings |
| H4 | Independent encoding omits relevant interactions | N0/N2/N1 with matched readouts; N0+S vs NS-all+S vs action-free pair context |
| H5 | Learned relevance is associated with family identity or sample support | Strict family exclusions vs size-matched family-present training; family probes and shortcut controls |
| H6 | Decision failure arises downstream of relevance | Predicted relevance × parsed action; offline oracle applicability/action factorial |
| H7 | Policy edits affect units beyond the edited scope | Same-document single-rule flips, unrelated units, paraphrases and matched edits |
| H8 | State-level variation and decision-level variation differ | Full-state distance vs readout-direction displacement vs discrete decisions |

These are nonexclusive hypotheses. The coding agent must not mark any H as confirmed, rejected, or preferred.

## 2. Frozen evidence ledger — historical values, not new targets

### 2.1 Week 20 T3, regular diagnostic splits, weak supervision W

| Arm / layout | QuasiLeak B1 | QuasiLeak B2 | Privasis-Zero B1 | Privasis-Zero B2 |
|---|---:|---:|---:|---:|
| Q1_logreg_N0 / full | 0.573 | 0.580 | 0.496 | 0.503 |
| Q1_logreg_N1 / full | 0.810 | 0.672 | 0.993 | 0.908 |
| Q0_cos / N0+S / full | 0.687 | 0.746 | 0.947 | 0.958 |
| Q2_bilinear / N0+S / 256 | 0.945 | 0.966 | 0.762 | 0.770 |
| Q4_bilinear_full / N0+S / full | 0.961 | 0.960 | 0.803 | 0.822 |

Values are decision AUROC from W20 T3. Use the exact source report and manifest at E0 rather than this rounded ledger as the reproduction target. Applicability AUROC for the full cosine on Privasis is 0.810 / 0.804; its decision AUROC is not a direct measure of matching accuracy. Native N1 and N0+S are different information paths; a comparison between them is not a one-factor PCA ablation.

### 2.2 Week 20 T6, QuasiLeak held-out families

| Arm | B1 regular | B1 strict document/unit exclusion | B2 regular | B2 strict document/unit exclusion |
|---|---:|---:|---:|---:|
| G0_F3_A (direct applicability supervision) | 0.965 | 0.520 | 0.977 | 0.528 |
| G0_N1_logreg | 0.810 | 0.765 | 0.672 | 0.593 |

Historical held-out entries are fold means, not pooled OOF AUROC. `unseen_strict_policy_text_excl` was unsupported because all eight attributes occur in every QuasiLeak policy. Do not call strict document/unit exclusion strict unseen-policy-text transfer.

### 2.3 Week 20 audit items to retain

- W19 native B2 Privasis N1 discrepancy: 0.91958 vs 0.907977 under different standardization paths. Keep both historical results and explicitly lock preprocessing this week.
- W19 neutral tie rule: `p >= 0.5` vs `p > 0.5` changes classification of exact ties. Retain separate binary-neutral and strict H/K panels and explicitly specify tie behavior.
- W19 synthetic parser v1 had incorrect scope/action handling; W20 v2 repaired the checked counterfactuals. Reuse corrected path, version and hash it; do not overwrite the W19 record.
- W20 scope audit: 171/2756 Privasis parsed scopes contained action keywords. Action-free status needs a semantic/structural audit, not just keyword counts.
- W20 token cache recorded truncation on 1399 B1 / 1195 B2 Privasis scope entries. Reusing that cache without matched coverage is not sufficient to compare pooling and token-level interaction.
- W20 had no untouched official holdout. Existing regular, unseen-family and counterfactual panels remain **reused diagnostics** in W21.

---

## 3. E0 — Reproduction, assets, definitions, and protocol lock (P0)

### 3.1 Backbones, data and split manifests

| Component | Required setting |
|---|---|
| B1 | `nvidia/Privasis-Cleaner-4B` @ `187da88f`, D=2560; L9/L23/L31, primary L23 |
| B2 | `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f2`, D=4096; L8/L16/L27, primary L16 |
| Inference | Frozen weights, `eval()`, `torch.no_grad()`, bf16 forward, FP32 statistics, deterministic evaluation, no `generate()` |
| QuasiLeak | Frozen `quasileak_shift.jsonl`, hash prefix `40d3df0e9dfa`; 500 test pairs, 1772 group-arms in main W20 panel; profile-grouped splits |
| Privasis-Zero | Frozen `privasis_zero.jsonl`, hash prefix `7bee22ae48c9`; 300 docs, 1410 aligned paired units in main W20 panel; document-level 5-fold CV |
| Secondary | PEEP historical slice and RedacBench only if labels/alignment support the same estimand; no new source claim; optional |
| Seeds | 15, 42, 67 for stochastic fitted arms; deterministic arms reported once unless repeatability audit required |

Use exact W20 fold and unit IDs where comparable. Verify all cache hashes, tokenizer versions, alignment, policy arms, class support, group identifiers, unit multiplicity, neutral handling, and split disjointness. Gold span/group boundaries may identify pooling positions; gold labels/family identities cannot be concatenated into predictive inputs. Rule extraction must use policy text only. Hold both policy arms and all derivatives of a document/profile in one partition.

Privasis evaluation is OOF across the source documents: fit scalers, PCA, learned probes, temperature, and thresholds on training/inner validation folds only. Keep original historical diagnostic panel intact. Create no new evaluation split from previously inspected examples and call it untouched. Any new synthetic panel must be separately labeled and independently audited.

### 3.2 Define feature layouts exactly from code

- `N0`: document only; unit state independent of policy.
- `N1`: full policy before document; unit states can attend to prior policy tokens.
- `N2`: document before policy; negative control for causal masking, with document prefix and offsets matched to N0.
- `S`: independently encoded rule scope, with action/polarity stored separately.
- `NS_all`: document conditioned on all action-free scopes; reproduce W20 implementation before any new variant.
- `NS_pair`: optional new diagnostic, document conditioned on one rule scope at a time, without the action. Must not use gold applicability to choose the scope; enumerate all candidate rules.

Specify exact prompt strings/token offsets, token pooling function (including group spans), scope string construction, marker tokens, truncation, normalization, scorer and action aggregation. In particular, inspect actual `Q0_cos` code and record its exact formula, any learned scalar temperature, preprocessing, and tie/default handling. Do not assume the report specifies these implementation details fully. Run a hand-computable fixture and reproduce raw similarities, rule weights, logits and probabilities. If source or cache is unavailable, label the replacement `REIMPLEMENTED_DIAGNOSTIC`, not reproduction.

### 3.3 Smoke tests and reproduction

- Check N0 state equality across policy variants; check causal N2 prefix equality with N0 (within a declared numerical tolerance and identical token positions).
- Verify token-to-unit alignment for multi-span groups; verify pooling and cosine manually with toy arrays; ensure padding/empty spans excluded; check finite/nonzero norms.
- Audit action leakage in scopes including compound clauses, negation and quoted text. Preserve original parser stream and create audited action-free subset; report counts and coverage for both. Do not silently delete hard rules or replace scopes with gold family names.
- Recover W20 Q0_cos, Q2_bilinear (W/A), Q4_bilinear_full (W/A), native N0/N1 and F3_A transfer metrics at primary layers; compare same seed/ensemble/fold statistic against matching stored results. Check exact per-unit predictions if available. AUROC absolute tolerance 0.002 on matched deterministic reproduced arms; larger differences trigger factual discrepancy audit before dependent experiments.
- Record dimension actually retained (`k_actual`), PCA rank, fitted parameter count, train counts, preprocessing, selected validation hyperparameters, and any unsupported comparisons.

**Artifacts:** `asset_inventory.json`, `split_manifest.json`, `layout_spec.json`, `scope_audit.jsonl`, `reproduction_audit.json`, `smoke_tests.json`, `w21_protocol.yaml`.

## 4. E1 — Representation bottleneck localization (P0, main workstream)

### E1.1 Matched native cosine and compression sweep

For a unit vector h and scope vector s, evaluate the original Q0 scorer; its pair similarity is `cos(h,s) = h^T s / (||h|| ||s||)`. Run all candidate rules, not just the gold applicable rule. Hold rule action extraction and score aggregation fixed across the following arms.

| Arm | Input transform | Width |
|---|---|---|
| R0 | Historical Q0_cos exact code path | full |
| R1 | Raw pooled vectors + L2 normalization | full |
| R2 | Shared train-fitted centering + normalization | full |
| R3 | Shared PCA, same basis for document and scope vectors | 64, 128, 256, 512, full-rank if feasible |
| R4 | Shared seeded random orthonormal projection | 64, 128, 256, 512 |
| R5 | Historical compression/preprocessing path, as implemented | 64, 256, full |
| R6 | Shared full-space orthogonal rotation (no dimension loss) | full |

R6 must preserve raw cosine up to numerical tolerance if applied consistently without centering changes. A separate PCA basis for each modality does not define a common cosine coordinate system; if the historical path uses separate bases, reproduce it as such but do not interpret it as shared-space cosine. Fit R2/R3 on training-only h and s, specify sampling and weighting by modality, and compare raw and centered baselines explicitly. PCA `full-rank` may still truncate if train rank < D; distinguish that from identity/full D.

Record decision AUROC, within-policy AUROC, applicability AUROC/AP, Top-1, R@3, MRR, and metrics from §7. Also record explained variance, pairwise cosine correlation to R1, matched-vs-nonmatched relevance gaps, rank changes, zero-norm counts and reconstruction error. Where both classes are present, evaluate held-out PCA residuals as a separate probe on the residual component; never infer information-theoretic loss from a lower probe score alone.

**Primary contrasts:** R1 vs R3 at k=256; R2 vs R3 at k=256 (center-matched); R3 vs R4 at k=256; R0 vs R1; R1 vs R6 invariance.

### E1.2 Pooling and token-level interaction

Extract/reuse full-D token hidden states at identical layers. First audit old truncation and re-extract affected scopes without arbitrary token cap when context budget allows. Report both all-valid and common fully covered unit–rule panels. Use same document/scope inputs and candidate rules.

| Arm | Unit / scope representation | Matching |
|---|---|---|
| P0 | Historical pooling | Cosine, full D |
| P1 | Mean of all aligned tokens | Cosine, full D |
| P2 | Last aligned token | Cosine, full D |
| P3 | First aligned token | Cosine, full D |
| P4 | Mean of normalized token vectors | Cosine, full D |
| P5 | Token-to-token cosine matrix | Mean of all token pair similarities |
| P6 | Token-to-token cosine matrix | Bidirectional mean-max similarity |
| P7 | W20 Q6_mean_ctrl / Q6_max_cos / Q6_tok_attn | Same 64-D W20 setup, separate learned comparison |

For P6 with token sets U and S, use `0.5 * (mean_u max_s cos(u,s) + mean_s max_u cos(u,s))`; apply padding masks and log token lengths. For multi-span groups, preserve group boundaries and declare aggregation across constituent spans; do not insert tokens between disjoint gold spans unless historical protocol does. Pooling changes token aggregation; it does not by itself reduce hidden width. P5/P6 use different scoring functions and are not pure pooling ablations; keep them in a separate token-interaction panel. Use same action aggregation and validation budget. Record single/multi-token, group size, scope length, exact/low lexical-overlap, truncation strata and per-pair coverage.

**Primary contrasts:** P1 vs P2; P1 vs P4; P1 vs P6 (interaction contrast, not pure pooling); Q6 matched learned controls.

### E1.3 Learned projection and relevance readout

Using exactly the same h/s features and splits, compare native cosine to:

- Identity cosine + validation-fitted scalar temperature (same action aggregation).
- Shared trainable projection initialized near identity/orthogonal basis, with cosine scoring; separate document/scope projections at matched output width, if supported.
- Historical Q2/Q4 bilinear F3 path, W and A in separate panels; 64, 256 and full input width.
- Parameter-matched random/frozen projection and shuffled-label controls. Preserve training class support; record shuffling seed and scheme.
- Native feature readout and fresh probes on frozen transformed features, with identical probe class, fitting budget and train/evaluation partitions; only if enough budget.

Log exact learned score (e.g. dot product vs normalized cosine), output rank/width, factorization and parameter count. Full input dimension does not imply full-rank learned projection. Match output width when comparing shared vs separate projections; keep capacity-changing contrasts separate. Compare native and transformed pairwise similarity, rank correlations, matched-rule rank, between/within-family distances, singular values, and cross-family relevance. Use a shared scorer and identical aggregation for geometry-only contrasts. The historical bilinear-vs-cosine comparison changes more than one component; do not relabel it as a pure projection effect.

### E1.4 Contextual interaction and layout controls

Two separate panels:

1. **Native decision probe:** N0/N2/N1/NS_all, same aligned document units, linear logistic readout, pooling, standardization, dimension and validation budget. Primary full D and 256-D; optional other layers.
2. **Rule matching:** N0+S vs NS_all+S vs NS_pair+S, identical candidate rules, action-free scope representations, fixed cosine and F3 readout controls. NS_pair encodes each candidate pair independently; do not provide the correct rule index. Record forward passes, sequence lengths, cache use and cost per document.

N1 contains rule actions while N0+S separates actions outside the model: this is an information-path contrast. Add action-free NS_all and NS_pair to examine relevance without action leakage. For N1 action/decision readout, add policy-order and length-matched irrelevant-policy controls when labels remain defined. Report N2 causal mask control and N0 repeated-state control. A change in hidden state does not establish that it is causally used by the original decoder.

**Execution:** Run E1.1–E1.4 at primary layers for both models/datasets. Predeclare compact layer replication (R1, R3-256, P1, P2, P6, native N0/N1 and W20 Q2/Q4) at early/late layers if budget allows. Do not sweep the full Cartesian product; report a coverage matrix.

**Artifacts:** `compression_metrics.csv`, `pooling_metrics.csv`, `readout_metrics.csv`, `layout_metrics.csv`, `pair_geometry.csv`, `truncation_coverage.csv`, `w21_feature_manifest.json`.

---

## 5. E2 — Generalization failure (P1)

### E2.1 Reproduce and separate the transfer regimes

Use W20's four QuasiLeak leave-two-family-out folds and seven eligible Privasis family folds. Reproduce the exact membership and report family names, counts, class support, policy-text exposure, document/unit exposure, profile overlap, and scope vocabulary overlap.

| Regime | Training constraint | Evaluation constraint |
|---|---|---|
| REG | Historical regular split | Original evaluation IDs |
| U-LABEL | Exclude labeled units of held-out family | Held-family units only |
| U-DOC | Exclude documents/profiles containing held-out units (historical strict regime; audit exact grouping) | Held-family units only |
| U-TEXT | Exclude any training policy text containing held-out family semantics | Only where actual remaining support is sufficient; QuasiLeak historical status UNSUPPORTED_SPLIT |
| SIZE | Family-present, group-stratified subsample matched to U-DOC training size and approximate class support | Same held-family evaluation IDs as U-DOC |
| RAND | Random group-held-out control with matched sizes and class support where feasible | Matched separate evaluation cohort, reported separately |

All folds are fitted independently. Remove held-family applicability supervision and training derivatives according to each regime, including counterfactual augmentation and cached train-fitted projections. Refit normalization, PCA, threshold, temperature, and readout inside every fold. Candidate scopes from test policies may be encoded at inference, but must not be used to fit parameters. Audit policy-text exposure separately even under U-DOC; do not claim a semantic family is unseen to a pretrained LLM.

Evaluate U-DOC and SIZE on exactly the same held-family unit IDs; compare train size, number of relevant rules, negative pairs, label proportions and training profile support. If exact matching is impossible, record residual imbalances. Use original W20 transfer metric for reproduction plus explicit held-family-only results. Report fold mean±SD, per-family results and pooled OOF metrics only with unique evaluation IDs or explicitly documented repeated weights. Do not mix regular pooled AUROC and unseen fold means as if identical estimands.

### E2.2 Predeclared predictive arms

- A0: majority / train-only class prior; uniform relevance × parsed action (`F1`-style).
- A1: original full-D cosine (`Q0_cos`) with exact scoring path.
- A2: shared PCA-256 cosine and shared random-256 cosine, same aggregation.
- A3: historical F3 bilinear-256, W and A separately.
- A4: F3 full-input bilinear, W/A separately.
- A5: native N1 full-D linear probe; same preprocessing as E0.
- A6: action-free contextual rule matching (`NS_all+S`, fixed cosine and F3), with optional `NS_pair+S` if available.
- A7: a lexical rule-matching control using normalized token overlap / BM25 fitted or configured on train only, without gold family tags.

No arm is selected by observed regular test or held-family score. Report all completed predefined arms on the same common-coverage panel. Primary pairwise comparisons: A1 vs A3, A3 full vs compressed (A4), N1 vs F3, REG/SIZE vs U-DOC within arm; report W and A separately. Compare applicability and decision gaps separately, including strict H/K and mixed-action policy panels.

### E2.3 Family identity, lexical shortcut and rule-binding diagnostics

1. **Family identity probes:** fit a multiclass attribute-family probe on N0 pooled features, native S, PCA-256, and learned transformed features from F3 using training groups. Evaluate only families represented in the probe training labels; report balanced accuracy, macro-F1 and per-family confusion. This probe is an offline diagnostic, not a runtime model input. A high family classification score alone cannot establish shortcut use.
2. **Rule-level relevance:** report applicable-rule ranks, relevance on same-family wrong-scope rules when valid labels exist, and cross-family wrong-scope rules. Balance positive/negative candidate pairs by document and family; record how many hard negatives are actually available. Do not invent hard-negative labels from string mismatch.
3. **Policy and action controls:** repeat corrected W19 policy-surface prior, policy-only, action-distribution-only, matched policy shuffle, and scope/rule permutation controls on the same cases. Shuffle at document/policy-group level with matching policy length and action counts where feasible. Report unchanged examples and actual shuffle distances. Separately report an oracle family-ID lookup baseline if unambiguous, with explicit gold-label access. Do not include oracle in predictive ranking.
4. **Matched strata:** within-family vs cross-family; exact vs low lexical overlap; scope length; group multiplicity; action balance; number of rules. Define bin cutpoints from train before evaluating; show counts and both class supports. No class-empty AUROC.
5. **Learning curves:** for predeclared F3 and native N1 arms, run 25%, 50%, 100% training data with group-stratified subsets, keeping evaluation fixed and no held-family leakage. Use same maximum optimization budget and inner-validation procedure; record steps and counts. This separates training support from family exclusion only to the extent the matching actually holds.

### E2.4 Offline factorial diagnostic: applicability vs action

Let `r_ij` denote predicted relevance (or normalized rule weight) for unit i and rule j; `a_j` denotes parsed rule action. Keep W20 aggregation exact. On examples with independently verified applicability and action labels, measure all four combinations:

| Relevance | Action | Scope |
|---|---|---|
| Predicted | Parsed | Non-oracle baseline |
| Gold | Parsed | Offline applicability oracle |
| Predicted | Gold | Offline action oracle |
| Gold | Gold | Offline joint reference |

Report decision metrics, paired differences, parser coverage and rank support. If several applicable rules exist, handle conflict and default according to the original verified annotation semantics; never force a single applicable rule without support. If applicability/action gold is missing, report `UNSUPPORTED_LABEL` and retain decision-only metrics. If W20 applicability was derived from dataset metadata rather than independent annotation, document the derivation and label the oracle accordingly. No oracle features in fitted non-oracle models.

**Artifacts:** `transfer_metrics.csv`, `transfer_fold_manifest.json`, `training_support.csv`, `family_probe_metrics.csv`, `shortcut_controls.csv`, `rule_ranking_strata.csv`, `oracle_factorial_metrics.csv`.

## 6. E3 — Selective policy response (P2)

### E3.1 Counterfactual panels and controls

Reuse corrected W20 7-variant panel (100 documents per dataset, reported separately from natural diagnostic panels) and verify all variant definitions against parser v2. Reuse original natural policy flips (QuasiLeak) and meaning-preserving paraphrase pairs (Privasis). If additional matched edits are needed, construct a separately hashed synthetic diagnostic panel from eligible documents using deterministic predeclared edit rules; exclude it and its parent documents from fitting any new models specifically evaluated on it, or explicitly use frozen historical arms and label reused exposure. No generated or automatically inferred privacy labels for ambiguous edits.

| Edit | Policy variation | Expected label change used only for evaluation |
|---|---|---|
| CF0 | Same policy repeated | None (numerical control) |
| CF1 | Single applicable rule action flip H→K or K→H | Target unit(s) flip; verified unaffected units retain label |
| CF2 | Swap actions of two disjoint rules | Both target groups flip in opposite directions |
| CF3 | Equivalent scope paraphrase | No action/meaning change |
| CF4 | Add irrelevant rule | Existing unit decisions unchanged |
| CF5 | Reorder independent rules | Unchanged when ordering has no policy precedence semantics |
| CF6 | Length/position-matched neutral edit | Unchanged for verified meaning-preserving edits |

CF0–CF6 are W21 categories, not a claim that these are exactly W20's seven strings. Map actual W20 variants to categories; report unmapped or unsupported edits. Freeze explicit affected/unaffected masks from policy and annotation evidence before forward passes. Keep document text identical, audit changed token positions and input lengths, include token-position-matched subsets, and exclude unresolved rule overlaps, exceptions, or precedence conflicts from strict single-rule panels with logged counts. Keep those cases in a separate ambiguity coverage table.

### E3.2 State displacement across layers

For fixed document unit i, compute in FP32:

```text
Δh_i = h_i(p') - h_i(p)
d_i = ||Δh_i||_2
c_i = 1 - cosine(h_i(p'), h_i(p))
relative_d_i = d_i / (||h_i(p)||_2 + epsilon)
```

For a native N1 linear readout `s_i = w^T h_i + b`, measure signed `Δs_i = w^T Δh_i` in the actual readout's coordinates (account for any scaling/centering). Report normalized projection onto the readout direction and orthogonal residual magnitude; report H→K and K→H separately and sign-align target changes to the verified action direction. Use the same fitted readout across variants. Compute targeted-vs-unaffected differences within documents, not by pooling independently sampled units. Log per-layer L2, cosine distance, relative displacement, readout projection, centered and uncentered SVD energy, and unit-normalized spectrum. Raw hidden norms are not directly comparable across backbones; use within-backbone and normalized panels.

Include N0/N2 controls. For independent factorized models, measure scope embeddings, unit embeddings and relevance distributions separately; an action-only edit may leave unit and scope features fixed by construction. Do not compare this algebraic invariance to native N1 state invariance as a learned property.

### E3.3 Relevance and final decision response

For all candidate rules and aligned units, save pre/post relevance logits, normalized weights, parsed actions, final scores, predictions, and gold labels for offline evaluation. Where the factorized score is exactly `s = Σ_j α_ij a_j` (or that expression before a known scalar transform), verify the action-only intervention identity `Δs = Σ_j α_ij Δa_j` for fixed relevance. Use the actual implementation's score path and scaling; record residual if formula differs. Adding a rule may renormalize existing weights even when their unnormalized logits are unchanged. Record both.

Required metrics:

- Target both-correct flip (both old/new decisions correct), raw flip rate, and direction-specific correctness.
- Unaffected stability and unaffected both-correct (report together; an always-wrong invariant model is not a successful predictor).
- Both-target correct swap, paraphrase flip/both-correct, irrelevant-edit stability/both-correct.
- Signed target score movement and absolute unaffected drift. Report raw logit changes and probability changes separately; if logit scales differ, compare only within model or standardized by train-defined scale.
- Difference-in-differences: target score change minus unaffected score change using same edit direction for both; separately report sign-aligned target movement minus mean absolute unaffected drift. Record precise weighting and eligible denominator.
- Relevance L1 change, rank changes of applicable rule(s), new irrelevant-rule mass, and mass changes of existing rules.

Native N1, full cosine, F3_W, F3_A, full-input F3, and action-free NS_all are mandatory where applicable. Test NS_pair only if E1 extraction completed. Show natural and synthetic metrics separately. Stratify by dataset, model, action direction, number of rules, number of affected units, and group length.

### E3.4 Geometry direction transfer (measurement, not new loss)

On training-only matched counterfactual pairs (if available), estimate sign-aligned mean displacement and top-k SVD subspaces (k=1, 4, 8, 16, capped by rank). Evaluate projection of test displacements onto those directions, explained energy and signed decision association on both seen and held-family panels. Compare global direction, family-specific direction fitted on training examples, random orthonormal directions, and label-permuted directions. A family-specific direction is unavailable for a truly held-out family unless fitted in a clearly labeled oracle analysis; do not estimate it on test and report predictive transfer. Report centered vs uncentered results and per-family sample support. No assumption that one global PROTECT direction exists.

**Artifacts:** `counterfactual_manifest.jsonl`, `counterfactual_alignment.csv`, `state_displacement.csv`, `scorepath_audit.jsonl`, `selectivity_metrics.csv`, `direction_transfer.csv`.

---

## 7. Common metrics, statistics and comparison protocol

| Level | Required metrics |
|---|---|
| Decision | AUROC, macro-F1, PROTECT/PERMIT recall, balanced accuracy, AUPRC, threshold, class counts |
| Within-policy | Within-policy AUROC with aggregation rule, eligible mixed-label policy count, mixed-action/balanced panels |
| Applicability | AUROC, AP, Top-1 (valid any-gold match where multiple rules apply), Recall@3, MRR, candidate count distribution |
| Paired policy response | Target both-correct flip, unaffected stability + both-correct, paraphrase flip + both-correct, score drift and relevance drift |
| Geometry | Cosine/distance distributions, rank correlation, SVD spectrum, projection/residual magnitude, norm/coverage |
| Cost and fidelity | Parameters, fit time, forward count, token count, VRAM, truncation, excluded units, evaluator/code version |

- Use W20 metric implementation unchanged where reproducing, and explicit new metric IDs where definitions differ. Save score and threshold paths. Threshold selection on inner validation only, same objective for matched arms. Calibration fit and threshold fit must never use held-out labels. Report default 0.5 with exact tie convention separately if useful.
- QuasiLeak: keep binary-neutral and strict H/K separate; record neutral count and mapping. No undefined AUROC for single-class subset. Privasis: preserve original paraphrase pairing and OOF doc-level grouping.
- Primary comparisons use matched example IDs/common coverage. Report both full eligible and intersection denominators. For pairwise deltas, recompute both scores on the same bootstrap draw; use 2,000 paired cluster bootstrap replicates, seed 21, cluster by profile_id (QuasiLeak) and doc_id (Privasis). Synthetic variants and rule pairs remain in their parent cluster.
- For stochastic fitted models, report seed mean±SD and ensemble point estimates separately. For transfer, report fold mean±SD and each fold; bootstrap OOF predictions only with a defined weighting and grouping scheme. Bootstrap intervals describe the sampled diagnostic panel, not untouched external generalization. Do not claim statistical significance or causal mechanism in prose. Report numeric 95% CI; if tests used, predeclare Holm families, report raw/adjusted p-values only.
- Log all missing data, exclusion reasons, overlap, support, split sizes, seed/model failures, and actual metric denominators. Never replace missing data with zeros. No combined cross-dataset score.

## 8. E4/E5 optional — Mechanistic localization and minimal extensions (after core measurements)

**E4 (optional):** native N1 activation patching on a predeclared subset of matched single-rule edits. Patch selected policy-token or document-token residual states from p' into the p forward pass at aligned positions/layers, then rerun the downstream frozen layers and readout. If token alignment does not support patching, mark unsupported. Include no-op self-patch, reverse patch, unaffected-unit patch, equal-size random-position patch and length/position-matched controls. Record patched token count, readout score change and target/unaffected response. Use only training/validation for choosing intervention sites; evaluation uses fixed sites. These are interventions on the diagnostic readout, not evidence about generation or actual sanitization. Do not launch a full layer × head exhaustive search; primary residual patching before optional head-level work.

**E5 (optional):** compare a fixed residual/identity-preserving projection and raw-cosine-plus-learned-score fusion against their matched simple baselines, with training/validation-only coefficients. These are diagnostic controls for retaining native features, not proposed contributions. No loss or architecture search. Skip if mandatory E1–E3 are incomplete. Do not expand this week into an open-ended literature or method search. The researcher will decide whether to review related work or formulate a method after inspecting the record.

## 9. Execution sequence and resource discipline

| Checkpoint | Work | Required before advancing |
|---|---|---|
| D0 | E0 protocol + asset/split/cache audit | Saved manifests and smoke results; versioned discrepancies |
| D1 | E1.1 cosine/compression and E1.2 pooling | Primary-layer tables for both backbones/datasets |
| D2 | E1.3 readout and E1.4 layout | Matched contrasts and coverage/cost |
| D3 | E2 transfer regimes and training-size controls | Fold membership and per-fold metrics |
| D4 | E2 family/shortcut/oracle panels | Eligibility, metrics, support |
| D5 | E3 natural and synthetic selective-response measurements | Alignment and score-path checks, per-layer and paired metrics |
| D6 | Bootstrap, artifact validation, optional E4/E5 if budget permits | Report and all output files synced; GPU release |

Reuse W18–20 feature caches read-only when hashes and exact feature definitions match; re-extract only required token/layout/layer features. Batch and stream token similarity to avoid retaining unnecessary full token matrices. Use local lab GPUs only; log hardware, versions, GPU-hours and peak VRAM. Primary layers and mandatory arms take precedence over additional layers, auxiliary datasets, optional pair context, learned controls, patching and fusion. If resource-limited, use a deterministic predefined group subset for expensive optional probes, record the subset manifest, and do not mix with full-panel scores. Release all allocated GPU resources after syncing and verifying outputs; record actual status, not an assumed release.

## 10. Deliverables and report template

Proposed repo paths (adapt only to actual repo convention, log mapping):

```text
plan/week_21_research_plan.md
configs/w21_protocol.yaml
scripts/w21_*.py
runs/w21/                         # versioned caches, fitted probes, predictions
reports/week21_report.md           # single consolidated factual report
reports/week21_data/              # all CSV/JSON/JSONL and figures
```

### Required report tables

| Table | Contents |
|---|---|
| T1 | Assets, model versions, splits, scope leakage, truncation, reproduction and smoke audit |
| T2 | Matched cosine/compression/normalization sweep, dimensionality and geometry measurements |
| T3 | Pooling and token-level scoring, common coverage and token-length strata |
| T4 | Native/learned readout, output rank, parameter counts and fresh probes |
| T5 | N0/N1/N2/NS_all/NS_pair layouts, applicability/decision metrics and cost |
| T6 | Family transfer, per-fold support, REG/SIZE/U-DOC contrasts and learning curves |
| T7 | Family probes, lexical and policy controls, applicability/action factorial oracles |
| T8 | Counterfactual alignment, parser, edit and target/unaffected denominators |
| T9 | Native/learned geometry, selectivity, score-path and direction transfer |
| T10 | Paired bootstrap numerical differences with matched IDs and sample counts |
| T11 | Optional E4/E5 measurements or NOT_RUN_BUDGET status |
| T12 | Resource usage, artifact index, checksums and run/resource-release status |

Required figures: (1) decision and applicability AUROC vs width; (2) pooling/token-readout comparisons; (3) regular/size-matched/held-family per-fold results; (4) layer-wise target vs unaffected displacement and readout projection; (5) paired counterfactual score drift distributions. Show axes, units, sample counts, arm IDs and confidence intervals where applicable. Captions state what is plotted, not what it means. Save plot data.

Include `bootstrap_deltas.csv`, `prediction_manifest.json`, `run_status.json`, `resource_metrics.csv`, `w21_summary.json` (machine-readable statuses, paths, counts, numeric values only), and `figures/`. Each primary table must be reproducible from saved predictions and manifest; verify report numbers against CSV and check for duplicate rows, wrong ranks, wrong dataset tags or mismatched n. Bold best/underline second-best only within identical estimands, if used; do not rank oracle and non-oracle together.

### Final agent checklist

- [ ] Protocol frozen and source versions recorded; train/validation/evaluation boundaries preserved.
- [ ] Mandatory arms executed or explicitly marked with technical status and denominator.
- [ ] All comparison paths and preprocessing verified; W19/W20 history unchanged.
- [ ] No oracle information enters predictive features or model fitting outside explicitly labeled supervision.
- [ ] All raw numeric outputs, paired predictions, figures and report synced; report tables match machine-readable results.
- [ ] No research commentary, interpretation, conclusion, hypothesis verdict, novelty claim, next-step suggestion, or paper framing in any deliverable or final response.
- [ ] GPU release verified and recorded.

**STOP after reporting.** Return artifact paths, execution status, missing outputs and factual technical blockers. Do not interpret the measurements or decide what should be done next.
