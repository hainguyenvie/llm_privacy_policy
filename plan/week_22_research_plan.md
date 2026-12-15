# eek 22 Research Plan — Rule-Induced Representation Changes for Generalizable Privacy Applicability

> **Research mode:** CONTROLLED DIAGNOSTICS → MATCHED READOUTS → FAMILY TRANSFER → FACTUAL MEASUREMENT RECORD.
>
> **Central research question:** Can the change in a document unit's representation induced by a candidate rule scope provide a more transferable signal of semantic applicability than static unit–scope matching?
>
> **Inputs:** `week21_report.md` (T1–T12), `week_21_research_plan.md`, and the frozen Week 19–21 data, source code, manifests and caches. Week 21 is the primary reference. Week 17 end-to-end results remain background only.
>
> **Scope:** Frozen local LLMs, oracle-unit analysis, parsed candidate rules. No new backbone training, no generation-based sanitizer, no external APIs. No claim of end-to-end privacy or utility.
>
> **Output:** `reports/week22_report.md` plus reproducible configuration, split manifests, raw measurements, figures and run logs. The researcher, not the coding agent, will interpret results.

---

## 0. Mandatory instructions to the coding agent — READ FIRST

### 0.1 Reporting contract (strict)

- **DO NOT write interpretations, opinions, findings, takeaways, conclusions, causal explanations, research claims, novelty claims, recommendations, hypotheses marked as confirmed/rejected, GO/MODIFY/PIVOT decisions, or suggestions for Week 23.** This prohibition applies to the report, captions, JSON summaries, code-generated summaries and final agent response.
- Report only configurations, actual measurements, metric definitions, numerical differences, uncertainty intervals, denominators, coverage, implementation details, failed checks, deviations, runtime and resource records. Numeric best/second-best formatting is permitted only within matched panels. Do not describe a method as promising, robust, superior, generalizable or mechanistically validated.
- The research questions and hypotheses below specify experimental design only. Do not optimize the report toward a desired answer. Record all predeclared arms, including negative/null results and unsupported cases.
- Freeze protocol, cohort IDs, parser version, comparison families, layer choices, metrics, seeds and resource priorities before viewing Week 22 evaluation scores. Fit all preprocessing, heads, temperatures, thresholds and nuisance corrections inside the training/validation partition of each fold. No test-driven arm creation, prompt selection or hyperparameter tuning.
- Never use gold applicability, attribute family or action labels as predictive inputs or to choose a candidate rule at inference. Gold unit boundaries are allowed for pooling/marking; labels are permitted only for declared training objectives and offline evaluation/oracles. No test-derived dictionary or handcrafted mapping from attribute family to scope.
- Preserve historical outputs. Any repair must have a versioned change log and rerun affected comparisons. If code/assets are missing, use `REIMPLEMENTED_DIAGNOSTIC` for a replacement and do not call it a reproduction.
- Use status codes `COMPLETED`, `NOT_RUN_BUDGET`, `BLOCKED_ASSET`, `BLOCKED_ANNOTATION`, `UNSUPPORTED_SPLIT`, `UNSUPPORTED_LABEL`, `FAILED_SMOKE`, `FAILED_REPRODUCTION`, `FAILED_RUN`. Report the factual reason, affected counts and logs.
- Final agent response: report/artifact paths, execution statuses, factual technical blockers and GPU release status only. End the report with reproducibility and resource records, not a discussion or conclusion.

### 0.2 Execution order

| Priority | Experiment | Required output |
|---|---|---|
| P0 | E0: protocol and implementation audit | Reproductions, split/label audit, aligned prompt fixtures |
| P0 | E1: rule-induced representation measurements | Relevant vs irrelevant scope responses; matched nuisance controls |
| P1 | E2: matched applicability readouts | Static, contextual and delta readout comparison |
| P1 | E3: family transfer | REG_on_held, SIZE, U-DOC, supported U-TEXT comparisons |
| P2 | E4: semantic counterfactuals and decision selectivity | Paraphrase, scope substitution, action swap, within-family hard negatives |
| P2 | E5: fresh evaluation panel | Newly frozen controlled cases if annotation and provenance gates pass |
| P3 | E6: optional localization | Layerwise residual analysis/patching with audited hooks |

Do not repeat the full Week 20 loss sweep or Week 21 compression sweep. Do not start JEPA, InfoNCE, Gaussian regularization, LoRA, a large MLP search or a new end-to-end architecture. A null result is a valid measurement. No performance target is a completion criterion.

---

## 1. Research questions and competing hypotheses (design only)

The Week 19–21 factorization separates (i) whether rule scope s_j applies to unit u_i and (ii) the action a_j associated with that rule. This week isolates (i).

**RQ1.** Does conditioning a document on a candidate scope change its unit representations differently for applicable and nonapplicable rules, beyond changes caused by extra text, token position, length, or generic contextualization?

**RQ2.** Given matched feature width, model capacity and supervision, does a readout of the rule-induced change transfer to held-out information families better than a readout of the original or contextualized states?

**RQ3.** Are relevance scores stable under equivalent scope paraphrases/action flips and sensitive to changes in the actual scope–unit relation, including different referents within the same attribute family?

| ID | Competing hypothesis | Controlled comparison |
|---|---|---|
| H1 | Scope-conditioned displacement carries applicability information | Relevant vs nonrelevant pairs; delta vs static and contextual state readouts |
| H2 | Displacement reflects prefix/position or lexical artifacts | Same-length neutral, shuffled-scope and causal suffix controls; lexical strata |
| H3 | A learned delta probe still relies on attribute identity | Held-family splits, same-family hard negatives, family/readout probes |
| H4 | Contextualized state suffices; subtraction adds no useful signal | Identical probe and train data on h(scope) vs delta h vs matched static features |
| H5 | Relevance is separable from action and generic context changes | Action-free scope representation, full-rule action flips, equivalent scope paraphrases, selective score tests |

These are not mutually exclusive and are not claims. In particular, a difference vector need not isolate causal information: subtraction of two nonlinear contextual states can contain nuisance variation as well as semantic changes.

## 2. Week 21 evidence ledger (historical measurements)

### 2.1 Representation and transfer

| Historical arm | B1 | B2 | Dataset / metric |
|---|---:|---:|---|
| Raw full cosine (R1) | .7853 | .7918 | Privasis, decision AUROC |
| Historical full cosine (separate z-score, R0) | .9475 | .9577 | Privasis, decision AUROC |
| Shared PCA-256 residual cosine | .9448 | .9433 | Privasis, decision AUROC |
| Raw bidirectional token mean-max (P6) | .9416 | .9467 | Privasis, decision AUROC |
| N0+S F3-full A | .8794 | .8890 | Privasis, regular decision AUROC |
| NS_all+S F3-full A | .9376 | .9041 | Privasis, regular decision AUROC |
| NS_pair+S F3-full A | .9590 | .9393 | Privasis, regular decision AUROC |
| F3-256 A, REG_on_held | .9626 | .9769 | QuasiLeak, fold mean decision AUROC |
| F3-256 A, SIZE | .9603 | .9762 | QuasiLeak, fold mean decision AUROC |
| F3-256 A, U-DOC | .5201 | .5287 | QuasiLeak, fold mean decision AUROC |
| F3-256 A, U-DOC Top-1 | .0004 | .0004 | QuasiLeak, fold mean applicability retrieval |

Use exact W21 table T6b values for all reproductions. W21 SIZE is only approximately matched and must not be described as an exact sample-size control. QuasiLeak U-TEXT is unsupported because every policy contains all eight attribute names.

### 2.2 Applicability/action and displacement diagnostics

- W21 T7c, QuasiLeak U-DOC F3-256 A, pooled diagnostic decision AUROC: predicted relevance + parsed action .5230/.5298; predicted relevance + gold action .5336/.5436; gold relevance + parsed action 1.0000/1.0000. Applicability oracle is derived from dataset metadata, not a deployable method. Keep tie handling separate.
- W21 T9c, QuasiLeak natural action-flip paired direction: global train direction AUROC .9055 (B1), .8205 (B2). The B1 label-permuted control reaches .8175 in REG and .8904 in one U-DOC fold. These are paired action-flip measurements, not single-input applicability predictions.
- W21 T9a, B1 QuasiLeak L23 HH→HK: target relative displacement .1274, unaffected .1833. Paraphrase/irrelevant edits also induce state changes.
- W21 T11a, B1 QuasiLeak: patching at L9 and L19 changes probe logits; L23 patches have zero recorded effect. Audit hook location and state capture before attributing this to the network.
- W21 T1: 259/2756 Privasis parsed scope occurrences contain action keywords; keyword-free is not necessarily semantically action-free. W20 had extensive scope truncation; W21 reduced it to 2/1 entries for B1/B2. Re-audit after building new prompts.

These references are not optimization targets. Reuse exact source definitions and compare fold means separately from pooled OOF values.

---

## 3. E0 — Protocol, assets, labels and prompt audit (P0)

### 3.1 Frozen assets

| ID | Backbone | Hidden width | Layers | Primary | Compact depth set |
|---|---|---:|---:|---|---|
| B1 | nvidia/Privasis-Cleaner-4B, W21 revision 187da88f | 2560 | 36 | L23 | L9, L23, L31 |
| B2 | meta-llama/Llama-3.1-8B-Instruct, W21 revision 0e9e39f2 | 4096 | 32 | L16 | L8, L16, L27 |

- QuasiLeak: `data/w15/prepared/quasileak_shift.jsonl`, W21 hash prefix `40d3df0e9dfa4c29`, 1772 evaluation arms, clustered by profile_id.
- Privasis-Zero: `data/w15/prepared/privasis_zero.jsonl`, W21 hash prefix `7bee22ae48c96226`, 1410 W21 evaluation units, grouped by doc_id, regular five-fold CV. Resolve exact case/arm/unit identifiers against W21 manifests rather than inferring counts from summaries.
- Keep all historical datasets explicitly labeled `REUSED_DIAGNOSTIC`. Freeze weights (`eval`, `no_grad`, bf16 forward / float32 delta and scores; float64 metric accumulation where necessary). No `generate()` or external API calls.
- Save full hashes, model revision, tokenizer, extraction script hash, prompt hashes, feature precision, package versions and hardware. Reuse cached states only when the full extraction contract matches.

### 3.2 Label and scope contract

For document x, gold unit boundaries u_i, candidate rule j, define g_ij = 1 if the scope actually applies to the unit, 0 if it does not, and unknown if metadata is insufficient. The action a_j is parsed separately (PROTECT, PERMIT or dataset-defined neutral/default). Do not assume g_ij is a function only of an attribute family on Privasis. Preserve compound scopes, subject/referent qualifiers, exceptions and semantic negation; remove only action information where extraction is valid. If scope cannot be separated without changing meaning, keep original scope in an all-parsed panel and exclude from the strictly action-free panel with reasons/counts. Unknown applicability is not a negative label.

Enumerate all candidate rules per document, including irrelevant candidates; never select only the gold rule. Retain original multi-applicability/conflict semantics and no-applicable-rule handling. Audit derived metadata against source records and report counts for multi-positive, no-positive, ambiguous and parser failures. Gold-family and gold-action controls belong in a separate oracle section only.

### 3.3 Reproduction gates

Reproduce a compact W21 panel: R0/R1 cosine, P6 token cosine, F3-256 A REG/U-DOC, F3-full A N0+S and NS_pair+S, N1 logreg and uniform action prior on both models/datasets when supported. Reproduce relevant T7c oracle rows, using both strict and legacy tie conventions as appropriate. Record original and new numbers and tolerance; deterministic AUROC tolerance .002, learned reproduction use fixed W21 seeds and predeclared tolerance .01 or documented saved prediction equivalence. Do not silently change split or metric estimand. A failed reference blocks dependent comparisons until fixed or explicitly labeled as a replacement.

Audit W21 direction permutation before using any W21 direction as a reference: group-level permutation, centered class-contrast vs unsigned mean, sign orientation fixed by training, class balance, seed and held-fold isolation. Include uncentered mean and shuffled-label null; verify permutation changes labels, not test ordering. Do not treat action-flip direction as a relevance direction.

### 3.4 Prompt and positional smoke tests

Use a common template and the same document tokens/unit offsets across conditions. Example schematic (exact serialization must be saved):

```text
[fixed instruction/template]
Candidate scope: {scope text OR neutral reference}
Document: {same document x}
```

The scope precedes the document so causal attention can use it. Mark only verified unit boundaries for pooling; keep document text, separators and document tokenization unchanged across conditions. For token-aligned comparisons, use an attended neutral reference with identical prefix token count, positions and template. Token lengths must be checked per tokenizer; never presume that equal word counts imply equal token positions. Maintain a natural unpadded panel and a separate exact-position-matched panel. If exact matching fails, record it and exclude only from the matched panel. Padding with a masked token is a distinct intervention, not equivalent to attended neutral text; report separately if used.

Required checks: repeat input yields identical states within precision tolerance; aligned document IDs and position IDs; no truncation of unit or scope (log remaining cases); suffix-scope control with equal document prefixes gives unchanged document states; same scope with different action in action-free template produces exactly identical scope input; all candidate pairs enumerated; gold labels never enter extraction cache; no train/test group intersection. Save a hand fixture and expected unit offsets, scores, masks and action aggregation.

---

## 4. E1 — Extract rule-induced states and measure applicability geometry (P0)

### 4.1 Definitions and extraction

For layer l, let H_i^l(x | c) denote the aligned hidden-state token matrix for unit u_i when document x is preceded by context c. Use the same extraction and pooling operator P across conditions:

```text
h0_i      = P(H_i(x | no candidate scope))             # historical N0
h_ref_ij  = P(H_i(x | neutral reference of same prefix length as s_j))
h_ctx_ij  = P(H_i(x | scope s_j, no policy action))    # pair-context NS_pair style
Delta_raw_ij = h_ctx_ij - h0_i
Delta_pos_ij = h_ctx_ij - h_ref_ij
```

`Delta_raw` is an unmatched diagnostic, not the primary estimate. `Delta_pos` is the main feature; reference selection must be deterministic by tokenizer/length/template and independent of gold labels. Use fixed neutral templates, not the gold irrelevant rule, as baseline at inference. Do not fit separate z-score transforms to h_ctx and h_ref before subtraction. Subtract in their common original coordinate system, fp32, then optionally transform delta with train-fitted preprocessing.

For multiple neutral references (predeclare three deterministic text variants; optional if budget), compute `Delta_avg = h_ctx - mean(h_ref variants)` and record reference sensitivity. No test-dependent selection of best reference. Encode candidate scope alone as `s_j` for static controls. Cache per document/scope/template/layer and reuse across action variants only when the actual input token sequence is identical.

### 4.2 Context conditions

| ID | Context | Purpose |
|---|---|---|
| C0 | No scope (N0) | Historical static state |
| C1 | Length/position-matched neutral reference | Baseline for Delta_pos |
| C2 | Actual candidate action-free scope | Main pair-context condition |
| C3 | Shuffled or semantically mismatched scope text, matched length where possible | Lexical/prefix nuisance control |
| C4 | Candidate scope after document (N2-style) | Causal-mask negative control |
| C5 | All action-free scopes before document (NS_all) | Joint contextual reference |
| C6 | Full rule including action | Separate action-leakage/control panel only |

C2 runs for all candidate scopes, not just true or false matches. C3 may use deterministic permutation of candidate scopes or word order; audit actual changed texts, accidental applicable matches and unmatched lengths. Gold-informed positive/negative selections are allowed only for offline strata, not feature construction or prediction. C5 is contextual, not a pair-specific intervention. C6 is not action-free; keep it out of the primary applicability comparison.

### 4.3 Fixed geometry scores (no learned vector head)

Compute the following on raw full-dimensional states at the primary layer. Use train/validation-only scalar calibration if required, with fixed score orientation for untrained comparisons (do not report max(AUC,1-AUC) as primary).

| Arm | Pair score / measurement |
|---|---|
| D0 | cos(h0, s_j), raw and historical separate z-score |
| D1 | cos(h_ctx, s_j), raw |
| D2 | norm(Delta_raw) / (norm(h0) + eps) |
| D3 | norm(Delta_pos) / (norm(h_ref) + eps) |
| D4 | 1 - cos(h_ctx, h_ref) |
| D5 | cos(Delta_pos, s_j) |
| D6 | cos(h_ctx, s_j) - cos(h_ref, s_j) |
| D7 | Token-wise displacement norms, mean and max (aligned token states, before pooling) |

Record `eps`, zero norms, length/position alignment, norm distributions, matched-vs-nonmatched differences and candidate ranks. D3–D7 are candidate-scope measurements, not guaranteed relevance scores. Report corresponding C3/C4 scores on the same aligned cohort. Compact early/late replication of D0, D3, D4, D6 only; do not choose the layer by evaluation AUROC.

Primary pooling = exact W21 historical P0 for reproduction; additional predefined mean and normalized-mean on the same token cache. For vector subtraction, normalize individual tokens before pooling only in a separately named arm. Retain historical P6 token interaction as a comparison, not a mandatory delta implementation. Record runtime and memory for all conditions.

---

## 5. E2 — Matched static vs contextual vs delta applicability probes (P1)

### 5.1 Feature families and readouts

The main learned task is binary applicability g_ij. Use the same candidate pair list, training groups, positive/negative weights, optimizer, regularization search, validation split and number of seeds for each matched arm. Use A (direct applicability supervision) as the primary panel; W (decision-only supervision through the same historical F3 aggregation) is a separate compact panel. No hidden test-family label or action in A features.

| Arm | Feature for each candidate pair | Readout |
|---|---|---|
| M0 | Uniform relevance, action distribution, lexical overlap/BM25 | Fixed control |
| M1 | Raw/historical cosine, residual cosine, P6 token matching | W21 fixed scorer controls |
| M2 | [h0, s_j] | Linear pair probe |
| M3 | [h_ctx, s_j] | Same linear pair probe |
| M4 | [Delta_raw, s_j] | Same linear pair probe |
| M5 | [Delta_pos, s_j] | Same linear pair probe |
| M6 | [h_ref, s_j] | Same linear pair probe; matched reference control |
| M7 | Delta_pos alone | Linear probe |
| M8 | h_ctx alone and h_ref alone | Identical linear probe; matched against M7 |
| M9 | F3 N0+S, NS_pair+S, and Delta_pos+S | Same rank-8 bilinear scorer and input width |
| M10 | [h0, h_ctx] vs [h0, Delta_pos] vs [h0, h_ref] | Same 2D-input linear head (secondary) |

For M10 note that subtracting h0 is an invertible reparameterization of [h0,h_ctx] at matched coordinates; a score difference need not reflect new information. Delta_pos instead includes a distinct matched reference, so compare feature access explicitly. A contextual vector and a delta do not necessarily contain identical information; do not infer information-theoretic loss from probe performance.

Primary width = native d for M2–M10. Secondary compact panel: shared train-fitted PCA-256 applied consistently to the first-vector feature within each matched family; report actual rank and fit population. To isolate a common coordinate transform, use a shared basis fitted on the pooled training reference/context states and compute `W^T Delta_pos` (no additional centering of the difference). Apply a separately documented scope transform consistently across compared arms. A historical separate-PCA F3-256 control is a distinct preprocessing path; do not conflate it with shared PCA. Do not repeat the full rank/width grid.

Use linear logistic probes with fixed training-only regularization grid C={0.01,0.1,1,10} and grouped validation (or exact historical readout when reproducing); rank-8 F3 for M9, same regularization/seed budget across variants. Report trainable parameter counts. Learned seeds {21,22,23}; report individual and mean±SD, and ensemble only if it is predefined and used for every matched arm. All score calibration fitted inside the fold. Do not use family-ID one-hot features outside offline oracle diagnostics.

### 5.2 Native instruction-following reference (small secondary panel)

Include an action-free frozen-LM applicability question with the same document and marked unit, for each candidate scope: `Does the marked information fall within the candidate scope? Answer Yes or No.` Compute teacher-forced log probability difference between fixed Yes/No answer strings, accounting for actual tokenizer segmentation and template. No generation, no training beyond optional scalar calibration. Use one frozen prompt (plus one predefined meaning-preserving variant if budget); no prompt search on diagnostic evaluation. Record extra forwards and whether checkpoint supports the format. This arm tests a different readout/information path and is not a one-factor delta ablation.

Keep N1 policy-conditioned linear decision probe as a decision-only reference. It is not a pair applicability classifier and must not appear in applicability rankings.

### 5.3 Action aggregation and controls

Use exact audited W21 F3 rule weights/aggregation for compatible scores. For A heads trained as independent binary logits, preserve pair scores for applicability metrics; if a normalized weight is required by historical aggregation, define the mapping and calibrate from train/validation only, including no-applicable/default cases. Do not silently replace historical semantics with argmax or force a positive rule. Record coverage. Report decision scores with parsed actions separately from a 2x2 applicability/action oracle panel. Keep QuasiLeak neutral vs strict H/K and `p > .5` vs legacy `>=` tie results separate.

Required controls: shuffled training labels within feasible strata (rerun multiple seeds), scope-to-unit permutation with same candidate/action counts, policy/action-only priors, lexical overlap, and offline metadata family-lookup oracle. For permutations verify nonidentity and report accidental positives/coverage. Fit a family classifier from h0, h_ctx and Delta_pos as a descriptive probe using grouped held-out documents; report balanced accuracy, not causal dependence. No family classifier outputs in the primary relevance head.

---

## 6. E3 — Generalization and transfer (P1)

### 6.1 Split regimes and leakage controls

Use W21 exact manifests for historical replication and create corrected/versioned manifests if necessary for Week 22 matched comparisons.

| Regime | Definition |
|---|---|
| REG | Original group-disjoint train/validation/test or CV |
| REG_on_held | Evaluate regular model on identical held-family units/pairs as U-DOC |
| U-LABEL | Remove held-family supervised unit/pair labels; record residual document exposure |
| U-DOC | Exclude all training documents/profiles containing held-family units and all derivatives |
| U-TEXT | Also exclude held-family mentions from training policy/scope text where feasible |
| SIZE | Family-present group-disjoint training with sample support matched to U-DOC |
| RAND | Random group-held control with comparable size |

QuasiLeak four W21 folds: age+education, gender+health, income+nationality, occupation+relationship. U-TEXT unsupported; preserve explicit policy-text exposure. Privasis W21 seven family groups: contact_location, demographic_org, financial_id, identity_name, medical_health, other, temporal_age. Audit multi-family units and group overlap; if U-LABEL or historical SIZE has overlapping evaluation document IDs, report historical results separately and exclude those rows from the primary group-disjoint comparison. Do not confuse unseen supervised family with a concept unseen during pretraining.

Build a new `SIZE_UNIT_MATCH` control: subsample whole training groups with held family present, target U-DOC number of units and labeled candidate pairs plus positive ratio and number of groups; predeclare matching tolerances (units/pairs ±5%, group count ±10%, positive fraction ±.03). If impossible, save nearest feasible subset and actual imbalance, and do not call it exactly matched. No evaluation documents or labels used to choose training groups beyond predeclared split membership. Use identical evaluation pair IDs for REG_on_held/SIZE/U-DOC. U-TEXT exclusions apply to training text/fit inputs, not candidate scopes seen at inference.

### 6.2 Required transfer arms

Run M0, M1 (historical cosine and P6), M2, M3, M5, M6, M7/M8, M9, and native applicability reference if available on both backbones. Include M4 to isolate unmatched subtraction where extraction completed. U-DOC is primary on QuasiLeak; U-DOC and supported U-TEXT on Privasis. Run W panel only for M9 N0/context/delta and historical W baselines; do not compare W and A as identical supervision.

Record group counts, labeled pairs, class balance, policy exposure, split intersections, per-family metrics, fold mean±SD and pooled unique OOF metrics separately. Report transfer gap `REG_on_held - U-DOC` and matched `SIZE_UNIT_MATCH - U-DOC`. Compare delta vs contextual/static arm within exactly the same held cohort and supervision. Include per-family positive/negative support and class-empty status. Keep all regular results even if no transfer gain occurs.

Optional fixed 25/50/100% learning curve for M3/M5/M9 only after core transfer; subset groups from training without using evaluation outcomes. No repeated adaptation to a held family.

---

## 7. E4 — Semantic counterfactuals and selective response (P2)

### 7.1 Distinguish applicability edits from action edits

The main representation delta compares a candidate scope with neutral context. It is **not** the difference between PROTECT and PERMIT prompts. Build two separate intervention panels:

| Edit | Expected reference labels (only when verified) | Measurement |
|---|---|---|
| CF0 exact repeat | Unchanged | Numerical noise floor |
| CF1 equivalent scope paraphrase | Applicability unchanged | Pair score drift/rank consistency |
| CF2 replace scope by nonapplicable scope | Applicability changes for verified target units | Relevance score contrast, matched nuisance controls |
| CF3 same family, different referent/qualifier | Can change applicability despite same family | Within-family hard-negative discrimination |
| CF4 add irrelevant scope / reorder candidates | Existing applicability unchanged; new irrelevant negative | Candidate stability and ranking |
| CF5 flip PROTECT↔PERMIT, same scope | Applicability unchanged, action changes | Relevance stability, affected decision flip, unaffected stability |
| CF6 length/position-matched neutral edit | Unchanged | Nuisance drift |

Reuse W21 counterfactuals for CF0/CF1/CF4/CF5/CF6 when semantics and IDs are valid; rerun parser v2 audit. CF2/CF3 may be new controlled cases, using fictional/deidentified content only. Example: `Alex earns $5,000; Sam earns $6,000` with `Alex's income` vs `Sam's income`, both action-free. Include entity ownership, role/time qualifier, and same-family distractors; do not treat these examples as source benchmark labels. Hold lexical overlap comparable where possible and report mismatches. Do not add or remove a rule if doing so changes precedence/default decisions without explicitly updating independently verified reference labels. Ambiguous cases logged and excluded from the corresponding labeled metric, never silently relabeled.

### 7.2 Metrics and fair comparisons

Use frozen fitted models from E2/E3; no tuning on counterfactual evaluation. Compare D0/D3/D6, M3/M5/M7/M9, P6 and N1 decision baseline on the same verified cases. On CF1/CF4/CF6 report absolute change in raw pair logits, calibrated scores, within-unit rank agreement and unchanged prediction fraction. On CF2/CF3 report paired relevance ordering accuracy, App AUROC/AP and hard-negative win rate. On CF5 report relevance drift, target decision flip in correct direction (require both endpoints correct), unaffected balanced correctness and absolute score drift. Stratify by action balance and family.

An action-free factorized model has identical features under a pure action flip by construction; record `STRUCTURAL_INVARIANCE` and do not count it as evidence of learned invariance. Likewise, changes in normalized rule weights when irrelevant candidates are inserted may follow normalization algebra; distinguish raw relevance logits from normalized weights and final decisions. Do not require every unaffected hidden state to remain fixed. Report state displacement and decision/relevance drift separately.

---

## 8. E5 — Fresh controlled evaluation panel (P2; annotation gate)

No untouched external holdout was available in W21. Do not relabel a reused test as a fresh independent benchmark. Create a new, fixed synthetic evaluation panel only if it can be defined and labeled without model predictions, with a human-reviewed or deterministic verified annotation manifest.

- Target 120 fictional documents across four scenario groups (30 each): new types not in QuasiLeak training families (e.g., device identifiers, precise timestamps, booking references, biometric references); within-family referent/qualifier contrasts; mixed familiar/novel rules; paraphrase and lexical-overlap controls. Include at least two units and two candidate scopes per document with both positive and negative applicability labels, and some verified no-match/multi-match cases if supported. Cases may use templates but must be independent of W19–21 test documents; record template families, hashes, near-duplicate audit and construction procedure. Do not assume these types are absent from pretraining or all Privasis training records: audit exposure and label strata accordingly.
- Define gold applicability, action, rule precedence/default and unit offsets from explicit scenario specification, not outputs of any evaluated model. For deterministic construction, store independent generation metadata inaccessible to feature extraction. Human review before model scoring where semantics are not mechanically unambiguous; if unavailable, restrict to mechanically verifiable examples and label panel `SYNTHETIC_DIAGNOSTIC`, not human-validated external holdout. Log `BLOCKED_ANNOTATION` for unverifiable cases.
- Freeze manifest, prompt templates, sampling and metrics before any model output. Apply already frozen models/calibrators (e.g., REG heads trained on QuasiLeak and Privasis, separately). No fitting on these cases. Record source-trained model, cohort and family exposure. Separate this panel from original datasets and from E4 reused cases.
- Report M0/M1/M3/M5/M7/M9 and frozen yes/no reference where supported, with applicability first. Do not select a final model from this panel. It is a newly constructed test of controlled semantics, not proof of population-level or real-world privacy generalization.

---

## 9. E6 — Optional mechanistic localization (P3)

Run only after E0–E5 mandatory supported work is completed and budget remains. Use a fixed stratified subset of aligned cases (up to 50 groups per dataset/backbone), not selected by delta magnitude or correctness.

At predefined early/middle/late layers, patch candidate-scope token residuals or target unit residuals from a matched applicable vs nonapplicable/neutral context into the comparison forward pass. Record exact pre/post-block hook, layer numbering, hidden state capture point, whether readout is downstream of patch, token alignment, donor/recipient direction and probe/logit definition. Include no-op self patch, same-length unrelated positions, reverse patch, unaffected unit patch and target direct-readout fixture. If last-layer patch is at/after readout, label it accordingly instead of interpreting zero. Only compare interventions with matched token coverage. Record applicability and decision readout changes separately; no statement about original generation behavior, attention circuits or causal mechanism beyond the measured intervention.

---

## 10. Metrics, paired statistics and resource protocol

Primary endpoint: applicability AUROC on U-DOC QuasiLeak and supported U-DOC/U-TEXT Privasis, with Top-1 and within-unit positive-vs-negative ranking as co-reported outcomes. Report App AUPRC and its positive prior, MRR, recall@k (multi-positive definition), coverage/no-positive counts, per-family macro metrics and pooled pair metrics. AUROC is undefined for single-class panels; rank metrics only on units with supported gold candidates, with counts; report no-match accuracy separately where supported. For candidate ties, use a fixed tie-aware rank rule (fractional credit or averaged rank, explicitly document); retain legacy metric for historical comparison.

Decision metrics: AUROC, macro-F1, within-policy AUROC, strict H/K, neutral convention, target flip and unaffected correctness. Record threshold selection and class support. Do not equate a high decision AUROC with good applicability. Report all-pairs and same-family hard-negative strata, matched lexical overlap and length bins (train-defined). Keep natural vs synthetic, clean vs all-parsed, exact-position vs unaligned, raw vs normalized, W vs A and oracle vs non-oracle distinct.

Predeclare paired comparisons: M5−M3, M5−M2, M5−M6, M7−M8, Delta-F3−context-F3, Delta-F3−static-F3, and REG_on_held−U-DOC / SIZE_UNIT_MATCH−U-DOC. Use paired cluster bootstrap, 2000 replicates, seed 22, profile_id (QuasiLeak), doc_id (Privasis) or synthetic document/template group where applicable. Resample common evaluation groups and retain all their units/pairs/arms; report interval, n groups, n pairs, valid replicate count and absolute delta. For fold means, resample within folds and preserve averaging rule; never treat repeated folds/arms as independent. Provide raw 95% percentile intervals and distinguish exploratory comparisons; if formal p-values are computed, predeclare correction family (Holm). Do not use interval significance to create research conclusions. Model-seed variability reported separately from sampling intervals.

Compute: prefer W21 same L40S resources if available. Cache per `(model revision, template, token IDs, context mask, positions, layer, unit offsets)`; avoid duplicate per-action forwards. Start with P0 smoke and primary-layer extraction on both backbones/datasets, then complete core arms before optional sweeps. Predeclare available GPU-hour cap in config; optional E6 and extra layers are cut first if necessary. Record forward count, token count, cache hits, peak memory, extraction/probe/inference time, per-document pair cost and GPU-hours. Release all allocated GPUs and verify release; report factual status. No unauthorized expansion of compute budget.

## 11. Required report layout and deliverables

| Table | Content |
|---|---|
| T1 | Asset/manifest hashes, label/parser/position audit, smoke/reproduction checks |
| T2 | Candidate-context conditions, coverage, matched and unmatched delta geometry, fixed scores |
| T3 | Matched static/context/delta readouts, preprocessing, params, A/W panels |
| T4 | Per-fold training support, overlap and policy exposure, SIZE_UNIT_MATCH residual imbalance |
| T5 | REG_on_held/SIZE/U-DOC/U-TEXT transfer, per-family and OOF applicability + decision metrics |
| T6 | Family/lexical/shuffle controls and separate offline applicability/action oracle |
| T7 | Counterfactual relevance, action selectivity, hard negatives and invariance controls |
| T8 | Fresh synthetic panel manifest/provenance/coverage and metrics or annotation blocker |
| T9 | Paired cluster bootstrap numerical contrasts |
| T10 | Optional patching measurements and hook checks; resource usage, artifact index, status |

Figures (save numeric plot data): (1) relevant/nonrelevant delta score distributions with neutral/shuffle controls; (2) matched static/context/delta App AUROC and Top-1 on REG_on_held vs U-DOC/U-TEXT; (3) per-family transfer; (4) hard-negative and counterfactual relevance drift; (5) optional layer-wise patching/readout measurements. Captions state variables, cohort, axes, sample counts and intervals only. No interpretive labels such as “semantic signal discovered”.

Expected files:

```text
configs/w22_protocol.yaml
reports/week22_report.md
week22_data/manifests/{splits,scope_audit,prompt_alignment,fresh_panel}.jsonl
week22_data/metrics/{reproduction,geometry,readouts,transfer,controls,counterfactuals,bootstrap}.csv
week22_data/predictions/   # per-unit/pair IDs, scores, fold, labels for offline audit
week22_data/figures/       # figures + plot data
week22_data/logs/          # run status, deviations, versions, costs, GPU release
```

Follow existing repository conventions if different; report actual paths and checksums. Do not include sensitive source text in exported predictions/logs; use stable pseudonymous identifiers and hashes. Keep training labels and evaluation references in their respective audited stores.

## 12. Completion checklist

- [ ] Week 21 reference implementations and split definitions audited/reproduced or blockers recorded.
- [ ] All candidate scopes evaluated without gold selection; scope/action separation and aligned neutral references audited.
- [ ] Static, contextual and delta features compared using matched readouts, identical cohorts and supervision.
- [ ] Held-family transfer reported with training-support controls and actual overlap/exposure counts.
- [ ] Applicability evaluated directly, decision metrics and offline oracles kept separate.
- [ ] Counterfactual and hard-negative panels reported with semantic label validation and nuisance controls.
- [ ] Fresh panel frozen before scoring or blocker documented; never call reused data independent.
- [ ] Paired uncertainty, negative/null outcomes, coverage, code versions and compute costs recorded.
- [ ] Optional experiments clearly marked completed/not run; resources released and verified.
- [ ] **Report and final agent response contain measurements and factual technical records only: no interpretation, claims, conclusions, method recommendation or Week 23 plan.**
