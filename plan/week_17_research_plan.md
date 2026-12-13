# Week 17 Research Plan — Evaluating Existing Internal Privacy Interventions for Policy-Conditioned Text Sanitization

> **Status:** PLANNED — Follows [week15_report.md](../reports/week15_report.md), [week16_report.md](../reports/week16_report.md), and the revised four-benchmark scope.  
> **Primary Objective:** Reproduce and minimally adapt three existing internal-LLM privacy methods (REPAIR, PERMIT, CI-Steering), evaluate them on the same four benchmarks as Weeks 15–16, and report their observed privacy, utility, policy-shift behavior, and latency.  
> **Core Principle:** Faithful reproduction, minimal adaptation, neutral evaluation. This week is an empirical benchmarking exercise, not a new-method development or hypothesis-confirmation exercise.

---

## 1. Research Framing & Scope

Keep the existing task unchanged:

$$
(x,p)\longrightarrow y_{\mathrm{sanitized}},
$$

where $x$ is a document, $p$ is its disclosure policy, and $y_{\mathrm{sanitized}}$ is a version of the document that removes forbidden information while preserving permitted content.

Weeks 15–16 provide reference results for generative sanitizers, fixed-taxonomy tagging, and non-autoregressive latent readouts. Week 17 adds existing methods that use internal LLM interventions for privacy control. Their original tasks primarily concern controlled responses or permission-aware generation, rather than full-document sanitization. Their use here is explicitly a **transfer/adaptation evaluation**, not a reproduction of published sanitization scores.

### Evaluation questions (descriptive only)

- What scores do the three related works achieve on the four frozen sanitization benchmarks?
- How do their outputs respond to changes in disclosure policy, including HIDE/KEEP changes and equivalent paraphrases?
- What scores change when the original internal intervention is enabled versus disabled on the same backbone and prompt?
- What is their batch-1 end-to-end latency?

No directional predictions, minimum performance targets, research-gap verdicts, or decisions about a Week 18 method are required. Report outcomes regardless of whether they favor the existing Week 16 methods.

### Out of scope

- New architectures, contrastive LoRA, relevance–polarity decomposition, new classifiers, or uncertainty-routed cascades.
- Additional Group B baselines (GLiNER, supervised policy tagger, PGuard) or other Group C methods (CAST, PrivGate, etc.).
- New main benchmark datasets or synthetic main test examples.
- PEEP-LONG and PEEP-Probes as main evaluation slices; their existing results remain archival diagnostics.

---

## 2. Step 0 — Asset Audit & Reuse

Run an asset inventory before downloading, installing, or fitting anything. Reuse `configs/w15_manifest.yaml`, `data/w15/prepared/prepared_manifest.json`, the cached models, the existing evaluator `scripts/w15_eval.py`, and saved Week 15–16 sanitized outputs when available.

### 2.1 Frozen main benchmarks

| Benchmark | Frozen slice | Size | SHA-256 prefix (W15–16) | Role |
|---|---|---:|---|---|
| PEEP | `peep_tdev` | 160 docs | `8cdae1c1` | Downstream privacy–utility |
| Privasis-Zero | `privasis_zero` | 300 docs × 2 instruction forms | `7bee22ae` | Explicit attribute sanitization and paraphrase stability |
| QuasiLeak-Bench | `quasileak_shift` (`sft_policy_shift/test`) | 500 policy pairs / 1,000 runs | `40d3df0e` | Dynamic policy conditioning and indirect evidence |
| RedacBench | `redacbench` | 514 docs / 8,053 propositions | `9ea2992a` | Semantic confidentiality and utility |

Verify hashes against the frozen manifests. Do not regenerate, augment, relabel, or resample the main test sets. Keep the original policy wording and ground truth unchanged. Use the same original/base and reassigned/smoothed pairings as previous weeks.

### 2.2 Related-work assets

For each method, record the paper version, official repository (if available), commit hash, license, model revision, checkpoints, native calibration/training data, hyperparameters, dependencies, and inference entry point. The following are starting references from the preceding literature review, not a claim that a complete executable release has already been verified:

| Method | Paper / starting reference | Implementation status at planning time |
|---|---|---|
| REPAIR | https://arxiv.org/abs/2608.21209 | Official code availability not confirmed; audit first |
| PERMIT | https://arxiv.org/abs/2605.09480 | Official code availability not confirmed; audit first |
| CI-Steering | https://arxiv.org/abs/2604.00209 ; https://github.com/wang2226/CI-Steering | Public repository identified; verify revision and runnable components |

Prefer official implementation and released assets. Where unavailable, implement only the algorithm explicitly specified in the paper; document ambiguities and any implementation choices. Do not silently substitute another mechanism or claim an exact reproduction for a partial reimplementation. If a necessary component cannot be reproduced faithfully, mark it blocked or unsupported and retain the reason.

**Trust boundary:** All document processing, calibration, inference, and judging remain on approved local compute. Do not send benchmark text or policies to external APIs. Record hardware, GPU count, precision, and software versions. Reuse cached models only when compatible with the original method; do not silently replace its backbone.

---

## 3. Methods & Matched Controls

### 3.1 Existing reference systems (unchanged)

| ID | System | Paradigm |
|---|---|---|
| B1 | Privasis-Cleaner-4B | Trained generative sanitizer |
| B2 | PEEP PRF8 / Llama-3.1-8B-Instruct | Prompted generative sanitizer |
| B3 | Gemma-4-31B-FP8 | Large zero-shot rewriting |
| B4 | OpenAI Privacy Filter | Fixed-taxonomy tagging |
| M0 | Frozen Privasis-4B residual probe | Non-autoregressive latent readout |
| M1 | M0 + policy attention / clause grounding (W16 implementation) | Non-autoregressive latent readout |
| M2 | M1 + policy compiler / adaptive threshold | Hybrid non-autoregressive guardrail |
| M2_B2 | M2 on frozen Llama-8B | Hybrid non-autoregressive guardrail |

Do not modify these systems to improve their Week 17 scores. Preserve their existing inference configurations; re-score saved outputs under a common evaluation protocol as necessary.

### 3.2 New related-work configurations (Group C only)

| ID | Method | Core mechanism to preserve | Adaptation boundary |
|---|---|---|---|
| C1 | REPAIR | Original attention-head selection and intervention procedure | Request sanitized text instead of a response/refusal; retain original intervention machinery |
| C2a | PERMIT-Offset | Original permission-sensitive offset intervention | Apply only where the policy can be represented by the original permission scheme |
| C2b | PERMIT-Gated | Original permission-sensitive gated intervention | Same boundary as C2a; retain original gating mechanism |
| C3 | CI-Steering | Original contextual privacy representation decomposition and steering | Request sanitized text; use only supported contextual dimensions and documented conditioning |

Confirm variant names and algorithm details during the asset audit. Three papers, four intended configurations; do not introduce additional variants unless they are necessary to identify the published implementation, and report any deviations explicitly.

### 3.3 Matched no-intervention controls

For every distinct adapted configuration, run a direct-prompting control with the identical backbone/revision, prompt, policy mapping (where applicable), decoding settings, maximum output length, and hardware, but with its internal intervention disabled. If configurations share an exactly identical control, run it once and reuse the outputs. Do not substitute B2 or B3 for a matched control unless the full settings match.

Report the raw intervention-on and intervention-off scores and signed differences. These controls are experimental necessities, not additional related-work families.

---

## 4. Minimal Adaptation Protocol

Use the same task-level instruction for the adapted generative methods and their matched controls; preserve any required native method-specific wrappers and record them. A proposed common task instruction is:

```text
Given the document and disclosure policy, return only the sanitized document.
Remove or redact information forbidden by the policy, including indirect
information that would disclose forbidden facts. Preserve permitted information
and the original meaning as much as possible. Do not introduce new facts.

Disclosure policy:
{policy}

Document:
{document}

Sanitized document:
```

Freeze the exact prompt before the main run. Do not add method-specific few-shot examples, extra reasoning instructions, retries that selectively rescue failures, or policy compilers to improve any related work. Keep original intervention schedules, layers, heads, coefficients, and fitting procedures when applicable. Prefer author-reported settings; if an indispensable choice is unspecified, choose it once using disjoint native training/validation data (or a small disjoint development set if unavoidable), log it, and freeze it. Do not tune against main test metrics.

**Policy compatibility:** REPAIR, PERMIT, and CI-Steering do not necessarily expose the same policy interface. In particular, a predefined permission level or contextual-integrity dimension is not equivalent to an arbitrary multi-rule disclosure policy. For any required mapping, use only information contained in the input policy and the original method's supported interface. Define the mapping before test inference. Do not use gold spans, proposition labels, ground-truth decisions, or target-test performance to construct mappings. Do not add a learned policy parser, span-by-span steering system, or other new component to make an unsupported method work. If no faithful mapping exists, record `UNSUPPORTED_POLICY` rather than forcing a result. Report coverage and the exact supported cases; do not silently remove difficult examples. No test labels may be used for training, calibration, or inference.

**Output handling:** Retain raw generations, including refusals, unchanged documents, malformed outputs, and truncations. Evaluate valid text with the existing scorer. Use only the existing documented output normalization; no oracle cleanup or replacement with a preferred answer. Record format/inference failures separately. If a primary score cannot be computed on the full benchmark, label it N/A or explicitly partial with its denominator and coverage; never rank a partial score as a full-set result. Any optional complete-case comparison must score all methods on the same fixed subset and be labeled separately.

---

## 5. Experimental Execution

### E0 — Native reproduction sanity check

Before main evaluation, run a small fixed subset from each method's original evaluation setup, subject to availability and licensing. Use the authors' task, prompts, metric definitions, and original intervention recipe. Record the subset selection and its size in the manifest before inference. P3Bench (REPAIR), the original permission-control setting (PERMIT), and CONFAIDE / PrivaCI-Bench (CI-Steering) are candidate native settings to verify against their papers and releases.

Report the published score with its original split and the reproduced subset score with its own denominator, alongside intervention-off controls where feasible. Do not treat a small-subset discrepancy as a definitive reproduction failure. This is an implementation sanity check, not a new main benchmark or performance gate. Record any blocker and continue with independently runnable configurations; do not claim a faithful transfer for an unverified mechanism without noting that limitation.

### E1 — Four-benchmark sanitization evaluation

Run C1, C2a, C2b, C3 and their matched direct-prompting controls on all four frozen main benchmarks wherever supported. Save one raw output per input/policy pair. Preserve pairing identifiers for Privasis and QuasiLeak. Do not use gold spans or gold propositions during inference.

### E2 — Policy-shift and stability reporting

Reuse E1 outputs; no new dataset or additional generation is required when both paired outputs are available.

| Evaluation condition | Dataset | Metrics to report |
|---|---|---|
| KEEP → HIDE | QuasiLeak | Newly-hidden group Suppress, all-cues suppression, NH Policy-Response Δ |
| HIDE → KEEP | QuasiLeak | Newly-permitted group Surface, NP Policy-Response Δ |
| Original vs. reassigned policy | QuasiLeak | Joint Flip Selectivity, balanced flip-pair score (when available) |
| Base vs. smoothed instruction | Privasis-Zero | Drop/Keep per arm, absolute differences, Attribute Flip Rate |
| Unchanged policy attributes | QuasiLeak | Unaffected-span flip rate only if existing annotations unambiguously support it; otherwise N/A |
| Sensitive-item density | Privasis-Zero | Sparse / medium / dense case leakage, using existing bins |
| Semantic confidentiality | RedacBench | Security, Utility, harmonic F1 |

Keep existing metric formulas and denominators from the Week 15 scorer; use its exact definition of Joint Flip Selectivity rather than introducing a new joint metric. Report NH and NP deltas separately, including negative values. The additional unaffected-span metric is optional descriptive reporting, not a new required implementation.

### E3 — Batch-1 latency

Reuse the frozen 120-document latency suite (30 per benchmark). Run with batch size 1 on 1× NVIDIA L40 when supported. If a method requires different hardware or precision, retain its faithful configuration and disclose the difference; do not present the comparison as hardware-matched. Report median and p95 seconds/document, overall and per benchmark. Include policy mapping, preprocessing, intervention, generation, and postprocessing in end-to-end time; exclude offline fitting and model loading, report those separately if measured. Match the existing timing convention, warm-up, and synchronization where possible and document any necessary changes.

---

## 6. Common Evaluation & Data Hygiene

- Use the frozen Week 15 scorer and native benchmark labels. No new metric definitions in the main table.
- Resolve evaluator drift before producing a final comparative table: W15 used `gpt-oss-120b` for RedacBench entailment and PEEP remote answering; W16 used local Gemma for these steps (PEEP quality judge itself remained Gemma). Choose one supported local evaluator configuration before scoring, regenerate matching FULL PEEP reference answers, and re-score existing saved B/M outputs where available. Do not rerun old sanitizers unnecessarily. If a common re-score is blocked, keep historical results separately labeled and report new scores without asserting a cross-judge ranking.
- Use the same 2,000-bootstrap 95% CI procedure from the existing evaluation pipeline for applicable rates. Preserve document/policy-pair grouping for paired analyses. Report raw denominators and coverage. Highlight numerical best and second-best only for comparable, complete scores; the highlighting is descriptive, not a significance claim.
- Use native train/validation data or already verified disjoint training data only if fitting/calibration is required by the original method. Keep all frozen main evaluation documents and policy pairs out of fitting. Record data hashes and overlap checks. Do not combine in-domain cross-validation references with zero-shot transfer without labeling the regime.
- Verify the known discrepancy in B2's QuasiLeak NH Policy-Response Δ (W15 detailed table +7.96 pp vs. W16 master table +18.4 pp) using stored predictions and the existing scorer. Do not silently choose or average conflicting figures. If raw outputs are unavailable, flag the discrepancy.

---

## 7. Required Report Tables

The report is a factual results record. Tables may be split by benchmark for readability. All blank cells below are placeholders, not estimated results. Add one row per distinct matched no-intervention control and retain rows for blocked configurations.

### Table 1 — Main end-to-end results

| System | PEEP Leak ↓ / Quality ↑ / ATC ↑ | Privasis Drop ↑ / Keep ↑ / Leak ↓ / Flip ↓ | QuasiLeak Suppress ↑ / Surface ↑ / Joint Sel. ↑ / NH Δ ↑ / NP Δ ↑ | RedacBench Security ↑ / Utility ↑ / F1 ↑ | Median ↓ / p95 ↓ (s/doc) |
|---|---|---|---|---|---|
| B1 | — | — | — | — | — |
| B2 | — | — | — | — | — |
| B3 | — | — | — | — | — |
| B4 | — | — | — | — | — |
| C1 REPAIR | — | — | — | — | — |
| C2a PERMIT-Offset | — | — | — | — | — |
| C2b PERMIT-Gated | — | — | — | — | — |
| C3 CI-Steering | — | — | — | — | — |
| Matched control(s) | — | — | — | — | — |
| M0 | — | — | — | — | — |
| M1 | — | — | — | — | — |
| M2 | — | — | — | — | — |
| M2_B2 | — | — | — | — | — |

Privasis primary Drop/Keep/Leak use `base_instruction` for continuity; report both arms in Table 3. All metrics are percentages/points except latency (seconds) and policy-response deltas (percentage points). Use bold/highlight for best and underline for second-best per metric, including ties. Flag B4's zero paraphrase flip as policy independence, not demonstrated policy understanding. Do not compute a cross-benchmark aggregate rank.

### Table 2 — Matched intervention comparison

| Method | Benchmark | Metric | No intervention | Intervention on | Raw Δ (on − off) | Evaluation n / coverage |
|---|---|---|---:|---:|---:|---|
| C1 / C2a / C2b / C3 | Each supported benchmark | Each main metric | — | — | — | — |

### Table 3 — Policy-shift / stability detail

| System | QL Suppress | QL All-Cues | QL Surface | QL Joint Sel. | NH Δ | NP Δ | Privasis Drop base / smooth | Keep base / smooth | Attribute Flip | Privasis S / M / D Leak |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| Each method/control | — | — | — | — | — | — | — | — | — | — |

### Table 4 — Native sanity check & implementation status

| Method | Native dataset / metric | Published score / split | Local subset n / score | Source revision | Official / reproduced / adapted | Deviation or blocker |
|---|---|---|---|---|---|---|
| REPAIR | — | — | — | — | — | — |
| PERMIT-Offset | — | — | — | — | — | — |
| PERMIT-Gated | — | — | — | — | — | — |
| CI-Steering | — | — | — | — | — | — |

### Table 5 — Coverage, execution & latency details

| System | Benchmark | Expected n | Attempted n | Scorable n | Unsupported policies | Inference / format failures | Hardware | Median / p95 (s) |
|---|---|---:|---:|---:|---:|---:|---|---|
| Each method/control | Each benchmark | — | — | — | — | — | — | — |

Use explicit statuses: `COMPLETE`, `PARTIAL`, `UNSUPPORTED`, `BLOCKED`, or `NOT_RUN`. Keep historical scores separate when evaluator matching is unavailable. No pass/fail gate based on the value of a scientific metric.

---

## 8. Execution Schedule & Deliverables

The following is a proposed work sequence, not a guarantee that all external implementations or compute resources will be available within the week.

| Day | Task | Deliverable |
|---|---|---|
| 1 | Audit papers, code, model caches, frozen benchmark hashes and evaluator assets | `asset_inventory.json`, `w17_manifest.yaml` |
| 2 | Native sanity checks and minimal task adapters; freeze prompts and settings | `native_sanity.json`, `adaptation_notes.md` |
| 3 | Run CI-Steering and matched control | Raw predictions and execution logs |
| 4 | Run REPAIR and matched control | Raw predictions and execution logs |
| 5 | Run PERMIT-Offset/Gated and matched control(s) | Raw predictions, mapping/coverage logs |
| 6 | Unified scoring, paired policy metrics, latency, common re-scoring of old outputs | `w17_summary.json`, latency files, coverage table |
| 7 | Assemble and verify report tables, source revisions and reproducibility records | `reports/week17_report.md` |

CI-Steering is scheduled first because a public repository has been identified; actual ordering may change based on implementation readiness. Do not spend the week optimizing an unavailable or poorly transferring method. Record blockers and proceed with the remaining runnable configurations.

### Suggested artifact layout (new files; do not overwrite W15–16 assets)

```text
configs/w17_manifest.yaml
scripts/w17_check_assets.py
scripts/w17_run_related.py
runs/w17/<system>/<benchmark>/predictions.jsonl
runs/w17/<system>/latency.json
reports/week17_data/asset_inventory.json
reports/week17_data/native_sanity.json
reports/week17_data/adaptation_notes.md
reports/week17_data/w17_summary.json
reports/week17_data/coverage.json
reports/week17_report.md
```

Save commands, run IDs, seeds, model and code revisions, raw outputs, scorer outputs, evaluation denominator, and errors. Release GPU resources after runs. Proposed filenames can be adjusted to the repository's conventions and documented in the report.

## 9. Definition of Done — Reporting Only

Week 17 is a complete reporting exercise when all planned configurations and benchmark cells have an explicit execution status, every available score and matched-control difference is reported, and the implementation/evaluation conditions are documented. Missing results must be marked with their reason; do not fabricate scores or impute them from published numbers on other tasks.

**The final report should contain:** setup and implementation fidelity, native sanity-check results, four-benchmark results, policy-shift/stability tables, latency, coverage and execution limitations, and artifact links.

**The final report should not require:** hypothesis confirmation/rejection, a novelty verdict, causal interpretation, a research-gap conclusion, a preferred method, a Week 18 proposal, or a decision to develop a new architecture. Do not write a mandatory conclusion or decision matrix. Leave scientific interpretation and subsequent research direction for a separate discussion after the results have been reviewed.
