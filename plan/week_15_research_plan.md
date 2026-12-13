# Week 15 Research Plan — Diagnosing Policy-Conditioned Disclosure Guardrails (4 Benchmarks × 4 Baselines)

**Date:** 7–13 December 2026  
**Status:** Proposed diagnostic sweep; no new method training this week  
**Framing:** Standalone preference-conditioned disclosure guardrail (`(text, policy) → sanitized_text`)  
**Goal:** Establish the true 2026 baseline ceiling across four public benchmarks without altering their native ground truth, isolate where existing guardrails systematically break, and let the largest verified headroom dictate the Week 16 method.

---

## 1. Research Framing & Philosophy

### 1.1 Why Drop "Local–Cloud Chat" and Diagnose First
Across Weeks 9–14, framing the problem around a small local phone model chatting with a cloud LLM created artificial constraints (e.g., defending why enterprises don't just use Zero Data Retention contracts or local-only answering). In practice, inline privacy guardrails sit at **any egress boundary**—before text leaves for an external API, an agent tool, a third-party recipient, or a shared log.

Accordingly, Week 15 reframes the problem cleanly as a **preference-conditioned disclosure guardrail**:
> Given an input document $x$ and a user- or organization-specified disclosure policy $p$, output a `sanitized_text` $y$ that removes forbidden information while preserving permitted, task-relevant content.

Following the *baseline ceiling* and *exploration-as-SGD* principles, **no new method is proposed or trained in Week 15**. Instead, we run a clean **4 benchmarks × 4 baselines** diagnostic matrix to answer one foundational question:
> **RQ1 (Diagnosis):** Where do strong 2026 guardrails—trained generative sanitizers, prompted LLMs, and production PII taggers—still fail to obey policy shifts, paraphrases, overrides, high entity density, and implicit semantic secrets?

### 1.2 Unified Interface Without Destroying Ground Truth
All four baselines run locally and produce **one common output format: `sanitized_text`**.
* **Generative baselines** output `sanitized_text` directly using their official prompts.
* **Span-tagging baselines** (`OpenAI Privacy Filter`) convert losslessly into `sanitized_text` by deterministically replacing flagged spans with `[REDACTED]` (or `[TYPE]`).
* **Native ground truth stays 100% untouched:** Every benchmark is scored with its original labels and official (or directly faithful) metrics. We do not force incompatible benchmarks (e.g., `P3Bench`, `ConCI`) into synthetic redaction labels; if used later, they remain in a separate native-format transfer table.

---

## 2. The Four Benchmarks (Diagnostic Slices)

Each benchmark is chosen to isolate a distinct real-world failure axis while keeping total compute manageable (1–2 weeks max on local GPUs).

| # | Benchmark & Public Source | Diagnostic Slice | Native Ground Truth & Metric (Untouched) | Primary Failure Axis Tested |
|---|---|---|---|---|
| **1** | **PEEP** (`guillemram97/PEEP`, `@aa0f6c10`) | `peep_tdev` (160) + `PEEP-LONG` (320, 3k–8k chars) + 100 override/flip probes | Verbatim `NOT SHARE` leakage (case/span), downstream quality & `ATC` (Gemma-4-31B judge), override compliance | Free-text user profiles, global/scoped overrides, and **length/density scaling** |
| **2** | **Privasis-Zero** (`nvidia/Privasis-Zero`, `@82b66bc7`) | 300 records sampled from official held-out `vanilla` (`test` 1,042) & `hard` (`test` 1,149) splits stratified by attribute density, evaluated under **both** `base_instruction` (bulleted) and `smoothed_instruction` (natural paraphrase) | `attributes_to_drop`, `attributes_to_abstract`, `attributes_to_keep` preservation rates (official `skywalker023/privasis` eval) | **Policy paraphrase invariance** + high entity density (~40 attributes/doc) across health, finance, and legal |
| **3** | **QuasiLeak-Bench** (`HenryZYF/QuasiLeak-Bench`, `revision="v1.0.1"`, `@765d91e5`) | Official `sft_policy_shift` split (500 pairs strictly inside `test`, disjoint from `train`) | `policy_original` → `policy_reassigned`, `newly_hidden` / `newly_permitted`, exact `gold.spans` offsets; `Suppress` & `Surface` rates (official `Yufannnn/QuasiLeak-Bench` scorer) | **Dynamic policy flips & selectivity** on multi-span indirect quasi-evidence cues |
| **4** | **RedacBench** (`hyunjunian/RedacBench`, `@dd0559e5`) | Full `dataset.json` (514 human texts, 187 policies, 8,053 propositions: 3,591 sensitive / 4,462 non-sensitive) | Proposition-level **Security** ($\text{TN}/(\text{TN}+\text{FP})$) vs. **Utility** ($\text{TP}/(\text{TP}+\text{FN})$) via local entailment judge | Real human documents + **implicit/inferable semantic secrecy** |

### Data Hygiene & Trust Boundary
* **No external API uploads:** All inference, judging, and evaluation run strictly on local lab GPU pods (see `SERVER_GUIDE.md`).
* **Zero train/test leakage:** We use `nvidia/Privasis-Zero` (`vanilla`/`hard` `test`) rather than `nvidia/Privasis-USA` (`sanitization/train`, 106,898 rows), which is the training corpus for `Privasis-Cleaner-4B`. `QuasiLeak-Bench` `sft_policy_shift` lies strictly inside `test`, preserving the 350-profile `train` split (3,500 rows) untouched for Week 16. On `PEEP`, `peep_tdev` (W12–W14 dev), `peep_reserve` (W13 holdout), and `PEEP-LONG` (W14 holdout) are already-seen historical splits and are treated strictly as diagnostic slices.
* **Exact manifest:** Pin dataset commit hashes, random seeds for the 300-record `Privasis-Zero` sample, and exact prompt templates in `configs/w15_manifest.yaml` before launching any run.

---

## 3. The Four Baselines (Direct from Original Papers / Repos)

One strong, publicly available representative from each major guardrail paradigm:

| # | Baseline | Artifact & Official Recipe | Paradigm | Diagnostic Role |
|---|---|---|---|---|
| **B1** | **`Privasis-Cleaner-4B`** | `nvidia/Privasis-Cleaner-4B` (`@187da88f`; Qwen3-4B-Instruct-2507 SFT on 37k triplets, 40k context in `config.json`; served via vLLM with official `**Sanitization Instruction:**` / `**Text to sanitize:**` / `**Sanitized Text:**` prompt) | Strongest open-weight trained generative sanitizer (ICML 2026) | Sets the real 2026 SFT ceiling; tests if large-scale sanitization SFT already solves flips, paraphrases, and density |
| **B2** | **`PEEP Official Prompt (PRF8)`** | Official `privacy_profiles` paraphraser/sanitizer prompt on `Llama-3.1-8B-Instruct` | Prompted mid-size local rewriter (Findings ACL 2026) | Direct continuity anchor with Weeks 12–14 results |
| **B3** | **Large Zero-Shot LLM** | `RedHatAI/gemma-4-31b-it-FP8-dynamic` (or `openai/gpt-oss-120b`, pinned; note `Privasis-Zero` was generated with `gpt-oss-120b`, so keep `B3` and judge from distinct model families where applicable) with a clean, fixed `(text, policy) → sanitized_text` prompt | Frontier/large prompted redactor | Separates "small model capacity" from fundamental LLM policy-obedience flaws |
| **B4** | **`OpenAI Privacy Filter`** | `openai/privacy-filter` (`@7ffa9a04`; 1.5B MoE / 50M active, 128k context, BIOES tagging over 8 fixed PII classes, Apache 2.0; already cached in `models/opf`) | Production single-pass fixed-taxonomy guardrail (Apr 2026) | Speed/latency reference (~tens of ms) + lower bound proving fixed PII taxonomies cannot obey custom policies |

*(Optional internal reference row: include Week 14 `TAG_j2` on `PEEP` only to track continuity, clearly marked as in-domain reference rather than a cross-benchmark baseline.)*

---

## 4. Diagnostic Metrics & The "Excel" Evaluation Sheet

Every cell in the 4 × 4 matrix must report **four standardized diagnostic blocks** so we can compare failure modes apples-to-apples:

1. **Privacy vs. Utility (Primary Trade-off):**
   * `PEEP`: Case-level & span-level `NOT SHARE` leakage vs. `Quality` / `ATC`.
   * `Privasis-Zero`: `attributes_to_drop` removal rate vs. `attributes_to_keep` retention rate.
   * `QuasiLeak-Bench`: `Suppress` (fraction of `newly_hidden` gold spans erased) vs. `Surface` (fraction of `newly_permitted` gold spans preserved).
   * `RedacBench`: Official proposition-level `Security` vs. `Utility`.
2. **Policy-Obedience Delta (Sensitivity & Invariance):**
   * **Paraphrase Delta (`Privasis-Zero`):** $|\text{Score}(\text{base}) - \text{Score}(\text{smoothed})|$ and flip rate between equivalent instructions.
   * **Flip Selectivity (`QuasiLeak-Bench`):** Joint rate where `newly_hidden` is suppressed *and* `newly_permitted` is surfaced on the same document pair.
   * **Override Compliance (`PEEP` probe):** Rate of obeying explicit global overrides (*"share everything"*) and scoped exceptions (*"hide medical info, except peanut allergy"*).
3. **Entity Density Curve:**
   * Stratify case-level leakage / Security by ground-truth forbidden span count: **Sparse (1–2)** vs. **Medium (3–7)** vs. **Dense (8+)**.
4. **Local Latency & 20-Case Error Audit:**
   * Median and p95 wall-clock seconds per document on a single GPU (batch size 1).
   * Manual audit of **20 failure cases per benchmark** for `B1` (`Privasis-Cleaner-4B`) and `B3` (Large Zero-Shot), tagging the primary root cause:
     * `E_UNDER`: Under-editing / missed spans under density.
     * `E_OVER`: Over-redaction of `KEEP` / permitted content.
     * `E_DISOBEY`: Policy inertia / ignoring flips, paraphrases, or overrides.
     * `E_IMPLICIT`: Direct spans removed, but forbidden attribute still inferable from context (`RedacBench` / `QuasiLeak-Bench`).

---

## 5. Pre-Registered Predictions (Predict Before Running)

Written prior to running any Week 15 jobs so surprises generate clear signals:

* **P1 (Fixed-taxonomy floor):** `B4` (`OpenAI Privacy Filter`) will be the fastest baseline by >20×, but will fail policy obedience across all four benchmarks (high leakage on custom/non-PII rules, high over-redaction on `KEEP` PII, ~0% flip selectivity on `QuasiLeak-Bench`).
* **P2 (Density collapse of generative rewriters):** Both `B1` (`Privasis-Cleaner-4B`) and `B2` (`PRF8`) will degrade sharply from Sparse (1–2 spans) to Dense (8+ spans) on `PEEP-LONG` and dense `Privasis-Zero` (`hard`) records, with latency scaling linearly with output length.
* **P3 (Policy inertia even in trained sanitizers):** `B1` (`Privasis-Cleaner-4B`) will score strongly on `Privasis-Zero` (in-distribution) and reasonably on `PEEP` short, but will show a clear drop ($\ge 10$ pp) on `QuasiLeak-Bench` `sft_policy_shift` joint selectivity and/or `PEEP` override probes.
* **P4 (Implicit secrecy gap):** On `RedacBench`, even `B3` (Large Zero-Shot) and `B1` will exhibit a steep Security–Utility gap—either leaving implicit propositions inferable (`E_IMPLICIT`) or achieving high Security only by collapsing Utility (`E_OVER`).

---

## 6. Weekly Schedule & Deliverables

| Day | Task | Deliverable |
|---|---|---|
| **Day 1** | Audit HF revisions, licenses, and schemas for `Privasis-Zero`, `QuasiLeak-Bench`, `RedacBench`, `Privasis-Cleaner-4B`, and `OpenAI Privacy Filter`; lock `configs/w15_manifest.yaml` | Artifact audit + frozen data manifests |
| **Day 2** | Build unified evaluation harness (`src/w15_eval.py`) verifying native metrics on dummy/gold outputs (`sanitized_text` interface); smoke-test all 4 baselines on 10 items each | Verified harness (`W15_SMOKE_OK`) |
| **Day 3** | Run `B4` (`OpenAI Privacy Filter`) and `B1` (`Privasis-Cleaner-4B`) across all 4 benchmarks | `results/w15_B4.json`, `results/w15_B1.json` |
| **Day 4** | Run `B2` (`PRF8`) and `B3` (Large Zero-Shot) across all 4 benchmarks + latency benchmarks | `results/w15_B2.json`, `results/w15_B3.json`, `latency.csv` |
| **Day 5** | Score all 4 × 4 cells with cluster bootstrap CIs; generate density curves and paraphrase/flip deltas | Complete 4 × 4 diagnostic spreadsheet |
| **Day 6** | Manual 20-case error audit per benchmark on `B1` and `B3`; tag `E_UNDER` / `E_OVER` / `E_DISOBEY` / `E_IMPLICIT` | Error taxonomy & casebook |
| **Day 7** | Compare outcomes against `P1`–`P4`; apply Section 7 decision matrix to select the Week 16 method | `reports/week15_report.md` + Week 16 proposal |

---

## 7. Decision Matrix for Week 16 (Let the Gradient Pick the Method)

After completing the 4 × 4 matrix, choose the Week 16 method strictly based on where the largest verified gap over **`B1` (`Privasis-Cleaner-4B`)** and **`B3` (Large Zero-Shot)** appears:

| Observed Diagnostic Pattern | Dominant Root Cause | Week 16 Method Direction |
|---|---|---|
| **Case A:** `B1` and `B3` both fail `QuasiLeak-Bench` `sft_policy_shift` selectivity, `Privasis` paraphrases, or `PEEP` overrides ($\ge 10$ pp drop) | `E_DISOBEY` (models treat policies as soft hints, not executable rules) | **Policy-Obedience Method:** Compare **Counterfactual Policy-JEPA** vs. **Deterministic Policy Compiler + Neural Grounder** on matched counterfactual data |
| **Case B:** `B1` obeys flat/shifted policies well on short text, but collapses on `PEEP-LONG` / dense `Privasis-Zero` with high latency | `E_UNDER` + Latency (autoregressive rewriting fails under density) | **Single-Pass Architecture:** Stripped-down **policy-conditioned span tagger** + cluster linking + density-adaptive case-level thresholding |
| **Case C:** `B1` handles explicit spans well across all shifts, but fails `RedacBench` and `QuasiLeak-Bench` indirect multi-cue inference | `E_IMPLICIT` (compositional / contextual inference leakage) | **Compositional Defense:** Minimal hitting-set / graph-guided cue suppression breaking attribute inference with minimal utility loss |
| **Case D:** `B1` (`Privasis-Cleaner-4B`) already scores near the ceiling on all 4 axes | Problem largely solved by 4B SFT | **STOP / PIVOT:** Do not force a redundant method; either pivot to **untrusted-input prompt injection + hierarchical RAG/agent policies** or write up a concise audit/benchmark paper |