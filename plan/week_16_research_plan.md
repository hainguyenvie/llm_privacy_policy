# Week 16 Research Plan — Diagnosing & Evaluating Internal Representation Guardrails (Latent Probing + Policy-Conditioned Head Readout)

> **Status:** **PLANNED** — Follows directly from [week15_report.md](../reports/week15_report.md).  
> **Primary Objective:** Test whether single-pass **internal representation guardrails** (layer-wise residual probing + policy-conditioned attention head readout) can overcome the four structural walls exposed in Week 15—**latency (120×–348×)**, **density collapse (8+ spans)**, **policy/override inertia (`E_DISOBEY`)**, and **implicit secrecy (`E_IMPLICIT`)**—and isolate exactly which failure modes remain on all four frozen benchmarks.  
> **Core Principle:** **Audit & reuse existing assets first (zero unnecessary retraining or re-downloading).** Phase 1 operates strictly on frozen backbones already cached on disk; Phase 2 plugs the resulting latent signals into the unified `(text, policy) → sanitized_text` interface and scores them with the exact Week 15 evaluation & audit pipeline.

---

## 1. Scientific Motivation & Positioning

Week 15 established that autoregressive document rewriting (`B1`–`B3`) hits an unavoidable **120×–348× latency wall** (`7.8 s`–`22.7 s` median) and suffers severe **Sparse → Dense leakage cliffs** (`83%`–`100%` dense `PEEP-LONG` leak; `47%`–`51%` dense `Privasis-Zero` leak), while fixed-taxonomy tagging (`B4`, `0.065 s`) is completely policy-blind (`0.0 pp` shift $\Delta$).

Recent work on **latent-space access control and privacy**—notably *Embarrassingly Simple Access Control for LLMs* (Rammouz et al., AACL 2026), *PrivGate* (PMLR 2026), and *REPAIR* (EMNLP 2026)—demonstrates that LLMs often encode policy compliance and contextual sensitivity linearly in their residual streams or specific attention heads even when autoregressive generation fails. However, prior work addresses only **coarse, single-bit decisions** (`Allow / Deny` at the final token of a short query).

Week 16 extends this paradigm to **dense, multi-granularity, policy-conditioned document sanitization** across four public benchmarks (`PEEP`, `Privasis-Zero`, `QuasiLeak-Bench`, `RedacBench`) and directly tests three structural risks of naive probing:
1. **Causal Attention Blindness:** Under `[Policy] + [Doc]`, early document tokens cannot see later context; reversing to `[Doc] + [Policy]` requires reading **Policy-to-Doc attention heads** rather than raw document token residuals.
2. **Static PII Shortcut Risk:** A token probe may memorize generic PII features (like `B4`) rather than conditioning on dynamic policy flips (`QuasiLeak`, `peep_probes`).
3. **Explicit vs. Implicit Boundary:** Entity-level probing may fail on proposition-level confidentiality (`RedacBench` `E_IMPLICIT`), requiring **clause-level pooling/readout**.

---

## 2. Step 0 — Mandatory Asset Inventory & Reuse Gate (Run First)

Before downloading any weights, re-preparing datasets, or running GPU jobs on pod `gpu-worker-pod` (`gpu-node`, `2× NVIDIA L40 48 GB`), run `scripts/w16_check_assets.py` to inspect `/workspace/priv_aware_llm/` and local Hugging Face caches, outputting `reports/week16_data/asset_inventory.json`.

### Reuse Rules (Zero Redundant Compute)
1. **Frozen Benchmarks (`seed = 15`):** Verify and reuse all Week 15 prepared splits verbatim from `configs/w15_manifest.yaml` and `data/w15/prepared/prepared_manifest.json` (matching SHA-256 hashes: `peep_tdev` `8cdae1c1`, `PEEP-LONG` `b230beeb`, `peep_probes` `760cc589`, `Privasis-Zero` `7bee22ae`, `QuasiLeak` `40d3df0e`, `RedacBench` `9ea2992a`). **Do not re-prepare test data.**
2. **Untouched Training Splits:** Verify availability of `QuasiLeak-Bench` `sft_policy_shift/train` (350 profiles / 3,500 rows, strictly unused in W15) and any Week 14 PEEP training splits for fitting probes without test leakage.
3. **Cached Backbones & Checkpoints:** Inventory local HF cache for:
   - `nvidia/Privasis-Cleaner-4B` (`B1`, Qwen3-4B SFT)
   - `meta-llama/Llama-3.1-8B-Instruct` (`B2`)
   - `RedHatAI/gemma-4-31b-it-FP8-dynamic` (`B3`)
   - Week 14 LoRA checkpoints (`TAG_j2@c10` / `RWT@c10`, `Qwen2.5-3B`)
   - Any already-cached base `Qwen3-4B` or `Qwen2.5-3B-Instruct` weights.
   **Rule:** Prioritize backbones already present on disk (`B1` and `B2` first). Do not fine-tune any backbone in Phase 1.
4. **Evaluation & Judge Reuse:** Reuse `scripts/w15_eval.py` (2,000-bootstrap 95% CIs, swap-consistent `JudgeQuality`, `RedacBench` proposition entailment) and `scripts/w15_audit.py` unmodified. Check `runs/w15/` for cached unredacted reference answers from `gpt-oss-120b` on PEEP so they are not recomputed.

---

## 3. Pre-Registered Hypotheses (`H1`–`H5`)

All five hypotheses are registered prior to running Phase 1–2 experiments and paired with explicit falsification gates against verified Week 15 baselines (`B1`–`B4`):

| ID | Hypothesis | Primary Benchmark(s) | Confirmation / Falsification Gate |
|---|---|---|---|
| **H1** *(Competence–Performance Gap)* | Override inertia (`E_DISOBEY`) occurs primarily during autoregressive decoding; internal representations of frozen backbones already separate default redaction from `"share everything"` / scoped exceptions. | `peep_probes` (n=100: 50 global, 50 scoped) | **Confirmed** if a frozen-backbone probe achieves **$\ge 75\%$ overall compliance** (vs. `B1` `23.0%`, `B3` `32.0%` / `6.0%` global) without a rule-based compiler. **Falsified** if probe global override stays $< 50\%$ $\rightarrow$ inertia is encoded in latent space and requires a deterministic Policy Compiler. |
| **H2** *(PII Shortcut vs. True Policy Conditioning)* | Token-level residual probes under `[Policy] + [Doc]` risk learning static PII shortcuts (like `B4`); dynamic policy-flip sensitivity requires **Policy-to-Doc Attention Head Readout** (or cross-interaction features). | `QuasiLeak-Bench` `sft_policy_shift` (500 pairs) | **Diagnostic split:** If Residual Probe achieves high static AUROC but **Policy-Response $\Delta < +15\text{ pp}$** (near `B1`'s `+7.5 pp`) while Attention Head Readout lifts **Joint Flip Selectivity $\ge 65\%$**, then dynamic policy grounding resides in attention heads rather than linear token residuals. |
| **H3** *(Causal Blindness & Density Robustness)* | Single-pass prefill eliminates autoregressive error compounding on dense documents (8+ spans), and `[Doc] + [Policy]` Head Readout outperforms `[Policy] + [Doc]` Residual Probing on long/dense contexts by avoiding causal blindness. | `PEEP-LONG` (320) & `Privasis-Zero` (300, `base` + `smoothed`) | **Confirmed** if dense-bin (8+) leakage drops sharply below `B1`/`B3` (`83%`–`100%` on `PEEP-LONG`; `47%`–`51%` on `Privasis-Zero`), `[Doc] + [Policy]` beats `[Policy] + [Doc]` on long docs, and paraphrase attribute flip stays **$\le 3\%$**. |
| **H4** *(Implicit Secrecy Ceiling)* | **Clause-level** internal representation probing (clause-end pooling / clause attention) captures implicit confidentiality (`E_IMPLICIT`) substantially better than entity-only masking (`B1` `26.2%` Sec, `B4` `34.0%` Sec), while exposing where multi-hop reasoning still fails. | `RedacBench` (514 docs, 8,053 propositions) | **Confirmed** if Clause-Level Probe reaches **F1 $\ge 60$** (approaching `B3`'s `62.2` F1) at single-pass speed; manual error audit on remaining failures quantifies residual `E_IMPLICIT` vs. thresholding errors. |
| **H5** *(Sub-Second Latency Floor)* | Full single-pass prefill + linear/head readout on 4B–8B backbones breaks the 120×–348× generative latency wall. | Batch-1 Latency (120 docs = 30/bench) | **Confirmed** if median latency **$\le 0.5\text{ s/doc}$** and p95 **$\le 1.5\text{ s/doc}$** on **1× L40** ($>15\times$ faster than `B1`, $>35\times$ faster than `B3`). |

---

## 4. Two-Phase Experimental Design

### Phase 1 — Frozen-Backbone Probing & Attention Head Localization (Diagnostic)

**Selected Backbones (from Step 0 cache):**
- **Primary 1:** `B1` (`Privasis-Cleaner-4B`, 4B) — tests whether SFT preserved latent policy awareness or corrupted it via overfitting.
- **Primary 2:** `B2` (`Llama-3.1-8B-Instruct`, 8B) — general-purpose control backbone matching *Embarrassingly Simple* (AACL 2026).
- **Optional Control (if cached):** Base `Qwen3-4B` (isolates SFT effect vs. `B1`) and sparse-layer extraction on `B3` (`Gemma-4-31B-FP8`, 2× L40) strictly on `peep_probes` to directly test `H1` on `B3`'s `6.0%` global override failure.

**Two Single-Pass Representation Arms (`torch.no_grad()`, zero decoding):**
1. **Arm 1 — Layer-Wise Residual Stream Probe (`[Policy] + [Doc]`):**
   - Extract residual activations at 6 relative depths $l \in \{25\%, 50\%, 65\%, 75\%, 85\%, 100\%\}$ for: (i) policy-end token (global override signal), (ii) span mean/last token (`PEEP`, `Privasis-Zero`, `QuasiLeak`), and (iii) clause/sentence-end token (`RedacBench`, `QuasiLeak`).
2. **Arm 2 — Policy-to-Doc Attention Head Readout (`[Doc] + [Policy]`):**
   - Place the full document before the policy so every document token encodes rich bidirectional-like prior context before policy tokens attend back to it.
   - **Memory-safe extraction on 48 GB L40:** Never materialize full $N \times N$ attention matrices. For each layer/head $(l, h)$, compute only the rectangular query-key interaction between policy tokens ($Q_{\text{pol}}$) and document span/clause tokens ($K_{\text{doc}}$), reducing memory from $O(N^2)$ to $O(N_{\text{pol}} \times N_{\text{doc}})$.
   - Rank heads by validation AUROC to localize **Top-$K$ Policy-Relevant Heads** ($K \in \{16, 32, 64\}$) and fit regularized Logistic Regression with Platt probability calibration.

**Strict Zero-Leakage Split Protocol:**
- **`QuasiLeak-Bench`:** Fit probes exclusively on the untouched `sft_policy_shift/train` split (3,500 rows); evaluate strictly on the 500 frozen test pairs.
- **`PEEP`:** Fit on W14 PEEP train split (if available from Step 0) and evaluate cleanly on `peep_tdev`, `PEEP-LONG`, and `peep_probes`. Optionally report grouped 5-fold CV (by `doc_id`) strictly labeled as an *in-domain oracle ceiling*.
- **`Privasis-Zero`:** Report both (i) **zero-shot transfer** (probes fit on `PEEP`/`QuasiLeak`) and (ii) **grouped 5-fold CV by `doc_id`** (keeping `base_instruction` and `smoothed_instruction` of the same document in the same fold to prevent paraphrase leakage).
- **`RedacBench`:** Run **grouped 5-fold CV by both `doc_id` and `policy_id`** so probes cannot memorize policy templates across documents.

---

### Phase 2 — End-to-End Guardrail Evaluation & Residual Error Audit (All 4 Benchmarks)

Convert Phase 1 latent probabilities into the unified `(text, policy) → sanitized_text` guardrail interface and run the full `scripts/w15_eval.py` suite across three progressive ablations:

| Config | Components | Diagnostic Purpose |
|---|---|---|
| **`M0`** | Best-layer Residual Probe (`Arm 1: [Policy] + [Doc]`) + static threshold $\tau$ | Pure *Embarrassingly Simple*-style baseline extended to span/clause redaction. |
| **`M1`** | `M0` + Top-$K$ Policy-to-Doc Attention Head Readout (`Arm 2: [Doc] + [Policy]`) + Clause-level suppression toggle | Isolates the exact gain of **Attention Head Readout** (`H2`, `H3`) and **Clause-Level Grounding** (`H4`). |
| **`M2`** | `M1` + **Deterministic Policy Compiler** (`GLOBAL_OVERRIDE` short-circuit, `SCOPED_EXCEPTIONS` veto) + **Density-Adaptive Thresholding** | Full Week 16 system candidate combining internal representation grounding with deterministic policy control. |

**End-to-End Verification & Error Audit:**
1. Run `M0`, `M1`, `M2` on all 4 benchmarks + Batch-1 local latency (120 docs, 1× L40).
2. Score all outputs with unmodified `scripts/w15_eval.py` (2,000-bootstrap 95% CIs, local `gpt-oss-120b` remote answering & `RedacBench` entailment, swap-consistent `Gemma-4-31B-FP8` `JudgeQuality`).
3. Run `scripts/w15_audit.py` to export **80 failure cases** (20 per benchmark) for the top-performing configuration (`M1` or `M2`), manually tag root causes (`E_UNDER`, `E_OVER`, `E_DISOBEY`, `E_IMPLICIT`), and compare the failure shift directly against Week 15's `B1` and `B3` audit tables.

---

## 5. Target Gates vs. Verified Week 15 Baselines

| Evaluation Axis | Best W15 Baseline (`B1` / `B3` / `B4`) | Phase 1 Diagnostic Gate (`M0`/`M1`) | Phase 2 System Target (`M2`) |
|---|---|---|---|
| **Batch-1 Latency (120 docs)** | `B4` 0.065 s · `B1` 7.83 s · `B3` 18.70 s (2× GPU) | **$\le 0.35\text{ s}$** median (1× L40) | **$\le 0.5\text{ s}$** median / **$\le 1.5\text{ s}$** p95 (1× L40) |
| **PEEP-LONG (Dense Leak / ATC)** | `B3` 83.0% dense leak / 21.2% ATC (`TAG_j2` 27.8%) | Clear drop below 83% dense leak | **$\le 45\%$** dense leak · **$\ge 30\%$** ATC |
| **PEEP Override Probes** | `B1` 23.0% · `B3` 32.0% (6.0% global) · `B2` 51.0% | Quantify `H1` gap vs. 6%–32% | **$\ge 85\%$** overall ($\ge 95\%$ global, $\ge 75\%$ scoped) |
| **Privasis-Zero (`base` & `smooth`)** | `B1` 94.3/88.0 · `B3` 92.7/89.6 (Dense leak 47–51%) | Quantify `H3` dense cliff & attr flip | **$\ge 92\%$** Drop · **$\ge 88\%$** Keep · **$\le 30\%$** dense leak · **$\le 3\%$** flip |
| **QuasiLeak `sft_policy_shift`** | `B1` 47.3% (+7.5 pp) · `B3` 69.9% (+46.8 pp) | Quantify `H2` Policy-Response $\Delta$ | **$\ge 78\%$** Joint Selectivity · **$\ge 50\%$** all-cues suppression |
| **RedacBench (514 docs, 8,053 props)** | `B1` 40.5 F1 · `B3` 62.2 F1 (60.9% Sec / 63.5% Util) | Quantify `H4` Clause Probe F1 & `E_IMPLICIT` | **$\ge 68\text{ F1}$** (Security $\ge 65\%$ and Utility $\ge 70\%$) |

---

## 6. Execution Schedule & Artifact Map

| Day | Milestone | Scripts & Outputs |
|---|---|---|
| **Day 1** | **Step 0 Inventory & Feature Extraction** | `scripts/w16_check_assets.py` $\rightarrow$ `reports/week16_data/asset_inventory.json`, `configs/w16_manifest.yaml`<br>`scripts/w16_extract_reps.py` $\rightarrow$ cached FP16 layer residuals & Policy-to-Doc head scores under `runs/w16/reps/` |
| **Day 2** | **Phase 1 Diagnostics (`H1`–`H4`)** | `scripts/w16_probe_diag.py` $\rightarrow$ layer sweeps, head localization AUROC, zero-leakage probe metrics in `reports/week16_data/w16_diag_summary.json` |
| **Day 3–4** | **Phase 2 End-to-End Runs & Eval (`H5`)** | `scripts/w16_run_guardrail.py` (`M0`, `M1`, `M2` + Batch-1 latency `runs/w16/latency__M*.json`)<br>Unmodified `scripts/w15_eval.py` $\rightarrow$ `reports/week16_data/w16_summary.json` |
| **Day 5** | **80-Case Residual Error Audit & Report** | `scripts/w15_audit.py` $\rightarrow$ `reports/week16_data/error_audit_tagged_w16.json`<br>Final report: `reports/week16_report.md` |

---

## 7. Week 17 Decision Matrix (Post-Diagnosis Branching)

| Observed Week 16 Outcome | Scientific Diagnosis | Week 17 Action |
|---|---|---|
| **Scenario A:** `M1`/`M2` meets or approaches target gates across all 4 benchmarks; remaining errors are mostly boundary/thresholding. | Frozen internal representations + policy-conditioned head readout are sufficient without full-model retraining. | Refine **Multi-Granularity Latent Guardrail** (minimal cue-cluster suppression for `QuasiLeak`, optimal head pruning) and prepare paper-grade ablations against AACL 2026 & W15 baselines. |
| **Scenario B:** `H2` fails — frozen backbone probes exhibit PII shortcutting (low Policy-Response $\Delta$ on `QuasiLeak` even with Head Readout). | Frozen representations do not linearly separate dynamic policy flips on identical text. | Train a lightweight **Counterfactual Contrastive LoRA** on `QuasiLeak` train + counterfactual `PEEP`/`Privasis` flips to explicitly separate latent span states under flipped policies, then re-attach the single-pass probe/head readout. |
| **Scenario C:** `H1`–`H3` succeed strongly on `PEEP`/`Privasis`/`QuasiLeak`, but `H4` plateaus on `RedacBench` `E_IMPLICIT`. | Linear/head representations solve explicit & quasi-evidence disclosure, while multi-hop implicit propositions require deeper reasoning. | Build a **2-Tier Uncertainty-Routed Cascade** (inspired by *PrivGate*): single-pass latent guardrail handles 80–90% of text in $< 0.3\text{ s}$, routing only high-entropy clauses to a targeted clause-level reasoner. |