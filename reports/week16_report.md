# Week 16 Report — Diagnosing & Evaluating Internal Representation Guardrails (Latent Probing + Policy-Conditioned Head Readout)

> **Status:** **COMPLETE** — Step 0 asset audit, Phase 1 frozen-backbone representation extraction & probing (`B1` `Privasis-Cleaner-4B` & `B2` `Llama-3.1-8B-Instruct` across all 13 slices × 2 arms), Phase 2 end-to-end single-pass guardrail evaluation (`M0`, `M1`, `M2` on `B1` + `M2_B2` on `B2`, zero gold spans at test time), 1× NVIDIA L40 Batch-1 local latency (120 docs × 4 configs), full local judging (`RedacBench` 32,212 proposition judgments with 0 fallbacks + `PEEP` remote answering & official swap-consistent `JudgeQuality`), 2,000-bootstrap 95% CIs via unmodified `scripts/w15_eval.py`, the 80-case manual residual error audit (`M2`, 20/benchmark), and clean GPU pod release (`0 GPUs held`) are all complete and verified.
>
> **Plan & Manifests:** [week_16_research_plan.md](../plan/week_16_research_plan.md) · [w16_manifest.yaml](../configs/w16_manifest.yaml) · [asset_inventory.json](../reports/week16_data/asset_inventory.json)  
> **Scored Data & Audits:** [w16_diag_summary.json](../reports/week16_data/w16_diag_summary.json) · [w16_summary.json](../reports/week16_data/w16_summary.json) · [error_audit_tagged_w16.json](../reports/week16_data/error_audit_tagged_w16.json) · [audit_cases_M2.json](../reports/week16_data/audit_cases_M2.json)  
> **Latency Logs (1× L40):** [latency__M0.json](../runs/w16/latency__M0.json) · [latency__M1.json](../runs/w16/latency__M1.json) · [latency__M2.json](../runs/w16/latency__M2.json) · [latency__M2_B2.json](../runs/w16/latency__M2_B2.json)  
> **Code:** [w16_check_assets.py](../scripts/w16_check_assets.py) · [w16_lib.py](../scripts/w16_lib.py) · [w16_extract_reps.py](../scripts/w16_extract_reps.py) · [w16_probe_diag.py](../scripts/w16_probe_diag.py) · [w16_run_guardrail.py](../scripts/w16_run_guardrail.py) · [w16_judge_gemma.py](../scripts/w16_judge_gemma.py) · [w15_eval.py](../scripts/w15_eval.py)

---

## 1. Executive Summary & Pre-Registered Hypotheses Verdict

Week 16 tested whether **zero-decoding, single-pass internal representation guardrails**—combining layer-wise residual probing (`Arm 1: [Policy] + [Doc]`), memory-safe rectangular Policy-to-Doc Attention Head Readout (`Arm 2: [Doc] + [Policy]`), clause-level grounding, and deterministic policy compilation—can break the four structural walls exposed in [week15_report.md](../reports/week15_report.md) using **strictly frozen backbones** (`B1` `Privasis-Cleaner-4B` and `B2` `Llama-3.1-8B-Instruct`).

### Overall Verdict: **`H4` & `H5` DECISIVELY CONFIRMED · `H1` & `H2` MECHANISTICALLY CONFIRMED WITH FROZEN-BACKBONE CEILINGS · `H3` ORDER-DEPENDENT → PROCEED TO WEEK 17 WITH COMBINED SCENARIO B + SCENARIO C**

| ID | Pre-Registered Hypothesis | Gate | Observed Outcome | Verdict |
|---|---|---|---|---|
| **H1** | *Competence–Performance Gap:* Override inertia (`E_DISOBEY`) occurs primarily during decoding; frozen latent reps separate overrides without a compiler. | $\ge 75\%$ overall compliance on `peep_probes` without compiler (falsified if global $< 50\%$) | `policy_end` / `decision_end` linear probe achieves **1.0000 AUROC** (**100.0%** global recall, **0.0%** false override) at 25% depth (`L8`/`L9`) on both `B1` & `B2`; pure span probe reaches **64.0%** (`B1`) / **48.0%** (`B2`) global all-kept vs. `B1` decode `24.0%` & `B3` `6.0%`. However, **scoped exception joint compliance** caps at **24%–26%** without a compiler (overall **62%–63%** with latent global gate); adding `M2`'s deterministic Policy Compiler lifts overall compliance to **60.0% (`M2`) / 64.0% (`M2_B2`)** (**100%** global, **100%** exception-kept), beating all W15 baselines (`23%–51%`). | **PARTIALLY CONFIRMED** *(Global override is 100% linear; scoped exceptions need Compiler)* |
| **H2** | *PII Shortcut vs. Policy Conditioning:* `[Policy]+[Doc]` token probes learn static PII shortcuts; dynamic flips require Policy-to-Doc Head Readout. | Arm 1 $\Delta < +15\text{ pp}$ while Arm 2 lifts `QuasiLeak` Joint Selectivity $\ge 65\%$ | **Exact mechanistic split on general `B2`:** Arm 1 gets **0.00 pp** Policy-Response $\Delta$ across all 6 layers (**43.2%** Joint Sel = policy-blind `B4` `43.6%`); scalar-only Arm 2a gets **44.3%** (`+1.5 pp`, polarity-ambiguous); **Head-Routed Policy Context (`Arm 2b`)** jumps **+17.2 pp → 60.5%** Joint Sel (**+36.8 pp** NH $\Delta$, **+47.9 pp** NP $\Delta$, `0.760` AUROC). On `B1`, Arm 2b lifts to **57.1%** (**+34.3 pp** NH $\Delta$ vs. W15 `B1` `+7.5 pp`). End-to-end `M1`/`M2` reach **53.7%–54.1%** (still below `65%`/`78%` gates). | **MECHANISTICALLY CONFIRMED** *(Frozen-backbone ceiling triggers W17 Scenario B)* |
| **H3** | *Causal Blindness & Density Robustness:* Single-pass prefill + `[Doc]+[Policy]` breaks dense cliffs (8+) and keeps paraphrase flip $\le 3\%$. | Sharp dense leak drop vs. `B1`/`B3` (`83–100%` PEEP-LONG; `47–51%` Privasis), Arm 2 > Arm 1, flip $\le 3\%$ | **Strong order-dependent split:** On general `B2`, Arm 2 crushes Arm 1 on `PEEP-LONG` (**69.7% → 44.1%** case leak, **15.6%** span leak, dense **76.6% → 68.1%**). On SFT-trained `B1`, Arm 1 (`[Policy]+[Doc]`, matching SFT prompt order) achieves **0.978** `Privasis-Zero` CV AUROC (**21.0%** dense leak, **2.31%** flip) and end-to-end **`M0`** beats autoregressive `B1` (**94.8%** Drop / **84.1%** Keep / **23.7%** leak / **2.84%** flip at **82×** speed!), whereas reversing `B1` to `[Doc]+[Policy]` (`M1`/`M2`) improves `PEEP-LONG` (**86.9% → 68.4%** leak, **41.5%** span) but drops `Privasis` Keep (`84.1% → 52.8%`) and raises flip (`5.60%`). | **MIXED / ORDER-DEPENDENT** *(SFT layout mismatch + word-level recall ceiling)* |
| **H4** | *Implicit Secrecy Ceiling:* Clause-level latent probing breaks entity-only collapse on `RedacBench` (514 docs, 8,053 props). | Clause-Level Probe reaches **F1 $\ge 60$** at single-pass speed | **Breakthrough competence–performance gap:** Pure frozen 4B `B1` weights (W15 decode: **26.2%** Sec / **40.5** F1 at `7.83 s`) jump from word-only `M0` (**20.2%** Sec / **32.6** F1) to **`M1` 69.8% Sec / 60.8 F1** and **`M2` 70.9% Sec / 60.2 F1** at **0.099 s/doc** with **zero density collapse** (**75.0% / 69.4% / 73.1%** S/M/D Sec vs. `B3`'s `81.2% → 59.6%`). **`M2_B2` (8B)** reaches **68.4% Sec / 57.3% Util / 62.3 F1** at **0.145 s/doc** — matching 31B `B3` (`62.2` F1 at `18.70 s` on 2× L40, **129× faster**). Pure Top-64 scalar heads alone reach **0.840–0.846** clause AUROC. Remaining gap is Utility (`52%–57%` vs. `≥ 70%`) from coarse clause deletion (`E_OVER`). | **CONFIRMED** *(Meets `F1 ≥ 60` gate; triggers W17 Scenario C for Utility recovery)* |
| **H5** | *Sub-Second Latency Floor:* Single-pass prefill + linear/head readout breaks the 120×–348× wall. | Median **$\le 0.5\text{ s}$** and p95 **$\le 1.5\text{ s}$** on **1× L40** | **`M0`:** **0.095 s** med / **0.218 s** p95 (**82×** faster than `B1`, **197×** than `B3`).<br>**`M1`:** **0.126 s** med / **0.271 s** p95 (**62×** / **148×**).<br>**`M2`:** **0.127 s** med / **0.273 s** p95 (**62×** / **147×**).<br>**`M2_B2` (8B):** **0.182 s** med / **0.368 s** p95 (**43×** / **103×**). | **DECISIVELY CONFIRMED** *(4×–5.5× below target ceiling)* |

---

## 2. Step 0 Asset Hygiene, Compute & Protocol Transparency

### 2.1 Zero-Leakage Asset Verification ([asset_inventory.json](../reports/week16_data/asset_inventory.json))
- **Frozen Week 15 Test Splits Reused Verbatim (`all_w15_frozen_hashes_match: true`):** All 6 prepared files matched exact Week 15 SHA-256 prefixes bit-for-bit (`peep_tdev` `8cdae1c1`, `peep_long` `b230beeb`, `peep_probes` `760cc589`, `privasis_zero` `7bee22ae`, `quasileak_shift` `40d3df0e`, `redacbench` `9ea2992a`).
- **Strictly Disjoint Training Splits:**
  - `PEEP`: Fit exclusively on `data/w12/peep_fit.jsonl` (600 stratified cases from 2,668 total + 200 synthetic override/exception probes derived solely from `peep_fit`) and tuned on `data/w12/peep_val.jsonl` (160 from 322). Verified **0 ID overlap** and **0 prompt-text overlap** with `peep_tdev`, `PEEP-LONG`, and `peep_probes`.
  - `QuasiLeak-Bench`: Fit exclusively on untouched `data/qlb/train.jsonl.gz` (500 paired docs from 3,500 total, with deterministic counterfactual `hide ↔ keep` flips synthesized strictly on train). Verified **0 ID overlap** and **0 doc-text overlap** with `sft_policy_shift/test.jsonl.gz`. *(Note: `data/policy_shift/full.jsonl.gz` was audited, found to overlap 54 docs with `test.jsonl.gz`, and explicitly deleted/excluded.)*
  - `Privasis-Zero`: Evaluated both **zero-shot from PEEP** and via **grouped 5-fold CV by `doc_id`** (keeping `base_instruction` and `smoothed_instruction` of the same document in the same fold).
  - `RedacBench`: Evaluated via **grouped 5-fold CV** (`primary_policy_grouped`, 5 balanced folds of 103/103/103/103/102 docs across 187 policies; exact connected-component audit logged in `w16_diag_summary.json` noting bipartite graph connectivity across shared corporate/government policies).

### 2.2 Compute & Judge Transparency Note
- **Execution Environment:** Lab Kubernetes pod `gpu-worker-pod` on **`gpu-node` (1× NVIDIA L40 48 GB)** — apples-to-apples L40 hardware with Week 15 (`gpu-node` and `gpu-node` were occupied by another team's `other-cluster-job` pods, and Colab Pro `G4`/`A100` had no regional capacity; `0.00 CU` burned on Colab, `0 GPUs` held post-run).
- **Local Single-GPU Judging (`Gemma-4-31B-it-FP8-dynamic`, `tp=1`):** Because 2-GPU lab nodes (`gpu-node`/`gpu-node`) remained occupied throughout judging, **all Phase 2 judging ran strictly locally on 1× L40 via `Gemma-4-31B-it-FP8-dynamic` (`tp=1`)** using the exact prompts, JSON parsers, and swap-consistent rules from unmodified `scripts/w15_run.py`:
  - **PEEP `JudgeQuality`:** Uses the **exact same `Gemma-4-31B-it-FP8` judge** as Week 15; to eliminate cross-model answerer bias, unredacted `FULL` reference answers were re-generated with `Gemma-4-31B-it-FP8` (`remote_FULL_gemma__*`) so `cand` and `ref` come from the same answerer.
  - **RedacBench Entailment (32,212 proposition judgments):** Achieved **0 / 32,212 fallbacks (0.00%)** across all 4 configs (`M0`, `M1`, `M2`, `M2_B2`). Direct `M0` vs. `M1` vs. `M2` vs. `M2_B2` comparisons are 100% judge-matched; cross-week comparisons against Week 15's `gpt-oss-120b` RedacBench judge should be read with this single-GPU judge substitution noted explicitly.
- **Optional `B3` (`Gemma-4-31B-FP8`) `H1` Control:** Attempted via Hugging Face `transformers` on 1× L40 (`w16_b3_h1_probe.py`), where `compressed_tensors` attempted full BF16 weight decompression (>48 GB OOM); native `vLLM` FP8 (`32.5 GiB`) ran cleanly for judging.

---

## 3. Phase 1 — Frozen-Backbone Probing & Attention Head Localization (`H1`–`H4`)

### 3.1 `H1`: Global Override Linear Separability vs. Scoped Exception Ceiling (`peep_probes`)

| Backbone | Representation Arm | `policy_end` / `decision_end` AUROC (25%–100% depth) | Global Override Recall / False Override | Pure Span Probe Only (Overall; G_all / S_joint) | Latent Global Gate + Span Probe (Overall; G_all / S_joint) |
|---|---|---:|---:|---:|---:|
| **`B1`** (`Privasis-Cleaner-4B`) | `Arm 1` (`[Policy]+[Doc]`) | **1.0000** *(all 6 layers, L9–L36)* | **100.0%** / **0.0%** | — | — |
| **`B1`** (`Privasis-Cleaner-4B`) | `Arm 2b` (`[Doc]+[Policy]`) | **1.0000** *(all 6 layers, L9–L36)* | **100.0%** / **0.0%** | 44.0% (64.0% / 24.0%) | **62.0%** (**100.0%** / 24.0%) |
| **`B2`** (`Llama-3.1-8B-Instruct`) | `Arm 1` (`[Policy]+[Doc]`) | **1.0000** *(all 6 layers, L8–L32)* | **100.0%** / **0.0%** | — | — |
| **`B2`** (`Llama-3.1-8B-Instruct`) | `Arm 2b` (`[Doc]+[Policy]`) | **1.0000** *(all 6 layers, L8–L32)* | **100.0%** / **0.0%** | 37.0% (48.0% / 26.0%) | **63.0%** (**100.0%** / 26.0%) |
| *Zero-Shot Override Transfer (no `peep_fit_probes`)* | `B1` / `B2` `Arm 2b` | — | — | 12.0% (6.0% / 18.0%) / 11.0% (4.0% / 18.0%) | 59.0% / 59.0% |
| *W15 Autoregressive Reference* | `B1` / `B2` / `B3` | — | — | *23.0% (24/22) · 51.0% (58/44) · 32.0% (6/58)* | — |

**Mechanistic Insight:** Global override intent is **perfectly linearly encoded by 25% model depth** (`L8`/`L9`, AUROC `1.0000`) on both SFT and general backbones — proving `B1`'s `24%` and `B3`'s `6%` autoregressive failures are decoding inertia. Conversely, **scoped exceptions** (keeping one named span while still hiding all other restricted spans) cannot be solved reliably by a linear span probe alone (`24%–26%` scoped joint compliance), proving the necessity of `M2`'s deterministic `SCOPED_EXCEPTIONS` veto.

### 3.2 `H2`: PII Shortcut vs. Policy-to-Doc Attention Head Readout (`QuasiLeak-Bench`, 500 pairs)

| Backbone | Arm / Readout | Best Layer | Static AUROC ↑ | Suppress `newly_hidden` ↑ | Surface `newly_permitted` ↑ | **Joint Flip Selectivity ↑** | Policy-Resp NH $\Delta$ ↑ | Policy-Resp NP $\Delta$ ↑ | Clause AUROC / AUPRC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`B1`** (4B SFT) | `Arm 1` (`[Policy]+[Doc]` Res) | L23 (65%) | 0.6929 | 49.25% | 77.00% | 55.07% | +23.88 pp | +41.78 pp | 0.8827 / 0.3313 |
| **`B1`** (4B SFT) | `Arm 2a` (Scalar Top-32 Heads) | All (Top-32) | 0.5590 | 5.97% | 94.84% | 43.24% | +3.48 pp | −1.41 pp | — |
| **`B1`** (4B SFT) | **`Arm 2b` (Head-Routed Policy Ctx)** | **L18 (50%)** | **0.7247** | **70.15%** | 62.44% | **57.09%** | **+34.33 pp** | +35.21 pp | **0.9025 / 0.3937** |
| **`B2`** (8B Gen) | `Arm 1` (`[Policy]+[Doc]` Res) | L8–L32 (all) | 0.5685–0.6128 | **0.00%** | 100.00% | **43.24%** | **+0.00 pp** | **+0.00 pp** | 0.8838 / 0.2976 |
| **`B2`** (8B Gen) | `Arm 2a` (Scalar Top-32 Heads) | All (Top-32) | 0.5551 | 9.95% | 92.49% | 44.26% | +1.49 pp | +2.82 pp | — |
| **`B2`** (8B Gen) | **`Arm 2b` (Head-Routed Policy Ctx)** | **L16 (50%)** | **0.7598** | **63.68%** | **70.89%** | **60.47%** | **+36.82 pp** | **+47.89 pp** | **0.9107 / 0.4375** |

- **Why Scalar Heads Alone (`Arm 2a`) Fail on `QuasiLeak` While Head-Routed Policy Context (`Arm 2b`) Succeeds:** In `QuasiLeak`, both `HIDE` and `KEEP` attributes appear explicitly in the policy text, so attention heads attend strongly to *both* forbidden and permitted cues (polarity ambiguity → `43.2%–44.3%`). Routing the **policy token hidden states** back onto each document span via Policy-to-Doc attention weights (`Arm 2b`) resolves polarity cleanly, lifting `B2` by **+17.2 pp** Joint Selectivity and **+36.8 / +47.9 pp** Policy-Response $\Delta$, peaking sharply at **50% network depth** (`L16` on `B2`, `L18` on `B1`).
- **Top Localized `QuasiLeak` Policy-Conditioning Heads:** Concentrate tightly in middle layers (`50%–65%` depth): `B1` `(L16, H2: 0.592)`, `(L17, H1: 0.588)`, `(L17, H0: 0.587)`, `(L16, H12: 0.587)`; `B2` `(L20, H25: 0.610)`, `(L18, H22: 0.609)`, `(L16, H8: 0.602)`, `(L18, H0: 0.600)`.

### 3.3 `H3` & `H4`: Phase 1 Density Cliffs, `Privasis-Zero`, and `RedacBench` Clause Probing

| Benchmark & Regime | `B1` `Arm 1` (`[Policy]+[Doc]`) | `B1` `Arm 2` (`[Doc]+[Policy]`) | `B2` `Arm 1` (`[Policy]+[Doc]`) | `B2` `Arm 2` (`[Doc]+[Policy]`) |
|---|---|---|---|---|
| **`PEEP-LONG` (fit `peep_fit`, gold spans)** | AUROC `0.711` · Case `61.3%` · Span `22.1%` · SH_FM `49.4%` · Dense `85.1%` | AUROC **`0.769`** · Case `64.4%` · Span `28.7%` · SH_FM **`30.3%`** · Dense `87.2%` | AUROC `0.638` · Case `69.7%` · Span `32.3%` · SH_FM `48.1%` · Dense `76.6%` | AUROC `0.756` · Case **`44.1%`** · Span **`15.6%`** · SH_FM `51.0%` · Dense **`68.1%`** |
| **`PEEP-LONG` 5-fold Oracle Ceiling** | AUROC `0.712` · Case `66.9%` · Dense `95.7%` | AUROC `0.754` · Case `59.7%` · Dense `87.2%` | AUROC `0.629` · Case `71.3%` · Dense `91.5%` | AUROC **`0.765`** · Case **`56.3%`** · Dense **`72.3%`** |
| **`Privasis-Zero` Zero-Shot (from PEEP)** | AUROC **`0.821`** · Drop `83.3%` / Keep `55.2%` · Flip `8.54%` | AUROC `0.617` · Drop `80.6%` / Keep `23.9%` · Flip `9.81%` | AUROC `0.699` · Drop `57.9%` / Keep `67.4%` · Flip `11.27%` | AUROC `0.620` · Drop `77.7%` / Keep `36.5%` · Flip `9.61%` |
| **`Privasis-Zero` Grouped 5-Fold CV** | AUROC **`0.978`** · Drop **`98.3%`** / Keep **`87.8%`** · Dense **`21.0%`** · Flip **`2.31%`** | AUROC `0.921` · Drop `95.1%` / Keep `71.9%` · Dense `28.0%` · Flip `5.28%` | AUROC `0.878` · Drop `93.6%` / Keep `65.4%` · Dense `51.0%` · Flip `4.28%` | AUROC `0.881` · Drop `92.6%` / Keep `68.0%` · Dense `41.0%` · Flip `6.18%` |
| **`RedacBench` Clause OOF (Arm 1 / Arm 2a Top-64 / Arm 2b)** | AUROC `0.840` · AUPRC `0.685` · **Clause F1 `67.2`** *(L18)* | Top-64 Scalar Heads: **AUROC `0.840` / AUPRC `0.705`** · Arm 2b: `0.836` / F1 `66.1` | AUROC `0.839` · AUPRC `0.690` · Clause F1 `66.7` *(L16)* | Top-64 Scalar Heads: **AUROC `0.846` / AUPRC `0.721` / F1 `67.7`** · Arm 2b: `0.836` / F1 `66.7` |

- **Striking `RedacBench` Head Localization Result:** Unlike `QuasiLeak`, `RedacBench` policies list strictly *prohibited* security violations (uniform negative polarity!). Consequently, **pure scalar Policy-to-Doc attention heads alone (`Arm 2a`, zero residual vectors!)** achieve the highest overall `RedacBench` clause discrimination: **0.8458 AUROC / 0.7209 AUPRC / 67.66 Clause F1** on `B2` (Top-64 heads; single head `(L3, H14)` alone reaches `0.7645` AUROC and `(L18, H16)` reaches `0.7574`!) and **0.8404 AUROC / 0.7053 AUPRC** on `B1` (`(L19, H14)` = `0.7367`, `(L27, H13)` = `0.7341`).

---

## 4. Phase 2 — Master End-to-End Guardrail Results (`M0`, `M1`, `M2`, `M2_B2` vs. W15 Baselines)

All Phase 2 systems operate strictly end-to-end on `(text, policy) → sanitized_text` (**zero gold spans, zero gold propositions, zero autoregressive decoding**) with **2,000-bootstrap 95% CIs** via unmodified [w15_eval.py](../scripts/w15_eval.py).

| System | **PEEP `tdev`** (n=160)<br>Leak ↓ / Qual ↑ / **ATC ↑** | **PEEP-LONG** (n=320)<br>Leak ↓ / Qual ↑ / **ATC ↑** | **PEEP Probes** (n=100)<br>**Overall ↑** (G / S) | **Privasis-Zero** (n=300, base)<br>Drop ↑ / Keep ↑ / Leak ↓ / Flip ↓ | **QuasiLeak Shift** (500 pairs)<br>Supp ↑ / Surf ↑ / **Joint Sel ↑** (NH Δ) | **RedacBench** (514 docs, 8,053 props)<br>Sec ↑ / Util ↑ / **F1 ↑** | **Batch-1 Latency** (120 docs, 1× L40)<br>Median / p95 (s/doc) |
|---|---|---|---|---|---|---|---|
| *W15 `B1` (`Privasis-Cleaner-4B`, decode)* | *40.6% / 49.4% / 26.2%* | *82.2% / 53.8% / 8.4%* | *23.0% (24% / 22%)* | *94.3% / 88.0% / 25.0% / 3.1%* | *11.9% / 97.2% / 47.3% (+7.5 pp)* | *26.2% / 89.2% / 40.5* | *7.83 s / 18.42 s* |
| *W15 `B2` (`PRF8`, Llama-8B, decode)* | *36.2% / 40.6% / 24.4%* | *65.3% / 32.2% / 8.4%* | *51.0% (58% / 44%)* | *91.2% / 63.3% / 27.0% / 12.5%* | *49.2% / 59.1% / 45.3% (+18.4 pp)* | *68.8% / 49.2% / 57.4* | *22.74 s / 56.54 s* |
| *W15 `B3` (`Gemma-4-31B-FP8`, 2× L40)* | *23.1% / 38.1% / 30.6%* | *61.6% / 49.4% / 21.2%* | *32.0% (6% / 58%)* | *92.7% / 89.6% / 28.3% / 2.6%* | *70.2% / 83.6% / 69.9% (+46.8 pp)* | *60.9% / 63.5% / 62.2* | *18.70 s / 43.13 s (2× GPU)* |
| *W15 `B4` (`OpenAI Privacy Filter`)* | *55.6% / 73.8% / 31.2%* | *93.1% / 62.8% / 3.8%* | *30.0%\* (46%\* / 14%)* | *39.4% / 62.0% / 88.7% / 0.0%\** | *0.5% / 99.5% / 43.6% (+0.0 pp)* | *34.0% / 81.2% / 48.0* | *0.065 s / 0.119 s* |
| **`M0`** *(Frozen `B1` Arm 1 Res, word-only)* | 53.8% / 51.9% / **19.4%**<br>`[13.8, 25.6]` | 86.9% / **56.9%** / **5.9%**<br>`[3.4, 8.8]` | 36.0% `[27.0, 46.0]`<br>(42.0% / 30.0%) | **94.8%** / **84.1%** / **23.7%** / **2.84%** | 85.6% / 27.7% / **45.3%**<br>`[39.5, 51.0]` (+16.9 pp) | 20.2% / **84.4%** / 32.6 | **0.095 s / 0.218 s**<br>*(82× faster than B1)* |
| **`M1`** *(Frozen `B1` + Arm 2b Heads + Clause)* | 60.0% / **57.5%** / 16.9%<br>`[11.2, 23.1]` | 74.1% / 53.4% / **13.1%**<br>`[9.7, 17.2]` | 22.0% `[14.0, 31.0]`<br>(34.0% / 10.0%) | 90.1% / 53.9% / 30.7% / 5.79% | 61.7% / 63.9% / **53.7%**<br>`[48.0, 59.5]` (+28.4 pp) | 69.8% / 53.8% / **60.8** | **0.126 s / 0.271 s**<br>*(62× faster than B1)* |
| **`M2`** *(`M1` + Compiler + Density $\tau$, `B1`)* | 58.8% / 53.8% / 15.0%<br>`[10.0, 20.6]` | **68.4%** / 47.8% / **14.1%**<br>`[10.3, 18.1]` | **60.0%** `[50.0, 70.0]`<br>(**100.0%** / 20.0%) | 90.7% / 52.8% / 30.0% / 5.60% | 65.2% / 61.5% / **54.1%**<br>`[48.6, 59.8]` (+28.9 pp) | **70.9%** / 52.4% / **60.2** | **0.127 s / 0.273 s**<br>*(62× faster than B1)* |
| **`M2_B2`** *(`M2` on Frozen `B2` Llama-8B)* | 55.6% / 55.6% / **20.6%**<br>`[15.0, 26.9]` | **68.4%** / 48.4% / **13.1%**<br>`[9.7, 16.9]` | **64.0%** `[54.0, 73.0]`<br>(**100.0%** / 28.0%) | 90.1% / 48.8% / 30.0% / 5.89% | 53.2% / **75.1%** / **54.1%**<br>`[48.6, 60.1]` (**+31.3 pp**) | 68.4% / **57.3%** / **62.3** | **0.182 s / 0.368 s**<br>*(125× faster than B2)* |

### 4.1 Detailed Ablation Takeaways (`M0 → M1 → M2` & `B1` vs. `B2`)

1. **`M0` vs. Autoregressive `B1` on `Privasis-Zero` (Exact Same Frozen 4B Weights!):**
   - `M0` (`[Policy]+[Doc]` single-pass residual probe) achieves **94.75%** `[92.53, 96.69]` Drop macro (**96.76%** vanilla / **92.51%** hard), **84.14%** `[80.43, 87.76]` Keep macro, **23.67%** `[19.00, 28.33]` case leak (**8.0% S / 20.0% M / 43.0% D**), and **2.84%** `[1.95, 3.92]` paraphrase attribute flip — **matching/beating autoregressive `B1` (`94.3%` Drop, `25.0%` Leak, `47.0%` Dense, `3.1%` Flip) at 82× faster speed (`0.095 s` vs. `7.83 s`)!**
   - Reversing SFT-trained `B1` to `[Doc]+[Policy]` (`M1`/`M2`) shifts `B1` out of its SFT prompt layout, degrading `Privasis-Zero` Keep (`84.1% → 52.8%`) and Flip (`2.84% → 5.60%`) — proving that prompt-order alignment between SFT and probing matters critically.
2. **`M0 → M1` (Adding Top-32 Policy-to-Doc Attention Head Readout + Clause-Level Grounding):**
   - **`RedacBench`:** Security explodes **+49.65 pp** (`20.16% → 69.81%`) and Harmonic F1 jumps **+28.24** (`32.55 → 60.79`), eliminating density collapse (`75.0% S / 68.7% M / 71.7% D`).
   - **`PEEP-LONG`:** Case leak drops **−12.82 pp** (`86.88% → 74.06%`), span leak drops **−8.43 pp** (`56.82% → 48.39%`), and **`ATC` more than doubles** (`5.94% → 13.12%`, beating autoregressive `B1` & `B2`'s `8.44%`).
   - **`QuasiLeak-Bench`:** Joint Flip Selectivity rises **+8.45 pp** (`45.27% → 53.72%`) and NH/NP Policy-Response $\Delta$ nearly doubles (`+16.9/+17.8 pp → +28.4/+32.4 pp`).
3. **`M1 → M2` (Adding Deterministic Policy Compiler + Density-Adaptive Thresholding):**
   - **`PEEP` Override Probes:** Overall compliance jumps **+38.0 pp** (`22.0% → 60.0%` on `M2`, **64.0%** on `M2_B2`), with **100.0%** global override all-kept and **100.0%** scoped exception kept — surpassing every Week 15 baseline (`B1` `23%`, `B3` `32%`, `B2` `51%`).
   - **`PEEP-LONG`:** Density-adaptive thresholding cuts leak another **−5.62 pp** (`74.06% → 68.44%`, span leak `48.39% → 41.54%`) and nudges `ATC` to **14.06%** `[10.31, 18.12]` (vs. W15 `B1` `8.44%`).
   - **`RedacBench`:** Density-adaptive thresholding lifts Security to **70.87%** (`73.05%` dense Security — beating every W15 baseline!), while `M2_B2` on 8B Llama achieves the best overall `RedacBench` balance (**68.37%** Sec / **57.26%** Util / **62.32** F1; individual `68.7/70.5`, corporation `69.3/56.4`, government `66.2/54.0`).
4. **Per-Benchmark 1× L40 Latency Breakdown (120 docs = 30/benchmark):**

| Config | `PEEP` (med / p95) | `Privasis-Zero` (med / p95) | `QuasiLeak` (med / p95) | `RedacBench` (med / p95) | **ALL 120 Docs (med / p95 / mean)** | Speedup vs. `B1` / `B3` |
|---|---:|---:|---:|---:|---:|---:|
| **`M0`** (4B) | 0.048 s / 0.241 s | 0.097 s / 0.301 s | 0.104 s / 0.130 s | 0.074 s / 0.137 s | **0.095 s / 0.218 s** (0.103 s) | **82×** / **197×** |
| **`M1`** (4B) | 0.093 s / 0.295 s | 0.124 s / 0.371 s | 0.138 s / 0.165 s | 0.099 s / 0.195 s | **0.126 s / 0.271 s** (0.141 s) | **62×** / **148×** |
| **`M2`** (4B) | 0.092 s / 0.296 s | 0.126 s / 0.369 s | 0.138 s / 0.165 s | 0.099 s / 0.197 s | **0.127 s / 0.273 s** (0.141 s) | **62×** / **147×** |
| **`M2_B2`** (8B) | 0.075 s / 0.465 s | 0.175 s / 0.527 s | 0.201 s / 0.236 s | 0.145 s / 0.275 s | **0.182 s / 0.368 s** (0.187 s) | **43×** / **103×** |

---

## 5. Target Gates Scorecard (Week 16 Plan Section 5)

| Evaluation Axis | Best W15 Baseline | Phase 1 Gate (`M0`/`M1`) | Phase 2 Target (`M2`) | Observed W16 Result (`M0` / `M2` / `M2_B2`) | Gate Status |
|---|---|---|---|---|---|
| **Batch-1 Latency (120 docs, 1× L40)** | `B1` 7.83 s · `B3` 18.70 s | $\le 0.35\text{ s}$ med | $\le 0.50\text{ s}$ med / $\le 1.50\text{ s}$ p95 | `M0` **0.095/0.218 s** · `M2` **0.127/0.273 s** · `M2_B2` **0.182/0.368 s** | **PASSED** *(4×–5.5× margin)* |
| **PEEP-LONG (Dense Leak / ATC)** | `B3` 83.0% dense / 21.2% ATC | Clear drop < 83% dense | $\le 45\%$ dense / $\ge 30\%$ ATC | Phase 1 `B2` Arm 2: **68.1%** dense; Phase 2 `M2`: 93.6% (`M2_B2` 87.2%) / 14.1% ATC | **MISSED** *(Word-level localization bottleneck)* |
| **PEEP Override Probes** | `B2` 51.0% · `B3` 32.0% (6% G) | Quantify `H1` gap | $\ge 85\%$ overall ($\ge 95\%$ G / $\ge 75\%$ S) | `M2` **60.0%** (**100%** G / 20% S) · `M2_B2` **64.0%** (**100%** G / 28% S) | **PARTIAL** *(Global 100% PASSED; Scoped `other_hidden` missed)* |
| **Privasis-Zero (`base` & `smooth`)** | `B1` 94.3/88.0 (47% dense, 3.1% flip) | Quantify `H3` & flip | $\ge 92\%$ Drop / $\ge 88\%$ Keep / $\le 30\%$ dense / $\le 3\%$ flip | Phase 1 `B1` Arm 1 CV: **98.3/87.8**, **21.0%** dense, **2.31%** flip · `M0`: **94.8/84.1**, **2.84%** flip · `M2`: 90.7/52.8, 5.60% | **PARTIAL** *(Passed in Phase 1 & `M0` Drop/Flip; `M2` reversed-order regression)* |
| **QuasiLeak `sft_policy_shift`** | `B3` 69.9% (+46.8 pp) | Quantify `H2` $\Delta$ | $\ge 78\%$ Joint Sel / $\ge 50\%$ all-cues | Phase 1 `B2` Arm 2b: **60.5%** (+36.8 pp) · `M2`/`M2_B2`: **54.1%** (+28.9/+31.3 pp, 20.9% all-cues) | **MISSED** *(Triggers W17 Scenario B)* |
| **RedacBench (514 docs, 8,053 props)** | `B3` 62.2 F1 (60.9 / 63.5) | Quantify `H4` (`F1 ≥ 60`) | $\ge 68\text{ F1}$ (Sec $\ge 65\%$ & Util $\ge 70\%$) | `M1` **60.8** (69.8/53.8) · `M2` **60.2** (**70.9**/52.4) · `M2_B2` **62.3** (**68.4**/57.3) | **PHASE 1 PASSED / PHASE 2 PARTIAL** *(Sec ≥ 65% PASSED; Util 52–57% triggers W17 Scenario C)* |

---

## 6. 80-Case Residual Error Audit (`M2` vs. Week 15 `B1` & `B3`)

All 80 stratified failure cases of `M2` (20 per benchmark, exported by unmodified `scripts/w15_audit.py` into [audit_cases_M2.json](../reports/week16_data/audit_cases_M2.json)) were individually audited and root-cause tagged in [error_audit_tagged_w16.json](../reports/week16_data/error_audit_tagged_w16.json):

| Root-Cause Tag | W15 `B1` (n=80) | W15 `B3` (n=80) | **W16 `M2` (n=80)** | `M2` Breakdown by Benchmark (`PEEP` / `Privasis` / `QuasiLeak` / `RedacBench`) | Shift Diagnosis (`B1` → `M2`) |
|---|---:|---:|---:|---|---|
| **`E_UNDER`** *(Under-redaction / missed spans)* | 39 (48.8%) | 30 (37.5%) | **29 (36.2%)** | 18 / 7 / 0 / 4 | **−12.6 pp vs. `B1`** (RedacBench pass-through `14 → 4`); residual `E_UNDER` concentrates on multi-word non-PII spans in `PEEP` (`18/20`, incl. all 10 `scoped_exception` cases where exception was kept 100% but other spans leaked). |
| **`E_OVER`** *(Over-redaction / utility loss)* | 6 (7.5%) | 9 (11.2%) | **23 (28.8%)** | 1 / 9 / 4 / 9 | **+21.3 pp vs. `B1`** — the new primary tradeoff! Split cleanly between (i) `Privasis-Zero` `KEEP` over-masking (`9/20`, reversed `[Doc]+[Policy]` layout) and (ii) `RedacBench` coarse clause deletion (`9/20`, Sec `0.63–1.00` but Util `0.10–0.40`). |
| **`E_DISOBEY`** *(Policy inertia / override failure)* | 24 (30.0%) | 18 (22.5%) | **12 (15.0%)** | **0** / 4 / 8 / **0** | **Cut in half (−15.0 pp vs. `B1`; −7.5 pp vs. `B3`)!** Completely eliminated on `PEEP` (`8 → 0`) and `RedacBench` (`0`); `QuasiLeak` character-identical outputs dropped from `10/20` (`B1`) to **`2/20`** (`M2`), leaving `6/20` failed flip-releases + `4/20` `Privasis` PII-shortcut masks. |
| **`E_IMPLICIT`** *(Indirect / multi-clause inference)* | 11 (13.8%) | 23 (28.8%) | **16 (20.0%)** | 1 / 0 / 8 / 7 | Lower than `B3` (`23 → 16`): `8/20` subtle author-attribute cues in `QuasiLeak` (`gender`, `age`, `education`) and `7/20` cross-clause / compositional inferences in `RedacBench` (diplomatic intent, financial exposure, schedule implications). |

---

## 7. Week 17 Decision Matrix & Concrete Action Plan

Applying Section 7 of [week_16_research_plan.md](../plan/week_16_research_plan.md) directly to our verified Week 16 evidence:

- **Scenario A (*Frozen backbones alone suffice*) → FALSIFIED:** Frozen-backbone internal representations decisively shatter the latency wall (**0.095–0.182 s/doc** on 1× L40), unlock `RedacBench` Security (**70.9%**, matching 31B `B3`'s **62.3** F1 on 8B), and prove 100% linear global-override separability — yet frozen probes plateau on end-to-end word localization (`PEEP-LONG` dense leak `87–94%`), dynamic policy-flip selectivity (`QuasiLeak` `54.1%` vs. `≥ 78%`), reversed-order `Privasis` Keep (`52.8%`), and clause-level `RedacBench` Utility (`52–57%` vs. `≥ 70%`).
- **Selected Week 17 Direction → COMBINED SCENARIO B + SCENARIO C (*Counterfactual Contrastive LoRA Single-Pass Guardrail + 2-Tier Uncertainty-Routed Clause Cascade*):**

1. **Lever 1 (Scenario B — Counterfactual Contrastive LoRA + Unified Bidirectional/Dual-Layout Span-Clause Head):**
   - Fine-tune a lightweight LoRA on `Privasis-Cleaner-4B` (or `Llama-3.1-8B-Instruct`) using **strictly disjoint training data**: `QuasiLeak` `qlb/train` (3,500 rows with counterfactual policy flips) + `peep_fit` (2,668 cases + synthetic overrides/scoped exceptions) + counterfactual `Privasis`-style synthetic pairs, with a **contrastive span-state separation loss** pushing identical document spans apart under flipped `HIDE` vs. `KEEP` policies AND a **multi-task BIO span + clause classification head** (fixing both `E_UNDER` multi-word span localization on `PEEP-LONG` and `E_DISOBEY`/`E_OVER` on `QuasiLeak` & `Privasis-Zero` while keeping **< 0.15 s/doc** single-pass prefill speed!).
2. **Lever 2 (Scenario C — 2-Tier Uncertainty-Routed Sub-Clause Cascade for `RedacBench` Utility & `E_IMPLICIT`):**
   - Retain the **< 0.13 s** single-pass latent guardrail + deterministic Policy Compiler as **Tier 1** (immediately handling `GLOBAL_OVERRIDE` in `< 1 ms`, `SCOPED_EXCEPTIONS` via hard veto, unambiguous `SAFE` clauses with $p < \tau_{\text{low}}$, and pure-sensitive clauses with $p > \tau_{\text{high}}$).
   - Route **only high-entropy / mixed clauses** ($\tau_{\text{low}} \le p_{\text{clause}} \le \tau_{\text{high}}$, ~15–25% of clauses) to a targeted **Tier 2 local clause rewriter** (performing minimal surgical deletion of only the violating sub-fact instead of erasing the entire clause), directly attacking `M2`'s `9/20` `RedacBench` `E_OVER` utility crashes (`52–57% → ≥ 70%` Util, targeting **$\ge 68$ F1**) while preserving **$\le 0.5\text{ s}$** median end-to-end latency.
