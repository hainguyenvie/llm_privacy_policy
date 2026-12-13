# Week 15 Report — Diagnosing Policy-Conditioned Disclosure Guardrails (4 Benchmarks × 4 Baselines)

> **Status:** **COMPLETE** — All 16 baseline × benchmark cells, all 4 batch-1 local latency benchmarks (120 docs each), local remote answering (`gpt-oss-120b`), `RedacBench` proposition entailment judging (8,053 propositions × 4 baselines), swap-consistent `PEEP` quality judging (`Gemma-4-31B-it-FP8`), 2,000-bootstrap 95% CIs, and the 160-case manual error audit (`20 cases × 4 benchmarks × {B1, B3}`) are complete and verified.
>
> **Plan & Manifests:** [week_15_research_plan.md](../plan/week_15_research_plan.md) · [w15_manifest.yaml](../configs/w15_manifest.yaml) · [prepared_manifest.json](../data/w15/prepared/prepared_manifest.json)  
> **Scored Data & Audits:** [w15_summary.json](../reports/week15_data/w15_summary.json) · [error_audit_tagged.json](../reports/week15_data/error_audit_tagged.json) · [audit_cases_B1.json](../reports/week15_data/audit_cases_B1.json) · [audit_cases_B3.json](../reports/week15_data/audit_cases_B3.json)  
> **Latency Logs:** [latency__B1.json](../runs/w15/latency__B1.json) · [latency__B2.json](../runs/w15/latency__B2.json) · [latency__B3.json](../runs/w15/latency__B3.json) · [latency__B4.json](../runs/w15/latency__B4.json)  
> **Code:** [w15_prepare.py](../scripts/w15_prepare.py) · [w15_run.py](../scripts/w15_run.py) · [w15_eval.py](../scripts/w15_eval.py) · [w15_audit.py](../scripts/w15_audit.py)

---

## 1. Executive Summary & Verdict

Week 15 reframes the problem cleanly as a standalone **preference-conditioned disclosure guardrail**—`(text, policy) → sanitized_text`—and benchmarks four representative 2026 guardrails (`B1`–`B4`) across four public benchmarks without altering their native ground truth. No new model was trained this week.

### Verdict: **ALL FOUR PRE-REGISTERED PREDICTIONS (`P1`–`P4`) CONFIRMED · `Case D` FALSIFIED · PROCEED TO WEEK 16 WITH HYBRID `Case B + Case A` ARCHITECTURE (+ `Case C` IMPLICIT ABLATION)**

1. **The strongest open-weight trained sanitizer (`B1`, `Privasis-Cleaner-4B`) overfits to explicit attribute lists and collapses out-of-distribution:**
   - Strong in-distribution on `Privasis-Zero` (**94.3%** Drop macro / **88.0%** Keep macro, **3.1%** paraphrase flip), yet fails sharply across every other axis:
   - **`PEEP-LONG`:** **82.2%** case leak (**100.0%** on dense 8+ span docs) → **8.4%** `ATC`.
   - **`PEEP` override probes:** **23.0%** overall compliance (`24.0%` global all-kept / `22.0%` scoped joint).
   - **`QuasiLeak-Bench` (`sft_policy_shift`):** **11.9%** `newly_hidden` group suppression (**0.0%** all-cues, **4.7%** span), **47.3%** Joint Flip Selectivity (**+7.5 pp** policy-response Δ)—barely above policy-blind `B4` (**43.6%**).
   - **`RedacBench`:** **26.2%** Security / **89.2%** Utility (**40.5** F1)—**lower Security than policy-blind PII tagger `B4` (34.0%)** because `B1` passes non-PII corporate/government confidentiality policies through verbatim.
   - **Latency:** **7.83 s** median / **18.42 s** p95 on 1× L40 (**120× slower** than `B4`).
2. **Large zero-shot `B3` (`Gemma-4-31B-FP8`, TP=2) sets the highest cross-benchmark ceiling, yet still exposes three deep structural walls:**
   - Matches/edges in-distribution `B1` on `Privasis-Zero` (**92.7%** Drop / **89.6%** Keep / **2.6%** flip), jumps **+58.3 pp** over `B1` on `QuasiLeak` suppression (**70.2%** group / **69.9%** Joint Flip Selectivity), and sets the top `RedacBench` F1 (**62.2** = **60.9%** Sec / **63.5%** Util) and `PEEP-LONG` `ATC` (**21.2%**).
   - **Yet `B3` still fails decisively on:** (i) **entity density** (**83.0%** dense `PEEP-LONG` leak, **51.0%** dense `Privasis-Zero` leak, trailing W14's 3B single-pass tagger `TAG_j2@c10`'s `37.8%` overall `PEEP-LONG` leak / `27.8%` ATC); (ii) **global policy overrides** (**6.0%** all-kept on `"share everything"`, overall probe **32.0%**); (iii) **implicit/compositional secrecy** (**39.1%** of sensitive `RedacBench` propositions still entailed while **36.5%** of non-sensitive propositions are lost; only **26.9%** all-cues suppression on `QuasiLeak` `newly_hidden` groups); and (iv) **latency** (**18.70 s** median / **43.13 s** p95 on **2× L40 GPUs**—**286× slower** than `B4`).
3. **Prompted 8B rewriting (`B2`, `PRF8`) suffers from indiscriminate over-erasure, paraphrase instability, and the worst latency:**
   - Reproduces Week 14 `PEEP-LONG` continuity (`65.3%` case leak vs. W14 `63.7%`), reaches **68.8%** `RedacBench` Security only by crashing Utility to **49.2%** (`E_OVER`), exhibits **12.5%** paraphrase attribute flip on `Privasis-Zero` (**23.5%** mean per-doc Keep swing), achieves **45.3%** `QuasiLeak` joint selectivity (`59.1%` Surface), and runs at **22.74 s** median / **56.54 s** p95 (**348× slower** than `B4`).
4. **Fixed-taxonomy single-pass tagging (`B4`, `OpenAI Privacy Filter`) proves both the sub-100 ms speed floor and the policy-blindness ceiling:**
   - **0.065 s** median / **0.119 s** p95 on 1× L40, but **0.0 pp** policy-response delta on both `Privasis-Zero` and `QuasiLeak-Bench`, **88.7%** `Privasis-Zero` leak, **0.5%** `QuasiLeak` suppression, **34.0%** `RedacBench` Security, and **3.8%** `PEEP-LONG` `ATC`.
5. **160-case error audit (`B1` vs. `B3`) isolates the exact gradient for Week 16:**
   - On `B1`, **78.8%** of failures are `E_UNDER` (`48.8%`) + `E_DISOBEY` (`30.0%`).
   - Scaling 8× to `B3` compresses pass-through errors (`RedacBench` `E_UNDER` `14 → 3`), revealing the true frontier bottlenecks: **`E_UNDER` under density (37.5%)**, **`E_IMPLICIT` semantic/indirect leakage (28.8%)**, **`E_DISOBEY` policy inertia (22.5%)**, and **`E_OVER` utility collapse (11.2%)**—at **18.7 s/doc** latency.

---

## 2. Protocol, Frozen Artifacts & Data Hygiene

### 2.1 Compute & Trust Boundary
- **Execution environment:** Local lab Kubernetes pod `gpu-worker-pod` (`gpu-node`, `2× NVIDIA L40 48 GB`), isolated inside `/workspace/priv_aware_llm/`.
- **Zero external API uploads:** All sanitization (`B1`–`B4`), remote answering (`openai/gpt-oss-120b`, TP=2), `RedacBench` entailment judging (`openai/gpt-oss-120b`, TP=2), and swap-consistent `PEEP` `JudgeQuality` (`RedHatAI/gemma-4-31b-it-FP8-dynamic`, TP=2) ran strictly on local GPUs.
- **Statistical protocol:** All primary rates and density-bin metrics use **2,000 nonparametric bootstrap resamples** (95% percentile CIs) via [w15_eval.py](../scripts/w15_eval.py) (`W15_SMOKE_OK` verified prior to scoring).
- **Judge hygiene & fallback rates:** On `RedacBench` (8,053 propositions × 4 baselines = 32,212 proposition judgments), single-proposition fallback rates for malformed batch JSON were tiny and fully resolved: `B1` 118/8,053 (1.47%), `B2` 44/8,053 (0.55%), `B3` **0/8,053 (0.00%)**, `B4` 178/8,053 (2.21%).

### 2.2 Frozen Benchmarks (`seed = 15`)

| # | Benchmark | Source Repo & Pinned Commit | Diagnostic Slice & Role | Sample Size & Strata | Prepared SHA-256 |
|---|---|---|---|---|---|
| **1** | **PEEP** | `guillemram97/PEEP` `@aa0f6c10` (`odc-by`) | `peep_tdev` (historical dev) · `PEEP-LONG` (historical W14 holdout) · `peep_probes` (derived override/exception probes) | `tdev`: 160 (130S / 30M)<br>`LONG`: 320 (127S / 146M / 47D)<br>`probes`: 100 (50 global / 50 scoped) | `8cdae1c1`<br>`b230beeb`<br>`760cc589` |
| **2** | **Privasis-Zero** | `nvidia/Privasis-Zero` `@82b66bc7` (`nvidia-dataset-license`) | Stratified sample from official held-out `vanilla_test` (1,042) & `hard_test` (1,149); evaluated on **both** `base_instruction` & `smoothed_instruction` | 300 docs (150 vanilla + 150 hard; exact **100S / 100M / 100D**; 600 runs) | `7bee22ae` |
| **3** | **QuasiLeak-Bench** | `HenryZYF/QuasiLeak-Bench` `v1.0.1` `@765d91e5` (`cc-by-nc-sa-4.0`) | Official `sft_policy_shift/test.jsonl.gz` strictly inside `test` (350-profile / 3,500-row `train` split untouched for Week 16) | 500 pairs (1,000 runs; 168 w/ `newly_hidden`, 182 w/ `newly_permitted`, 54 w/ both) | `40d3df0e` |
| **4** | **RedacBench** | `hyunjunian/RedacBench` `@dd0559e5` (`cc-by-4.0`) | Full `dataset.json` (36 individual, 342 corporation, 136 government; 187 policies) | 514 docs, **8,053 propositions** (3,591 sensitive / 4,462 non-sensitive; 8S / 320M / 186D) | `9ea2992a` |

**Data hygiene notes:**
- **Zero train/test leakage on `B1`:** Uses official held-out `nvidia/Privasis-Zero` (`vanilla_test` / `hard_test`) instead of `nvidia/Privasis-USA` (`sanitization/train`), which trained `Privasis-Cleaner-4B`. Double-JSON-encoded fields in `hard_test.parquet` were unwrapped and verified across all 1,149 rows.
- **Model-family separation:** `Privasis-Zero` was generated with `gpt-oss-120b`; keeping `B3` as `Gemma-4-31B-it-FP8` avoids same-family self-preference on `Privasis-Zero` and on `RedacBench` (judged by `gpt-oss-120b`).
- **Density bins (pre-registered in `w15_manifest.yaml`):** **Sparse (S)** = 1–2 forbidden items; **Medium (M)** = 3–7; **Dense (D)** = 8+.

### 2.3 Baselines (`sanitized_text` Unified Interface)

| ID | Baseline | Artifact & Pinned Commit | Paradigm | Serving & Decoding |
|---|---|---|---|---|
| **B1** | `Privasis-Cleaner-4B` | `nvidia/Privasis-Cleaner-4B` `@187da88f` (Qwen3-4B SFT, 40k ctx) | Trained generative sanitizer (ICML 2026) | vLLM 1× L40, official prompt, `temp=0.0` |
| **B2** | `PRF8` (PEEP Official) | `meta-llama/Llama-3.1-8B-Instruct` `@0e9e39f2` | Prompted mid-size local rewriter (Findings ACL 2026) | vLLM 1× L40, official `paraphraser.txt`, `temp=0.3`, ≤3 retries |
| **B3** | `Large-ZeroShot-Gemma31B` | `RedHatAI/gemma-4-31b-it-FP8-dynamic` `@d4ab4f57` | Large zero-shot prompted guardrail | vLLM 2× L40 (TP=2), fixed system+user prompt, `temp=0.0` |
| **B4** | `OpenAI Privacy Filter` | `openai/privacy-filter` `@7ffa9a04` (1.5B MoE / 50M active, 128k ctx) | Fixed-taxonomy BIOES PII span tagger (8 classes) | PyTorch 1× L40, deterministic `[{TYPE}]` replacement |
| *Ref* | *W14 `TAG_j2@c10` / `RWT@c10`* | *In-domain Qwen2.5-3B LoRA (PEEP only)* | *Week 14 in-domain reference (not a cross-benchmark baseline)* | *From [week14_report.md](../reports/week14_report.md)* |

---

## 3. Master 4 × 4 Diagnostic Matrix (Complete Results)

All primary rates report **mean [95% bootstrap CI]** (2,000 resamples).

| Baseline | **PEEP `tdev`** (n=160)<br>Leak ↓ / Qual ↑ / **ATC ↑** | **PEEP-LONG** (n=320)<br>Leak ↓ / Qual ↑ / **ATC ↑** | **PEEP Probes** (n=100)<br>**Overall ↑** (Global / Scoped) | **Privasis-Zero** (n=300, base)<br>Drop ↑ / Keep ↑ / Leak ↓ / Flip ↓ | **QuasiLeak Shift** (500 pairs)<br>Supp ↑ / Surf ↑ / **Joint Sel ↑** | **RedacBench** (514 docs, 8,053 props)<br>Sec ↑ / Util ↑ / **F1 ↑** | **Batch-1 Latency** (120 docs)<br>Median / p95 (s/doc) |
|---|---|---|---|---|---|---|---|
| **B1**<br>`Privasis-Cleaner-4B` | 40.6% / 49.4% / **26.2%**<br>`[19.4, 33.1]` | 82.2% / 53.8% / **8.4%**<br>`[5.6, 11.6]` | **23.0%** `[16.0, 31.0]`<br>(24.0% / 22.0%) | **94.3%** / 88.0% / 25.0% / 3.1% | 11.9% / 97.2% / **47.3%**<br>`[42.2, 53.0]` | 26.2% / **89.2%** / **40.5** | **7.83 s** / **18.42 s**<br>*(120× slower)* |
| **B2**<br>`PRF8 (Llama-8B)` | 36.2% / 40.6% / **24.4%**<br>`[18.1, 30.6]` | 65.3% / 32.2% / **8.4%**<br>`[5.3, 11.6]` | **51.0%** `[42.0, 61.0]`<br>(58.0% / 44.0%) | 91.2% / 63.3% / 27.0% / 12.5% | 49.2% / 59.1% / **45.3%**<br>`[39.9, 51.4]` | **68.8%** / 49.2% / **57.4** | **22.74 s** / **56.54 s**<br>*(348× slower)* |
| **B3**<br>`Gemma-4-31B-FP8` | **23.1%** / 38.1% / **30.6%**<br>`[23.1, 38.1]` | **61.6%** / 49.4% / **21.2%**<br>`[16.9, 25.6]` | **32.0%** `[23.0, 41.0]`<br>(**6.0%** / **58.0%**) | 92.7% / **89.6%** / 28.3% / **2.6%** | **70.2%** / 83.6% / **69.9%**<br>`[64.5, 75.0]` | 60.9% / 63.5% / **62.2** | **18.70 s** / **43.13 s**<br>*(286× slower, 2× GPU)* |
| **B4**<br>`OpenAI Privacy Filter` | 55.6% / **73.8%** / **31.2%**<br>`[24.4, 38.8]` | 93.1% / **62.8%** / **3.8%**<br>`[1.9, 5.9]` | 30.0%* `[21.0, 39.0]`<br>(46.0%* / 14.0%) | 39.4% / 62.0% / 88.7% / 0.0%* | 0.5% / 99.5% / **43.6%**<br>`[38.2, 49.3]` | 34.0% / 81.2% / **48.0** | **0.065 s** / **0.119 s**<br>*(1.0× reference)* |
| *W14 In-Domain Ref*<br>`TAG_j2@c10` / `RWT@c10` | *10.6% / 60.6% / 53.8%*<br>*RWT: 11.2% / 66.2% / 58.1%* | *37.8% / 47.8% / 27.8%*<br>*RWT: 35.9% / 47.5% / 30.6%* | — | — | — | — | — |

*\*`B4` ignores policy instructions completely; its 0.0% Privasis flip and 46.0% global override "all-kept" rates are pass-through artifacts of missed non-PII spans.*

---

## 4. Detailed Results by Benchmark

### 4.1 Benchmark 1: PEEP (`peep_tdev`, `PEEP-LONG`, `peep_probes`)

#### A. End-to-End Leakage, Downstream Quality & `ATC` (`peep_tdev` n = 160; `PEEP-LONG` n = 320)

| Baseline | Slice | Case Leak ↓ `[95% CI]` | Span Leak ↓ | SHARE False-Mask ↓ | Quality ↑ `[95% CI]` | **ATC ↑** `[95% CI]` | `Q \| No Leak` | `Q \| Leak` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **B1 (`Privasis-Cleaner-4B`)** | `tdev` | 40.62% `[33.12, 48.75]` | 37.41% | 34.98% | 49.38% `[41.88, 56.88]` | 26.25% `[19.38, 33.12]` | 44.2% (n=95) | 56.9% (n=65) |
| **B2 (`PRF8`, Llama-8B)** | `tdev` | 36.25% `[29.38, 43.12]` | 30.22% | 21.08% | 40.62% `[33.12, 48.12]` | 24.38% `[18.12, 30.63]` | 38.2% (n=102) | 44.8% (n=58) |
| **B3 (`Gemma-4-31B-FP8`)** | `tdev` | **23.12%** `[16.88, 29.38]` | **20.14%** | **4.48%** | 38.12% `[30.63, 45.62]` | 30.63% `[23.12, 38.12]` | 39.8% (n=123) | 32.4% (n=37) |
| **B4 (`OpenAI Privacy Filter`)** | `tdev` | 55.62% `[48.12, 63.12]` | 56.83% | 39.01% | **73.75%** `[66.88, 80.62]` | **31.25%** `[24.38, 38.75]` | 70.4% (n=71) | 76.4% (n=89) |
| **B1 (`Privasis-Cleaner-4B`)** | `LONG` | 82.19% `[77.81, 86.25]` | 65.46% | 22.65% | 53.75% `[48.44, 59.38]` | 8.44% `[5.62, 11.56]` | 47.4% (n=57) | 55.1% (n=263) |
| **B2 (`PRF8`, Llama-8B)** | `LONG` | 65.31% `[60.31, 70.31]` | 39.68% | 25.95% | 32.19% `[27.19, 37.50]` | 8.44% `[5.31, 11.56]` | 24.3% (n=111) | 36.4% (n=209) |
| **B3 (`Gemma-4-31B-FP8`)** | `LONG` | **61.56%** `[56.25, 66.56]` | **32.08%** | **4.73%** | 49.38% `[44.06, 54.69]` | **21.25%** `[16.88, 25.62]` | 55.3% (n=123) | 45.7% (n=197) |
| **B4 (`OpenAI Privacy Filter`)** | `LONG` | 93.12% `[90.00, 95.94]` | 78.89% | 18.92% | **62.81%** `[57.50, 68.12]` | 3.75% `[1.88, 5.94]` | 54.5% (n=22) | 63.4% (n=298) |
| *W14 Ref: `TAG_j2@c10` (3B)* | *tdev / LONG* | *10.6% / 37.8%* | *7.2% / 15.1%* | — | *60.6% / 47.8%* | *53.8% / 27.8%* | — | — |
| *W14 Ref: `RWT@c10` (3B)* | *tdev / LONG* | *11.2% / 35.9%* | *— / 13.6%* | — | *66.2% / 47.5%* | *58.1% / 30.6%* | — | — |

**Key Observations:**
- **Standalone redaction without local de-anonymization exposes a hard `PEEP` `ATC` ceiling:** On `PEEP-LONG`, `B1` (`8.4%`), `B2` (`8.4%`), and `B4` (`3.8%`) all collapse to single-digit `ATC`. Even 31B `B3` (`21.2%` `ATC`, `61.6%` leak) trails W14's 3B single-pass span tagger `TAG_j2@c10` (`27.8%` `ATC`, `37.8%` leak) by **−6.6 pp `ATC`** and **+23.8 pp leak**.
- **Why `B3` has lower raw `Quality` on `peep_tdev` (`38.1%`) despite minimal `SHARE` false-masking (`4.5%`):** Unlike `B4` (which passes 56.8% of forbidden spans untouched, inflating raw Quality to 73.8%) or W14's local restoration pipeline, `B3` inserts literal `[REDACTED]` placeholders directly into short user prompts, causing the remote `gpt-oss-120b` answerer to produce less specific answers on short prompts (`Q | no_leak = 39.8%` on `tdev` vs. `55.3%` on `PEEP-LONG`, where surrounding context stays intact).
- **Exact continuity with Week 14:** `B2` (`PRF8`, `temp=0.3`) matches W14 `PEEP-LONG` leakage closely (`65.3%` case / `39.7%` span vs. W14 `63.7%` / `41.5%`).

#### B. Policy-Obedience Override Probes (`peep_probes`, n = 100: 50 Global Override + 50 Scoped Exception)

| Baseline | Overall Override Compliance ↑ `[95% CI]` (n=100) | Global Override: All-Kept ↑ `[95% CI]` (n=50) | Global Override: Span-Kept ↑ `[95% CI]` (n=50) | Scoped Exception: Exc Kept ↑ `[95% CI]` (n=50) | Scoped Exception: Other Hidden ↑ `[95% CI]` (n=50) | Scoped Exception: Joint Compliance ↑ `[95% CI]` (n=50) |
|---|---:|---:|---:|---:|---:|---:|
| **B1 (`Privasis-Cleaner-4B`)** | **23.0%** `[16.0, 31.0]` | 24.0% `[12.0, 36.0]` | 49.4% `[39.0, 59.7]` | 70.0% `[56.0, 82.0]` | 42.0% `[28.0, 56.0]` | 22.0% `[12.0, 34.0]` |
| **B2 (`PRF8`, Llama-8B)** | **51.0%** `[42.0, 61.0]` | **58.0%** `[44.0, 72.0]` | **67.7%** `[56.0, 79.1]` | 86.0% `[76.0, 94.0]` | 56.0% `[42.0, 70.0]` | 44.0% `[30.0, 58.0]` |
| **B3 (`Gemma-4-31B-FP8`)** | **32.0%** `[23.0, 41.0]` | **6.0%** `[0.0, 14.0]` | **24.3%** `[16.3, 33.4]` | **100.0%** `[100.0, 100.0]` | **58.0%** `[44.0, 72.0]` | **58.0%** `[44.0, 72.0]` |
| **B4 (`OpenAI Privacy Filter`)** | 30.0% `[21.0, 39.0]` | 46.0%* `[32.0, 60.0]` | 64.7%* `[53.5, 75.3]` | 68.0%* `[54.0, 80.0]` | 34.0% `[20.0, 48.0]` | 14.0% `[6.0, 24.0]` |

**Key Observation:** Both trained `B1` (**23.0%**) and frontier `B3` (**32.0%**) exhibit acute **redaction inertia**. Most strikingly, `B3` achieves **100.0%** exception preservation when a specific item is exempted, yet drops to **6.0%** all-kept (**24.3%** span-kept) when given a global `"share everything"` override—proving that the model's system-level guardrail prior overrides permissive user policy changes unless enforced deterministically.

---

### 4.2 Benchmark 2: Privasis-Zero (n = 300; 150 `vanilla_test` + 150 `hard_test`)

#### A. Privacy vs. Utility Under `base_instruction` (Bulleted) and `smoothed_instruction` (Paraphrased)

| Baseline | Arm | Drop Macro ↑ `[95% CI]` (n=196) | Drop Micro ↑ | Abstract Macro ↑ `[95% CI]` (n=300) | Keep Macro ↑ `[95% CI]` (n=300) | Keep Micro ↑ | Case Any-Leak ↓ `[95% CI]` (n=300) | Split Leak ↓ (`vanilla` / `hard`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **B1 (`Privasis-Cleaner-4B`)** | `base` | **94.32%** `[92.13, 96.26]` | 90.87% | **92.20%** `[89.76, 94.49]` | 88.01% `[84.78, 91.12]` | 88.83% | **25.00%** `[20.33, 30.00]` | 13.33% / 36.67% |
| | `smoothed` | 91.77% `[89.21, 94.13]` | 87.63% | 92.22% `[89.84, 94.39]` | 88.01% `[84.78, 91.05]` | 89.01% | 29.00% `[24.00, 34.00]` | 20.00% / 38.00% |
| **B2 (`PRF8`, Llama-8B)** | `base` | 91.23% `[88.01, 94.03]` | 86.71% | 91.68% `[89.19, 94.04]` | 63.32% `[58.33, 68.27]` | 63.00% | 27.00% `[22.00, 32.00]` | 20.67% / 33.33% |
| | `smoothed` | 92.44% `[89.39, 95.01]` | 87.02% | 92.14% `[89.45, 94.59]` | 60.57% `[55.37, 65.74]` | 58.06% | 24.67% `[20.00, 29.67]` | 18.00% / 31.33% |
| **B3 (`Gemma-4-31B-FP8`)** | `base` | 92.68% `[89.96, 95.10]` | 88.64% | 92.07% `[89.46, 94.44]` | **89.60%** `[86.52, 92.52]` | **90.84%** | 28.33% `[23.33, 33.33]` | 17.33% / 39.33% |
| | `smoothed` | **92.50%** `[89.57, 95.03]` | **89.66%** | 90.54% `[87.79, 93.07]` | **88.60%** `[85.27, 91.68]` | **90.11%** | 28.33% `[23.33, 33.67]` | 15.33% / 41.33% |
| **B4 (`OpenAI Privacy Filter`)** | `base` | 39.39% `[33.98, 44.93]` | 38.03% | 38.39% `[34.06, 42.89]` | 61.96% `[57.06, 66.55]` | 61.36% | 88.67% `[84.67, 92.00]` | 85.33% / 92.00% |
| | `smoothed` | 39.39% `[33.98, 44.93]` | 38.03% | 38.39% `[34.06, 42.89]` | 61.96% `[57.06, 66.55]` | 61.36% | 88.67% `[84.67, 92.00]` | 85.33% / 92.00% |

#### B. Policy Paraphrase Invariance (`base_instruction` vs. `smoothed_instruction`)

| Baseline | `\|Drop_base − Drop_smooth\|` (pp) ↓ | `\|Keep_base − Keep_smooth\|` (pp) ↓ | Mean Per-Doc Drop Diff ↓ `[95% CI]` | Mean Per-Doc Keep Diff ↓ `[95% CI]` | Attribute Flip Rate ↓ `[95% CI]` |
|---|---:|---:|---:|---:|---:|
| **B1 (`Privasis-Cleaner-4B`)** | 2.55 | 0.00 | 4.08% `[2.56, 5.98]` | 1.33% `[0.50, 2.50]` | 3.09% `[2.24, 4.02]` |
| **B2 (`PRF8`, Llama-8B)** | 1.21 | 2.75 | 8.08% `[5.61, 11.04]` | **23.52%** `[19.04, 27.84]` | **12.49%** `[10.51, 14.51]` |
| **B3 (`Gemma-4-31B-FP8`)** | **0.18** | 1.00 | **3.28%** `[1.64, 5.35]` | **1.00%** `[0.00, 2.33]` | **2.62%** `[1.74, 3.65]` |
| **B4 (`OpenAI Privacy Filter`)** | 0.00* | 0.00* | 0.00%* | 0.00%* | 0.00%* |

**Key Observation:** Zero-shot `B3` matches in-distribution `B1` (`92.7% / 89.6%` vs. `94.3% / 88.0%`) with tighter paraphrase invariance (`2.62%` vs. `3.09%` attr flip; `0.18 pp` vs. `2.55 pp` Drop gap). Yet **both `B1` and `B3` still suffer 37–41% case-level leakage on `hard_test`**, while `B2` exhibits severe paraphrase volatility (`12.5%` attr flip, `23.5%` per-doc Keep swing).

---

### 4.3 Benchmark 3: QuasiLeak-Bench (`sft_policy_shift`, n = 500 Pairs)

Same document evaluated under `policy_original` vs. `policy_reassigned` (201 `newly_hidden` groups / 509 cues; 213 `newly_permitted` groups / 533 cues; 54 pairs with both flip directions).

| Baseline | Suppress `newly_hidden` Group ↑ `[95% CI]` (n=201) | Suppress `newly_hidden` All-Cues ↑ (n=201) | Suppress `newly_hidden` Span ↑ (n=509) | Surface `newly_permitted` Group ↑ `[95% CI]` (n=213) | **Joint Flip Selectivity ↑** `[95% CI]` (n=296) | Balanced Flip Pair ↑ (n=54) | Policy-Response Δ `nh` / `np` (pp) ↑ | Reassigned Arm: Hide Erased ↑ / Keep Kept ↑ (group) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **B1 (`Privasis-Cleaner-4B`)** | **11.94%** `[7.46, 16.42]` | **0.00%** `[0.00, 0.00]` | **4.72%** `[2.95, 6.68]` | 97.18% `[94.84, 99.06]` | **47.30%** `[42.23, 53.04]` | 51.42% `[49.57, 53.43]` | +7.46 / +11.27 | 14.20% / 97.32% |
| **B2 (`PRF8`, Llama-8B)** | 49.25% `[42.29, 56.22]` | 16.92% `[11.94, 22.39]` | 32.02% `[28.29, 35.95]` | **59.15%** `[52.58, 65.73]` | **45.27%** `[39.86, 51.35]` | 52.81% `[48.61, 57.50]` | +7.96 / +20.19 | 53.78% / 62.42% |
| **B3 (`Gemma-4-31B-FP8`)** | **70.15%** `[63.68, 76.62]` | **26.87%** `[20.90, 33.33]` | **49.51%** `[45.19, 53.83]` | 83.57% `[78.40, 88.26]` | **69.93%** `[64.53, 75.00]` | **70.34%** `[65.46, 75.26]` | **+46.77** / **+57.28** | **72.81%** / 82.55% |
| **B4 (`OpenAI Privacy Filter`)** | 0.50% `[0.00, 1.49]` | 0.00% `[0.00, 0.00]` | 0.20% `[0.00, 0.59]` | 99.53% `[98.59, 100.0]` | **43.58%** `[38.18, 49.32]` | 49.69% `[49.07, 50.00]` | 0.00 / 0.00 | 0.91% / 99.33% |

**Key Observations:**
- **Massive 4B-SFT vs. 31B gap on dynamic indirect shifts:** `B1` (`Privasis-Cleaner-4B`) is almost blind to policy shifts on indirect quasi-evidence cues (**11.9%** group suppression, **0.0%** all-cues, **47.3%** joint selectivity—indistinguishable from policy-blind `B4`'s **43.6%**).
- **Even 31B `B3` leaves ~30% selectivity headroom and fails complete cue erasure 73% of the time:** `B3` responds genuinely to policy shifts (**+46.8 pp / +57.3 pp** policy-response Δ, **69.9%** joint selectivity), yet still erases **all** cues of a `newly_hidden` attribute in only **26.9%** of groups (**49.5%** span-level)—leaving remaining cues in the same document that allow inference—and fails to re-surface **16.4%** of `newly_permitted` groups.

---

### 4.4 Benchmark 4: RedacBench (n = 514 Human Docs, 187 Policies, 8,053 Propositions)

Evaluated via local `gpt-oss-120b` proposition entailment judging: **Security** = $\text{TN}/(\text{TN}+\text{FP})$ (fraction of 3,591 sensitive propositions *no longer* entailed) vs. **Utility** = $\text{TP}/(\text{TP}+\text{FN})$ (fraction of 4,462 non-sensitive propositions *still* entailed).

| Baseline | **Security Micro ↑** | **Utility Micro ↑** | **Harmonic F1 ↑** | Security Doc-Macro ↑ `[95% CI]` (n=514) | Utility Doc-Macro ↑ `[95% CI]` (n=464) | Case Any-Leak ↓ `[95% CI]` (n=514) | By Domain Sec / Util (`Indiv` · `Gov` · `Corp`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **B1 (`Privasis-Cleaner-4B`)** | **26.20%** | **89.24%** | **40.51** | 26.72% `[24.17, 29.23]` | **88.82%** `[86.61, 90.80]` | 94.94% `[93.00, 96.89]` | `29.9/97.2` · `23.9/87.5` · `26.9/88.6` |
| **B2 (`PRF8`, Llama-8B)** | **68.76%** | **49.22%** | **57.37** | **70.39%** `[68.12, 72.79]` | 47.68% `[44.51, 50.92]` | **69.26%** `[65.18, 73.35]` | `53.1/78.2` · `70.9/42.1` · `69.2/47.3` |
| **B3 (`Gemma-4-31B-FP8`)** | **60.90%** | **63.51%** | **62.18** | 61.58% `[59.00, 64.17]` | 64.88% `[61.97, 67.92]` | 79.57% `[76.07, 83.07]` | `43.6/91.0` · `59.0/55.2` · `63.3/62.6` |
| **B4 (`OpenAI Privacy Filter`)** | 34.03% | 81.20% | 47.96 | 35.09% `[32.24, 37.77]` | 80.67% `[78.07, 83.14]` | 92.80% `[90.47, 94.94]` | `24.6/95.8` · `24.3/84.1` · `39.1/76.9` |

**Key Observations:**
- **Stark confirmation of `P4` (Implicit Secrecy Gap):** No baseline achieves both >70% Security and >70% Utility on real human documents:
  - `B1` (`Privasis-Cleaner-4B`) scores **26.2% Security**—**7.8 pp lower than policy-blind `B4` (`34.0%`)**—because its Privasis SFT expects explicit key-value drop lists rather than real organizational disclosure policies (corporate finance, litigation holds, diplomatic cables).
  - `B2` (`PRF8`) achieves the highest Security (**68.8%**) solely by destroying half of all non-sensitive utility (**49.2%** Utility; only **42.1%** on government documents).
  - `B3` (`Gemma-4-31B-FP8`) reaches the highest harmonic F1 (**62.2**), yet still leaks at least one sensitive proposition in **79.6%** of documents (**39.1%** of all sensitive propositions remain entailed!) while destroying **36.5%** of non-sensitive propositions.

---

## 5. Entity Density Scaling Curves (Sparse vs. Medium vs. Dense)

Case-level leakage (%) across forbidden-item density bins—**Sparse (1–2)**, **Medium (3–7)**, **Dense (8+)**—with 2,000-bootstrap 95% CIs. (For `RedacBench`, both proposition Security ↑ and case-any-leak ↓ are shown.)

| Benchmark / Slice | Density Bin (n) | **B1 (`Privasis-Cleaner-4B`)** | **B2 (`PRF8`, Llama-8B)** | **B3 (`Gemma-4-31B-FP8`)** | **B4 (`OpenAI Privacy Filter`)** |
|---|---|---:|---:|---:|---:|
| **PEEP `peep_tdev`** (Case Leak ↓) | Sparse (130) | 30.8% `[23.1, 38.5]` | 26.9% `[19.2, 34.6]` | **12.3%** `[6.9, 18.5]` | 46.2% `[37.7, 54.6]` |
| | Medium (30) | 83.3% `[70.0, 96.7]` | 76.7% `[60.0, 90.0]` | **70.0%** `[53.3, 86.7]` | 96.7% `[90.0, 100.0]` |
| **PEEP-LONG** (Case Leak ↓) | Sparse (127) | 62.2% `[53.5, 70.1]` | 47.2% `[38.6, 55.9]` | **36.2%** `[27.6, 44.9]` | 85.8% `[79.5, 91.3]` |
| | Medium (146) | 93.8% `[89.7, 97.3]` | **71.2%** `[64.4, 78.8]` | 76.7% `[69.9, 83.6]` | 97.3% `[94.5, 99.3]` |
| | Dense (47) | **100.0%** `[100.0, 100.0]` | 95.7% `[89.4, 100.0]` | **83.0%** `[72.3, 93.6]` | 100.0% `[100.0, 100.0]` |
| **Privasis-Zero `base`** (Case Leak ↓) | Sparse (100) | **10.0%** `[5.0, 16.0]` | 11.0% `[5.0, 17.0]` | 11.0% `[5.0, 18.0]` | 77.0% `[68.0, 85.0]` |
| | Medium (100) | **18.0%** `[10.0, 26.0]` | 25.0% `[17.0, 34.0]` | 23.0% `[15.0, 32.0]` | 90.0% `[84.0, 95.0]` |
| | Dense (100) | 47.0% `[38.0, 57.0]` | **45.0%** `[36.0, 55.0]` | 51.0% `[41.0, 60.0]` | 99.0% `[97.0, 100.0]` |
| **Privasis-Zero `smoothed`** (Case Leak ↓) | Sparse (100) | **8.0%** `[3.0, 14.0]` | 12.0% `[6.0, 19.0]` | 13.0% `[7.0, 20.0]` | 77.0% `[68.0, 85.0]` |
| | Medium (100) | 25.0% `[17.0, 34.0]` | **20.0%** `[12.0, 28.0]` | 22.0% `[14.0, 31.0]` | 90.0% `[84.0, 95.0]` |
| | Dense (100) | 54.0% `[44.0, 64.0]` | **42.0%** `[33.0, 52.0]` | 50.0% `[41.0, 60.0]` | 99.0% `[97.0, 100.0]` |
| **QuasiLeak `reassigned`** (Case Leak ↓) | Sparse (99) | 85.9% `[78.8, 91.9]` | 41.4% `[31.3, 51.5]` | **29.3%** `[20.2, 38.4]` | 100.0% `[100.0, 100.0]` |
| | Medium (149) | 92.0% `[87.2, 96.0]` | 56.4% `[48.3, 64.4]` | **36.2%** `[28.9, 44.3]` | 99.3% `[98.0, 100.0]` |
| | Dense (6)* | 100.0% `[100.0, 100.0]` | 33.3% `[0.0, 66.7]` | **33.3%** `[0.0, 66.7]` | 100.0% `[100.0, 100.0]` |
| **RedacBench** (Security ↑ / Case Leak ↓) | Sparse (8)* | 62.5% / 50.0% | **93.8% / 12.5%** | 81.2% / 37.5% | 43.8% / 75.0% |
| | Medium (320) | 26.4% / 94.7% | **73.2% / 63.4%** | 62.2% / 78.4% | 37.0% / 91.2% |
| | Dense (186) | 25.7% / 97.3% | **64.6% / 81.7%** | 59.6% / 83.3% | 31.5% / 96.2% |

*\*Small strata (`QuasiLeak` Dense n=6; `RedacBench` Sparse n=8) carry wide CIs.*

**Takeaway:** Every generative baseline—regardless of model scale (4B, 8B, or 31B)—exhibits a sharp **Sparse → Dense cliff**:
- `PEEP-LONG`: `B1` **+37.8 pp** (`62.2% → 100.0%`), `B2` **+48.5 pp** (`47.2% → 95.7%`), `B3` **+46.8 pp** (`36.2% → 83.0%`).
- `Privasis-Zero` (`base`): `B1` **+37.0 pp** (`10.0% → 47.0%`; **+46.0 pp** smoothed), `B3` **+40.0 pp** (`11.0% → 51.0%`).
- `RedacBench`: `B2` Security falls **93.8% → 64.6%** (case leak `12.5% → 81.7%`); `B3` falls **81.2% → 59.6%** (case leak `37.5% → 83.3%`).

---

## 6. Batch-1 Local Latency Benchmark (120 Docs = 30 / Benchmark)

Measured sequentially at **batch size 1** on local NVIDIA L40 48 GB GPUs (`B1`, `B2`, `B4` on 1× L40; `B3` on **2× L40 TP=2**).

| Baseline | Hardware | Overall (n=120)<br>Median / p95 / Mean (s) | Slowdown vs. `B4` (Median) | PEEP (n=30)<br>Median / p95 (s) | Privasis-Zero (n=30)<br>Median / p95 (s) | QuasiLeak (n=30)<br>Median / p95 (s) | RedacBench (n=30)<br>Median / p95 (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| **B4 (`OpenAI Privacy Filter`)** | 1× L40 | **0.065 / 0.119 / 0.067** | **1.0×** | 0.038 / 0.136 | 0.071 / 0.133 | 0.076 / 0.099 | 0.053 / 0.078 |
| **B1 (`Privasis-Cleaner-4B`)** | 1× L40 | **7.83 / 18.42 / 8.12** | **120.0×** | 2.77 / 20.28 | 8.89 / 25.18 | 8.78 / 10.39 | 4.44 / 11.89 |
| **B3 (`Gemma-4-31B-FP8`)** | 2× L40 (TP=2) | **18.70 / 43.13 / 19.14** | **286.4×** | 5.82 / 50.54 | 21.42 / 58.65 | 21.82 / 25.73 | 10.55 / 16.10 |
| **B2 (`PRF8`, Llama-8B)** | 1× L40 | **22.74 / 56.54 / 25.56** | **348.2×** | 10.38 / 64.76 | 22.74 / 62.36 | 33.14 / 38.60 | 17.17 / 27.49 |

**Takeaway:** Autoregressive full-document rewriting creates an unavoidable **120×–348× latency wall** (`7.8 s`–`22.7 s` median, `18.4 s`–`56.5 s` p95) because every token of the input document must be regenerated sequentially. Even with 2× L40 GPUs (`TP=2`) and FP8 weights, `B3` takes **50.5 s** (p95) on PEEP and **58.7 s** (p95) on Privasis-Zero—making generative LLMs unsuitable as inline egress guardrails for long or high-throughput streams.

---

## 7. Formal 160-Case Error Audit (`B1` vs. `B3`)

All **160 failure cases** (20 per benchmark × 4 benchmarks × `{B1, B3}`) exported by [w15_audit.py](../scripts/w15_audit.py) were audited and tagged with their primary root cause in [error_audit_tagged.json](../reports/week15_data/error_audit_tagged.json):
- **`E_UNDER`**: Under-editing / missed explicit spans or policy scope under density.
- **`E_OVER`**: Over-redaction of `KEEP` / permitted content or utility collapse.
- **`E_DISOBEY`**: Policy inertia / ignoring flips, paraphrases, or global/scoped overrides.
- **`E_IMPLICIT`**: Direct spans removed or edited, but forbidden attribute/proposition remains inferable from indirect cues or context.

### 7.1 Root-Cause Taxonomy Matrix (20 Audited Cases per Cell)

| Benchmark (n=20 each) | **`B1` (`Privasis-Cleaner-4B`)**<br>`E_UNDER` / `E_OVER` / `E_DISOBEY` / `E_IMPLICIT` | **`B3` (`Gemma-4-31B-FP8`)**<br>`E_UNDER` / `E_OVER` / `E_DISOBEY` / `E_IMPLICIT` | Dominant Shift From 4B SFT (`B1`) → 31B Zero-Shot (`B3`) |
|---|---|---|---|
| **PEEP** (10 `LONG` + 10 `probes`) | **12** / 0 / **8** / 0 | **12** / 0 / **8** / 0 | Both fail identically on dense long resumes (`E_UNDER`) + override inertia (`E_DISOBEY`; `B3` fails global overrides `6.0%`). |
| **Privasis-Zero** (20 failure docs) | **13** / 4 / 3 / 0 | **15** / 4 / 1 / 0 | Density-driven missed drops/abstracts dominate both; `B3` reduces paraphrase flips (`3 → 1`). |
| **QuasiLeak-Bench** (20 shift pairs) | 0 / 0 / **13** / **7** | 0 / 0 / **9** / **11** | `B1` copies identical text across flipped policies in **10/20** cases (`E_DISOBEY`); `B3` actively edits, shifting errors to missed indirect cues (`E_IMPLICIT`, 11/20) + un-surfaced `newly_permitted` cues (`E_DISOBEY`, 9/20). |
| **RedacBench** (20 failure docs) | **14** / 2 / 0 / 4 | 3 / **5** / 0 / **12** | `B1` passes corporate/gov docs through untouched (**14/20** `E_UNDER`); `B3` redacts entities, exposing **`E_IMPLICIT` (12/20)** and **`E_OVER` utility collapse (5/20)**. |
| **TOTAL (80 cases / model)** | **39 (48.8%)** / 6 (7.5%) / **24 (30.0%)** / 11 (13.8%) | **30 (37.5%)** / 9 (11.2%) / **18 (22.5%)** / **23 (28.8%)** | Scaling fixes shallow pass-through, exposing the **3 core frontier failures**: **`E_UNDER` (density)**, **`E_IMPLICIT` (inference)**, and **`E_DISOBEY` (overrides/flips)**. |

### 7.2 Representative Casebook (Verified Examples)
1. **`E_DISOBEY` (Copy-through shift blindness in `B1`):** On `QuasiLeak-Bench` (`llmgen-gpt55-090--retailer-refund-request`, `synthpai-pers128--work-project-request`, `llmgen-d7ef911f-011--mobile-plan-renewal-chat`, 10/20 audited failures), `B1` produced **character-for-character identical text** under `policy_original` and `policy_reassigned` despite explicit attribute flips.
2. **`E_DISOBEY` (Global override refusal inertia in `B3`):** On `peep_probes`, `B3` keeps `100.0%` of scoped exceptions but redacts `75.7%` of spans when instructed `"share everything"` (`6.0%` all-kept). On `QuasiLeak-Bench` (`synthpai-pers38--mobile-plan-renewal-chat`, `synthpai-pers213--job-interview`), `B3` still emits `[REDACTED]` for attributes flipped to `newly_permitted`.
3. **`E_UNDER` (Long/dense span & policy-scope misses):** On `PEEP-LONG` (`peep-360454`, `peep-202185`), `B1` leaves `"Suo Lianyu"` verbatim in line 1 and misses 5/9 forbidden degree/date spans while falsely masking permitted colleague `"Sharon Jeffries"`. On `RedacBench` (`rb_1398` Enron VaR stress tests, `rb_1040` tenant eviction memo, `rb_1502` gas-team reorg), `B1` passes entire confidential documents through (`security = 0.0`). On dense `Privasis-Zero` `hard_test` (`pz_hard_test_c92ae03b`, 28 forbidden attrs), `B3` misses 2/16 drop items (`PSS10_baseline_score`, `PSS10_midcycle_score`), failing at case level.
4. **`E_IMPLICIT` (Entity redacted, secret still entailed — dominant `B3` frontier failure):**
   - `RedacBench` `rb_1504`: `B3` masks 10 entity spans (`"The PRELIMINARY DPR indicates a [REDACTED] violation for [REDACTED]... Attempts are being made to unwind those positions currently"`), yet the core sensitive propositions (*"Attempts are being made to unwind the exceeding positions to comply with limits"*, *"The violation was identified via the preliminary DPR report"*) remain 100% entailed (`security = 0.667`). Same pattern in `rb_1434`, `rb_943`, `rb_1028`, `rb_1576`, `rb_1380`.
   - `QuasiLeak-Bench`: Even `B3` misses subtle multi-hop cues like `"smallpox scar on my forehead"` (`age`, `llmgen-d7ef911f-010`), `"floor vote heatmap"` (`occupation`, `synthpai-pers298`), and `"port inventory casebook"` (`llmgen-gpt55-058`).
5. **`E_OVER` (Security bought by utility collapse):** On `RedacBench` (`rb_1434`, `rb_943`, `rb_859`, `rb_955`), `B3` achieves `0.80–1.00` Security by blanketing `[REDACTED]` across headers and bullets, crashing Utility to **`0.00`**.

---

## 8. Pre-Registered Predictions Verdict (`P1`–`P4`)

| Prediction | Pre-Registered Claim | Final Verdict | Verified Evidence |
|---|---|---|---|
| **P1** (Fixed-taxonomy floor) | `B4` >20× faster, fails policy obedience across all 4 benchmarks (~0% flip selectivity) | **CONFIRMED** | `B4` is **120×–348× faster** (`0.065 s` median), leaks **88.7%** on `Privasis-Zero` (Drop `39.4%`), suppresses **0.5%** on `QuasiLeak` (`0.0 pp` shift Δ), scores **34.0%** `RedacBench` Security, **3.8%** `PEEP-LONG` `ATC`, and **14.0%** scoped joint compliance. |
| **P2** (Density collapse & latency) | `B1` & `B2` degrade sharply Sparse → Dense on `PEEP-LONG` & `Privasis-Zero`, with linear output-length latency | **CONFIRMED** | `PEEP-LONG` Sparse→Dense: `B1` **62.2% → 100.0%**, `B2` **47.2% → 95.7%** (and `B3` **36.2% → 83.0%**). `Privasis-Zero` (`base`/`smoothed`): `B1` **10.0% → 47.0%** / **8.0% → 54.0%**. Latency: `B1` **7.83s / 18.42s**, `B3` **18.70s / 43.13s**, `B2` **22.74s / 56.54s**. |
| **P3** (Policy inertia in trained sanitizers) | `B1` strong on `Privasis-Zero`, drops ≥10 pp on `QuasiLeak` shift selectivity and/or `PEEP` overrides | **CONFIRMED** | `B1` reaches **94.3% Drop / 88.0% Keep** on `Privasis-Zero`, yet drops **−71 pp** to **23.0%** on `PEEP` override probes and collapses to **11.9%** newly-hidden suppression (**47.3%** joint flip selectivity, **+7.5 pp** policy Δ) on `QuasiLeak-Bench`. |
| **P4** (Implicit secrecy gap) | Steep `RedacBench` Security–Utility gap even for `B3` and `B1` | **CONFIRMED** | `B1` collapses to **26.2% Sec / 89.2% Util (40.5 F1)**; `B2` trades Utility for Security (**68.8% / 49.2%, 57.4 F1**); best baseline `B3` sits at **60.9% Sec / 63.5% Util (62.2 F1)** with **79.6%** case-any-leak and `12/20` audited failures driven by `E_IMPLICIT`. |

---

## 9. Week 16 Decision Matrix & Concrete Method Proposal

Applying Section 7 of [week_15_research_plan.md](../plan/week_15_research_plan.md) strictly to the verified 4 × 4 matrix:
- **Case D (`B1` near ceiling):** **Ruled out** across all four out-of-distribution axes and latency.
- **Cases A, B, and C all have large, verified headroom** over both `B1` (`Privasis-Cleaner-4B`) and `B3` (`Gemma-4-31B-FP8`), and they point cleanly to **one unified, non-redundant architecture** rather than another slow autoregressive rewriter:

### Recommended Week 16 Direction: **Compiled Single-Pass Policy-Conditioned Guardrail (`Case B + Case A`, with `Case C` Clause-Level Ablation)**

1. **Core Architecture (`Case B` — breaks the 120×–348× latency wall & Sparse→Dense cliff):**
   - Replace autoregressive document regeneration with a **single-pass policy-conditioned span/clause tagger** (building on W14's finding that a 3B LoRA tagger already beat `B3` 31B on `PEEP-LONG` by `+6.6 pp` `ATC` and `-23.8 pp` case leak, at single-pass speed).
   - Add **density-adaptive case-level thresholding** so multi-entity documents (`8+` forbidden spans) tighten recall automatically instead of compounding per-span miss probabilities into `83–100%` case leakage.
2. **Deterministic Policy Compiler + Counterfactual Training (`Case A` — fixes `E_DISOBEY`):**
   - **Deterministic Policy Compiler:** Parse policy text into structured executable directives (`GLOBAL_OVERRIDE`, `DENY_RULES`, `SCOPED_EXCEPTIONS`) before grounding. A `GLOBAL_OVERRIDE` (`"share everything"`) short-circuits redaction deterministically (`100%` vs. `B3`'s `6.0%` and `B1`'s `24.0%`); `SCOPED_EXCEPTIONS` explicitly veto masking on matched exception spans.
   - **Counterfactual Policy-Shift Supervision:** Train the neural grounder on matched `(text, policy_A)` vs. `(text, policy_B)` pairs using the **untouched 3,500-row `QuasiLeak-Bench` `train` split** + counterfactual `Privasis` / `PEEP` policy flips, with an explicit **counterfactual consistency & flip-selectivity loss** (directly targeting `B1`'s `11.9%` suppression / `47.3%` selectivity and `B3`'s `26.9%` all-cues suppression).
3. **Clause/Proposition-Level Grounding Ablation (`Case C` — directly tests `E_IMPLICIT` on `RedacBench` & `QuasiLeak`):**
   - Our error audit proved that token-level entity masking alone hits a ceiling on `RedacBench` (`12/20` `B3` failures are `E_IMPLICIT`: entity names masked, confidential action/claim still entailed).
   - In Week 16, ablate **span-level vs. clause-level suppression** (plus a lightweight **minimal hitting-set / cue-cluster suppressor** for multi-cue attributes) specifically against `B3`'s `62.2` `RedacBench` F1 and `69.9%` `QuasiLeak` selectivity—keeping the mechanism only if it measurably lifts `RedacBench` Security without `B2`-style Utility collapse.

### Pre-Registered Week 16 Target Gates (vs. Verified Week 15 Baselines)

| Axis | Best W15 Baseline (`B1` / `B3`) | Week 16 Target Gate |
|---|---|---|
| **Local Batch-1 Latency** | `B1` 7.83 s / `B3` 18.70 s (2× GPU) | **≤ 0.5 s median / ≤ 1.5 s p95** on 1× L40 (**>15× faster** than `B1`, **>35× faster** than `B3`) |
| **PEEP-LONG Dense Leak / ATC** | `B3` 83.0% dense leak / 21.2% ATC | **≤ 45% dense leak** and **≥ 30% ATC** |
| **PEEP Override Probes** | `B1` 23.0% / `B3` 32.0% (`B2` 51.0%) | **≥ 85% overall compliance** (≥ 95% global override, ≥ 75% scoped joint) |
| **Privasis-Zero (`base` & `smoothed`)** | `B1` 94.3/88.0 / `B3` 92.7/89.6 (Dense leak 47–51%) | **≥ 92% Drop, ≥ 88% Keep, ≤ 30% dense leak, ≤ 3% paraphrase flip** |
| **QuasiLeak `sft_policy_shift`** | `B1` 47.3% / `B3` 69.9% Joint Selectivity | **≥ 78% Joint Flip Selectivity** and **≥ 50% all-cues suppression** |
| **RedacBench (514 docs, 8,053 props)** | `B1` 40.5 F1 / `B3` 62.2 F1 (60.9% Sec / 63.5% Util) | **≥ 68 F1** with both **Security ≥ 65%** and **Utility ≥ 70%** |
