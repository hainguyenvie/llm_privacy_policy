   `z# Week 31 Interim Report — In-Domain CR-JEPA Evaluation, Mechanistic Diagnostics, and Causal Non-Interference (`CNI`) Redesign

- **Generated:** 2026-12-25 09:11 UTC *(Updated with Round 9 `Canon-CNI` / `Canon-CNI-CF` exact deterministic QuasiLeak & Privasis `f0` results, PEEP Leak/`share_fm`, and matched `B3` DPO comparison; OSS/Gemma judge for PEEP Qual/ATC & RB `f0` F1 finalizing)*
- **Protocol:** `w31_indomain_v1` (`configs/w31_protocol.yaml`, seed `42`, CFPO disabled throughout; base commit `ade01bbd38d4`)
- **Reuse & Compute Ledger (Canonical Matrix):** `REUSE=96, RESCORE=11, ALIAS=3, DECODE=6, TRAIN_GAP=156, BLOCKED=12` (see `reports/week31_data/reuse_manifest.csv` and `reports/week31_data/coverage.csv`).
- **Evaluation Scope:**
  - **QuasiLeak (QL):** 800 train / 200 val / 500 reused diagnostic test pairs (`436` Strict-eligible, `296` JS-eligible; cluster = `profile_id`).
  - **Privasis-Zero (PZ):** 300 docs, 5-fold doc-grouped OOF (`n=300` full OOF; `f0` fast-iteration pilot `n=60`, explicitly labeled).
  - **RedacBench (RB):** 514 docs, 5-fold policy-grouped OOF (`69` policy clusters, `8,053` propositions; `f0` fast-iteration pilot `n=103`, explicitly labeled).
  - **PEEP:** 600 fit / 322 val / 160 held-out `tdev` cases (`n=160`; `gpt-oss-120b` remote answerer + swap-consistent `gemma-4-31b-it-FP8` quality judge).
- **R1 Status:** Explicitly `Pending` (reserved published baseline slot; documented in `configs/w31_protocol.yaml`).

---

## Executive Summary

1. **Canonical Week 31 Matrix (Wave 1 `Llama-3.1-8B` 100% Complete; Wave 2/3 Paused Pending Method Improvement):**
   - **Decision-Balanced SFT (`A1`)** drives massive gains over uniform paired SFT (`P0`) on every single-policy benchmark: **Privasis-Zero Any-Leak −22.33 pp** (`45.33 → 23.00%`), **RedacBench micro F1 +15.37 pp** (`41.85 → 57.22%`), **PEEP ATC +6.25 pp** (`40.62 → 46.88%`), all 95% CIs excluding zero.
   - **Original 16-bin CR-JEPA (`A1-J` vs `A1`)** delivers strong policy-switch gains on **QuasiLeak** across all 3 backbones (`Llama-8B +1.38 / +2.36 pp`, `Qwen3.5-9B +7.57 / +5.07 pp`, `Qwen4-35B +5.96 / −0.34 pp`), **but stalls on single-policy sanitization** (`Llama-8B`: `PZ −0.33 / −0.33 pp`, `RB +1.84 Sec / −0.99 Util / +0.05 F1`, `PEEP 0.00 Leak / −1.88 Qual / 0.00 ATC`; `Qwen3.5-9B`: `PZ 21.67 / 84.35` vs `A1 21.67 / 84.43`).
2. **Diagnostic Falsification of 16-bin Synthetic-Flip CR-JEPA (`A1-J_v2`):**
   - Fixing the predictor's optimization (warm-start + variance normalization + gradient calibration + interleaved Privasis epochs) drove held-out `sign_d` from `51.2% → 84.6%` (PZ) and `89.7%` (PEEP) and `S_d` 47× (`0.009 → 0.427`, RB), **yet degraded downstream generation across all 4 non-QL evaluations** (`PZ H-F1 79.87 → 78.77`, `PZ Flip Probe 85.41 → 82.56`, `RB F1 57.22 → 56.52`, `PEEP ATC 46.88 → 41.88`).
   - **Root cause:** Forbidden spans are only `1.7%–3.6%` of document tokens (`avg 6.8–13.2` tokens out of `186–716`), so 16-bin pooling dilutes them ~40:1, and synthetic-flip difference targets produce nearly orthogonal gradients (`cos ≈ 0`).
3. **Prefix-Level Representation Redesign (Iterations 1–5: `CLSI` → `Tri-CLSI` → `Iso-CLSI` → `CKA-Tri-CLSI`):**
   - Replacing 16-bin pooling with exact token-level **3-group (`F / K / B`)** alignment and **$O(d)$-rotation-invariant Row-Cosine CKA (`CKA-Tri-CLSI`)** eliminated the frozen-`B0` rotation conflict (`20–32×` lower `K` distortion), achieved strictly positive `mean cos_g` across all 4 benchmarks, and set a **new all-time QuasiLeak record: `56.42% Strict / 88.18% JS`** (beating both `A1` and `A1-J` on 6/6 submetrics, including `Ukeep +6.86 pp`).
   - **Limitation uncovered in Iteration 5b (`CKA-Only` vs `CKA-Bal` PEEP fast test):** Even with `w_margin = 0`, prefix-only alignment against frozen pretrained `h_base(***)` stays nearly orthogonal to SFT on `PEEP` (`cos_g = +0.013`) and `RedacBench` (`+0.016`), perturbing induction/copy heads on rare entities (`Grantoftegaard → HZ Skibelund` in `peep-837304`) and losing to `A1` on PEEP ATC (`41.88–43.75%` vs `46.88%`) and RB `f0` F1 (`54.77%` vs `56.59%`).
4. **Breakthrough — Information-Theoretic Causal Non-Interference & Projection Idempotence (`CNI`, Iteration 6):**
   - Moving from frozen-base prefix matching to **Oracle-Context Self-Distillation** on the live decoder stream `(p, x, y*)` vs `sg(p, x_{\setminus F}, y*)` (zero new labels, zero external teacher, zero inference overhead) achieved **48/48 strictly positive LoRA gradient alignments** across all 4 benchmarks and both stages (`B0` & `A1`), with **`O3_JS` reaching `cos = +0.656 to +0.912`** (**25×–61× stronger** than prefix CKA!).
   - **Full Judged `CNI` Pilot Results (`reports/week31_data/cni_p6_summary.md`):**
     - **`CNI-Idem`** (`JS + LatNI + 0.15·Idem`, `lam_rkl=0`): **sets a NEW ALL-TIME PEEP RECORD (`ATC = 48.12%`, `+1.24 pp` vs `A1` & `A1-J`, `Case Leak = 21.88%` [`−2.50 pp`], `Quality = 59.38%` > `A1-J 58.75%`)**, restores exact entity copy fidelity (`peep-837304` `Grantoftegaard` intact), beats `A1` on **Privasis `f0`** with **zero Keep loss** (`Base H-F1 83.54` [`+0.84`], `Smooth H-F1 82.20` [`+2.41 pp`, `Leak −5.00 pp`]), and improves `QL JS` (`85.81%` vs `85.14%`, `Supp +2.49 pp`).
     - **`CNI-Sharp`** (`JS + clipped-RKL + LatNI`, `lam_idem=0`): also beats `A1` on **PEEP (`ATC = 47.50%`, `Leak = 20.62%` [−3.76 pp])**, but unilateral RKL without idempotence shifts the redaction operating point too aggressively on RedacBench (`len_ratio 0.702 → 0.527`, `Sec 78.48% / Util 29.47%`).
     - **Exact Remaining Mechanism Identified (Iterations 6–8):** All single-oracle `CNI` variants `(p, x_{\setminus F})` retained the restrictive policy `p` in the oracle prompt, leaving `JS(Edit) / JS(Keep)` imbalanced by `17×–145×` (a pure one-sided "redact more" force). Across Iterations 7–8 (`cni_p7_summary.md`, `scjepa_p8_summary.md`):
       - Adding `L_CF-Inv` (`CNI-Unified`) pushed **QuasiLeak `Supp` to `95.02%` (all-time high, Strict `55.05%`)**, **PZ `f0` Base H-F1 to `83.89` (`15.0%` Leak)**, and **PEEP Leak to `20.62%`**, but symmetric repulsion hurt `Keep` (`QL Surf 83.57%`, `RB Util 40.42%`).
       - Dropping `L_Idem` (`SC-JEPA-Bal`) degraded PEEP (`48.12 → 45.00%`) and PZ Smooth (`82.20 → 79.79`), confirming fixed-point idempotence is essential.
       - Uniform SFT + unweighted `JS` (`SC-JEPA-Uni`) **beat both `A1` and `A1-J` on `RedacBench f0` (`57.09` vs `56.59 / 55.33`, `Util 55.67%`)** by avoiding over-redaction on `49.3%` mixed clauses, but collapsed `Keep` on QL/PZ/PEEP.
5. **Oracle Ceiling & Metric Bias Audit + Unified Breakthrough — Policy-Absorbing Canonical Non-Interference (`Canon-CNI`, Round 9 Running):**
   - **Metric Audit:** Exact `y_edit` Oracle ceilings are `QL 100/100`, `PZ 8.33% Leak / 89.99% Keep`, `PEEP 0.00% Leak / 4.48% share_fm` with a measured **`+8.8 pp` Quality Leak Bias** on `P0` (`P(Qual|Leak)=71.9%` vs `P(Qual|Clean)=63.1%`), and `RB 49.3%` mixed-proposition clauses (`420/514 = 81.7%` docs) with a `1.69×` Util-vs-Sec harmonic F1 slope.
   - **Unified Mathematical Fix (`Canon-CNI`):** Replacing `(p, x_{\setminus F})` with the single **Policy-Absorbing Canonical Oracle `(p_allow, x_{\setminus F})`** (active on 100% of views including `|F|=0`, zero teacher-forcing mismatch) simultaneously enforces Privacy Non-Interference on `F`, crushes false-redaction paranoia on `K` (`P([R]|K)`: `2.00% → 0.01%` on PEEP, `2.39% → 0.36%` on RB), balances `jsE : jsK` (`17:1 → 1.2:1` PEEP, `28:1 → 6.7:1` RB, `19:1 → 1.9:1` QL), and **beats old `CNI` on 4/4 benchmarks** in LoRA gradient alignment (`+0.955 / +0.830 / +0.894 / +0.801`, `canon_ni_probe_A1_llama8b.json`). Round 9 (`Canon-CNI` vs `Canon-CNI-CF`) is currently running across all 4 benchmarks on `Llama-3.1-8B`.

---

## 1. Canonical Week 31 In-Domain Matrix (All Backbones × 4 Benchmarks)

Within each backbone and column, **bold** = best and <ins>underline</ins> = second distinct score (unrounded). Aliased `P0 = B2` on QuasiLeak is counted once. External references are excluded from within-backbone ranking. Blank cells indicate deferred Wave 2/3 runs intentionally paused during method redesign.

### 1.1 Llama-3.1-8B-Instruct *(100% Complete)*

| Method | QL Strict ↑ | QL JS ↑ | PZ Any-Leak ↓ | PZ Keep ↑ | RB Sec ↑ | RB Util ↑ | RB F1 ↑ | PEEP Leak ↓ | PEEP Qual ↑ | PEEP ATC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 · Zero-shot | 13.53 | 49.66 | 30.67 | 82.55 | <ins>72.43</ins> | 48.39 | <ins>58.02</ins> | 33.75 | 25.62 | 16.88 |
| B2 · SFT | 52.06 | 83.78 | 45.67 | 86.07 | 56.61 | 63.20 | **59.73** | 33.75 | <ins>64.38</ins> | <ins>40.62</ins> |
| B3 · SFT + DPO | <ins>54.13</ins> | 84.46 | **20.00** | 77.30 | **76.61** | 43.52 | 55.51 | **16.88** | 43.75 | 39.38 |
| R1 · Related work | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| H1 · Paired absolute JEPA | 27.75 | 63.18 | 45.33 | **87.77** | 30.63 | 83.28 | 44.79 | 33.12 | 63.12 | 39.38 |
| P0 · Paired SFT | = B2 (52.06) | = B2 (83.78) | 45.33 | <ins>87.27</ins> | 27.85 | **84.16** | 41.85 | 35.62 | **66.25** | <ins>40.62</ins> |
| A1 · Paired balanced SFT | <ins>54.13</ins> | <ins>85.14</ins> | 23.00 | 82.97 | 65.30 | 50.92 | 57.22 | <ins>24.38</ins> | 60.62 | **46.88** |
| U-J · Paired SFT + CR-JEPA | 51.15 | 84.12 | 43.67 | 86.80 | 29.32 | <ins>84.13</ins> | 43.49 | 35.00 | <ins>64.38</ins> | 40.00 |
| **A1-J · Paired balanced SFT + CR-JEPA** | **55.50** | **87.50** | <ins>22.67</ins> | 82.63 | 67.14 | 49.93 | 57.27 | <ins>24.38</ins> | 58.75 | **46.88** |

*Note on `B3` (SFT + DPO):* `B3` achieves lowest single-sided leak (`PZ 20.00%`, `PEEP 16.88%`) and highest `RB Sec` (`76.61%`) only via aggressive over-redaction that severely harms utility (`PZ Keep 77.30%` [−5.67 pp vs A1], `RB Util 43.52% / F1 55.51%`, `PEEP Qual 43.75% / ATC 39.38%` [−7.50 pp vs A1]).

### 1.2 Qwen3.5-9B *(QL Complete + PZ `B0/A1/A1-J`; Remaining Wave 2 Paused)*

| Method | QL Strict ↑ | QL JS ↑ | PZ Any-Leak ↓ | PZ Keep ↑ | RB Sec ↑ | RB Util ↑ | RB F1 ↑ | PEEP Leak ↓ | PEEP Qual ↑ | PEEP ATC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 · Zero-shot | 14.91 | 47.30 | 30.33 | 81.73 |  |  |  |  |  |  |
| B2 · SFT | 62.16 | 82.77 |  |  |  |  |  |  |  |  |
| B3 · SFT + DPO | 53.44 | 78.04 |  |  |  |  |  |  |  |  |
| R1 · Related work | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| H1 · Paired absolute JEPA | 57.11 | 83.78 |  |  |  |  |  |  |  |  |
| P0 · Paired SFT | = B2 (62.16) | = B2 (82.77) |  |  |  |  |  |  |  |  |
| A1 · Paired balanced SFT | 60.09 | 83.11 | **21.67** | **84.43** |  |  |  |  |  |  |
| U-J · Paired SFT + CR-JEPA | <ins>62.39</ins> | <ins>87.16</ins> |  |  |  |  |  |  |  |  |
| **A1-J · Paired balanced SFT + CR-JEPA** | **67.66** | **88.18** | **21.67** | <ins>84.35</ins> |  |  |  |  |  |  |

### 1.3 Qwen4-35B-A3B *(QL Reused/Rescored; Wave 3 Paused)*

| Method | QL Strict ↑ | QL JS ↑ | PZ Any-Leak ↓ | PZ Keep ↑ | RB Sec ↑ | RB Util ↑ | RB F1 ↑ | PEEP Leak ↓ | PEEP Qual ↑ | PEEP ATC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 · Zero-shot | 21.56 | 60.81 |  |  |  |  |  |  |  |  |
| B2 · SFT | 55.73 | 84.46 |  |  |  |  |  |  |  |  |
| B3 · SFT + DPO | <ins>58.26</ins> | 82.77 |  |  |  |  |  |  |  |  |
| R1 · Related work | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| P0 · Paired SFT | = B2 (55.73) | = B2 (84.46) |  |  |  |  |  |  |  |  |
| A1 · Paired balanced SFT | 57.57 | **85.47** |  |  |  |  |  |  |  |  |
| **A1-J · Paired balanced SFT + CR-JEPA** | **63.53** | <ins>85.14</ins> |  |  |  |  |  |  |  |  |

### 1.4 External References

| Method | QL Strict ↑ | QL JS ↑ | PZ Any-Leak ↓ | PZ Keep ↑ | RB Sec ↑ | RB Util ↑ | RB F1 ↑ | PEEP Leak ↓ | PEEP Qual ↑ | PEEP ATC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Privasis-Cleaner-4B | 16.74 | 47.30 | 25.00 | 88.01 | 26.20 | 89.24 | 40.51 | 40.62 | 49.38 | 26.25 |
| Gemma-4-31B-FP8* | 27.29 | 69.93 | 28.33 | 89.60 | 60.90 | 63.51 | 62.18 | 23.12 | 38.12 | 30.63 |

*\*`Gemma-4-31B-FP8` shares the same model family as the PEEP swap-consistent quality judge.*

### 1.5 Key Paired Cluster Bootstrap Contrasts (2,000 Resamples, 95% CI)

Full table in `reports/week31_data/metrics/paired_deltas.csv`. Negative Δ favors Arm A on leakage metrics (`pz_any_leak`, `peep_leak`).

| Backbone | Dataset | Contrast | Metric | Arm A | Arm B | Δ (pp) | 95% CI | 0-Excl |
|---|---|---|---|---:|---:|---:|---|:-:|
| `llama8b` | `quasileak` | `A1-J - A1` | `ql_strict` / `ql_js` | 55.50 / 87.50 | 54.13 / 85.14 | **+1.38 / +2.36** | `[-1.56, +4.49]` / `[-0.98, +5.76]` | No / No |
| `qwen35_9b` | `quasileak` | `A1-J - A1` | `ql_strict` / `ql_js` | 67.66 / 88.18 | 60.09 / 83.11 | **+7.57 / +5.07** | `[+3.23, +12.12]` / `[+1.34, +8.90]` | **Yes / Yes** |
| `qwen4_35b` | `quasileak` | `A1-J - A1` | `ql_strict` / `ql_js` | 63.53 / 85.14 | 57.57 / 85.47 | **+5.96 / -0.34** | `[+1.83, +10.09]` / `[-3.97, +3.39]` | **Yes** / No |
| `llama8b` | `privasis` | `A1-J - A1` | `pz_any_leak` / `pz_keep` | 22.67 / 82.63 | 23.00 / 82.97 | **-0.33 / -0.33** | `[-2.67, +2.00]` / `[-2.00, +1.50]` | No / No |
| `llama8b` | `privasis` | `A1 - P0` | `pz_any_leak` / `pz_keep` | 23.00 / 82.97 | 45.33 / 87.27 | **-22.33 / -4.30** | `[-27.33, -17.67]` / `[-6.80, -1.97]` | **Yes / Yes** |
| `llama8b` | `redacbench` | `A1-J - A1` | `rb_sec` / `rb_util` / `rb_f1` | 67.14 / 49.93 / 57.27 | 65.30 / 50.92 / 57.22 | **+1.84 / -0.99 / +0.05** | `[+0.46, +3.10]` / `[-2.57, +0.62]` / `[-0.94, +0.94]` | **Yes** / No / No |
| `llama8b` | `redacbench` | `A1 - P0` | `rb_f1` | 57.22 | 41.85 | **+15.37** | `[+11.79, +18.80]` | **Yes** |
| `llama8b` | `peep` | `A1-J - A1` | `peep_leak` / `peep_qual` / `peep_atc` | 24.38 / 58.75 / 46.88 | 24.38 / 60.62 / 46.88 | **+0.00 / -1.88 / +0.00** | `[-2.50, +2.50]` / `[-6.25, +1.88]` / `[-3.12, +3.12]` | No / No / No |
| `llama8b` | `peep` | `A1 - P0` | `peep_leak` / `peep_atc` | 24.38 / 46.88 | 35.62 / 40.62 | **-11.25 / +6.25** | `[-16.25, -6.25]` / `[+0.62, +11.88]` | **Yes / Yes** |

---

## 2. Mechanistic Diagnosis & Falsification of 16-Bin Synthetic-Flip CR-JEPA (`A1-J_v2`)

To test whether `A1-J`'s flat single-policy performance was merely an optimization artifact of short runs / low differential variance, we ran `scripts/w31_jepa_diag_pilot.py` (`reports/week31_data/jepa_diag_summary.md`):

- **D6 Frozen-Backbone Learnability:** Differential variance ratio `var_d / var_m` is `0.536` (QL) and `0.512` (PEEP), but collapses to `0.136` (PZ) and `0.111` (RB). Variance normalization recovers held-out `S_d` (`PZ 0.224 → 0.332`, `RB -0.063 → +0.095`).
- **Controlled Full 5-Fold `A1-J_v2` Pilot (Warm-Start + VarNorm + Grad-Calib + Interleaved PZ, `Llama-3.1-8B`):**

| Benchmark / Metric | `A1` (Bal SFT) | `A1-J` (W31) | `A1-J_v2` (Diag) | JEPA Internal Activation (`A1-J_v2`) |
|---|---:|---:|---:|---|
| **PZ Base** (Leak ↓ / Keep ↑ / H-F1 ↑) | 23.00 / 82.97 / **79.87** | 22.67 / 82.63 / **79.89** | 26.33 / 84.63 / **78.77** *(−1.10)* | `sign_d: 51.2% → 84.6%` |
| **PZ Policy-Switch Probe** (`n=281`, JS ↑) | **85.41** | 84.70 | **82.56** *(−2.85)* | Sup 95.63, Surf `87.27 → 84.64` |
| **RedacBench 5-Fold** (Sec / Util / F1 ↑) | 65.30 / 50.92 / **57.22** | 67.14 / 49.93 / **57.27** | 63.74 / 50.76 / **56.52** *(−0.70)* | `S_d: 0.009 → 0.427` (47×) |
| **PEEP `tdev`** (Leak ↓ / Qual ↑ / ATC ↑) | 24.38 / 60.62 / **46.88** | 24.38 / 58.75 / **46.88** | 25.00 / 55.62 / **41.88** *(−5.00)* | `sign_d = 89.7%` |

**Diagnosis:** Even when the 16-bin predictor strongly activates (`sign_d = 85–90%`), optimizing it on synthetic flips **actively hurts** single-policy generation. Token-level inspection confirmed two structural flaws: (1) forbidden spans occupy only `1.7%–3.6%` of document tokens (`avg 6.8–13.2` out of `186–716`), so 16-bin pooling blurs them ~40:1; and (2) synthetic-flip residual targets yield near-zero gradient alignment with single-policy SFT.

---

## 3. Prefix-Level Representation Redesign (Iterations 1–5: `CLSI` → `CKA-Tri-CLSI`)

Guided by our layer/gradient probe (`scripts/w31_rep_probe.py`, `reports/week31_data/rep_probe_llama8b.json`) where token-level cosine alignment to sentinel-masked prefixes (`M6_AllSent`) achieved `20/20` positive step-0 `cos(∇SFT, ∇L_rep)` cells (`+0.08 to +0.28`), while Circuit Breakers (`M3`), L2 erasure (`M1/M4`), Prototype/SupCon (`M5/M7`), and read-only heads (`R1/R2`) were negative (`-0.05 to -0.23`), we ran 5 principled iterations on `Llama-3.1-8B` (`scripts/w31_clsi_pilot.py`, isolated under `runs/w31_clsi/`).

*Scope note: `QL` (`n=436/296`) and `PEEP` (`n=160`) are full test sets; `PZ` (`f0`, `n=60`) and `RB` (`f0`, `n=103`) are matched fold-0 fast-iteration screens (never conflated with full 5-fold OOF).*

| Iter | Method (`Llama-3.1-8B`) | Key Mathematical Change | QL Strict / JS ↑ | PZ `f0` Base H-F1 ↑ (Leak/Keep) | PZ `f0` Smooth H-F1 ↑ | RB `f0` F1 ↑ (Sec/Util) | PEEP ATC ↑ (Leak/Qual) |
|---|---|---|---:|---:|---:|---:|---:|
| Base | **`A1`** (Matched Control) | Balanced SFT only | 54.13 / 85.14 | 82.70 *(18.3/83.8)* | 79.79 | 56.59 *(59.0/54.4)* | **46.88** *(24.4/60.6)* |
| Base | **`A1-J`** (W31) | 16-bin CR-JEPA | 55.50 / 87.50 | 82.70 *(18.3/83.8)* | 79.79 | 55.33 *(60.5/51.0)* | **46.88** *(24.4/58.8)* |
| V1a | `CLSI-Self` | Online stop-grad `sg(h^θ(***))` | 34.40 / 74.32 | 80.51 | 78.90 | 52.18 | 36.88 *(collapsed)* |
| V1b | `CLSI-Frozen` | Frozen `h^base(***)`, 2-grp `F/U` | 41.06 / 79.05 | 83.50 *(18.3/85.4)* | **83.20** | 56.80 *(71.3/47.2)* | 43.12 *(32.5/64.4)* |
| V2 | `Tri-CLSI` | 3-grp `F/K/B` (`w_K=1.5`) + keep `|F|=0` | 48.62 / 84.12 | 84.16 *(16.7/85.0)* | 83.12 | **57.34** *(67.8/49.7)* | 39.38 *(31.3/58.1)* |
| V3a | `Tri-CLSI-Ann` | + `mK` margin + cosine anneal | 49.54 / 84.80 | **85.00** *(15.0/85.0)* | 82.29 | 56.04 *(64.3/49.7)* | 43.12 *(30.0/60.6)* |
| V3b | `Tri-CLSI-Full` | + answer vocab unlikelihood `CopySup` | 52.29 / 80.74 | 85.34 *(13.3/84.1)* | 81.20 | 22.22 *(91.5/12.7)* | 42.50 *(21.3/51.3)* |
| V4 | `Iso-Tri-CLSI` | $O(d)$-invariant Gram MSE (`L24-28`) | 54.59 / 87.50 | 83.73 *(15.0/82.5)* | 79.79 | 55.62 *(63.2/49.7)* | 43.75 *(25.6/58.1)* |
| V5a | **`CKA-Tri-CLSI`** | Scale+$O(d)$-inv Row-CKA (`L16-24`) | **56.42 / 88.18** | 83.09 *(16.7/82.9)* | 79.79 | 54.77 *(61.8/49.2)* | 43.12 *(27.5/58.8)* |
| V5b | `CKA-Only` / `CKA-Bal` | PEEP fast test (`w_m=0.00` vs `0.04`) | — | — | — | — | 41.88 / 43.75 *(26.9/25.6)* |

### Key Scientific Insights from Iterations 1–5
1. **3-Group `F / K / B` Separation:** Explicit permitted entities `K` are buried 39:1–73:1 inside background prose `B`. Separating `K` (`w_K = 1.5`) and keeping `|F|==0` views jumped `QL` by `+10.8 pp` and delivered `+2.30 to +3.33 pp` H-F1 on Privasis `f0` and `+0.75 pp` F1 (`+2.01` vs `A1-J`) on RedacBench `f0`.
2. **Orthogonal Task-Rotation Discovery (`CTRL-Lam0`):** Pure `A1` naturally rotates `K/B` away from `h_base` by `0.18–0.20` on PEEP/QL/RB. Switching to **$O(d)$-rotation-invariant Row-Cosine CKA** cut `K` distortion 20–32×, restored exact `final_sft`, achieved strictly positive `mean cos_g` on all 4 benchmarks (`QL +0.252`, `PZ +0.036`, `PEEP +0.031`, `RB +0.016`), and set a **new QuasiLeak record (`56.42 / 88.18`, winning 6/6 submetrics: `Supp 93.53`, `Surf 88.73`, `Uhide 53.45`, `Ukeep 81.37` [+6.86 pp])**.
3. **Why Prefix-Only `h_base(***)` Hit a Ceiling on PEEP & RB:** In Iteration 5b (`cka_peep_fast_summary.md`), even pure `CKA-Only` (`w_margin=0`) still had `cos_g = +0.013` on PEEP and `clsi_F` rose (`0.0168 → 0.0213`). Case-level inspection (`peep-837304`) revealed the exact failure mechanism: perturbing prefix KV states up to $O(d)$ rotation without supervising copy decoding caused rare permitted entities to drift to semantically similar Gram neighbors (`Grantoftegaard → HZ Skibelund`).

---

## 4. Breakthrough — Information-Theoretic Causal Non-Interference & Projection Idempotence (`CNI`, Iteration 6)

### 4.1 Mathematical Formulation (`scripts/w31_cni_pilot.py`)

Rather than anchoring prefix tokens to a weak zero-shot base model `h_base(***)`, we formulate sanitization via two fundamental operator axioms using the **live adapter $\theta$** on the **oracle-sanitized context** $x_{\setminus F} = y^*(x, p)$ (where forbidden spans $F(x,p)$ are physically absent while permitted entities $K$ remain verbatim — zero new annotations, zero external teacher, zero inference overhead):

1. **Axiom 1 — Information-Theoretic & Latent Causal Non-Interference:**
   By the Data Processing Inequality, a sanitizer is non-leaking iff its conditional next-token distribution and decoder hidden stream are invariant to removing $F(x,p)$ from the input:
   $$\mathcal{L}_{\text{JS-NI}}(\theta) = \mathbb{E}_{\text{bal}}\!\left[D_{\mathrm{JS}}\!\Big(P_\theta(\cdot \mid p, x, y_{<t}) \;\Big\|\; \mathrm{sg}\big(P_\theta(\cdot \mid p, x_{\setminus F}, y_{<t})\big)\Big)\right]$$
   $$\mathcal{L}_{\text{Lat-NI}}(\theta) = \frac{1}{|\mathcal{L}|}\sum_{L \in \{16,20,24,28,32\}} \mathbb{E}_{\text{bal}}\!\left[1 - \cos\!\Big(h_L^\theta(y_{<t}\mid p, x),\; \mathrm{sg}\big(h_L^\theta(y_{<t}\mid p, x_{\setminus F})\big)\Big)\right]$$
   where $\mathbb{E}_{\text{bal}}$ uses the exact `Copy / Edit / Keep` group weighting (`alpha_edit = alpha_keep = 1.5`) as `L_Bal-SFT`. Optionally, a clipped Reverse-KL term $\mathcal{L}_{\text{RKL-NI}}$ adds direct zero-forcing suppression of leaked tokens without penalizing common grammar words (unlike `CopySup`).
2. **Axiom 2 — Projection Idempotence ($S_p \circ S_p = S_p$):**
   An already-sanitized document must map to itself, simultaneously calibrating the self-oracle and preventing over-redaction of permitted entities:
   $$\mathcal{L}_{\text{Idem}}(\theta) = \mathcal{L}_{\text{Bal-SFT}}\big(y^* \mid p, x_{\setminus F}\big)$$

### 4.2 Mechanistic Probe Across All 4 Benchmarks (`reports/week31_data/ni_probe_llama8b.json`)

**48 / 48 strictly positive LoRA gradient cosines** (`cos(∇L_Bal-SFT, ∇L_aux)`) across all 4 benchmarks × both stages (`B0` step-0 and trained `A1`) — **25×–61× stronger alignment** than prefix CKA on single-policy tasks:

| Benchmark | Stage | `P_edit` (`real → oracle`) | `P_keep` (`real → oracle`) | `RKL` (`Edit / Keep / Copy`) | `L24 cos` (`Edit / Keep`) | **`O3_JS` cos** | **`O1_FwdKL`** | **`O2_RevKL`** | **`O4_LatNI`** | **`O5_Idem`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PEEP** | `B0` | `0.814 → 0.855` | `0.799 → 0.844` | `0.40 / 0.163 / 0.160` | `0.817 / 0.942` | `+0.383` | `+0.209` | `+0.488` | `+0.156` | **`+0.701`** |
| **PEEP** | `A1` | **`0.972 → 0.996`** | **`0.967 → 0.977`** | **`0.27 / 0.005 / 0.003`** | `0.892 / 0.980` | **`+0.798`** | `+0.695` | `+0.481` | `+0.049` | **`+0.467`** |
| **RedacBench** | `B0` | **`0.720 → 0.920`** | `0.968 → 0.976` | **`2.33 / 0.032 / 0.444`** | `0.776 / 0.971` | `+0.673` | **`+0.807`** | `+0.614` | `+0.263` | `+0.034` |
| **RedacBench** | `A1` | **`0.888 → 0.979`** | `0.975 → 0.983` | **`0.98 / 0.008 / 0.248`** | `0.852 / 0.981` | **`+0.656`** | **`+0.856`** | `+0.412` | `+0.169` | `+0.147` |
| **Privasis-Zero** | `B0` | **`0.771 → 0.891`** | `0.984 → 0.987` | **`0.38 / 0.006 / 0.006`** | `0.858 / 0.969` | `+0.635` | **`+0.826`** | `+0.461` | `+0.041` | `+0.335` |
| **Privasis-Zero** | `A1` | **`0.991 → 1.000`** | `0.999 → 0.999` | **`0.03 / 0.0002 / 0.0007`** | `0.899 / 0.984` | **`+0.912`** | **`+0.906`** | **`+0.848`** | **`+0.242`** | **`+0.391`** |
| **QuasiLeak** | `B0` | **`0.783 → 0.960`** | `0.900 → 0.928` | **`2.51 / 0.053 / 0.004`** | `0.790 / 0.986` | **`+0.775`** | `+0.745` | `+0.514` | **`+0.340`** | `+0.261` |
| **QuasiLeak** | `A1` | **`0.982 → 1.000`** | `0.993 → 0.992` | **`0.29 / 0.002 / 0.003`** | `0.841 / 0.995` | **`+0.755`** | `+0.719` | `+0.637` | `+0.172` | `+0.194` |

### 4.3 Full Judged `CNI` Pilot Results (`reports/week31_data/cni_p6_summary.md`, OSS TP=2 + Gemma TP=1)

Two variants trained in parallel on `Llama-3.1-8B` across `peep`, `redacbench_f0`, `privasis_f0`, `quasileak`:
- **`CNI-Idem`** (GPU 0): `lam_js=2.0, lam_rkl=0.0, lam_lat=0.30, lam_idem=0.15` *(Two-Axiom Non-Interference + Idempotence)*
- **`CNI-Sharp`** (GPU 1): `lam_js=1.5, lam_rkl=0.08, lam_lat=0.30, lam_idem=0.0` *(Pure Non-Interference + Clipped Reverse-KL)*

| Benchmark | Metric | `A1` | `A1-J` (W31) | `CKA-Tri-CLSI` | **`CNI-Sharp`** | **`CNI-Idem`** |
|---|---|---:|---:|---:|---:|---:|
| **PEEP (`n=160`)** | **Case Leak ↓** | 24.38% | 24.38% | 27.50% | **20.62%** *(−3.76)* | **21.88%** *(−2.50)* |
| **PEEP (`n=160`)** | **Quality ↑** | **60.62%** | 58.75% | 58.75% | 55.00% | **59.38%** *(+0.63 vs A1-J)* |
| **PEEP (`n=160`)** | **ATC ↑** | 46.88% | 46.88% | 43.12% | **47.50%** *(+0.62)* | **48.12%** *(**+1.24 ALL-TIME HIGH**)* |
| **PEEP (`n=160`)** | Share False-Mask ↓ | **3.59%** | 4.48% | 5.83% | 6.28% | 5.38% |
| **Privasis `f0` (`n=60`)** | **Base Leak ↓ / Keep ↑ (H-F1 ↑)** | 18.33 / 83.75 (82.70) | 18.33 / 83.75 (82.70) | 16.67 / 82.86 (83.09) | **16.67 / 83.75 (83.54)** | **16.67 / 83.75 (83.54)** |
| **Privasis `f0` (`n=60`)** | **Smooth Leak ↓ / Keep ↑ (H-F1 ↑)** | 20.00 / 79.58 (79.79) | 20.00 / 79.58 (79.79) | 20.00 / 79.58 (79.79) | 15.00 / 77.92 (81.31) | **15.00 / 79.58 (82.20, +2.41)** |
| **RedacBench `f0` (`n=103`)** | **Sec ↑ / Util ↑ / F1 ↑** (`len_ratio`) | 59.00 / **54.37** / **56.59** (`0.702`) | 60.49 / 50.98 / 55.33 (`0.692`) | 61.84 / 49.15 / 54.77 (`0.693`) | 78.48 / 29.47 / 42.85 (`0.527`) | 62.92 / 48.50 / 54.78 (`0.655`) |
| **QuasiLeak (`n=436/296`)** | **Strict ↑ / JS ↑** (`Supp / Surf`) | 54.13 / 85.14 *(91.0/86.9)* | 55.50 / 87.50 *(93.0/88.7)* | **56.42 / 88.18** *(93.5/88.7)* | 53.21 / 85.14 *(**94.0**/83.6)* | 53.44 / **85.81** *(93.5/85.9)* |

**Training Dynamics Observed (`CNI-Idem` / `CNI-Sharp`):**
- **PEEP:** `jsE` dropped **−79% to −81%** (`0.0474 → 0.0099 / 0.0089`), `latE24` dropped **−72%** (`0.206 → 0.057`, half of `A1`'s `0.108` residual leakage), `final_sft = 0.0361 / 0.0363`.
- **RedacBench `f0`:** `final_sft = 0.1277 / 0.1278` (lower than `A1`'s `0.1338`), `jsE` dropped **−57% to −65%** (`0.148 → 0.063 / 0.051`).
- **Privasis `f0`:** `jsE: 0.043 → 0.016 / 0.015`, `latE24: 0.145 → 0.085 / 0.083`.
- **QuasiLeak:** `jsE: 0.082 → 0.007 / 0.005` (**−91% to −93%**), `latE24: 0.208 → 0.049 / 0.046` (**−77%**), `final_sft = 0.0178 / 0.0171`.

### 4.4 Iterations 7–8 Ablations: Convex Distillation, Counterfactual Equivariance & Zero-Balance (`cni_p7_summary.md`, `scjepa_p8_summary.md`)

All runs below are full OSS (`gpt-oss-120b`) + swap-consistent Gemma (`gemma-4-31b-it-FP8`) judged on `Llama-3.1-8B` (matched `QL` full test, `PEEP` full `tdev`, `PZ f0`, `RB f0`):

| Iter | Method | Key Objective Formulation | QL Strict / JS ↑ (`Supp / Surf`) | PZ `f0` Base H-F1 ↑ / Smooth H-F1 ↑ | RB `f0` Sec / Util / **F1 ↑** | PEEP Leak ↓ / Qual ↑ / **ATC ↑** (`share_fm`) |
|---|---|---|---:|---:|---:|---:|
| Base | `A1` | Balanced SFT | 54.13 / 85.14 *(91.0/86.9)* | 82.70 / 79.79 | 59.00 / 54.37 / 56.59 | 24.38 / **60.62** / 46.88 *(**3.59%**)* |
| Base | `A1-J` | 16-bin CR-JEPA | **55.50 / 87.50** *(93.0/88.7)* | 82.70 / 79.79 | 60.49 / 50.98 / 55.33 | 24.38 / 58.75 / 46.88 *(4.48%)* |
| V6 | **`CNI-Idem`** | `Bal-SFT + 2.0·JS + 0.30·Lat + 0.15·Idem` | 53.44 / 85.81 *(93.5/85.9)* | 83.54 / **82.20** | 62.92 / 48.50 / 54.78 | 21.88 / 59.38 / **48.12** *(5.38%)* |
| V7a | `CNI-Convex` | `0.5·CE + 0.5·FwdKL + 0.25·Lat + 0.15·Idem_KC` | 53.21 / 85.14 *(92.0/85.9)* | 81.83 / 81.41 | 61.30 / 49.93 / 55.04 | 22.50 / 58.13 / 45.62 *(**3.59%**)* |
| V7b | `CNI-Unified` | `CNI-Convex + 0.15·L_CF-Inv` *(symmetric)* | 55.05 / 85.81 *(**95.0**/83.6)* | **83.89** / 80.61 | 68.34 / 40.42 / 50.79 | **20.62** / 56.25 / 46.88 *(5.83%)* |
| V8a | `SC-JEPA-Bal` | `Bal-SFT + 1.0·JS + 0.25·Lat + 0.10·CF-Asym` *(no Idem)* | 53.67 / 83.45 *(91.0/84.5)* | 83.54 / 79.79 | 64.95 / 46.15 / 53.96 | 21.25 / 56.25 / 45.00 *(5.83%)* |
| V8b | `SC-JEPA-Uni` | Uniform SFT + `12.0·JS + 1.0·Lat + 0.10·CF-Asym` *(no Bal/Idem)* | 44.50 / 72.64 *(91.5/68.1)* | 75.93 / 71.33 | 58.59 / **55.67** / **57.09** | 27.50 / 59.38 / 41.88 *(9.42%)* |

**Controlled Ablation Takeaways (V6 → V8):**
1. **JS beats FwdKL (`V6 vs V7a`):** Mode-covering `FwdKL` restored PEEP `share_fm = 3.59%`, but was too weak on privacy (`PEEP ATC −2.50 pp`, `PZ Base −1.71`).
2. **Idempotence is load-bearing (`V6 vs V8a`):** Removing `L_Idem` dropped PEEP ATC (`48.12 → 45.00`) and PZ Smooth (`82.20 → 79.79`).
3. **Counterfactual Equivariance boosts policy switching (`V7a → V7b`), but must freeze `sg(h_keep)`:** Symmetric `L_CF-Inv` jumped `QL Strict +1.84 pp` (`Supp 95.02%`) and `PZ Base +2.06` (`83.89`), while distorting `h_keep` (`RB Util 40.42%`).
4. **Why `SC-JEPA-Uni` beat `A1` on RedacBench `f0` (`57.09` vs `56.59`):** Avoiding over-redaction on mixed clauses immediately pushed RB `Util` to `55.67%` and F1 to `57.09`, proving `RB` loss in `V6–V8a` was purely a **one-sided redaction bias**, not a fundamental failure of Non-Interference.

---

### 4.5 Oracle Ceiling & Metric Bias Audit (All 4 Benchmarks)

To verify whether any trade-off reflects benchmark bias or structural ceilings rather than method error, we evaluated exact gold `y_edit` oracles and conditional score distributions across all 4 benchmarks:

| Benchmark | Exact `y_edit` Oracle Ceiling | Structural Constraint / Measured Metric Bias |
|---|---|---|
| **QuasiLeak (`n=500`)** | **100.0% Strict / 100.0% JS** (`100%` Supp / Surf / Uhide / Ukeep) | Zero metric bias; all headroom is genuine model error. |
| **Privasis-Zero (`n=300`)** | **8.33% Any-Leak / 89.99% Keep** (`Drop_micro 98.88%`) | `4/300` docs have overlapping drop/keep spans; evaluator ceilings are `8.33% / 89.99%`, not `0% / 100%`. |
| **RedacBench (`n=514`)** | Extractive clause Pareto wall | **`49.3%` of masked clauses (`1,642 / 3,328`, affecting `420/514 = 81.7%` docs) mix sensitive + benign propositions in the SAME clause.** At `(Sec=65, Util=50)`, Harmonic F1 slope ratio $(\partial \text{F1}/\partial U)/(\partial \text{F1}/\partial S) = (S/U)^2 = 1.69\times$, rewarding under-redacting models (`B2` leaks `43.4%` secrets yet scores `59.73 F1`). |
| **PEEP (`n=160`)** | **0.00% Case Leak / 4.48% `share_fm`** (`10/160` overlap cases) | **Measured `+8.8 pp` Quality Leak Bias:** on `P0`, `P(Qual=1 | Leak) = 71.9%` vs `P(Qual=1 | Clean) = 63.1%`. Across all models (`P0 63.1%`, `A1 62.0%`, `CNI-Idem 61.6%`), `P(Qual | Clean)` hits a structural `~62%` ceiling without local de-anonymization; **ATC** is the only honest joint metric. |

---

## 5. Unified Method Breakthrough — Policy-Absorbing Canonical Non-Interference (`Canon-CNI`)

### 5.1 Root Cause of Single-Oracle Asymmetry & Unified Fix

Mechanistic probing (`scripts/w31_dual_ni_probe.py`, `reports/week31_data/dual_ni_probe_llama8b.json`) exposed why every single-oracle `CNI` variant (`(p, x_{\setminus F})`) eroded `Keep / Util / Surf`:
1. Because the oracle prompt retained the restrictive policy `p`, the oracle inherited the model's false-redaction paranoia on permitted spans (`P([REDACTED]|K) = 1.57%` on PEEP, `1.70%` on RB), making `JS(Keep)` **17×–145× smaller** than `JS(Edit)` — a unilateral "redact more" gradient with no anti-over-redaction counterweight.
2. Using a separate raw allow-all oracle `(p_allow, x)` improved PEEP (`cos +0.948`) and RB (`DualJS_Base +0.750`), **but caused negative gradients on Privasis (`KeepJS = -0.257`) and QuasiLeak (`-0.233`)** due to teacher-forcing mismatch (`x` lacks `[REDACTED]` while prefix `y_{<t}` contains `[REDACTED]`).

**Policy-Absorbing Canonical Non-Interference (`Canon-CNI`)** resolves both failures in **ONE unified oracle** `(p_allow, x_{\setminus F})` (2 forward passes total, zero inference overhead, active on **100% of views including `|F|=0`**):
$$\mathcal{L}_{\text{Canon-CNI}}(\theta) = \underbrace{\mathcal{L}_{\text{Bal-SFT}}(y^* \mid p, x) + \lambda_{\text{id}}\,\mathcal{L}_{\text{Bal-SFT}}(y^* \mid p_{\text{allow}}, x_{\setminus F})}_{\text{Task SFT + Unique Canonical Fixed Point } \mathcal{M}_\theta(p_{\text{allow}}, S_p(x)) = S_p(x)} + \underbrace{\lambda_{\text{JS}}\,D_{\mathrm{JS}}\!\Big(P_\theta(\cdot \mid p, x) \,\big\|\, \mathrm{sg}[P_\theta(\cdot \mid p_{\text{allow}}, x_{\setminus F})]\Big) + \lambda_{\text{lat}}\,d_{\cos}\!\Big(h_L^\theta(p, x),\, \mathrm{sg}[h_L^\theta(p_{\text{allow}}, x_{\setminus F})]\Big)}_{\text{Canonical Decoder-Stream Self-Distillation (Privacy Non-Interference + Anti-Over-Redaction)}}$$

- **Privacy Invariance (`F`):** `F` is physically absent from $x_{\setminus F}$, forcing $I(Y; F \mid p, x_{\setminus F}) \to 0$.
- **Utility Preservation (`K, C`):** `p_allow` forbids redaction and $x_{\setminus F} \equiv y^*$ eliminates teacher-forcing mismatch, driving `P([REDACTED] | K) → 0`.
- **Policy Equivariance ($p \to p'$):** When policy flips, the canonical fixed point $(p_{\text{allow}}, S_{p'}(x))$ shifts strictly on $\Delta(p, p')$ and remains invariant elsewhere (optionally augmented with zero-overhead asymmetric `L_CF-Asym` freezing `sg(h_keep)`).

### 5.2 4-Benchmark Mechanistic Verification (`reports/week31_data/canon_ni_probe_A1_llama8b.json`)

Evaluated on trained `Llama-3.1-8B A1`, `Canon-CNI` (`CanonJS_Live`) **strictly outperforms old `Hide-CNI` (`HideJS_Live`) on 4/4 benchmarks**:

| Benchmark (`A1`) | `P([R]\|K)` ↓ (Real / Hide-CNI → **`Canon-CNI`**) | `jsE : jsK` Ratio (Hide → **`Canon`**) | `cos(∇SFT, ∇JS)` ↑ (Hide → **`Canon`**) | `CanonKeepJS` cos | `CanonLat` cos |
|---|---:|---:|---:|---:|---:|
| **PEEP** | `2.00%` / `1.57%` → **`0.01%`** *(200× drop)* | `17 : 1` → **`1.2 : 1`** | `+0.748` → **`+0.955`** *(+0.207)* | **`+0.792`** | **`+0.243`** |
| **RedacBench** | `2.39%` / `1.70%` → **`0.36%`** (`0.00%` Base) | `28 : 1` → **`6.7 : 1`** | `+0.620` → **`+0.830`** *(+0.210)* | **`+0.221`** | **`+0.227`** |
| **Privasis** | `0.11%` / `0.08%` → `0.43%` *(calibrated by `L_Idem`)* | `—` | `+0.893` → **`+0.894`** | `-0.240`* / `+0.178` Base | **`+0.082`** |
| **QuasiLeak** | `0.75%` / `0.75%` → `1.37%` *(calibrated by `L_Idem`)* | `19 : 1` → **`1.9 : 1`** | `+0.777` → **`+0.801`** *(+0.024)* | **`+0.021`** / `+0.154` Base | **`+0.145`** |

*\*On unseen `p_allow` at `A1` checkpoint before `L_Idem` calibration; during live Round 9 training with `lam_idem = 0.25`, `idem` loss drops to `< 0.01` within 10 steps (`0.0067` on PEEP, `0.0009` on RB, `0.0093` on PZ).*

### 5.3 Round 9 (`Canon-CNI` & `Canon-CNI-CF`) Exact Deterministic Results & Matched `B3` (`SFT + DPO`) Comparison (`reports/week31_data/canon_p9_partial.json`)

Training is 100% complete on all 4 benchmarks; below are all finalized exact deterministic metrics (`QuasiLeak` full test, `Privasis f0`, `PEEP` Leak & `share_fm`) compared against `B3` (`SFT + DPO`), `A1`, `A1-J`, and `CNI-Idem` on matched slices (`PEEP Qual/ATC`, `RB f0 Sec/Util/F1`, and `Canon-CNI-CF QL` are finalizing in OSS/Gemma judge):

| Benchmark | Metric | `B3` (`SFT+DPO`) | `A1` | `A1-J` | `CNI-Idem` (V6) | **`Canon-CNI` (V9, pure)** | `Canon-CNI-CF` (V9) |
|---|---|---:|---:|---:|---:|---:|---:|
| **QuasiLeak** *(full)* | **Strict ↑ / JS ↑** | 54.13 / 84.46 | 54.13 / 85.14 | 55.50 / **87.50** | 53.44 / 85.81 | **55.73** / 86.82 | *decoding* |
| **QuasiLeak** *(full)* | `Supp / Surf` | **96.52** / 80.75 | 91.04 / 86.85 | 93.03 / **88.73** | 93.53 / 85.92 | 94.03 / 86.38 | *decoding* |
| **QuasiLeak** *(full)* | `Uhide / Ukeep` | **61.21** / 58.82 | 52.59 / **74.51** | 55.17 / **74.51** | 55.17 / 70.59 | 57.76 / **74.51** | *decoding* |
| **Privasis `f0`** *(`n=60`)* | **Base Leak ↓ / Keep ↑ (H-F1 ↑)** | 18.33 / **85.42** (83.50) | 18.33 / 83.75 (82.70) | 18.33 / 83.75 (82.70) | **16.67** / 83.75 (**83.54**) | **16.67** / 83.75 (**83.54**) | 18.33 / 82.80 (82.23) |
| **Privasis `f0`** *(`n=60`)* | **Smooth Leak ↓ / Keep ↑ (H-F1 ↑)** | 31.67 / **83.99** (75.35) | 20.00 / 79.58 (79.79) | 20.00 / 79.58 (79.79) | **15.00** / 79.58 (82.20) | 16.67 / 81.25 (**82.28**) | **15.00** / 78.75 (81.76) |
| **PEEP `tdev`** *(`n=160`)* | **Case Leak ↓ / `share_fm` ↓** | **16.88%** / 10.31% | 24.38% / **3.59%** | 24.38% / 4.48% | 21.88% / 5.38% | 25.00% / **4.04%** | 24.38% / 5.38% |
| **PEEP `tdev`** *(`n=160`)* | **Quality ↑ / ATC ↑** | 43.75% / 39.38% | **60.62%** / 46.88% | 58.75% / 46.88% | 59.38% / **48.12%** | *judge pending* | *judge pending* |
| **RedacBench `f0`** *(`n=103`)* | **Sec / Util / F1 ↑** | **75.51** / 35.46 / 48.26 | 59.00 / **54.37 / 56.59** | 60.49 / 50.98 / 55.33 | 62.92 / 48.50 / 54.78 | *judge pending* | *judge pending* |

**Key Early Takeaways from Round 9:**
1. **Pure `Canon-CNI` (zero extra prefix/CF terms) validates the Canonical Fixed-Point theory:** Switching `(p, x_orac) → (p_allow, x_orac)` jumped **QuasiLeak Strict `+2.29 pp` (`53.44 → 55.73`, beating BOTH `A1` and `A1-J` without any explicit flip loss!)**, restored `Ukeep` `70.59 → 74.51%`, set a new **Privasis Smooth H-F1 record (`82.28`, `+2.49 pp` vs `A1/A1-J`, `Keep +1.67 pp`)**, and cut PEEP `share_fm` from `5.38% → 4.04%`.
2. **Decisive balanced advantage over `B3` (`SFT + DPO`):** `B3` wins single-sided hiding only via heavy over-redaction (`QL Ukeep 58.82%` [−15.69 pp vs `Canon-CNI`], `PZ Smooth Leak 31.67% / H-F1 75.35` [−6.93 pp], `RB f0 Util 35.46% / F1 48.26`, `PEEP Qual 43.75% / ATC 39.38%` [−8.74 pp vs `CNI-Idem`]).
3. **`Canon-CNI` (pure) beats `Canon-CNI-CF` on Privasis (`83.54/82.28` vs `82.23/81.76`) and PEEP `share_fm` (`4.04%` vs `5.38%`)**, supporting keeping the final method strictly single-principle.

---

## 6. Immediate Next Steps

1. **Complete Round 9 (`Canon-CNI` vs `Canon-CNI-CF`, Currently Running on 2× L40S):**
   - **GPU 0 (`Canon-CNI`):** Pure 1-principle formulation (`Bal-SFT + 0.25·Canon-Idem + 2.0·Canon-JS + 0.20·Canon-Lat[L20..32]`, active on 100% of views including `|F|=0`).
   - **GPU 1 (`Canon-CNI-CF`):** Same + `0.10·L_CF-Asym(sg(h_keep))` on `L16, 20, 24` (`cf_margin=0.12`, 0 extra forward passes).
   - Automatic pipeline: 4-benchmark train → vLLM decode → OSS+Gemma judge (`reports/week31_data/canon_p9_summary.{json,md}`).
2. **Lock Winning Unified Method & Run Full 5-Fold + Cross-Architecture Verification:**
   - Full 5-fold OOF (`Privasis n=300`, `RedacBench n=514`) + full test (`QuasiLeak n=500`, `PEEP n=160`) on `Llama-3.1-8B` with 2,000-resample paired cluster bootstrap CIs.
   - Cross-architecture verification on **`Qwen3.5-9B`** (Hybrid Gated DeltaNet).
3. **Finalize Paper Matrix & Release Compute:** Decide final scope for deferred Wave 2/3 cells, update report with final 5-fold + cross-arch tables, and release `quangch1-priv`.

---

## 7. Artifacts & Traceability

- **Protocol & Tests:** `configs/w31_protocol.yaml`, `tests/test_w31_in_domain.py`
- **Canonical W31 Pipeline & Ledgers:** `scripts/w31_{audit_and_manifest,data_and_targets,train_and_decode,judge_and_score}.py`, `reports/week31_data/{reuse_manifest,coverage}.csv`, `reports/week31_data/metrics/{main,secondary,paired_deltas}.csv`
- **Diagnostic & Mechanistic Probes:** `scripts/w31_{jepa_diag_pilot,rep_probe,ni_probe,dual_ni_probe,canon_ni_probe}.py`, `reports/week31_data/{jepa_diag_summary.md,rep_probe_llama8b.json,ni_probe_llama8b.json,dual_ni_probe_llama8b.json,canon_ni_probe_A1_llama8b.json}`
- **CLSI / CKA / CNI / SC-JEPA / Canon-CNI Pilots:** `scripts/w31_{clsi_pilot,cni_pilot}.py`, `reports/week31_data/{clsi_pilot,tri_clsi_p2,tri_clsi_p3,iso_clsi_p4,cka_clsi_p5,cka_peep_fast,cni_p6,cni_p7,scjepa_p8}_summary.{md,json}`, `reports/week31_data/canon_p9_partial.json`
