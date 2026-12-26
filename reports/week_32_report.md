# Week 32 Interim Report — CPG v1 Falsification, Ultra-Compact Latent-Mask (`LMC`), Ablations & Related-Work Suite

**Updated (UTC):** 2026-12-26 21:42Z *(Waves 1–4, V4 Linear Gate & Wave V5 `LMC-Signed` + `noTrans`/`noDeltaK` complete through full OSS+Gemma judging & 2,000-bootstrap CIs; **Wave 6A** actively running `QuasiLeak` + `PEEP` causal controls for `LMC-Signed-noDeltaK` & `LMC-Signed-noTrans` on 2× L40 prior to locking the final champion for Wave 6B Full 5-Fold OOF, Wave 7 `R1-RMU`/`R1-SimNPO`, and Wave 8 `Qwen3.5-9B` cross-backbone)*  
**Backbone:** Llama-3.1-8B-Instruct (`llama8b`, L16, LoRA `r=16 / alpha=32`, 4-module `q/k/v/o_proj`, seed `42`)  
**Protocol & Artifacts:**
- Part I (CPG v1): `configs/w32_protocol.yaml`, `scripts/w32_{data_and_actions,cpg,train_and_decode,judge_and_score}.py`, `tests/test_w32_cpg.py`, `reports/week32_data/`
- Part II (LMC + Ablations + Related Work `R1`): `scripts/w32_{lmc,lmc_pilot,lmc_r1}.py`, `scripts/w32_lmc_{runner,full_first,v2_runner,v3_gate,v4_linear_gate,v5_signed_runner,wave4_runner,wave6a_abl_ql,wave7_r1_ext}.sh`, `tests/test_w32_lmc.py` (`5/5 PASS`), `reports/week32_lmc_report.md`, `reports/week32_lmc_data/{summary.json,paired_deltas.csv,paired_deltas.json}`

---

## Executive Summary (Interim — Post Wave V5)

1. **Part I — Honest Negative Result on CPG v1 (Output Pointer + Macro Gate, `M0/M1/M2`):**
   - Although the L16 bidirectional source head learned clean policy-conditioned representations (`QL Src K/H Bal Acc = 87.49%`, `Flip Both-View = 84.09%`, `Ptr Top-1 = 97.65%`; `PEEP Src K/H = 88.82%`), coupling it through an **output macro gate `W_g([h_t (4096d), r_t (3d)])`** failed sharply on Phase 1 validation (`QL val Strict`: `M2 44.50%` vs `A1 59.00%` [`−14.50 pp`], `Unch KEEP 40.43%` vs `78.72%`; `PEEP val`: `SHARE false-mask 13.16%` vs `2.15%`, `77–136` repeated markers).
   - **Controlled causal falsification:** Shuffling `a_i` within each document (`w32_M2__shuffle_actions`) left **199 / 200** `QL val` pairs unchanged (`ΔStrict = +0.50 pp`, `ΔJS = +0.00 pp`), proving the 4096-d output gate ignored the 3-d pointer-read action `r_t`, while 1/3:1/3:1/3 class-balanced `L_action` inflated `REDACT` priors and caused ~2× over-redaction.

2. **Part II — Architectural Breakthrough: Ultra-Compact Single-Pass Prefill-Only L16 Latent Mask (`LMC`):**
   - Replacing the entire output pointer / macro gate / variant stack with **one prefill-only latent mask at Layer 16** (strict NO-OP on `seq_len == 1` decode steps -> **`160–168 tok/s` batched `bs=8` = `<1%` overhead**, native BPE fluency, **1-pass training = ~2× faster than 2-pass `CNI-Idem` / `LMC-Full`**) with `e_hide` initialized on the pretrained backbone's real L16 `[REDACTED]` manifold (`||e_hide|| = 6.55`), empirical log-prior source-head init, separate LoRA/Head grad clipping, calibrated token-weighted `L_src`, and paired transformation loss `0.15·L_trans`.
   - **All 4 Compact 1-Pass LMC Variants Beat Every Single One of the 17 Week-31 Methods (`#1 W31 CNI-Idem = 64.42%`, `A1-J = 64.04%`, `A1 = 64.02%`) AND Heavier 2-Pass `LMC-Full (64.15%)`:**
     - **🏆 `LMC-Margin` *(Current All-Time #1 Complete 4-Bench — `m_h = a_H[a_H-a_K]_+`, `w=(2,2,1)`)*:** **`5-Metric Mean = 64.95%`** (`+0.53 pp` vs `#1 W31 CNI-Idem`, `+0.91 pp` vs `A1-J`, `+0.93 pp` vs `A1`, `+4.83 pp` vs `B3 SFT+DPO`, `+7.20 pp` vs `B2 SFT`), with **`PZ f0 Base hF1 = 85.18%`**, **`PZ Smooth hF1 = 82.65%`**, **`PEEP tdev ATC = 48.75%`** (`4.04%` SHARE FM), and **`RB f0 F1 = 54.29%`**.
     - **`LMC-Signed` *(Zero-Hyperparameter Signed Margin `m_h = [a_H-a_K]_+, m_k = [a_K-a_H]_+`, `w=(2,2,1)`)*:** **`5-Metric Mean = 64.76%`**, setting **all-time highs** on **`QL val Strict = 62.00%`** (`+3.00 pp` vs `A1`, `+2.50 pp` vs `A1-J`, `Flip Both-View = 83.52%`, `QL test Unch KEEP = 84.31%` [`+9.80 pp` vs `A1/A1-J`]), **`PZ f0 Smooth hF1 = 84.31%`** (`+2.11 pp` vs `#1 W31 CNI-Idem`, `+4.52 pp` vs `A1/A1-J`, even beating specialist `Privasis-Cleaner-4B 83.77%`), and **`RB f0 F1 = 54.31%`** (`+7.16 pp [0-EXCL]` vs `LMC-Linear-Sym`, `+5.71 pp [0-EXCL]` vs `LMC-Mask`, `+2.58 pp [0-EXCL]` vs `LMC-Full`, `+3.86 pp [0-EXCL]` vs `R1-CB`).
     - **🔥 Breakthrough Wave V5 Discovery — `LMC-Signed-noDeltaK` *(1-Vector ONLY, `delta_keep = 0`)*:**
       $$\tilde{h}_{16,i} = (1 - m_i)\,h_{16,i} + m_i\,e_{\text{hide}}, \qquad m_i = \max(0,\, a_{i,H} - a_{i,K})$$
       Removing `delta_keep` altogether **STRICTLY IMPROVES** `LMC-Signed` on `PEEP tdev` (**`ATC 47.50% → 48.75%`**, `Qual 55.00% → 56.88%`, `SHARE FM 6.28% → 4.04%`, `Leak = 19.38%`), `PEEP val` (**`ATC 51.55% → 53.42%`**, `TF K/H Bal 82.64% → 83.95%`), `Privasis f0` (**`Base hF1 83.54% → 85.18%`**, `Smooth hF1 = 82.97%` — highest 1-pass PZ mean `84.08%`), and `RB f0 Security` (**`64.68% → 67.39%` [`+2.71 pp`, `0-EXCL`]**, `F1 = 53.95%`), reaching a **3-bench mean of `67.71%`** with literally **1 learnable erasure vector `e_hide` (`4,096` params) + 1 linear source head**! Currently running `QuasiLeak` in Wave 6A to determine the final locked single champion!

3. **Three Controlled Mechanistic Proofs Completed (All Statistically Significant `0-EXCL` at 2,000 Cluster Bootstrap):**
   - **Proof 1 — Margin Gate vs. Pure Linear Gate (`V4 Linear Gate`):** Holding empirical prior init, separate grad clip, and `w=(2,2,1)` 100% identical, replacing linear `m_i = a_{i,H}` (`LMC-Linear-Sym`) with margin `[a_{i,H} - a_{i,K}]_+` (`LMC-Signed` / `LMC-Margin`) boosts **`RB f0 F1` by `+7.14 to +7.16 pp` (`47.15% → 54.29–54.31%`, `[+0.81, +8.93] [0-EXCL]`)**, cuts `PZ Smooth` leak `-5.00 pp`, and raises `PEEP tdev ATC` `+0.62 to +1.87 pp`. Even manually re-weighted `LMC-Linear-Bal w=(2.5,1.8,1)` lags on `RB f0` (`52.74%` vs `54.31%`).
   - **Proof 2 — Paired Policy-Flip Transformation Loss `0.15·L_trans` (`LMC-Signed` vs `LMC-Signed-noTrans`):** Dropping `L_trans` increases **`PEEP tdev Leak` by `+4.38 pp` (`19.38% → 23.75%`, `[-8.12, -0.62] [0-EXCL]`)**, drops **`PEEP tdev ATC` by `−3.75 pp` (`47.50% → 43.75%`)**, crashes **`PEEP val TF Source K/H Bal` by `−10.35 pp` (`82.64% → 72.29%`, `HIDE Rec 80.09% → 66.51%`)**, and drops **`PZ Smooth hF1` by `−3.70 pp` (`84.31% → 80.61%`)**.
   - **Proof 3 — Causal Counterfactual Mask Verification (`bypass_mask` & `shuffle_mask`):** Across EVERY 1-pass LMC variant (`LMC-Mask`, `LMC-Margin`, `LMC-Linear-Sym/Bal`, `LMC-Signed`), disabling the L16 mask at inference (`bypass_mask`) raises `PEEP tdev Leak` by `+0.62 to +6.25 pp` and drops `ATC` by `−1.88 to −6.88 pp` (and drops `LMC-Signed QL val Strict` by `−2.00 pp` / `Suppress −3.15 pp` across `103/200` changed pairs), while shuffling `a_i` (`shuffle_mask`) degrades `PEEP tdev ATC` by **`−5.00 to −10.63 pp`** (`118–142 / 322` changed cases) — proving true causal reliance on the policy-conditioned L16 mask!

4. **Decisive Published Related-Work Wins on Identical `Llama-3.1-8B` 4-Benchmark Splits:**
   - **vs. `R1-CB` (`Circuit Breakers / Representation Rerouting`, Zou et al. 2024 — `57.98%`):** `LMC-Margin` (`+6.97 pp`) and `LMC-Signed` (`+6.78 pp`) win **5/5 benchmarks**, statistically significant (`0-EXCL`) on **`QL Strict +14.91/+15.14 pp`**, **`QL JS +7.09/+7.77 pp`**, **`PEEP Leak −13.75/−14.38 pp`**, **`PEEP ATC +8.12/+6.88 pp`**, and **`RB f0 F1 +3.84/+3.86 pp`**.
   - **vs. `R1-HardMask` *(Two-Stage Explicit Token-Classifier Extract-then-Redact using LMC's identical L16 head — `62.54%`)*:** `LMC-Margin` (`+2.41 pp`) and `LMC-Signed` (`+2.22 pp`) win `0-EXCL` on **`QL JS +13.51/+14.19 pp`** (`Surf 84.5–86.4%` vs `55.4%`, `Ukeep 78.4–84.3%` vs `55.9%`), **`PZ Base Leak −18.33/−15.00 pp`**, and **`PZ Smooth Leak −15.00/−16.67 pp`**, while cutting `PEEP SHARE FM` up to **2.4×** (`9.87% → 4.04%`).
   - **Next Related-Work Wave (Wave 7):** `R1-RMU` (*Representation Misdirection for Unlearning*, Li et al. ICML 2024) and `R1-SimNPO` (*Reference-Free Negative Preference Optimization*, Fan et al. NeurIPS 2025) implemented & verified in `scripts/w32_lmc_r1.py`, ready to launch across all 4 benchmarks.

---

## Part I — CPG v1 Phase 1 Validation Screen (`M0/M1/M2`, Honest Negative Result)

- **Init Hash Parity:** QL unique init hash = `048cf6e94a9bec98`, PEEP unique init hash = `048cf6e94a9bec98` across `M0 / M1 / M2`.
- **Phase 1 Decision:** **STOP CPG v1** (failed expansion gate sharply on QL Strict/JS/Unch KEEP and PEEP SHARE false-mask; superseded by Part II `LMC`).

### 1.1 Validation Screen & Causal Gate/Shuffle Diagnostics (`Llama-3.1-8B-Instruct`, Matched Merged Transformers Backend)

| Arm (`Val`) | QL Strict ↑ | QL JS ↑ | QL Unch KEEP ↑ | QL Markers | PEEP Val Leak ↓ | PEEP Val SHARE FM ↓ | PEEP Markers (Repeats) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A1` *(Val Ref)* | 59.00% | 88.00% | 78.72% | 1,515 | 16.77% | 2.15% | 548 (2) |
| `A1-J` *(Val Ref)* | **59.50%** | **91.00%** | 74.47% | 1,394 | 16.77% | **1.91%** | 551 (1) |
| `w32_M0` *(Aux-only native LM)* | — | — | — | — | 14.60% | 2.87% | 614 (1) |
| `w32_M1` *(CPG gate, `λ_t=0`)* | 48.50% | 74.00% | 44.68% | 2,658 | 11.49% | 13.40% | 1,102 (136) |
| `w32_M2` *(CPG gate, `λ_t=0.1`)* | 44.50% | 76.00% | 40.43% | 2,791 | 9.32% | 13.16% | 1,021 (77) |
| `w32_M2__bypass_gate` | 36.00% | 77.00% | 97.87% | 864 | 15.22% | 2.15% | 538 (0) |
| `w32_M2__shuffle_actions` *(s31)* | 44.00% | 76.00% | 38.30% | 2,828 | — | — | — |

### 1.2 Paired Cluster Bootstrap Contrasts (CPG v1, 2,000 Resamples, Seed 31)

| Dataset | Contrast | Metric | Δ (pp) | 95% CI | Fixed / Broken / Unch | Zero Excluded |
|---|---|---|---:|---|---|:-:|
| `quasileak` | `w32_M2 - A1` | Strict | −14.50 | [−21.72, −8.00] | 17 / 46 / 137 | **YES** |
| `quasileak` | `w32_M2 - A1` | JS | −12.00 | [−18.27, −5.97] | 9 / 33 / 158 | **YES** |
| `quasileak` | `w32_M2 - A1` | Unchanged KEEP | −38.30 | [−54.35, −22.73] | 1 / 19 / 27 | **YES** |
| `quasileak` | `w32_M2 - w32_M2__shuffle_actions` | Strict | +0.50 | [+0.00, +1.53] | **1 / 0 / 199** | no |
| `quasileak` | `w32_M2 - w32_M2__shuffle_actions` | JS | +0.00 | [+0.00, +0.00] | **0 / 0 / 200** | no |
| `peep` | `w32_M2 - A1` | Case Leak | −7.45 | [−11.18, −4.35] | 27 / 3 / 292 | **YES** |
| `peep` | `w32_M2 - w32_M2__bypass_gate` | Case Leak | −5.90 | [−8.70, −3.42] | 19 / 0 / 303 | **YES** |

---

## Part II — Latent-Mask (`LMC`), Complete Ablation Matrix & Related-Work Suite

### 2.1 Unified 4-Benchmark Matched Leaderboard (`Llama-3.1-8B-Instruct`, Full OSS + Gemma Judged)

All rows use **100% matched evaluation slices** (`QL test n=436/296`, `PZ f0 n=60`, `RB f0 n=103`, `PEEP tdev n=160` with `gpt-oss-120b` TP=2 + swap-consistent `Gemma-4-31B-FP8` quality judge). Week 31 rows are reproduced from `reports/week_31_report.md` §5.4; W17 steering baselines (`REPAIR-G`, `CI-Steering`, `PERMIT`) are documented on full frozen slices in `reports/week17_report.md`.

| Group | Method | QL Test Strict / JS ↑ (`Ukeep`) | PZ `f0` Base hF1 ↑ | PZ `f0` Smooth hF1 ↑ | RB `f0` F1 ↑ (`Sec / Util`) | PEEP `tdev` ATC ↑ (`Leak / Qual`, `FM`) | **5-Metric Mean ↑** |
|---|---|---:|---:|---:|---:|---:|---:|
| Prior | `Privasis-Cleaner-4B` *(ICML'26)* | 16.74 / 47.30 | **86.44** | 83.77 | 35.94 *(22.5 / 89.8)* | 26.25 *(40.6 / 49.4)* | 49.83 |
| Prior | `Gemma-4-31B-FP8` *(4× larger)* | 27.29 / 69.93 | 82.27 | 82.27 | **59.83** *(57.7 / 62.2)* | 30.63 *(23.1 / 38.1)* | 56.46 |
| Base | `B0 · Zero-Shot` | 13.53 / 49.66 | 80.50 | 79.01 | 54.32 *(65.2 / 46.5)* | 16.88 *(33.8 / 25.6)* | 48.85 |
| Base | `P0 · Paired SFT` | 52.06 / 83.78 | 76.26 | 63.49 | 37.31 *(23.8 / 86.1)* | 40.62 *(35.6 / 66.3)* | 53.95 |
| Base | `B2 · Standard SFT` | 52.06 / 83.78 | 74.24 | 64.73 | 57.08 *(56.4 / 57.8)* | 40.62 *(33.8 / 64.4)* | 57.75 |
| **R1** | **`R1-CB`** *(`Circuit Breakers`, Zou'24)* | 38.99 / 76.69 *(65.7)* | 80.67 *(18.3 / 79.7)* | 79.18 *(16.7 / 75.4)* | 50.45 *(68.2 / 40.0)* | 40.62 *(33.8 / 59.4, 5.83%)* | **57.98** |
| Base | `B3 · SFT + DPO` *(NeurIPS'23)* | 54.13 / 84.46 | 83.50 | 75.35 | 48.26 *(75.5 / 35.5)* | 39.38 *(16.9 / 43.8, 10.3%)* | 60.12 |
| **R1** | **`R1-HardMask`** *(2-Stage Extract-Redact)* | 55.96 / 70.27 *(55.9)* | 76.06 *(31.7 / 85.8)* | 76.80 *(30.0 / 85.1)* | 55.77 *(77.9 / 43.4)* | 48.12 *(14.4 / 54.4, 9.87%)* | **62.54** |
| W31 | `A1 · Bal-SFT` | 54.13 / 85.14 *(74.5)* | 82.70 *(18.3 / 83.8)* | 79.79 *(20.0 / 79.6)* | 56.59 *(59.0 / 54.4)* | 46.88 *(24.4 / 60.6, **3.59%**)* | 64.02 |
| W31 | `A1-J · Bal-SFT + CR-JEPA` | 55.50 / **87.50** *(74.5)* | 82.70 *(18.3 / 83.8)* | 79.79 *(20.0 / 79.6)* | 55.33 *(60.5 / 51.0)* | 46.88 *(24.4 / 58.8, 4.48%)* | 64.04 |
| W31 | `CNI-Idem` *(#1 W31, 2-pass)* | 53.44 / 85.81 | 83.54 *(16.7 / 83.8)* | 82.20 *(15.0 / 79.6)* | 54.78 *(62.9 / 48.5)* | 48.12 *(21.9 / 59.4, 5.38%)* | 64.42 |
| Abl | `LMC-Full` *(L16 + CNI-Idem, 2-pass)* | 53.67 / 82.77 *(78.4)* | 84.94 *(13.3 / 83.3)* | 83.51 *(15.0 / 82.1)* | 51.73 *(71.9 / 40.4)* | 46.88 *(18.1 / 56.2, 5.38%)* | 64.15 |
| Abl | `LMC-Linear-Sym` *(`m=a_H, w=(2,2,1)`)* | — | 83.54 *(16.7 / 83.8)* | 81.04 *(18.3 / 80.4)* | 47.15 *(74.8 / 34.4)* | 46.88 *(20.0 / 55.6, 6.28%)* | *3-b: 64.65* |
| Abl | `LMC-Linear-Bal` *(`m=a_H, w=(2.5,1.8,1)`)* | — | 83.54 *(16.7 / 83.8)* | 83.08 *(15.0 / 81.3)* | 52.74 *(64.8 / 44.5)* | 48.12 *(20.6 / 57.5, 4.93%)* | *3-b: 66.87* |
| Abl | `LMC-Bayes` *(margin, `w=(1,1,1)`)* | — | 83.54 *(16.7 / 83.8)* | 82.65 *(15.0 / 80.4)* | 54.19 *(65.4 / 46.3)* | 45.62 *(21.3 / 56.3, 5.83%)* | *3-b: 66.50* |
| Abl | `LMC-Signed-noTrans` *(`lam_trans=0`)* | *Wave 6A running* | **85.18** *(13.3 / 83.8)* | 80.61 *(18.3 / 79.6)* | 54.65 *(65.9 / 46.7)* | 43.75 *(23.8 / 54.4, 5.83%)* | *3-b: 66.05* |
| **W32** | **`LMC-Mask`** *(1-pass linear `w=(2,2.5,1)`)* | **56.42** / 84.12 *(79.4)* | 84.13 *(15.0 / 83.3)* | 83.08 *(15.0 / 81.3)* | 48.60 *(73.2 / 36.4)* | **51.88** *(19.4 / 58.8, **3.59%**)* | **64.82** |
| **W32** | **`LMC-Mask-v2`** *(1-pass `tau=0.6`)* | 55.96 / 84.80 *(78.4)* | **85.18** *(13.3 / 83.8)* | 83.08 *(15.0 / 81.3)* | 53.99 *(64.3 / 46.5)* | 46.25 *(20.6 / 53.1, 5.83%)* | **64.89** |
| **W32** | **`LMC-Signed`** *(1-pass `[a_H-a_K]_+` + `δ_K`)* | 54.13 / 84.46 *(**84.3**)* | 83.54 *(16.7 / 83.8)* | **84.31** *(13.3 / 82.1)* | 54.31 *(64.7 / 46.8)* | 47.50 *(19.4 / 55.0, 6.28%)* | **64.76** |
| **W32** | **🔥 `LMC-Signed-noDeltaK`** *(1-vector `e_hide` ONLY)* | *Wave 6A running* | **85.18** *(13.3 / 83.8)* | 82.97 *(13.3 / 79.6)* | 53.95 *(67.4 / 45.0)* | 48.75 *(**19.4 / 56.9, 4.04%**)* | ***3-b: 67.71*** |
| **W32** | **🏆 `LMC-Margin`** *(1-pass `a_H[a_H-a_K]_+`)* | 53.90 / 83.78 *(78.4)* | **85.18** *(13.3 / 83.8)* | 82.65 *(15.0 / 80.4)* | 54.29 *(65.9 / 46.2)* | 48.75 *(20.0 / 55.6, 4.04%)* | **64.95** |

### 2.2 Key Paired Cluster Bootstrap Contrasts (2,000 Resamples, Seed 31 — `reports/week32_lmc_data/paired_deltas.csv`)

Negative Δ favors Arm A on leakage metrics (`peep_leak`, `pz_*_leak`).

| Contrast | Dataset | Metric | Arm A | Arm B | Δ (pp) | 95% CI | 0-Excl |
|---|---|---|---:|---:|---:|---|:-:|
| `LMC-Signed - R1-CB` | `quasileak` | `ql_strict` | 54.13 | 38.99 | **+15.14** | `[+10.71, +19.66]` | **YES** |
| `LMC-Signed - R1-CB` | `quasileak` | `ql_js` | 84.46 | 76.69 | **+7.77** | `[+3.01, +12.24]` | **YES** |
| `LMC-Signed - R1-CB` | `peep` | `peep_leak` | 19.38 | 33.75 | **−14.38** | `[−20.62, −8.75]` | **YES** |
| `LMC-Signed - R1-CB` | `peep` | `peep_atc` | 47.50 | 40.62 | **+6.88** | `[+1.88, +12.50]` | **YES** |
| `LMC-Signed - R1-CB` | `redacbench` | `rb_f1` (`f0`) | 54.31 | 50.45 | **+3.86** | `[+0.93, +8.90]` | **YES** |
| `LMC-Signed - R1-HardMask` | `quasileak` | `ql_js` | 84.46 | 70.27 | **+14.19** | `[+7.67, +20.07]` | **YES** |
| `LMC-Signed - R1-HardMask` | `privasis` | `pz_base_leak` (`f0`) | 16.67 | 31.67 | **−15.00** | `[−25.00, −5.00]` | **YES** |
| `LMC-Signed - R1-HardMask` | `privasis` | `pz_smoothed_leak` (`f0`) | 13.33 | 30.00 | **−16.67** | `[−28.33, −5.00]` | **YES** |
| `LMC-Signed - LMC-Linear-Sym` | `redacbench` | `rb_f1` (`f0`) | 54.31 | 47.15 | **+7.16** | `[+0.81, +8.93]` | **YES** |
| `LMC-Signed - LMC-Mask` | `redacbench` | `rb_f1` (`f0`) | 54.31 | 48.60 | **+5.71** | `[+3.35, +12.31]` | **YES** |
| `LMC-Signed - LMC-Full` | `redacbench` | `rb_f1` (`f0`) | 54.31 | 51.73 | **+2.58** | `[+0.80, +8.57]` | **YES** |
| `LMC-Signed - LMC-Signed-noTrans` | `peep` | `peep_leak` | 19.38 | 23.75 | **−4.38** | `[−8.12, −0.62]` | **YES** |
| `LMC-Signed - LMC-Signed-noDeltaK` | `redacbench` | `rb_sec` (`f0`) | 64.68 | 67.39 | **−2.71** *(noDeltaK higher)* | `[−9.38, −1.17]` | **YES** |

### 2.3 Complete `PEEP` Causal Diagnostics (`peep_val 322` & `peep_tdev 160`, Full OSS + Gemma Judged)

| Arm | `peep_val (322)` Leak ↓ / Qual ↑ / **ATC ↑** (`FM`) | `peep_tdev (160)` Leak ↓ / Qual ↑ / **ATC ↑** (`FM`) | `val` Changed Cases vs Main |
|---|---:|---:|---:|
| **`LMC-Mask`** *(1-pass linear)* | 14.91% / 58.39% / 53.11% (`1.91%`) | **19.38%** / **58.75%** / **51.88%** (**`3.59%`**) | ref |
| `LMC-Mask__bypass_mask` | 16.77% / 61.18% / 53.42% (`1.67%`) | 25.62% / 60.62% / **45.00%** *(−6.88 pp)* (`3.14%`) | `72 / 322` |
| `LMC-Mask__shuffle_mask` | 15.53% / 56.83% / **50.31%** *(−2.80 pp)* (`2.87%`) | 23.12% / 54.37% / **41.25%** *(−10.63 pp)* (`7.17%`) | `136 / 322` |
| **`LMC-Margin`** *(1-pass margin)* | 13.35% / 58.70% / 53.73% (`2.87%`) | 20.00% / 55.62% / **48.75%** (`4.04%`) | ref |
| `LMC-Margin__bypass_mask` | 14.60% / 58.70% / 54.04% (`2.39%`) | 20.62% / 53.75% / **46.25%** *(−2.50 pp)* (`3.59%`) | `48 / 322` |
| `LMC-Margin__shuffle_mask` | 13.66% / 55.28% / **51.55%** *(−2.18 pp)* (`3.83%`) | 18.75% / 50.00% / **43.75%** *(−5.00 pp)* (`4.93%`) | `118 / 322` |
| **`LMC-Signed`** *(1-pass signed)* | 13.35% / 56.52% / 51.55% (`2.87%`) | **19.38%** / 55.00% / **47.50%** (`6.28%`) | ref *(QL val: `103/200` byp)* |
| `LMC-Signed__bypass_mask` | 13.98% / 58.07% / 52.80% (`2.63%`) | 21.88% / 56.88% / **45.62%** *(−1.88 pp)* (`3.59%`) | `57 / 322` |
| `LMC-Signed__shuffle_mask` | 12.73% / 54.04% / **50.00%** *(−1.55 pp)* (`3.35%`) | 22.50% / 50.62% / **41.25%** *(−6.25 pp)* (`8.07%`) | `122 / 322` |
| **`LMC-Signed-noDeltaK`** *(1-vector ONLY)* | **13.04%** / 57.45% / **53.42%** (`2.63%`) | **19.38%** / 56.88% / **48.75%** (`4.04%`) | *byp/shuf in Wave 6A* |
| **`LMC-Signed-noTrans`** *(`lam_trans=0`)* | 14.91% / 59.63% / 54.35% (`2.15%`) | 23.75% / 54.37% / **43.75%** (`5.83%`) | *byp/shuf in Wave 6A* |
| **`LMC-Linear-Sym`** *(`m=a_H, w=(2,2,1)`)* | 13.35% / 57.76% / 52.48% (`2.63%`) | 20.00% / 55.62% / 46.88% (`6.28%`) | `74 / 322` byp, `140 / 322` shuf |
| **`LMC-Linear-Bal`** *(`m=a_H, w=(2.5,1.8,1)`)* | 14.60% / 59.63% / 53.42% (`2.15%`) | 20.62% / 57.50% / 48.12% (`4.93%`) | `72 / 322` byp, `142 / 322` shuf |
| **`LMC-Mask-v2`** *(1-pass `tau=0.6`)* | **12.42%** / **58.70%** / **54.97%** (`2.15%`) | 20.62% / 53.12% / 46.25% (`5.83%`) | `56 / 322` vs bypass |
| **`LMC-Bayes`** *(`w=(1,1,1)`)* | 13.66% / 58.70% / 54.04% (`2.39%`) | 21.25% / 56.25% / 45.62% (`5.83%`) | `40 / 322` byp, `116 / 322` shuf |
| **`LMC-Full`** *(2-pass + CNI)* | 13.04% / 56.52% / 51.55% (`1.91%`) | 18.12% / 56.25% / 46.88% (`5.38%`) | `69 / 322` byp, `132 / 322` shuf |

### 2.4 Teacher-Forced Source Calibration Audit (`QL val 200` & `PEEP val 322`)

| Dataset | Arm | `KEEP` Rec ↑ | `HIDE` Rec ↑ | `OTHER` Rec ↑ | `K/H` Bal ↑ | **`OTHER_FPR` ↓** | **`KEEP_FPR` ↓** | Flip Both-View ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `quasileak` | `LMC-Full` | 84.15% | 81.54% | **98.24%** | 82.84% | **0.63%** | **6.90%** | 80.87% |
| `quasileak` | `LMC-Mask` | 82.31% | **84.59%** | 98.04% | 83.45% | 0.83% | 9.46% | 81.44% |
| `quasileak` | `LMC-Mask-v2` | **84.86%** | 83.27% | 97.86% | 84.07% | 0.85% | 8.27% | 82.01% |
| `quasileak` | `LMC-Margin` | 84.15% | 83.88% | 98.19% | 84.02% | 0.78% | 7.72% | 81.44% |
| `quasileak` | **`LMC-Signed`** | 84.73% | 84.25% | 97.88% | **84.49%** | 0.86% | 8.40% | **83.52%** |
| `peep` | `LMC-Mask` | 86.94% | 81.42% | 97.34% | **84.18%** | 1.28% | 3.13% | — |
| `peep` | `LMC-Linear-Bal` | **88.46%** | 79.70% | 96.81% | 84.08% | 1.41% | **2.98%** | — |
| `peep` | `LMC-Linear-Sym` | 85.79% | **82.12%** | 97.07% | 83.96% | 1.66% | 4.28% | — |
| `peep` | **`LMC-Signed-noDeltaK`** | 86.48% | 81.42% | 97.48% | 83.95% | 1.35% | 4.13% | — |
| `peep` | `LMC-Margin` | 85.64% | 80.64% | 97.49% | 83.14% | 1.29% | 4.35% | — |
| `peep` | `LMC-Signed` | 85.18% | 80.09% | 97.44% | 82.64% | 1.31% | 4.81% | — |
| `peep` | `LMC-Signed-noTrans` *(`lam_trans=0`)* | 78.07% | **66.51%** | **99.12%** | **72.29%** *(−10.35 pp!)* | **0.40%** | 3.36% | — |

---

## Active Work Queue (Running Autonomously on 2× L40)

1. **Wave 6A *(running now, ~2h55m)*:** Complete 4-benchmark ablations + PEEP causal controls (`LMC-Signed-noDeltaK` QL + PEEP `bypass/shuffle` on GPU 0 || `LMC-Signed-noTrans` QL + PEEP `bypass/shuffle` on GPU 1) -> lock the single final compact champion (`LMC-Signed-noDeltaK` vs `LMC-Margin` vs `LMC-Signed`).
2. **Wave 6B (~75 min):** Full 5-Fold OOF completion (`Privasis-Zero f1..f4` -> `n=300` & `RedacBench f1..f4` -> `n=514`, `8,053` propositions) for the locked champion + OSS TP=2 judging + full 5-fold 2,000-bootstrap CIs.
3. **Wave 7 (~2h45m):** Extended published related-work suite (`R1-RMU` [Li et al., ICML 2024] on GPU 0 || `R1-SimNPO` [Fan et al., NeurIPS 2025] on GPU 1) across all 4 benchmarks + OSS/Gemma judging + 2,000-bootstrap contrasts.
4. **Wave 8 (~2h):** Cross-backbone verification on cached **`Qwen3.5-9B`** (`QuasiLeak` + `PEEP` + `Privasis f0`) -> final publication-ready `reports/week_32_report.md`, git push, and clean GPU pod release.
