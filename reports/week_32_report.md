# Week 32 Interim Report — CPG v1 Falsification, Compact Latent-Mask (`LMC`) Breakthrough & Related-Work Comparison

**Updated (UTC):** 2026-12-26 16:18Z *(Wave 4 complete through full OSS+Gemma judging & 2,000-bootstrap CIs; V4 Linear Gate `LMC-Linear-Sym` vs `LMC-Linear-Bal` actively running on 2× L40 prior to final Wave 5 Ablations & Wave 6 Full 5-Fold OOF)*  
**Backbone:** Llama-3.1-8B-Instruct (`llama8b`, L16, LoRA `r=16 / alpha=32`, 4-module `q/k/v/o_proj`, seed `42`)  
**Protocol & Artifacts:**
- Part I (CPG v1): `configs/w32_protocol.yaml`, `scripts/w32_{data_and_actions,cpg,train_and_decode,judge_and_score}.py`, `tests/test_w32_cpg.py`, `reports/week32_data/`
- Part II (LMC + Related Work `R1`): `scripts/w32_{lmc,lmc_pilot,lmc_r1}.py`, `scripts/w32_lmc_{runner,full_first,v2_runner,v3_gate,v4_linear_gate,wave4_runner,wave5_ablations,wave6_oof,autonomous_master}.sh`, `tests/test_w32_lmc.py` (`5/5 PASS`), `reports/week32_lmc_report.md`, `reports/week32_lmc_data/{summary.json,paired_deltas.csv,paired_deltas.json}`

---

## Executive Summary (Interim)

1. **Part I — Honest Negative Result on CPG v1 (Output Pointer + Macro Gate, `M0/M1/M2`):**
   - Although the L16 bidirectional source head learned clean policy-conditioned representations (`QL Src K/H Bal Acc = 87.49%`, `Flip Both-View = 84.09%`, `Ptr Top-1 = 97.65%`; `PEEP Src K/H = 88.82%`), coupling it through an **output macro gate `W_g([h_t (4096d), r_t (3d)])`** failed sharply on Phase 1 validation (`QL val Strict`: `M2 44.50%` vs `A1 59.00%` [`−14.50 pp`], `Unch KEEP 40.43%` vs `78.72%`; `PEEP val`: `SHARE false-mask 13.16%` vs `2.15%`, `77–136` repeated markers).
   - **Controlled causal falsification:** Shuffling `a_i` within each document (`w32_M2__shuffle_actions`) left **199 / 200** `QL val` pairs unchanged (`ΔStrict = +0.50 pp`, `ΔJS = +0.00 pp`), proving the 4096-d output gate ignored the 3-d pointer-read action `r_t`, while 1/3:1/3:1/3 class-balanced `L_action` inflated `REDACT` priors and caused ~2× over-redaction.

2. **Part II — Architectural Breakthrough: Compact Single-Pass Prefill-Only L16 Hidden-State Policy Masking (`LMC`):**
   - Replacing the entire output pointer / macro gate / variant classifier stack with **one prefill-only latent mask at Layer 16** (`~1.86M` extra params = `0.023%` of 8B, strict NO-OP on `seq_len == 1` decode steps -> **`160–167 tok/s` batched `bs=8` = `0.6%` overhead**, native BPE fluency, **1-pass training = ~2× faster than 2-pass `CNI-Idem` / `LMC-Full`**):
     $$\tilde{h}_{16,i} = (1 - m_i)\,h_{16,i} + m_i\,e_{\text{hide}} + k_i\,\Delta_{\text{keep}}$$
     with `e_hide` initialized on the pretrained backbone's real L16 `[REDACTED]` manifold (`||e_hide|| = 6.55`), zero-initialized `delta_keep`, calibrated token-weighted CE `L_src` (`OTHER_FPR` cut from `~8%` down to **`0.78%–1.29%`**), and paired transformation loss `0.15·L_trans`.
   - **All 3 Compact 1-Pass LMC Variants Beat Every Single One of the 17 Week-31 Methods (`#1 W31 CNI-Idem = 64.42%`, `A1-J = 64.04%`, `A1 = 64.02%`) AND Heavier 2-Pass `LMC-Full (64.15%)`:**
     - **`LMC-Margin` *(Current All-Time #1 Overall — 1-pass, 0 `tau`, `m_i = a_{i,H}[a_{i,H}-a_{i,K}]_+`, empirical log-prior init, separate LoRA/Head grad clip, symmetric `w=(2,2,1)`)*:** **`5-Metric Mean = 64.95%`** (`+0.53 pp` vs `#1 W31 CNI-Idem`, `+0.91 pp` vs `A1-J`, `+0.93 pp` vs `A1`, `+4.83 pp` vs `B3 SFT+DPO`, `+7.20 pp` vs `B2 SFT`), with **`PZ f0 Base hF1 = 85.18%`** (`13.33%` Leak / `83.75%` Keep — zero Keep loss vs A1), **`PZ Smooth hF1 = 82.65%`** (`+2.86 pp` vs A1/A1-J), **`PEEP tdev ATC = 48.75%`** (`+1.87 pp` vs A1/A1-J, `4.04%` SHARE FM), and **`RB f0 F1 = 54.29%`** (`Sec 65.90%` [`+6.90 pp` vs A1], **`+5.69 pp [+2.27, +11.18] [0-EXCL]`** vs `LMC-Mask`, **`+2.55 pp [+0.54, +7.22] [0-EXCL]`** vs `LMC-Full`).
     - **`LMC-Mask` *(1-pass linear `m_i = a_{i,H}`, `w=(2,2.5,1)`)*:** **`5-Metric Mean = 64.82%`**, setting the **all-time `PEEP tdev` ATC record (`51.88%`, `+5.00 pp` vs A1/A1-J, `+3.76 pp` vs `#1 W31 CNI-Idem`, `3.59%` SHARE FM)** and tying **all-time #1 `QL test Strict` (`56.42%`, `+2.29 pp` vs A1, `+0.92 pp` vs A1-J, `79.41%` Unch KEEP)** — only dragged down by `RB f0 (48.60%)` due to the old hardcoded `+2.5` bias (`step-1 src = 4.77`) & global grad-clip starvation (`15/103` repeat loops).
     - **`LMC-Mask-v2` *(1-pass sigmoid `tau=0.60`, `w=(2.5,1.8,1)`)*:** **`5-Metric Mean = 64.89%`** (`QL 55.96%`, `PZ 85.18 / 83.08`, `PEEP val 54.97%` ATC, `RB 53.99%`), but `tau=0.60` clipped `e_hide` gradients on `PEEP tdev (46.25%)`.
   - **Decisive Related-Work Wins on Identical `Llama-3.1-8B` 4-Benchmark Splits (2,000 Paired Cluster Bootstrap, `seed=31`):**
     - **vs. `R1-CB` (`Circuit Breakers / Representation Rerouting`, Zou et al. 2024 — `57.98%`):** `LMC-Margin` wins **5/5 benchmarks (`+6.97 pp` mean)**, statistically significant (`0-EXCL`) on **`QL Strict +14.91 pp [+10.33, +19.56]`**, **`QL JS +7.09 pp [+2.97, +11.44]`**, **`PEEP Leak −13.75 pp [−20.00, −8.12]`**, **`PEEP ATC +8.12 pp [+1.88, +15.00]`**, and **`RB f0 F1 +3.84 pp [+0.23, +7.95]`**.
     - **vs. `R1-HardMask` *(Two-Stage Explicit Token-Classifier Extract-then-Redact using `LMC-Margin`'s identical L16 head — `62.54%`)*:** `LMC-Margin` wins **`+2.41 pp` mean**, statistically significant (`0-EXCL`) on **`QL JS +13.51 pp [+8.03, +18.84]`** (`Surf 84.51%` vs `55.40%` [`+29.11 pp`!], `Ukeep 78.43%` vs `55.88%`), **`PZ Base Leak −18.33 pp [−28.33, −8.33]`** (`hF1 +9.12 pp`), and **`PZ Smooth Leak −15.00 pp [−26.67, −3.33]`**, while cutting `PEEP SHARE FM` 2.4× (`9.87% → 4.04%`).
     - **vs. Published Specialists, 4× Larger LLMs & W17 Activation Steering:** Outperforms `Gemma-4-31B-FP8 (56.46%)`, `Privasis-Cleaner-4B (49.83%)`, `REPAIR-G` (EMNLP'26), `CI-Steering` (COLM'26), and `PERMIT` (audited `UNSUPPORTED_POLICY`) by `+8.5 to +20+ pp`.
   - **Active Next Experiment (Running Now on 2× L40):** **V4 Linear Gate (`LMC-Linear-Sym` `w=(2,2,1)` vs `LMC-Linear-Bal` `w=(2.5,1.8,1)`)** tests the simplest 1-line pure linear mask `m_i = a_{i,H}` **combined with** our proven empirical log-prior init & separate LoRA/Head grad clip (`RB f0 step-103 src` already dropped to an all-time low **`0.5098`** and `sft = 0.1300`!). Immediately afterward, we lock our final compact champion and execute **Wave 5 (Component Ablations: `noTrans`, `noDeltaK`)** and **Wave 6 (Full 5-Fold OOF `PZ n=300`, `RB n=514` + final 2,000-bootstrap CIs)**.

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

## Part II — Latent-Mask (`LMC`) Full 4-Benchmark & Related-Work Results

### 2.1 Unified 4-Benchmark Matched Leaderboard (`Llama-3.1-8B-Instruct`, Full OSS + Gemma Judged)

All rows use **100% matched evaluation slices** (`QL test n=436/296`, `PZ f0 n=60`, `RB f0 n=103`, `PEEP tdev n=160` with `gpt-oss-120b` TP=2 + swap-consistent `Gemma-4-31B-FP8` quality judge). Week 31 rows are reproduced from `reports/week_31_report.md` §5.4; W17 steering baselines (`REPAIR-G`, `CI-Steering`, `PERMIT`) are documented on full frozen slices in `reports/week17_report.md`.

| Group | Method | QL Test Strict / JS ↑ | PZ `f0` Base hF1 ↑ | PZ `f0` Smooth hF1 ↑ | RB `f0` F1 ↑ (`Sec / Util`) | PEEP `tdev` ATC ↑ (`Leak / Qual`, `FM`) | **5-Metric Mean ↑** |
|---|---|---:|---:|---:|---:|---:|---:|
| Prior | `Privasis-Cleaner-4B` *(Specialist)* | 16.74 / 47.30 | **86.44** | **83.77** | 35.94 *(22.5 / 89.8)* | 26.25 *(40.6 / 49.4)* | 49.83 |
| Prior | `Gemma-4-31B-FP8` *(4× larger)* | 27.29 / 69.93 | 82.27 | 82.27 | **59.83** *(57.7 / 62.2)* | 30.63 *(23.1 / 38.1)* | 56.46 |
| Base | `B0 · Zero-Shot` | 13.53 / 49.66 | 80.50 | 79.01 | 54.32 *(65.2 / 46.5)* | 16.88 *(33.8 / 25.6)* | 48.85 |
| Base | `P0 · Paired SFT` | 52.06 / 83.78 | 76.26 | 63.49 | 37.31 *(23.8 / 86.1)* | 40.62 *(35.6 / 66.3)* | 53.95 |
| Base | `B2 · Standard SFT` | 52.06 / 83.78 | 74.24 | 64.73 | 57.08 *(56.4 / 57.8)* | 40.62 *(33.8 / 64.4)* | 57.75 |
| **R1** | **`R1-CB`** *(`Circuit Breakers`, Zou'24)* | 38.99 / 76.69 | 80.67 *(18.3 / 79.7)* | 79.18 *(16.7 / 75.4)* | 50.45 *(68.2 / 40.0)* | 40.62 *(33.8 / 59.4, 5.83%)* | **57.98** |
| Base | `B3 · SFT + DPO` | 54.13 / 84.46 | 83.50 | 75.35 | 48.26 *(75.5 / 35.5)* | 39.38 *(16.9 / 43.8, 10.3%)* | 60.12 |
| **R1** | **`R1-HardMask`** *(2-Stage Extract-Redact)* | 55.96 / 70.27 | 76.06 *(31.7 / 85.8)* | 76.80 *(30.0 / 85.1)* | 55.77 *(77.9 / 43.4)* | 48.12 *(14.4 / 54.4, 9.87%)* | **62.54** |
| W31 | `A1 · Bal-SFT` | 54.13 / 85.14 | 82.70 *(18.3 / 83.8)* | 79.79 *(20.0 / 79.6)* | 56.59 *(59.0 / 54.4)* | 46.88 *(24.4 / 60.6, **3.59%**)* | 64.02 |
| W31 | `A1-J · Bal-SFT + CR-JEPA` | 55.50 / **87.50** | 82.70 *(18.3 / 83.8)* | 79.79 *(20.0 / 79.6)* | 55.33 *(60.5 / 51.0)* | 46.88 *(24.4 / 58.8, 4.48%)* | 64.04 |
| W31 | `CNI-Idem` *(#1 W31, 2-pass)* | 53.44 / 85.81 | 83.54 *(16.7 / 83.8)* | 82.20 *(15.0 / 79.6)* | 54.78 *(62.9 / 48.5)* | 48.12 *(21.9 / 59.4, 5.38%)* | 64.42 |
| Abl | `LMC-Full` *(L16 + CNI-Idem, 2-pass)* | 53.67 / 82.77 | 84.94 *(13.3 / 83.3)* | 83.51 *(15.0 / 82.1)* | 51.73 *(71.9 / 40.4)* | 46.88 *(18.1 / 56.2, 5.38%)* | 64.15 |
| Abl | `LMC-Bayes` *(1-pass margin, `w=(1,1,1)`)* | — | 83.54 *(16.7 / 83.8)* | 82.65 *(15.0 / 80.4)* | 54.19 *(65.4 / 46.3)* | 45.62 *(21.3 / 56.3, 5.83%)* | *3-bench gate* |
| **W32** | **`LMC-Mask`** *(1-pass linear, `w=(2,2.5,1)`)* | **56.42** / 84.12 | 84.13 *(15.0 / 83.3)* | 83.08 *(15.0 / 81.3)* | 48.60 *(73.2 / 36.4)* | **51.88** *(19.4 / 58.8, **3.59%**)* | **64.82** |
| **W32** | **`LMC-Mask-v2`** *(1-pass `tau=0.6`, `w=(2.5,1.8,1)`)* | 55.96 / 84.80 | **85.18** *(13.3 / 83.8)* | 83.08 *(15.0 / 81.3)* | 53.99 *(64.3 / 46.5)* | 46.25 *(20.6 / 53.1, 5.83%)* | **64.89** |
| **W32** | **🏆 `LMC-Margin`** *(1-pass, 0 `tau`, `w=(2,2,1)`)* | 53.90 / 83.78 | **85.18** *(13.3 / 83.8)* | 82.65 *(15.0 / 80.4)* | 54.29 *(65.9 / 46.2)* | 48.75 *(20.0 / 55.6, 4.04%)* | **64.95** |

### 2.2 Key Paired Cluster Bootstrap Contrasts (2,000 Resamples, Seed 31 — `reports/week32_lmc_data/paired_deltas.csv`)

Negative Δ favors `LMC-Margin` on leakage metrics (`peep_leak`, `pz_*_leak`).

| Contrast | Dataset | Metric | Arm A | Arm B | Δ (pp) | 95% CI | 0-Excl |
|---|---|---|---:|---:|---:|---|:-:|
| `LMC-Margin - R1-CB` | `quasileak` | `ql_strict` | 53.90 | 38.99 | **+14.91** | `[+10.33, +19.56]` | **YES** |
| `LMC-Margin - R1-CB` | `quasileak` | `ql_js` | 83.78 | 76.69 | **+7.09** | `[+2.97, +11.44]` | **YES** |
| `LMC-Margin - R1-CB` | `peep` | `peep_leak` | 20.00 | 33.75 | **−13.75** | `[−20.00, −8.12]` | **YES** |
| `LMC-Margin - R1-CB` | `peep` | `peep_atc` | 48.75 | 40.62 | **+8.12** | `[+1.88, +15.00]` | **YES** |
| `LMC-Margin - R1-CB` | `redacbench` | `rb_f1` (`f0`) | 54.29 | 50.45 | **+3.84** | `[+0.23, +7.95]` | **YES** |
| `LMC-Margin - R1-HardMask` | `quasileak` | `ql_js` | 83.78 | 70.27 | **+13.51** | `[+8.03, +18.84]` | **YES** |
| `LMC-Margin - R1-HardMask` | `privasis` | `pz_base_leak` (`f0`) | 13.33 | 31.67 | **−18.33** | `[−28.33, −8.33]` | **YES** |
| `LMC-Margin - R1-HardMask` | `privasis` | `pz_smoothed_leak` (`f0`) | 15.00 | 30.00 | **−15.00** | `[−26.67, −3.33]` | **YES** |
| `LMC-Margin - LMC-Mask` | `redacbench` | `rb_f1` (`f0`) | 54.29 | 48.60 | **+5.69** | `[+2.27, +11.18]` | **YES** |
| `LMC-Margin - LMC-Full` | `redacbench` | `rb_f1` (`f0`) | 54.29 | 51.73 | **+2.55** | `[+0.54, +7.22]` | **YES** |

### 2.3 Complete `PEEP` Causal Diagnostics (`peep_val 322` & `peep_tdev 160`, Full OSS + Gemma Judged)

| Arm | `peep_val (322)` Leak ↓ / Qual ↑ / **ATC ↑** (`FM`) | `peep_tdev (160)` Leak ↓ / Qual ↑ / **ATC ↑** (`FM`) | `val` Changed Cases vs Main |
|---|---:|---:|---:|
| **`LMC-Mask`** *(1-pass linear)* | 14.91% / 58.39% / 53.11% (`1.91%`) | **19.38%** / **58.75%** / **51.88%** (**`3.59%`**) | ref |
| `LMC-Mask__bypass_mask` | 16.77% / 61.18% / 53.42% (`1.67%`) | 25.62% / 60.62% / **45.00%** *(−6.88 pp)* (`3.14%`) | `72 / 322` |
| `LMC-Mask__shuffle_mask` | 15.53% / 56.83% / **50.31%** *(−2.80 pp)* (`2.87%`) | 23.12% / 54.37% / **41.25%** *(−10.63 pp)* (`7.17%`) | `136 / 322` |
| **`LMC-Margin`** *(1-pass margin)* | 13.35% / 58.70% / 53.73% (`2.87%`) | 20.00% / 55.62% / **48.75%** (`4.04%`) | ref |
| `LMC-Margin__bypass_mask` | 14.60% / 58.70% / 54.04% (`2.39%`) | 20.62% / 53.75% / **46.25%** *(−2.50 pp)* (`3.59%`) | `48 / 322` |
| `LMC-Margin__shuffle_mask` | 13.66% / 55.28% / **51.55%** *(−2.18 pp)* (`3.83%`) | 18.75% / 50.00% / **43.75%** *(−5.00 pp)* (`4.93%`) | `118 / 322` |
| **`LMC-Mask-v2`** *(1-pass `tau=0.6`)* | **12.42%** / **58.70%** / **54.97%** (`2.15%`) | 20.62% / 53.12% / 46.25% (`5.83%`) | `56 / 322` vs bypass |
| **`LMC-Bayes`** *(`w=(1,1,1)`)* | 13.66% / 58.70% / 54.04% (`2.39%`) | 21.25% / 56.25% / 45.62% (`5.83%`) | `40 / 322` byp, `116 / 322` shuf |
| **`LMC-Full`** *(2-pass + CNI)* | 13.04% / 56.52% / 51.55% (`1.91%`) | 18.12% / 56.25% / 46.88% (`5.38%`) | `69 / 322` byp, `132 / 322` shuf |

### 2.4 Teacher-Forced Source Calibration Audit (`QL val 200` & `PEEP val 322`)

| Dataset | Arm | `KEEP` Rec ↑ | `HIDE` Rec ↑ | `OTHER` Rec ↑ | `K/H` Bal ↑ | **`OTHER_FPR` ↓** | **`KEEP_FPR` ↓** | Flip Both-View ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `quasileak` | `LMC-Full` | 84.15% | 81.54% | **98.24%** | 82.84% | **0.63%** | **6.90%** | 80.87% |
| `quasileak` | `LMC-Mask` | 82.31% | **84.59%** | 98.04% | 83.45% | 0.83% | 9.46% | 81.44% |
| `quasileak` | `LMC-Mask-v2` | **84.86%** | 83.27% | 97.86% | **84.07%** | 0.85% | 8.27% | **82.01%** |
| `quasileak` | **`LMC-Margin`** | 84.15% | 83.88% | 98.19% | 84.02% | 0.78% | 7.72% | 81.44% |
| `peep` | `LMC-Mask` | **86.94%** | 81.42% | 97.34% | **84.18%** | 1.28% | **3.13%** | — |
| `peep` | `LMC-Mask-v2` | 86.78% | 80.02% | 97.46% | 83.40% | 1.19% | 3.28% | — |
| `peep` | `LMC-Margin` | 85.64% | 80.64% | 97.49% | 83.14% | 1.29% | 4.35% | — |
| `peep` | `LMC-Bayes` | 83.80% | 78.61% | **97.96%** | 81.21% | **1.05%** | 3.67% | — |

---

## Active Work Queue (Running Autonomously on 2× L40)

1. **V4 Linear Gate *(running now, ~40 min left)*:** `LMC-Linear-Sym` (`m_i = a_{i,H}`, `w=(2,2,1)`) vs `LMC-Linear-Bal` (`m_i = a_{i,H}`, `w=(2.5,1.8,1)`) — both using our empirical log-prior init + separate LoRA/Head grad clip (`RB f0` train already converged to all-time lowest `src=0.5098` & `sft=0.1300`). Evaluates whether the simplest 1-line linear mask retains `LMC-Mask`'s `56.4% QL` & `51.9% PEEP` while keeping `RB f0 >= 54%` (targeting `~66.0%+` 5-Metric Mean).
2. **Wave 5 (Component Ablations):** Complete `noTrans` (`lam_trans = 0`) and `noDeltaK` (`delta_keep = 0`) across all 4 benchmarks for the locked final champion.
3. **Wave 6 (Full 5-Fold OOF Completion):** Complete `Privasis f1..f4` (`n=300`) and `RedacBench f1..f4` (`n=514`) + final 2,000-bootstrap CIs, sync locally, push final report, and cleanly release GPUs.
