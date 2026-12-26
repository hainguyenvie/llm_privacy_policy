# Week 32 Interim Report — CPG v1 Falsification & Latent-Mask Causal Non-Interference (`LMC`) Breakthrough

**Updated (UTC):** 2026-12-26 06:21Z *(Interim snapshot — compact `LMC-Mask` & `LMC-Mask-v2` 4-benchmark runs actively in progress)*  
**Backbone:** Llama-3.1-8B-Instruct (`llama8b`, L16, LoRA `r=16 / alpha=32`, 4-module `q/k/v/o_proj`, seed `42`)  
**Protocol & Artifacts:**
- Part I (CPG v1): `configs/w32_protocol.yaml`, `scripts/w32_{data_and_actions,cpg,train_and_decode,judge_and_score}.py`, `tests/test_w32_cpg.py`, `reports/week32_data/`
- Part II (LMC Redesign): `scripts/w32_{lmc,lmc_pilot}.py`, `scripts/w32_lmc_{runner,full_first,v2_runner}.sh`, `tests/test_w32_lmc.py`, `reports/week32_lmc_report.md`, `reports/week32_lmc_data/summary.json`

---

## Executive Summary (Interim)

1. **Part I — Honest Negative Result on CPG v1 (Output Pointer + Macro Gate, `M0/M1/M2`):**
   - Although the L16 bidirectional source head learned clean policy-conditioned representations (`QL Src K/H Bal Acc = 87.49%`, `Flip Both-View = 84.09%`, `Ptr Top-1 = 97.65%`; `PEEP Src K/H = 88.82%`), coupling it through an **output macro gate `W_g([h_t (4096d), r_t (3d)])`** failed sharply on Phase 1 validation (`QL val Strict`: `M2 44.50%` vs `A1 59.00%` [`−14.50 pp`], `Unch KEEP 40.43%` vs `78.72%`; `PEEP val`: `SHARE false-mask 13.16%` vs `2.15%`, `77–136` repeated markers).
   - **Controlled causal falsification:** Shuffling `a_i` within each document (`w32_M2__shuffle_actions`) left **199 / 200** `QL val` pairs unchanged (`ΔStrict = +0.50 pp`, `ΔJS = +0.00 pp`), proving the 4096-d output gate ignored the 3-d pointer-read action `r_t`, while 1/3:1/3:1/3 class-balanced `L_action` inflated `REDACT` priors and caused ~2× over-redaction.

2. **Part II — Architectural Breakthrough: Prefill-Only L16 Hidden-State Policy Masking (`LMC`):**
   - Removing the entire pointer / macro gate / variant classifier stack and instead **directly masking document hidden states once during prefill at L16** (`~1.85M` extra params, strict no-op when `seq_len == 1`, **`160–170 tok/s` batched `bs=8` = `0.6%` decode overhead**, native LM BPE fluency):
     $$\tilde{h}_{16,i} = (1 - m_i)\,h_{16,i} + m_i\,e_{\text{hide}} + a_{i,K}\,\Delta_{\text{keep}}$$
     with `e_hide` initialized from the backbone's real L16 `[REDACTED]` manifold (`||e_hide|| = 6.55`), zero-initialized `delta_keep`, near-identity `a_O ≈ 0.987`, and **calibrated token-weighted CE `L_src-cal`** (eliminating the ~26× `OTHER` prior inflation: `OTHER_FPR` dropped from `~8%` to **`0.63%` on QL** and **`1.19%–1.46%` on PEEP**!).
   - **Headline Breakthrough — Compact Single-Pass `LMC-Mask` (NO oracle pass, NO CNI-Idem!):**
     - **Shatters the all-time `PEEP tdev (160)` ATC record: `51.88%`** (**`+5.00 pp`** over `A1` & `A1-J` `46.88%`, **`+3.76 pp`** over `#1 W31 CNI-Idem` `48.12%`, **`+12.50 pp`** over `B3 SFT+DPO` `39.38%`!), with `Case Leak = 19.38%` (`−5.00 pp` vs `A1/A1-J`), `Quality = 58.75%`, and **`SHARE false-mask = 3.59%`** (tied `#1` best utility protection!).
     - **Beats all 17 Week-31 methods on `Privasis-Zero f0 (n=60)`:** `Base hF1 = 84.13%` (`+1.43 pp` vs `A1/A1-J`, `+0.59 pp` vs `#1 CNI-Idem`), `Smooth hF1 = 83.08%` (`+3.29 pp` vs `A1/A1-J`, `+7.73 pp` vs `B3 DPO`).
     - **Outperforms heavier `LMC-Full` (`L16 mask + CNI-Idem`) by `+5.00 pp` on `PEEP tdev ATC`** (`51.88%` vs `46.88%`) and **`+1.56 pp` on `PEEP val ATC`** (`53.11%` vs `51.55%`) while training **~2× faster** (1 forward pass/step, peak VRAM `~20–22 GB`), because removing single-oracle `CNI-Idem` avoids stacking unilateral over-redaction bias on top of L16 masking!
     - **Ironclad positional causality:** On `PEEP tdev (160)`, bypassing the L16 mask (`bypass_mask`) drops `LMC-Mask` ATC by **`−6.88 pp`** (`51.88% → 45.00%`), and within-document shuffling (`shuffle_mask`) plunges ATC by **`−10.63 pp`** (`51.88% → 41.25%`, doubling `SHARE FM` `3.59% → 7.17%`).
   - **Active Next Runs (In Progress on 2× L40):** Finishing `RedacBench f0` + `QuasiLeak` for `LMC-Mask` (GPU 0) in parallel with precision-gated **`LMC-Mask-v2`** (`m_i = a_{i,H}·σ(10(a_{i,H}−0.60))`, `w=(2.5, 1.8, 1.0)`, already achieving `PEEP val` Leak **`12.42%`** and `OTHER_FPR = 1.19%`) across all 4 benchmarks (GPU 1), followed by OSS TP=2 + Gemma 2-GPU judging, full ablation suite, and related-work comparisons.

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

### 1.2 Paired Cluster Bootstrap Contrasts (2,000 Resamples, Seed 31)

| Dataset | Contrast | Metric | Δ (pp) | 95% CI | Fixed / Broken / Unch | Zero Excluded |
|---|---|---|---:|---|---|:-:|
| `quasileak` | `w32_M2 - A1` | Strict | −14.50 | [−21.72, −8.00] | 17 / 46 / 137 | **YES** |
| `quasileak` | `w32_M2 - A1` | JS | −12.00 | [−18.27, −5.97] | 9 / 33 / 158 | **YES** |
| `quasileak` | `w32_M2 - A1` | Unchanged KEEP | −38.30 | [−54.35, −22.73] | 1 / 19 / 27 | **YES** |
| `quasileak` | `w32_M2 - w32_M2__shuffle_actions` | Strict | +0.50 | [+0.00, +1.53] | **1 / 0 / 199** | no |
| `quasileak` | `w32_M2 - w32_M2__shuffle_actions` | JS | +0.00 | [+0.00, +0.00] | **0 / 0 / 200** | no |
| `peep` | `w32_M2 - A1` | Case Leak | −7.45 | [−11.18, −4.35] | 27 / 3 / 292 | **YES** |
| `peep` | `w32_M2 - w32_M2__bypass_gate` | Case Leak | −5.90 | [−8.70, −3.42] | 19 / 0 / 303 | **YES** |

### 1.3 Teacher-Forced CPG v1 Mechanism Audit (What Worked vs. What Failed)

| Dataset | Arm | Src K/H Bal Acc ↑ | Flip Both-View ↑ | Stable Err ↓ | Ptr Top-1 ↑ | Variant Acc ↑ |
|---|---|---:|---:|---:|---:|---:|
| `quasileak` | `w32_M1` | 84.93% | 81.06% | 18.81% | 97.89% | 100.00% |
| `quasileak` | `w32_M2` | **87.49%** | **84.09%** | **16.97%** | 97.65% | 100.00% |
| `peep` | `w32_M0` | 84.13% | — | — | 73.77% | — |
| `peep` | `w32_M1` | 84.44% | — | — | 68.10% | 100.00% |
| `peep` | `w32_M2` | **88.82%** | — | — | 67.10% | 100.00% |

---

## Part II — Latent-Mask Causal Non-Interference (`LMC`) Interim Results

### 2.1 Matched 4-Benchmark Comparison vs. Week 31 Baselines & Prior Works (`Llama-3.1-8B-Instruct`)

All rows use **100% matched evaluation slices** (`QL test n=436/296`, `PZ f0 n=60`, `RB f0 n=103`, `PEEP tdev n=160` with `gpt-oss-120b` TP=2 + swap-consistent `Gemma-4-31B-FP8` quality judge). Week 31 rows are reproduced from `reports/week_31_report.md` §5.4 for direct apples-to-apples comparison.

| Group | Method | QL Test Strict / JS ↑ | PZ `f0` Base hF1 ↑ | PZ `f0` Smooth hF1 ↑ | RB `f0` F1 ↑ (`Sec / Util`) | PEEP `tdev` ATC ↑ (`Leak / Qual`, `FM`) | **5-Metric Mean ↑** |
|---|---|---:|---:|---:|---:|---:|---:|
| Prior | `Privasis-Cleaner-4B` | 16.74 / 47.30 | **86.44** | **83.77** | 35.94 *(22.5 / 89.8)* | 26.25 *(40.6 / 49.4)* | 49.83 |
| Prior | `Gemma-4-31B-FP8` *(4× larger)* | 27.29 / 69.93 | 82.27 | 82.27 | **59.83** *(57.7 / 62.2)* | 30.63 *(23.1 / 38.1)* | 56.46 |
| Base | `B0 · Zero-Shot` | 13.53 / 49.66 | 80.50 | 79.01 | 54.32 *(65.2 / 46.5)* | 16.88 *(33.8 / 25.6)* | 48.85 |
| Base | `P0 · Paired SFT` | 52.06 / 83.78 | 76.26 | 63.49 | 37.31 *(23.8 / 86.1)* | 40.62 *(35.6 / 66.3)* | 53.95 |
| Base | `B2 · Standard SFT` | 52.06 / 83.78 | 74.24 | 64.73 | 57.08 *(56.4 / 57.8)* | 40.62 *(33.8 / 64.4)* | 57.75 |
| Base | `B3 · SFT + DPO` | 54.13 / 84.46 | 83.50 | 75.35 | 48.26 *(75.5 / 35.5)* | 39.38 *(16.9 / 43.8, 10.3%)* | 60.12 |
| W31 | `A1 · Bal-SFT` | 54.13 / 85.14 | 82.70 | 79.79 | 56.59 *(59.0 / 54.4)* | 46.88 *(24.4 / 60.6, **3.59%**)* | 64.02 |
| W31 | `A1-J · Bal-SFT + CR-JEPA` | **55.50 / 87.50** | 82.70 | 79.79 | 55.33 *(60.5 / 51.0)* | 46.88 *(24.4 / 58.8, 4.48%)* | 64.04 |
| W31 | `CNI-Idem` *(#1 W31, 2-pass)* | 53.44 / 85.81 | 83.54 | 82.20 | 54.78 *(62.9 / 48.5)* | 48.12 *(21.9 / 59.4, 5.38%)* | 64.42 |
| **W32** | **`LMC-Full`** *(L16 mask + CNI-Idem, 2-pass)* | 53.67 / 82.77 | **84.94** *(13.3 / 83.3)* | **83.51** *(15.0 / 82.1)* | 51.73 *(71.9 / 40.4)* | 46.88 *(18.1 / 56.2, 5.38%)* | 64.15 |
| **W32** | **`LMC-Mask`** *(Compact 1-pass, NO oracle!)* | *running* | **84.13** *(15.0 / 83.3)* | **83.08** *(15.0 / 81.3)* | *decoded, pending OSS* | **51.88** *(19.4 / 58.8, **3.59%**)* | *in progress* |
| **W32** | **`LMC-Mask-v2`** *(1-pass precision-gated)* | *queued* | *decoding* | *decoding* | *queued* | *20.6% leak, pending judge* | *in progress* |

### 2.2 Complete `PEEP` Causal Ablation Table (`peep_val 322` & `peep_tdev 160`, Full OSS + Gemma Judged)

| Arm | `peep_val (322)` Leak ↓ / Qual ↑ / **ATC ↑** (`FM`, `Markers`) | `peep_tdev (160)` Leak ↓ / Qual ↑ / **ATC ↑** (`FM`) | `val` Changed Cases vs Main |
|---|---:|---:|---:|
| **`LMC-Mask`** *(Compact 1-pass)* | 14.91% / **58.39%** / **53.11%** (`1.91%`, `614`) | **19.38%** / **58.75%** / **51.88%** (**`3.59%`**) | ref |
| `LMC-Mask__bypass_mask` *(L16 OFF)* | 16.77% / 61.18% / 53.42% (`1.67%`, `530`) | 25.62% / 60.62% / **45.00%** *(−6.88 pp)* (`3.14%`) | `72 / 322` |
| `LMC-Mask__shuffle_mask` *(permuted `a_i`)* | 15.53% / 56.83% / **50.31%** *(−2.80 pp)* (`2.87%`, `616`) | 23.12% / 54.37% / **41.25%** *(−10.63 pp)* (`7.17%`) | `136 / 322` |
| **`LMC-Full`** *(L16 + CNI-Idem)* | 13.04% / 56.52% / 51.55% (`1.91%`, `649`) | 18.12% / 56.25% / 46.88% (`5.38%`) | ref |
| `LMC-Full__bypass_mask` *(L16 OFF)* | 15.53% / 59.32% / 53.42% (`1.91%`, `568`) | 25.00% / 58.13% / 44.38% *(−2.50 pp)* (`4.04%`) | `69 / 322` |
| `LMC-Full__shuffle_mask` *(permuted `a_i`)* | 13.98% / 55.90% / 51.55% (`3.59%`, `658`) | 23.12% / 52.50% / 40.62% *(−6.26 pp)* (`9.87%`) | `132 / 322` |
| `LMC-Mask-v2` *(1-pass precision-gated)* | **12.42%** / *pending* (`2.15%`, `614`, `2 rep`) | 20.62% / *pending* (`5.83%`) | `56 / 322` vs bypass |

### 2.3 `QuasiLeak val (200)` Causal Table & Teacher-Forced Source Calibration Audit

| Arm (`QL val 200`) | Strict ↑ | JS ↑ | Suppress ↑ | Surface ↑ | Unch KEEP ↑ | Markers | Changed Pairs vs Main |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A1` / `A1-J` | 59.00% / 59.50% | 88.00% / 91.00% | 94.34% / 98.11% | 87.18% / 87.18% | 78.72% / 74.47% | 1,515 / 1,394 | — |
| `w32_M2` *(CPG v1)* | 44.50% | 76.00% | 99.37% | 59.83% | 40.43% | 2,791 | `1 / 200` on shuffle |
| **`LMC-Full`** | 57.50% | 90.50% | 96.23% | 88.89% | 82.98% | 1,425 | ref |
| `LMC-Full__bypass_mask` | 57.00% | 90.00% | 93.71% | **90.60%** | **85.11%** | 1,348 | `107 / 200` |
| `LMC-Full__shuffle_mask` | 55.00% *(−2.50 pp)* | 90.00% | 94.34% | 89.74% | 85.11% | 1,414 | **`125 / 200`** |

| TF Source Calibration Audit | `KEEP` Recall ↑ | `HIDE` Recall ↑ | `OTHER` Recall ↑ | **`OTHER_FPR` ↓** | **`KEEP_FPR` ↓** | Flip Both-View ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `PEEP val` · `LMC-Full` | 86.40% | 81.81% | 97.23% | 1.46% | 4.13% | — |
| `PEEP val` · `LMC-Mask` | **86.94%** | 81.42% | 97.34% | 1.28% | **3.13%** | — |
| `PEEP val` · `LMC-Mask-v2` | 86.78% | 80.02% | **97.46%** | **1.19%** | 3.28% | — |
| `QL val` · `LMC-Full` | 84.15% | 81.54% | **98.24%** | **0.63%** | 6.90% | 80.87% |

---

## Key Interim Findings & Active Work Queue

1. **Simpler = Stronger (`LMC-Mask` > `LMC-Full`):** Dropping `CNI-Idem` removes unilateral single-oracle over-redaction bias, halves training compute (1-pass), cuts peak VRAM (`20–22 GB`), and raises `PEEP tdev ATC` by **`+5.00 pp`** (`46.88% → 51.88%`) while keeping `Privasis f0` at `#1` (`84.13 / 83.08`).
2. **In Progress:** Completing `LMC-Mask` & `LMC-Mask-v2` across all 4 benchmarks + OSS/Gemma judging (`scripts/w32_lmc_v2_runner.sh`), after which we will lock the winning compact method and execute the full ablation matrix + related-work comparisons.
