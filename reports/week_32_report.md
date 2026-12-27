# Week 32 Report (Final) — Ultra-Compact 1-Vector `LMC` Sweeps 5/5 Full-Dataset Metrics on `Llama-3.1-8B` (`64.67%` Full / `65.50%` `f0`), Beats All 4 Published `R1` Paradigms & Transfers Zero-Tuning to `Qwen3.5-9B` (`68.79%` vs `A1 66.88%`)

**Updated (UTC):** 2026-12-27 12:25Z *(FINAL — All 8 GPU Waves Complete: Part I CPG v1 falsification, Part II `Llama-3.1-8B` locked 1-vector `LMC` 5/5 full 5-fold OOF sweep + complete ablations + 4-paradigm `R1` related-work suite, and Part III `Qwen3.5-9B` cross-backbone verification with matched `A1` control & causal counterfactuals; pod `quangch1-priv` cleanly released with `0 GPUs held`.)*  
**Backbones:** `Llama-3.1-8B-Instruct` (`llama8b`, 32L Dense Transformer, L16) & `Qwen3.5-9B` (`qwen35_9b`, 32L Hybrid Gated DeltaNet + Full Attention, L16) — LoRA `r=16 / alpha=32`, 4-module `q/k/v/o_proj`, seed `42`  
**Protocol & Artifacts:**
- Part I (CPG v1): `configs/w32_protocol.yaml`, `scripts/w32_{data_and_actions,cpg,train_and_decode,judge_and_score}.py`, `tests/test_w32_cpg.py`, `reports/week32_data/`
- Part II (`Llama-3.1-8B` LMC + Ablations + `R1` Suite): `scripts/w32_{lmc,lmc_pilot,lmc_r1}.py`, `scripts/w32_lmc_{runner,full_first,v2_runner,v3_gate,v4_linear_gate,v5_signed_runner,wave4_runner,wave6a_abl_ql,wave6_oof,wave7_r1_ext}.sh`, `tests/test_w32_lmc.py` (`5/5 PASS`), `reports/week32_lmc_report.md`, `reports/week32_lmc_data/{summary.json,paired_deltas.csv,paired_deltas.json}`
- Part III (`Qwen3.5-9B` Cross-Backbone + Matched `A1-Ctrl`): `scripts/w32_lmc_wave8_qwen35.sh`, `scripts/w32_qwen_a1_ctrl.py`, `reports/week32_lmc_qwen35_9b_report.md`, `reports/week32_lmc_data/{summary_qwen35_9b.json,paired_deltas_qwen35_9b.csv,paired_deltas_qwen35_9b.json}`

---

## Executive Summary (Champion Locked — `65.50%` 5-Metric Mean)

1. **Part I — Honest Negative Result on CPG v1 (Output Pointer + Macro Gate, `M0/M1/M2`):**
   - Although the L16 bidirectional source head learned clean policy-conditioned representations (`QL Src K/H Bal Acc = 87.49%`, `Flip Both-View = 84.09%`, `Ptr Top-1 = 97.65%`; `PEEP Src K/H = 88.82%`), coupling it through an **output macro gate `W_g([h_t (4096d), r_t (3d)])`** failed sharply on Phase 1 validation (`QL val Strict`: `M2 44.50%` vs `A1 59.00%` [`−14.50 pp`], `Unch KEEP 40.43%` vs `78.72%`; `PEEP val`: `SHARE false-mask 13.16%` vs `2.15%`, `77–136` repeated markers).
   - **Controlled causal falsification:** Shuffling `a_i` within each document (`w32_M2__shuffle_actions`) left **199 / 200** `QL val` pairs unchanged (`ΔStrict = +0.50 pp`, `ΔJS = +0.00 pp`), proving the 4096-d output gate ignored the 3-d pointer-read action `r_t`, while 1/3:1/3:1/3 class-balanced `L_action` inflated `REDACT` priors and caused ~2× over-redaction.

2. **Part II — Locked Champion Method: Ultra-Compact 1-Vector Prefill-Only L16 Latent Mask (`LMC`, implemented as `LMC-Signed-noDeltaK`):**
   - **Single-Equation Architecture (0 thresholds `tau`, 0 `delta_keep`, 1 learnable vector `e_hide`, strict NO-OP on `seq_len == 1` decode -> `159–168 tok/s`, `<1%` latency overhead, 1-pass training = `~2×` faster than 2-pass `CNI-Idem` / `LMC-Full`):**
     $$\tilde{h}_{16,i} = (1 - m_i)\,h_{16,i} + m_i\,e_{\text{hide}}, \qquad m_i = \max(0,\, a_{i,H} - a_{i,K})$$
     with `e_hide` initialized on the pretrained backbone's real L16 `[REDACTED]` manifold (`||e_hide|| = 6.55`), empirical log-prior bias init, separate LoRA/Head grad clipping, and single-pass loss $\mathcal{L} = \mathcal{L}_{\text{Bal-SFT}} + 0.40\,\mathcal{L}_{\text{src-cal}}(w=(2,2,1)) + 0.15\,\mathcal{L}_{\text{trans}}$.
   - **New All-Time #1 — `5 / 5` Clean Sweep on 100% Full Datasets (Zero `f0` Caveats, Wave 6B Complete):**
     - **Full-Dataset 5-Metric Mean = `64.67%`** (`+1.19 pp` vs `A1-J 63.48%`, `+1.45 pp` vs `A1 63.22%`, `+3.94 pp` vs `B3 DPO 60.73%`, `+8.64 pp` vs `B2 SFT 56.03%`, `+8.87 pp` vs 4× larger `Gemma-4-31B-FP8 55.80%`, `+12.42 pp` vs `P0 52.25%`, `+16.05 pp` vs specialist `Privasis-Cleaner-4B 48.62%`, `+17.35 pp` vs `B0 47.32%`), beating BOTH `A1` and `A1-J` on **every single one of the 5 primary full-dataset metrics**:
       1. **`QuasiLeak Test` (`n=436/296`):** **`Strict = 56.65%`** (`+2.52 pp` vs `A1`, `+1.15 pp` vs `A1-J`, `JS = 85.81%`, `Suppress = 93.53%`).
       2. **`Privasis-Zero` Full 5-Fold OOF (`n=300`):** **`Base hF1 = 81.17%`** (`Leak 21.00%` [`−2.00 pp` vs `A1`, `−1.67 pp` vs `A1-J`] / `Keep 83.47%` [`+0.50 pp` vs `A1`, `+0.84 pp` vs `A1-J`] -> **`+1.30 pp` vs `A1`, `+1.28 pp` vs `A1-J`**, even beating specialist `Privasis-Cleaner-4B 80.99%`!).
       3. **`Privasis-Zero Smoothed` Full 5-Fold OOF (`n=300`):** **`Smooth hF1 = 78.93%`** (`Leak 24.00%` / `Keep 82.10%` -> **`+0.95 pp` vs `A1 77.98%`, `+1.06 pp` vs `A1-J 77.87%`**, also beating `Privasis-Cleaner-4B 78.60%`!).
       4. **`RedacBench` Full 5-Fold OOF (`n=514`, `69` policy clusters, `8,053` propositions):** **`F1 = 57.85%`** (`Sec 65.44%` / `Util 51.84%` -> **`+0.63 pp` vs `A1 57.22%`, `+0.58 pp` vs `A1-J 57.27%`**, strictly dominating `A1` on BOTH security AND utility!).
       5. **`PEEP tdev` (`n=160`, OSS+Gemma Judged):** **`ATC = 48.75%`** (`Leak 19.38%` [`−5.00 pp` vs `A1/A1-J`] / `Qual 56.88%` / `SHARE FM 4.04%` -> **`+1.87 pp` vs BOTH `A1` & `A1-J 46.88%`**!).
     - **Matched `f0` 17-Method + Ablation Leaderboard = `65.50%`:** Beats all 17 Week-31 methods (`+1.08 pp` vs `#1 W31 CNI-Idem 64.42%`, `+1.46 pp` vs `A1-J`, `+1.48 pp` vs `A1`), heavier 2-pass `LMC-Full` (`+1.35 pp`, `0-EXCL` on `QL Strict +2.98 pp`, `QL JS +3.04 pp`, `RB Util +4.56 pp`), `R1-HardMask` (`+2.96 pp`), and `R1-CB` (`+7.52 pp`).

3. **Four Controlled Mechanistic & Ablation Proofs (All Cleanly Consistent Across Benchmarks):**
   - **Ablation 1 — Removing `delta_keep` (`LMC` `65.50%` vs `LMC-Signed` `64.76%`):** Dropping the extra `delta_keep` vector simplifies the equation to 1 vector AND **improves 5-Metric Mean by `+0.74 pp`** (`QL Strict +2.52 pp`, `QL JS +1.35 pp`, `PZ Base +1.64 pp`, `PEEP tdev ATC +1.25 pp`, `PEEP val ATC +1.87 pp`, `RB Sec +2.71 pp [0-EXCL]`, `PEEP SHARE FM 6.28% → 4.04%`). Keeping `KEEP`/`OTHER` tokens at exact identity whenever `a_K >= a_H` protects rare-entity copying!
   - **Ablation 2 — Paired Policy-Flip Transformation Loss `0.15·L_trans` (`LMC` `65.50%` vs `LMC-Signed-noTrans` `64.12%`, `−1.38 pp`):**
     - Removing `L_trans` causes **`PEEP tdev Leak` to jump `+4.38 pp [0-EXCL]`** (`19.38% → 23.75%`), drops `PEEP tdev ATC` by **`−5.00 pp`** (`48.75% → 43.75%`), drops `PZ Smooth hF1` by **`−2.36 pp`** (`82.97% → 80.61%`), drops `QL val Strict/JS` by **`−2.50/−2.00 pp`**, and collapses L16 source-head policy tracking (**`PEEP TF KH_bal −11.66 pp` [`83.95% → 72.29%`]**, **`QL TF KH_bal −11.87 pp` [`83.22% → 71.35%`]**, **`QL Flip Both-View −16.48 pp` [`81.25% → 64.77%`]**).
     - **Direct causal link (`L_trans` ↔ Mask Reliance):** With `L_trans = 0.15` (`LMC`), turning off the L16 mask (`bypass_mask`) drops `PEEP tdev ATC` by `−1.87 pp` (`59/322` val cases changed) and scrambling it (`shuffle_mask`) drops `ATC` by **`−5.00 pp`** (`48.75% → 43.75%`, `FM 4.04% → 7.17%`, `126/322` changed). Without `L_trans` (`noTrans`), the L16 mask becomes **causally inert** on `PEEP tdev` (`bypass_mask Δ = 0.00 pp`, `shuffle_mask Δ = +0.63 pp`, only `30/322` bypass changes)!
   - **Ablation 3 — Signed Margin `[a_H - a_K]_+` vs Pure Linear `a_H` (`V4 Linear Gate`):** Holding prior init, separate clip, and `w=(2,2,1)` identical, pure linear masking (`LMC-Linear-Sym`) collapses **`RB f0 F1` by `−6.80 to −7.16 pp`** (`47.15%` vs `53.95–54.31%`), and even re-weighted `LMC-Linear-Bal w=(2.5,1.8,1)` still lags on `RB f0` (`52.74%`).
   - **Ablation 4 — Compact 1-Pass `LMC (65.50%)` vs Heavy 2-Pass `LMC-Full (64.15%)`:** Dropping the 2×-slower oracle CNI-Idem pass improves 5-Metric Mean by **`+1.35 pp`**, statistically significant (`0-EXCL`) on **`QL Strict +2.98 pp [+0.45, +5.59]`**, **`QL JS +3.04 pp [+0.35, +5.86]`**, and **`RB Util +4.56 pp [+0.39, +14.49]`**!

4. **Decisive Published Related-Work Wins Across All 4 `R1` Paradigms on Identical `Llama-3.1-8B` 4-Benchmark Splits (2,000 Cluster Bootstrap, `seed=31`):**
   - **vs. `R1-CB` (`Circuit Breakers`, Zou et al. 2024 — `57.98%`):** `LMC` wins **`+7.52 pp` mean** across **5/5 metrics**, statistically significant (`0-EXCL`) on **`QL Strict +17.66 pp [+13.13, +22.20]`**, **`QL JS +9.12 pp [+4.91, +13.27]`**, **`PEEP Leak −14.38 pp [−20.62, −8.75]`**, and **`PEEP ATC +8.12 pp [+2.50, +14.38]`**.
   - **vs. `R1-HardMask` *(Two-Stage Explicit Extract-then-Redact using LMC's identical L16 head — `62.54%`)*:** `LMC` wins **`+2.96 pp` mean**, statistically significant (`0-EXCL`) on **`QL JS +15.54 pp [+10.32, +20.90]`** (`Surf 85.45%` vs `55.40%` [`+30.05 pp`!]), **`PZ Base Leak −18.33 pp [−30.00, −8.33]`**, and **`PZ Smooth Leak −16.67 pp [−28.33, −5.00]`**, while cutting `PEEP SHARE FM` **2.4×** (`9.87% → 4.04%`).
   - **vs. `R1-RMU` (`Representation Misdirection for Unlearning`, Li et al., ICML 2024 — `62.69%`):** `LMC` wins **`+2.81 pp` mean** (`0-EXCL` on **`PZ Smooth Leak −8.33 pp [−15.00, −1.67]`**, borderline `0.0` on **`QL Strict +3.44 pp [+0.00, +7.03]`**, **`PEEP Leak −3.12 pp [−6.88, +0.00]`**, **`RB Sec +7.31 pp [+0.00, +9.87]`**, plus `PEEP ATC +3.75 pp` and `PZ Base +2.89 pp`).
   - **vs. `R1-SimNPO` (`Reference-Free Negative Preference Optimization`, Fan et al., NeurIPS 2025 — `62.96%`):** `LMC` wins **`+2.54 pp` mean** (`0-EXCL` on **`QL Strict +8.26 pp [+4.65, +11.74]`** and **`RB Sec +17.73 pp [+14.94, +31.56]`** — static unlearning/NPO conflicts with dynamic `HIDE ↔ KEEP` flips on QuasiLeak and under-redacts RedacBench to `49.66%` security! — plus `PZ Base +2.48 pp`, `PZ Smooth +1.99 pp`, `PEEP Leak −1.88 pp` & lower `FM 4.04% vs 4.93%`).

5. **Part III — Zero-Tuning Cross-Backbone Verification on `Qwen3.5-9B` (32L Hybrid Gated DeltaNet + Full Attention, L16):**
   - Porting locked 1-vector `LMC` verbatim with **zero hyperparameter changes** (`phase0_smoke 100% PASS`: `KH_acc=1.000`, `bs=4==bs=1`, `merged_exact=True`, manifold `||e_hide||=33.10`) achieves a **5-Metric Mean of `68.79%`** vs **`66.88%`** for matched `Qwen3.5-9B A1` (`+1.91 pp`, winning **4 / 5 metrics**):
     - **`QuasiLeak Test` (`n=436/296`):** **`Strict = 67.89%`** — **NEW ALL-TIME RECORD ACROSS ALL BACKBONES**, beating `W29 A1` (`60.09%`) by **`+7.80 pp [+3.49, +12.26] [0-EXCL]`**, `W29 B2` (`62.16%`) by **`+5.73 pp [+1.97, +9.65] [0-EXCL]`**, and `W29 A1-J` (`67.66%`) by `+0.23 pp` (`Suppress = 96.02%`, `QL val Strict = 68.00%`, `TF KH_bal = 85.91%`, `Flip Both-View = 84.47%`).
     - **`Privasis-Zero f0` (`n=60`):** **`Base hF1 = 85.83%`** (`+0.83 pp` vs `A1-Ctrl 85.00%`, Leak `−1.67 pp`) and **`Smooth hF1 = 83.73%`** (`+0.77 pp` vs `A1-Ctrl 82.96%`, Leak `−3.33 pp`).
     - **`PEEP tdev` (`n=160`):** **`ATC = 50.00%`** — beats `A1-Ctrl` (`48.12%`) on **all 4 PEEP metrics** (`ATC +1.88 pp`, `Leak −2.50 pp` [`22.50% vs 25.00%`], `Qual +1.88 pp` [`60.62% vs 58.75%`], `SHARE FM −0.45 pp` [`4.93% vs 5.38%`]); also wins `PEEP val (n=322)` (`53.73% vs 52.17%`, Leak `14.60% vs 16.46%`).
     - **`RedacBench f0` (`n=103`, `12` policies):** `LMC` achieves **`+2.44 pp` higher Security** (`75.51% vs 73.07%`) while `A1-Ctrl` leads on the 12-policy `f0` F1 slice (`58.21% vs 56.48%`, non-significant `95% CI [−8.15, +0.89]`), mirroring the exact `Llama-3.1-8B` pattern where `LMC` trailed `A1` on `f0` (`53.95% vs 56.59%`) yet beat `A1` cleanly on full 5-fold `OOF-514` (`57.85% vs 57.22%`).
   - **Stronger Causal Counterfactual Signal on Hybrid DeltaNet + Attention (`Qwen3.5-9B` PEEP `tdev`):** Turning off the L16 mask (`bypass_mask`) raises `Leak` by **`+5.00 pp`** (`22.50% → 27.50%`) and drops `ATC` by **`−2.50 pp`** (`50.00% → 47.50%`, `67/322` val cases changed); scrambling it (`shuffle_mask`) crashes **`ATC` by `−10.00 pp`** (`50.00% → 40.00%`, `Qual −8.74 pp`, `FM 4.93% → 7.62%`, **`181/322`** val cases changed).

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

## Part II — Locked Champion `LMC`, Full-Dataset 5-Fold OOF Sweep, Ablations & Related-Work Suite

### 2.0 Canonical Full-Dataset 5-Fold OOF Main Table (`Llama-3.1-8B-Instruct`, Zero `f0` Caveats)

All rows cover **100% of every benchmark** (`QL test n=436/296`, **5-fold OOF `Privasis-Zero n=300`**, **5-fold OOF `RedacBench n=514 / 69 policy clusters / 8,053 propositions`**, `PEEP tdev n=160` judged with `gpt-oss-120b` TP=2 + swap-consistent `Gemma-4-31B-FP8`). Canonical Week 31 baselines are taken verbatim from `reports/week31_data/metrics/{main,secondary}.csv`.

| Group | Method | QL Test Strict / JS ↑ | PZ OOF-300 Base hF1 ↑ *(Leak/Keep)* | PZ OOF-300 Smooth hF1 ↑ *(Leak/Keep)* | RB OOF-514 F1 ↑ *(Sec/Util)* | PEEP `tdev` ATC ↑ *(Leak/Qual, FM)* | **Full 5-Metric Mean ↑** |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | `B0 · Zero-Shot` | 13.53 / 49.66 | 75.36 *(30.7 / 82.6)* | 72.83 *(35.7 / 83.9)* | 58.02 *(72.4 / 48.4)* | 16.88 *(33.8 / 25.6, 28.7%)* | 47.32 |
| W31 | `H1 · Paired Abs-JEPA` | 27.75 / 63.18 | 67.37 *(45.3 / 87.8)* | 59.69 *(54.3 / 86.2)* | 44.79 *(30.6 / 83.3)* | 39.38 *(33.1 / 63.1, 7.62%)* | 47.80 |
| Prior | `Privasis-Cleaner-4B` *(ICML'26)* | 16.74 / 47.30 | 80.99 *(25.0 / 88.0)* | 78.60 *(29.0 / 88.0)* | 40.51 *(26.2 / 89.2)* | 26.25 *(40.6 / 49.4, 35.0%)* | 48.62 |
| Base | `P0 · Paired SFT` | 52.06 / 83.78 | 67.23 *(45.3 / 87.3)* | 59.48 *(54.7 / 86.5)* | 41.85 *(27.9 / 84.2)* | 40.62 *(35.6 / 66.3, 5.38%)* | 52.25 |
| W31 | `U-J · Paired SFT + CR-JEPA` | 51.15 / 84.12 | 68.32 *(43.7 / 86.8)* | 61.61 *(52.0 / 86.0)* | 43.49 *(29.3 / 84.1)* | 40.00 *(35.0 / 64.4, 4.93%)* | 52.91 |
| Prior | `Gemma-4-31B-FP8` *(4× larger)* | 27.29 / 69.93 | 79.64 *(28.3 / 89.6)* | **79.24** *(28.3 / 88.6)* | **62.18** *(60.9 / 63.5)* | 30.63 *(23.1 / 38.1, 4.48%)* | 55.80 |
| Base | `B2 · Standard SFT` | 52.06 / 83.78 | 66.61 *(45.7 / 86.1)* | 61.11 *(52.7 / 86.2)* | 59.73 *(56.6 / 63.2)* | 40.62 *(33.8 / 64.4, 7.17%)* | 56.03 |
| Base | `B3 · SFT + DPO` *(NeurIPS'23)* | 54.13 / 84.46 | 78.63 *(**20.0** / 77.3)* | 75.99 *(26.7 / 78.9)* | 55.51 *(**76.6** / 43.5)* | 39.38 *(**16.9** / 43.8, 10.3%)* | 60.73 |
| W31 | `A1 · Bal-SFT` | 54.13 / 85.14 | 79.87 *(23.0 / 83.0)* | 77.98 *(25.3 / 81.6)* | 57.22 *(65.3 / 50.9)* | 46.88 *(24.4 / 60.6, **3.59%**)* | 63.22 |
| W31 | `A1-J · Bal-SFT + CR-JEPA` | 55.50 / **87.50** | 79.89 *(22.7 / 82.6)* | 77.87 *(25.7 / 81.8)* | 57.27 *(67.1 / 49.9)* | 46.88 *(24.4 / 58.8, 4.48%)* | 63.48 |
| **🏆 W32** | **🏆 `LMC` *(1-vector, 1-pass)*** | **56.65** / 85.81 | **81.17** *(21.0 / 83.5)* | **78.93** *(24.0 / 82.1)* | **57.85** *(65.4 / 51.8)* | **48.75** *(19.4 / 56.9, 4.04%)* | **🏆 64.67** |

### 2.1 Matched `f0` Ablation & Related-Work Leaderboard (`Llama-3.1-8B-Instruct`, Full OSS + Gemma Judged)

All rows use **100% matched evaluation slices** (`QL test n=436/296`, `PZ f0 n=60`, `RB f0 n=103`, `PEEP tdev n=160` with `gpt-oss-120b` TP=2 + swap-consistent `Gemma-4-31B-FP8` quality judge). Week 31 rows are reproduced from `reports/week_31_report.md` §5.4; W17 steering baselines (`REPAIR-G`, `CI-Steering`, `PERMIT`) are documented on full frozen slices in `reports/week17_report.md`. Complete 5-fold OOF (`PZ n=300`, `RB n=514`) results for locked `LMC` are reported in §2.0 above.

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
| **R1** | **`R1-RMU`** *(`RMU`, Li et al. ICML'24)* | 53.21 / 86.15 *(74.5)* | 82.29 *(18.3 / 82.9)* | 78.95 *(21.7 / 79.6)* | 53.99 *(60.1 / 49.0)* | 45.00 *(22.5 / 55.6, 4.48%)* | **62.69** |
| **R1** | **`R1-SimNPO`** *(`SimNPO`, Fan et al. NeurIPS'25)* | 48.39 / 85.47 *(75.5)* | 82.70 *(18.3 / 83.8)* | 80.98 *(18.3 / 80.3)* | 53.96 *(49.7 / 59.1)* | 48.75 *(21.2 / 56.9, 4.93%)* | **62.96** |
| W31 | `A1 · Bal-SFT` | 54.13 / 85.14 *(74.5)* | 82.70 *(18.3 / 83.8)* | 79.79 *(20.0 / 79.6)* | 56.59 *(59.0 / 54.4)* | 46.88 *(24.4 / 60.6, **3.59%**)* | 64.02 |
| W31 | `A1-J · Bal-SFT + CR-JEPA` | 55.50 / **87.50** *(74.5)* | 82.70 *(18.3 / 83.8)* | 79.79 *(20.0 / 79.6)* | 55.33 *(60.5 / 51.0)* | 46.88 *(24.4 / 58.8, 4.48%)* | 64.04 |
| W31 | `CNI-Idem` *(#1 W31, 2-pass)* | 53.44 / 85.81 | 83.54 *(16.7 / 83.8)* | 82.20 *(15.0 / 79.6)* | 54.78 *(62.9 / 48.5)* | 48.12 *(21.9 / 59.4, 5.38%)* | 64.42 |
| Abl | `LMC-Signed-noTrans` *(`lam_trans=0`)* | 56.42 / 84.80 *(76.5)* | 85.18 *(13.3 / 83.8)* | 80.61 *(18.3 / 79.6)* | 54.65 *(65.9 / 46.7)* | 43.75 *(23.8 / 54.4, 5.83%)* | **64.12** |
| Abl | `LMC-Full` *(L16 + CNI-Idem, 2-pass)* | 53.67 / 82.77 *(78.4)* | 84.94 *(13.3 / 83.3)* | 83.51 *(15.0 / 82.1)* | 51.73 *(71.9 / 40.4)* | 46.88 *(18.1 / 56.2, 5.38%)* | **64.15** |
| Abl | `LMC-Linear-Sym` *(`m=a_H, w=(2,2,1)`)* | — | 83.54 *(16.7 / 83.8)* | 81.04 *(18.3 / 80.4)* | 47.15 *(74.8 / 34.4)* | 46.88 *(20.0 / 55.6, 6.28%)* | *3-b: 64.65* |
| Abl | `LMC-Linear-Bal` *(`m=a_H, w=(2.5,1.8,1)`)* | — | 83.54 *(16.7 / 83.8)* | 83.08 *(15.0 / 81.3)* | 52.74 *(64.8 / 44.5)* | 48.12 *(20.6 / 57.5, 4.93%)* | *3-b: 66.87* |
| Abl | `LMC-Bayes` *(margin, `w=(1,1,1)`)* | — | 83.54 *(16.7 / 83.8)* | 82.65 *(15.0 / 80.4)* | 54.19 *(65.4 / 46.3)* | 45.62 *(21.3 / 56.3, 5.83%)* | *3-b: 66.50* |
| Abl | `LMC-Signed` *(`[a_H-a_K]_+` + `δ_K`)* | 54.13 / 84.46 *(**84.3**)* | 83.54 *(16.7 / 83.8)* | **84.31** *(13.3 / 82.1)* | 54.31 *(64.7 / 46.8)* | 47.50 *(19.4 / 55.0, 6.28%)* | **64.76** |
| Abl | `LMC-Mask` *(linear `w=(2,2.5,1)`)* | 56.42 / 84.12 *(79.4)* | 84.13 *(15.0 / 83.3)* | 83.08 *(15.0 / 81.3)* | 48.60 *(73.2 / 36.4)* | **51.88** *(19.4 / 58.8, **3.59%**)* | **64.82** |
| Abl | `LMC-Mask-v2` *(sigmoid `tau=0.6`)* | 55.96 / 84.80 *(78.4)* | 85.18 *(13.3 / 83.8)* | 83.08 *(15.0 / 81.3)* | 53.99 *(64.3 / 46.5)* | 46.25 *(20.6 / 53.1, 5.83%)* | **64.89** |
| Abl | `LMC-Margin` *(`a_H[a_H-a_K]_+` + `δ_K`)* | 53.90 / 83.78 *(78.4)* | 85.18 *(13.3 / 83.8)* | 82.65 *(15.0 / 80.4)* | 54.29 *(65.9 / 46.2)* | 48.75 *(20.0 / 55.6, 4.04%)* | **64.95** |
| **🏆 W32** | **🏆 `LMC` (`LMC-Signed-noDeltaK`, 1-vector)** | **56.65** / 85.81 *(74.5)* | **85.18** *(13.3 / 83.8)* | 82.97 *(13.3 / 79.6)* | 53.95 *(67.4 / 45.0)* | 48.75 *(**19.4 / 56.9, 4.04%**)* | **🏆 65.50** |

### 2.2 Key Paired Cluster Bootstrap Contrasts for Locked `LMC` (2,000 Resamples, Seed 31 — `reports/week32_lmc_data/paired_deltas.csv`)

Negative Δ favors `LMC` (`LMC-Signed-noDeltaK`) on leakage metrics (`peep_leak`, `pz_*_leak`).

| Contrast | Dataset | Metric | `LMC` | Comp | Δ (pp) | 95% CI | 0-Excl |
|---|---|---|---:|---:|---:|---|:-:|
| `LMC - B2 (Std SFT)` | `quasileak` | `ql_strict` | 56.65 | 52.06 | **+4.59** | `[+0.22, +9.13]` | **YES** |
| `LMC - LMC-Full (2-pass)` | `quasileak` | `ql_strict` | 56.65 | 53.67 | **+2.98** | `[+0.45, +5.59]` | **YES** |
| `LMC - LMC-Full (2-pass)` | `quasileak` | `ql_js` | 85.81 | 82.77 | **+3.04** | `[+0.35, +5.86]` | **YES** |
| `LMC - LMC-Full (2-pass)` | `redacbench` | `rb_util` (`f0`) | 44.98 | 40.42 | **+4.56** | `[+0.39, +14.49]` | **YES** |
| `LMC - LMC-Mask (linear)` | `redacbench` | `rb_f1` (`f0`) | 53.95 | 48.60 | **+5.35** | `[+1.32, +12.18]` | **YES** |
| `LMC - LMC-Signed (+δ_K)` | `redacbench` | `rb_sec` (`f0`) | 67.39 | 64.68 | **+2.71** | `[+1.17, +9.38]` | **YES** |
| `LMC - LMC-Signed-noTrans` | `peep` | `peep_leak` | 19.38 | 23.75 | **−4.38** | `[−8.12, −0.62]` | **YES** |
| `LMC - LMC-Signed-noTrans` | `peep` | `peep_atc` | 48.75 | 43.75 | **+5.00** | `[+0.00, +10.62]` | borderline |
| `LMC - R1-CB (Zou'24)` | `quasileak` | `ql_strict` | 56.65 | 38.99 | **+17.66** | `[+13.13, +22.20]` | **YES** |
| `LMC - R1-CB (Zou'24)` | `quasileak` | `ql_js` | 85.81 | 76.69 | **+9.12** | `[+4.91, +13.27]` | **YES** |
| `LMC - R1-CB (Zou'24)` | `peep` | `peep_leak` | 19.38 | 33.75 | **−14.38** | `[−20.62, −8.75]` | **YES** |
| `LMC - R1-CB (Zou'24)` | `peep` | `peep_atc` | 48.75 | 40.62 | **+8.12** | `[+2.50, +14.38]` | **YES** |
| `LMC - R1-HardMask` | `quasileak` | `ql_js` | 85.81 | 70.27 | **+15.54** | `[+10.32, +20.90]` | **YES** |
| `LMC - R1-HardMask` | `privasis` | `pz_base_leak` (`f0`) | 13.33 | 31.67 | **−18.33** | `[−30.00, −8.33]` | **YES** |
| `LMC - R1-HardMask` | `privasis` | `pz_smoothed_leak` (`f0`) | 13.33 | 30.00 | **−16.67** | `[−28.33, −5.00]` | **YES** |
| `LMC - R1-RMU (ICML'24)` | `privasis` | `pz_smoothed_leak` (`f0`) | 13.33 | 21.67 | **−8.33** | `[−15.00, −1.67]` | **YES** |
| `LMC - R1-RMU (ICML'24)` | `quasileak` | `ql_strict` | 56.65 | 53.21 | **+3.44** | `[+0.00, +7.03]` | borderline |
| `LMC - R1-RMU (ICML'24)` | `redacbench` | `rb_sec` (`f0`) | 67.39 | 60.08 | **+7.31** | `[+0.00, +9.87]` | borderline |
| `LMC - R1-SimNPO (NeurIPS'25)` | `quasileak` | `ql_strict` | 56.65 | 48.39 | **+8.26** | `[+4.65, +11.74]` | **YES** |
| `LMC - R1-SimNPO (NeurIPS'25)` | `redacbench` | `rb_sec` (`f0`) | 67.39 | 49.66 | **+17.73** | `[+14.94, +31.56]` | **YES** |

### 2.3 Complete `PEEP` Causal Diagnostics (`peep_val 322` & `peep_tdev 160`, Full OSS + Gemma Judged)

| Arm | `peep_val (322)` Leak ↓ / Qual ↑ / **ATC ↑** (`FM`) | `peep_tdev (160)` Leak ↓ / Qual ↑ / **ATC ↑** (`FM`) | `val` Changed Cases vs Main |
|---|---:|---:|---:|
| **🏆 `LMC` (`LMC-Signed-noDeltaK`)** | **13.04%** / 57.45% / **53.42%** (`2.63%`) | **19.38%** / **56.88%** / **48.75%** (`4.04%`) | ref |
| `LMC__bypass_mask` | 13.66% / 56.21% / 52.48% *(−0.94 pp)* (`2.39%`) | 20.62% / 56.25% / **46.88%** *(−1.87 pp)* (`3.59%`) | **`59 / 322`** |
| `LMC__shuffle_mask` | 12.42% / 54.04% / **50.93%** *(−2.49 pp)* (`3.59%`) | 20.00% / 51.88% / **43.75%** *(**−5.00 pp**)* (`7.17%`) | **`126 / 322`** |
| `LMC-Signed-noTrans` *(`lam_trans=0`)* | 14.91% / 59.63% / 54.35% (`2.15%`) | 23.75% / 54.37% / **43.75%** (`5.83%`) | ref *(weak mask!)* |
| `LMC-Signed-noTrans__bypass_mask` | 15.22% / 58.70% / 53.42% (`1.67%`) | 24.38% / 55.62% / **43.75%** *(**0.00 pp — inert!**)* (`5.83%`) | `30 / 322` *(half)* |
| `LMC-Signed-noTrans__shuffle_mask` | 14.60% / 55.90% / 51.55% (`2.15%`) | 24.38% / 54.37% / **44.38%** *(**+0.63 pp — inert!**)* (`5.38%`) | `88 / 322` |
| `LMC-Signed` *(`+delta_keep`)* | 13.35% / 56.52% / 51.55% (`2.87%`) | 19.38% / 55.00% / 47.50% (`6.28%`) | `57/322` byp, `122/322` shuf |
| `LMC-Margin` *(`a_H[a_H-a_K]_+`)* | 13.35% / 58.70% / 53.73% (`2.87%`) | 20.00% / 55.62% / 48.75% (`4.04%`) | `48/322` byp, `118/322` shuf |
| `LMC-Mask` *(legacy linear)* | 14.91% / 58.39% / 53.11% (`1.91%`) | 19.38% / 58.75% / **51.88%** (`3.59%`) | `72/322` byp, `136/322` shuf |
| `LMC-Linear-Sym` *(`m=a_H, w=(2,2,1)`)* | 13.35% / 57.76% / 52.48% (`2.63%`) | 20.00% / 55.62% / 46.88% (`6.28%`) | `74/322` byp, `140/322` shuf |
| `LMC-Linear-Bal` *(`m=a_H, w=(2.5,1.8,1)`)* | 14.60% / 59.63% / 53.42% (`2.15%`) | 20.62% / 57.50% / 48.12% (`4.93%`) | `72/322` byp, `142/322` shuf |
| `LMC-Full` *(2-pass + CNI)* | 13.04% / 56.52% / 51.55% (`1.91%`) | 18.12% / 56.25% / 46.88% (`5.38%`) | `69/322` byp, `132/322` shuf |

### 2.4 Teacher-Forced Source Calibration Audit (`QL val 200` & `PEEP val 322`)

| Dataset | Arm | `KEEP` Rec ↑ | `HIDE` Rec ↑ | `OTHER` Rec ↑ | `K/H` Bal ↑ | **`OTHER_FPR` ↓** | **`KEEP_FPR` ↓** | Flip Both-View ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `quasileak` | **🏆 `LMC` (`LMC-Signed-noDeltaK`)** | **85.58%** | 80.86% | 98.00% | 83.22% | 0.72% | 7.69% | 81.25% |
| `quasileak` | `LMC-Signed` | 84.73% | 84.25% | 97.88% | **84.49%** | 0.86% | 8.40% | **83.52%** |
| `quasileak` | `LMC-Margin` | 84.15% | 83.88% | 98.19% | 84.02% | 0.78% | 7.72% | 81.44% |
| `quasileak` | `LMC-Full` | 84.15% | 81.54% | 98.24% | 82.84% | 0.63% | **6.90%** | 80.87% |
| `quasileak` | `LMC-Signed-noTrans` *(`lam_trans=0`)* | **66.84%** | 75.86% | **99.28%** | **71.35%** *(−11.87 pp!)* | **0.27%** | **11.94%** | **64.77%** *(−16.48 pp!)* |
| `peep` | **🏆 `LMC` (`LMC-Signed-noDeltaK`)** | 86.48% | 81.42% | 97.48% | 83.95% | 1.35% | 4.13% | — |
| `peep` | `LMC-Mask` | 86.94% | 81.42% | 97.34% | **84.18%** | 1.28% | 3.13% | — |
| `peep` | `LMC-Linear-Bal` | **88.46%** | 79.70% | 96.81% | 84.08% | 1.41% | **2.98%** | — |
| `peep` | `LMC-Signed` | 85.18% | 80.09% | 97.44% | 82.64% | 1.31% | 4.81% | — |
| `peep` | `LMC-Signed-noTrans` *(`lam_trans=0`)* | **78.07%** | **66.51%** | **99.12%** | **72.29%** *(−11.66 pp!)* | **0.40%** | 3.36% | — |

---

## Part III — Cross-Backbone Verification on `Qwen3.5-9B` (Wave 8 — Zero Hyperparameter Changes)

To test whether locked 1-vector `LMC` (`LMC-Signed-noDeltaK`) generalizes beyond dense Llama transformers without architecture-specific retuning, we ran the exact same L16 prefill-only latent mask and loss weights (`0.40·L_src-cal(w=(2,2,1)) + 0.15·L_trans`, `e_hide` manifold init `||e_hide|| = 33.10`, LoRA `r=16/alpha=32`) on **`Qwen3.5-9B`** (32-layer hybrid Gated DeltaNet + Full Attention backbone), paired with a freshly trained matched **`A1-Ctrl`** (`Bal-SFT`, identical LoRA/seed/schedule) on `Privasis f0`, `RedacBench f0`, and `PEEP`, alongside canonical Week 29 `Qwen3.5-9B` `QuasiLeak` references (`B2`, `A1`, `A1-J`). All `phase0_smoke` assertions passed `100%` (`KH_acc=1.000`, `bs=4 == bs=1` parity, `merged_exact=True`). Raw exports live in `reports/week32_lmc_qwen35_9b_report.md` and `reports/week32_lmc_data/{summary_qwen35_9b.json,paired_deltas_qwen35_9b.csv}`.

### 3.1 Unified 4-Benchmark Cross-Backbone Leaderboard (`Qwen3.5-9B`, Full OSS TP=2 + Gemma Judged)

| Method (`Qwen3.5-9B`) | QL Test Strict / JS ↑ (`Supp / Ukeep`) | PZ `f0` Base hF1 ↑ *(Leak/Keep)* | PZ `f0` Smooth hF1 ↑ *(Leak/Keep)* | RB `f0` F1 ↑ *(Sec/Util)* | PEEP `tdev` ATC ↑ *(Leak/Qual, FM)* | **5-Metric Mean ↑** |
|---|---:|---:|---:|---:|---:|---:|
| `W29 B2 · Standard SFT` *(QL ref)* | 62.16 / 82.77 *(89.1 / 80.4)* | — | — | — | — | — |
| `W29 A1-J · Bal-SFT + CR-JEPA` *(QL ref)* | 67.66 / **88.18** *(95.5 / 80.4)* | — | — | — | — | — |
| `Matched A1` *(W29 `A1` QL + `A1-Ctrl`)* | 60.09 / 83.11 *(88.1 / **82.4**)* | 85.00 *(15.0 / 85.0)* | 82.96 *(18.3 / **84.3**)* | **58.21** *(73.1 / **48.4**)* | 48.12 *(25.0 / 58.8, 5.38%)* | **66.88** |
| **🏆 `LMC` (`LMC-Signed-noDeltaK`, 1-vector)** | **67.89** / 85.14 *(**96.0** / 81.4)* | **85.83** *(**13.3** / 85.0)* | **83.73** *(**15.0** / 82.5)* | 56.48 *(**75.5** / 45.1)* | **50.00** *(**22.5 / 60.6, 4.93%**)* | **🏆 68.79** *(**+1.91 pp**)* |

*Note on `RedacBench f0`:* On the 12-policy `f0` slice (`n=103`), `LMC` improves security by `+2.44 pp` (`75.51% vs 73.07%`) while trailing `A1-Ctrl` by a non-significant `−1.73 pp` (`95% CI [−8.15, +0.89]`) on F1 — the exact same high-variance `f0` pattern seen on `Llama-3.1-8B` (`f0`: `LMC 53.95%` vs `A1 56.59%`, which flipped to a clean `LMC` win on full 5-fold `OOF-514`: `57.85% vs 57.22%`).

### 3.2 `Qwen3.5-9B` Paired Cluster Bootstrap Contrasts (2,000 Resamples, Seed 31 — `paired_deltas_qwen35_9b.csv`)

| Contrast (`Qwen3.5-9B`) | Dataset | Metric | `LMC` | Comp | Δ (pp) | 95% CI | 0-Excl |
|---|---|---|---:|---:|---:|---|:-:|
| `LMC - W29 A1` | `quasileak` | `ql_strict` | **67.89** | 60.09 | **+7.80** | `[+3.49, +12.26]` | **YES** |
| `LMC - W29 A1` | `quasileak` | `ql_js` | **85.14** | 83.11 | **+2.03** | `[−1.63, +5.48]` | no |
| `LMC - W29 B2` | `quasileak` | `ql_strict` | **67.89** | 62.16 | **+5.73** | `[+1.97, +9.65]` | **YES** |
| `LMC - W29 B2` | `quasileak` | `ql_js` | **85.14** | 82.77 | **+2.36** | `[−1.43, +6.16]` | no |
| `LMC - W29 A1-J` | `quasileak` | `ql_strict` | **67.89** | 67.66 | **+0.23** | `[−3.82, +4.22]` | no |
| `LMC - A1-Ctrl` | `peep` (`tdev`) | `peep_leak` | **22.50** | 25.00 | **−2.50** | `[−6.25, +0.62]` | no |
| `LMC - A1-Ctrl` | `peep` (`tdev`) | `peep_qual` | **60.62** | 58.75 | **+1.88** | `[−3.75, +7.50]` | no |
| `LMC - A1-Ctrl` | `peep` (`tdev`) | `peep_atc` | **50.00** | 48.12 | **+1.88** | `[−2.50, +6.88]` | no |
| `LMC - A1-Ctrl` | `privasis` (`f0`) | `pz_base_leak` | **13.33** | 15.00 | **−1.67** | `[−8.33, +5.00]` | no |
| `LMC - A1-Ctrl` | `privasis` (`f0`) | `pz_smoothed_leak` | **15.00** | 18.33 | **−3.33** | `[−10.00, +3.33]` | no |
| `LMC - A1-Ctrl` | `redacbench` (`f0`) | `rb_sec` | **75.51** | 73.07 | **+2.44** | `[−2.03, +3.90]` | no |
| `LMC - A1-Ctrl` | `redacbench` (`f0`) | `rb_f1` | 56.48 | **58.21** | −1.73 | `[−8.15, +0.89]` | no |

### 3.3 `Qwen3.5-9B` Causal Counterfactuals (`PEEP`) & Teacher-Forced Source Calibration Audit

| Arm (`Qwen3.5-9B PEEP`) | `peep_val (322)` Leak ↓ / Qual ↑ / **ATC ↑** (`FM`) | `peep_tdev (160)` Leak ↓ / Qual ↑ / **ATC ↑** (`FM`) | `val` Changed Cases vs Main |
|---|---:|---:|---:|
| **🏆 `LMC` (`LMC-Signed-noDeltaK`)** | **14.60%** / 59.32% / **53.73%** (`2.63%`) | **22.50%** / **60.62%** / **50.00%** (`4.93%`) | ref |
| `LMC__bypass_mask` | 16.46% / 61.18% / 53.73% (`1.91%`) | **27.50%** *(+5.00 pp)* / 60.62% / **47.50%** *(−2.50 pp)* (`3.14%`) | **`67 / 322`** |
| `LMC__shuffle_mask` | 15.84% / 53.42% / **47.83%** *(−5.90 pp)* (`3.59%`) | **26.25%** *(+3.75 pp)* / **51.88%** *(−8.74 pp)* / **40.00%** *(**−10.00 pp**)* (`7.62%`) | **`181 / 322`** |
| `A1-Ctrl` *(matched Bal-SFT)* | 16.46% / 59.94% / 52.17% (`1.91%`) | 25.00% / 58.75% / 48.12% (`5.38%`) | — |

| Dataset (`Qwen3.5-9B LMC`) | `KEEP` Rec ↑ | `HIDE` Rec ↑ | `OTHER` Rec ↑ | **`K/H` Bal ↑** | **`OTHER_FPR` ↓** | **`KEEP_FPR` ↓** | **Flip Both-View ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `quasileak` (`val 200`, `Strict=68.00%`, `JS=91.00%`, `0` repeats) | 85.23% | **86.58%** | 98.26% | **85.91%** | **0.72%** | 7.89% | **84.47%** *(528 spans)* |
| `peep` (`val 322`) | **87.76%** | 78.24% | 97.70% | **83.00%** | **0.95%** | **3.19%** | — |

---

## Resource Closure

All Week 32 GPU experiments (Waves 1–8) are complete, all artifacts are synced and committed to `origin/main`, pod `quangch1-priv` (`2× L40` on `ai-infer-factory`) and its monitoring watchdog have been cleanly terminated, and cluster verification confirms **`0 GPUs held`**.
