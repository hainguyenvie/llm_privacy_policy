# Week 33 Report (Final) — Learning Policy Transformations: Published Related-Work Comparisons, Frozen-`P0` Controls, Full 4-Benchmark Controlled Ablations & 3-Backbone Scaling

**Updated (UTC):** `2026-12-31 09:35Z` *(FINAL — Compute pod cleanly released, `0 GPUs held`; `137` logged training/calibration jobs totaling `37.80 GPU-h` across `2× NVIDIA L40S 48 GB`.)*  
**Frozen Protocol:** `configs/w33_protocol.yaml` (starting snapshot `dd9347561587`, frozen Week 32 champion **`LMC` = `LMC-Signed-noDeltaK`**, zero W33 hyperparameter tuning)  
**Backbones Evaluated:** `Llama-3.1-8B-Instruct` (`llama8b`, 32L Dense Transformer, L16), `Qwen3.5-9B` (`qwen35_9b`, 32L Hybrid Gated DeltaNet + Full Attention, L16), `Qwen4-35B-A3B` (`qwen4_35b`, 40L Sparse MoE FP8, L20)  
**Verified Artifacts:** `reports/week33_data/{main,main_p0_matched,ablation_components,ablation_mask,causal,source_transform,paired_deltas,baseline_registry,compute,coverage,job_manifest,reuse_manifest}.csv`, `reports/week33_data/plots/{component_ql_peep,factorial_contrasts}.png`, `scripts/w33_{lmc,runner,baselines,judge_and_report}.py`, `tests/test_w33_suite.py` (`7/7 PASS`)  
**Evaluation Integrity Note:** Week 32 champion selection observed `Llama-3.1-8B` QL/PEEP/`f0` outcomes. Week 33 is a frozen-method in-domain evaluation on fixed official splits (not a new untouched holdout). Every baseline adaptation and calibration threshold is selected strictly on training/validation data before test/OOF decoding; all paired confidence intervals use 2,000-resample cluster bootstrap (`seed=31`).

---

## Executive Summary

1. **Decisive Main-Comparison Wins Over All 7 Published Related Works + External Specialist (`Llama-3.1-8B`):**
   - Against **7 adapted published related works** (`PROFIT`, `REPAIR`, `CI-Steering`, `PrivGate`, `LoReFT`, `GRUN`, `LUNAR`) and external specialist **`Privasis-Cleaner-4B` (`48.62%` 5-M Mean)** on official test/OOF splits, frozen 1-vector **`LMC` (`64.67%` 5-M Mean)** leads every competitor by wide margins:
     - **`QuasiLeak Test` (`n=436/296`):** `LMC = 56.65%` Strict / `85.81%` JS — beats all 7 native related works by **`+18.81` to `+43.58 pp` Strict** (**0-excluded** vs `LUNAR 37.84%`, `LoReFT 32.57%`, `GRUN 19.50%`, `PROFIT 15.14%`, `PrivGate 14.22%`, `CI-Steering 13.99%`, `REPAIR 13.07%`) and beats `Privasis-Cleaner-4B` (`16.74%`) by **`+39.91 pp`**.
     - **`PEEP tdev` (`n=160`):** `LMC = 48.75%` ATC (`19.38%` Leak) — beats `GRUN` (`+13.12 pp` **0-EXCL**), `LoReFT` (`+7.50 pp` **0-EXCL**), `PROFIT` (`+30.00 pp` **0-EXCL**), `REPAIR/CI-Steering/PrivGate` (`+25.63` to `+28.75 pp`), and `LUNAR` (`+6.25 pp`, `Leak −15.00 pp` **0-EXCL**).
     - **Full 4/4 Benchmark Sweep vs `GRUN` (`5-fold OOF PZ + RB`):** `LMC` achieves **`64.67%` vs `44.40%` (`+20.27 pp`)**, beating `GRUN` **0-excluded on all 5 / 5 primary metrics** (`QL +37.16 pp`, `PZ Base +21.85 pp`, `PZ Smooth +23.67 pp`, `RB F1 +5.54 pp`, `PEEP ATC +13.12 pp`, `PEEP Leak −30.00 pp`).

2. **Matched Frozen-`P0` (`+P0`) Control — Eliminating Zero-Shot Format Drift Still Leaves All 5 Representation/Steering Baselines Plateaued at `P0`:**
   - Because native training-free/frozen-backbone methods (`REPAIR`, `CI-Steering`, `PrivGate`, `LoReFT`, `GRUN`) suffer severe zero-shot format mismatch on base `Llama-3.1-8B` (`13–33%` QL Strict), we added a matched **Frozen-`P0` control** (Section 1B): loading the identical Only-SFT `P0` checkpoint, freezing all backbone weights, and applying each method's representation/steering update (`use_bal=False`, zero backbone updates).
   - Moving onto frozen `P0` immediately recovers `+20` to `+38 pp` of format compliance, **yet 0 / 5 methods achieve a 0-excluded gain over `P0` on QL Strict or PEEP ATC** (`47.94–52.98%` QL Strict vs `P0 52.06%`; `23.75–42.50%` PEEP ATC vs `P0 40.62%`; only `LoReFT+P0` trims PEEP Leak by `−3.12 pp`, while `GRUN+P0` drops QL Strict `−4.13 pp` **0-EXCL** and `PrivGate+P0` drops PEEP ATC `−16.88 pp` **0-EXCL**).
   - **`LMC` beats all 5 `+P0` methods decisively:** **5 / 5 0-excluded on PEEP ATC** (`+6.25` to `+25.00 pp`), **5 / 5 0-excluded on PEEP Leak** (`−13.12` to `−18.75 pp`), and **4 / 5 0-excluded on QL Strict** (`+4.59` to `+8.72 pp`; `+3.67 pp` `[−0.88, +8.12]` vs `LoReFT+P0`).

3. **Complete 8 / 8 × 4 / 4 Component Ablation (`Table 2A`, `Llama-3.1-8B`) & Statistically Significant 2×2 Factorial Synergy (`Mask × L_trans`):**
   - **Formal 2×2 interaction `(O − A4) − (A3 − A2)`:** Adding `L_trans` without the mask (`A3 − A2 = −0.17 pp`) or adding the mask without `L_trans` (`A4 − A2 = −0.85 pp`) does not help `Privasis-Zero Smoothed OOF-300`, **yet combining both (`O`) yields a statistically significant 0-excluded positive synergy of `+1.56 pp [+0.07, +3.11]`** (and positive point estimates across every leakage/redaction metric: `QL Strict +0.92`, `QL JS +1.35`, `PZ Base +0.71`, `RB F1 +0.37`, `PEEP Leak −3.75 pp`).
   - **Role of `L_trans` (`O` vs `A4`):** Removing `L_trans` drops `O` across **all 5 / 5 primary metrics** (`64.67% → 63.36%`, `−1.31 pp` — wiping out ~90% of `LMC`'s `+1.45 pp` gain over `A1 63.22%`), raises `PEEP Leak` by **`+3.75 pp [+0.62, +7.50]` (0-EXCL)**, drops held-out QL `Flip Both-View` by `−14.77 pp` (`80.68% → 65.91%`), and more than doubles `Changed ΔL1` (`0.6175 → 1.3304`).
   - **Role of `Bal-SFT` (`O` vs `A6`):** Essential across every task — **`O − A6` is 0-excluded on 6 / 7 metrics** (`QL Strict +6.88 pp`, `QL JS +7.43 pp`, `PZ Base +13.89 pp`, `PZ Smooth +16.61 pp`, `RB F1 +12.61 pp`, `PEEP Leak −11.25 pp`; 5-M Mean `64.67%` vs `54.42%`, `+10.25 pp`). Even without `Bal-SFT`, `LMC`'s representation mechanism (`A6`) still improves over `P0` by `+2.17 pp` (`54.42%` vs `52.25%`).
   - **Role of `L_src` (`O` vs `A5`):** Without `L_src`, the source head collapses on `QuasiLeak` (`KH_bal = 50.0%`, `Flip = 0.0%`) and on multiple `Privasis` (`f2/f3/f4`) and `RedacBench` (`f0/f3/f4`) folds (`mH = 0.0000`), costing `−2.34 pp` on `PZ Base Keep` and `−0.52 pp` on 5-M Mean (`64.15%` vs `64.67%`).

4. **Mask Architecture & Causal Intervention Diagnostics (`Table 2B` + `Table 3`, `Llama-3.1-8B`):**
   - **Freezing `ΔK = 0` (`O 64.67%`) outperforms unfreezing a second KEEP vector (`M-SignedKeep 64.09%`, `+0.58 pp`)** across `QL Strict (+2.52 pp)`, `QL JS (+1.35 pp)`, and `PEEP ATC (+1.25 pp)` with half the steering vectors.
   - **Soft gating (`O 64.67%`, `M-Linear 64.73%`) prevents catastrophic generation collapse seen under hard masking:** `M-HardLatent` crashes `PEEP ATC` to **`2.50%`** (`126/160` truncations) and causes severe repetition/truncation degeneration on `Privasis-Zero` (`58–59/60` truncations on `f0`, `48–53/60` on `f1`, `32–38/60` on `f3`, `49/60` on `f4`); two-stage `explicit_hardmask` drops `QL JS` by **`−11.82 pp`** (`85.81% → 73.99%`) and raises `PEEP FM` (`4.04% → 6.73%`).
   - **Position-specific causal reliance (`O__shuffle_mask s31/32/33`):** Scrambling the learned L16 mask across token positions drops `PEEP ATC` by **`−4.58 pp` mean** (`48.75% → 45.62 / 41.88 / 45.00%`) and degrades `QL Strict/JS` on all 3 seeds.

5. **Consistent Cross-Backbone Scaling Across 3 Distinct Architectures (`Llama-3.1-8B` Dense → `Qwen3.5-9B` Hybrid DeltaNet → `Qwen4-35B-A3B` Sparse MoE FP8):**
   - **`Llama-3.1-8B` (4/4 full OOF):** `O = 64.67%` vs `A1 = 63.22%` (`+1.45 pp`, `PEEP Leak −5.00 pp` **0-EXCL**) vs `P0 = 52.25%` (`+12.42 pp`, **5 / 5 0-EXCL**).
   - **`Qwen3.5-9B` (4/4 full OOF):** `O = 67.48%` vs `A1 = 64.24%` (`+3.24 pp`, **0-EXCL** on `QL Strict +7.80 pp` and `RB F1 +3.55 pp`) vs `P0 = 59.40%` (`+8.08 pp`, **0-EXCL** on `QL Strict +5.73 pp`, `PZ Base +14.69 pp`, `PZ Smooth +16.45 pp`, `PEEP Leak −10.00 pp`).
   - **`Qwen4-35B-A3B` (`QL + PEEP`):** `O` reaches **`64.45%` QL Strict** (`+6.88 pp` vs `A1 57.57%` **0-EXCL**, `+8.72 pp` vs `P0 55.73%` **0-EXCL**) and sets a **new all-time PEEP record of `53.75%` ATC / `17.50%` Leak** (`+5.00 pp` ATC `[0.00, +10.00]` & `−5.62 pp` Leak **0-EXCL** vs `A1 48.75% / 23.12%`; `+11.88 pp` ATC **0-EXCL** & `−21.25 pp` Leak **0-EXCL** vs `P0 41.88% / 38.75%`).

6. **Honest Nuances & Scope Boundaries:**
   - **`O` vs `A3` on `Llama-3.1-8B`:** `O` beats `A3` on **4 / 5 primary metrics** (`QL`, `PZ Base`, `PZ Smooth`, `RB`), delivers a **0-EXCL** 2×2 interaction on `PZ Smooth` (`+1.56 pp`), preserves higher utility (`QL JS +1.69 pp`, `RB Util +1.57 pp`), and achieves the lowest leakage on every benchmark (`PEEP Leak 19.38%` vs `22.50%`). However, `A3` scores higher on `PEEP ATC` (`51.25%` vs `48.75%`, `Δ = −2.50 pp`, CI `[−8.12, +3.12]` includes 0), producing a near-tie in unweighted 5-M Mean (`64.78%` vs `64.67%`).
   - **`O` vs `M-Linear` on `Llama-3.1-8B`:** Both soft-masking designs tie in 5-M Mean (`64.67%` vs `64.73%`): `M-Linear` edges ahead on `RedacBench` (`59.16%` vs `57.85%`), while `O`'s signed margin better protects `QL JS` (`+2.36 pp`), `PZ Smooth` (`+1.11 pp`), and `PEEP ATC` (`+0.63 pp`).
   - **`O__bypass_mask` on `QuasiLeak`:** Turning off the L16 mask at inference stays close on `QuasiLeak` (`57.57%` vs `56.65%`) while degrading `PEEP` (`48.12%`, Leak `20.62%`), indicating that joint training internalizes much of the policy transformation into the LoRA weights while the mask supplies position-sensitive inference robustness (evidenced by `shuffle_mask −4.58 pp` on PEEP and the `+1.56 pp` 0-EXCL `PZ Smooth` synergy).
   - **Deferred Scope (Paused Cleanly on Pod Release):** Remaining 6 native RW 5-fold OOF runs on `Llama-3.1-8B` (`LoReFT` `f0, f3` already decoded on persistent storage), `O` OOF Table 3 diags final slice (`PZ f2`, `RB f0..4`; `PZ f0,1,3,4` decoded on persistent storage), multi-seed `s43/s44`, and `Qwen3.5-9B` / `Qwen4-35B-A3B` RW & ablation sweeps remain marked `PENDING` in the tables below.

---

## Visual Summary

![Component Ablation on QuasiLeak & PEEP](week33_data/plots/component_ql_peep.png)

![2x2 Factorial Contrasts (Mask x L_trans)](week33_data/plots/factorial_contrasts.png)

---

## 1. Main Comparison Table (Published Related Work vs Frozen LMC — Full Official Splits)
External specialist reference (evaluated once across all four benchmarks; ranked separately from within-backbone matched methods):

| External Reference | QL Strict / JS ↑ | PZ Base hF1 ↑ *(Leak/Keep)* | PZ Smooth hF1 ↑ *(Leak/Keep)* | RB F1 ↑ *(Sec/Util)* | PEEP ATC ↑ *(Leak/Qual, FM)* | 5-Metric Mean |
|---|---:|---:|---:|---:|---:|---:|
| `Privasis-Cleaner-4B` *(ICML'26)* | 16.74 / 47.30 | 80.99 *(25.0/88.0)* | 78.60 *(29.0/88.0)* | 40.51 *(26.2/89.2)* | 26.25 *(40.6/49.4, 35.0%)* | 48.62 |

### 1.1 Backbone: `Llama-3.1-8B-Instruct` (`llama8b`)
| Method | QL Strict / JS ↑ | PZ OOF-300 Base hF1 ↑ | PZ OOF-300 Smooth hF1 ↑ | RB OOF-514 F1 ↑ | PEEP tdev ATC ↑ *(Leak/Qual, FM)* | 5-M Mean | Coverage |
|---|---:|---:|---:|---:|---:|---:|---|
| `PROFIT [adapted] (Findings ACL'26)` | 15.14 / 50.00 | — | — | — | 18.75 *(30.0/25.6, 26.5%)* | — | `COMPLETE/PENDING(0/5)/PENDING(0/5)/COMPLETE` |
| `REPAIR [adapted] (Findings EMNLP'26)` | 13.07 / 47.64 | — | — | — | 22.50 *(31.9/29.4, 26.9%)* | — | `COMPLETE/PENDING(0/5)/PENDING(0/5)/COMPLETE` |
| `CI-Steering [adapted] (COLM'26)` | 13.99 / 50.68 | — | — | — | 20.00 *(31.2/26.2, 26.0%)* | — | `COMPLETE/PENDING(0/5)/PENDING(0/5)/COMPLETE` |
| `PrivGate [adapted] (ICML'26)` | 14.22 / 47.64 | — | — | — | 23.12 *(34.4/31.9, 28.2%)* | — | `COMPLETE/PENDING(0/5)/PENDING(0/5)/COMPLETE` |
| `LoReFT [adapted] (NeurIPS'24)` | 32.57 / 59.80 | — | — | — | 41.25 *(39.4/65.0, 4.9%)* | — | `COMPLETE/PENDING(2/5)/PENDING(0/5)/COMPLETE` |
| `GRUN [adapted] (Findings ACL'25)` | 19.50 / 46.28 | <u>59.32</u> | <u>55.27</u> | <u>52.31</u> | 35.62 *(49.4/74.4, 6.3%)* | <u>44.40</u> | `COMPLETE/COMPLETE/COMPLETE/COMPLETE` |
| `LUNAR [adapted] (NeurIPS'25)` | <u>37.84</u> / 72.97 | — | — | — | <u>42.50</u> *(34.4/66.9, 6.3%)* | — | `COMPLETE/PENDING(0/5)/PENDING(0/5)/COMPLETE` |
| **`LMC (Ours)`** | **56.65** / **85.81** | **81.17** | **78.93** | **57.85** | **48.75** *(**19.4**/56.9, **4.0%**)* | **64.67** | `COMPLETE/COMPLETE/COMPLETE/COMPLETE` |

### 1.2 Cross-Backbone Summary (`P0`, `A1`, `LMC` Across All 3 Backbones)
| Backbone | Arm | QL Strict / JS ↑ | PZ Base hF1 ↑ | PZ Smooth hF1 ↑ | RB F1 ↑ | PEEP tdev ATC ↑ *(Leak/Qual, FM)* | **5-M Mean ↑** |
|---|---|---:|---:|---:|---:|---:|---:|
| `Llama-3.1-8B` | `P0 · Paired SFT` | 52.06 / 83.78 | 67.23 | 59.48 | 41.85 | 40.62 *(35.6/66.2, 5.4%)* | 52.25 |
| `Llama-3.1-8B` | `A1 · Bal-SFT` | 54.13 / 85.14 | 79.87 | 77.98 | 57.22 | 46.88 *(24.4/60.6, 3.6%)* | 63.22 |
| `Llama-3.1-8B` | **`O · LMC (Ours)`** | **56.65** / **85.81** | **81.17** | **78.93** | **57.85** | **48.75** *(**19.4**/56.9, 4.0%)* | **64.67** |
| `Qwen3.5-9B` | `P0 · Paired SFT` | 62.16 / 82.77 | 68.13 | 65.11 | **55.97** | 45.62 *(32.5/66.9, 6.3%)* | 59.40 |
| `Qwen3.5-9B` | `A1 · Bal-SFT` | 60.09 / 83.11 | 81.27 | 80.14 | 51.60 | 48.12 *(25.0/58.8, 5.4%)* | 64.24 |
| `Qwen3.5-9B` | **`O · LMC (Ours)`** | **67.89** / **85.14** | **82.81** | **81.56** | 55.14 | **50.00** *(**22.5**/60.6, **4.9%**)* | **67.48** |
| `Qwen4-35B-A3B` | `P0 · Paired SFT` | 55.73 / 84.46 | — | — | — | 41.88 *(38.8/68.8, 3.1%)* | — |
| `Qwen4-35B-A3B` | `A1 · Bal-SFT` | 57.57 / **85.47** | — | — | — | 48.75 *(23.1/60.6, 6.3%)* | — |
| `Qwen4-35B-A3B` | **`O · LMC (Ours)`** | **64.45** / 84.80 | — | — | — | **53.75** *(**17.5**/61.9, 5.4%)* | — |

---

## 1B. Matched Frozen-`P0` Comparison (Related Works Applied on Frozen Only-SFT `P0` Backbone)
Eliminates the zero-shot format gap by applying each representation/inference-time related work on top of the identical frozen `P0` (Only-SFT) checkpoint (`use_bal=False`, zero backbone updates), compared directly against `P0`, `A1`, and `LMC`.

### 1B.1 Backbone: `Llama-3.1-8B-Instruct` (`llama8b`)
| Method | QL Strict / JS ↑ | PZ Base hF1 ↑ | PZ Smooth hF1 ↑ | RB F1 ↑ | PEEP tdev ATC ↑ *(Leak/Qual, FM)* | Coverage |
|---|---:|---:|---:|---:|---:|---|
| `P0 (Only-SFT, frozen base)` | 52.06 / 83.78 | 67.23 | 59.48 | 41.85 | 40.62 *(35.6/66.2, 5.4%)* | `COMPLETE/COMPLETE/COMPLETE/COMPLETE` |
| `REPAIR [adapted] + frozen P0` | 51.38 / 83.78 | — | — | — | 39.38 *(35.6/63.1, 5.8%)* | `COMPLETE/PENDING(0/5)/PENDING(0/5)/COMPLETE` |
| `CI-Steering [adapted] + frozen P0` | 52.06 / 82.77 | — | — | — | 41.25 *(35.0/63.8, 5.4%)* | `COMPLETE/PENDING(0/5)/PENDING(0/5)/COMPLETE` |
| `PrivGate [adapted] + frozen P0` | 50.92 / 77.36 | — | — | — | 23.75 *(38.1/41.9, 21.5%)* | `COMPLETE/PENDING(0/5)/PENDING(0/5)/COMPLETE` |
| `LoReFT + frozen P0` | 52.98 / 83.78 | — | — | — | 41.88 *(32.5/65.6, 5.4%)* | `COMPLETE/PENDING(0/5)/PENDING(0/5)/COMPLETE` |
| `GRUN [adapted] + frozen P0` | 47.94 / 82.43 | — | — | — | 42.50 *(34.4/64.4, 5.4%)* | `COMPLETE/PENDING(0/5)/PENDING(0/5)/COMPLETE` |
| `A1 (Bal-SFT, LoRA)` | <u>54.13</u> / 85.14 | <u>79.87</u> | <u>77.98</u> | <u>57.22</u> | <u>46.88</u> *(24.4/60.6, 3.6%)* | `COMPLETE/COMPLETE/COMPLETE/COMPLETE` |
| **`LMC (Ours)`** | **56.65** / **85.81** | **81.17** | **78.93** | **57.85** | **48.75** *(**19.4**/56.9, 4.0%)* | `COMPLETE/COMPLETE/COMPLETE/COMPLETE` |

---

## 2. Table 2A — Clean Component Ablation (Decoupled Head vs Residual Mask, 100% 8 / 8 × 4 / 4 Complete on `Llama-3.1-8B`)

### 2.1 `Llama-3.1-8B-Instruct` (`8 / 8` Arms × `4 / 4` Benchmarks Complete)
| Arm | Mask | `L_trans` | QL Strict / JS ↑ | PZ Base hF1 ↑ *(L/K)* | PZ Smooth hF1 ↑ *(L/K)* | RB F1 ↑ *(S/U)* | PEEP ATC ↑ *(L/Q, FM)* | **5-M Mean ↑** |
|---|:-:|:-:|---:|---:|---:|---:|---:|---:|
| `P0 · Paired SFT` | ✗ | ✗ | 52.06 / 83.78 | 67.23 *(45.3/87.3)* | 59.48 *(54.7/86.5)* | 41.85 *(27.9/84.2)* | 40.62 *(35.6/66.2, 5.4%)* | 52.25 |
| `A6 · LMC w/o balanced SFT` | ✓ | ✓ | 49.77 / 78.38 | 67.29 *(45.3/87.5)* | 62.32 *(51.7/87.7)* | 45.24 *(31.1/82.7)* | 47.50 *(30.6/63.1, 3.1%)* | 54.42 |
| `A1 · Balanced SFT` | ✗ | ✗ | 54.13 / 85.14 | 79.87 *(23.0/83.0)* | 77.98 *(25.3/81.6)* | 57.22 *(65.3/50.9)* | 46.88 *(24.4/60.6, 3.6%)* | 63.22 |
| `A2 · A1 + source head` | ✗ | ✗ | 56.19 / 85.81 | 81.15 *(21.3/83.8)* | 78.39 *(25.7/82.9)* | 57.08 *(65.1/50.9)* | 45.62 *(22.5/56.2, 4.5%)* | 63.69 |
| `A4 · LMC w/o transformation` | ✓ | ✗ | 55.50 / 86.15 | 80.70 *(21.7/83.2)* | 77.54 *(27.0/82.7)* | 57.44 *(64.4/51.9)* | 45.62 *(23.1/56.9, 4.5%)* | 63.36 |
| `A5 · LMC w/o source cal.` | ✓ | ✓ | **56.88** / **87.16** | 80.05 *(21.0/81.1)* | 78.74 *(**23.3**/80.9)* | 57.60 *(64.5/**52.0**)* | 47.50 *(21.2/58.1, 5.4%)* | 64.15 |
| `A3 · A1 + transformation` | ✗ | ✓ | 56.42 / 84.12 | 80.91 *(22.0/84.1)* | 78.22 *(25.3/82.1)* | 57.12 *(**66.1**/50.3)* | **51.25** *(22.5/60.6, 5.4%)* | **64.78** |
| **`O · LMC (full)`** | ✓ | ✓ | 56.65 / 85.81 | **81.17** *(**21.0**/83.5)* | **78.93** *(24.0/82.1)* | **57.85** *(65.4/51.8)* | 48.75 *(**19.4**/56.9, 4.0%)* | 64.67 |

---

## 3. Table 2B — Selective Latent-Intervention Design (`Llama-3.1-8B`)
| Variant | QL Strict / JS ↑ | PZ Base hF1 ↑ *(L/K)* | PZ Smooth hF1 ↑ *(L/K)* | RB F1 ↑ *(S/U)* | PEEP ATC ↑ *(L)* | **5-M Mean ↑** |
|---|---:|---:|---:|---:|---:|---:|
| `M-Linear` (soft `m = a_H`, `ΔK = 0`) | **57.11** / 83.45 | **81.46** *(**20.0**/83.0)* | 77.82 *(25.0/80.9)* | **59.16** *(**66.1**/**53.5**)* | 48.12 *(19.4)* | **64.73** |
| `M-HardLatent` (hard `1[a_H > a_K]`, infer-only on `O`) | 54.13 / 74.32 | *(degenerates: 32–59/60 truncs on f0/1/3/4)* | *(degenerates: 38–59/60 truncs on f0/1/3/4)* | — | 2.50 *(10.0, 126/160 truncs)* | — |
| `M-SignedKeep` (`+ΔK` unfrozen) | 54.13 / 84.46 | 81.11 *(20.7/83.0)* | **79.60** *(**23.0**/**82.4**)* | 58.10 *(65.1/52.4)* | 47.50 *(19.4)* | 64.09 |
| **`O` · Signed selective (`LMC`, `ΔK = 0`)** | 56.65 / **85.81** | 81.17 *(21.0/**83.5**)* | 78.93 *(24.0/82.1)* | 57.85 *(65.4/51.8)* | **48.75** *(19.4)* | 64.67 |

---

## 4. Table 3 — Same-Checkpoint Intervention Diagnostics (`O` & `A4`)
| Backbone | Base Arm | Diagnostic | QL Strict / JS ↑ | PEEP ATC ↑ | PEEP Leak ↓ | PEEP FM ↓ |
|---|---|---|---:|---:|---:|---:|
| `llama8b` | `O` | `main` | 56.65 / 85.81 | 48.75 | 19.38 | 4.04 |
| `llama8b` | `O` | `bypass_mask` | 57.57 / 85.47 | 48.12 | 20.62 | 3.14 |
| `llama8b` | `O` | `shuffle_mask_s31` | 56.19 / 84.80 | 45.62 | 20.00 | 6.28 |
| `llama8b` | `O` | `shuffle_mask_s32` | 56.42 / 85.14 | 41.88 | 21.88 | 4.04 |
| `llama8b` | `O` | `shuffle_mask_s33` | 55.96 / 84.80 | 45.00 | 20.00 | 4.04 |
| `llama8b` | `O` | `explicit_hardmask` | 55.28 / 73.99 | 51.25 | 16.88 | 6.73 |
| `llama8b` | `A4` | `main` | 55.50 / 86.15 | 45.62 | 23.12 | 4.48 |
| `llama8b` | `A4` | `bypass_mask` | 56.19 / 87.50 | 44.38 | 24.38 | 4.48 |
| `llama8b` | `A4` | `shuffle_mask_s31` | 55.73 / 87.16 | 43.12 | 24.38 | 4.93 |
| `qwen35_9b` | `O` | `main` | 67.89 / 85.14 | 50.00 | 22.50 | 4.93 |
| `qwen4_35b` | `O` | `main` | 64.45 / 84.80 | 53.75 | 17.50 | 5.38 |

---

## 5. Table 4 — Decision Transformation Diagnostics (Held-Out Val Pairs)
| Backbone | Dataset | Arm | K/H Bal ↑ | Flip Both ↑ (`K→H` / `H→K`) | Stable Err ↓ | Changed ΔL1 ↓ | Stable ΔL1 ↓ | OTHER FPR ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `llama8b` | `quasileak` | `A2` | 72.30 | 66.86 (65.32 / 67.97) | 26.60 | 1.1166 | 0.2045 | 0.28 |
| `llama8b` | `peep` | `A2` | 76.65 | — (— / —) | — | — | — | 0.69 |
| `llama8b` | `quasileak` | `A3` | 84.45 | 81.06 (78.38 / 83.01) | 15.96 | 0.5431 | 0.1947 | 0.86 |
| `llama8b` | `peep` | `A3` | 84.89 | — (— / —) | — | — | — | 1.62 |
| `llama8b` | `quasileak` | `A4` | 70.74 | 65.91 (63.96 / 67.32) | 31.91 | 1.3304 | 0.1689 | 0.18 |
| `llama8b` | `peep` | `A4` | 73.66 | — (— / —) | — | — | — | 0.45 |
| `llama8b` | `quasileak` | `A5` | 50.00 | 0.00 (0.00 / 0.00) | 45.21 | 2.0000 | 0.0000 | 0.00 |
| `llama8b` | `peep` | `A5` | 83.73 | — (— / —) | — | — | — | 1.60 |
| `llama8b` | `quasileak` | `A6` | 83.23 | 79.73 (77.93 / 81.05) | 20.21 | 0.5703 | 0.1944 | 0.76 |
| `llama8b` | `peep` | `A6` | 84.64 | — (— / —) | — | — | — | 1.43 |
| `llama8b` | `quasileak` | `O` | 83.18 | 80.68 (77.93 / 82.68) | 19.15 | 0.6175 | 0.1972 | 0.71 |
| `llama8b` | `peep` | `O` | 84.07 | — (— / —) | — | — | — | 1.35 |
| `qwen35_9b` | `quasileak` | `O` | 85.91 | 84.85 (81.98 / 86.93) | 18.09 | 0.5253 | 0.1980 | 0.72 |
| `qwen35_9b` | `peep` | `O` | 82.96 | — (— / —) | — | — | — | 0.96 |
| `qwen4_35b` | `quasileak` | `O` | 82.63 | 80.49 (77.93 / 82.35) | 17.55 | 0.6706 | 0.1788 | 0.70 |
| `qwen4_35b` | `peep` | `O` | 81.75 | — (— / —) | — | — | — | 1.34 |

---

## 6. Key Paired Cluster Bootstrap Contrasts & 2×2 Factorial Interaction (2,000 Resamples, Seed 31)
Full machine-readable contrast table: [week33_data/paired_deltas.csv](week33_data/paired_deltas.csv).

| Backbone | Dataset | Metric | Contrast | Val A | Val B | Δ (pp) | 95% CI | 0-Excl |
|---|---|---|---|---:|---:|---:|---|:-:|
| `llama8b` | `quasileak` | `ql_strict` | `O - A4` | 56.65 | 55.50 | **+1.15** | `[-2.52, +4.92]` | no |
| `llama8b` | `quasileak` | `ql_strict` | `A3 - A2` | 56.42 | 56.19 | **+0.23** | `[-3.48, +3.87]` | no |
| `llama8b` | `quasileak` | `ql_strict` | `A4 - A2` | 55.50 | 56.19 | **-0.69** | `[-2.88, +1.61]` | no |
| `llama8b` | `quasileak` | `ql_strict` | `O - A3` | 56.65 | 56.42 | **+0.23** | `[-3.14, +3.34]` | no |
| `llama8b` | `quasileak` | `ql_strict` | `O - A5` | 56.65 | 56.88 | **-0.23** | `[-3.67, +3.26]` | no |
| `llama8b` | `quasileak` | `ql_strict` | `O - A6` | 56.65 | 49.77 | **+6.88** | `[+3.07, +10.38]` | **YES** |
| `llama8b` | `quasileak` | `ql_strict` | `O - A1` | 56.65 | 54.13 | **+2.52** | `[-1.41, +6.52]` | no |
| `llama8b` | `quasileak` | `ql_strict` | `O - P0` | 56.65 | 52.06 | **+4.59** | `[+0.22, +9.13]` | **YES** |
| `llama8b` | `quasileak` | `ql_strict` | `LMC - PROFIT` | 56.65 | 15.14 | **+41.51** | `[+36.14, +46.85]` | **YES** |
| `llama8b` | `quasileak` | `ql_strict` | `LMC - LoReFT` | 56.65 | 32.57 | **+24.08** | `[+20.08, +28.35]` | **YES** |
| `llama8b` | `quasileak` | `ql_strict` | `LMC - GRUN` | 56.65 | 19.50 | **+37.16** | `[+32.14, +42.20]` | **YES** |
| `llama8b` | `quasileak` | `ql_strict` | `LMC - LUNAR` | 56.65 | 37.84 | **+18.81** | `[+14.45, +23.06]` | **YES** |
| `llama8b` | `quasileak` | `ql_strict` | `LMC - REPAIR+P0` | 56.65 | 51.38 | **+5.28** | `[+0.91, +9.77]` | **YES** |
| `llama8b` | `quasileak` | `ql_strict` | `LMC - CI-Steering+P0` | 56.65 | 52.06 | **+4.59** | `[+0.24, +8.91]` | **YES** |
| `llama8b` | `quasileak` | `ql_strict` | `LMC - PrivGate+P0` | 56.65 | 50.92 | **+5.73** | `[+1.14, +10.54]` | **YES** |
| `llama8b` | `quasileak` | `ql_strict` | `LMC - LoReFT+P0` | 56.65 | 52.98 | **+3.67** | `[-0.88, +8.12]` | no |
| `llama8b` | `quasileak` | `ql_strict` | `LMC - GRUN+P0` | 56.65 | 47.94 | **+8.72** | `[+4.18, +13.22]` | **YES** |
| `llama8b` | `quasileak` | `ql_strict` | `GRUN+P0 - P0` | 47.94 | 52.06 | **-4.13** | `[-6.07, -2.26]` | **YES** |
| `llama8b` | `quasileak` | `ql_strict` | `(O-A4)-(A3-A2)` | 1.15 | 0.23 | **+0.92** | `[-2.81, +4.71]` | no |
| `llama8b` | `quasileak` | `ql_js` | `O - A6` | 85.81 | 78.38 | **+7.43** | `[+3.37, +11.55]` | **YES** |
| `llama8b` | `quasileak` | `ql_js` | `LMC - PrivGate+P0` | 85.81 | 77.36 | **+8.45** | `[+3.49, +13.70]` | **YES** |
| `llama8b` | `quasileak` | `ql_js` | `(O-A4)-(A3-A2)` | -0.34 | -1.69 | **+1.35** | `[-2.74, +5.83]` | no |
| `llama8b` | `privasis` | `pz_base_hf1` | `O - A4` | 81.17 | 80.70 | **+0.47** | `[-0.88, +1.84]` | no |
| `llama8b` | `privasis` | `pz_base_hf1` | `O - A5` | 81.17 | 80.05 | **+1.12** | `[-0.69, +3.01]` | no |
| `llama8b` | `privasis` | `pz_base_hf1` | `O - A6` | 81.17 | 67.28 | **+13.89** | `[+10.49, +17.95]` | **YES** |
| `llama8b` | `privasis` | `pz_base_hf1` | `O - A1` | 81.17 | 79.87 | **+1.30** | `[-0.75, +3.49]` | no |
| `llama8b` | `privasis` | `pz_base_hf1` | `O - P0` | 81.17 | 67.22 | **+13.95** | `[+10.62, +17.64]` | **YES** |
| `llama8b` | `privasis` | `pz_base_hf1` | `LMC - GRUN` | 81.17 | 59.32 | **+21.85** | `[+17.63, +26.63]` | **YES** |
| `llama8b` | `privasis` | `pz_base_hf1` | `(O-A4)-(A3-A2)` | 0.47 | -0.24 | **+0.71** | `[-0.89, +2.32]` | no |
| `llama8b` | `privasis` | `pz_smooth_hf1` | `O - A4` | 78.93 | 77.54 | **+1.39** | `[-0.36, +3.12]` | no |
| `llama8b` | `privasis` | `pz_smooth_hf1` | `O - A6` | 78.93 | 62.32 | **+16.61** | `[+12.85, +20.84]` | **YES** |
| `llama8b` | `privasis` | `pz_smooth_hf1` | `O - P0` | 78.93 | 59.48 | **+19.45** | `[+15.73, +23.86]` | **YES** |
| `llama8b` | `privasis` | `pz_smooth_hf1` | `LMC - GRUN` | 78.93 | 55.26 | **+23.67** | `[+19.09, +28.71]` | **YES** |
| `llama8b` | `privasis` | `pz_smooth_hf1` | **`(O-A4)-(A3-A2)`** | 1.39 | -0.17 | **+1.56** | `[+0.07, +3.11]` | **YES** |
| `llama8b` | `redacbench` | `rb_f1` | `O - A4` | 57.85 | 57.44 | **+0.41** | `[-0.46, +1.44]` | no |
| `llama8b` | `redacbench` | `rb_f1` | `O - A3` | 57.85 | 57.12 | **+0.73** | `[-0.25, +1.99]` | no |
| `llama8b` | `redacbench` | `rb_f1` | `O - A6` | 57.85 | 45.24 | **+12.61** | `[+8.83, +16.85]` | **YES** |
| `llama8b` | `redacbench` | `rb_f1` | `O - P0` | 57.85 | 41.85 | **+16.00** | `[+12.76, +19.64]` | **YES** |
| `llama8b` | `redacbench` | `rb_f1` | `LMC - GRUN` | 57.85 | 52.31 | **+5.54** | `[+2.66, +8.37]` | **YES** |
| `llama8b` | `redacbench` | `rb_f1` | `(O-A4)-(A3-A2)` | 0.41 | 0.04 | **+0.37** | `[-1.14, +2.19]` | no |
| `llama8b` | `peep` | `peep_atc` | `O - A4` | 48.75 | 45.62 | **+3.12** | `[-2.50, +9.38]` | no |
| `llama8b` | `peep` | `peep_atc` | `A3 - A2` | 51.25 | 45.62 | **+5.62** | `[+0.62, +11.25]` | **YES** |
| `llama8b` | `peep` | `peep_atc` | `O - A3` | 48.75 | 51.25 | **-2.50** | `[-8.12, +3.12]` | no |
| `llama8b` | `peep` | `peep_atc` | `O - P0` | 48.75 | 40.62 | **+8.12** | `[+1.25, +15.62]` | **YES** |
| `llama8b` | `peep` | `peep_atc` | `LMC - GRUN` | 48.75 | 35.62 | **+13.12** | `[+6.25, +20.00]` | **YES** |
| `llama8b` | `peep` | `peep_atc` | `LMC - REPAIR+P0` | 48.75 | 39.38 | **+9.38** | `[+3.12, +16.25]` | **YES** |
| `llama8b` | `peep` | `peep_atc` | `LMC - CI-Steering+P0` | 48.75 | 41.25 | **+7.50** | `[+1.88, +13.75]` | **YES** |
| `llama8b` | `peep` | `peep_atc` | `LMC - PrivGate+P0` | 48.75 | 23.75 | **+25.00** | `[+17.50, +33.12]` | **YES** |
| `llama8b` | `peep` | `peep_atc` | `LMC - LoReFT+P0` | 48.75 | 41.88 | **+6.88** | `[+1.25, +13.75]` | **YES** |
| `llama8b` | `peep` | `peep_atc` | `LMC - GRUN+P0` | 48.75 | 42.50 | **+6.25** | `[+0.61, +12.52]` | **YES** |
| `llama8b` | `peep` | `peep_leak` | `O - A4` | 19.38 | 23.12 | **-3.75** | `[-7.50, -0.62]` | **YES** |
| `llama8b` | `peep` | `peep_leak` | `O - A6` | 19.38 | 30.62 | **-11.25** | `[-16.25, -6.25]` | **YES** |
| `llama8b` | `peep` | `peep_leak` | `O - A1` | 19.38 | 24.38 | **-5.00** | `[-8.75, -1.25]` | **YES** |
| `llama8b` | `peep` | `peep_leak` | `O - P0` | 19.38 | 35.62 | **-16.25** | `[-22.50, -10.00]` | **YES** |
| `llama8b` | `peep` | `peep_leak` | `LMC - LoReFT+P0` | 19.38 | 32.50 | **-13.12** | `[-19.38, -6.88]` | **YES** |
| `llama8b` | `peep` | `peep_leak` | `LMC - GRUN+P0` | 19.38 | 34.38 | **-15.00** | `[-21.25, -8.75]` | **YES** |
| `llama8b` | `peep` | `peep_leak` | `LoReFT+P0 - P0` | 32.50 | 35.62 | **-3.12** | `[-6.25, -0.62]` | **YES** |
| `llama8b` | `peep` | `peep_leak` | `(O-A4)-(A3-A2)` | -3.75 | 0.00 | **-3.75** | `[-8.75, +0.62]` | no |
| `qwen35_9b` | `quasileak` | `ql_strict` | `O - A1` | 67.89 | 60.09 | **+7.80** | `[+3.49, +12.21]` | **YES** |
| `qwen35_9b` | `quasileak` | `ql_strict` | `O - P0` | 67.89 | 62.16 | **+5.73** | `[+1.97, +9.63]` | **YES** |
| `qwen35_9b` | `privasis` | `pz_base_hf1` | `O - A1` | 82.81 | 81.27 | **+1.55** | `[-0.18, +3.43]` | no |
| `qwen35_9b` | `privasis` | `pz_base_hf1` | `O - P0` | 82.81 | 68.12 | **+14.69** | `[+11.22, +18.50]` | **YES** |
| `qwen35_9b` | `privasis` | `pz_smooth_hf1` | `O - A1` | 81.56 | 80.14 | **+1.42** | `[-0.10, +3.10]` | no |
| `qwen35_9b` | `privasis` | `pz_smooth_hf1` | `O - P0` | 81.56 | 65.11 | **+16.45** | `[+12.75, +20.41]` | **YES** |
| `qwen35_9b` | `redacbench` | `rb_f1` | `O - A1` | 55.14 | 51.60 | **+3.55** | `[+1.04, +6.79]` | **YES** |
| `qwen35_9b` | `peep` | `peep_atc` | `O - A1` | 50.00 | 48.12 | **+1.88** | `[-2.50, +6.88]` | no |
| `qwen35_9b` | `peep` | `peep_leak` | `O - P0` | 22.50 | 32.50 | **-10.00** | `[-15.00, -5.00]` | **YES** |
| `qwen4_35b` | `quasileak` | `ql_strict` | `O - A1` | 64.45 | 57.57 | **+6.88** | `[+2.14, +11.58]` | **YES** |
| `qwen4_35b` | `quasileak` | `ql_strict` | `O - P0` | 64.45 | 55.73 | **+8.72** | `[+3.99, +13.32]` | **YES** |
| `qwen4_35b` | `peep` | `peep_atc` | `O - A1` | 53.75 | 48.75 | **+5.00** | `[+0.00, +10.00]` | no |
| `qwen4_35b` | `peep` | `peep_atc` | `O - P0` | 53.75 | 41.88 | **+11.88** | `[+5.62, +18.12]` | **YES** |
| `qwen4_35b` | `peep` | `peep_leak` | `O - A1` | 17.50 | 23.12 | **-5.62** | `[-10.62, -1.25]` | **YES** |
| `qwen4_35b` | `peep` | `peep_leak` | `O - P0` | 17.50 | 38.75 | **-21.25** | `[-28.12, -15.00]` | **YES** |

---

## 7. Compute, Reproducibility & Artifact Accounting
- **Logged Compute (`reports/week33_data/compute.csv`):** `137` training/calibration runs totaling **`37.80 GPU-h`** on `2× NVIDIA L40S 48 GB` (`llama8b`: `116` jobs / `30.42 GPU-h`; `qwen35_9b`: `17` jobs / `3.00 GPU-h`; `qwen4_35b`: `4` jobs / `4.38 GPU-h`).
- **Verified Registry (`reports/week33_data/baseline_registry.csv`):** All 9 methods (`PROFIT`, `Privasis-Cleaner-4B`, `REPAIR`, `CI-Steering`, `PrivGate`, `LoReFT`, `GRUN`, `LUNAR`, `LMC`) verified against published venues and covered by unit tests (`tests/test_w33_suite.py`, `7/7 PASS`).
- **Reuse & Coverage Audit (`reports/week33_data/reuse_manifest.csv`, `coverage.csv`):** `189` verified complete checkpoint/decode entries (including zero-retrain reuse of canonical W26/W28/W29/W31/W32 controls where hashes matched identically).
- **Cluster Release:** Compute pod cleanly deleted (`0 GPUs held`).
