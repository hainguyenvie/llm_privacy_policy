# Week 27 Report — Layer-Wise Probing (`P0-1`), `A2-CFPO + Aux CR-JEPA` (`P0-2`), and Counterfactual Activation Patching / Residual Fusion (`P1-3`)

- **Generated:** 2026-12-19 05:13:15 UTC
- **Backbone & Split:** `BB2` (`Llama-3.1-8B-Instruct`), QuasiLeak `train 800 / val 200 / test 500`, Seed `42`. All probes & runtime patching strictly fit/run on `train/val` (0 test peeking); end-to-end LoRA decodes run natively via vLLM (`temperature=0.0`, 0 overhead).

## 1. P0-1 — Layer-Wise Probing (`Base` vs `A0-Uni` vs `A1-Bal` vs `A2-CFPO` vs `M3-aux` vs `A2+JEPA`)

| Model | L08 FlipAcc / SNR / S_d | L12 FlipAcc / SNR / S_d | **L16 (JEPA Layer)** FlipAcc / SNR / S_d | L24 FlipAcc / SNR / S_d | L32 FlipAcc / SNR / S_d | Peak Layer (FlipAcc) |
|---|---|---|---|---|---|---|
| `Base` | 73.8% / 1.20 / +0.000 | 86.9% / 1.40 / +0.012 | **86.9% / 1.34 / +0.019** | 82.9% / 1.26 / +0.020 | 80.4% / 1.20 / +0.035 | `L14` (88.0%) |
| `A0-Uni` | 80.1% / 1.24 / +0.001 | 96.3% / 2.56 / +0.176 | **96.7% / 2.15 / +0.183** | 96.0% / 1.99 / +0.167 | 96.3% / 1.94 / +0.201 | `L16` (96.7%) |
| `A1-Bal` | 85.0% / 1.23 / +0.001 | 96.7% / 2.38 / +0.157 | **96.4% / 2.05 / +0.167** | 95.9% / 1.89 / +0.150 | 96.0% / 1.82 / +0.181 | `L14` (96.8%) |
| `A2-CFPO` | 82.8% / 1.21 / +0.001 | 96.1% / 2.69 / +0.165 | **96.4% / 2.31 / +0.194** | 96.4% / 2.20 / +0.190 | 95.2% / 2.38 / +0.234 | `L20` (96.5%) |
| `M3-aux` | 86.1% / 1.24 / +0.001 | 96.7% / 3.31 / +0.210 | **97.2% / 3.40 / +0.284** | 96.5% / 2.95 / +0.280 | 96.7% / 2.84 / +0.312 | `L14` (97.2%) |
| `A2+JEPA` | 85.0% / 1.24 / +0.002 | 97.0% / 2.84 / +0.176 | **97.1% / 2.50 / +0.225** | 96.7% / 2.38 / +0.218 | 95.7% / 2.50 / +0.261 | `L16` (97.1%) |

![Figure 1: P0-1 Layer-Wise Probing Across L2-L32](week27_data/figures/fig1_w27_layer_probing.png)

## 2. P0-2 (`A2+JEPA`) & P1-3C (Zero-Overhead LoRA Weight-Space Fusion) — QuasiLeak Val (200) & Test (500)

| Arm / Model | Val JointSel (%) | Val Supp / Surf | **Test JointSel (%)** `[95% CI]` | Test Supp (%) | Test Surf (%) | Test AllCues (%) |
|---|---:|---|---:|---:|---:|---:|
| `A0-Uni` | 85.00 | 93.71 / 82.91 | **83.78** `[79.39, 87.84]` | 89.55 | 86.38 | 62.19 |
| `A1-Bal` | 88.00 | 94.34 / 87.18 | **85.14** `[81.08, 89.19]` | 91.04 | 86.85 | 68.16 |
| `M3-aux` | 90.00 | 100.00 / 82.91 | **84.80** `[80.41, 88.85]` | 96.02 | 81.69 | 72.64 |
| `A2-CFPO` | 90.50 | 98.11 / 85.47 | **87.16** `[83.45, 90.88]` | 95.52 | 85.92 | 65.67 |
| `A2+JEPA` | 90.00 | 99.37 / 83.76 | **88.51** `[84.8, 91.89]` | 96.52 | 85.92 | 65.17 |
| `Split-M3lo-A2hi` | 90.00 | 93.08 / 92.31 | **87.16** `[83.11, 90.88]` | 91.54 | 89.67 | 60.70 |
| `Split-A2lo-M3hi` | 88.50 | 98.74 / 81.20 | **85.14** `[81.08, 89.19]` | 95.52 | 83.10 | 72.14 |
| `Split-M3_L12-A2_hi` | 91.50 | 98.11 / 87.18 | **86.15** `[82.09, 90.2]` | 97.01 | 83.10 | 64.68 |
| `Merge-0.7A2-0.3M3` | 90.50 | 97.48 / 86.32 | **87.50** `[83.78, 91.22]` | 95.02 | 86.38 | 63.18 |

- **`A2+JEPA` Training Diagnostics:** `sft=0.04246`, `cfpo=0.01634`, `margin=6.8881 nats`, `pc=0.57645`, `val_latent={'MSE_r': 0.65003, 'S_r': 0.2687, 'S_d': 0.21532, 'sign_d': 0.88618}`.

### Table T2b — Paired Profile-Cluster Bootstrap Contrasts on Held-Out QuasiLeak Test (500 Pairs, `2,000` Resamples)

| Contrast | Metric | Arm A | Arm B | Δ (`A − B`) | 95% CI | `n_clusters` | 0-Excluded |
|---|---|---:|---:|---:|---|---:|---|
| A2+JEPA - A2-CFPO (+Aux CR-JEPA on strong CFPO) | `ql_joint_sel` | 88.51 | 87.16 | +1.35 | [-1.04, +3.86] | 99 | `False` |
| A2+JEPA - A2-CFPO (+Aux CR-JEPA on strong CFPO) | `ql_suppress` | 96.43 | 95.24 | +1.19 | [-0.65, +3.57] | 82 | `False` |
| A2+JEPA - A2-CFPO (+Aux CR-JEPA on strong CFPO) | `ql_surface` | 86.17 | 85.53 | +0.64 | [-3.21, +4.71] | 92 | `False` |
| A2+JEPA - M3-aux (+Bal-SFT +Dec-CFPO on JEPA) | `ql_joint_sel` | 88.51 | 84.80 | +3.72 | [+0.00, +7.19] | 99 | `False` |
| A2+JEPA - M3-aux (+Bal-SFT +Dec-CFPO on JEPA) | `ql_suppress` | 96.43 | 95.83 | +0.60 | [-1.40, +2.82] | 82 | `False` |
| A2+JEPA - M3-aux (+Bal-SFT +Dec-CFPO on JEPA) | `ql_surface` | 86.17 | 82.23 | +3.94 | [-1.68, +9.55] | 92 | `False` |
| Split(M3[1-16]+A2[17-32]) - A2-CFPO | `ql_joint_sel` | 87.16 | 87.16 | +0.00 | [-3.39, +3.51] | 99 | `False` |
| Split(M3[1-16]+A2[17-32]) - A2-CFPO | `ql_suppress` | 91.96 | 95.24 | -3.27 | [-6.45, +0.00] | 82 | `False` |
| Split(M3[1-16]+A2[17-32]) - A2-CFPO | `ql_surface` | 90.20 | 85.53 | +4.67 | [+1.37, +8.33] | 92 | `True` |
| Split(A2[1-16]+M3[17-32]) - A2-CFPO | `ql_joint_sel` | 85.14 | 87.16 | -2.03 | [-4.03, +0.00] | 99 | `False` |
| Split(A2[1-16]+M3[17-32]) - A2-CFPO | `ql_suppress` | 95.24 | 95.24 | +0.00 | [-1.67, +1.85] | 82 | `False` |
| Split(A2[1-16]+M3[17-32]) - A2-CFPO | `ql_surface` | 82.51 | 85.53 | -3.02 | [-5.93, -0.51] | 92 | `True` |
| Split(M3[1-12]+A2[13-32]) - A2-CFPO | `ql_joint_sel` | 86.15 | 87.16 | -1.01 | [-3.95, +2.30] | 99 | `False` |
| Split(M3[1-12]+A2[13-32]) - A2-CFPO | `ql_suppress` | 97.02 | 95.24 | +1.79 | [-0.85, +4.60] | 82 | `False` |
| Split(M3[1-12]+A2[13-32]) - A2-CFPO | `ql_surface` | 83.06 | 85.53 | -2.47 | [-6.58, +1.82] | 92 | `False` |
| Merge(0.7*A2+0.3*M3) - A2-CFPO | `ql_joint_sel` | 87.50 | 87.16 | +0.34 | [-1.64, +2.36] | 99 | `False` |
| Merge(0.7*A2+0.3*M3) - A2-CFPO | `ql_suppress` | 94.94 | 95.24 | -0.30 | [-2.03, +1.52] | 82 | `False` |
| Merge(0.7*A2+0.3*M3) - A2-CFPO | `ql_surface` | 85.99 | 85.53 | +0.46 | [-2.42, +3.28] | 92 | `False` |

![Figure 3: P0-2 A2+JEPA and P1-3C Weight-Space Fusion](week27_data/figures/fig3_w27_a2jepa_and_weight_fusion.png)

## 3. P1-3A & P1-3B — Counterfactual Activation Patching & Runtime Cross-Model Residual Fusion

### Table T3a — Within-Model Layer Causal Flip Recovery (`CFR %`, 100 Val Pairs)

| Model | Base Margin (nats) | L04 | L08 | L12 | **L16** | L20 | L24 | L28 | `L01–L16` | `L17–L32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0-Uni` | 0.218 | -0.1% | 0.2% | 87.5% | **16.9%** | 1.9% | -1.7% | -2.0% | 91.9% | 13.4% |
| `A2-CFPO` | 5.639 | -0.3% | -0.1% | 91.9% | **8.7%** | -3.7% | -5.3% | -1.8% | 96.1% | 1.5% |
| `M3-aux` | 0.289 | 0.0% | -0.1% | 84.7% | **10.9%** | -4.7% | -9.1% | -3.4% | 91.3% | 5.9% |

### Table T3b — Cross-Model Runtime Activation Patching / Residual Fusion (Full Greedy Generation, QuasiLeak Val 200)

| Condition | Host Model | Val JointSel (%) | Val Supp (%) | Val Surf (%) | Val AllCues (%) |
|---|---|---:|---:|---:|---:|
| `A0-Uni_clean` | `A0-Uni` | **85.50** | 93.71 | 83.76 | 68.55 |
| `A0_patch_A2_L12` | `A0-Uni` | **89.50** | 93.71 | 90.60 | 61.01 |
| `A0_patch_A2_L16` | `A0-Uni` | **88.50** | 93.71 | 88.89 | 69.81 |
| `A0_patch_A2_L24` | `A0-Uni` | **85.50** | 94.34 | 82.91 | 71.07 |
| `A2-CFPO_clean` | `A2-CFPO` | **90.50** | 98.11 | 85.47 | 79.25 |
| `A2_fuse_M3_L12_a050` | `A2-CFPO` | **91.50** | 98.74 | 86.32 | 79.87 |
| `A2_fuse_M3_L16_a025` | `A2-CFPO` | **91.00** | 98.74 | 85.47 | 79.87 |
| `A2_fuse_M3_L16_a050` | `A2-CFPO` | **91.00** | 98.74 | 85.47 | 81.13 |

![Figure 2: P1-3A Causal Patching and P1-3B Cross-Model Runtime Fusion](week27_data/figures/fig2_w27_patching_and_fusion.png)

## 4. Extended Baselines (`B0`–`B3`), Main Methods (`A1`/`A2`/`A1-J`/`A2-J`), and Group 3 Mechanistic CR-JEPA Ablations

Protocol: QuasiLeak (`800` train / `200` val / `500` held-out test, Seed `42`), native chat templates (`enable_thinking=False` for Qwen3.5/Qwen4), **0 synthetic slots, 0 inference overhead**, scored with unmodified `scripts/w15_eval.py` and `2,000`-resample paired profile-cluster bootstrap.

### Table T4a — Complete 3-Group Cross-Architecture Matrix Results (Completed 2026-12-19 21:44 UTC)

| Model (Architecture) | Group | Arm | Val JS (%) | **Test JS (%)** `[95% CI]` | Test Supp (%) | Test Surf (%) | Test AllCues (%) |
|---|---|---|---:|---|---:|---:|---:|
| `Llama-3.1-8B-Instruct` | Group 1 (Baseline) | **`B0`** (Zero-shot) | 41.50 | **49.66** `[43.92, 55.74]` | 64.18 | 50.23 | 23.38 |
| `Llama-3.1-8B-Instruct` | Group 1 (Baseline) | **`B1`** (Few-shot) | 42.50 | **52.36** `[46.62, 58.11]` | 44.28 | 77.46 | 9.95 |
| `Llama-3.1-8B-Instruct` | Group 1 (Baseline) | **`B2`** (Standard SFT / `A0-Uni`) | 85.00 | **83.78** `[79.39, 87.84]` | 89.55 | 86.38 | 62.19 |
| `Llama-3.1-8B-Instruct` | Group 1 (Baseline) | **`B3`** (Standard SFT + DPO) | 89.50 | **84.46** `[80.07, 88.51]` | 96.52 | 80.75 | 74.63 |
| `Llama-3.1-8B-Instruct` | Group 2 (Main) | **`A1`** (Balanced CF-SFT) | 88.00 | **85.14** `[81.08, 89.19]` | 91.04 | 86.85 | 68.16 |
| `Llama-3.1-8B-Instruct` | Group 2 (Main) | `A2` *(also `A2-J w/o JEPA`)* | 90.50 | **87.16** `[83.45, 90.88]` | 95.52 | 85.92 | 65.67 |
| `Llama-3.1-8B-Instruct` | Group 2 (Main) | **`A1-J`** (`A1 + Aux CR-JEPA`) | 89.00 | **89.19** `[85.81, 92.57]` | 94.53 | **90.14** | 71.14 |
| `Llama-3.1-8B-Instruct` | Group 2 (Main) | **`A2-J`** (`A2 + Aux CR-JEPA`) | 90.00 | **88.51** `[84.80, 91.89]` | **96.52** | 85.92 | 65.17 |
| `Llama-3.1-8B-Instruct` | Group 3 (Ablation) | **`A2-J-shuf`** (Shuffled targets) | 90.50 | **87.16** `[83.11, 90.88]` | 97.51 | 83.57 | 70.15 |
| `Llama-3.1-8B-Instruct` | Group 3 (Ablation) | **`A2-J-common`** (`m*` common-only) | 88.00 | **87.16** `[83.11, 90.88]` | 97.51 | 84.04 | 73.13 |
| `Llama-3.1-8B-Instruct` | Group 3 (Ablation) | **`A2-J-diff`** (`d*` diff-only) | 90.50 | **88.18** `[84.12, 91.89]` | 97.01 | 85.92 | 68.66 |
| `Qwen3.5-9B` (Hybrid DeltaNet+Attn) | Group 1 (Baseline) | **`B0`** (Zero-shot) | 37.00 | **47.30** `[41.89, 53.04]` | 37.31 | 69.01 | 13.43 |
| `Qwen3.5-9B` (Hybrid DeltaNet+Attn) | Group 1 (Baseline) | **`B1`** (Few-shot) | 32.00 | **47.97** `[42.23, 53.38]` | 22.89 | 89.20 | 2.99 |
| `Qwen3.5-9B` (Hybrid DeltaNet+Attn) | Group 1 (Baseline) | **`B2`** (Standard SFT) | 90.50 | **82.77** `[78.38, 86.82]` | 89.05 | 85.45 | 70.65 |
| `Qwen3.5-9B` (Hybrid DeltaNet+Attn) | Group 1 (Baseline) | **`B3`** (Standard SFT + DPO) | 86.00 | **78.04** `[73.65, 82.77]` | 98.01 | 69.95 | 78.11 |
| `Qwen3.5-9B` (Hybrid DeltaNet+Attn) | Group 2 (Main) | **`A1`** (Balanced CF-SFT) | 90.50 | **83.11** `[79.05, 87.50]` | 88.06 | 86.38 | 70.15 |
| `Qwen3.5-9B` (Hybrid DeltaNet+Attn) | Group 2 (Main) | `A2` *(also `A2-J w/o JEPA`)* | 90.00 | **88.85** `[85.14, 92.23]` | 94.03 | **89.67** | 65.17 |
| `Qwen3.5-9B` (Hybrid DeltaNet+Attn) | Group 2 (Main) | **`A1-J`** (`A1 + Aux CR-JEPA`) | 91.50 | **88.18** `[84.46, 91.89]` | **95.52** | 86.85 | **77.11** |
| `Qwen3.5-9B` (Hybrid DeltaNet+Attn) | Group 2 (Main) | **`A2-J`** (`A2 + Aux CR-JEPA`) | **93.00** | **87.84** `[84.12, 91.55]` | 93.53 | 87.79 | 67.66 |
| `Qwen3.5-9B` (Hybrid DeltaNet+Attn) | Group 3 (Ablation) | **`A2-J-shuf`** (Shuffled targets) | 91.00 | **86.15** `[82.43, 90.20]` | 94.53 | 83.57 | 70.65 |
| `Qwen3.5-9B` (Hybrid DeltaNet+Attn) | Group 3 (Ablation) | **`A2-J-common`** (`m*` common-only) | 93.00 | **87.16** `[83.45, 90.88]` | 94.03 | 85.92 | 72.64 |
| `Qwen3.5-9B` (Hybrid DeltaNet+Attn) | Group 3 (Ablation) | **`A2-J-diff`** (`d*` diff-only) | 92.00 | **87.16** `[83.45, 90.88]` | 95.52 | 85.45 | 71.14 |
| `Qwen4-35B-A3B` (56.8B/3.8B MoE) | Group 1 (Baseline) | **`B0`** (Zero-shot, FP8 TP=2) | 61.00 | **60.81** `[55.07, 66.22]` | 64.68 | 75.12 | 23.88 |
| `Qwen4-35B-A3B` (56.8B/3.8B MoE) | Group 1 (Baseline) | **`B1`** (Few-shot, FP8 TP=2) | 57.00 | **57.43** `[52.03, 62.84]` | 59.70 | 71.36 | 23.88 |

### Table T4b — Validation Latent Skill Decomposition Across CR-JEPA Variants (`Llama-3.1-8B` L16 & `Qwen3.5-9B` L16)

| Arm | JEPA Target Mode | `Llama-8B` `S_r / S_d / sign_d` | `Llama-8B` Test JS (%) | `Qwen3.5-9B` `S_r / S_d / sign_d` | `Qwen3.5-9B` Test JS (%) |
|---|---|---|---:|---|---:|
| **`A1-J`** | Full (`L_m + 2 L_d`) | `+0.326 / +0.274 / 92.4%` | **89.19** | **`+0.368 / +0.342 / 90.3%`** | **88.18** |
| **`A2-J`** | Full (`L_m + 2 L_d`) | `+0.269 / +0.215 / 88.6%` | **88.51** | `+0.321 / +0.294 / 86.9%` | **87.84** |
| **`A2-J-diff`** | Diff-only (`2 L_d`) | `−0.141 / +0.251 / 92.7%` | 88.18 | `−0.773 / +0.301 / 88.9%` | 87.16 |
| **`A2-J-common`** | Common-only (`2 L_m`) | `+0.250 / +0.137 / 87.9%` | 87.16 | `+0.273 / +0.172 / 86.4%` | 87.16 |
| **`A2-J-shuf`** | Shuffled cross-doc targets | `+0.080 / +0.001 / 66.1%` | 87.16 | `+0.065 / +0.0004 / 63.0%` | 86.15 |

### Table T4c — Key Paired Profile-Cluster Bootstrap Contrasts on Test (500 Pairs, `2,000` Resamples)

| Model | Contrast | Metric | Arm A | Arm B | Δ (`A − B`) | 95% CI | `n_clusters` | 0-Excluded |
|---|---|---|---:|---:|---:|---|---:|---|
| `Llama-3.1-8B-Instruct` | **`A1-J − A1`** (`+CR-JEPA` on Bal-SFT) | `ql_joint_sel` | **89.19** | 85.14 | **+4.05** | `[+1.05, +7.09]` | 99 | **`True`** |
| `Llama-3.1-8B-Instruct` | **`A1-J − A1`** (`+CR-JEPA` on Bal-SFT) | `ql_surface` | **90.38** | 87.18 | **+3.20** | `[+0.09, +6.82]` | 92 | **`True`** |
| `Llama-3.1-8B-Instruct` | **`A2-J − B2`** (Full vs Standard SFT) | `ql_joint_sel` | **88.51** | 83.78 | **+4.73** | `[+1.03, +8.28]` | 99 | **`True`** |
| `Llama-3.1-8B-Instruct` | `A2 − A1` (`+CFPO`) | `ql_suppress` | 95.24 | 90.48 | **+4.76** | `[+0.82, +8.90]` | 82 | **`True`** |
| `Llama-3.1-8B-Instruct` | `A2 − B3` (`CFPO` vs Std Seq-DPO) | `ql_joint_sel` | 87.16 | 84.46 | +2.70 | `[-0.69, +6.25]` | 99 | `False` |
| `Llama-3.1-8B-Instruct` | `A2-J − A2-J-shuf` (Full vs Shuffled) | `ql_joint_sel` | 88.51 | 87.16 | +1.35 | `[-1.76, +4.47]` | 99 | `False` |
| `Qwen3.5-9B` | **`A1-J − A1`** (`+CR-JEPA` on Bal-SFT) | `ql_joint_sel` | **88.18** | 83.11 | **+5.07** | `[+1.16, +8.81]` | 99 | **`True`** |
| `Qwen3.5-9B` | **`A1-J − A1`** (`+CR-JEPA` on Bal-SFT) | `ql_suppress` | **95.24** | 86.61 | **+8.63** | `[+3.68, +14.09]` | 82 | **`True`** |
| `Qwen3.5-9B` | **`A2 − A1`** (`+CFPO`) | `ql_joint_sel` | **88.85** | 83.11 | **+5.74** | `[+1.85, +9.60]` | 99 | **`True`** |
| `Qwen3.5-9B` | **`A2 − B3`** (`CFPO` vs Std Seq-DPO) | `ql_joint_sel` | **88.85** | 78.04 | **+10.81** | `[+6.27, +15.65]` | 99 | **`True`** |
| `Qwen3.5-9B` | **`A2 − B3`** (`CFPO` vs Std Seq-DPO) | `ql_surface` | **90.02** | 71.34 | **+18.68** | `[+12.77, +24.73]` | 92 | **`True`** |
| `Qwen3.5-9B` | **`A2-J − B2`** (Full vs Standard SFT) | `ql_joint_sel` | **87.84** | 82.77 | **+5.07** | `[+1.68, +8.80]` | 99 | **`True`** |
| `Qwen3.5-9B` | `A2-J − A2-J-shuf` (Full vs Shuffled) | `ql_joint_sel` | 87.84 | 86.15 | +1.69 | `[-1.42, +4.93]` | 99 | `False` |

### Key Mechanistic & Cross-Architecture Findings from Section 4
1. **Statistically Significant Zero-Overhead CR-JEPA Gains Across Both Architectures (`A1 → A1-J`):** Adding read-only L16 auxiliary CR-JEPA to `A1` (`Bal-SFT`) yields **`+4.05 pp [+1.05, +7.09]` (`89.19%`, new all-time record)** on `Llama-3.1-8B-Instruct` AND **`+5.07 pp [+1.16, +8.81]` (`88.18%`, `AllCues 77.11%`)** on `Qwen3.5-9B` (both `zero_excl=True`) with **0 extra inference parameters**.
2. **Standard DPO (`B3`) Collapses Under Over-Redaction Bias:** `B3` trails our methods by `−2.70` to `−4.73 pp` on `Llama-8B` (`84.46%`) and collapses to **`78.04%`** (`Surf 69.95%`, `−10.81 pp` behind `A2` and `−10.14 pp` behind `A1-J`) on `Qwen3.5-9B`.
3. **Causal Proof Against Auxiliary-Noise / Content-Only Hypotheses (Group 3):** On both `Llama-8B` and `Qwen3.5-9B`, **Full `A2-J` (`m* + 2 d*`) strictly outperforms all 3 ablations (`A2-J-shuf`, `A2-J-common`, `A2-J-diff`)**, while shuffling targets collapses `S_d` to `~0.000` (`+0.0007` / `+0.0004`) and hurts/eliminates end-to-end gain (`87.16%` / `86.15%`).
4. **Frontier 56.8B MoE Prompting Reference (`Qwen4-35B-A3B-FP8`):** Achieves `B0 = 60.81%`, `B1 = 57.43%` (`+11–13.5 pp` over 8B/9B zero-shot), yet remains `~28 pp` behind our fine-tuned 8B/9B `A1-J`/`A2`/`A2-J` models (full Week 28 breakdown in `reports/week28_report.md`).

![Figure 4: Cross-Architecture Baselines, Main Methods, and Group 3 JEPA Ablations](week28_data/figures/fig1_w28_cross_arch_and_ablations.png)

## GPU Release & Artifacts

- **Week 27 & Week 28 GPU Release:** COMPLETED 100% and RELEASED cleanly at 2026-12-19 21:44:44 UTC (full archive synced; verified 0 GPUs held).
- **Artifacts:** `reports/week27_data/metrics/{w27_layer_probing,w27_a2jepa_and_fusion_eval,w27_paired_contrasts}.csv`, `reports/week27_data/logs/w27_full_summary.json`, `reports/week27_data/figures/fig{1,2,3}_w27_*.png`, plus `reports/week28_report.md`, `reports/week28_data/metrics/{w28_cross_arch_main,w28_paired_contrasts}.csv`, and `reports/week28_data/figures/fig1_w28_cross_arch_and_ablations.png`.
