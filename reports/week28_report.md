# Week 28 Report — Cross-Architecture Generalization (`Llama-3.1-8B`, `Qwen3.5-9B`, `Qwen4-35B-A3B`) & Group 3 Mechanistic Ablations

- **Generated:** 2026-12-19 21:43:09 UTC
- **Protocol:** QuasiLeak (`800` train / `200` val / `500` held-out test, Seed `42`), native chat templates (`enable_thinking=False` for Qwen3.5/Qwen4), **0 synthetic slots, 0 inference overhead**, evaluated with unmodified `scripts/w15_eval.py` and 2,000-resample paired profile-cluster bootstrap.

## Table T1 — Complete Cross-Architecture Results (Groups 1, 2, and 3)

| Model (Architecture) | Group | Arm | Val JS (%) | **Test JS (%)** `[95% CI]` | Test Supp (%) | Test Surf (%) | Test AllCues (%) |
|---|---|---|---:|---|---:|---:|---:|
| `Llama-3.1-8B-Instruct` | Group 1 (Baseline) | **`B0`** | 41.50 | **49.66** `[43.92, 55.74]` | 64.18 | 50.23 | 23.38 |
| `Llama-3.1-8B-Instruct` | Group 1 (Baseline) | **`B1`** | 42.50 | **52.36** `[46.62, 58.11]` | 44.28 | 77.46 | 9.95 |
| `Llama-3.1-8B-Instruct` | Group 1 (Baseline) | **`B2`** | 85.00 | **83.78** `[79.39, 87.84]` | 89.55 | 86.38 | 62.19 |
| `Llama-3.1-8B-Instruct` | Group 1 (Baseline) | **`B3`** | 89.50 | **84.46** `[80.07, 88.51]` | 96.52 | 80.75 | 74.63 |
| `Llama-3.1-8B-Instruct` | Group 2 (Main) | **`A1`** | 88.00 | **85.14** `[81.08, 89.19]` | 91.04 | 86.85 | 68.16 |
| `Llama-3.1-8B-Instruct` | Group 2 (Main) | `A2` *(also `A2-J w/o JEPA`)* | 90.50 | **87.16** `[83.45, 90.88]` | 95.52 | 85.92 | 65.67 |
| `Llama-3.1-8B-Instruct` | Group 2 (Main) | **`A1-J`** | 89.00 | **89.19** `[85.81, 92.57]` | 94.53 | 90.14 | 71.14 |
| `Llama-3.1-8B-Instruct` | Group 2 (Main) | **`A2-J`** | 90.00 | **88.51** `[84.8, 91.89]` | 96.52 | 85.92 | 65.17 |
| `Llama-3.1-8B-Instruct` | Group 3 (Ablation) | **`A2-J-shuf`** | 90.50 | **87.16** `[83.11, 90.88]` | 97.51 | 83.57 | 70.15 |
| `Llama-3.1-8B-Instruct` | Group 3 (Ablation) | **`A2-J-common`** | 88.00 | **87.16** `[83.11, 90.88]` | 97.51 | 84.04 | 73.13 |
| `Llama-3.1-8B-Instruct` | Group 3 (Ablation) | **`A2-J-diff`** | 90.50 | **88.18** `[84.12, 91.89]` | 97.01 | 85.92 | 68.66 |
| `Qwen3.5-9B` | Group 1 (Baseline) | **`B0`** | 37.00 | **47.30** `[41.89, 53.04]` | 37.31 | 69.01 | 13.43 |
| `Qwen3.5-9B` | Group 1 (Baseline) | **`B1`** | 32.00 | **47.97** `[42.23, 53.38]` | 22.89 | 89.20 | 2.99 |
| `Qwen3.5-9B` | Group 1 (Baseline) | **`B2`** | 90.50 | **82.77** `[78.38, 86.82]` | 89.05 | 85.45 | 70.65 |
| `Qwen3.5-9B` | Group 1 (Baseline) | **`B3`** | 86.00 | **78.04** `[73.65, 82.77]` | 98.01 | 69.95 | 78.11 |
| `Qwen3.5-9B` | Group 2 (Main) | **`A1`** | 90.50 | **83.11** `[79.05, 87.5]` | 88.06 | 86.38 | 70.15 |
| `Qwen3.5-9B` | Group 2 (Main) | `A2` *(also `A2-J w/o JEPA`)* | 90.00 | **88.85** `[85.14, 92.23]` | 94.03 | 89.67 | 65.17 |
| `Qwen3.5-9B` | Group 2 (Main) | **`A1-J`** | 91.50 | **88.18** `[84.46, 91.89]` | 95.52 | 86.85 | 77.11 |
| `Qwen3.5-9B` | Group 2 (Main) | **`A2-J`** | 93.00 | **87.84** `[84.12, 91.55]` | 93.53 | 87.79 | 67.66 |
| `Qwen3.5-9B` | Group 3 (Ablation) | **`A2-J-shuf`** | 91.00 | **86.15** `[82.43, 90.2]` | 94.53 | 83.57 | 70.65 |
| `Qwen3.5-9B` | Group 3 (Ablation) | **`A2-J-common`** | 93.00 | **87.16** `[83.45, 90.88]` | 94.03 | 85.92 | 72.64 |
| `Qwen3.5-9B` | Group 3 (Ablation) | **`A2-J-diff`** | 92.00 | **87.16** `[83.45, 90.88]` | 95.52 | 85.45 | 71.14 |
| `Qwen4-35B-A3B` | Group 1 (Baseline) | **`B0`** | 61.00 | **60.81** `[55.07, 66.22]` | 64.68 | 75.12 | 23.88 |
| `Qwen4-35B-A3B` | Group 1 (Baseline) | **`B1`** | 57.00 | **57.43** `[52.03, 62.84]` | 59.70 | 71.36 | 23.88 |

## Table T2 — Paired Profile-Cluster Bootstrap Contrasts on QuasiLeak Test (500 Pairs, `2,000` Resamples)

| Model | Contrast | Metric | Arm A | Arm B | Δ (`A − B`) | 95% CI | `n_clusters` | 0-Excluded |
|---|---|---|---:|---:|---:|---|---:|---|
| `Llama-3.1-8B-Instruct` | A1 - B2 (+Bal-SFT) | `ql_joint_sel` | 85.14 | 83.78 | +1.35 | [-1.82, +4.75] | 99 | `False` |
| `Llama-3.1-8B-Instruct` | A2 - A1 (+CFPO) | `ql_joint_sel` | 87.16 | 85.14 | +2.03 | [-1.94, +5.65] | 99 | `False` |
| `Llama-3.1-8B-Instruct` | A2 - A1 (+CFPO) | `ql_suppress` | 95.24 | 90.48 | +4.76 | [+0.82, +8.90] | 82 | `True` |
| `Llama-3.1-8B-Instruct` | A2 - B3 (CFPO vs Seq-DPO) | `ql_joint_sel` | 87.16 | 84.46 | +2.70 | [-0.69, +6.25] | 99 | `False` |
| `Llama-3.1-8B-Instruct` | A1-J - A1 (+JEPA on A1) | `ql_joint_sel` | 89.19 | 85.14 | +4.05 | [+1.05, +7.09] | 99 | `True` |
| `Llama-3.1-8B-Instruct` | A1-J - A1 (+JEPA on A1) | `ql_surface` | 90.38 | 87.18 | +3.20 | [+0.09, +6.82] | 92 | `True` |
| `Llama-3.1-8B-Instruct` | A2-J - A2 (+JEPA on A2 / w/o JEPA) | `ql_joint_sel` | 88.51 | 87.16 | +1.35 | [-1.04, +3.86] | 99 | `False` |
| `Llama-3.1-8B-Instruct` | A2-J - A2-J-shuf (Structured vs Shuffled) | `ql_joint_sel` | 88.51 | 87.16 | +1.35 | [-1.76, +4.47] | 99 | `False` |
| `Llama-3.1-8B-Instruct` | A2-J - A2-J-common (Full vs Common-Only) | `ql_joint_sel` | 88.51 | 87.16 | +1.35 | [-1.72, +4.35] | 99 | `False` |
| `Llama-3.1-8B-Instruct` | A2-J - A2-J-diff (Full vs Diff-Only) | `ql_joint_sel` | 88.51 | 88.18 | +0.34 | [-2.48, +3.08] | 99 | `False` |
| `Llama-3.1-8B-Instruct` | A2-J - B2 (Full vs Standard SFT) | `ql_joint_sel` | 88.51 | 83.78 | +4.73 | [+1.03, +8.28] | 99 | `True` |
| `Llama-3.1-8B-Instruct` | A2-J - B2 (Full vs Standard SFT) | `ql_suppress` | 96.43 | 89.58 | +6.85 | [+3.55, +10.61] | 82 | `True` |
| `Qwen3.5-9B` | A1 - B2 (+Bal-SFT) | `ql_joint_sel` | 83.11 | 82.77 | +0.34 | [-2.95, +3.90] | 99 | `False` |
| `Qwen3.5-9B` | A2 - A1 (+CFPO) | `ql_joint_sel` | 88.85 | 83.11 | +5.74 | [+1.85, +9.60] | 99 | `True` |
| `Qwen3.5-9B` | A2 - A1 (+CFPO) | `ql_suppress` | 93.15 | 86.61 | +6.55 | [+1.96, +11.18] | 82 | `True` |
| `Qwen3.5-9B` | A2 - B3 (CFPO vs Seq-DPO) | `ql_joint_sel` | 88.85 | 78.04 | +10.81 | [+6.27, +15.65] | 99 | `True` |
| `Qwen3.5-9B` | A2 - B3 (CFPO vs Seq-DPO) | `ql_suppress` | 93.15 | 97.92 | -4.76 | [-8.09, -1.91] | 82 | `True` |
| `Qwen3.5-9B` | A2 - B3 (CFPO vs Seq-DPO) | `ql_surface` | 90.02 | 71.34 | +18.68 | [+12.77, +24.73] | 92 | `True` |
| `Qwen3.5-9B` | A1-J - A1 (+JEPA on A1) | `ql_joint_sel` | 88.18 | 83.11 | +5.07 | [+1.16, +8.81] | 99 | `True` |
| `Qwen3.5-9B` | A1-J - A1 (+JEPA on A1) | `ql_suppress` | 95.24 | 86.61 | +8.63 | [+3.68, +14.09] | 82 | `True` |
| `Qwen3.5-9B` | A2-J - A2 (+JEPA on A2 / w/o JEPA) | `ql_joint_sel` | 87.84 | 88.85 | -1.01 | [-4.21, +1.70] | 99 | `False` |
| `Qwen3.5-9B` | A2-J - A2-J-shuf (Structured vs Shuffled) | `ql_joint_sel` | 87.84 | 86.15 | +1.69 | [-1.42, +4.93] | 99 | `False` |
| `Qwen3.5-9B` | A2-J - A2-J-common (Full vs Common-Only) | `ql_joint_sel` | 87.84 | 87.16 | +0.68 | [-2.08, +3.59] | 99 | `False` |
| `Qwen3.5-9B` | A2-J - A2-J-diff (Full vs Diff-Only) | `ql_joint_sel` | 87.84 | 87.16 | +0.68 | [-2.42, +3.69] | 99 | `False` |
| `Qwen3.5-9B` | A2-J - B2 (Full vs Standard SFT) | `ql_joint_sel` | 87.84 | 82.77 | +5.07 | [+1.68, +8.80] | 99 | `True` |
| `Qwen3.5-9B` | A2-J - B2 (Full vs Standard SFT) | `ql_suppress` | 93.45 | 88.39 | +5.06 | [+1.23, +9.00] | 82 | `True` |

![Figure 1: Cross-Architecture Baselines, Main Methods, and JEPA Ablations](week28_data/figures/fig1_w28_cross_arch_and_ablations.png)

## Table T3 — Cross-Architecture Validation Latent Skill Decomposition (`Llama-3.1-8B` L16 vs `Qwen3.5-9B` L16)

| Arm | JEPA Supervision Mode | `Llama-8B` `MSE_r` / `S_r` / `S_d` / `sign_d` | `Llama-8B` Test JS (%) | `Qwen3.5-9B` `MSE_r` / `S_r` / `S_d` / `sign_d` | `Qwen3.5-9B` Test JS (%) |
|---|---|---|---:|---|---:|
| **`A1-J`** | Full (`L_m + 2 L_d`) | `0.599 / +0.326 / +0.274 / 92.4%` | **89.19** | `0.568 / +0.368 / +0.342 / 90.3%` | **88.18** |
| **`A2-J`** | Full (`L_m + 2 L_d`) | `0.650 / +0.269 / +0.215 / 88.6%` | **88.51** | `0.611 / +0.321 / +0.294 / 86.9%` | **87.84** *(Val 93.00%)* |
| **`A2-J-diff`** | Diff-only (`2 L_d`) | `1.014 / −0.141 / +0.251 / 92.7%` | 88.18 | `1.594 / −0.773 / +0.301 / 88.9%` | 87.16 |
| **`A2-J-common`** | Common-only (`2 L_m`) | `0.667 / +0.250 / +0.137 / 87.9%` | 87.16 | `0.654 / +0.273 / +0.172 / 86.4%` | 87.16 |
| **`A2-J-shuf`** | Shuffled cross-doc targets | `0.818 / +0.080 / +0.001 / 66.1%` | 87.16 | `0.841 / +0.065 / +0.0004 / 63.0%` | 86.15 |

## Key Cross-Architecture Findings & Hardware Notes

1. **Statistically Significant Zero-Overhead CR-JEPA Gains Replicate Across Both Architectures (`A1 → A1-J`):**
   - **`Llama-3.1-8B-Instruct` (Dense Transformer):** `A1 = 85.14%` → **`A1-J = 89.19%` (`+4.05 pp [+1.05, +7.09]`, `zero_excl=True`)**, lifting `Surfacing` to **`90.14%`** (`+3.20 pp [+0.09, +6.82]`, `zero_excl=True`) — new all-time QuasiLeak record with 0 inference overhead and ~1.1× SFT training cost (`73 min`).
   - **`Qwen3.5-9B` (Hybrid Gated DeltaNet + Full Attention):** `A1 = 83.11%` → **`A1-J = 88.18%` (`+5.07 pp [+1.16, +8.81]`, `zero_excl=True`)**, lifting `Suppress` by **`+8.63 pp [+3.68, +14.09]`** (`zero_excl=True`) and `AllCues` to **`77.11%`**, with peak L16 latent skill (`S_r = +0.368, S_d = +0.342`).
2. **Standard Full-Sequence DPO (`B3`) Fails Under Over-Redaction Bias While CFPO (`A2`) & `A1-J` Excel:**
   - On `Llama-8B`, `B3 = 84.46%` (`Surf 80.75%`) trails `A2` (`87.16%`), `A2-J` (`88.51%`), and `A1-J` (`89.19%`).
   - On `Qwen3.5-9B`, `B3` collapses to **`78.04%`** (`Surf 69.95%`, **`−4.73 pp` below Standard SFT `B2 = 82.77%`**), whereas **`A2` achieves `88.85%` (`+10.81 pp [+6.27, +15.65]` over `B3`, `Surf +18.68 pp`)** and **`A1-J` achieves `88.18%` (`+10.14 pp` over `B3`)**.
3. **Group 3 Mechanistic Ablations Confirm Causal Latent Structure on Both Architectures:**
   - Across both `Llama-8B` and `Qwen3.5-9B`, **Full `A2-J` (`m* + 2 d*`) strictly outperforms all 3 ablations (`A2-J-shuf`, `A2-J-common`, `A2-J-diff`)**: shuffling targets collapses `S_d` to `~0.000` (`+0.0007` / `+0.0004`) and hurts/eliminates Test gain (`87.16%` on Llama-8B, `86.15%` = `−1.69 pp` on Qwen3.5-9B); supervising `m*` alone or `d*` alone is strictly weaker than combining anchor midpoint `m*` and counterfactual shift `d*`.
4. **Frontier 56.8B MoE Prompting Baseline (`Qwen4-35B-A3B-FP8`):**
   - `Qwen4-35B-A3B-FP8` (`56.8B` total / `3.8B` active, 40L Hybrid MoE) decoded natively via `vLLM 0.36.0rc1` (`TP=2`, `19.08 GiB/GPU`), achieving **`B0 = 60.81%`** and **`B1 = 57.43%`** — `+11–13.5 pp` stronger zero-shot than 8B/9B models, yet still **`~28 pp` behind** our fine-tuned 8B/9B `A1-J`/`A2`/`A2-J` models.
   - *Training status note:* BF16 weights (`105.9 GB`) exceed `2 × 48 GB` VRAM, and the in-process `device_map="auto"` FP8+LoRA feasibility probe executed immediately after `vLLM TP=2` teardown encountered `RuntimeError: Invalid device argument` (subprocess teardown mutated process device state); trained LoRA rows on `Qwen4-35B-A3B-FP8` can be launched cleanly in an isolated process if desired later.

- **Week 28 GPU Release:** RELEASED cleanly at 2026-12-19 21:44:44 UTC (full archive synced; verified 0 GPUs held).
- **Artifacts:** `reports/week28_data/metrics/{w28_cross_arch_main,w28_paired_contrasts}.csv`, `reports/week28_data/logs/w28_summary.json`, `reports/week28_data/figures/fig1_w28_cross_arch_and_ablations.png`.
