# Week 28 Report — Cross-Architecture Generalization (`Llama-3.1-8B`, `Qwen3.5-9B`, `Qwen4-35B-A3B`) & Group 3 Mechanistic Ablations

- **Generated:** 2026-12-19 10:49:42 UTC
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

![Figure 1: Cross-Architecture Baselines, Main Methods, and JEPA Ablations](week28_data/figures/fig1_w28_cross_arch_and_ablations.png)

- **Week 28 GPU Release:** STAGE1_LLAMA8B_DONE_STAGE2_QWEN35_RUNNING
- **Artifacts:** `reports/week28_data/metrics/{w28_cross_arch_main,w28_paired_contrasts}.csv`, `reports/week28_data/logs/w28_summary.json`, `reports/week28_data/figures/fig1_w28_cross_arch_and_ablations.png`.
