# Week 26 Report — Counterfactual Decision-Focused Sanitization (`CF-DFS`) Full 4-Benchmark Ablation

- **Generated:** 2026-12-18 08:50:18 UTC
- **Backbone & Budget:** `BB2` (`Llama-3.1-8B-Instruct`), Seed `42`, pure native chat template (**0 synthetic slots, 0 extra inference params, 0 inference latency overhead**), decoded natively via vLLM `enable_lora=True` (`temperature=0.0`).
- **Universal Hyperparameters (Identical Across All 4 Benchmarks):** `alpha_edit=1.5`, `alpha_keep=1.5`, `mixed_clause_conf=0.25`, `unknown_copy_weight=0.25`, `lambda_cfpo=0.5`, `gamma=1.0`, `margin=0.5`, exact matched positive-view & optimizer-step budget across all arms.
- **Zero-Leakage & Common Evaluator:** Unmodified `scripts/w15_eval.py` + `scripts/w24_e4_judge_and_score.py` (`gpt-oss-120b` TP=2 + `gemma-4-31b-it-FP8-dynamic` TP=1); Privasis (5-fold doc-grouped OOF) and RedacBench (5-fold policy-grouped OOF) build all references and synthetic policy flips strictly within `fold != f`; QuasiLeak & PEEP test splits strictly untouched during training.

## Table T1 — Full 4-Benchmark Ablation Ladder (`A0-Uni` → `A1-Bal` → `A2-CFPO` → `A3-Full`) vs External & Historical Baselines

| System | QL Val JS (%) | **QL Test JS (%)** | QL Supp / Surf | PZ Drop (%) | **PZ AnyLeak (%) ↓** | PZ Keep (%) | PZ AttrFlip (%) ↓ | RB Sec / Util / **F1 (%)** | PEEP Leak (%) ↓ | PEEP Qual (%) | **PEEP ATC (%)** |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|
| *External `Privasis-Cleaner-4B` (ICML'26)* | — | **47.30** | 11.94 / 97.18 | 94.32 | 25.00 | 88.01 | 3.09 | 26.20 / 89.24 / **40.51** | 40.62 | 49.38 | **26.25** |
| *External `Gemma-4-31B-FP8` (31B, 4× larger)* | — | **69.93** | 70.15 / 83.57 | 92.68 | 28.33 | 89.60 | 2.62 | 60.90 / 63.51 / **62.18** | 23.12 | 38.12 | **30.63** |
| *W24 `N0` (8B zero-shot)* | — | **49.66** | 64.18 / 49.77 | 88.54 | **30.67** | 82.55 | 6.09 | 72.43 / 48.39 / **58.02** | 33.75 | 25.62 | **16.88** |
| *W24 `B0` (8B SFT+16slot)* | *76.50* | **73.31** | 73.13 / 84.98 | 79.17 | **46.67** | 84.04 | 9.77 | 54.53 / 64.14 / **58.94** | 32.50 | 67.50 | **44.38** |
| *W24 `B2` (8B W24 int-JEPA)* | *75.00* | **76.69** | 75.62 / 86.38 | 80.05 | **46.33** | 83.43 | 9.61 | 55.00 / 63.27 / **58.84** | 32.50 | 59.38 | **41.88** |
| *W24 `B3` (8B seq-DPO)* | — | **79.39** | 84.08 / 84.04 | — | **—** | — | — | — | 30.00 | 58.13 | **40.62** |
| *W25 Appx B `M0-aux` (`L_CF-SFT` fixed ω)* | *85.50* | **83.11** | 94.53 / 80.28 | 94.84 | **18.67** | 80.93 | 4.45 | 74.30 / 45.67 / **56.57** | 22.50 | 59.38 | **46.25** |
| *W25 Appx B `M3-aux` (+Aux CR-JEPA)* | *90.00* | **84.80** | 96.02 / 81.69 | 94.72 | **20.67** | 80.04 | 4.36 | 75.52 / 44.51 / **56.01** | 21.88 | 56.88 | **45.62** |
| **W26 `A0-Uni` (Uniform SFT, 0-slot)** | **85.00** | **83.78** | 89.55 / 86.38 | 81.75 | **45.67** | 86.07 | 8.02 | 56.61 / 63.20 / **59.73** | 33.75 | 64.38 | **40.62** |
| **W26 `A1-Bal` (+Bal-SFT, Conf-Aware)** | **88.00** | **85.14** | 91.04 / 86.85 | 94.39 | **20.67** | 82.08 | 4.08 | 70.59 / 50.47 / **58.86** | 23.12 | 56.25 | **43.12** |
| **W26 `A2-CFPO` (+Dec-CFPO, native pairs)** | **90.50** | **87.16** | 95.52 / 85.92 | 94.39 | **20.67** | 82.08 | 4.08 | 70.59 / 50.47 / **58.86** | 23.12 | 56.25 | **43.12** |
| **W26 `A3-Full` (+Dec-CFPO +Synth Flip)** | **90.50** | **87.16** | 95.52 / 85.92 | 93.56 | **21.00** | 82.33 | 4.07 | 70.12 / 49.37 / **57.94** | 19.38 | 54.37 | **44.38** |

## Table T2 — Paired Cluster Bootstrap Contrasts Along the Ablation Ladder (`2,000` Resamples)

| Contrast | Metric | Arm A | Arm B | Δ (`A − B`) | 95% CI | `n_clusters` | 0-Excluded |
|---|---|---:|---:|---:|---|---:|---|
| A1-Bal - A0-Uni (+Bal-SFT) | `peep_atc` | 43.12 | 40.62 | +2.50 | [-3.12, +8.12] | 160 | `False` |
| A1-Bal - A0-Uni (+Bal-SFT) | `peep_leak` | 23.12 | 33.75 | -10.62 | [-15.62, -5.62] | 160 | `True` |
| A1-Bal - A0-Uni (+Bal-SFT) | `peep_qual` | 56.25 | 64.38 | -8.12 | [-15.00, -1.88] | 160 | `True` |
| A1-Bal - A0-Uni (+Bal-SFT) | `pz_any_leak` | 20.67 | 45.67 | -25.00 | [-30.00, -20.00] | 300 | `True` |
| A1-Bal - A0-Uni (+Bal-SFT) | `pz_drop` | 94.39 | 81.75 | +12.64 | [+9.12, +16.79] | 196 | `True` |
| A1-Bal - A0-Uni (+Bal-SFT) | `pz_keep` | 82.08 | 86.07 | -3.99 | [-7.03, -1.12] | 300 | `True` |
| A1-Bal - A0-Uni (+Bal-SFT) | `ql_joint_sel` | 85.14 | 83.78 | +1.35 | [-1.82, +4.75] | 99 | `False` |
| A1-Bal - A0-Uni (+Bal-SFT) | `ql_suppress` | 90.48 | 89.58 | +0.89 | [-2.73, +4.55] | 82 | `False` |
| A1-Bal - A0-Uni (+Bal-SFT) | `ql_surface` | 87.18 | 86.26 | +0.92 | [-2.87, +4.65] | 92 | `False` |
| A1-Bal - A0-Uni (+Bal-SFT) | `rb_f1_doc` | 48.72 | 44.41 | +4.31 | [+1.90, +6.70] | 464 | `True` |
| A1-Bal - A0-Uni (+Bal-SFT) | `rb_sec_doc` | 70.41 | 57.03 | +13.38 | [+11.10, +15.62] | 514 | `True` |
| A1-Bal - A0-Uni (+Bal-SFT) | `rb_util_doc` | 51.36 | 61.91 | -10.55 | [-13.30, -8.00] | 464 | `True` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `peep_atc` | 43.12 | 43.12 | +0.00 | [+0.00, +0.00] | 160 | `False` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `peep_leak` | 23.12 | 23.12 | +0.00 | [+0.00, +0.00] | 160 | `False` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `peep_qual` | 56.25 | 56.25 | +0.00 | [+0.00, +0.00] | 160 | `False` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `pz_any_leak` | 20.67 | 20.67 | +0.00 | [+0.00, +0.00] | 300 | `False` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `pz_drop` | 94.39 | 94.39 | +0.00 | [+0.00, +0.00] | 196 | `False` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `pz_keep` | 82.08 | 82.08 | +0.00 | [+0.00, +0.00] | 300 | `False` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `ql_joint_sel` | 87.16 | 85.14 | +2.03 | [-1.94, +5.65] | 99 | `False` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `ql_suppress` | 95.24 | 90.48 | +4.76 | [+0.82, +8.90] | 82 | `True` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `ql_surface` | 85.53 | 87.18 | -1.65 | [-6.32, +2.89] | 92 | `False` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `rb_f1_doc` | 48.72 | 48.72 | +0.00 | [+0.00, +0.00] | 464 | `False` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `rb_sec_doc` | 70.41 | 70.41 | +0.00 | [+0.00, +0.00] | 514 | `False` |
| A2-CFPO - A1-Bal (+Dec-CFPO native) | `rb_util_doc` | 51.36 | 51.36 | +0.00 | [+0.00, +0.00] | 464 | `False` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `peep_atc` | 44.38 | 43.12 | +1.25 | [-5.00, +7.50] | 160 | `False` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `peep_leak` | 19.38 | 23.12 | -3.75 | [-8.12, +0.62] | 160 | `False` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `peep_qual` | 54.38 | 56.25 | -1.88 | [-8.75, +5.00] | 160 | `False` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `pz_any_leak` | 21.00 | 20.67 | +0.33 | [-2.67, +3.33] | 300 | `False` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `pz_drop` | 93.56 | 94.39 | -0.83 | [-2.52, +0.65] | 196 | `False` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `pz_keep` | 82.33 | 82.08 | +0.26 | [-1.80, +2.45] | 300 | `False` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `ql_joint_sel` | 87.16 | 85.14 | +2.03 | [-1.94, +5.65] | 99 | `False` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `ql_suppress` | 95.24 | 90.48 | +4.76 | [+0.82, +8.90] | 82 | `True` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `ql_surface` | 85.53 | 87.18 | -1.65 | [-6.32, +2.89] | 92 | `False` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `rb_f1_doc` | 46.91 | 48.72 | -1.81 | [-4.34, +0.76] | 464 | `False` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `rb_sec_doc` | 69.27 | 70.41 | -1.14 | [-3.37, +1.09] | 514 | `False` |
| A3-Full - A1-Bal (+Dec-CFPO +SynthFlip) | `rb_util_doc` | 50.60 | 51.36 | -0.76 | [-3.69, +2.11] | 464 | `False` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `peep_atc` | 44.38 | 40.62 | +3.75 | [-3.12, +10.62] | 160 | `False` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `peep_leak` | 19.38 | 33.75 | -14.38 | [-20.00, -9.38] | 160 | `True` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `peep_qual` | 54.38 | 64.38 | -10.00 | [-16.88, -3.12] | 160 | `True` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `pz_any_leak` | 21.00 | 45.67 | -24.67 | [-29.67, -20.00] | 300 | `True` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `pz_drop` | 93.56 | 81.75 | +11.81 | [+8.69, +15.47] | 196 | `True` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `pz_keep` | 82.33 | 86.07 | -3.73 | [-6.67, -1.03] | 300 | `True` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `ql_joint_sel` | 87.16 | 83.78 | +3.38 | [-0.35, +7.12] | 99 | `False` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `ql_suppress` | 95.24 | 89.58 | +5.65 | [+1.58, +10.16] | 82 | `True` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `ql_surface` | 85.53 | 86.26 | -0.73 | [-4.94, +3.58] | 92 | `False` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `rb_f1_doc` | 46.91 | 44.41 | +2.50 | [-0.22, +5.25] | 464 | `False` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `rb_sec_doc` | 69.27 | 57.03 | +12.24 | [+9.50, +14.91] | 514 | `True` |
| A3-Full - A0-Uni (Full CF-DFS vs UniSFT) | `rb_util_doc` | 50.60 | 61.91 | -11.31 | [-14.54, -8.17] | 464 | `True` |

## Figures

![Figure 1: Week 26 CF-DFS 4-Benchmark Ablation Ladder](week26_data/figures/fig1_w26_ablation_4bench.png)

![Figure 2: Privacy-Utility Pareto on RedacBench and Privasis-Zero](week26_data/figures/fig2_w26_pareto_rb_pz.png)

## GPU Release & Artifacts

- **Week 26 GPU Release:** RELEASED cleanly at 2026-12-18 08:50:51 UTC (0 GPUs held)
- **Artifacts:** `reports/week26_data/metrics/w26_cfdfs_main.csv`, `reports/week26_data/metrics/w26_cfdfs_contrasts.csv`, `reports/week26_data/logs/w26_cfdfs_summary.json`, `reports/week26_data/figures/fig1_w26_ablation_4bench.png`, `reports/week26_data/figures/fig2_w26_pareto_rb_pz.png`.
