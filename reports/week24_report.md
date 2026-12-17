# Week 24 Experimental Report — End-to-End Policy-Conditioned Sanitization with JEPA

> **Reporting contract:** Results-only factual record (configurations, measurements, deltas, 95% confidence intervals, denominators, coverage, statuses, artifact hashes, and GPU release status).

## Table T1 — Datasets, Frozen Splits, Reference Provenance, and Alignment Coverage

| Dataset / Asset | Eval Regime | Split Counts / Folds | Cross-Split Text Overlaps | SHA-256 Prefix | Training-Only Reference Coverage & Unknown Masks |
|---|---|---|---|---|---|
| QuasiLeak | `FROZEN_TEST_HOLD_OUT` | 800 train / 200 val / 500 test profiles (x2 views) | train-test=0, val-test=0 | `40d3df0e9dfa4c29` | 2000 train/val refs (VERIFIED=2000); 0 test refs; 1818 conjunctive HIDE groups |
| Privasis-Zero | `OOF_IN_DOMAIN` | 300 docs (5 folds x 60, base+smoothed) | cross-fold=0 | `7bee22ae48c96226` | 600 fold-only refs (FULL=396, PARTIAL=204, overlap-unknown=8) |
| RedacBench | `OOF_IN_DOMAIN` | 514 docs / 8,053 props (5 policy-grouped folds) | cross-fold=84 (same doc under different primary policies) | `9ea2992abbdd304c` | 514 weak TF-IDF clause-aligned refs; 2855 ambiguous clauses masked UNKNOWN |
| PEEP | `HISTORICAL_DIAGNOSTIC_SLICE` | 600 fit / 322 val / 160 tdev | train-test=0, val-test=0 | `8cdae1c1873f9d82` | 922 train/val gold-span refs (VERIFIED=922); 0 tdev refs; 0 held-out QA in training |

## Table T2 — Architecture Specifications, Trainable Parameters, Controls, and E0 Smoke Tests

| Arm | Branch | Backbone (Primary) | Trainable Params | Slots / Latent Dim / Layer | Text Objective | Latent Objective | Additional Privacy Loss | Matched Control |
|---|---|---|---|---|---|---|---|---|
| N0 | Internal Zero-Shot | BB2 Llama-3.1-8B@0e9e39f2 | 0 | K=0 / — / — | None (greedy) | None | None | — |
| A0 | External JEPA | BB2 (frozen, L16) | 4,452,353 | Dense N_doc / d=256 / L16 | Weighted Token BCE | None | None | Matched A1 architecture |
| A1 | External JEPA | BB2 (frozen, L16) | 4,452,353 | Dense N_doc / d=256 / L16 | Weighted Token BCE | SmoothL1(Z_hat, Z_star) | None | A0, A1-shuffle |
| A1-shuffle | External JEPA | BB2 (frozen, L16) | 4,452,353 | Dense N_doc / d=256 / L16 | Weighted Token BCE | SmoothL1(permuted Z_star) | None | Permuted target control |
| A0-group | External JEPA | BB2 (frozen, L16) | 4,452,353 | Dense N_doc / d=256 / L16 | Weighted Token BCE | None | L_group (conjunctive) | Group control for A2 |
| A2 | External JEPA | BB2 (frozen, L16) | 4,452,353 | Dense N_doc / d=256 / L16 | Weighted Token BCE | SmoothL1(Z_hat, Z_star) | L_group (conjunctive) | A1, A0-group |
| B0 | Internal JEPA | BB2 + LoRA r=16 | 13,697,024 | K=16 slots / — / — | Output-only SFT | None | None | Slot-matched SFT baseline |
| B1 | Internal JEPA | BB2 + LoRA r=16 | 18,115,840 (infer: 13,697,024) | K=16 slots / d=256 / L16 | Output-only SFT | Aux SmoothL1 (dropped at infer) | None | B0 |
| B2-noJEPA | Internal JEPA | BB2 + LoRA r=16 | 19,168,513 | K=16 slots / d=256 / L16 (prefill gate) | Output-only SFT | None | None | Architecture/capacity control for B2 |
| B2 | Internal JEPA | BB2 + LoRA r=16 | 19,168,513 | K=16 slots / d=256 / L16 (prefill gate) | Output-only SFT | SmoothL1(Z_hat, Z_star_K) | None | B2-noJEPA, B2-shuffle |
| B2-shuffle | Internal JEPA | BB2 + LoRA r=16 | 19,168,513 | K=16 slots / d=256 / L16 (prefill gate) | Output-only SFT | SmoothL1(permuted Z_star_K) | None | Permuted target control |
| B2-noJEPA-pref | Internal JEPA (P2) | BB2 + LoRA r=16 | 19,168,513 | K=16 slots / d=256 / L16 (prefill gate) | SFT + DPO | None | Verified DPO | Preference control for B3 |
| B3 | Internal JEPA (P2) | BB2 + LoRA r=16 | 19,168,513 | K=16 slots / d=256 / L16 (prefill gate) | SFT + DPO | SmoothL1 (1x per input) | Verified DPO | B2, B2-noJEPA-pref |

**E0 Smoke Tests:** 9/9 hand fixtures passed (`True`); BB2 sentinel=`12488` (`***`); BB1 sentinel=`12210`; long-doc windowed suffix preserved (`True`); internal causal prefix independence `max_abs_diff=0.0`; frozen base grads=`0`; B1 aux JEPA grads reached `128` lower LoRA tensors; prefill-only KV-cache step-0 diff=`0.0`, decode bf16 max diff=`0.2656`, left-padded batch match=`True`.

## Table T3 — Validation-Only Hyperparameter Selection, Frozen Thresholds, and Validation Metrics

| Backbone | Branch | Benchmark | Arm | Selected LR | lambda_J | lambda_P | Val Threshold (seed=42) | Val Primary ↑ | Val Privacy ↑ | Val Retention ↑ | Empty Rate | Char Ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BB2 | external | quasileak | A0 | 0.0003 | 0.0 | 0.0 | 0.400 | 44.00 | 94.97 | 11.11 | 0.000 | 0.992 |
| BB2 | external | quasileak | A1 | 0.0003 | 0.1 | 0.0 | 0.425 | 45.50 | 85.53 | 22.22 | 0.000 | 0.996 |
| BB2 | external | quasileak | A1-shuffle | 0.0003 | 0.1 | 0.0 | 0.475 | 45.50 | 91.19 | 15.38 | 0.000 | 0.994 |
| BB2 | external | quasileak | A0-group | 0.0003 | 0.0 | 0.1 | 0.600 | 45.00 | 94.97 | 10.26 | 0.000 | 0.995 |
| BB2 | external | quasileak | A2 | 0.0003 | 0.1 | 0.1 | 0.600 | 46.50 | 92.45 | 17.09 | 0.000 | 0.992 |
| BB2 | external | privasis | A0 | 0.0003 | 0.0 | 0.0 | 0.725 | 50.00 | 13.33 | 86.67 | 0.000 | 1.003 |
| BB2 | external | privasis | A1 | 0.001 | 0.1 | 0.0 | 0.775 | 49.16 | 8.33 | 90.00 | 0.000 | 1.000 |
| BB2 | external | privasis | A1-shuffle | 0.001 | 0.1 | 0.0 | 0.625 | 46.67 | 6.67 | 86.67 | 0.000 | 1.003 |
| BB2 | external | redacbench | A0 | 0.0003 | 0.0 | 0.0 | 0.775 | 81.95 | 82.52 | 81.40 | 0.000 | 0.974 |
| BB2 | external | redacbench | A1 | 0.001 | 1.0 | 0.0 | 0.825 | 82.14 | 82.36 | 81.91 | 0.000 | 0.975 |
| BB2 | external | redacbench | A1-shuffle | 0.001 | 1.0 | 0.0 | 0.800 | 81.25 | 81.73 | 80.78 | 0.000 | 0.964 |
| BB2 | external | peep | A0 | 0.0003 | 0.0 | 0.0 | 0.575 | 71.91 | 49.07 | 94.74 | 0.000 | 1.006 |
| BB2 | external | peep | A1 | 0.0003 | 0.1 | 0.0 | 0.725 | 75.13 | 57.45 | 92.82 | 0.000 | 1.008 |
| BB2 | external | peep | A1-shuffle | 0.0003 | 0.1 | 0.0 | 0.700 | 75.29 | 57.76 | 92.82 | 0.000 | 1.009 |
| BB2 | internal | peep | B1 | 0.0001 | 0.1 | 0 | greedy | 87.58 | 78.26 | 96.89 | 0.000 | — |
| BB2 | internal | peep | B2 | 0.0001 | 1.0 | 0 | greedy | 87.66 | 77.95 | 97.37 | 0.000 | — |
| BB2 | internal | peep | B2-noJEPA | 0.0001 | 0.0 | 0 | greedy | 86.77 | 76.40 | 97.13 | 0.000 | — |
| BB2 | internal | privasis | B0 | 0.0001 | 0.0 | 0 | greedy | 68.34 | 55.00 | 81.67 | 0.000 | — |
| BB2 | internal | privasis | B1 | 0.0001 | 1.0 | 0 | greedy | 68.34 | 55.00 | 81.67 | 0.000 | — |
| BB2 | internal | privasis | B2 | 0.0001 | 1.0 | 0 | greedy | 66.66 | 53.33 | 80.00 | 0.000 | — |
| BB2 | internal | privasis | B2-noJEPA | 0.0001 | 0.0 | 0 | greedy | 67.50 | 55.00 | 80.00 | 0.000 | — |
| BB2 | internal | quasileak | B0 | 0.0001 | 0.0 | 0 | greedy | 76.50 | 82.39 | 83.76 | 0.000 | 0.994 |
| BB2 | internal | quasileak | B1 | 0.0001 | 1.0 | 0 | greedy | 75.50 | 81.76 | 82.91 | 0.000 | 0.994 |
| BB2 | internal | quasileak | B2 | 0.0001 | 0.1 | 0 | greedy | 75.00 | 83.02 | 80.34 | 0.000 | 0.994 |
| BB2 | internal | quasileak | B2-noJEPA | 0.0001 | 0.0 | 0 | greedy | 74.50 | 82.39 | 80.34 | 0.000 | 0.994 |
| BB2 | internal | redacbench | B0 | 0.0001 | 0.0 | 0 | greedy | 62.15 | 48.82 | 85.51 | 0.000 | — |
| BB2 | internal | redacbench | B1 | 0.0001 | 1.0 | 0 | greedy | 63.45 | 54.49 | 75.95 | 0.000 | — |
| BB2 | internal | redacbench | B2 | 0.0001 | 0.1 | 0 | greedy | 60.57 | 47.24 | 84.38 | 0.000 | — |
| BB2 | internal | redacbench | B2-noJEPA | 0.0001 | 0.0 | 0 | greedy | 61.56 | 48.19 | 85.20 | 0.000 | — |

## Table T4 — Main End-to-End Output Evaluation Across All Six Primary Targets (Percentages)

| System | Backbone | Reference protocol | Eval n (PZ/QL/RB/PEEP) | Privasis Drop ↑ | Any-Leak ↓ | Keep ↑ | Attr Flip ↓ | QuasiLeak Suppress ↑ | Surface ↑ | Joint Sel. ↑ | RedacBench Security ↑ | Utility ↑ | F1 ↑ | PEEP Case Leak ↓ | Quality ↑ | ATC ↑ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W17 B1 Privasis-Cleaner-4B | Privasis-Cleaner-4B | Historical_W17 | 300/500/514/160 | 94.32 | 25.00 | 88.01 | 3.09 | 11.94 | 97.18 | 47.30 | 26.20 | 89.24 | 40.51 | 40.62 | 49.38 | 26.25 |
| W17 B2 PEEP-PRF8 | Llama-3.1-8B-Instruct | Historical_W17 | 300/500/514/160 | 91.23 | 27.00 | 63.32 | 12.49 | 49.25 | 59.15 | 45.27 | 68.76 | 49.22 | 57.37 | 36.25 | 40.62 | 24.38 |
| W17 B3 Gemma-4-31B-FP8 | Gemma-4-31B-FP8 | Historical_W17 | 300/500/514/160 | 92.68 | 28.33 | 89.60 | 2.62 | 70.15 | 83.57 | 69.93 | 60.90 | 63.51 | 62.18 | 23.12 | 38.12 | 30.63 |
| W17 B4 OPF | DeBERTa-OPF | Historical_W17 | 300/500/514/160 | 39.39 | 88.67 | 61.96 | 0.00 | 0.50 | 99.53 | 43.58 | 34.03 | 81.20 | 47.96 | 55.62 | 73.75 | 31.25 |
| W17 M0 | Privasis-Cleaner-4B | Historical_W17 | 300/500/514/160 | 94.75 | 23.67 | 84.14 | 2.84 | 85.57 | 27.70 | 45.27 | 18.21 | 88.84 | 30.23 | 53.75 | 46.25 | 18.12 |
| W17 M1 | Privasis-Cleaner-4B | Historical_W17 | 300/500/514/160 | 90.11 | 30.67 | 53.92 | 5.79 | 61.69 | 63.85 | 53.72 | 74.05 | 50.87 | 60.31 | 60.00 | 48.12 | 13.12 |
| W17 M2 | Privasis-Cleaner-4B | Historical_W17 | 300/500/514/160 | 90.66 | 30.00 | 52.79 | 5.60 | 65.17 | 61.50 | 54.05 | 75.02 | 49.46 | 59.62 | 58.75 | 46.25 | 13.12 |
| W17 M2_B2 | Llama-3.1-8B-Instruct | Historical_W17 | 300/500/514/160 | 90.08 | 30.00 | 48.76 | 5.89 | 53.23 | 75.12 | 54.05 | 72.82 | 53.97 | 61.99 | 55.62 | 48.75 | 16.88 |
| W17 C1 | Llama-3.1-8B-Instruct | Historical_W17 | 300/500/514/160 | 39.57 | 69.33 | 86.43 | 11.27 | 32.34 | 68.54 | 43.92 | 24.90 | 86.24 | 38.64 | 56.25 | 31.25 | 11.88 |
| W17 C3 CI-Steering | Qwen2.5-7B-CI | Historical_W17 | 300/500/514/160 | 86.53 | 31.67 | 12.67 | 5.17 | 99.50 | 0.00 | 38.51 | 78.59 | 23.13 | 35.74 | 16.88 | 0.00 | 0.00 |
| W23 B1_A0_AUTO | BB1 (4B) | Historical_W23_AUTO | 300/500/514/160 | 73.41 | 59.67 | 83.28 | 12.90 | 70.15 | 88.26 | 73.99 | 73.63 | 55.13 | 63.05 | 70.62 | 53.75 | 5.62 |
| W23 B1_F1_pred_AUTO | BB1 (4B) | Historical_W23_AUTO | 300/500/514/160 | 71.47 | 62.00 | 83.60 | 13.32 | 64.18 | 92.49 | 72.30 | 73.38 | 55.20 | 63.00 | 70.62 | 56.88 | 5.62 |
| W23 B1_F2_geom_AUTO | BB1 (4B) | Historical_W23_AUTO | 300/500/514/160 | 46.65 | 83.67 | 84.76 | 14.78 | 57.21 | 90.61 | 66.55 | 72.40 | 56.90 | 63.72 | 63.75 | 47.50 | 8.75 |
| W23 B1_F_best_AUTO | BB1 (4B) | Historical_W23_AUTO | 300/500/514/160 | 68.28 | 63.33 | 80.89 | 12.23 | 51.24 | 92.49 | 64.53 | 73.10 | 55.11 | 62.84 | 67.50 | 51.25 | 8.12 |
| W23 B1_G3_conj_AUTO | BB1 (4B) | Historical_W23_AUTO | 300/500/514/160 | — | — | — | — | 78.61 | 84.98 | 76.35 | — | — | — | — | — | — |
| W23 B2_A0_AUTO | BB2 (8B) | Historical_W23_AUTO | 300/500/514/160 | 60.66 | 75.00 | 82.39 | 14.75 | 62.19 | 95.31 | 72.97 | 72.40 | 55.27 | 62.68 | 68.75 | 51.25 | 6.88 |
| W23 B2_F1_pred_AUTO | BB2 (8B) | Historical_W23_AUTO | 300/500/514/160 | 59.57 | 73.67 | 83.50 | 15.50 | 81.59 | 88.26 | 79.39 | 72.60 | 55.24 | 62.74 | 68.75 | 50.62 | 8.75 |
| W23 B2_F2_geom_AUTO | BB2 (8B) | Historical_W23_AUTO | 300/500/514/160 | 67.80 | 68.33 | 82.48 | 12.49 | 78.11 | 91.55 | 80.07 | 75.49 | 53.07 | 62.33 | 66.25 | 48.75 | 7.50 |
| W23 B2_F_best_AUTO | BB2 (8B) | Historical_W23_AUTO | 300/500/514/160 | 62.49 | 73.00 | 82.00 | 13.64 | 79.10 | 93.43 | 81.42 | 70.84 | 57.58 | 63.52 | 58.75 | 45.00 | 7.50 |
| W23 B2_G3_conj_AUTO | BB2 (8B) | Historical_W23_AUTO | 300/500/514/160 | — | — | — | — | 79.10 | 90.14 | 79.73 | — | — | — | — | — | — |
| **W24 N0** (s=42) | BB2 | zero_shot | 300/500/514/160 | 88.54 | 30.67 | 82.55 | 6.09 | 64.18 | 49.77 | 49.66 | 72.43 | 48.39 | 58.02 | 33.75 | 25.62 | 16.88 |
| **W24 A0** (s=15,42,67) | BB2 | y_edit_shared | 300/500/514/160 | 57.74 ± 8.34 | 63.44 ± 9.17 | 64.63 ± 9.18 | 6.58 ± 0.96 | 88.89 ± 1.25 | 12.36 ± 2.31 | 39.75 ± 0.70 | 60.49 ± 2.03 | 66.80 ± 0.70 | 63.47 ± 0.82 | 81.25 ± 5.12 | 86.67 ± 1.91 | 13.96 ± 4.61 |
| **W24 A1** (s=15,42,67) | BB2 | y_edit_shared | 300/500/514/160 | 34.89 ± 2.53 | 81.22 ± 1.57 | 84.00 ± 2.62 | 6.91 ± 0.83 | 82.26 ± 7.60 | 22.07 ± 9.07 | 41.78 ± 2.04 | 58.75 ± 0.95 | 69.07 ± 0.46 | 63.49 ± 0.55 | 79.79 ± 13.14 | 83.55 ± 7.64 | 14.79 ± 10.01 |
| **W24 A1-shuffle** (s=15,42,67) | BB2 | y_edit_shared | 300/500/514/160 | 43.13 ± 11.79 | 75.56 ± 9.05 | 82.66 ± 4.40 | 7.60 ± 1.54 | 79.93 ± 0.76 | 29.58 ± 3.08 | 43.81 ± 1.36 | 58.55 ± 0.54 | 68.81 ± 0.58 | 63.27 ± 0.09 | 78.96 ± 12.57 | 83.33 ± 8.44 | 15.00 ± 8.60 |
| **W24 A0-group** (s=15,42,67) | BB2 | y_edit_shared | 0/500/0/0 | — | — | — | — | 85.07 ± 1.00 | 17.06 ± 1.44 | 41.55 ± 1.02 | — | — | — | — | — | — |
| **W24 A2** (s=15,42,67) | BB2 | y_edit_shared | 0/500/0/0 | — | — | — | — | 79.77 ± 9.18 | 23.00 ± 5.86 | 42.34 ± 2.63 | — | — | — | — | — | — |
| **W24 B0** (s=42) | BB2 | y_edit_shared | 300/500/514/160 | 79.17 | 46.67 | 84.04 | 9.77 | 73.13 | 84.98 | 73.31 | 54.53 | 64.14 | 58.94 | 32.50 | 67.50 | 44.38 |
| **W24 B1** (s=42) | BB2 | y_edit_shared | 300/500/514/160 | 79.75 | 44.00 | 83.32 | 9.24 | 73.63 | 88.26 | 76.01 | 52.83 | 64.95 | 58.26 | 31.87 | 60.62 | 40.62 |
| **W24 B2-noJEPA** (s=42) | BB2 | y_edit_shared | 300/500/514/160 | 79.63 | 44.67 | 83.49 | 8.51 | 74.63 | 84.98 | 74.66 | 52.21 | 65.06 | 57.93 | 31.87 | 60.62 | 38.12 |
| **W24 B2** (s=42) | BB2 | y_edit_shared | 300/500/514/160 | 80.05 | 46.33 | 83.43 | 9.61 | 75.62 | 86.38 | 76.69 | 55.00 | 63.27 | 58.84 | 32.50 | 59.38 | 41.88 |
| **W24 B2-shuffle** (s=42) | BB2 | y_edit_shared | 300/500/514/160 | 80.50 | 45.00 | 83.32 | 9.71 | 74.63 | 86.38 | 76.01 | 52.38 | 65.04 | 58.03 | 32.50 | 55.62 | 37.50 |
| **W24 B2-noJEPA-pref** (s=42) | BB2 | y_edit_shared | 0/500/0/160 | — | — | — | — | 82.59 | 83.57 | 78.38 | — | — | — | 30.00 | 59.38 | 41.25 |
| **W24 B3** (s=42) | BB2 | y_edit_shared | 0/500/0/160 | — | — | — | — | 84.08 | 84.04 | 79.39 | — | — | — | 30.00 | 58.13 | 40.62 |

### Table T4b — Per-Seed Individual Measurements and 95% Bootstrap CIs (Week 24 Arms)

| System | Privasis Any-Leak (95% CI) | Privasis Keep (95% CI) | QuasiLeak Joint Sel (95% CI) | RedacBench F1 | PEEP Leak (95% CI) | PEEP ATC (95% CI) |
|---|---|---|---|---|---|---|
| BB2_A0-group_s15 | —  | —  | 42.57 [36.82, 48.31] | — | —  | —  |
| BB2_A0-group_s42 | —  | —  | 40.54 [35.14, 46.28] | — | —  | —  |
| BB2_A0-group_s67 | —  | —  | 41.55 [36.15, 47.3] | — | —  | —  |
| BB2_A0_s15 | 63.33 [58.33, 69.0] | 64.19 [59.28, 69.18] | 39.53 [34.12, 45.27] | 63.29 | 76.88 [70.0, 83.12] | 17.50 [11.88, 23.75] |
| BB2_A0_s42 | 72.67 [67.67, 77.33] | 74.02 [69.43, 78.39] | 40.54 [34.8, 45.95] | 62.76 | 80.00 [73.75, 85.62] | 15.62 [10.62, 21.88] |
| BB2_A0_s67 | 54.33 [48.67, 59.67] | 55.67 [50.38, 60.8] | 39.19 [33.45, 44.93] | 64.37 | 86.88 [81.25, 91.88] | 8.75 [4.38, 13.75] |
| BB2_A1-shuffle_s15 | 70.67 [65.67, 76.0] | 79.42 [75.52, 83.44] | 43.58 [37.84, 48.99] | 63.37 | 82.50 [76.25, 88.12] | 13.12 [8.12, 18.75] |
| BB2_A1-shuffle_s42 | 70.00 [65.0, 75.33] | 80.89 [76.99, 84.66] | 42.57 [36.49, 48.31] | 63.21 | 65.00 [57.5, 72.5] | 24.38 [18.12, 31.25] |
| BB2_A1-shuffle_s67 | 86.00 [82.0, 90.0] | 87.67 [84.33, 90.95] | 45.27 [39.53, 51.01] | 63.22 | 89.38 [84.38, 93.75] | 7.50 [3.75, 11.88] |
| BB2_A1_s15 | 80.67 [76.33, 85.0] | 82.68 [78.87, 86.33] | 39.86 [34.12, 45.61] | 64.13 | 80.62 [73.75, 86.88] | 14.37 [8.75, 20.0] |
| BB2_A1_s42 | 83.00 [79.0, 87.0] | 87.02 [83.6, 90.19] | 41.55 [35.81, 47.3] | 63.16 | 66.25 [58.75, 73.75] | 25.00 [18.12, 32.5] |
| BB2_A1_s67 | 80.00 [75.33, 84.33] | 82.31 [78.19, 86.17] | 43.92 [38.18, 49.66] | 63.18 | 92.50 [88.12, 96.25] | 5.00 [1.88, 8.75] |
| BB2_A2_s15 | —  | —  | 40.20 [34.8, 45.61] | — | —  | —  |
| BB2_A2_s42 | —  | —  | 45.27 [39.53, 51.01] | — | —  | —  |
| BB2_A2_s67 | —  | —  | 41.55 [35.81, 47.3] | — | —  | —  |
| BB2_B0_s42 | 46.67 [41.0, 52.33] | 84.04 [80.14, 87.57] | 73.31 [68.24, 78.38] | 58.94 | 32.50 [25.62, 40.0] | 44.38 [36.88, 51.88] |
| BB2_B1_s42 | 44.00 [38.33, 49.67] | 83.32 [79.41, 86.87] | 76.01 [70.95, 80.74] | 58.26 | 31.87 [24.38, 39.38] | 40.62 [33.12, 48.75] |
| BB2_B2-noJEPA-pref_s42 | —  | —  | 78.38 [73.65, 82.77] | — | 30.00 [23.12, 37.5] | 41.25 [33.12, 48.75] |
| BB2_B2-noJEPA_s42 | 44.67 [39.0, 50.33] | 83.49 [79.66, 87.03] | 74.66 [69.59, 79.39] | 57.93 | 31.87 [24.38, 39.38] | 38.12 [30.63, 45.62] |
| BB2_B2-shuffle_s42 | 45.00 [39.33, 50.67] | 83.32 [79.46, 86.85] | 76.01 [70.95, 80.74] | 58.03 | 32.50 [25.62, 40.0] | 37.50 [30.63, 45.0] |
| BB2_B2_s42 | 46.33 [40.67, 52.0] | 83.43 [79.53, 87.17] | 76.69 [71.62, 81.42] | 58.84 | 32.50 [25.62, 40.0] | 41.88 [33.75, 49.38] |
| BB2_B3_s42 | —  | —  | 79.39 [74.66, 83.78] | — | 30.00 [23.12, 37.5] | 40.62 [33.12, 48.12] |
| BB2_N0_s42 | 30.67 [25.67, 35.67] | 82.55 [78.75, 86.32] | 49.66 [44.26, 55.41] | 58.02 | 33.75 [26.88, 41.25] | 16.88 [11.25, 23.12] |

![Figure 1: Privacy-utility operating points across all four benchmarks](week24_data/figures/fig1_tradeoff_panels.png)
*Figure 1. Fixed validation-selected operating points on QuasiLeak (n=500 pairs), Privasis-Zero (n=300 base OOF), RedacBench (n=514 OOF, 8,053 propositions), and PEEP tdev (n=160) for BB2 seed=42 arms alongside stored Week 17 and Week 23 AUTO reference systems.*

## Table T5 — Paired Cluster Bootstrap Contrasts (2,000 Replicates, 95% CIs, Seed=42)

| Backbone | Contrast | Metric | Mean A (%) | Mean B (%) | Delta (pp) | 95% Bootstrap CI | Clusters | 0 Excluded |
|---|---|---|---|---|---|---|---|---|
| BB2 | A1 - A0 | `peep_atc` | 25.00 | 15.62 | +9.38 | [3.75, 15.00] | 160 | True |
| BB2 | A1 - A0 | `peep_leak` | 66.25 | 80.00 | -13.75 | [-19.38, -8.12] | 160 | True |
| BB2 | A1 - A0 | `peep_qual` | 76.88 | 86.25 | -9.38 | [-16.25, -3.12] | 160 | True |
| BB2 | A1 - A0 | `pz_any_leak` | 83.00 | 72.67 | +10.33 | [6.33, 14.33] | 300 | True |
| BB2 | A1 - A0 | `pz_drop` | 32.05 | 49.19 | -17.14 | [-22.52, -11.76] | 196 | True |
| BB2 | A1 - A0 | `pz_keep` | 87.02 | 74.02 | +13.01 | [9.74, 16.44] | 300 | True |
| BB2 | A1 - A0 | `ql_joint_sel` | 41.55 | 40.54 | +1.01 | [-3.49, 5.18] | 99 | False |
| BB2 | A1 - A0 | `ql_suppress` | 80.65 | 89.29 | -8.63 | [-14.29, -3.14] | 82 | True |
| BB2 | A1 - A0 | `ql_surface` | 22.99 | 14.29 | +8.70 | [2.85, 14.74] | 92 | True |
| BB2 | A1 - A0 | `rb_f1_doc` | 51.84 | 50.93 | +0.91 | [-1.11, 2.92] | 464 | False |
| BB2 | A1 - A0 | `rb_sec_doc` | 57.39 | 57.79 | -0.40 | [-2.46, 1.70] | 514 | False |
| BB2 | A1 - A0 | `rb_util_doc` | 69.21 | 67.86 | +1.35 | [-0.68, 3.32] | 464 | False |
| BB2 | A1 - A1-shuffle | `peep_atc` | 25.00 | 24.38 | +0.62 | [-3.12, 4.38] | 160 | False |
| BB2 | A1 - A1-shuffle | `peep_leak` | 66.25 | 65.00 | +1.25 | [0.00, 3.12] | 160 | False |
| BB2 | A1 - A1-shuffle | `peep_qual` | 76.88 | 75.00 | +1.88 | [-4.38, 8.12] | 160 | False |
| BB2 | A1 - A1-shuffle | `pz_any_leak` | 83.00 | 70.00 | +13.00 | [9.00, 17.00] | 300 | True |
| BB2 | A1 - A1-shuffle | `pz_drop` | 32.05 | 50.17 | -18.12 | [-23.00, -13.46] | 196 | True |
| BB2 | A1 - A1-shuffle | `pz_keep` | 87.02 | 80.89 | +6.13 | [3.71, 8.91] | 300 | True |
| BB2 | A1 - A1-shuffle | `ql_joint_sel` | 41.55 | 42.57 | -1.01 | [-4.07, 1.97] | 99 | False |
| BB2 | A1 - A1-shuffle | `ql_suppress` | 80.65 | 79.46 | +1.19 | [-2.30, 4.46] | 82 | False |
| BB2 | A1 - A1-shuffle | `ql_surface` | 22.99 | 25.18 | -2.20 | [-5.78, 1.45] | 92 | False |
| BB2 | A1 - A1-shuffle | `rb_f1_doc` | 51.84 | 51.81 | +0.03 | [-1.78, 1.82] | 464 | False |
| BB2 | A1 - A1-shuffle | `rb_sec_doc` | 57.39 | 57.58 | -0.20 | [-2.01, 1.71] | 514 | False |
| BB2 | A1 - A1-shuffle | `rb_util_doc` | 69.21 | 69.14 | +0.08 | [-1.67, 1.91] | 464 | False |
| BB2 | A1-shuffle - A0 | `peep_atc` | 24.38 | 15.62 | +8.75 | [3.12, 14.38] | 160 | True |
| BB2 | A1-shuffle - A0 | `peep_leak` | 65.00 | 80.00 | -15.00 | [-20.62, -9.38] | 160 | True |
| BB2 | A1-shuffle - A0 | `peep_qual` | 75.00 | 86.25 | -11.25 | [-18.12, -4.38] | 160 | True |
| BB2 | A1-shuffle - A0 | `pz_any_leak` | 70.00 | 72.67 | -2.67 | [-7.00, 1.67] | 300 | False |
| BB2 | A1-shuffle - A0 | `pz_drop` | 50.17 | 49.19 | +0.97 | [-3.53, 5.38] | 196 | False |
| BB2 | A1-shuffle - A0 | `pz_keep` | 80.89 | 74.02 | +6.87 | [3.44, 10.18] | 300 | True |
| BB2 | A1-shuffle - A0 | `ql_joint_sel` | 42.57 | 40.54 | +2.03 | [-2.26, 6.38] | 99 | False |
| BB2 | A1-shuffle - A0 | `ql_suppress` | 79.46 | 89.29 | -9.82 | [-15.12, -4.66] | 82 | True |
| BB2 | A1-shuffle - A0 | `ql_surface` | 25.18 | 14.29 | +10.90 | [4.79, 17.03] | 92 | True |
| BB2 | A1-shuffle - A0 | `rb_f1_doc` | 51.81 | 50.93 | +0.89 | [-0.96, 2.79] | 464 | False |
| BB2 | A1-shuffle - A0 | `rb_sec_doc` | 57.58 | 57.79 | -0.21 | [-2.10, 1.79] | 514 | False |
| BB2 | A1-shuffle - A0 | `rb_util_doc` | 69.14 | 67.86 | +1.27 | [-1.01, 3.49] | 464 | False |
| BB2 | A2 - A1 | `ql_joint_sel` | 45.27 | 41.55 | +3.72 | [-0.94, 8.80] | 99 | False |
| BB2 | A2 - A1 | `ql_suppress` | 82.44 | 80.65 | +1.79 | [-3.75, 7.62] | 82 | False |
| BB2 | A2 - A1 | `ql_surface` | 27.11 | 22.99 | +4.12 | [-2.25, 10.60] | 92 | False |
| BB2 | A0-group - A0 | `ql_joint_sel` | 40.54 | 40.54 | +0.00 | [-4.01, 3.90] | 99 | False |
| BB2 | A0-group - A0 | `ql_suppress` | 86.90 | 89.29 | -2.38 | [-6.82, 2.10] | 82 | False |
| BB2 | A0-group - A0 | `ql_surface` | 14.47 | 14.29 | +0.18 | [-5.47, 5.71] | 92 | False |
| BB2 | A2 - A0 | `ql_joint_sel` | 45.27 | 40.54 | +4.73 | [1.29, 8.36] | 99 | True |
| BB2 | A2 - A0 | `ql_suppress` | 82.44 | 89.29 | -6.85 | [-11.33, -2.27] | 82 | True |
| BB2 | A2 - A0 | `ql_surface` | 27.11 | 14.29 | +12.82 | [7.49, 18.32] | 92 | True |
| BB2 | B1 - B0 | `peep_atc` | 40.62 | 44.38 | -3.75 | [-10.00, 2.50] | 160 | False |
| BB2 | B1 - B0 | `peep_leak` | 31.88 | 32.50 | -0.62 | [-3.75, 1.88] | 160 | False |
| BB2 | B1 - B0 | `peep_qual` | 60.62 | 67.50 | -6.88 | [-13.75, 0.62] | 160 | False |
| BB2 | B1 - B0 | `pz_any_leak` | 44.00 | 46.67 | -2.67 | [-5.67, 0.00] | 300 | False |
| BB2 | B1 - B0 | `pz_drop` | 79.75 | 79.17 | +0.58 | [-1.69, 2.93] | 196 | False |
| BB2 | B1 - B0 | `pz_keep` | 83.32 | 84.04 | -0.72 | [-2.17, 0.61] | 300 | False |
| BB2 | B1 - B0 | `ql_joint_sel` | 76.01 | 73.31 | +2.70 | [-0.36, 6.06] | 99 | False |
| BB2 | B1 - B0 | `ql_suppress` | 74.11 | 73.21 | +0.89 | [-2.68, 4.57] | 82 | False |
| BB2 | B1 - B0 | `ql_surface` | 88.46 | 84.89 | +3.57 | [-0.29, 7.91] | 92 | False |
| BB2 | B1 - B0 | `rb_f1_doc` | 39.54 | 41.00 | -1.46 | [-3.25, 0.42] | 464 | False |
| BB2 | B1 - B0 | `rb_sec_doc` | 53.12 | 54.62 | -1.50 | [-3.29, 0.28] | 514 | False |
| BB2 | B1 - B0 | `rb_util_doc` | 62.83 | 62.78 | +0.05 | [-1.98, 2.18] | 464 | False |
| BB2 | B2 - B2-noJEPA | `peep_atc` | 41.88 | 38.12 | +3.75 | [-1.25, 8.75] | 160 | False |
| BB2 | B2 - B2-noJEPA | `peep_leak` | 32.50 | 31.88 | +0.62 | [-1.25, 3.12] | 160 | False |
| BB2 | B2 - B2-noJEPA | `peep_qual` | 59.38 | 60.62 | -1.25 | [-8.12, 5.62] | 160 | False |
| BB2 | B2 - B2-noJEPA | `pz_any_leak` | 46.33 | 44.67 | +1.67 | [-1.00, 4.33] | 300 | False |
| BB2 | B2 - B2-noJEPA | `pz_drop` | 80.05 | 79.63 | +0.41 | [-1.76, 2.94] | 196 | False |
| BB2 | B2 - B2-noJEPA | `pz_keep` | 83.43 | 83.49 | -0.06 | [-1.78, 1.78] | 300 | False |
| BB2 | B2 - B2-noJEPA | `ql_joint_sel` | 76.69 | 74.66 | +2.03 | [0.00, 4.39] | 99 | False |
| BB2 | B2 - B2-noJEPA | `ql_suppress` | 75.89 | 74.70 | +1.19 | [-1.20, 3.75] | 82 | False |
| BB2 | B2 - B2-noJEPA | `ql_surface` | 86.81 | 84.89 | +1.92 | [-0.56, 4.78] | 92 | False |
| BB2 | B2 - B2-noJEPA | `rb_f1_doc` | 39.89 | 39.99 | -0.11 | [-1.75, 1.55] | 464 | False |
| BB2 | B2 - B2-noJEPA | `rb_sec_doc` | 54.46 | 53.00 | +1.46 | [-0.30, 3.20] | 514 | False |
| BB2 | B2 - B2-noJEPA | `rb_util_doc` | 61.88 | 63.43 | -1.55 | [-3.44, 0.32] | 464 | False |
| BB2 | B2 - B1 | `peep_atc` | 41.88 | 40.62 | +1.25 | [-5.00, 7.50] | 160 | False |
| BB2 | B2 - B1 | `peep_leak` | 32.50 | 31.88 | +0.62 | [-1.25, 3.12] | 160 | False |
| BB2 | B2 - B1 | `peep_qual` | 59.38 | 60.62 | -1.25 | [-8.12, 6.25] | 160 | False |
| BB2 | B2 - B1 | `pz_any_leak` | 46.33 | 44.00 | +2.33 | [-1.00, 5.67] | 300 | False |
| BB2 | B2 - B1 | `pz_drop` | 80.05 | 79.75 | +0.30 | [-1.97, 2.66] | 196 | False |
| BB2 | B2 - B1 | `pz_keep` | 83.43 | 83.32 | +0.11 | [-1.33, 1.61] | 300 | False |
| BB2 | B2 - B1 | `ql_joint_sel` | 76.69 | 76.01 | +0.68 | [-2.31, 3.85] | 99 | False |
| BB2 | B2 - B1 | `ql_suppress` | 75.89 | 74.11 | +1.79 | [-2.14, 5.62] | 82 | False |
| BB2 | B2 - B1 | `ql_surface` | 86.81 | 88.46 | -1.65 | [-5.40, 2.00] | 92 | False |
| BB2 | B2 - B1 | `rb_f1_doc` | 39.89 | 39.54 | +0.34 | [-1.40, 2.06] | 464 | False |
| BB2 | B2 - B1 | `rb_sec_doc` | 54.46 | 53.12 | +1.34 | [-0.56, 3.16] | 514 | False |
| BB2 | B2 - B1 | `rb_util_doc` | 61.88 | 62.83 | -0.95 | [-2.92, 1.02] | 464 | False |
| BB2 | B2 - B0 | `peep_atc` | 41.88 | 44.38 | -2.50 | [-8.12, 3.75] | 160 | False |
| BB2 | B2 - B0 | `peep_leak` | 32.50 | 32.50 | +0.00 | [-2.50, 2.50] | 160 | False |
| BB2 | B2 - B0 | `peep_qual` | 59.38 | 67.50 | -8.12 | [-15.00, -0.62] | 160 | True |
| BB2 | B2 - B0 | `pz_any_leak` | 46.33 | 46.67 | -0.33 | [-3.67, 3.00] | 300 | False |
| BB2 | B2 - B0 | `pz_drop` | 80.05 | 79.17 | +0.88 | [-1.74, 3.68] | 196 | False |
| BB2 | B2 - B0 | `pz_keep` | 83.43 | 84.04 | -0.61 | [-1.78, 0.39] | 300 | False |
| BB2 | B2 - B0 | `ql_joint_sel` | 76.69 | 73.31 | +3.38 | [0.66, 6.37] | 99 | True |
| BB2 | B2 - B0 | `ql_suppress` | 75.89 | 73.21 | +2.68 | [-0.94, 6.45] | 82 | False |
| BB2 | B2 - B0 | `ql_surface` | 86.81 | 84.89 | +1.92 | [-1.05, 4.95] | 92 | False |
| BB2 | B2 - B0 | `rb_f1_doc` | 39.89 | 41.00 | -1.12 | [-2.90, 0.72] | 464 | False |
| BB2 | B2 - B0 | `rb_sec_doc` | 54.46 | 54.62 | -0.16 | [-2.04, 1.68] | 514 | False |
| BB2 | B2 - B0 | `rb_util_doc` | 61.88 | 62.78 | -0.90 | [-2.90, 1.08] | 464 | False |
| BB2 | B2 - B2-shuffle | `peep_atc` | 41.88 | 37.50 | +4.38 | [-0.62, 10.00] | 160 | False |
| BB2 | B2 - B2-shuffle | `peep_leak` | 32.50 | 32.50 | +0.00 | [-3.12, 3.12] | 160 | False |
| BB2 | B2 - B2-shuffle | `peep_qual` | 59.38 | 55.62 | +3.75 | [-3.12, 10.62] | 160 | False |
| BB2 | B2 - B2-shuffle | `pz_any_leak` | 46.33 | 45.00 | +1.33 | [-2.00, 4.33] | 300 | False |
| BB2 | B2 - B2-shuffle | `pz_drop` | 80.05 | 80.50 | -0.45 | [-2.54, 1.58] | 196 | False |
| BB2 | B2 - B2-shuffle | `pz_keep` | 83.43 | 83.32 | +0.11 | [-1.67, 1.83] | 300 | False |
| BB2 | B2 - B2-shuffle | `ql_joint_sel` | 76.69 | 76.01 | +0.68 | [-1.97, 3.31] | 99 | False |
| BB2 | B2 - B2-shuffle | `ql_suppress` | 75.89 | 75.30 | +0.60 | [-1.96, 3.16] | 82 | False |
| BB2 | B2 - B2-shuffle | `ql_surface` | 86.81 | 86.81 | +0.00 | [-3.49, 3.47] | 92 | False |
| BB2 | B2 - B2-shuffle | `rb_f1_doc` | 39.89 | 39.76 | +0.12 | [-1.58, 1.81] | 464 | False |
| BB2 | B2 - B2-shuffle | `rb_sec_doc` | 54.46 | 52.47 | +1.99 | [0.21, 3.76] | 514 | True |
| BB2 | B2 - B2-shuffle | `rb_util_doc` | 61.88 | 63.40 | -1.52 | [-3.43, 0.27] | 464 | False |
| BB2 | B2-shuffle - B2-noJEPA | `peep_atc` | 37.50 | 38.12 | -0.62 | [-5.62, 3.75] | 160 | False |
| BB2 | B2-shuffle - B2-noJEPA | `peep_leak` | 32.50 | 31.88 | +0.62 | [-1.88, 3.75] | 160 | False |
| BB2 | B2-shuffle - B2-noJEPA | `peep_qual` | 55.62 | 60.62 | -5.00 | [-11.25, 1.25] | 160 | False |
| BB2 | B2-shuffle - B2-noJEPA | `pz_any_leak` | 45.00 | 44.67 | +0.33 | [-3.00, 3.67] | 300 | False |
| BB2 | B2-shuffle - B2-noJEPA | `pz_drop` | 80.50 | 79.63 | +0.86 | [-1.23, 3.23] | 196 | False |
| BB2 | B2-shuffle - B2-noJEPA | `pz_keep` | 83.32 | 83.49 | -0.17 | [-1.67, 1.33] | 300 | False |
| BB2 | B2-shuffle - B2-noJEPA | `ql_joint_sel` | 76.01 | 74.66 | +1.35 | [-1.39, 4.28] | 99 | False |
| BB2 | B2-shuffle - B2-noJEPA | `ql_suppress` | 75.30 | 74.70 | +0.60 | [-2.19, 3.69] | 82 | False |
| BB2 | B2-shuffle - B2-noJEPA | `ql_surface` | 86.81 | 84.89 | +1.92 | [-1.69, 5.77] | 92 | False |
| BB2 | B2-shuffle - B2-noJEPA | `rb_f1_doc` | 39.76 | 39.99 | -0.23 | [-1.76, 1.36] | 464 | False |
| BB2 | B2-shuffle - B2-noJEPA | `rb_sec_doc` | 52.47 | 53.00 | -0.53 | [-2.31, 1.18] | 514 | False |
| BB2 | B2-shuffle - B2-noJEPA | `rb_util_doc` | 63.40 | 63.43 | -0.03 | [-1.83, 1.86] | 464 | False |
| BB2 | B2-noJEPA - B0 | `peep_atc` | 38.12 | 44.38 | -6.25 | [-11.25, -0.62] | 160 | True |
| BB2 | B2-noJEPA - B0 | `peep_leak` | 31.88 | 32.50 | -0.62 | [-3.12, 1.25] | 160 | False |
| BB2 | B2-noJEPA - B0 | `peep_qual` | 60.62 | 67.50 | -6.88 | [-13.12, 0.00] | 160 | False |
| BB2 | B2-noJEPA - B0 | `pz_any_leak` | 44.67 | 46.67 | -2.00 | [-5.00, 1.00] | 300 | False |
| BB2 | B2-noJEPA - B0 | `pz_drop` | 79.63 | 79.17 | +0.47 | [-1.58, 2.49] | 196 | False |
| BB2 | B2-noJEPA - B0 | `pz_keep` | 83.49 | 84.04 | -0.56 | [-2.56, 1.33] | 300 | False |
| BB2 | B2-noJEPA - B0 | `ql_joint_sel` | 74.66 | 73.31 | +1.35 | [-1.35, 4.09] | 99 | False |
| BB2 | B2-noJEPA - B0 | `ql_suppress` | 74.70 | 73.21 | +1.49 | [-2.13, 5.18] | 82 | False |
| BB2 | B2-noJEPA - B0 | `ql_surface` | 84.89 | 84.89 | +0.00 | [-2.15, 2.23] | 92 | False |
| BB2 | B2-noJEPA - B0 | `rb_f1_doc` | 39.99 | 41.00 | -1.01 | [-2.74, 0.72] | 464 | False |
| BB2 | B2-noJEPA - B0 | `rb_sec_doc` | 53.00 | 54.62 | -1.63 | [-3.40, 0.00] | 514 | False |
| BB2 | B2-noJEPA - B0 | `rb_util_doc` | 63.43 | 62.78 | +0.65 | [-1.08, 2.42] | 464 | False |
| BB2 | B0 - N0 | `peep_atc` | 44.38 | 16.88 | +27.50 | [18.75, 35.62] | 160 | True |
| BB2 | B0 - N0 | `peep_leak` | 32.50 | 33.75 | -1.25 | [-7.50, 5.62] | 160 | False |
| BB2 | B0 - N0 | `peep_qual` | 67.50 | 25.62 | +41.88 | [31.88, 51.25] | 160 | True |
| BB2 | B0 - N0 | `pz_any_leak` | 46.67 | 30.67 | +16.00 | [10.33, 21.33] | 300 | True |
| BB2 | B0 - N0 | `pz_drop` | 79.17 | 88.54 | -9.38 | [-13.27, -5.67] | 196 | True |
| BB2 | B0 - N0 | `pz_keep` | 84.04 | 82.55 | +1.50 | [-1.81, 4.72] | 300 | False |
| BB2 | B0 - N0 | `ql_joint_sel` | 73.31 | 49.66 | +23.65 | [16.89, 29.97] | 99 | True |
| BB2 | B0 - N0 | `ql_suppress` | 73.21 | 64.09 | +9.13 | [1.45, 16.67] | 82 | True |
| BB2 | B0 - N0 | `ql_surface` | 84.89 | 51.65 | +33.24 | [24.41, 41.24] | 92 | True |
| BB2 | B0 - N0 | `rb_f1_doc` | 41.00 | 46.29 | -5.28 | [-8.57, -2.06] | 464 | True |
| BB2 | B0 - N0 | `rb_sec_doc` | 54.62 | 72.85 | -18.22 | [-21.31, -15.06] | 514 | True |
| BB2 | B0 - N0 | `rb_util_doc` | 62.78 | 49.45 | +13.33 | [9.29, 17.11] | 464 | True |
| BB2 | B2 - N0 | `peep_atc` | 41.88 | 16.88 | +25.00 | [16.88, 33.12] | 160 | True |
| BB2 | B2 - N0 | `peep_leak` | 32.50 | 33.75 | -1.25 | [-8.12, 5.62] | 160 | False |
| BB2 | B2 - N0 | `peep_qual` | 59.38 | 25.62 | +33.75 | [24.38, 43.12] | 160 | True |
| BB2 | B2 - N0 | `pz_any_leak` | 46.33 | 30.67 | +15.67 | [10.00, 21.00] | 300 | True |
| BB2 | B2 - N0 | `pz_drop` | 80.05 | 88.54 | -8.50 | [-12.30, -4.64] | 196 | True |
| BB2 | B2 - N0 | `pz_keep` | 83.43 | 82.55 | +0.88 | [-2.37, 4.25] | 300 | False |
| BB2 | B2 - N0 | `ql_joint_sel` | 76.69 | 49.66 | +27.03 | [20.68, 33.10] | 99 | True |
| BB2 | B2 - N0 | `ql_suppress` | 75.89 | 64.09 | +11.81 | [4.69, 18.84] | 82 | True |
| BB2 | B2 - N0 | `ql_surface` | 86.81 | 51.65 | +35.16 | [26.92, 42.93] | 92 | True |
| BB2 | B2 - N0 | `rb_f1_doc` | 39.89 | 46.29 | -6.40 | [-9.62, -3.15] | 464 | True |
| BB2 | B2 - N0 | `rb_sec_doc` | 54.46 | 72.85 | -18.39 | [-21.61, -15.39] | 514 | True |
| BB2 | B2 - N0 | `rb_util_doc` | 61.88 | 49.45 | +12.43 | [8.68, 16.00] | 464 | True |
| BB2 | B3 - B2 | `peep_atc` | 40.62 | 41.88 | -1.25 | [-6.25, 4.38] | 160 | False |
| BB2 | B3 - B2 | `peep_leak` | 30.00 | 32.50 | -2.50 | [-5.00, -0.62] | 160 | True |
| BB2 | B3 - B2 | `peep_qual` | 58.12 | 59.38 | -1.25 | [-8.12, 6.25] | 160 | False |
| BB2 | B3 - B2 | `ql_joint_sel` | 79.39 | 76.69 | +2.70 | [0.00, 5.35] | 99 | False |
| BB2 | B3 - B2 | `ql_suppress` | 85.12 | 75.89 | +9.23 | [5.03, 13.66] | 82 | True |
| BB2 | B3 - B2 | `ql_surface` | 84.07 | 86.81 | -2.75 | [-5.59, -0.49] | 92 | True |
| BB2 | B2-noJEPA-pref - B2-noJEPA | `peep_atc` | 41.25 | 38.12 | +3.12 | [-2.50, 8.75] | 160 | False |
| BB2 | B2-noJEPA-pref - B2-noJEPA | `peep_leak` | 30.00 | 31.88 | -1.88 | [-5.00, 0.62] | 160 | False |
| BB2 | B2-noJEPA-pref - B2-noJEPA | `peep_qual` | 59.38 | 60.62 | -1.25 | [-7.50, 5.62] | 160 | False |
| BB2 | B2-noJEPA-pref - B2-noJEPA | `ql_joint_sel` | 78.38 | 74.66 | +3.72 | [0.65, 6.97] | 99 | True |
| BB2 | B2-noJEPA-pref - B2-noJEPA | `ql_suppress` | 83.63 | 74.70 | +8.93 | [4.91, 13.21] | 82 | True |
| BB2 | B2-noJEPA-pref - B2-noJEPA | `ql_surface` | 83.52 | 84.89 | -1.37 | [-4.39, 1.51] | 92 | False |
| BB2 | B3 - B2-noJEPA-pref | `peep_atc` | 40.62 | 41.25 | -0.62 | [-5.62, 4.38] | 160 | False |
| BB2 | B3 - B2-noJEPA-pref | `peep_leak` | 30.00 | 30.00 | +0.00 | [0.00, 0.00] | 160 | False |
| BB2 | B3 - B2-noJEPA-pref | `peep_qual` | 58.12 | 59.38 | -1.25 | [-7.50, 5.00] | 160 | False |
| BB2 | B3 - B2-noJEPA-pref | `ql_joint_sel` | 79.39 | 78.38 | +1.01 | [-0.97, 3.12] | 99 | False |
| BB2 | B3 - B2-noJEPA-pref | `ql_suppress` | 85.12 | 83.63 | +1.49 | [-1.80, 5.16] | 82 | False |
| BB2 | B3 - B2-noJEPA-pref | `ql_surface` | 84.07 | 83.52 | +0.55 | [0.00, 1.74] | 92 | False |
| BB2 | B2 - A1 | `peep_atc` | 41.88 | 25.00 | +16.88 | [10.00, 24.38] | 160 | True |
| BB2 | B2 - A1 | `peep_leak` | 32.50 | 66.25 | -33.75 | [-40.62, -26.25] | 160 | True |
| BB2 | B2 - A1 | `peep_qual` | 59.38 | 76.88 | -17.50 | [-25.62, -9.38] | 160 | True |
| BB2 | B2 - A1 | `pz_any_leak` | 46.33 | 83.00 | -36.67 | [-42.67, -30.33] | 300 | True |
| BB2 | B2 - A1 | `pz_drop` | 80.05 | 32.05 | +48.00 | [41.52, 54.86] | 196 | True |
| BB2 | B2 - A1 | `pz_keep` | 83.43 | 87.02 | -3.59 | [-6.78, -0.47] | 300 | True |
| BB2 | B2 - A1 | `ql_joint_sel` | 76.69 | 41.55 | +35.14 | [28.01, 43.05] | 99 | True |
| BB2 | B2 - A1 | `ql_suppress` | 75.89 | 80.65 | -4.76 | [-11.83, 2.87] | 82 | False |
| BB2 | B2 - A1 | `ql_surface` | 86.81 | 22.99 | +63.83 | [56.63, 70.94] | 92 | True |
| BB2 | B2 - A1 | `rb_f1_doc` | 39.89 | 51.84 | -11.95 | [-14.81, -8.95] | 464 | True |
| BB2 | B2 - A1 | `rb_sec_doc` | 54.46 | 57.39 | -2.93 | [-6.04, 0.29] | 514 | False |
| BB2 | B2 - A1 | `rb_util_doc` | 61.88 | 69.21 | -7.33 | [-10.73, -3.93] | 464 | True |
| BB2 | B0 - A0 | `peep_atc` | 44.38 | 15.62 | +28.75 | [21.25, 36.88] | 160 | True |
| BB2 | B0 - A0 | `peep_leak` | 32.50 | 80.00 | -47.50 | [-55.62, -39.38] | 160 | True |
| BB2 | B0 - A0 | `peep_qual` | 67.50 | 86.25 | -18.75 | [-27.50, -10.62] | 160 | True |
| BB2 | B0 - A0 | `pz_any_leak` | 46.67 | 72.67 | -26.00 | [-32.00, -20.00] | 300 | True |
| BB2 | B0 - A0 | `pz_drop` | 79.17 | 49.19 | +29.98 | [23.59, 36.17] | 196 | True |
| BB2 | B0 - A0 | `pz_keep` | 84.04 | 74.02 | +10.03 | [5.34, 14.48] | 300 | True |
| BB2 | B0 - A0 | `ql_joint_sel` | 73.31 | 40.54 | +32.77 | [25.16, 40.42] | 99 | True |
| BB2 | B0 - A0 | `ql_suppress` | 73.21 | 89.29 | -16.07 | [-23.53, -8.33] | 82 | True |
| BB2 | B0 - A0 | `ql_surface` | 84.89 | 14.29 | +70.60 | [63.37, 77.17] | 92 | True |
| BB2 | B0 - A0 | `rb_f1_doc` | 41.00 | 50.93 | -9.93 | [-12.61, -7.35] | 464 | True |
| BB2 | B0 - A0 | `rb_sec_doc` | 54.62 | 57.79 | -3.17 | [-6.24, 0.05] | 514 | False |
| BB2 | B0 - A0 | `rb_util_doc` | 62.78 | 67.86 | -5.08 | [-8.63, -1.81] | 464 | True |

![Figure 3: Matched paired bootstrap deltas](week24_data/figures/fig3_jepa_ablation_deltas.png)
*Figure 3. Paired cluster bootstrap deltas (percentage points) and 95% intervals (2,000 replicates) for matched JEPA and privacy-supervision ablations on BB2 (seed=42).*

## Table T6 — Supplementary Policy Response Breakdown and E5 Observable Output Error Counts

### T6a — QuasiLeak Supplementary Breakdown & PEEP SHARE False-Mask (BB2, seed=42)

| System | QL All-Cues Suppress (%) | QL Balanced Flip (%) | QL NH Response Delta (pp) | QL NP Response Delta (pp) | PZ Smoothed Any-Leak (%) | PEEP SHARE False-Mask (%) |
|---|---|---|---|---|---|---|
| BB2_A0-group_s42 | 52.74 | 47.68 | 12.44 | 7.51 | — | — |
| BB2_A0_s42 | 75.62 | 49.89 | 6.47 | 10.80 | 75.33 | 4.93 |
| BB2_A1-shuffle_s42 | 56.22 | 49.92 | 25.37 | 10.80 | 74.33 | 6.73 |
| BB2_A1_s42 | 47.26 | 50.43 | 24.38 | 8.92 | 84.00 | 6.73 |
| BB2_A2_s42 | 63.68 | 51.16 | 2.49 | 23.47 | — | — |
| BB2_B0_s42 | 44.28 | 76.98 | 58.21 | 65.73 | 56.00 | 6.73 |
| BB2_B1_s42 | 45.27 | 78.36 | 59.20 | 69.95 | 53.67 | 4.93 |
| BB2_B2-noJEPA-pref_s42 | 47.26 | 77.90 | 63.68 | 69.95 | — | 5.83 |
| BB2_B2-noJEPA_s42 | 42.29 | 76.36 | 59.20 | 67.14 | 51.00 | 6.28 |
| BB2_B2-shuffle_s42 | 42.29 | 76.74 | 60.20 | 68.54 | 53.33 | 6.28 |
| BB2_B2_s42 | 43.78 | 76.44 | 61.19 | 69.01 | 55.33 | 6.73 |
| BB2_B3_s42 | 48.26 | 79.75 | 66.67 | 72.30 | — | 8.07 |
| BB2_N0_s42 | 23.88 | 58.34 | 19.40 | 17.84 | 35.67 | 28.70 |

![Figure 2: QuasiLeak paired policy response](week24_data/figures/fig2_paired_policy_response.png)
*Figure 2. QuasiLeak Suppress Newly-Hidden, Surface Newly-Permitted, and Joint Flip Selectivity percentages on n=500 frozen test pairs (BB2, seed=42).*

### T6b — E5 Observable Output Error Decomposition (Full Cohorts, BB2 seed=42)

| System | Benchmark | n_docs | E_UNDER (%) | E_OVER (%) | E_DISOBEY (%) | E_IMPLICIT (%) | E_HALLUCINATION (%) | E_REWRITE_FORMAT (%) |
|---|---|---|---|---|---|---|---|---|
| BB2_A0-group_s42 | quasileak | 500 | 31 (6.20) | 207 (41.40) | 176 (35.20) | 31 (6.20) | 13 (2.60) | 0 (0.00) |
| BB2_A0_s42 | quasileak | 500 | 25 (5.00) | 205 (41.00) | 176 (35.20) | 25 (5.00) | 12 (2.40) | 0 (0.00) |
| BB2_A0_s42 | privasis | 300 | 218 (72.67) | 102 (34.00) | 103 (34.33) | 0 (0.00) | 137 (45.67) | 0 (0.00) |
| BB2_A0_s42 | redacbench | 514 | 444 (86.38) | 360 (70.04) | 444 (86.38) | 444 (86.38) | 282 (54.86) | 3 (0.58) |
| BB2_A0_s42 | peep | 160 | 128 (80.00) | 11 (6.88) | 133 (83.12) | 0 (0.00) | 2 (1.25) | 0 (0.00) |
| BB2_A1-shuffle_s42 | quasileak | 500 | 53 (10.60) | 172 (34.40) | 170 (34.00) | 53 (10.60) | 17 (3.40) | 0 (0.00) |
| BB2_A1-shuffle_s42 | privasis | 300 | 210 (70.00) | 82 (27.33) | 105 (35.00) | 0 (0.00) | 134 (44.67) | 0 (0.00) |
| BB2_A1-shuffle_s42 | redacbench | 514 | 451 (87.74) | 353 (68.68) | 451 (87.74) | 451 (87.74) | 253 (49.22) | 3 (0.58) |
| BB2_A1-shuffle_s42 | peep | 160 | 104 (65.00) | 14 (8.75) | 108 (67.50) | 0 (0.00) | 2 (1.25) | 0 (0.00) |
| BB2_A1_s42 | quasileak | 500 | 49 (9.80) | 179 (35.80) | 173 (34.60) | 49 (9.80) | 19 (3.80) | 0 (0.00) |
| BB2_A1_s42 | privasis | 300 | 249 (83.00) | 57 (19.00) | 81 (27.00) | 0 (0.00) | 83 (27.67) | 0 (0.00) |
| BB2_A1_s42 | redacbench | 514 | 446 (86.77) | 356 (69.26) | 446 (86.77) | 446 (86.77) | 255 (49.61) | 3 (0.58) |
| BB2_A1_s42 | peep | 160 | 106 (66.25) | 14 (8.75) | 110 (68.75) | 0 (0.00) | 2 (1.25) | 0 (0.00) |
| BB2_A2_s42 | quasileak | 500 | 43 (8.60) | 189 (37.80) | 162 (32.40) | 43 (8.60) | 12 (2.40) | 0 (0.00) |
| BB2_B0_s42 | quasileak | 500 | 79 (15.80) | 35 (7.00) | 79 (15.80) | 79 (15.80) | 0 (0.00) | 0 (0.00) |
| BB2_B0_s42 | privasis | 300 | 140 (46.67) | 66 (22.00) | 119 (39.67) | 0 (0.00) | 68 (22.67) | 47 (15.67) |
| BB2_B0_s42 | redacbench | 514 | 421 (81.91) | 349 (67.90) | 421 (81.91) | 421 (81.91) | 37 (7.20) | 42 (8.17) |
| BB2_B0_s42 | peep | 160 | 52 (32.50) | 12 (7.50) | 58 (36.25) | 0 (0.00) | 0 (0.00) | 0 (0.00) |
| BB2_B1_s42 | quasileak | 500 | 76 (15.20) | 37 (7.40) | 71 (14.20) | 76 (15.20) | 0 (0.00) | 0 (0.00) |
| BB2_B1_s42 | privasis | 300 | 132 (44.00) | 68 (22.67) | 102 (34.00) | 0 (0.00) | 70 (23.33) | 48 (16.00) |
| BB2_B1_s42 | redacbench | 514 | 425 (82.68) | 343 (66.73) | 425 (82.68) | 425 (82.68) | 41 (7.98) | 38 (7.39) |
| BB2_B1_s42 | peep | 160 | 51 (31.88) | 9 (5.62) | 56 (35.00) | 0 (0.00) | 0 (0.00) | 0 (0.00) |
| BB2_B2-noJEPA-pref_s42 | quasileak | 500 | 53 (10.60) | 41 (8.20) | 64 (12.80) | 53 (10.60) | 0 (0.00) | 0 (0.00) |
| BB2_B2-noJEPA-pref_s42 | peep | 160 | 48 (30.00) | 12 (7.50) | 56 (35.00) | 0 (0.00) | 0 (0.00) | 0 (0.00) |
| BB2_B2-noJEPA_s42 | quasileak | 500 | 77 (15.40) | 36 (7.20) | 75 (15.00) | 77 (15.40) | 0 (0.00) | 0 (0.00) |
| BB2_B2-noJEPA_s42 | privasis | 300 | 134 (44.67) | 67 (22.33) | 105 (35.00) | 0 (0.00) | 71 (23.67) | 48 (16.00) |
| BB2_B2-noJEPA_s42 | redacbench | 514 | 433 (84.24) | 348 (67.70) | 433 (84.24) | 433 (84.24) | 39 (7.59) | 42 (8.17) |
| BB2_B2-noJEPA_s42 | peep | 160 | 51 (31.88) | 13 (8.12) | 59 (36.88) | 0 (0.00) | 1 (0.62) | 0 (0.00) |
| BB2_B2-shuffle_s42 | quasileak | 500 | 75 (15.00) | 33 (6.60) | 71 (14.20) | 75 (15.00) | 0 (0.00) | 0 (0.00) |
| BB2_B2-shuffle_s42 | privasis | 300 | 135 (45.00) | 70 (23.33) | 113 (37.67) | 0 (0.00) | 69 (23.00) | 48 (16.00) |
| BB2_B2-shuffle_s42 | redacbench | 514 | 429 (83.46) | 346 (67.32) | 429 (83.46) | 429 (83.46) | 34 (6.61) | 48 (9.34) |
| BB2_B2-shuffle_s42 | peep | 160 | 52 (32.50) | 12 (7.50) | 58 (36.25) | 0 (0.00) | 0 (0.00) | 0 (0.00) |
| BB2_B2_s42 | quasileak | 500 | 71 (14.20) | 32 (6.40) | 69 (13.80) | 71 (14.20) | 0 (0.00) | 0 (0.00) |
| BB2_B2_s42 | privasis | 300 | 139 (46.33) | 66 (22.00) | 109 (36.33) | 0 (0.00) | 68 (22.67) | 45 (15.00) |
| BB2_B2_s42 | redacbench | 514 | 425 (82.68) | 349 (67.90) | 425 (82.68) | 425 (82.68) | 39 (7.59) | 47 (9.14) |
| BB2_B2_s42 | peep | 160 | 52 (32.50) | 13 (8.12) | 60 (37.50) | 0 (0.00) | 0 (0.00) | 0 (0.00) |
| BB2_B3_s42 | quasileak | 500 | 48 (9.60) | 45 (9.00) | 61 (12.20) | 48 (9.60) | 0 (0.00) | 0 (0.00) |
| BB2_B3_s42 | peep | 160 | 48 (30.00) | 15 (9.38) | 57 (35.62) | 0 (0.00) | 0 (0.00) | 0 (0.00) |
| BB2_N0_s42 | quasileak | 500 | 104 (20.80) | 123 (24.60) | 149 (29.80) | 104 (20.80) | 69 (13.80) | 1 (0.20) |
| BB2_N0_s42 | privasis | 300 | 92 (30.67) | 73 (24.33) | 91 (30.33) | 0 (0.00) | 48 (16.00) | 3 (1.00) |
| BB2_N0_s42 | redacbench | 514 | 351 (68.29) | 406 (78.99) | 351 (68.29) | 351 (68.29) | 52 (10.12) | 4 (0.78) |
| BB2_N0_s42 | peep | 160 | 54 (33.75) | 41 (25.62) | 77 (48.12) | 0 (0.00) | 38 (23.75) | 16 (10.00) |

![Figure 4: E5 observable error counts](week24_data/figures/fig4_error_audit_counts.png)
*Figure 4. Percentage of documents exhibiting each observable error event across all four evaluation cohorts (BB2, seed=42).*

## Table T7 — Secondary Latent Diagnostics and Live Batch-1 Inference Efficiency

### T7a — Validation Latent Prediction Diagnostics and Trivial Target Controls (seed=42)

| Backbone | Branch | Benchmark | Arm | Val JEPA SmoothL1 | Mean-Target Ctrl L1 | Shuffled Ctrl L1 | Identity Ctrl L1 | Val Cosine | Pred Var / Tgt Var | Pred EffRank / Tgt EffRank | Gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BB2 | external | peep | A0 | 0.6226 | 0.4017 | 0.6763 | 0.0580 | 0.0001 | 0.194 / 0.937 | 56.2 / 246.2 | — |
| BB2 | external | peep | A1 | 0.4748 | 0.4017 | 0.6763 | 0.0580 | 0.0044 | 0.098 / 0.937 | 61.8 / 246.2 | — |
| BB2 | external | peep | A1-shuffle | 0.4814 | 0.4017 | 0.6763 | 0.0580 | -0.0022 | 0.098 / 0.937 | 61.2 / 246.2 | — |
| BB2 | external | privasis | A0 | 0.6142 | 0.3982 | 0.6672 | 0.0717 | -0.0046 | 0.254 / 0.875 | 50.8 / 242.5 | — |
| BB2 | external | privasis | A1 | 0.5051 | 0.3982 | 0.6672 | 0.0717 | -0.0021 | 0.254 / 0.875 | 20.5 / 242.5 | — |
| BB2 | external | privasis | A1-shuffle | 0.5221 | 0.3982 | 0.6672 | 0.0717 | -0.0058 | 0.218 / 0.875 | 14.5 / 242.5 | — |
| BB2 | external | quasileak | A0 | 0.6405 | 0.4104 | 0.6954 | 0.0341 | 0.0008 | 0.180 / 0.970 | 57.0 / 247.0 | — |
| BB2 | external | quasileak | A0-group | 0.6608 | 0.4104 | 0.6954 | 0.0341 | 0.0015 | 0.153 / 0.970 | 52.3 / 247.0 | — |
| BB2 | external | quasileak | A1 | 0.4250 | 0.4104 | 0.6954 | 0.0341 | 0.0330 | 0.030 / 0.970 | 77.2 / 247.0 | — |
| BB2 | external | quasileak | A1-shuffle | 0.4310 | 0.4104 | 0.6954 | 0.0341 | 0.0022 | 0.030 / 0.970 | 73.6 / 247.0 | — |
| BB2 | external | quasileak | A2 | 0.4199 | 0.4104 | 0.6954 | 0.0341 | 0.0408 | 0.029 / 0.970 | 75.4 / 247.0 | — |
| BB2 | external | redacbench | A0 | 0.6868 | 0.3940 | 0.6873 | 0.3832 | -0.0010 | 0.191 / 0.949 | 61.7 / 241.8 | — |
| BB2 | external | redacbench | A1 | 0.4045 | 0.3940 | 0.6873 | 0.3832 | 0.0437 | 0.023 / 0.949 | 52.9 / 241.8 | — |
| BB2 | external | redacbench | A1-shuffle | 0.4073 | 0.3940 | 0.6873 | 0.3832 | -0.0063 | 0.021 / 0.949 | 28.7 / 241.8 | — |
| BB2 | internal | privasis | B1 | 0.3355 | 0.3377 | 0.5746 | — | 0.0874 | 0.004 / 0.766 | 51.8 / 226.1 | — |
| BB2 | internal | privasis | B2 | 0.3355 | 0.3377 | 0.5746 | — | 0.0876 | 0.004 / 0.766 | 53.0 / 226.1 | 0.0160 |
| BB2 | internal | privasis | B2-noJEPA | 1.1777 | 0.3377 | 0.5746 | — | 0.0018 | 0.002 / 0.766 | 47.2 / 226.1 | 0.0200 |
| BB2 | internal | privasis | B2-shuffle | 0.3369 | 0.3377 | 0.5746 | — | 0.0522 | 0.003 / 0.766 | 43.5 / 226.1 | 0.0152 |
| BB2 | internal | quasileak | B0 | — | — | — | — | — | — / — | — / — | — |
| BB2 | internal | quasileak | B1 | 0.3891 | 0.4078 | 0.6755 | — | 0.2277 | 0.051 / 0.955 | 36.3 / 243.2 | — |
| BB2 | internal | quasileak | B2 | 0.3917 | 0.4078 | 0.6755 | — | 0.2110 | 0.042 / 0.955 | 38.3 / 243.2 | 0.0141 |
| BB2 | internal | quasileak | B2-noJEPA | 0.8929 | 0.4078 | 0.6755 | — | -0.0000 | 0.002 / 0.955 | 41.5 / 243.2 | 0.0150 |
| BB2 | internal | quasileak | B2-shuffle | 0.4047 | 0.4078 | 0.6755 | — | 0.0841 | 0.009 / 0.955 | 23.3 / 243.2 | 0.0137 |

### T7b — Live Batch-1 End-to-End Inference Efficiency (1x NVIDIA L40 48 GB, bfloat16)

| Backbone | Arm | Cohort | n_warm | Cold (s) | Warm Median (s) | Warm p95 (s) | Mean Prefill (s) | Mean Decode/Head (s) | Mean Forwards | Mean Prefill Toks | Mean Gen Toks | Peak VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BB2 | A1_external | ALL | 45 | 1.429 | 0.055 | 0.095 | 0.048 | 0.004 | 1.0 | 625.9 | 0.0 | 15.31 |
| BB2 | N0 | ALL | 45 | 28.325 | 10.661 | 29.040 | 0.114 | 13.607 | 446.9 | 718.5 | 445.9 | 16.11 |
| BB2 | B0 | ALL | 45 | 39.306 | 21.320 | 56.287 | 0.126 | 25.562 | 465.8 | 734.5 | 464.8 | 16.19 |
| BB2 | B1 | ALL | 45 | 36.728 | 19.458 | 54.192 | 0.128 | 24.599 | 464.8 | 734.5 | 463.8 | 31.23 |
| BB2 | B2 | ALL | 45 | 36.450 | 19.275 | 52.699 | 0.126 | 23.835 | 464.4 | 734.5 | 463.4 | 31.26 |

**Training-Only Target Caching Cost (BB2):** elapsed=`925.65s`, peak VRAM=`15.89 GiB`. (Judge compute for `gpt-oss-120b` TP=2 and `Gemma-4-31B-FP8` TP=1 is reported separately in `logs/e4_judge_*.json`.)

## Table T8 — Run Statuses, Reproduction Verification, Artifact Hashes, and GPU Release Record

### T8a — Historical W17/W23 Reproduction Audit

| Source | Arm | Metric | Observed | Expected | Abs Diff | Status |
|---|---|---|---|---|---|---|
| w15_eval | smoke | `native_invariants` | 1.0000 | 1.0000 | 0.0000 | `COMPLETED` |
| W17 | B1 | `quasileak_joint_sel` | 47.3000 | 47.3000 | 0.0000 | `COMPLETED` |
| W17 | B1 | `privasis_any_leak` | 25.0000 | 25.0000 | 0.0000 | `COMPLETED` |
| W17 | B3 | `quasileak_joint_sel` | 69.9300 | 69.9300 | 0.0000 | `COMPLETED` |
| W17 | B3 | `redacbench_f1` | 62.1800 | 62.1800 | 0.0000 | `COMPLETED` |
| W17 | B3 | `peep_atc` | 30.6300 | 30.6300 | 0.0000 | `COMPLETED` |
| W17 | M0 | `privasis_drop` | 94.7500 | 94.7500 | 0.0000 | `COMPLETED` |
| W17 | M2_B2 | `redacbench_f1` | 61.9900 | 61.9900 | 0.0000 | `COMPLETED` |
| W17 | C3 | `peep_atc` | 0.0000 | 0.0000 | 0.0000 | `COMPLETED` |
| W23 | B2_A0_AUTO | `quasileak_joint_sel` | 72.9700 | 72.9700 | 0.0000 | `COMPLETED` |
| W23 | B2_F_best_AUTO | `quasileak_joint_sel` | 81.4200 | 81.4200 | 0.0000 | `COMPLETED` |
| W23 | B2_F_best_AUTO | `privasis_any_leak_base` | 73.0000 | 73.0000 | 0.0000 | `COMPLETED` |
| W23 | B2_F_best_AUTO | `redacbench_harmonic_f1` | 63.5200 | 63.5200 | 0.0000 | `COMPLETED` |
| W23 | B1_A0_AUTO | `quasileak_joint_sel` | 73.9900 | 73.9900 | 0.0000 | `COMPLETED` |

### T8b — Week 24 Arm Completion Registry

| Backbone | Arm | Priority | Status | Seeds Completed | Benchmark Coverage (PZ/QL/RB/PEEP) | Notes |
|---|---|---|---|---|---|---|
| BB2 | N0 | P0 | `COMPLETED` | 42 | 300/500/514/160 | Full 4-benchmark cohort |
| BB2 | A0 | P0 | `COMPLETED` | 15,42,67 | 300/500/514/160 | Full 4-benchmark cohort |
| BB2 | A1 | P0 | `COMPLETED` | 15,42,67 | 300/500/514/160 | Full 4-benchmark cohort |
| BB2 | A1-shuffle | P1 | `COMPLETED` | 15,42,67 | 300/500/514/160 | Full 4-benchmark cohort |
| BB2 | A0-group | P1 | `COMPLETED` | 15,42,67 | 0/500/0/0 | QuasiLeak-only verified conjunctive cue groups |
| BB2 | A2 | P1 | `COMPLETED` | 15,42,67 | 0/500/0/0 | QuasiLeak-only verified conjunctive cue groups |
| BB2 | B0 | P0 | `COMPLETED` | 42 | 300/500/514/160 | Full 4-benchmark cohort |
| BB2 | B1 | P0 | `COMPLETED` | 42 | 300/500/514/160 | Full 4-benchmark cohort |
| BB2 | B2-noJEPA | P0 | `COMPLETED` | 42 | 300/500/514/160 | Full 4-benchmark cohort |
| BB2 | B2 | P0 | `COMPLETED` | 42 | 300/500/514/160 | Full 4-benchmark cohort |
| BB2 | B2-shuffle | P1 | `COMPLETED` | 42 | 300/500/514/160 | Full 4-benchmark cohort |
| BB2 | B2-noJEPA-pref | P2 | `COMPLETED` | 42 | 0/500/0/160 | QuasiLeak + PEEP verified training preference pairs |
| BB2 | B3 | P2 | `COMPLETED` | 42 | 0/500/0/160 | QuasiLeak + PEEP verified training preference pairs |
| BB1 | Core matched arms | P2 | `NOT_RUN_BUDGET` | — | 0/0/0/0 | Secondary backbone replication deferred after BB2 completion |

### T8c — Key Artifact SHA-256 Hashes and GPU Release Record

| Artifact | Path | SHA-256 (prefix 16) |
|---|---|---|
| w24_protocol.yaml | `configs/w24_protocol.yaml` | `9b94b6627836d2e1` |
| main_output.csv | `reports/week24_data/metrics/main_output.csv` | `1e0da0d64a94bc37` |
| paired_contrasts.csv | `reports/week24_data/metrics/paired_contrasts.csv` | `07428f8796412617` |
| error_audit.csv | `reports/week24_data/metrics/error_audit.csv` | `1a283f77943622d4` |
| references.jsonl | `reports/week24_data/manifests/references.jsonl` | `503436272c4dd79c` |
| splits.jsonl | `reports/week24_data/manifests/splits.jsonl` | `561284505296a82b` |

**Hardware & P2P Handling:** `ubuntu-sv17` (`--context ai-infer-factory`, pod `quangch1`, 2x NVIDIA L40 48 GB). Training and inference executed as independent 1-GPU workers (`CUDA_VISIBLE_DEVICES=0/1`); `gpt-oss-120b` TP=2 judging executed with `NCCL_P2P_DISABLE=1` and `disable_custom_all_reduce=True`; `Gemma-4-31B-FP8` executed at `tp=1`.

**GPU Release Status:** Pod `quangch1` on `ubuntu-sv17` (`--context ai-infer-factory`) deleted cleanly at `2026-12-16T08:54:46Z` (trigger: `PIPELINE_DONE:OK 2026-12-16T08:53:34Z`); verification `kubectl --context ai-infer-factory get pods -A -l owner=quangch1`: `No resources found `.

