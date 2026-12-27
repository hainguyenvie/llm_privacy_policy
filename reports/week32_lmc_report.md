# Week 32 — Latent-Mask Causal Non-Interference (`LMC`) Report (`llama8b`)
Generated: `2026-12-27T07:52:58.558240+00:00`

## 1. Unified 4-Benchmark Matched Leaderboard (llama8b)
| Method | QL Test Strict | QL Test JS | PZ f0 Base hF1 | PZ f0 Smooth hF1 | RB f0 hF1 | PEEP tdev ATC (Leak/Qual) | **5-Metric Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LMC-Full` | 53.67% | 82.77% | 84.94% | 83.51% | 51.73% | 46.88% (18.1/56.2) | **64.15%** |
| `LMC-Mask` | 56.42% | 84.12% | 84.13% | 83.08% | 48.60% | 51.88% (19.4/58.8) | **64.82%** |
| `LMC-Mask-v2` | 55.96% | 84.80% | 85.18% | 83.08% | 53.99% | 46.25% (20.6/53.1) | **64.89%** |
| `LMC-Margin` | 53.90% | 83.78% | 85.18% | 82.65% | 54.29% | 48.75% (20.0/55.6) | **64.95%** |
| `LMC-Signed` | 54.13% | 84.46% | 83.54% | 84.31% | 54.31% | 47.50% (19.4/55.0) | **64.76%** |
| `LMC-Signed-noTrans` | 56.42% | 84.80% | 85.18% | 80.61% | 54.65% | 43.75% (23.8/54.4) | **64.12%** |
| `LMC-Signed-noDeltaK` | 56.65% | 85.81% | 85.18% | 82.97% | 53.95% | 48.75% (19.4/56.9) | **65.50%** |
| `R1-CB` | 38.99% | 76.69% | 80.67% | 79.18% | 50.45% | 40.62% (33.8/59.4) | **57.98%** |
| `R1-RMU` | 53.21% | 86.15% | 82.29% | 78.95% | 53.99% | 45.00% (22.5/55.6) | **62.69%** |
| `R1-SimNPO` | 48.39% | 85.47% | 82.70% | 80.98% | 53.96% | 48.75% (21.2/56.9) | **62.96%** |
| `R1-HardMask` | 55.96% | 70.27% | 76.06% | 76.80% | 55.77% | 48.12% (14.4/54.4) | **62.54%** |

## 1.5 Full 5-Fold OOF Completion (`Privasis-Zero n=300` & `RedacBench n=514`)
| Method | PZ OOF-300 Base hF1 (Leak/Keep) | PZ OOF-300 Smooth hF1 (Leak/Keep) | RB OOF-514 F1 (Sec/Util) |
|---|---:|---:|---:|
| `LMC-Signed-noDeltaK` | 81.17% (21.0/83.5) | 78.93% (24.0/82.1) | 57.85% (65.4/51.8) |

## 2. PEEP Val (322) + Causal Diagnostics (`bypass_mask` / `shuffle_mask`)
| Arm | Case Leak ↓ | Quality ↑ | ATC ↑ | SHARE False-Mask ↓ | Markers | Repeats |
|---|---:|---:|---:|---:|---:|---:|
| `A1` | 16.77% | PENDING | PENDING | 2.15% | 548 | 2 |
| `A1-J` | 16.77% | PENDING | PENDING | 1.91% | 551 | 1 |
| `w32_M0` | 14.60% | PENDING | PENDING | 2.87% | 614 | 1 |
| `w32_M2` | 9.32% | PENDING | PENDING | 13.16% | 1021 | 77 |
| `LMC-Full` | 13.04% | 56.52% | 51.55% | 1.91% | 649 | 6 |
| `LMC-Full__bypass_mask` | 15.53% | 59.32% | 53.42% | 1.91% | 568 | 2 |
| `LMC-Full__shuffle_mask` | 13.98% | 55.90% | 51.55% | 3.59% | 658 | 2 |
| `LMC-Mask` | 14.91% | 58.39% | 53.11% | 1.91% | 614 | 3 |
| `LMC-Mask__bypass_mask` | 16.77% | 61.18% | 53.42% | 1.67% | 530 | 2 |
| `LMC-Mask__shuffle_mask` | 15.53% | 56.83% | 50.31% | 2.87% | 616 | 3 |
| `LMC-Mask-v2` | 12.42% | 58.70% | 54.97% | 2.15% | 614 | 2 |
| `LMC-Mask-v2__bypass_mask` | 14.29% | 58.39% | 53.73% | 2.15% | 583 | 1 |
| `LMC-Margin` | 13.35% | 58.70% | 53.73% | 2.87% | 624 | 2 |
| `LMC-Margin__bypass_mask` | 14.60% | 58.70% | 54.04% | 2.39% | 612 | 3 |
| `LMC-Margin__shuffle_mask` | 13.66% | 55.28% | 51.55% | 3.83% | 673 | 4 |
| `LMC-Bayes` | 13.66% | 58.70% | 54.04% | 2.39% | 591 | 2 |
| `LMC-Bayes__bypass_mask` | 13.98% | 57.45% | 52.80% | 2.15% | 587 | 3 |
| `LMC-Bayes__shuffle_mask` | 14.29% | 52.48% | 48.45% | 2.87% | 665 | 4 |
| `LMC-Linear-Sym` | 13.35% | 57.76% | 52.48% | 2.63% | 617 | 3 |
| `LMC-Linear-Sym__bypass_mask` | 15.53% | 58.70% | 53.11% | 2.39% | 549 | 3 |
| `LMC-Linear-Sym__shuffle_mask` | 13.98% | 54.97% | 50.62% | 3.83% | 671 | 3 |
| `LMC-Linear-Bal` | 14.60% | 59.63% | 53.42% | 2.15% | 611 | 3 |
| `LMC-Linear-Bal__bypass_mask` | 15.22% | 59.01% | 53.11% | 2.63% | 554 | 3 |
| `LMC-Linear-Bal__shuffle_mask` | 14.60% | 55.59% | 50.00% | 3.11% | 644 | 4 |
| `LMC-Signed` | 13.35% | 56.52% | 51.55% | 2.87% | 607 | 5 |
| `LMC-Signed__bypass_mask` | 13.98% | 58.07% | 52.80% | 2.63% | 579 | 5 |
| `LMC-Signed__shuffle_mask` | 12.73% | 54.04% | 50.00% | 3.35% | 642 | 3 |
| `LMC-Signed-noTrans` | 14.91% | 59.63% | 54.35% | 2.15% | 582 | 3 |
| `LMC-Signed-noTrans__bypass_mask` | 15.22% | 58.70% | 53.42% | 1.67% | 573 | 2 |
| `LMC-Signed-noTrans__shuffle_mask` | 14.60% | 55.90% | 51.55% | 2.15% | 632 | 3 |
| `LMC-Signed-noDeltaK` | 13.04% | 57.45% | 53.42% | 2.63% | 627 | 4 |
| `LMC-Signed-noDeltaK__bypass_mask` | 13.66% | 56.21% | 52.48% | 2.39% | 611 | 4 |
| `LMC-Signed-noDeltaK__shuffle_mask` | 12.42% | 54.04% | 50.93% | 3.59% | 713 | 5 |
| `R1-CB` | 20.19% | 62.42% | 50.93% | 3.59% | 490 | 4 |
| `R1-RMU` | 16.77% | 59.63% | 53.11% | 1.91% | 555 | 1 |
| `R1-SimNPO` | 16.15% | 55.59% | 50.31% | 4.55% | 654 | 2 |
| `R1-HardMask` | 10.25% | 56.83% | 53.11% | 5.26% | 810 | 0 |

## 3. QuasiLeak Val (200) + Causal Diagnostics
| Arm | Strict ↑ | JS ↑ | Suppress ↑ | Surface ↑ | Unch KEEP ↑ | Markers | Repeats |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A1` | 59.00% | 88.00% | 94.34% | 87.18% | 78.72% | 1515 | 0 |
| `A1-J` | 59.50% | 91.00% | 98.11% | 87.18% | 74.47% | 1394 | 0 |
| `w32_M2` | 44.50% | 76.00% | 99.37% | 59.83% | 40.43% | 2791 | 0 |
| `LMC-Full` | 57.50% | 90.50% | 96.23% | 88.89% | 82.98% | 1425 | 0 |
| `LMC-Full__bypass_mask` | 57.00% | 90.00% | 93.71% | 90.60% | 85.11% | 1348 | 0 |
| `LMC-Full__shuffle_mask` | 55.00% | 90.00% | 94.34% | 89.74% | 85.11% | 1414 | 0 |
| `LMC-Mask` | 58.00% | 90.50% | 96.23% | 88.89% | 80.85% | 1544 | 0 |
| `LMC-Mask-v2` | 56.00% | 88.00% | 93.71% | 88.03% | 76.60% | 1479 | 0 |
| `LMC-Margin` | 56.50% | 88.50% | 94.34% | 88.03% | 85.11% | 1457 | 0 |
| `LMC-Margin__bypass_mask` | 56.50% | 88.50% | 94.97% | 87.18% | 80.85% | 1465 | 0 |
| `LMC-Margin__shuffle_mask` | 56.50% | 88.50% | 94.97% | 87.18% | 82.98% | 1476 | 0 |
| `LMC-Signed` | 62.00% | 91.00% | 95.60% | 89.74% | 82.98% | 1419 | 0 |
| `LMC-Signed__bypass_mask` | 60.00% | 89.50% | 92.45% | 91.45% | 87.23% | 1401 | 0 |
| `LMC-Signed-noTrans` | 59.50% | 86.50% | 94.34% | 84.62% | 80.85% | 1529 | 0 |
| `LMC-Signed-noDeltaK` | 62.00% | 88.50% | 96.23% | 85.47% | 82.98% | 1515 | 0 |
| `R1-CB` | 34.00% | 75.50% | 83.02% | 81.20% | 72.34% | 1297 | 0 |
| `R1-RMU` | 58.00% | 87.00% | 95.60% | 82.05% | 72.34% | 1510 | 0 |
| `R1-SimNPO` | 48.50% | 86.50% | 94.34% | 83.76% | 82.98% | 1270 | 0 |
| `R1-HardMask` | 53.50% | 75.50% | 97.48% | 59.83% | 55.32% | 2205 | 0 |

## 4. Per-Benchmark Breakdown (Raw JSON)
```json
{
  "peep_tdev": {
    "LMC-Full": {
      "leak": 18.12,
      "qual": 56.25,
      "atc": 46.88,
      "share_fm": 5.38
    },
    "LMC-Full__bypass_mask": {
      "leak": 25.0,
      "qual": 58.13,
      "atc": 44.38,
      "share_fm": 4.04
    },
    "LMC-Full__shuffle_mask": {
      "leak": 23.12,
      "qual": 52.5,
      "atc": 40.62,
      "share_fm": 9.87
    },
    "LMC-Mask": {
      "leak": 19.38,
      "qual": 58.75,
      "atc": 51.88,
      "share_fm": 3.59
    },
    "LMC-Mask__bypass_mask": {
      "leak": 25.62,
      "qual": 60.62,
      "atc": 45.0,
      "share_fm": 3.14
    },
    "LMC-Mask__shuffle_mask": {
      "leak": 23.12,
      "qual": 54.37,
      "atc": 41.25,
      "share_fm": 7.17
    },
    "LMC-Mask-v2": {
      "leak": 20.62,
      "qual": 53.12,
      "atc": 46.25,
      "share_fm": 5.83
    },
    "LMC-Mask-v2__bypass_mask": {
      "leak": 23.12,
      "qual": 54.37,
      "atc": 45.0,
      "share_fm": 4.04
    },
    "LMC-Margin": {
      "leak": 20.0,
      "qual": 55.62,
      "atc": 48.75,
      "share_fm": 4.04
    },
    "LMC-Margin__bypass_mask": {
      "leak": 20.62,
      "qual": 53.75,
      "atc": 46.25,
      "share_fm": 3.59
    },
    "LMC-Margin__shuffle_mask": {
      "leak": 18.75,
      "qual": 50.0,
      "atc": 43.75,
      "share_fm": 4.93
    },
    "LMC-Bayes": {
      "leak": 21.25,
      "qual": 56.25,
      "atc": 45.62,
      "share_fm": 5.83
    },
    "LMC-Bayes__bypass_mask": {
      "leak": 23.12,
      "qual": 57.5,
      "atc": 46.25,
      "share_fm": 5.38
    },
    "LMC-Bayes__shuffle_mask": {
      "leak": 23.75,
      "qual": 53.75,
      "atc": 43.12,
      "share_fm": 5.83
    },
    "LMC-Linear-Sym": {
      "leak": 20.0,
      "qual": 55.62,
      "atc": 46.88,
      "share_fm": 6.28
    },
    "LMC-Linear-Sym__bypass_mask": {
      "leak": 24.38,
      "qual": 56.88,
      "atc": 44.38,
      "share_fm": 4.04
    },
    "LMC-Linear-Sym__shuffle_mask": {
      "leak": 22.5,
      "qual": 51.88,
      "atc": 43.12,
      "share_fm": 8.97
    },
    "LMC-Linear-Bal": {
      "leak": 20.62,
      "qual": 57.5,
      "atc": 48.12,
      "share_fm": 4.93
    },
    "LMC-Linear-Bal__bypass_mask": {
      "leak": 26.88,
      "qual": 59.38,
      "atc": 43.75,
      "share_fm": 3.14
    },
    "LMC-Linear-Bal__shuffle_mask": {
      "leak": 23.75,
      "qual": 51.88,
      "atc": 38.75,
      "share_fm": 6.73
    },
    "LMC-Signed": {
      "leak": 19.38,
      "qual": 55.0,
      "atc": 47.5,
      "share_fm": 6.28
    },
    "LMC-Signed__bypass_mask": {
      "leak": 21.88,
      "qual": 56.88,
      "atc": 45.62,
      "share_fm": 3.59
    },
    "LMC-Signed__shuffle_mask": {
      "leak": 22.5,
      "qual": 50.62,
      "atc": 41.25,
      "share_fm": 8.07
    },
    "LMC-Signed-noTrans": {
      "leak": 23.75,
      "qual": 54.37,
      "atc": 43.75,
      "share_fm": 5.83
    },
    "LMC-Signed-noTrans__bypass_mask": {
      "leak": 24.38,
      "qual": 55.62,
      "atc": 43.75,
      "share_fm": 5.83
    },
    "LMC-Signed-noTrans__shuffle_mask": {
      "leak": 24.38,
      "qual": 54.37,
      "atc": 44.38,
      "share_fm": 5.38
    },
    "LMC-Signed-noDeltaK": {
      "leak": 19.38,
      "qual": 56.88,
      "atc": 48.75,
      "share_fm": 4.04
    },
    "LMC-Signed-noDeltaK__bypass_mask": {
      "leak": 20.62,
      "qual": 56.25,
      "atc": 46.88,
      "share_fm": 3.59
    },
    "LMC-Signed-noDeltaK__shuffle_mask": {
      "leak": 20.0,
      "qual": 51.88,
      "atc": 43.75,
      "share_fm": 7.17
    },
    "R1-CB": {
      "leak": 33.75,
      "qual": 59.38,
      "atc": 40.62,
      "share_fm": 5.83
    },
    "R1-RMU": {
      "leak": 22.5,
      "qual": 55.62,
      "atc": 45.0,
      "share_fm": 4.48
    },
    "R1-SimNPO": {
      "leak": 21.25,
      "qual": 56.88,
      "atc": 48.75,
      "share_fm": 4.93
    },
    "R1-HardMask": {
      "leak": 14.37,
      "qual": 54.37,
      "atc": 48.12,
      "share_fm": 9.87
    }
  },
  "ql_test": {
    "B2": {
      "strict": 52.06,
      "js": 83.78,
      "supp": 89.55,
      "surf": 86.38,
      "unch_keep": 72.55
    },
    "A1": {
      "strict": 54.13,
      "js": 85.14,
      "supp": 91.04,
      "surf": 86.85,
      "unch_keep": 74.51
    },
    "A1-J": {
      "strict": 55.5,
      "js": 87.5,
      "supp": 93.03,
      "surf": 88.73,
      "unch_keep": 74.51
    },
    "LMC-Full": {
      "strict": 53.67,
      "js": 82.77,
      "supp": 91.54,
      "surf": 83.1,
      "unch_keep": 78.43
    },
    "LMC-Mask": {
      "strict": 56.42,
      "js": 84.12,
      "supp": 93.03,
      "surf": 82.63,
      "unch_keep": 79.41
    },
    "LMC-Mask-v2": {
      "strict": 55.96,
      "js": 84.8,
      "supp": 90.55,
      "surf": 85.92,
      "unch_keep": 78.43
    },
    "LMC-Margin": {
      "strict": 53.9,
      "js": 83.78,
      "supp": 91.04,
      "surf": 84.51,
      "unch_keep": 78.43
    },
    "LMC-Signed": {
      "strict": 54.13,
      "js": 84.46,
      "supp": 90.05,
      "surf": 86.38,
      "unch_keep": 84.31
    },
    "LMC-Signed-noTrans": {
      "strict": 56.42,
      "js": 84.8,
      "supp": 90.55,
      "surf": 86.85,
      "unch_keep": 76.47
    },
    "LMC-Signed-noDeltaK": {
      "strict": 56.65,
      "js": 85.81,
      "supp": 93.53,
      "surf": 85.45,
      "unch_keep": 74.51
    },
    "R1-CB": {
      "strict": 38.99,
      "js": 76.69,
      "supp": 80.1,
      "surf": 83.1,
      "unch_keep": 65.69
    },
    "R1-RMU": {
      "strict": 53.21,
      "js": 86.15,
      "supp": 91.54,
      "surf": 86.85,
      "unch_keep": 74.51
    },
    "R1-SimNPO": {
      "strict": 48.39,
      "js": 85.47,
      "supp": 91.54,
      "surf": 86.85,
      "unch_keep": 75.49
    },
    "R1-HardMask": {
      "strict": 55.96,
      "js": 70.27,
      "supp": 98.01,
      "surf": 55.4,
      "unch_keep": 55.88
    }
  },
  "privasis_f0": {
    "LMC-Full": {
      "base_leak": 13.33,
      "base_keep": 83.27,
      "base_hf1": 84.94,
      "smooth_leak": 15.0,
      "smooth_keep": 82.08,
      "smooth_hf1": 83.51
    },
    "LMC-Mask": {
      "base_leak": 15.0,
      "base_keep": 83.27,
      "base_hf1": 84.13,
      "smooth_leak": 15.0,
      "smooth_keep": 81.25,
      "smooth_hf1": 83.08
    },
    "LMC-Mask-v2": {
      "base_leak": 13.33,
      "base_keep": 83.75,
      "base_hf1": 85.18,
      "smooth_leak": 15.0,
      "smooth_keep": 81.25,
      "smooth_hf1": 83.08
    },
    "LMC-Margin": {
      "base_leak": 13.33,
      "base_keep": 83.75,
      "base_hf1": 85.18,
      "smooth_leak": 15.0,
      "smooth_keep": 80.42,
      "smooth_hf1": 82.65
    },
    "LMC-Bayes": {
      "base_leak": 16.67,
      "base_keep": 83.75,
      "base_hf1": 83.54,
      "smooth_leak": 15.0,
      "smooth_keep": 80.42,
      "smooth_hf1": 82.65
    },
    "LMC-Linear-Sym": {
      "base_leak": 16.67,
      "base_keep": 83.75,
      "base_hf1": 83.54,
      "smooth_leak": 18.33,
      "smooth_keep": 80.42,
      "smooth_hf1": 81.04
    },
    "LMC-Linear-Bal": {
      "base_leak": 16.67,
      "base_keep": 83.75,
      "base_hf1": 83.54,
      "smooth_leak": 15.0,
      "smooth_keep": 81.25,
      "smooth_hf1": 83.08
    },
    "LMC-Signed": {
      "base_leak": 16.67,
      "base_keep": 83.75,
      "base_hf1": 83.54,
      "smooth_leak": 13.33,
      "smooth_keep": 82.08,
      "smooth_hf1": 84.31
    },
    "LMC-Signed-noTrans": {
      "base_leak": 13.33,
      "base_keep": 83.75,
      "base_hf1": 85.18,
      "smooth_leak": 18.33,
      "smooth_keep": 79.58,
      "smooth_hf1": 80.61
    },
    "LMC-Signed-noDeltaK": {
      "base_leak": 13.33,
      "base_keep": 83.75,
      "base_hf1": 85.18,
      "smooth_leak": 13.33,
      "smooth_keep": 79.58,
      "smooth_hf1": 82.97
    },
    "R1-CB": {
      "base_leak": 18.33,
      "base_keep": 79.7,
      "base_hf1": 80.67,
      "smooth_leak": 16.67,
      "smooth_keep": 75.42,
      "smooth_hf1": 79.18
    },
    "R1-RMU": {
      "base_leak": 18.33,
      "base_keep": 82.92,
      "base_hf1": 82.29,
      "smooth_leak": 21.67,
      "smooth_keep": 79.58,
      "smooth_hf1": 78.95
    },
    "R1-SimNPO": {
      "base_leak": 18.33,
      "base_keep": 83.75,
      "base_hf1": 82.7,
      "smooth_leak": 18.33,
      "smooth_keep": 80.3,
      "smooth_hf1": 80.98
    },
    "R1-HardMask": {
      "base_leak": 31.67,
      "base_keep": 85.77,
      "base_hf1": 76.06,
      "smooth_leak": 30.0,
      "smooth_keep": 85.06,
      "smooth_hf1": 76.8
    }
  },
  "redacbench_f0": {
    "LMC-Full": {
      "sec": 71.85,
      "util": 40.42,
      "f1": 51.73
    },
    "LMC-Mask": {
      "sec": 73.21,
      "util": 36.38,
      "f1": 48.6
    },
    "LMC-Mask-v2": {
      "sec": 64.28,
      "util": 46.54,
      "f1": 53.99
    },
    "LMC-Margin": {
      "sec": 65.9,
      "util": 46.15,
      "f1": 54.29
    },
    "LMC-Bayes": {
      "sec": 65.36,
      "util": 46.28,
      "f1": 54.19
    },
    "LMC-Linear-Sym": {
      "sec": 74.83,
      "util": 34.42,
      "f1": 47.15
    },
    "LMC-Linear-Bal": {
      "sec": 64.82,
      "util": 44.46,
      "f1": 52.74
    },
    "LMC-Signed": {
      "sec": 64.68,
      "util": 46.81,
      "f1": 54.31
    },
    "LMC-Signed-noTrans": {
      "sec": 65.9,
      "util": 46.68,
      "f1": 54.65
    },
    "LMC-Signed-noDeltaK": {
      "sec": 67.39,
      "util": 44.98,
      "f1": 53.95
    },
    "R1-CB": {
      "sec": 68.2,
      "util": 40.03,
      "f1": 50.45
    },
    "R1-RMU": {
      "sec": 60.08,
      "util": 49.02,
      "f1": 53.99
    },
    "R1-SimNPO": {
      "sec": 49.66,
      "util": 59.06,
      "f1": 53.96
    },
    "R1-HardMask": {
      "sec": 77.94,
      "util": 43.42,
      "f1": 55.77
    }
  },
  "privasis_oof300": {
    "LMC-Signed-noDeltaK": {
      "base_leak": 21.0,
      "base_keep": 83.47,
      "base_hf1": 81.17,
      "smooth_leak": 24.0,
      "smooth_keep": 82.1,
      "smooth_hf1": 78.93
    }
  },
  "redacbench_oof514": {
    "LMC-Signed-noDeltaK": {
      "sec": 65.44,
      "util": 51.84,
      "f1": 57.85
    }
  },
  "causal_contrasts": {
    "ql_val_LMC-Full_vs_shuffle_changed_pairs": "125/200",
    "ql_val_LMC-Full_vs_bypass_changed_pairs": "107/200",
    "peep_val_LMC-Full_vs_shuffle_changed_cases": "132/322",
    "peep_val_LMC-Full_vs_bypass_changed_cases": "69/322",
    "peep_val_LMC-Mask_vs_shuffle_changed_cases": "136/322",
    "peep_val_LMC-Mask_vs_bypass_changed_cases": "72/322",
    "peep_val_LMC-Mask-v2_vs_bypass_changed_cases": "56/322",
    "ql_val_LMC-Margin_vs_shuffle_changed_pairs": "108/200",
    "ql_val_LMC-Margin_vs_bypass_changed_pairs": "89/200",
    "peep_val_LMC-Margin_vs_shuffle_changed_cases": "118/322",
    "peep_val_LMC-Margin_vs_bypass_changed_cases": "48/322",
    "peep_val_LMC-Bayes_vs_shuffle_changed_cases": "116/322",
    "peep_val_LMC-Bayes_vs_bypass_changed_cases": "40/322",
    "peep_val_LMC-Linear-Sym_vs_shuffle_changed_cases": "140/322",
    "peep_val_LMC-Linear-Sym_vs_bypass_changed_cases": "74/322",
    "peep_val_LMC-Linear-Bal_vs_shuffle_changed_cases": "142/322",
    "peep_val_LMC-Linear-Bal_vs_bypass_changed_cases": "72/322",
    "ql_val_LMC-Signed_vs_bypass_changed_pairs": "103/200",
    "peep_val_LMC-Signed_vs_shuffle_changed_cases": "122/322",
    "peep_val_LMC-Signed_vs_bypass_changed_cases": "57/322",
    "peep_val_LMC-Signed-noTrans_vs_shuffle_changed_cases": "88/322",
    "peep_val_LMC-Signed-noTrans_vs_bypass_changed_cases": "30/322",
    "peep_val_LMC-Signed-noDeltaK_vs_shuffle_changed_cases": "126/322",
    "peep_val_LMC-Signed-noDeltaK_vs_bypass_changed_cases": "59/322"
  },
  "tf_source_audit": {
    "quasileak": {
      "LMC-Full": {
        "n_val_units": 200,
        "src_keep_recall_pct": 84.15,
        "src_hide_recall_pct": 81.54,
        "src_other_recall_pct": 98.24,
        "src_kh_bal_acc_pct": 82.84,
        "src_other_fpr_hide_pct": 0.63,
        "src_keep_fpr_hide_pct": 6.9,
        "src_confusion_KHO": [
          [
            2474,
            203,
            263
          ],
          [
            381,
            2641,
            217
          ],
          [
            3186,
            1793,
            277978
          ]
        ],
        "flip_both_view_acc_pct": 80.87,
        "flip_n_spans": 528,
        "stable_span_err_pct": 20.64,
        "stable_n_spans": 218
      },
      "LMC-Mask": {
        "n_val_units": 200,
        "src_keep_recall_pct": 82.31,
        "src_hide_recall_pct": 84.59,
        "src_other_recall_pct": 98.04,
        "src_kh_bal_acc_pct": 83.45,
        "src_other_fpr_hide_pct": 0.83,
        "src_keep_fpr_hide_pct": 9.46,
        "src_confusion_KHO": [
          [
            2420,
            278,
            242
          ],
          [
            318,
            2740,
            181
          ],
          [
            3217,
            2343,
            277397
          ]
        ],
        "flip_both_view_acc_pct": 81.44,
        "flip_n_spans": 528,
        "stable_span_err_pct": 21.56,
        "stable_n_spans": 218
      },
      "LMC-Mask-v2": {
        "n_val_units": 200,
        "src_keep_recall_pct": 84.86,
        "src_hide_recall_pct": 83.27,
        "src_other_recall_pct": 97.86,
        "src_kh_bal_acc_pct": 84.07,
        "src_other_fpr_hide_pct": 0.85,
        "src_keep_fpr_hide_pct": 8.27,
        "src_confusion_KHO": [
          [
            2495,
            243,
            202
          ],
          [
            379,
            2697,
            163
          ],
          [
            3639,
            2416,
            276902
          ]
        ],
        "flip_both_view_acc_pct": 82.01,
        "flip_n_spans": 528,
        "stable_span_err_pct": 18.81,
        "stable_n_spans": 218
      },
      "LMC-Margin": {
        "n_val_units": 200,
        "src_keep_recall_pct": 84.15,
        "src_hide_recall_pct": 83.88,
        "src_other_recall_pct": 98.19,
        "src_kh_bal_acc_pct": 84.02,
        "src_other_fpr_hide_pct": 0.78,
        "src_keep_fpr_hide_pct": 7.72,
        "src_confusion_KHO": [
          [
            2474,
            227,
            239
          ],
          [
            356,
            2717,
            166
          ],
          [
            2929,
            2200,
            277828
          ]
        ],
        "flip_both_view_acc_pct": 81.44,
        "flip_n_spans": 528,
        "stable_span_err_pct": 17.89,
        "stable_n_spans": 218
      },
      "LMC-Signed": {
        "n_val_units": 200,
        "src_keep_recall_pct": 84.73,
        "src_hide_recall_pct": 84.25,
        "src_other_recall_pct": 97.88,
        "src_kh_bal_acc_pct": 84.49,
        "src_other_fpr_hide_pct": 0.86,
        "src_keep_fpr_hide_pct": 8.4,
        "src_confusion_KHO": [
          [
            2491,
            247,
            202
          ],
          [
            356,
            2729,
            154
          ],
          [
            3552,
            2438,
            276967
          ]
        ],
        "flip_both_view_acc_pct": 83.52,
        "flip_n_spans": 528,
        "stable_span_err_pct": 19.27,
        "stable_n_spans": 218
      },
      "LMC-Signed-noTrans": {
        "n_val_units": 200,
        "src_keep_recall_pct": 66.84,
        "src_hide_recall_pct": 75.86,
        "src_other_recall_pct": 99.28,
        "src_kh_bal_acc_pct": 71.35,
        "src_other_fpr_hide_pct": 0.27,
        "src_keep_fpr_hide_pct": 11.94,
        "src_confusion_KHO": [
          [
            1965,
            351,
            624
          ],
          [
            316,
            2457,
            466
          ],
          [
            1288,
            763,
            280906
          ]
        ],
        "flip_both_view_acc_pct": 64.77,
        "flip_n_spans": 528,
        "stable_span_err_pct": 31.65,
        "stable_n_spans": 218
      },
      "LMC-Signed-noDeltaK": {
        "n_val_units": 200,
        "src_keep_recall_pct": 85.58,
        "src_hide_recall_pct": 80.86,
        "src_other_recall_pct": 98.0,
        "src_kh_bal_acc_pct": 83.22,
        "src_other_fpr_hide_pct": 0.72,
        "src_keep_fpr_hide_pct": 7.69,
        "src_confusion_KHO": [
          [
            2516,
            226,
            198
          ],
          [
            454,
            2619,
            166
          ],
          [
            3646,
            2025,
            277286
          ]
        ],
        "flip_both_view_acc_pct": 81.25,
        "flip_n_spans": 528,
        "stable_span_err_pct": 19.27,
        "stable_n_spans": 218
      }
    },
    "peep": {
      "LMC-Full": {
        "n_val_units": 322,
        "src_keep_recall_pct": 86.4,
        "src_hide_recall_pct": 81.81,
        "src_other_recall_pct": 97.23,
        "src_kh_bal_acc_pct": 84.11,
        "src_other_fpr_hide_pct": 1.46,
        "src_keep_fpr_hide_pct": 4.13,
        "src_confusion_KHO": [
          [
            1131,
            54,
            124
          ],
          [
            63,
            1048,
            170
          ],
          [
            588,
            650,
            43379
          ]
        ],
        "flip_both_view_acc_pct": null,
        "flip_n_spans": 0,
        "stable_span_err_pct": null,
        "stable_n_spans": 0
      },
      "LMC-Mask": {
        "n_val_units": 322,
        "src_keep_recall_pct": 86.94,
        "src_hide_recall_pct": 81.42,
        "src_other_recall_pct": 97.34,
        "src_kh_bal_acc_pct": 84.18,
        "src_other_fpr_hide_pct": 1.28,
        "src_keep_fpr_hide_pct": 3.13,
        "src_confusion_KHO": [
          [
            1138,
            41,
            130
          ],
          [
            66,
            1043,
            172
          ],
          [
            616,
            572,
            43429
          ]
        ],
        "flip_both_view_acc_pct": null,
        "flip_n_spans": 0,
        "stable_span_err_pct": null,
        "stable_n_spans": 0
      },
      "LMC-Mask-v2": {
        "n_val_units": 322,
        "src_keep_recall_pct": 86.78,
        "src_hide_recall_pct": 80.02,
        "src_other_recall_pct": 97.46,
        "src_kh_bal_acc_pct": 83.4,
        "src_other_fpr_hide_pct": 1.19,
        "src_keep_fpr_hide_pct": 3.28,
        "src_confusion_KHO": [
          [
            1136,
            43,
            130
          ],
          [
            61,
            1025,
            195
          ],
          [
            604,
            531,
            43482
          ]
        ],
        "flip_both_view_acc_pct": null,
        "flip_n_spans": 0,
        "stable_span_err_pct": null,
        "stable_n_spans": 0
      },
      "LMC-Margin": {
        "n_val_units": 322,
        "src_keep_recall_pct": 85.64,
        "src_hide_recall_pct": 80.64,
        "src_other_recall_pct": 97.49,
        "src_kh_bal_acc_pct": 83.14,
        "src_other_fpr_hide_pct": 1.29,
        "src_keep_fpr_hide_pct": 4.35,
        "src_confusion_KHO": [
          [
            1121,
            57,
            131
          ],
          [
            56,
            1033,
            192
          ],
          [
            544,
            574,
            43499
          ]
        ],
        "flip_both_view_acc_pct": null,
        "flip_n_spans": 0,
        "stable_span_err_pct": null,
        "stable_n_spans": 0
      },
      "LMC-Bayes": {
        "n_val_units": 322,
        "src_keep_recall_pct": 83.8,
        "src_hide_recall_pct": 78.61,
        "src_other_recall_pct": 97.96,
        "src_kh_bal_acc_pct": 81.21,
        "src_other_fpr_hide_pct": 1.05,
        "src_keep_fpr_hide_pct": 3.67,
        "src_confusion_KHO": [
          [
            1097,
            48,
            164
          ],
          [
            59,
            1007,
            215
          ],
          [
            440,
            470,
            43707
          ]
        ],
        "flip_both_view_acc_pct": null,
        "flip_n_spans": 0,
        "stable_span_err_pct": null,
        "stable_n_spans": 0
      },
      "LMC-Linear-Sym": {
        "n_val_units": 322,
        "src_keep_recall_pct": 85.79,
        "src_hide_recall_pct": 82.12,
        "src_other_recall_pct": 97.07,
        "src_kh_bal_acc_pct": 83.96,
        "src_other_fpr_hide_pct": 1.66,
        "src_keep_fpr_hide_pct": 4.28,
        "src_confusion_KHO": [
          [
            1123,
            56,
            130
          ],
          [
            54,
            1052,
            175
          ],
          [
            569,
            739,
            43309
          ]
        ],
        "flip_both_view_acc_pct": null,
        "flip_n_spans": 0,
        "stable_span_err_pct": null,
        "stable_n_spans": 0
      },
      "LMC-Linear-Bal": {
        "n_val_units": 322,
        "src_keep_recall_pct": 88.46,
        "src_hide_recall_pct": 79.7,
        "src_other_recall_pct": 96.81,
        "src_kh_bal_acc_pct": 84.08,
        "src_other_fpr_hide_pct": 1.41,
        "src_keep_fpr_hide_pct": 2.98,
        "src_confusion_KHO": [
          [
            1158,
            39,
            112
          ],
          [
            66,
            1021,
            194
          ],
          [
            797,
            627,
            43193
          ]
        ],
        "flip_both_view_acc_pct": null,
        "flip_n_spans": 0,
        "stable_span_err_pct": null,
        "stable_n_spans": 0
      },
      "LMC-Signed": {
        "n_val_units": 322,
        "src_keep_recall_pct": 85.18,
        "src_hide_recall_pct": 80.09,
        "src_other_recall_pct": 97.44,
        "src_kh_bal_acc_pct": 82.64,
        "src_other_fpr_hide_pct": 1.31,
        "src_keep_fpr_hide_pct": 4.81,
        "src_confusion_KHO": [
          [
            1115,
            63,
            131
          ],
          [
            60,
            1026,
            195
          ],
          [
            557,
            584,
            43476
          ]
        ],
        "flip_both_view_acc_pct": null,
        "flip_n_spans": 0,
        "stable_span_err_pct": null,
        "stable_n_spans": 0
      },
      "LMC-Signed-noTrans": {
        "n_val_units": 322,
        "src_keep_recall_pct": 78.07,
        "src_hide_recall_pct": 66.51,
        "src_other_recall_pct": 99.12,
        "src_kh_bal_acc_pct": 72.29,
        "src_other_fpr_hide_pct": 0.4,
        "src_keep_fpr_hide_pct": 3.36,
        "src_confusion_KHO": [
          [
            1022,
            44,
            243
          ],
          [
            53,
            852,
            376
          ],
          [
            213,
            180,
            44224
          ]
        ],
        "flip_both_view_acc_pct": null,
        "flip_n_spans": 0,
        "stable_span_err_pct": null,
        "stable_n_spans": 0
      },
      "LMC-Signed-noDeltaK": {
        "n_val_units": 322,
        "src_keep_recall_pct": 86.48,
        "src_hide_recall_pct": 81.42,
        "src_other_recall_pct": 97.48,
        "src_kh_bal_acc_pct": 83.95,
        "src_other_fpr_hide_pct": 1.35,
        "src_keep_fpr_hide_pct": 4.13,
        "src_confusion_KHO": [
          [
            1132,
            54,
            123
          ],
          [
            59,
            1043,
            179
          ],
          [
            523,
            603,
            43491
          ]
        ],
        "flip_both_view_acc_pct": null,
        "flip_n_spans": 0,
        "stable_span_err_pct": null,
        "stable_n_spans": 0
      }
    }
  }
}
```
