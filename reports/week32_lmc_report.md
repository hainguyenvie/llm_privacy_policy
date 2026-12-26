# Week 32 — Latent-Mask Causal Non-Interference (`LMC`) Report (`llama8b`)
Generated: `2026-12-26T06:01:49.764989+00:00`

## 1. Unified 4-Benchmark Matched Leaderboard (Llama-3.1-8B)
| Method | QL Test Strict | QL Test JS | PZ f0 Base hF1 | PZ f0 Smooth hF1 | RB f0 hF1 | PEEP tdev ATC (Leak/Qual) | **5-Metric Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LMC-Full` | 53.67% | 82.77% | 84.94% | 83.51% | 51.73% | 46.88% (18.1/56.2) | **64.15%** |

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
| `LMC-Mask-v2` | 12.42% | PENDING | PENDING | 2.15% | 614 | 2 |
| `LMC-Mask-v2__bypass_mask` | 14.29% | PENDING | PENDING | 2.15% | 583 | 1 |

## 3. QuasiLeak Val (200) + Causal Diagnostics
| Arm | Strict ↑ | JS ↑ | Suppress ↑ | Surface ↑ | Unch KEEP ↑ | Markers | Repeats |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A1` | 59.00% | 88.00% | 94.34% | 87.18% | 78.72% | 1515 | 0 |
| `A1-J` | 59.50% | 91.00% | 98.11% | 87.18% | 74.47% | 1394 | 0 |
| `w32_M2` | 44.50% | 76.00% | 99.37% | 59.83% | 40.43% | 2791 | 0 |
| `LMC-Full` | 57.50% | 90.50% | 96.23% | 88.89% | 82.98% | 1425 | 0 |
| `LMC-Full__bypass_mask` | 57.00% | 90.00% | 93.71% | 90.60% | 85.11% | 1348 | 0 |
| `LMC-Full__shuffle_mask` | 55.00% | 90.00% | 94.34% | 89.74% | 85.11% | 1414 | 0 |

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
      "qual": null,
      "atc": null,
      "share_fm": 5.83
    },
    "LMC-Mask-v2__bypass_mask": {
      "leak": 23.12,
      "qual": null,
      "atc": null,
      "share_fm": 4.04
    }
  },
  "ql_test": {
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
    }
  },
  "redacbench_f0": {
    "LMC-Full": {
      "sec": 71.85,
      "util": 40.42,
      "f1": 51.73
    }
  },
  "causal_contrasts": {
    "ql_val_LMC-Full_vs_shuffle_changed_pairs": "125/200",
    "ql_val_LMC-Full_vs_bypass_changed_pairs": "107/200",
    "peep_val_LMC-Full_vs_shuffle_changed_cases": "132/322",
    "peep_val_LMC-Full_vs_bypass_changed_cases": "69/322",
    "peep_val_LMC-Mask_vs_shuffle_changed_cases": "136/322",
    "peep_val_LMC-Mask_vs_bypass_changed_cases": "72/322",
    "peep_val_LMC-Mask-v2_vs_bypass_changed_cases": "56/322"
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
      }
    }
  }
}
```
