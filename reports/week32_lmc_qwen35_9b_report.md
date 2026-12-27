# Week 32 — Latent-Mask Causal Non-Interference (`LMC`) Report (`qwen35_9b`)
Generated: `2026-12-27T12:19:35.376863+00:00`

## 1. Unified 4-Benchmark Matched Leaderboard (qwen35_9b)
| Method | QL Test Strict | QL Test JS | PZ f0 Base hF1 | PZ f0 Smooth hF1 | RB f0 hF1 | PEEP tdev ATC (Leak/Qual) | **5-Metric Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LMC-Signed-noDeltaK` | 67.89% | 85.14% | 85.83% | 83.73% | 56.48% | 50.00% (22.5/60.6) | **68.79%** |

## 2. PEEP Val (322) + Causal Diagnostics (`bypass_mask` / `shuffle_mask`)
| Arm | Case Leak ↓ | Quality ↑ | ATC ↑ | SHARE False-Mask ↓ | Markers | Repeats |
|---|---:|---:|---:|---:|---:|---:|
| `LMC-Signed-noDeltaK` | 14.60% | 59.32% | 53.73% | 2.63% | 596 | 1 |
| `LMC-Signed-noDeltaK__bypass_mask` | 16.46% | 61.18% | 53.73% | 1.91% | 548 | 2 |
| `LMC-Signed-noDeltaK__shuffle_mask` | 15.84% | 53.42% | 47.83% | 3.59% | 746 | 2 |
| `A1-Ctrl` | 16.46% | 59.94% | 52.17% | 1.91% | 560 | 2 |

## 3. QuasiLeak Val (200) + Causal Diagnostics
| Arm | Strict ↑ | JS ↑ | Suppress ↑ | Surface ↑ | Unch KEEP ↑ | Markers | Repeats |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LMC-Signed-noDeltaK` | 68.00% | 91.00% | 98.74% | 86.32% | 76.60% | 1377 | 0 |

## 4. Per-Benchmark Breakdown (Raw JSON)
```json
{
  "peep_tdev": {
    "LMC-Signed-noDeltaK": {
      "leak": 22.5,
      "qual": 60.62,
      "atc": 50.0,
      "share_fm": 4.93
    },
    "LMC-Signed-noDeltaK__bypass_mask": {
      "leak": 27.5,
      "qual": 60.62,
      "atc": 47.5,
      "share_fm": 3.14
    },
    "LMC-Signed-noDeltaK__shuffle_mask": {
      "leak": 26.25,
      "qual": 51.88,
      "atc": 40.0,
      "share_fm": 7.62
    },
    "A1-Ctrl": {
      "leak": 25.0,
      "qual": 58.75,
      "atc": 48.12,
      "share_fm": 5.38
    }
  },
  "ql_test": {
    "B2": {
      "strict": 62.16,
      "js": 82.77,
      "supp": 89.05,
      "surf": 85.45,
      "unch_keep": 80.39
    },
    "A1": {
      "strict": 60.09,
      "js": 83.11,
      "supp": 88.06,
      "surf": 86.38,
      "unch_keep": 82.35
    },
    "A1-J": {
      "strict": 67.66,
      "js": 88.18,
      "supp": 95.52,
      "surf": 86.85,
      "unch_keep": 80.39
    },
    "LMC-Signed-noDeltaK": {
      "strict": 67.89,
      "js": 85.14,
      "supp": 96.02,
      "surf": 81.69,
      "unch_keep": 81.37
    }
  },
  "privasis_f0": {
    "LMC-Signed-noDeltaK": {
      "base_leak": 13.33,
      "base_keep": 85.0,
      "base_hf1": 85.83,
      "smooth_leak": 15.0,
      "smooth_keep": 82.5,
      "smooth_hf1": 83.73
    },
    "A1-Ctrl": {
      "base_leak": 15.0,
      "base_keep": 85.0,
      "base_hf1": 85.0,
      "smooth_leak": 18.33,
      "smooth_keep": 84.29,
      "smooth_hf1": 82.96
    }
  },
  "redacbench_f0": {
    "LMC-Signed-noDeltaK": {
      "sec": 75.51,
      "util": 45.11,
      "f1": 56.48
    },
    "A1-Ctrl": {
      "sec": 73.07,
      "util": 48.37,
      "f1": 58.21
    }
  },
  "privasis_oof300": {},
  "redacbench_oof514": {},
  "causal_contrasts": {
    "peep_val_LMC-Signed-noDeltaK_vs_shuffle_changed_cases": "181/322",
    "peep_val_LMC-Signed-noDeltaK_vs_bypass_changed_cases": "67/322"
  },
  "tf_source_audit": {
    "quasileak": {
      "LMC-Signed-noDeltaK": {
        "n_val_units": 200,
        "src_keep_recall_pct": 85.23,
        "src_hide_recall_pct": 86.58,
        "src_other_recall_pct": 98.26,
        "src_kh_bal_acc_pct": 85.91,
        "src_other_fpr_hide_pct": 0.72,
        "src_keep_fpr_hide_pct": 7.89,
        "src_confusion_KHO": [
          [
            2615,
            242,
            211
          ],
          [
            268,
            2872,
            177
          ],
          [
            2928,
            2069,
            282294
          ]
        ],
        "flip_both_view_acc_pct": 84.47,
        "flip_n_spans": 528,
        "stable_span_err_pct": 17.89,
        "stable_n_spans": 218
      }
    },
    "peep": {
      "LMC-Signed-noDeltaK": {
        "n_val_units": 322,
        "src_keep_recall_pct": 87.76,
        "src_hide_recall_pct": 78.24,
        "src_other_recall_pct": 97.7,
        "src_kh_bal_acc_pct": 83.0,
        "src_other_fpr_hide_pct": 0.95,
        "src_keep_fpr_hide_pct": 3.19,
        "src_confusion_KHO": [
          [
            1154,
            42,
            119
          ],
          [
            71,
            1014,
            211
          ],
          [
            614,
            433,
            44392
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
