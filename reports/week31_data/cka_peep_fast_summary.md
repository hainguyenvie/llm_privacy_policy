# Week 31 — cka_peep_fast_summary Summary (Llama-3.1-8B)

Generated: `2026-12-25T00:26:26.319884+00:00` | PZ scope: `_f0` | RB scope: `_f0`

```json
{
  "peep": {
    "A1": {
      "leak": 24.38,
      "qual": 60.62,
      "atc": 46.88,
      "share_fm": 3.59
    },
    "A1-J": {
      "leak": 24.38,
      "qual": 58.75,
      "atc": 46.88,
      "share_fm": 4.48
    },
    "Iso-Tri-CLSI": {
      "leak": 25.62,
      "qual": 58.13,
      "atc": 43.75,
      "share_fm": 4.93
    },
    "CKA-Tri-CLSI": {
      "leak": 27.5,
      "qual": 58.75,
      "atc": 43.12,
      "share_fm": 5.83
    },
    "CKA-Only": {
      "leak": 26.88,
      "qual": 57.5,
      "atc": 41.88,
      "share_fm": 5.38
    },
    "CKA-Bal": {
      "leak": 25.62,
      "qual": 58.13,
      "atc": 43.75,
      "share_fm": 4.93
    }
  },
  "quasileak_test": {
    "A1": {
      "strict": 54.13,
      "js": 85.14,
      "supp": 91.04,
      "surf": 86.85
    },
    "A1-J": {
      "strict": 55.5,
      "js": 87.5,
      "supp": 93.03,
      "surf": 88.73
    },
    "Iso-Tri-CLSI": {
      "strict": 54.59,
      "js": 87.5,
      "supp": 91.04,
      "surf": 89.67
    },
    "CKA-Tri-CLSI": {
      "strict": 56.42,
      "js": 88.18,
      "supp": 93.53,
      "surf": 88.73
    }
  },
  "quasileak_val": {},
  "privasis": {
    "A1": {
      "n": 60,
      "base_leak": 18.33,
      "base_keep": 83.75,
      "base_hf1": 82.7,
      "drop_micro": 97.06,
      "smooth_leak": 20.0,
      "smooth_keep": 79.58,
      "smooth_hf1": 79.79
    },
    "A1-J": {
      "n": 60,
      "base_leak": 18.33,
      "base_keep": 83.75,
      "base_hf1": 82.7,
      "drop_micro": 97.06,
      "smooth_leak": 20.0,
      "smooth_keep": 79.58,
      "smooth_hf1": 79.79
    },
    "Iso-Tri-CLSI": {
      "n": 60,
      "base_leak": 15.0,
      "base_keep": 82.5,
      "base_hf1": 83.73,
      "drop_micro": 97.06,
      "smooth_leak": 20.0,
      "smooth_keep": 79.58,
      "smooth_hf1": 79.79
    },
    "CKA-Tri-CLSI": {
      "n": 60,
      "base_leak": 16.67,
      "base_keep": 82.86,
      "base_hf1": 83.09,
      "drop_micro": 96.32,
      "smooth_leak": 20.0,
      "smooth_keep": 79.58,
      "smooth_hf1": 79.79
    }
  },
  "redacbench": {
    "A1": {
      "n": 103,
      "sec": 59.0,
      "util": 54.37,
      "f1": 56.59
    },
    "A1-J": {
      "n": 103,
      "sec": 60.49,
      "util": 50.98,
      "f1": 55.33
    },
    "Iso-Tri-CLSI": {
      "n": 103,
      "sec": 63.19,
      "util": 49.67,
      "f1": 55.62
    },
    "CKA-Tri-CLSI": {
      "n": 103,
      "sec": 61.84,
      "util": 49.15,
      "f1": 54.77
    }
  },
  "train_metas": {
    "Iso-Tri-CLSI": {
      "peep": {
        "init_clsi_F": 0.0054,
        "final_clsi_F": 0.0065,
        "init_clsi_K": 0.00042,
        "final_clsi_K": 0.00395,
        "init_clsi_U": 0.00065,
        "final_clsi_U": 0.00183,
        "mean_cos_g": 0.0277,
        "pcgrad_trigger_pct": 33.3,
        "mean_eff_ratio": 0.2,
        "dw_vs_A1_early_pct": 9.82,
        "final_sft": 0.03522
      },
      "quasileak": {
        "init_clsi_F": 0.02001,
        "final_clsi_F": 0.00776,
        "init_clsi_K": 0.00075,
        "final_clsi_K": 0.00197,
        "init_clsi_U": 0.00099,
        "final_clsi_U": 0.0013,
        "mean_cos_g": 0.1863,
        "pcgrad_trigger_pct": 5.8,
        "mean_eff_ratio": 0.2,
        "dw_vs_A1_early_pct": 16.46,
        "final_sft": 0.01776
      },
      "privasis": {
        "init_clsi_F": 0.03147,
        "final_clsi_F": 0.02681,
        "init_clsi_K": 0.00183,
        "final_clsi_K": 0.0037,
        "init_clsi_U": 0.00123,
        "final_clsi_U": 0.00441,
        "mean_cos_g": 0.0237,
        "pcgrad_trigger_pct": 33.3,
        "mean_eff_ratio": 0.201,
        "dw_vs_A1_early_pct": 8.2,
        "final_sft": 0.05894
      },
      "redacbench": {
        "init_clsi_F": 0.07488,
        "final_clsi_F": 0.06144,
        "init_clsi_K": 0.00736,
        "final_clsi_K": 0.0119,
        "init_clsi_U": 0.01182,
        "final_clsi_U": 0.00935,
        "mean_cos_g": 0.0023,
        "pcgrad_trigger_pct": 49.5,
        "mean_eff_ratio": 0.201,
        "dw_vs_A1_early_pct": 7.48,
        "final_sft": 0.1338
      }
    },
    "CKA-Tri-CLSI": {
      "peep": {
        "init_clsi_F": 0.01682,
        "final_clsi_F": 0.02,
        "init_clsi_K": 0.00265,
        "final_clsi_K": 0.00657,
        "init_clsi_U": 0.0025,
        "final_clsi_U": 0.00444,
        "mean_cos_g": 0.0308,
        "pcgrad_trigger_pct": 30.0,
        "mean_eff_ratio": 0.197,
        "dw_vs_A1_early_pct": 10.46,
        "final_sft": 0.03659
      },
      "quasileak": {
        "init_clsi_F": 0.04889,
        "final_clsi_F": 0.03011,
        "init_clsi_K": 0.00464,
        "final_clsi_K": 0.00721,
        "init_clsi_U": 0.00388,
        "final_clsi_U": 0.0049,
        "mean_cos_g": 0.2521,
        "pcgrad_trigger_pct": 5.5,
        "mean_eff_ratio": 0.2,
        "dw_vs_A1_early_pct": 18.3,
        "final_sft": 0.01864
      },
      "privasis": {
        "init_clsi_F": 0.08185,
        "final_clsi_F": 0.04885,
        "init_clsi_K": 0.014,
        "final_clsi_K": 0.01511,
        "init_clsi_U": 0.0089,
        "final_clsi_U": 0.01653,
        "mean_cos_g": 0.0359,
        "pcgrad_trigger_pct": 35.8,
        "mean_eff_ratio": 0.201,
        "dw_vs_A1_early_pct": 8.64,
        "final_sft": 0.05905
      },
      "redacbench": {
        "init_clsi_F": 0.09579,
        "final_clsi_F": 0.08754,
        "init_clsi_K": 0.03179,
        "final_clsi_K": 0.03518,
        "init_clsi_U": 0.02396,
        "final_clsi_U": 0.02402,
        "mean_cos_g": 0.016,
        "pcgrad_trigger_pct": 40.8,
        "mean_eff_ratio": 0.199,
        "dw_vs_A1_early_pct": 9.02,
        "final_sft": 0.13628
      }
    },
    "CKA-Only": {
      "peep": {
        "init_clsi_F": 0.0168,
        "final_clsi_F": 0.02128,
        "init_clsi_K": 0.00264,
        "final_clsi_K": 0.00541,
        "init_clsi_U": 0.00249,
        "final_clsi_U": 0.00356,
        "mean_cos_g": 0.013,
        "pcgrad_trigger_pct": 44.0,
        "mean_eff_ratio": 0.206,
        "dw_vs_A1_early_pct": 9.57,
        "final_sft": 0.03497
      }
    },
    "CKA-Bal": {
      "peep": {
        "init_clsi_F": 0.01679,
        "final_clsi_F": 0.02086,
        "init_clsi_K": 0.00265,
        "final_clsi_K": 0.00573,
        "init_clsi_U": 0.00249,
        "final_clsi_U": 0.0036,
        "mean_cos_g": 0.0195,
        "pcgrad_trigger_pct": 36.0,
        "mean_eff_ratio": 0.206,
        "dw_vs_A1_early_pct": 9.78,
        "final_sft": 0.03493
      }
    }
  }
}
```
