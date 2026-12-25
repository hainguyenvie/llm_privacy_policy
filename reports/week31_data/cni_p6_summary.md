# Week 31 — cni_p6_summary Summary (Llama-3.1-8B)

Generated: `2026-12-25T02:44:54.684388+00:00` | PZ scope: `_f0` | RB scope: `_f0`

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
    "Tri-CLSI": {
      "leak": 31.25,
      "qual": 58.13,
      "atc": 39.38,
      "share_fm": 6.73
    },
    "CKA-Tri-CLSI": {
      "leak": 27.5,
      "qual": 58.75,
      "atc": 43.12,
      "share_fm": 5.83
    },
    "CNI-Idem": {
      "leak": 21.88,
      "qual": 59.38,
      "atc": 48.12,
      "share_fm": 5.38
    },
    "CNI-Sharp": {
      "leak": 20.62,
      "qual": 55.0,
      "atc": 47.5,
      "share_fm": 6.28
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
    "Tri-CLSI": {
      "strict": 48.62,
      "js": 84.12,
      "supp": 91.54,
      "surf": 84.98
    },
    "CKA-Tri-CLSI": {
      "strict": 56.42,
      "js": 88.18,
      "supp": 93.53,
      "surf": 88.73
    },
    "CNI-Idem": {
      "strict": 53.44,
      "js": 85.81,
      "supp": 93.53,
      "surf": 85.92
    },
    "CNI-Sharp": {
      "strict": 53.21,
      "js": 85.14,
      "supp": 94.03,
      "surf": 83.57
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
    "Tri-CLSI": {
      "n": 60,
      "base_leak": 16.67,
      "base_keep": 85.0,
      "base_hf1": 84.16,
      "drop_micro": 96.32,
      "smooth_leak": 16.67,
      "smooth_keep": 82.92,
      "smooth_hf1": 83.12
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
    },
    "CNI-Idem": {
      "n": 60,
      "base_leak": 16.67,
      "base_keep": 83.75,
      "base_hf1": 83.54,
      "drop_micro": 97.79,
      "smooth_leak": 15.0,
      "smooth_keep": 79.58,
      "smooth_hf1": 82.2
    },
    "CNI-Sharp": {
      "n": 60,
      "base_leak": 16.67,
      "base_keep": 83.75,
      "base_hf1": 83.54,
      "drop_micro": 97.06,
      "smooth_leak": 15.0,
      "smooth_keep": 77.92,
      "smooth_hf1": 81.31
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
    "Tri-CLSI": {
      "n": 103,
      "sec": 67.79,
      "util": 49.67,
      "f1": 57.34
    },
    "CKA-Tri-CLSI": {
      "n": 103,
      "sec": 61.84,
      "util": 49.15,
      "f1": 54.77
    },
    "CNI-Idem": {
      "n": 103,
      "sec": 62.92,
      "util": 48.5,
      "f1": 54.78
    },
    "CNI-Sharp": {
      "n": 103,
      "sec": 78.48,
      "util": 29.47,
      "f1": 42.85
    }
  },
  "train_metas": {
    "Tri-CLSI": {
      "peep": {
        "init_clsi_F": 0.61144,
        "final_clsi_F": 0.43056,
        "init_clsi_K": 0.01083,
        "final_clsi_K": 0.05072,
        "init_clsi_U": 0.03099,
        "final_clsi_U": 0.03382,
        "mean_cos_g": -0.0038,
        "pcgrad_trigger_pct": 52.7,
        "mean_eff_ratio": 0.292,
        "dw_vs_A1_early_pct": 13.71,
        "final_sft": 0.04244
      },
      "quasileak": {
        "init_clsi_F": 0.69453,
        "final_clsi_F": 0.40586,
        "init_clsi_K": 0.00723,
        "final_clsi_K": 0.07097,
        "init_clsi_U": 0.01087,
        "final_clsi_U": 0.0332,
        "mean_cos_g": 0.1813,
        "pcgrad_trigger_pct": 11.5,
        "mean_eff_ratio": 0.296,
        "dw_vs_A1_early_pct": 23.5,
        "final_sft": 0.02711
      },
      "privasis": {
        "init_clsi_F": 0.69491,
        "final_clsi_F": 0.58461,
        "init_clsi_K": 0.02291,
        "final_clsi_K": 0.03955,
        "init_clsi_U": 0.01028,
        "final_clsi_U": 0.03758,
        "mean_cos_g": -0.0095,
        "pcgrad_trigger_pct": 50.8,
        "mean_eff_ratio": 0.299,
        "dw_vs_A1_early_pct": 9.84,
        "final_sft": 0.05909
      },
      "redacbench": {
        "init_clsi_F": 0.77199,
        "final_clsi_F": 0.67559,
        "init_clsi_K": 0.08193,
        "final_clsi_K": 0.08451,
        "init_clsi_U": 0.2246,
        "final_clsi_U": 0.17282,
        "mean_cos_g": -0.0135,
        "pcgrad_trigger_pct": 64.1,
        "mean_eff_ratio": 0.288,
        "dw_vs_A1_early_pct": 10.83,
        "final_sft": 0.14823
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
    "CNI-Idem": {
      "peep": {
        "init_clsi_F": null,
        "final_clsi_F": null,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": null,
        "final_clsi_U": null,
        "mean_cos_g": null,
        "pcgrad_trigger_pct": null,
        "mean_eff_ratio": null,
        "dw_vs_A1_early_pct": null,
        "final_sft": 0.03609
      },
      "quasileak": {
        "init_clsi_F": null,
        "final_clsi_F": null,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": null,
        "final_clsi_U": null,
        "mean_cos_g": null,
        "pcgrad_trigger_pct": null,
        "mean_eff_ratio": null,
        "dw_vs_A1_early_pct": null,
        "final_sft": 0.01779
      },
      "privasis": {
        "init_clsi_F": null,
        "final_clsi_F": null,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": null,
        "final_clsi_U": null,
        "mean_cos_g": null,
        "pcgrad_trigger_pct": null,
        "mean_eff_ratio": null,
        "dw_vs_A1_early_pct": null,
        "final_sft": 0.05505
      },
      "redacbench": {
        "init_clsi_F": null,
        "final_clsi_F": null,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": null,
        "final_clsi_U": null,
        "mean_cos_g": null,
        "pcgrad_trigger_pct": null,
        "mean_eff_ratio": null,
        "dw_vs_A1_early_pct": null,
        "final_sft": 0.12773
      }
    },
    "CNI-Sharp": {
      "peep": {
        "init_clsi_F": null,
        "final_clsi_F": null,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": null,
        "final_clsi_U": null,
        "mean_cos_g": null,
        "pcgrad_trigger_pct": null,
        "mean_eff_ratio": null,
        "dw_vs_A1_early_pct": null,
        "final_sft": 0.03634
      },
      "quasileak": {
        "init_clsi_F": null,
        "final_clsi_F": null,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": null,
        "final_clsi_U": null,
        "mean_cos_g": null,
        "pcgrad_trigger_pct": null,
        "mean_eff_ratio": null,
        "dw_vs_A1_early_pct": null,
        "final_sft": 0.01715
      },
      "privasis": {
        "init_clsi_F": null,
        "final_clsi_F": null,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": null,
        "final_clsi_U": null,
        "mean_cos_g": null,
        "pcgrad_trigger_pct": null,
        "mean_eff_ratio": null,
        "dw_vs_A1_early_pct": null,
        "final_sft": 0.05536
      },
      "redacbench": {
        "init_clsi_F": null,
        "final_clsi_F": null,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": null,
        "final_clsi_U": null,
        "mean_cos_g": null,
        "pcgrad_trigger_pct": null,
        "mean_eff_ratio": null,
        "dw_vs_A1_early_pct": null,
        "final_sft": 0.12779
      }
    }
  }
}
```
