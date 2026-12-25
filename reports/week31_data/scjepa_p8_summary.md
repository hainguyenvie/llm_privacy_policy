# Week 31 — scjepa_p8_summary Summary (Llama-3.1-8B)

Generated: `2026-12-25T06:40:01.532253+00:00` | PZ scope: `_f0` | RB scope: `_f0`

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
    "CNI-Idem": {
      "leak": 21.88,
      "qual": 59.38,
      "atc": 48.12,
      "share_fm": 5.38
    },
    "CNI-Unified": {
      "leak": 20.62,
      "qual": 56.25,
      "atc": 46.88,
      "share_fm": 5.83
    },
    "SC-JEPA-Bal": {
      "leak": 21.25,
      "qual": 56.25,
      "atc": 45.0,
      "share_fm": 5.83
    },
    "SC-JEPA-Uni": {
      "leak": 27.5,
      "qual": 59.38,
      "atc": 41.88,
      "share_fm": 9.42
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
    "CNI-Idem": {
      "strict": 53.44,
      "js": 85.81,
      "supp": 93.53,
      "surf": 85.92
    },
    "CNI-Unified": {
      "strict": 55.05,
      "js": 85.81,
      "supp": 95.02,
      "surf": 83.57
    },
    "SC-JEPA-Bal": {
      "strict": 53.67,
      "js": 83.45,
      "supp": 91.04,
      "surf": 84.51
    },
    "SC-JEPA-Uni": {
      "strict": 44.5,
      "js": 72.64,
      "supp": 91.54,
      "surf": 68.08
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
    "CNI-Unified": {
      "n": 60,
      "base_leak": 15.0,
      "base_keep": 82.8,
      "base_hf1": 83.89,
      "drop_micro": 97.79,
      "smooth_leak": 18.33,
      "smooth_keep": 79.58,
      "smooth_hf1": 80.61
    },
    "SC-JEPA-Bal": {
      "n": 60,
      "base_leak": 16.67,
      "base_keep": 83.75,
      "base_hf1": 83.54,
      "drop_micro": 97.79,
      "smooth_leak": 20.0,
      "smooth_keep": 79.58,
      "smooth_hf1": 79.79
    },
    "SC-JEPA-Uni": {
      "n": 60,
      "base_leak": 31.67,
      "base_keep": 85.42,
      "base_hf1": 75.93,
      "drop_micro": 92.65,
      "smooth_leak": 38.33,
      "smooth_keep": 84.58,
      "smooth_hf1": 71.33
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
    "CNI-Idem": {
      "n": 103,
      "sec": 62.92,
      "util": 48.5,
      "f1": 54.78
    },
    "CNI-Unified": {
      "n": 103,
      "sec": 68.34,
      "util": 40.42,
      "f1": 50.79
    },
    "SC-JEPA-Bal": {
      "n": 103,
      "sec": 64.95,
      "util": 46.15,
      "f1": 53.96
    },
    "SC-JEPA-Uni": {
      "n": 103,
      "sec": 58.59,
      "util": 55.67,
      "f1": 57.09
    }
  },
  "train_metas": {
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
    "CNI-Unified": {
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
        "final_sft": 0.03753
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
        "final_sft": 0.01753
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
        "final_sft": 0.05621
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
        "final_sft": 0.13053
      }
    },
    "SC-JEPA-Bal": {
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
        "final_sft": 0.03473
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
        "final_sft": 0.01793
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
        "final_sft": 0.05676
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
        "final_sft": 0.12506
      }
    },
    "SC-JEPA-Uni": {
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
        "final_sft": 0.04906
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
        "final_sft": 0.04332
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
        "final_sft": 0.06958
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
        "final_sft": 0.14216
      }
    }
  }
}
```
