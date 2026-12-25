# Week 31 — cni_proj_p10_summary Summary (Llama-3.1-8B)

Generated: `2026-12-25T11:31:44.470422+00:00` | PZ scope: `_f0` | RB scope: `_f0`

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
    "Canon-CNI": {
      "leak": 25.0,
      "qual": 58.75,
      "atc": 44.38,
      "share_fm": 4.04
    },
    "CNI-Proj": {
      "leak": 23.12,
      "qual": 57.5,
      "atc": 45.0,
      "share_fm": 4.48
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
    "Canon-CNI": {
      "strict": 55.73,
      "js": 86.82,
      "supp": 94.03,
      "surf": 86.38
    },
    "CNI-Proj": {
      "strict": 53.67,
      "js": 84.8,
      "supp": 90.55,
      "surf": 86.38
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
    "Canon-CNI": {
      "n": 60,
      "base_leak": 16.67,
      "base_keep": 83.75,
      "base_hf1": 83.54,
      "drop_micro": 97.79,
      "smooth_leak": 16.67,
      "smooth_keep": 81.25,
      "smooth_hf1": 82.28
    },
    "CNI-Proj": {
      "n": 60,
      "base_leak": 16.67,
      "base_keep": 83.75,
      "base_hf1": 83.54,
      "drop_micro": 97.06,
      "smooth_leak": 16.67,
      "smooth_keep": 79.58,
      "smooth_hf1": 81.41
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
    "Canon-CNI": {
      "n": 103,
      "sec": 64.95,
      "util": 46.68,
      "f1": 54.32
    },
    "CNI-Proj": {
      "n": 103,
      "sec": 45.33,
      "util": 68.06,
      "f1": 54.42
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
    "Canon-CNI": {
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
        "final_sft": 0.03608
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
        "final_sft": 0.01811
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
        "final_sft": 0.05452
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
        "final_sft": 0.12561
      }
    },
    "CNI-Proj": {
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
        "final_sft": 0.03592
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
        "final_sft": 0.01815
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
        "final_sft": 0.05521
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
        "final_sft": 0.13645
      }
    }
  }
}
```
