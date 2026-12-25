# Week 31 — tri_clsi_p2_summary Summary (Llama-3.1-8B)

Generated: `2026-12-24T17:34:17.249115+00:00` | PZ scope: `_f0` | RB scope: `_f0`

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
    "CLSI-Frozen": {
      "leak": 32.5,
      "qual": 64.38,
      "atc": 43.12,
      "share_fm": 9.42
    },
    "Tri-CLSI": {
      "leak": 31.25,
      "qual": 58.13,
      "atc": 39.38,
      "share_fm": 6.73
    },
    "Tri-CLSI-CF": {
      "leak": 31.25,
      "qual": 62.5,
      "atc": 45.62,
      "share_fm": 7.17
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
    "CLSI-Frozen": {
      "strict": 41.06,
      "js": 79.05,
      "supp": 84.58,
      "surf": 83.1
    },
    "Tri-CLSI": {
      "strict": 48.62,
      "js": 84.12,
      "supp": 91.54,
      "surf": 84.98
    },
    "Tri-CLSI-CF": {
      "strict": 51.83,
      "js": 85.14,
      "supp": 94.03,
      "surf": 84.04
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
    "CLSI-Frozen": {
      "n": 60,
      "base_leak": 18.33,
      "base_keep": 85.42,
      "base_hf1": 83.5,
      "drop_micro": 96.32,
      "smooth_leak": 13.33,
      "smooth_keep": 80.0,
      "smooth_hf1": 83.2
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
    "Tri-CLSI-CF": {
      "n": 60,
      "base_leak": 18.33,
      "base_keep": 84.94,
      "base_hf1": 83.27,
      "drop_micro": 96.32,
      "smooth_leak": 16.67,
      "smooth_keep": 81.25,
      "smooth_hf1": 82.28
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
    "CLSI-Frozen": {
      "n": 103,
      "sec": 71.31,
      "util": 47.2,
      "f1": 56.8
    },
    "Tri-CLSI": {
      "n": 103,
      "sec": 67.79,
      "util": 49.67,
      "f1": 57.34
    },
    "Tri-CLSI-CF": {
      "n": 103,
      "sec": 68.88,
      "util": 46.02,
      "f1": 55.18
    }
  },
  "train_metas": {
    "CLSI-Frozen": {
      "peep": {
        "init_clsi_F": 0.5765,
        "final_clsi_F": 0.23044,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": 0.03492,
        "final_clsi_U": 0.04993,
        "mean_cos_g": -0.02,
        "pcgrad_trigger_pct": 61.3,
        "mean_eff_ratio": 0.551,
        "dw_vs_A1_early_pct": 16.99,
        "final_sft": 0.04658
      },
      "quasileak": {
        "init_clsi_F": 0.66596,
        "final_clsi_F": 0.1912,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": 0.01263,
        "final_clsi_U": 0.03917,
        "mean_cos_g": -0.0135,
        "pcgrad_trigger_pct": 52.8,
        "mean_eff_ratio": 0.551,
        "dw_vs_A1_early_pct": 29.85,
        "final_sft": 0.03569
      },
      "privasis": {
        "init_clsi_F": 0.66223,
        "final_clsi_F": 0.35669,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": 0.01053,
        "final_clsi_U": 0.06273,
        "mean_cos_g": -0.0953,
        "pcgrad_trigger_pct": 67.5,
        "mean_eff_ratio": 0.576,
        "dw_vs_A1_early_pct": 14.39,
        "final_sft": 0.06263
      },
      "redacbench": {
        "init_clsi_F": 0.73955,
        "final_clsi_F": 0.49159,
        "init_clsi_K": null,
        "final_clsi_K": null,
        "init_clsi_U": 0.09964,
        "final_clsi_U": 0.16848,
        "mean_cos_g": -0.0448,
        "pcgrad_trigger_pct": 66.0,
        "mean_eff_ratio": 0.524,
        "dw_vs_A1_early_pct": 13.7,
        "final_sft": 0.15283
      }
    },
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
    "Tri-CLSI-CF": {
      "peep": {
        "init_clsi_F": 0.61152,
        "final_clsi_F": 0.34337,
        "init_clsi_K": 0.01085,
        "final_clsi_K": 0.06235,
        "init_clsi_U": 0.03102,
        "final_clsi_U": 0.04555,
        "mean_cos_g": 0.0065,
        "pcgrad_trigger_pct": 48.7,
        "mean_eff_ratio": 0.395,
        "dw_vs_A1_early_pct": 15.27,
        "final_sft": 0.04308
      },
      "quasileak": {
        "init_clsi_F": 0.69451,
        "final_clsi_F": 0.37041,
        "init_clsi_K": 0.00724,
        "final_clsi_K": 0.08603,
        "init_clsi_U": 0.01088,
        "final_clsi_U": 0.0475,
        "mean_cos_g": 0.2137,
        "pcgrad_trigger_pct": 12.0,
        "mean_eff_ratio": 0.399,
        "dw_vs_A1_early_pct": 24.26,
        "final_sft": 0.02557
      },
      "privasis": {
        "init_clsi_F": 0.69493,
        "final_clsi_F": 0.48577,
        "init_clsi_K": 0.02288,
        "final_clsi_K": 0.05531,
        "init_clsi_U": 0.01031,
        "final_clsi_U": 0.05496,
        "mean_cos_g": -0.0385,
        "pcgrad_trigger_pct": 68.3,
        "mean_eff_ratio": 0.4,
        "dw_vs_A1_early_pct": 11.86,
        "final_sft": 0.06117
      },
      "redacbench": {
        "init_clsi_F": 0.77197,
        "final_clsi_F": 0.60449,
        "init_clsi_K": 0.08188,
        "final_clsi_K": 0.11178,
        "init_clsi_U": 0.22455,
        "final_clsi_U": 0.18341,
        "mean_cos_g": -0.0062,
        "pcgrad_trigger_pct": 53.4,
        "mean_eff_ratio": 0.393,
        "dw_vs_A1_early_pct": 12.63,
        "final_sft": 0.15051
      }
    }
  }
}
```
