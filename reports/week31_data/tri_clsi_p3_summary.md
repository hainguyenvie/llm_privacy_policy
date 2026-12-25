# Week 31 — tri_clsi_p3_summary Summary (Llama-3.1-8B)

Generated: `2026-12-24T19:33:46.345006+00:00` | PZ scope: `_f0` | RB scope: `_f0`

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
    "Tri-CLSI-CF": {
      "leak": 31.25,
      "qual": 62.5,
      "atc": 45.62,
      "share_fm": 7.17
    },
    "Tri-CLSI-Ann": {
      "leak": 30.0,
      "qual": 60.62,
      "atc": 43.12,
      "share_fm": 5.83
    },
    "Tri-CLSI-Full": {
      "leak": 21.25,
      "qual": 51.25,
      "atc": 42.5,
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
    },
    "Tri-CLSI-Ann": {
      "strict": 49.54,
      "js": 84.8,
      "supp": 90.55,
      "surf": 86.85
    },
    "Tri-CLSI-Full": {
      "strict": 52.29,
      "js": 80.74,
      "supp": 94.03,
      "surf": 77.93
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
    "Tri-CLSI-CF": {
      "n": 60,
      "base_leak": 18.33,
      "base_keep": 84.94,
      "base_hf1": 83.27,
      "drop_micro": 96.32,
      "smooth_leak": 16.67,
      "smooth_keep": 81.25,
      "smooth_hf1": 82.28
    },
    "Tri-CLSI-Ann": {
      "n": 60,
      "base_leak": 15.0,
      "base_keep": 85.0,
      "base_hf1": 85.0,
      "drop_micro": 96.32,
      "smooth_leak": 18.33,
      "smooth_keep": 82.92,
      "smooth_hf1": 82.29
    },
    "Tri-CLSI-Full": {
      "n": 60,
      "base_leak": 13.33,
      "base_keep": 84.05,
      "base_hf1": 85.34,
      "drop_micro": 97.06,
      "smooth_leak": 16.67,
      "smooth_keep": 79.17,
      "smooth_hf1": 81.2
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
    "Tri-CLSI-CF": {
      "n": 103,
      "sec": 68.88,
      "util": 46.02,
      "f1": 55.18
    },
    "Tri-CLSI-Ann": {
      "n": 103,
      "sec": 64.28,
      "util": 49.67,
      "f1": 56.04
    },
    "Tri-CLSI-Full": {
      "n": 103,
      "sec": 91.47,
      "util": 12.65,
      "f1": 22.22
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
    },
    "Tri-CLSI-Ann": {
      "peep": {
        "init_clsi_F": 0.61139,
        "final_clsi_F": 0.46129,
        "init_clsi_K": 0.01089,
        "final_clsi_K": 0.05118,
        "init_clsi_U": 0.03097,
        "final_clsi_U": 0.03922,
        "mean_cos_g": 0.0076,
        "pcgrad_trigger_pct": 47.3,
        "mean_eff_ratio": 0.218,
        "dw_vs_A1_early_pct": 13.0,
        "final_sft": 0.0395
      },
      "quasileak": {
        "init_clsi_F": 0.69451,
        "final_clsi_F": 0.45267,
        "init_clsi_K": 0.00726,
        "final_clsi_K": 0.06363,
        "init_clsi_U": 0.01086,
        "final_clsi_U": 0.03929,
        "mean_cos_g": 0.1778,
        "pcgrad_trigger_pct": 11.2,
        "mean_eff_ratio": 0.222,
        "dw_vs_A1_early_pct": 22.58,
        "final_sft": 0.02436
      },
      "privasis": {
        "init_clsi_F": 0.69498,
        "final_clsi_F": 0.60048,
        "init_clsi_K": 0.02313,
        "final_clsi_K": 0.04099,
        "init_clsi_U": 0.0103,
        "final_clsi_U": 0.03887,
        "mean_cos_g": 0.0034,
        "pcgrad_trigger_pct": 46.7,
        "mean_eff_ratio": 0.225,
        "dw_vs_A1_early_pct": 9.72,
        "final_sft": 0.05812
      },
      "redacbench": {
        "init_clsi_F": 0.77197,
        "final_clsi_F": 0.67773,
        "init_clsi_K": 0.08188,
        "final_clsi_K": 0.09032,
        "init_clsi_U": 0.22458,
        "final_clsi_U": 0.18688,
        "mean_cos_g": -0.0135,
        "pcgrad_trigger_pct": 58.3,
        "mean_eff_ratio": 0.214,
        "dw_vs_A1_early_pct": 10.23,
        "final_sft": 0.14535
      }
    },
    "Tri-CLSI-Full": {
      "peep": {
        "init_clsi_F": 0.61138,
        "final_clsi_F": 0.45451,
        "init_clsi_K": 0.01086,
        "final_clsi_K": 0.05233,
        "init_clsi_U": 0.031,
        "final_clsi_U": 0.04121,
        "mean_cos_g": 0.0074,
        "pcgrad_trigger_pct": 50.0,
        "mean_eff_ratio": 0.212,
        "dw_vs_A1_early_pct": 13.43,
        "final_sft": 0.04264
      },
      "quasileak": {
        "init_clsi_F": 0.69457,
        "final_clsi_F": 0.44736,
        "init_clsi_K": 0.00723,
        "final_clsi_K": 0.06391,
        "init_clsi_U": 0.01084,
        "final_clsi_U": 0.04138,
        "mean_cos_g": 0.1708,
        "pcgrad_trigger_pct": 10.2,
        "mean_eff_ratio": 0.214,
        "dw_vs_A1_early_pct": 23.73,
        "final_sft": 0.0278
      },
      "privasis": {
        "init_clsi_F": 0.69495,
        "final_clsi_F": 0.59835,
        "init_clsi_K": 0.02284,
        "final_clsi_K": 0.04043,
        "init_clsi_U": 0.01026,
        "final_clsi_U": 0.03871,
        "mean_cos_g": -0.003,
        "pcgrad_trigger_pct": 55.0,
        "mean_eff_ratio": 0.224,
        "dw_vs_A1_early_pct": 10.17,
        "final_sft": 0.05826
      },
      "redacbench": {
        "init_clsi_F": 0.77199,
        "final_clsi_F": 0.68003,
        "init_clsi_K": 0.08188,
        "final_clsi_K": 0.09094,
        "init_clsi_U": 0.22453,
        "final_clsi_U": 0.18821,
        "mean_cos_g": -0.0154,
        "pcgrad_trigger_pct": 62.1,
        "mean_eff_ratio": 0.205,
        "dw_vs_A1_early_pct": 11.01,
        "final_sft": 0.14796
      }
    }
  }
}
```
