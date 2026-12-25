# Week 31 — iso_clsi_p4_summary Summary (Llama-3.1-8B)

Generated: `2026-12-24T22:01:00.676634+00:00` | PZ scope: `_f0` | RB scope: `_f0`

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
    "Tri-CLSI-Ann": {
      "leak": 30.0,
      "qual": 60.62,
      "atc": 43.12,
      "share_fm": 5.83
    },
    "Iso-CLSI": {
      "leak": 26.25,
      "qual": 59.38,
      "atc": 44.38,
      "share_fm": 5.38
    },
    "Iso-Tri-CLSI": {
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
    "Tri-CLSI": {
      "strict": 48.62,
      "js": 84.12,
      "supp": 91.54,
      "surf": 84.98
    },
    "Tri-CLSI-Ann": {
      "strict": 49.54,
      "js": 84.8,
      "supp": 90.55,
      "surf": 86.85
    },
    "Iso-CLSI": {
      "strict": 53.67,
      "js": 85.81,
      "supp": 91.54,
      "surf": 87.32
    },
    "Iso-Tri-CLSI": {
      "strict": 54.59,
      "js": 87.5,
      "supp": 91.04,
      "surf": 89.67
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
    "Iso-CLSI": {
      "n": 60,
      "base_leak": 20.0,
      "base_keep": 82.5,
      "base_hf1": 81.23,
      "drop_micro": 96.32,
      "smooth_leak": 18.33,
      "smooth_keep": 79.58,
      "smooth_hf1": 80.61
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
    "Tri-CLSI-Ann": {
      "n": 103,
      "sec": 64.28,
      "util": 49.67,
      "f1": 56.04
    },
    "Iso-CLSI": {
      "n": 103,
      "sec": 61.3,
      "util": 47.2,
      "f1": 53.33
    },
    "Iso-Tri-CLSI": {
      "n": 103,
      "sec": 63.19,
      "util": 49.67,
      "f1": 55.62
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
    "Iso-CLSI": {
      "peep": {
        "init_clsi_F": 0.00539,
        "final_clsi_F": 0.00749,
        "init_clsi_K": 0.00042,
        "final_clsi_K": 0.00344,
        "init_clsi_U": 0.00065,
        "final_clsi_U": 0.00155,
        "mean_cos_g": -0.0017,
        "pcgrad_trigger_pct": 52.0,
        "mean_eff_ratio": 0.199,
        "dw_vs_A1_early_pct": 8.69,
        "final_sft": 0.0339
      },
      "quasileak": {
        "init_clsi_F": 0.02004,
        "final_clsi_F": 0.00829,
        "init_clsi_K": 0.00075,
        "final_clsi_K": 0.00158,
        "init_clsi_U": 0.001,
        "final_clsi_U": 0.00104,
        "mean_cos_g": 0.1033,
        "pcgrad_trigger_pct": 11.0,
        "mean_eff_ratio": 0.2,
        "dw_vs_A1_early_pct": 15.9,
        "final_sft": 0.01797
      },
      "privasis": {
        "init_clsi_F": 0.03148,
        "final_clsi_F": 0.03008,
        "init_clsi_K": 0.00183,
        "final_clsi_K": 0.00366,
        "init_clsi_U": 0.00122,
        "final_clsi_U": 0.00395,
        "mean_cos_g": 0.0163,
        "pcgrad_trigger_pct": 44.2,
        "mean_eff_ratio": 0.201,
        "dw_vs_A1_early_pct": 7.7,
        "final_sft": 0.05875
      },
      "redacbench": {
        "init_clsi_F": 0.07488,
        "final_clsi_F": 0.06404,
        "init_clsi_K": 0.00736,
        "final_clsi_K": 0.0105,
        "init_clsi_U": 0.01181,
        "final_clsi_U": 0.0092,
        "mean_cos_g": 0.0111,
        "pcgrad_trigger_pct": 42.7,
        "mean_eff_ratio": 0.201,
        "dw_vs_A1_early_pct": 6.77,
        "final_sft": 0.13503
      }
    },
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
    }
  }
}
```
