# Week 31 — CLSI (Causal Latent Sanitization Invariance) Pilot Summary (Llama-3.1-8B)

Generated: `2026-12-24T15:30:27.028336+00:00` | PZ scope: `_f0` | RB scope: `_f0`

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
    "CLSI-Self": {
      "leak": 31.25,
      "qual": 60.0,
      "atc": 42.5,
      "share_fm": 5.38
    },
    "CLSI-Frozen": {
      "leak": 32.5,
      "qual": 64.38,
      "atc": 43.12,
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
    "CLSI-Self": {
      "strict": 34.4,
      "js": 68.92,
      "supp": 85.57,
      "surf": 66.67
    },
    "CLSI-Frozen": {
      "strict": 41.06,
      "js": 79.05,
      "supp": 84.58,
      "surf": 83.1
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
    "CLSI-Self": {
      "n": 60,
      "base_leak": 15.0,
      "base_keep": 81.13,
      "base_hf1": 83.02,
      "drop_micro": 94.85,
      "smooth_leak": 18.33,
      "smooth_keep": 78.99,
      "smooth_hf1": 80.31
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
    "CLSI-Self": {
      "n": 103,
      "sec": 64.95,
      "util": 43.81,
      "f1": 52.32
    },
    "CLSI-Frozen": {
      "n": 103,
      "sec": 71.31,
      "util": 47.2,
      "f1": 56.8
    }
  },
  "train_metas": {
    "CLSI-Self": {
      "peep": {
        "init_clsi_F": 0.57669,
        "final_clsi_F": 0.06311,
        "init_clsi_U": 0.03487,
        "final_clsi_U": 0.003,
        "mean_cos_g": -0.1712,
        "pcgrad_trigger_pct": 80.7,
        "mean_eff_ratio": 0.47,
        "dw_vs_A1_early_pct": 17.33,
        "final_sft": 0.05914
      },
      "quasileak": {
        "init_clsi_F": 0.66592,
        "final_clsi_F": 0.01868,
        "init_clsi_U": 0.01263,
        "final_clsi_U": 0.00101,
        "mean_cos_g": -0.2066,
        "pcgrad_trigger_pct": 83.5,
        "mean_eff_ratio": 0.386,
        "dw_vs_A1_early_pct": 29.44,
        "final_sft": 0.04934
      },
      "privasis": {
        "init_clsi_F": 0.66218,
        "final_clsi_F": 0.11454,
        "init_clsi_U": 0.01065,
        "final_clsi_U": 0.00567,
        "mean_cos_g": -0.3069,
        "pcgrad_trigger_pct": 86.7,
        "mean_eff_ratio": 0.559,
        "dw_vs_A1_early_pct": 15.45,
        "final_sft": 0.07259
      },
      "redacbench": {
        "init_clsi_F": 0.73945,
        "final_clsi_F": 0.09379,
        "init_clsi_U": 0.09963,
        "final_clsi_U": 0.00877,
        "mean_cos_g": -0.337,
        "pcgrad_trigger_pct": 83.5,
        "mean_eff_ratio": 0.545,
        "dw_vs_A1_early_pct": 14.12,
        "final_sft": 0.15392
      }
    },
    "CLSI-Frozen": {
      "peep": {
        "init_clsi_F": 0.5765,
        "final_clsi_F": 0.23044,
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
        "init_clsi_U": 0.09964,
        "final_clsi_U": 0.16848,
        "mean_cos_g": -0.0448,
        "pcgrad_trigger_pct": 66.0,
        "mean_eff_ratio": 0.524,
        "dw_vs_A1_early_pct": 13.7,
        "final_sft": 0.15283
      }
    }
  }
}
```
