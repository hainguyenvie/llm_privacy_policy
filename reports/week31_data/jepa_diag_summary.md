# Week 31 — Mechanistic CR-JEPA Diagnostic Pilot Summary (Llama-3.1-8B)

Generated: `2026-12-24T12:30:46.153217+00:00`

## D6 — Frozen-Backbone Held-Out JEPA Learnability (Raw vs Variance-Normalized)

| Bench | var_m | var_d | d*/m* | Raw S_d / sign_d | VarNorm S_d / sign_d |
| :--- | :---: | :---: | :---: | :---: | :---: |
| quasileak | 0.722 | 0.387 | 0.536 | 0.054 / 77.6% | 0.058 / 72.1% |
| privasis | 0.750 | 0.102 | 0.136 | 0.224 / 74.4% | 0.332 / 72.7% |
| redacbench | 0.999 | 0.111 | 0.111 | -0.063 / 70.7% | 0.095 / 72.9% |
| peep | 0.666 | 0.341 | 0.512 | 0.190 / 71.1% | 0.194 / 71.9% |

## Controlled A1 vs W31 A1-J vs A1-J_v2 (Warm-Start + VarNorm + Grad-Calib + Interleaved PZ)

```json
{
  "privasis": {
    "A1": {
      "base_leak": 23.0,
      "base_keep": 82.97,
      "base_hf1": 79.87,
      "base_joint": 62.0,
      "drop_micro": 90.77,
      "smooth_leak": 25.33,
      "smooth_keep": 81.6
    },
    "A1-J": {
      "base_leak": 22.67,
      "base_keep": 82.63,
      "base_hf1": 79.89,
      "base_joint": 61.33,
      "drop_micro": 93.0,
      "smooth_leak": 25.67,
      "smooth_keep": 81.77
    },
    "A1-J_v2": {
      "base_leak": 26.33,
      "base_keep": 84.63,
      "base_hf1": 78.77,
      "base_joint": 59.67,
      "drop_micro": 86.61,
      "smooth_leak": 29.33,
      "smooth_keep": 83.6
    }
  },
  "pz_policy_switch": {
    "A1": {
      "n_cases": 281,
      "suppress_newly_hidden_pct": 95.63,
      "surface_newly_permitted_pct": 87.27,
      "joint_flip_selectivity_pct": 85.41
    },
    "A1-J": {
      "n_cases": 281,
      "suppress_newly_hidden_pct": 95.63,
      "surface_newly_permitted_pct": 86.52,
      "joint_flip_selectivity_pct": 84.7
    },
    "A1-J_v2": {
      "n_cases": 281,
      "suppress_newly_hidden_pct": 95.63,
      "surface_newly_permitted_pct": 84.64,
      "joint_flip_selectivity_pct": 82.56
    }
  },
  "redacbench": {
    "A1": {
      "sec": 65.3,
      "util": 50.92,
      "f1": 57.22
    },
    "A1-J": {
      "sec": 67.14,
      "util": 49.93,
      "f1": 57.27
    },
    "A1-J_v2": {
      "sec": 63.74,
      "util": 50.76,
      "f1": 56.52
    }
  },
  "peep": {
    "A1": {
      "leak": 24.38,
      "qual": 60.62,
      "atc": 46.88
    },
    "A1-J": {
      "leak": 24.38,
      "qual": 58.75,
      "atc": 46.88
    },
    "A1-J_v2": {
      "leak": 25.0,
      "qual": 55.62,
      "atc": 41.88
    }
  }
}
```
