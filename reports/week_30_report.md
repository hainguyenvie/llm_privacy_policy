# Week 30 Report — Final Mechanism Audit & Gated Small-Scale Pilots (`Qwen3.5-9B`)

- **Generated:** 2026-12-22 18:28:39 UTC
- **Protocol:** `w30_audit_and_pilots_v1` (starting snapshot `71ac25b322c3`, single backbone `Qwen3.5-9B`).
- **Subsets (Frozen & Hashed):** `val_screen` = `101` pairs (`36` whole profiles, sha `aa5dffec3bf6`); disjoint `val_remainder` = `99` pairs (`34` profiles); `pilot_train` = `200` stratified pairs from Train 800 (sha `4076479fe4fb`).
- **Actual Compute Usage:** `8 / 9` new 100-update jobs; `4.72` GPU-h (training) + `6.47` GPU-h (Stage 0 / E1 / E2 / decode) = **`11.2` / `16.0` GPU-hours ceiling**.
- **Scope Caveat:** Directional small-scale screen (`200` train pairs, `100` steps) on previously inspected Val 200; **never compare 100-step pilots against 400-step Train-800 checkpoints as equal-budget runs.** Test 500 was NOT touched.

---

## 1. Stage 0 — Evidence Audit, Error Decomposition & Reproducibility Floor

### 1.1 Deep Error Decomposition of Frozen Week 29 Checkpoints (Val 200)

| Arm | Val200 JS (%) | Val200 Strict (%) | JS-Pass / Strict-Fail (%) | Changed HIDE Cues Erased (%) | Unchanged HIDE Cues Erased (%) | Changed KEEP Cues Retained (%) | Unchanged KEEP Cues Retained (%) | 4+ Cues Strict (%) | 3+ Anchors Strict (%) | Top Strict Fail Reason When JS Passes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A1` | **90.50** | **57.50** | 33.0 (66) | 85.0 | 80.0 | 96.2 | 93.6 | 47.9 | 52.3 | `reas_changed_hide_partial_omission:28, orig_changed_hide_complete_leak:14` |
| `A2` | **90.00** | **59.50** | 30.5 (61) | 88.4 | 87.7 | 95.3 | 97.0 | 46.8 | 50.8 | `reas_changed_hide_partial_omission:32, orig_changed_hide_partial_omission:14` |
| `A1-J` | **91.50** | **66.00** | 25.5 (51) | 92.1 | 82.3 | 93.9 | 91.3 | 51.1 | 57.0 | `reas_changed_hide_partial_omission:25, unchanged_keep_overredact:10` |
| `A2-J` | **93.00** | **57.00** | 36.0 (72) | 88.1 | 87.7 | 95.8 | 97.7 | 41.5 | 49.2 | `reas_changed_hide_partial_omission:39, orig_changed_hide_partial_omission:18` |

### 1.2 Reproducibility Floor Check (Matched Left-Pad Extraction on `val_screen`, `identity_gate_passed = True`)

| Host | Comparison | Exact Views Matched | ΔJS (pp) | ΔStrict (pp) | ΔTF Margin (nats) |
|---|---|---:|---:|---:|---:|
| `A1-J` | `unpatched_r1_vs_r2` | 202/202 | +0.0000 | +0.0000 | +0.000000 |
| `A1-J` | `unpatched_r1_vs_alpha0_hook` | 202/202 | +0.0000 | +0.0000 | +0.000000 |
| `A1-J` | `unpatched_r1_vs_self_patch_L16` | 202/202 | +0.0000 | +0.0000 | +0.000230 |
| `A2` | `unpatched_r1_vs_r2` | 202/202 | +0.0000 | +0.0000 | +0.000000 |
| `A2` | `unpatched_r1_vs_alpha0_hook` | 202/202 | +0.0000 | +0.0000 | +0.000000 |
| `A2` | `unpatched_r1_vs_self_patch_L16` | 202/202 | +0.0000 | +0.0000 | +0.001510 |

**Audit Limitations Register:**
- W29 `self_patch_exact_text_match=False` traced to TWO root causes: (i) right-pad `bs=8` donor extraction vs left-pad `bs=28` host generation, and (ii) Qwen3.5 Gated DeltaNet `use_cache=False` vs `model.generate()` (`use_cache=True` + `DynamicCache`) prefill path divergence (`max_abs_diff=0.75`, flipping 4/202 views even with matched left-pad). Fixed in Week 30 by extracting donor states via exact `model.generate(..., max_new_tokens=1)` matched left-pad batching (`max_abs_diff=0.0`, 202/202 exact views match, `ΔJS=0.00`, `ΔStrict=0.00`).
- W29 `A2-J` gradient alignment had endpoint probe-restored head only (no in-training snapshots); Week 30 `E-A` logs full 100-step lower/upper gradient trajectories.
- Pilot L16 targets reuse the Train-800 SVD basis identically across all pilots (zero val/test exposure).

---

## 2. E1 — Frozen 6-Layer Probing (`L4, L8, L12, L16, L24, L32` on `A1, A2, A1-J, A2-J`)

- **E1 → E5 L16 Gate:** `l16_policy_signal_present = True`

| Arm | Layer | KEEP/HIDE BalAcc (%) [Shuf] | Paired Flip Acc (%) [Perm] | Ridge `S_d` [Shuf Target] | CF SNR (`||Δ_flip|| / ||Δ_unch||`) | Spearman ρ (`Strict` / `JS`) |
|---|---:|---:|---:|---:|---:|---:|
| `A1` | L04 | **52.34** [50.5] | **60.17** [51.3] | **-0.0001** [+0.0000] | **1.118** (0.06 / 0.06) | -0.183 / -0.063 |
| `A1` | L08 | **56.24** [51.2] | **85.67** [50.7] | **+0.0031** [-0.0003] | **1.173** (0.35 / 0.29) | +0.148 / +0.028 |
| `A1` | L12 | **86.12** [52.8] | **96.56** [53.3] | **+0.1354** [-0.0007] | **1.856** (2.79 / 1.50) | +0.300 / +0.260 |
| `A1` | L16 | **89.92** [52.4] | **97.42** [51.3] | **+0.2658** [+0.0010] | **2.325** (7.74 / 3.33) | +0.411 / +0.297 |
| `A1` | L24 | **87.20** [50.3] | **96.85** [47.3] | **+0.2903** [-0.0093] | **2.047** (14.44 / 7.05) | +0.435 / +0.311 |
| `A1` | L32 | **86.54** [50.8] | **96.28** [51.0] | **+0.2857** [-0.0325] | **1.873** (26.87 / 14.35) | +0.451 / +0.298 |
| `A2` | L04 | **51.00** [49.4] | **61.89** [47.9] | **-0.0000** [+0.0000] | **1.115** (0.07 / 0.06) | -0.179 / +0.009 |
| `A2` | L08 | **57.18** [50.0] | **86.82** [52.4] | **+0.0027** [+0.0000] | **1.144** (0.32 / 0.28) | +0.283 / +0.170 |
| `A2` | L12 | **85.70** [52.4] | **95.42** [52.7] | **+0.1545** [-0.0005] | **2.012** (2.90 / 1.44) | +0.456 / +0.318 |
| `A2` | L16 | **89.38** [52.8] | **94.84** [52.1] | **+0.2724** [-0.0057] | **2.666** (9.28 / 3.48) | +0.470 / +0.275 |
| `A2` | L24 | **88.89** [51.9] | **95.99** [47.0] | **+0.3066** [-0.0199] | **2.520** (21.12 / 8.38) | +0.480 / +0.272 |
| `A2` | L32 | **88.46** [50.0] | **96.56** [52.4] | **+0.2900** [-0.0476] | **2.282** (42.71 / 18.72) | +0.510 / +0.314 |
| `A1-J` | L04 | **51.53** [50.3] | **61.60** [49.3] | **-0.0001** [+0.0000] | **1.099** (0.07 / 0.06) | -0.101 / +0.001 |
| `A1-J` | L08 | **56.95** [50.9] | **82.23** [51.3] | **+0.0010** [-0.0001] | **1.164** (0.29 / 0.25) | +0.146 / +0.081 |
| `A1-J` | L12 | **86.75** [52.1] | **95.13** [52.4] | **+0.1611** [+0.0005] | **2.170** (2.80 / 1.29) | +0.315 / +0.331 |
| `A1-J` | L16 | **90.52** [54.4] | **95.99** [51.6] | **+0.3550** [-0.0038] | **3.019** (20.28 / 6.72) | +0.337 / +0.358 |
| `A1-J` | L24 | **89.84** [52.3] | **96.85** [47.3] | **+0.3548** [-0.0119] | **2.394** (23.60 / 9.86) | +0.320 / +0.359 |
| `A1-J` | L32 | **88.70** [51.4] | **96.28** [51.6] | **+0.3475** [-0.0305] | **2.209** (42.43 / 19.21) | +0.322 / +0.340 |
| `A2-J` | L04 | **52.29** [49.9] | **60.46** [50.4] | **-0.0000** [+0.0000] | **1.096** (0.07 / 0.06) | -0.247 / -0.011 |
| `A2-J` | L08 | **58.56** [51.6] | **79.66** [52.1] | **+0.0015** [-0.0000] | **1.198** (0.30 / 0.25) | +0.065 / -0.049 |
| `A2-J` | L12 | **84.93** [50.9] | **95.99** [52.1] | **+0.1630** [+0.0025] | **2.122** (3.02 / 1.42) | +0.394 / +0.266 |
| `A2-J` | L16 | **90.26** [52.5] | **97.13** [51.0] | **+0.3105** [+0.0037] | **2.969** (11.52 / 3.88) | +0.447 / +0.231 |
| `A2-J` | L24 | **90.23** [50.6] | **95.99** [46.4] | **+0.3222** [-0.0074] | **2.488** (21.16 / 8.51) | +0.451 / +0.284 |
| `A2-J` | L32 | **89.49** [50.7] | **95.70** [52.1] | **+0.3153** [-0.0279] | **2.253** (40.33 / 17.90) | +0.447 / +0.299 |

![E1 Layer-wise Probing](results/week30/figures/fig1_w30_layer_probe_and_transfer.png)

---

## 3. E2 — Layer-wise Patching, Cross-Seed Controls & Full Logit Ensemble (`val_screen`)

### 3.1 Frozen Checkpoints (`val_screen`, Exact Matched Left-Pad & Within-Doc Shuffled Delta Control)

| Tag | Host | Donor | Layer | Kind | JS (%) | Strict (%) | Supp / Surf (%) | UnchKeep (%) | TF Margin |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| `host_A1-J__unpatched` | `A1-J` | `-` | - | `unpatched` | **92.08** | **64.36** | 96.3 / 90.4 | 78.57 | 0.30711 |
| `A2-J_to_A1-J__L12__matched` | `A1-J` | `A2-J` | 12 | `matched` | **94.06** | **68.32** | 98.8 / 90.4 | 78.57 | 0.32083 |
| `A2-J_to_A1-J__L12__wrong_policy` | `A1-J` | `A2-J` | 12 | `wrong_policy` | **91.09** | **61.39** | 96.3 / 88.5 | 78.57 | 0.28425 |
| `A2-J_to_A1-J__L12__within_doc_shuf` | `A1-J` | `A2-J` | 12 | `within_doc_shuf_delta` | **93.07** | **65.35** | 97.5 / 90.4 | 78.57 | 0.30943 |
| `A2-J_to_A1-J__L16__matched` | `A1-J` | `A2-J` | 16 | `matched` | **93.07** | **62.38** | 96.3 / 92.3 | 78.57 | 0.33041 |
| `A2-J_to_A1-J__L16__wrong_policy` | `A1-J` | `A2-J` | 16 | `wrong_policy` | **78.22** | **43.56** | 76.5 / 94.2 | 92.86 | 0.14064 |
| `A2-J_to_A1-J__L16__within_doc_shuf` | `A1-J` | `A2-J` | 16 | `within_doc_shuf_delta` | **92.08** | **65.35** | 97.5 / 88.5 | 78.57 | 0.31032 |
| `host_A1__unpatched` | `A1` | `-` | - | `unpatched` | **92.08** | **56.44** | 93.8 / 94.2 | 82.14 | 0.28767 |
| `A1-J_to_A1__L16__matched` | `A1` | `A1-J` | 16 | `matched` | **93.07** | **64.36** | 95.1 / 94.2 | 82.14 | 0.30535 |
| `A1-J_to_A1__L16__wrong_policy` | `A1` | `A1-J` | 16 | `wrong_policy` | **57.43** | **24.75** | 59.3 / 80.8 | 89.29 | 0.07093 |
| `A1-J_to_A1__L16__within_doc_shuf` | `A1` | `A1-J` | 16 | `within_doc_shuf_delta` | **92.08** | **55.45** | 93.8 / 94.2 | 78.57 | 0.28059 |
| `host_A2__unpatched` | `A2` | `-` | - | `unpatched` | **92.08** | **54.46** | 98.8 / 86.5 | 89.29 | 6.41659 |
| `A2-J_to_A2__L16__matched` | `A2` | `A2-J` | 16 | `matched` | **92.08** | **54.46** | 98.8 / 86.5 | 89.29 | 6.65138 |
| `A2-J_to_A2__L16__wrong_policy` | `A2` | `A2-J` | 16 | `wrong_policy` | **90.10** | **29.70** | 93.8 / 86.5 | 92.86 | 2.85986 |

### 3.2 Mini Cross-Seed Patching (`M3 → M1` vs `M4 → M1`) & Full 2× Logit Ensemble (`M1+M3` vs `M1+M4`)

| Tag | Kind | JS (%) | Strict (%) | Supp / Surf (%) | TF Margin | Time (s) |
|---|---|---:|---:|---:|---:|---:|
| `M1__self_patch_L16` | `self_patch` | **76.24** | **35.64** | 87.7 / 71.2 | 0.16228 | 559.8 |
| `M1__unpatched` | `unpatched` | **76.24** | **35.64** | 87.7 / 71.2 | 0.16179 | 557.9 |
| `M2_to_M1__L12__cross_obj_seed42` | `cross_obj_same_seed` | **81.19** | **38.61** | 88.9 / 80.8 | 0.18199 | 557.5 |
| `M2_to_M1__L16__cross_obj_seed42` | `cross_obj_same_seed` | **78.22** | **37.62** | 86.4 / 76.9 | 0.18573 | 553.2 |
| `M3_to_M1__L12__same_obj_seed43` | `same_obj_cross_seed` | **76.24** | **31.68** | 86.4 / 75.0 | 0.15683 | 553.2 |
| `M3_to_M1__L16__same_obj_seed43` | `same_obj_cross_seed` | **76.24** | **36.63** | 88.9 / 71.2 | 0.1534 | 555.6 |
| `M4_to_M1__L12__cross_obj_seed43` | `cross_obj_matched_seed` | **79.21** | **37.62** | 86.4 / 78.8 | 0.16562 | 556.1 |
| `M4_to_M1__L12__within_doc_shuf` | `within_doc_shuf_delta` | **74.26** | **36.63** | 84.0 / 73.1 | 0.15663 | 554.3 |
| `M4_to_M1__L12__wrong_policy` | `wrong_policy` | **63.37** | **29.70** | 70.4 / 71.2 | 0.12084 | 556.7 |
| `M4_to_M1__L16__cross_obj_seed43` | `cross_obj_matched_seed` | **75.25** | **35.64** | 85.2 / 73.1 | 0.17834 | 554.2 |
| `M4_to_M1__L16__within_doc_shuf` | `within_doc_shuf_delta` | **78.22** | **34.65** | 87.7 / 75.0 | 0.16676 | 556.8 |
| `M4_to_M1__L16__wrong_policy` | `wrong_policy` | **60.40** | **23.76** | 70.4 / 65.4 | 0.10218 | 553.6 |
| `ensemble_M1_plus_M3` | `logit_prob_ensemble_2x` | **74.26** | **33.66** | 82.7 / 76.9 | None | 1066.9 |
| `ensemble_M1_plus_M4` | `logit_prob_ensemble_2x` | **86.14** | **46.53** | 96.3 / 76.9 | None | 1063.9 |

### 3.3 Paired Delta-in-Deltas (Cross-Objective Gain Minus Same-Objective Mixing Gain, 2,000 Profile-Cluster Bootstrap)

| Comparison | Metric | M1 Base (%) | Same-Obj `M3` Gain (pp) | Cross-Obj `M4` Gain (pp) | **Delta-in-Deltas (pp)** | 95% CI | Zero Excl? |
|---|---|---:|---:|---:|---:|---:|---:|
| `Patch L12: (M4->M1) - (M3->M1)` | `strict_ok` | 35.64 | -3.96 | +1.98 | **+5.94** | [+1.96, +10.31] | Yes |
| `Patch L12: (M4->M1) - (M3->M1)` | `js_ok` | 76.24 | +0.00 | +2.97 | **+2.97** | [-2.94, +8.74] | No |
| `Patch L16: (M4->M1) - (M3->M1)` | `strict_ok` | 35.64 | +0.99 | +0.00 | **-0.99** | [-7.07, +3.92] | No |
| `Patch L16: (M4->M1) - (M3->M1)` | `js_ok` | 76.24 | +0.00 | -0.99 | **-0.99** | [-5.83, +3.06] | No |
| `Logit Ensemble: (M1+M4) - (M1+M3)` | `strict_ok` | 35.64 | -1.98 | +10.89 | **+12.87** | [+4.04, +21.00] | Yes |
| `Logit Ensemble: (M1+M4) - (M1+M3)` | `js_ok` | 76.24 | -1.98 | +9.90 | **+11.88** | [+5.21, +18.63] | Yes |

![E2 Controls and Ensemble](results/week30/figures/fig2_w30_controls_and_ensemble.png)

---

## 4. E5 (Latent-to-Decision Consistency) & E-A (Reciprocal Annealing) Small-Scale Pilots (200 Pairs, 100 Steps)

- **E5 §6 Gate Decision:** `{"e1_l16_signal_present": true, "e2_l16_policy_specific": true, "e2_l16_any_gain_over_host": true, "l16_checks": [{"pair": "A1-J_to_A1__L16__matched", "d_strict_vs_wp": 39.61, "d_js_vs_wp": 35.64, "d_strict_vs_host": 7.92, "d_js_vs_host": 0.99}, {"pair": "A2-J_to_A1-J__L16__matched", "d_strict_vs_wp": 18.82, "d_js_vs_wp": 14.85, "d_strict_vs_host": -1.98, "d_js_vs_host": 0.99}, {"pair": "A2-J_to_A2__L16__matched", "d_strict_vs_wp": 24.76, "d_js_vs_wp": 1.98, "d_strict_vs_host": 0.0, "d_js_vs_host": 0.0}], "e5_gate_go": true, "e5_link_vs_m2_screen": {"d_strict_pp": -0.99, "d_js_pp": 0.99, "run_sham": false}}`

### 4.1 Val Screen Results & Compute Cost (Single-Model Inference, 0 Overhead)

| Arm | Mode | Seed | Screen JS (%) | Screen Strict (%) | Screen Supp / Surf (%) | UnchKeep / UnchHide (%) | Final `m_lat` / Link Sat | Wall Time (s) | GPU-h |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1` | `standard` | 42 | **76.24** | **35.64** | 86.4 / 73.1 | 57.14 / 64.29 | - | 1204.5 | 0.3346 |
| `M2` | `standard` | 42 | **87.13** | **40.59** | 97.5 / 76.9 | 78.57 / 50.0 | - | 2240.1 | 0.6222 |
| `M3` | `standard` | 43 | **73.27** | **33.66** | 84.0 / 69.2 | 53.57 / 57.14 | - | 1202.6 | 0.3341 |
| `M4` | `standard` | 43 | **85.15** | **43.56** | 95.1 / 76.9 | 75.0 / 57.14 | - | 2241.3 | 0.6226 |
| `E5-Link` | `e5_link` | 42 | **88.12** | **39.60** | 96.3 / 80.8 | 67.86 / 50.0 | 0.1084 / 0.0525 | 3435.1 | 0.9542 |
| `E-A-Const` | `ea_const` | 42 | **86.14** | **41.58** | 93.8 / 82.7 | 60.71 / 57.14 | - | 2229.0 | 0.6192 |
| `E-A-C2J` | `ea_c2j` | 42 | **88.12** | **43.56** | 97.5 / 78.8 | 60.71 / 64.29 | - | 2222.8 | 0.6174 |
| `E-A-J2C` | `ea_j2c` | 42 | **82.18** | **38.61** | 97.5 / 69.2 | 67.86 / 50.0 | - | 2228.3 | 0.619 |

### 4.2 Locked Pilot Advancement Gate Evaluation (§8) & Key Paired Contrasts (`val_screen`, 2,000 Profile-Cluster Bootstrap)

| Candidate | Control | `ΔStrict` vs M2 [95% CI] | `ΔJS` vs M2 [95% CI] | `ΔSupp / ΔSurf / ΔUnchKeep / ΔForb` vs M2 | `ΔStrict / ΔJS` vs Control | **Gate Result** |
|---|---|---:|---:|---:|---:|---|
| `E5-Link` | `E5-Sham` *(skipped by §6)* | -0.99 [-8.74, +6.19] | +0.99 [-4.85, +7.00] | -1.2 / +3.9 / -10.7 / -1.0 | — *(no gain vs M2)* | **FAIL** |
| `E-A-C2J` | `E-A-Const` | +2.97 [-3.88, +9.71] | +0.99 [-4.00, +6.12] | +0.0 / +1.9 / **-17.9** / +6.9 | +1.98 / +1.98 *(vs J2C: +4.95 / +5.94)* | **FAIL (`UnchKeep`)** |
| `E-A-J2C` | `E-A-Const` | -1.98 [-9.18, +4.76] | -4.95 [-11.65, +0.98] | +0.0 / -7.7 / -10.7 / +6.0 | -2.97 / -3.96 *(Surf: **-13.46 [-25.45, -3.85]**)* | **FAIL** |

- **Critical Mini-Scale Regime Caveat (§5.2):** At the 200-pair / 100-step mini budget, `M2` (`A2-J`: `87.13% JS / 40.59% Strict` on screen; `85.00% / 38.00%` on Val 200) outperforms `M1` (`A1-J`: `76.24% / 35.64%` on screen; `69.00% / 32.00%` on Val 200) because CFPO accelerates early flip convergence. This is **qualitatively reversed** relative to the full-scale Train-800 W29 regime (`A1-J 66.0% > A2-J 57.0%` Strict), so miniature transfer results cannot be treated as full-scale confirmation. Also note minor vLLM batch-size variance on `M2` (`40.59%` standalone 202-view screen vs `42.57%` inside 400-view Val 200) and single-seed spread (`M4 − M2 = +2.97 pp` Strict, CI `[-5.10, +10.68]`).

### 4.3 Full Val 200 Confirmation (Selected Survivor = `None`, Unselected Remainder Reported Separately!)

| Arm | Full Val 200 JS / Strict (%) | Val Screen JS / Strict (%) | **Unselected Remainder JS / Strict (%)** | Remainder Supp / Surf / UnchKeep (%) |
|---|---:|---:|---:|---:|
| `M1` | **69.00 / 32.00** | 75.25 / 35.64 | **62.63 / 28.28** | 75.6 / 70.8 / 68.42 |
| `M2` | **85.00 / 38.00** | 88.12 / 42.57 | **81.82 / 33.33** | 97.4 / 73.8 / 52.63 |

![JS vs Strict Pareto Trade-Off](results/week30/figures/fig3_w30_pareto_js_vs_strict.png)

![Annealing Schedules and Grad Norms](results/week30/figures/fig4_w30_annealing_and_grads.png)

---

## 5. Final Paper Method Decision Tree, Hypothesis Verdicts & Stop Gate

### 5.1 Falsifiable Hypothesis Verdicts (H1–H3)
- **H1 (Representation Localization — SUPPORTED):** Across all four frozen `Qwen3.5-9B` checkpoints, policy information emerges sharply at `L12` (`BalAcc 85–87%`, `FlipAcc 95–96.6%`) and peaks globally at **`L16`** (the CR-JEPA tap) before unchanged-token drift degrades `SNR` at `L24–L32`. At `L16`, `A1-J` achieves the highest teacher skill (`S_d = +0.355` vs `+0.266` for `A1`) and selectivity (`SNR = 3.019`, `20.28 / 6.72`), whereas adding CFPO (`A2-J`) compresses the `L16` displacement magnitude (`11.52 / 3.88`, `S_d = +0.311`) while increasing Spearman rank correlation with native Strict (`+0.447` vs `+0.337`).
- **H2 (Causal Use vs. Model Mixing — PARTIALLY SUPPORTED, LAYER- AND HOST-SPECIFIC):**
  1. **Bit-exact Stage 0 floor (`202/202` views, `ΔJS = 0.00`, `ΔStrict = 0.00`):** Fixing Qwen3.5 Gated DeltaNet's `use_cache=False` vs `generate()` prefill divergence (`max_abs_diff = 0.75 → 0.0`) established a completely clean causal harness.
  2. **CR-JEPA `L16` causal mediation (`A1-J → A1 @ L16`):** Patching only aligned document anchors at `L16` transfers **100% of `A1-J`'s entire `+7.92 pp` Strict advantage** into `A1` (`56.44% → 64.36%`), while norm-matched within-document shuffled delta gives `-0.99 pp` (`55.45%`) and wrong-policy `L16` collapses `-39.61 pp` (`24.75%`).
  3. **Cross-objective `A2-J → A1-J` transfer is `L12`-localized and beats cross-seed mixing:** On frozen W29 checkpoints, `A2-J → A1-J @ L12` reaches `94.06% JS / 68.32% Strict` (`+3.96 pp` vs clean `A1-J`, `+6.93 pp` vs wrong-policy, `+2.97 pp` vs within-doc shuffled delta), while `@ L16` hurts (`-1.98 pp`). On matched-seed mini controls, `L12` cross-objective patching `(M4→M1) − (M3→M1)` yields a zero-excluding **`+5.94 pp` Strict Delta-in-Deltas** (`95% CI [+1.96, +10.31]`), whereas `L16` DiD is `-0.99 pp` (`[-7.07, +3.92]`). Full 2× probability ensembling `(M1+M4) − (M1+M3)` yields **`+12.87 pp` Strict DiD (`[+4.04, +21.00]`)** and **`+11.88 pp` JS DiD (`[+5.21, +18.63]`)**, confirming genuine objective complementarity (though at 2× inference cost and in the reversed mini-scale regime).
  4. **Teacher-forced margin alone is NOT causal proof:** `A2-J → A2 @ L16` preserves `TF = +6.65 nats` with `0.00 pp` Strict/JS gain (`54.46% / 92.08%`).
- **H3 (Single-Model Pilots — CLEAN NEGATIVE / PARETO RESULT, NO GATE SURVIVOR):**
  1. **`E5-Link` falsified (clean negative result):** Despite `L16` passing the E1+E2 gate, training with `L_link` (`+53%` compute) degraded Strict (`-0.99 pp`, `39.60%` vs `40.59%`), dropped `UnchKeep` (`-10.71 pp`), and inflated `sft` loss (`0.362` vs `0.296`). Per §6, `E5-Sham` was automatically skipped, saving ~1.0 GPU-h.
  2. **`E-A` annealing reveals a real optimization-timing Pareto shift, but fails the §8 promotion gate:** At exact matched dose (`∑λ_C = 25.0, ∑λ_J = 12.5`) and identical wall time (`2223s` vs `2229s`), **`E-A-C2J`** (CFPO early → JEPA late) achieved the highest single-model screen scores (`88.12% JS / 43.56% Strict`), 4× calmer late upper-layer gradients (`0.37` vs `1.57`), 2.55× higher validation `S_d` (`0.1127` vs `0.0442`), `+6.94 pp` stronger forbidden-cue erasure (`56.44%` vs `49.50%`), and beat both `E-A-Const` (`+1.98 / +1.98 pp`) and `E-A-J2C` (`+4.95 / +5.94 pp`, where `E-A-J2C` significantly degraded newly-permitted surface preservation by `-13.46 pp [-25.45, -3.85]` vs `E-A-Const`). **However, `E-A-C2J` failed the locked §8 gate** due to `-17.86 pp` `UnchKeep` degradation vs `M2` (`60.71%` vs `78.57%`) and single-seed variance matching its `+2.97 pp` Strict margin (`M4 − M2 = +2.97 pp`).

### 5.2 Paper Method Decision (§10 Decision Tree)
- **Selected Pilot Survivor:** **`None`** (strictly honoring §8).
- **Total Compute Used:** **`8 / 9`** new 100-update jobs; **`11.2 / 16.0` GPU-hours** (all pods archived & deleted; `0 GPUs held`).
- **Recommended Paper Freeze (Option 3 of §10):**
  1. **Freeze `Balanced SFT + CR-JEPA (A1-J)`** as the clean, zero-inference-overhead single-model method (supported by Week 29 Val/Test Strict leadership and Week 30's bit-exact `A1-J → A1 @ L16` `+7.92 pp` / `-39.61 pp` wrong-policy / `-0.99 pp` shuffled-delta causal mediation proof).
  2. **Position `CFPO (A2 / A2-J)`** honestly as a complementary output-preference objective with a documented **JS & Unchanged-KEEP vs. Strict Partial-Omission trade-off** (proven via Stage 0's 57/72 partial-omission error decomposition and E2's `+5.94 pp` L12 / `+12.87 pp` 2× ensemble objective-diversity DiD).
  3. **Preserve Week 30's negative & Pareto findings** (`E5-Link` null result; `E-A-C2J` vs `E-A-J2C` timing asymmetry without strictly dominating `M2`) as rigorous ablations rather than adding fragile complexity.
  4. **Next Priority (Only After User Sign-Off):** Do **not** scale `E5` or `E-A` to Train 800 automatically; prioritize **multi-seed confirmation of frozen `A1 / A1-J / A2-J`**, external benchmark generalization (`Privasis` / `RedacBench` / `PEEP`), and general LLM utility preservation for the paper submission.
- **Decision Gate:** **STOPPED FOR FINAL PAPER FREEZE REVIEW.** No Train-800 scale-up, extra seeds, or Test-500 tuning launched.
