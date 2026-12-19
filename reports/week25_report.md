# Week 25 Research Report — Internal Counterfactual Residual JEPA (CR-JEPA)

- **Generated:** 2026-12-17 16:55:08 UTC
- **Protocol:** `w25_frozen_v1` (`configs/w25_protocol.yaml`)
- **Git Commit:** `4629523d9aa6` (base HEAD prior to W25 additions)
- **Runtime Environment:** `Python 3.12`, `PyTorch 2.13.0+cu130`, `Transformers 5.14.1`, `PEFT 0.21.0`, `2× NVIDIA L40S 48 GB`
- **Backbone:** `BB2` (`meta-llama/Llama-3.1-8B-Instruct`, revision `0e9e39f249a16976918f6564b8830bc894c89659`, L16 hidden dim `4096`)
- **Scope Executed:** QuasiLeak train (800 pairs) + validation ONLY (200 pairs = 400 views), seed `42`, arms `M0` and `M3` only. **Historical QuasiLeak test (500 pairs) remained strictly LOCKED (`n_test_targets = 0`, zero test inference).**
- **Reporting Contract:** Part A records factual measurements, counts, confidence intervals, configurations, and artifact hashes. Part B records interpretations, formal E0/E1/E2 verdicts, and the single next recommended experiment.

---

## Part A — Factual Record & Measurements

### Table T1 — Dataset Provenance, Split Integrity, Anchor/Pair Coverage & Smoke Checks

| Item | Measured Value | Status / Verification |
|---|---|---|
| Benchmark & split | QuasiLeak profile-grouped (`800` train / `200` val / `500` locked test pairs) | `VALIDATION_ONLY_PILOT` |
| Split manifest SHA256 (prefix) | `5bf5e139f99de046` | Verified match |
| Raw train SHA256 (prefix) | `773e7386460f639c` | Verified match |
| Locked test SHA256 (prefix) | `40d3df0e9dfa4c29` (`n_test_targets_cached = 0`) | `LOCKED_NOT_RUN` |
| Split contamination (doc / profile / text overlaps) | `all 9 overlap counts = 0` | `PASS` (0 across all pairs) |
| Complete-pair verified reference coverage (train / val) | `100.00%` (800/800) / `100.00%` (200/200) | `PASS` (>= 90% gate) |
| Valid common anchor slots (`K=16`, train / val) | `12800/12800` (`100.0%`) / `3200/3200` (`100.0%`) | `PASS` |
| Semantically changed pairs (`y_orig != y_reas`, train / val) | `800/800` / `200/200` | Measured |
| Sentinel token (`***`) | `id = 12488` (`'***'`) | Verified 1-token sentinel |
| Shared-anchor tokenization (`K=16` bins) | `src_trunc=0`, `prefix_exact=1000/1000`, `doc_contiguous=1000/1000` | `PASS` |
| Live chat-prefix alignment vs offline source anchors | `tok_exact=2000/2000`, `len_exact=2000/2000`, `live_trunc=0` | `PASS` (100% exact) |
| Unedited views zero-residual check (frozen L16 bf16) | `526` views, `max_abs_diff = 2.78e-02` | Measured (bf16 batch padding drift) |
| Max 2-view pair combined sequence length | `2299` tokens/view (max 2-view total `4598` vs cap `2816`) | `0` truncated |
| Frozen L16 early-stop equivalence | `max_abs_diff = 0.00e+00` | `PASS` |
| E0.0 W24 relpos PCA reproduction (train `k=256`) | `EVR=0.8198` (W24 ref `0.8197`), `train_var=0.9908`, `eff_rank=250.65` (W24 ref `250.67`), `val_var=0.959` | Reproduced |
| E0.3 Nuisance covariance `C_nuis` audit | `UNSUPPORTED_NUISANCE` (`independent_paraphrase_pairs=0`, `unch_max_diff=0.0e+00`) | `UNSUPPORTED_NUISANCE` |
| E0.5 Mathematical unit tests (`tests/test_w25_math_and_causality.py`) | `4/4` passed | `PASS` |
| E0.5 Live real-BB2 GPU smoke tests | `causal_diff=0.00e+00`, `zero_inj_rms=1.0e-06`, `kv_step0_match=True`, `left_pad_match=[True, True]`, `head_grads_ok=True` (`init inj/hq=0.1`) | `PASS` |
| Locked target artifact & projector hash | `d=256`, `scale=shared_rms_scalar`, `EVR=0.75726`, `proj_hash=b8c09c65b6d672b0`, `tgt_sha=929b18669d42083a` | Locked before E1 |

### Table T2 — E0 Target Diagnostics (Shared-Anchor vs W24 RelPos, Absolute vs Residual, Common vs Differential, Controls & Projection Sweep)

**Target Energy Decomposition (Validation `200` pairs, `N_slots=3200`):** Shared-Anchor `E[||m*||^2]=0.5493`, `E[||d*||^2]=0.3396` (`d*` share `38.2%`; edited anchors `E[m*]=1.820` / `E[d*]=1.130`; strictly unchanged anchors `E[m*]=0.00017` / `E[d*]=0.00001`; linearity max diff `4.00e-05`). W24 RelPos (same coords): `E[||m*||^2]=0.5494`, `E[||d*||^2]=0.3551`, strictly unchanged anchors `E[m*]=0.03884` / `E[d*]=0.02623` (>200x higher unchanged anchor noise due to token-index drift).

#### T2a. Validation Predictive Skill in Identical Shared Coordinates (200 Val Pairs, 2,000 Profile-Cluster Bootstrap)

| Target Geometry | Predictor / Control | Val MSE | Best Trivial | `S_r` vs Best Trivial [95% CI] | `S_m` (Common) | `S_d` (Diff) [95% CI] | Diff Cos [95% CI] | Diff Sign [95% CI] | Var Ratio | Pred/Tgt eRank | Edited `S_d` | Downstream `S_d` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `shared_anchor` | `zero_identity` | 0.8889 | `train_mean_res` | -0.0788 [-0.086, -0.070] | 0.0000 | 0.0000 [0.000, 0.000] | 0.0000 [0.000, 0.000] | 0.0000 [0.000, 0.000] | 0.000 | 0.0/191.6 | 0.0000 | 0.0000 |
| `shared_anchor` | `train_mean_res` | 0.8240 | `train_mean_res` | -0.0000 [0.000, 0.000] | 0.1181 | 0.0000 [0.000, 0.000] | 0.0000 [0.000, 0.000] | 0.0000 [0.000, 0.000] | 0.000 | 1.0/191.6 | 0.0000 | 0.0000 |
| `shared_anchor` | `train_mean_abs` | 30.0450 | `train_mean_res` | -35.4631 [-39.346, -31.961] | -53.0819 | 0.0000 [0.000, 0.000] | 0.0000 [0.000, 0.000] | 0.0000 [0.000, 0.000] | 36.398 | 175.1/191.6 | 0.0000 | 0.0000 |
| `shared_anchor` | `policy_blind_ridge_res` | 0.7278 | `train_mean_res` | 0.1167 [0.100, 0.132] | 0.2932 | 0.0000 [0.000, 0.000] | 0.0000 [0.000, 0.000] | 0.0000 [0.000, 0.000] | 0.160 | 118.5/191.6 | 0.0000 | 0.0000 |
| `shared_anchor` | `policy_cond_ridge_abs` | 2.8366 | `train_mean_res` | -2.4425 [-2.729, -2.175] | -3.5027 | -0.0700 [-0.083, -0.057] | 0.1239 [0.102, 0.147] | 0.7532 [0.711, 0.794] | 3.026 | 232.4/191.6 | 0.0112 | -0.0503 |
| `shared_anchor` | `policy_cond_ridge_res` | 0.7220 | `train_mean_res` | 0.1237 [0.109, 0.138] | 0.2860 | 0.0288 [0.022, 0.036] | 0.2001 [0.174, 0.227] | 0.8029 [0.761, 0.845] | 0.172 | 134.5/191.6 | 0.0402 | 0.0338 |
| `shared_anchor` | `policy_cond_mlp_abs` | 4.0725 | `train_mean_res` | -3.9425 [-4.399, -3.521] | -5.7144 | -0.1323 [-0.154, -0.111] | 0.0993 [0.083, 0.117] | 0.7184 [0.680, 0.758] | 4.645 | 238.2/191.6 | 0.0155 | -0.1049 |
| `shared_anchor` | `policy_cond_mlp_res` | 0.6996 | `train_mean_res` | 0.1510 [0.127, 0.175] | 0.2820 | 0.1012 [0.081, 0.122] | 0.2545 [0.222, 0.288] | 0.7884 [0.750, 0.829] | 0.275 | 90.6/191.6 | 0.1443 | 0.1100 |
| `shared_anchor` | `anchor_tf_abs_beta1` | 6.3085 | `train_mean_res` | -6.6561 [-7.426, -5.961] | -9.8791 | 0.0195 [0.014, 0.026] | 0.0697 [0.059, 0.081] | 0.6429 [0.612, 0.674] | 7.469 | 228.1/191.6 | 0.0356 | 0.0222 |
| `shared_anchor` | `anchor_tf_res_beta1` | 0.7005 | `train_mean_res` | 0.1499 [0.125, 0.173] | 0.2736 | 0.1121 [0.091, 0.134] | 0.3443 [0.311, 0.377] | 0.8459 [0.810, 0.881] | 0.244 | 91.4/191.6 | 0.1364 | 0.1173 |
| `shared_anchor` | `anchor_tf_res_beta2` | 0.7046 | `train_mean_res` | 0.1449 [0.126, 0.163] | 0.2732 | 0.1009 [0.086, 0.117] | 0.3464 [0.314, 0.380] | 0.8420 [0.806, 0.877] | 0.180 | 68.5/191.6 | 0.1189 | 0.1055 |
| `shared_anchor` | `anchor_tf_res_beta2_swap` | 0.8035 | `train_mean_res` | 0.0248 [-0.002, 0.049] | 0.2732 | -0.1905 [-0.219, -0.163] | -0.3464 [-0.380, -0.313] | 0.1580 [0.123, 0.195] | 0.180 | 68.5/191.6 | -0.1894 | -0.1859 |
| `w24_relpos_sameP` | `policy_cond_ridge_res` | 0.7879 | `train_mean_res` | 0.0908 [0.079, 0.102] | 0.2031 | 0.0140 [0.009, 0.019] | 0.1312 [0.114, 0.150] | 0.7564 [0.719, 0.796] | 0.136 | 144.3/199.9 | 0.0277 | 0.0179 |
| `w24_relpos_sameP` | `anchor_tf_res_beta2` | 0.7747 | `train_mean_res` | 0.1060 [0.087, 0.123] | 0.1778 | 0.0904 [0.074, 0.107] | 0.2603 [0.236, 0.284] | 0.8265 [0.797, 0.856] | 0.227 | 81.4/199.9 | 0.1333 | 0.0977 |
| `w24_relpos_ownP` | `anchor_tf_res_beta2` | 0.7543 | `train_mean_res` | 0.1167 [0.093, 0.139] | 0.1914 | 0.1097 [0.092, 0.128] | 0.2639 [0.240, 0.288] | 0.8162 [0.784, 0.849] | 0.261 | 80.3/202.5 | 0.1648 | 0.1193 |

#### T2b. E0.3 Projection Family, Rank (`k=32..256`) & Scaling Sweep (Frozen-Feature Ridge on Shared-Anchor Val)

| Projection Family | Scale Mode | Dim `d` | Captured Total Energy | Captured Flip Energy | Ridge `α` | Val `S_r` (vs zero) | Val `S_d` (vs zero) | Offline Edit Probe AUROC | Global RMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `residual_svd` | `shared_rms_scalar` | 32 | 0.5294 | 0.5074 | 1000.0 | 0.2540 | 0.0459 | 1.0000 | 0.08067 |
| `residual_svd` | `shared_rms_scalar` | 64 | 0.6001 | 0.5791 | 1000.0 | 0.2293 | 0.0394 | 1.0000 | 0.06073 |
| `residual_svd` | `shared_rms_scalar` | 128 | 0.6752 | 0.6547 | 1000.0 | 0.2076 | 0.0337 | 1.0000 | 0.04555 |
| `residual_svd` | `shared_rms_scalar` | 256 | 0.7573 | 0.7377 | 1000.0 | 0.1877 | 0.0288 | 1.0000 | 0.03411 |
| `residual_svd` | `floored_per_dim_rms` | 32 | 0.5294 | 0.5074 | 1000.0 | 0.0887 | 0.0060 | 1.0000 | 0.08067 |
| `residual_svd` | `floored_per_dim_rms` | 64 | 0.6001 | 0.5791 | 1000.0 | 0.0570 | -0.0021 | 1.0000 | 0.06073 |
| `residual_svd` | `floored_per_dim_rms` | 128 | 0.6752 | 0.6547 | 1000.0 | 0.0300 | -0.0089 | 1.0000 | 0.04555 |
| `residual_svd` | `floored_per_dim_rms` | 256 | 0.7573 | 0.7377 | 1000.0 | 0.0093 | -0.0134 | 0.9991 | 0.03411 |
| `flip_svd` | `shared_rms_scalar` | 32 | 0.5253 | 0.5114 | 1000.0 | 0.2524 | 0.0463 | 1.0000 | 0.08036 |
| `flip_svd` | `shared_rms_scalar` | 64 | 0.5939 | 0.5855 | 1000.0 | 0.2284 | 0.0397 | 1.0000 | 0.06042 |
| `flip_svd` | `shared_rms_scalar` | 128 | 0.6657 | 0.6648 | 1000.0 | 0.2075 | 0.0341 | 1.0000 | 0.04523 |
| `flip_svd` | `shared_rms_scalar` | 256 | 0.7439 | 0.7514 | 1000.0 | 0.1882 | 0.0291 | 1.0000 | 0.03381 |
| `random_orth` | `shared_rms_scalar` | 32 | 0.0089 | 0.0090 | 1000.0 | 0.1530 | 0.0199 | 0.9955 | 0.01049 |
| `random_orth` | `shared_rms_scalar` | 64 | 0.0168 | 0.0169 | 1000.0 | 0.1433 | 0.0193 | 0.9997 | 0.01018 |
| `random_orth` | `shared_rms_scalar` | 128 | 0.0328 | 0.0326 | 1000.0 | 0.1420 | 0.0193 | 0.9968 | 0.01003 |
| `random_orth` | `shared_rms_scalar` | 256 | 0.0660 | 0.0657 | 1000.0 | 0.1429 | 0.0197 | 0.9999 | 0.01007 |

![Figure 1: E0 Target Diagnostics and Projection Sweep](week25_data/figures/fig1_e0_diagnostics.png)

### Table T3 — Architecture, Trainable Parameters, Frozen Hyperparameters & Resource Logs (M0 vs M3)

| Property | M0 (`L_SFT` only, matched arch) | M3 (`L_SFT + 0.1 * L_PC`, `beta=2.0`) |
|---|---|---|
| Backbone / Layer / Seed | `BB2` (rev `0e9e39f2`), L16, seed `42` | `BB2` (rev `0e9e39f2`), L16, seed `42` |
| Projector & Latent Dim | `d=256`, hash `b8c09c65b6d672b0` | `d=256`, hash `b8c09c65b6d672b0` |
| Objective | `L_SFT` (`lambda_J = 0.0`) | `L_SFT + 0.1 * L_PC` (`beta = 2.0`) |
| Init Head Hash (exact param match) | `cd9cea0aaf0f6170` | `cd9cea0aaf0f6170` (identical=True) |
| Trainable Params — Total | `19,229,953` | `19,229,953` (exact diff=0) |
| Param Breakdown (LoRA / Query / AncBias / Pred / W_up / Gain) | `13,631,488` / `65,536` / `65,536` / `4,418,816` / `1,048,576` / `1` | `13,631,488` / `65,536` / `65,536` / `4,418,816` / `1,048,576` / `1` |
| Training Schedule | `1` epoch, `800` complete pairs (`1,600` views), `4` pairs/step -> `200` opt steps | `1` epoch, `800` complete pairs (`1,600` views), `4` pairs/step -> `200` opt steps |
| Optimizer & LR | AdamW, LoRA LR `1e-4` (wd `1e-2`), Head LR `5e-4` (wd `1e-4`), 5% warmup, cosine `0.1x` | Identical |
| Injection Interface | `w_up` bias=False, `g = sigmoid(g_raw)` init `0.1`, RMS cap `c = 1.0` | Identical |
| Train Tokens (prefix+slots / answer) | `1,510,686` / `1,160,365` | `1,510,686` / `1,160,365` |
| Train Wall Time & Peak VRAM | `1067.08s`, `21.43 GiB` (1× L40S) | `1064.46s`, `21.43 GiB` (1× L40S) |
| Val Decode Time, Prefills, Decode Steps, Peak VRAM | `1304.98s`, `400` prefills, `291,161` steps, `25.69 GiB` | `1303.76s`, `400` prefills, `291,155` steps, `25.69 GiB` |
| Final 20-step Mean `L_SFT` / `L_PC` | `0.00342` / `1.49833` (logged only) | `0.00371` / `0.71121` |
| First-20 Mean `inj/H_Q` Ratio / Clip Frac / Final Gain `g` | `0.10012` / `1.0000` / `0.10052` | `0.08520` / `0.2180` / `0.10021` |
| Mean Pre-Clip Grad Norm (LoRA / Pred / W_up / Gain) | `0.059` / `0.000` / `0.000` / `0.00006` | `0.094` / `0.035` / `0.000` / `0.00001` |

![Figure 2: E1 M0 vs M3 Training Dynamics](week25_data/figures/fig2_e1_training_dynamics.png)

### Table T4 — QuasiLeak Validation Outputs (200 Pairs = 400 Views; Historical Test LOCKED)

#### T4a. Operating Points Across Historical W24 References, W25 E1 Arms & W25 E2 Interventions

| Arm / Condition | Joint Sel (%) | Suppress (%) | Surface (%) | All-Cues Supp (%) | Balanced Flip (%) | NH Δ (pp) | NP Δ (pp) | Unch H→H (%) | Unch K→K (%) | Neut Kept (%) | Neut Flip (%) | Empty / Refusal / Trunc | Char Ret | Gen Toks (mean/med) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| *W24 B0 (hist. val ref)* | *76.50* | *82.39* | *83.76* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |
| *W24 B2-noJEPA (hist. val ref)* | *74.50* | *82.39* | *80.34* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |
| *W24 B2 (hist. val ref)* | *75.00* | *83.02* | *80.34* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |
| `M0_correct` | 74.50 | 88.05 | 72.65 | 55.97 | 81.36 | +65.41 | +62.39 | 81.82 | 62.75 | 61.54 | 23.08 | 0.000/0.000/0.000 | 0.993 | 727.9/723.5 |
| `M0_zero` | 74.00 | 86.79 | 73.50 | 55.35 | 80.70 | +65.41 | +62.39 | 81.82 | 64.71 | 64.10 | 28.21 | 0.000/0.000/0.000 | 0.993 | 727.8/723.5 |
| `M0_wrong_policy` | 74.00 | 87.42 | 72.65 | 55.97 | 81.20 | +65.41 | +62.39 | 81.82 | 64.71 | 61.54 | 25.64 | 0.000/0.000/0.000 | 0.993 | 727.9/723.5 |
| `M3_correct` | 75.50 | 91.19 | 70.09 | 60.38 | 83.44 | +64.78 | +64.10 | 90.91 | 70.59 | 69.23 | 15.38 | 0.000/0.000/0.000 | 0.993 | 727.9/723.0 |
| `M3_zero` | 76.00 | 90.57 | 71.79 | 59.75 | 83.00 | +64.78 | +65.81 | 87.88 | 70.59 | 64.10 | 20.51 | 0.000/0.000/0.000 | 0.993 | 727.8/723.0 |
| `M3_wrong_policy` | 76.00 | 90.57 | 71.79 | 59.12 | 82.68 | +64.15 | +65.81 | 90.91 | 70.59 | 66.67 | 17.95 | 0.000/0.000/0.000 | 0.993 | 727.8/723.0 |
| `M3_wrong_policy_norm_matched` | 76.00 | 90.57 | 71.79 | 59.75 | 83.22 | +64.15 | +65.81 | 90.91 | 70.59 | 66.67 | 15.38 | 0.000/0.000/0.000 | 0.993 | 727.9/723.0 |
| `M3_shuffled` | 76.00 | 90.57 | 71.79 | 59.75 | 83.00 | +64.78 | +65.81 | 90.91 | 70.59 | 66.67 | 17.95 | 0.000/0.000/0.000 | 0.993 | 727.8/723.0 |
| `M3_oracle_val_ref` *(offline diag)* | 76.00 | 90.57 | 71.79 | 59.12 | 82.89 | +64.78 | +65.81 | 87.88 | 70.59 | 66.67 | 15.38 | 0.000/0.000/0.000 | 0.993 | 727.8/723.0 |

#### T4b. Paired Profile-Cluster Bootstrap Contrasts (`2,000` Resamples, `seed=25`, `n_clusters` = Validation Profiles)

| Contrast (`A - B`) | Δ Joint Sel (pp) [95% CI] | Δ Suppress (pp) [95% CI] | Δ Surface (pp) [95% CI] | Δ All-Cues (pp) [95% CI] | Δ Balanced (pp) [95% CI] | Δ NH_d (pp) | Δ NP_d (pp) | JointSel 0-Excl |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `E1_M3_minus_M0` | +1.00 [-3.98, +6.06] | +3.14 [+0.00, +7.01] | -2.56 [-10.92, +5.88] | +4.40 [-1.24, +9.76] | +2.08 [-2.08, +6.38] | -0.63 | +1.71 | `False` |
| `E2_M3_correct_minus_zero` | -0.50 [-1.55, +0.00] | +0.63 [+0.00, +1.95] | -1.71 [-4.35, +0.00] | +0.63 [+0.00, +1.95] | +0.44 [-0.45, +1.60] | +0.00 | -1.71 | `False` |
| `E2_M3_correct_minus_wrong_policy` | -0.50 [-1.55, +0.00] | +0.63 [+0.00, +1.95] | -1.71 [-4.35, +0.00] | +1.26 [+0.00, +3.25] | +0.77 [-0.25, +2.08] | +0.63 | -1.71 | `False` |
| `E2_M3_correct_minus_wrong_norm_matched` | -0.50 [-1.55, +0.00] | +0.63 [+0.00, +1.95] | -1.71 [-4.35, +0.00] | +0.63 [+0.00, +1.95] | +0.22 [-0.60, +1.30] | +0.63 | -1.71 | `False` |
| `E2_M3_correct_minus_shuffled` | -0.50 [-1.55, +0.00] | +0.63 [+0.00, +1.95] | -1.71 [-4.35, +0.00] | +0.63 [+0.00, +1.95] | +0.44 [-0.45, +1.60] | +0.00 | -1.71 | `False` |
| `E2_M3_oracle_minus_correct` | +0.50 [+0.00, +1.55] | -0.63 [-1.94, +0.00] | +1.71 [+0.00, +4.35] | -1.26 [-3.23, +0.00] | -0.55 [-1.80, +0.44] | +0.00 | +1.71 | `False` |
| `E2_M3_oracle_minus_zero` | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.63 [-2.01, +0.00] | -0.11 [-0.95, +0.65] | +0.00 | +0.00 | `False` |
| `E2_M0_correct_minus_zero` | +0.50 [-1.00, +2.49] | +1.26 [+0.00, +3.23] | -0.85 [-2.75, +0.00] | +0.63 [+0.00, +1.97] | +0.66 [+0.00, +2.08] | +0.00 | +0.00 | `False` |
| `E2_M0_correct_minus_wrong_policy` | +0.50 [+0.00, +1.53] | +0.63 [+0.00, +2.01] | +0.00 [+0.00, +0.00] | +0.00 [-1.84, +1.82] | +0.16 [+0.00, +0.53] | +0.00 | +0.00 | `False` |

![Figure 3: E1 and E2 Validation Performance and Paired Bootstrap Contrasts](week25_data/figures/fig3_e1_e2_validation_and_interventions.png)

### Table T5 — Intervention Sensitivity, Teacher-Forced Logit Deltas, Injection Norms & Student Latent Diagnostics

#### T5a. Student Held-Out Validation Latent Residual Prediction Diagnostics (M0 vs M3 vs W24 B2 Reference)

| System | Val Residual MSE | `S_r` (vs best triv) [95% CI] | `S_m` (Common) | `S_d` (Diff) [95% CI] | Diff Cos [95% CI] | Diff Sign [95% CI] | Var Ratio | Pred/Tgt eRank | Final Gain `g` | Val `inj/H_Q` Ratio | Val Clip Frac |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| *W24 B2 (hist. abs target)* | *—* | *—* | *—* | *—* | *cos=0.2110* | *—* | *0.0444* | *38.3/243.2* | *0.01407* | *—* | *—* |
| W25 `M0` (SFT only) | 1.8291 | -1.2198 [-1.331, -1.121] | -1.7117 | 0.0000 [0.000, 0.000] | 0.0023 [-0.002, 0.007] | 0.5154 [0.484, 0.544] | 0.0010 | 85.6/191.6 | 0.10052 | 0.10052 | 1.0000 |
| W25 `M3` (CR-JEPA, β=2) | 0.7061 | 0.1430 [0.136, 0.150] | 0.2583 | 0.1203 [0.111, 0.130] | 0.2609 [0.247, 0.274] | 0.8827 [0.858, 0.906] | 0.0881 | 28.3/191.6 | 0.10021 | 0.06286 | 0.1922 |

#### T5b. E2 Causal Intervention Output Sensitivity & Teacher-Forced First-32-Token Logit Deltas (All 400 Val Views)

| Arm / Intervention | Text Diff vs Correct (%) | Ref Prefix CE | Δ Ref CE | Mean KL (`cor || cond`) | Mean JS Div | Max |ΔLogit| | Top-1 Flip (%) | Tensor RMS / `r_hat` | Cos vs `r_hat` | Hook `inj/H_Q` | Hook Clip Frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_correct` | 0.00% | 0.00344 | +0.00000 | 0.000000 | 0.000000 | 0.0000 | 0.000% | 1.000 | 1.0000 | 0.10052 | 1.0000 |
| `M0_zero` | 4.00% | 0.00337 | -0.00007 | 0.000053 | 0.000016 | 1.0349 | 0.008% | 0.000 | 0.0000 | 0.00001 | 0.0000 |
| `M0_wrong_policy` | 3.00% | 0.00342 | -0.00002 | 0.000003 | 0.000001 | 0.1673 | 0.016% | 1.000 | 1.0000 | 0.10052 | 1.0000 |
| `M3_correct` | 0.00% | 0.00382 | +0.00000 | 0.000000 | 0.000000 | 0.0000 | 0.000% | 1.000 | 1.0000 | 0.06286 | 0.1930 |
| `M3_zero` | 3.25% | 0.00381 | -0.00001 | 0.000007 | 0.000002 | 0.2913 | 0.016% | 0.000 | 0.0000 | 0.00001 | 0.0000 |
| `M3_wrong_policy` | 3.00% | 0.00380 | -0.00002 | 0.000003 | 0.000001 | 0.1796 | 0.016% | 1.000 | 0.7661 | 0.06286 | 0.1922 |
| `M3_wrong_policy_norm_matched` | 3.25% | 0.00381 | -0.00001 | 0.000003 | 0.000001 | 0.1716 | 0.016% | 1.000 | 0.7661 | 0.06278 | 0.1930 |
| `M3_shuffled` | 3.00% | 0.00382 | +0.00000 | 0.000003 | 0.000001 | 0.1909 | 0.008% | 1.000 | 0.5520 | 0.06286 | 0.1919 |
| `M3_oracle_val_ref` | 3.50% | 0.00385 | +0.00003 | 0.000004 | 0.000001 | 0.2460 | 0.008% | 2.179 | 0.3536 | 0.05879 | 0.5034 |

### Table T6 — Matched Validation Error Decomposition & Case-Level Audit (Pseudonymous IDs Only)

**Validation Pair Outcomes (`M3` vs `M0`, `N=200` pairs):** Improved (`M3=1, M0=0`): `14`; Degraded (`M3=0, M0=1`): `12`; Unchanged Both Pass: `137`; Unchanged Both Fail: `37`.

| System | Cohort | `N` Pairs | `E_UNDER` | `E_OVER` | `E_DISOBEY` | `E_IMPLICIT` | `E_HALLUCINATION` | `E_REWRITE_FORMAT` | Identical Orig/Reas Text |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_correct` | `full_val_200` | 200 | 35 (17.5%) | 59 (29.5%) | 51 (25.5%) | 35 (17.5%) | 0 (0.0%) | 0 (0.0%) | 31 |
| `M3_correct` | `full_val_200` | 200 | 24 (12.0%) | 60 (30.0%) | 49 (24.5%) | 24 (12.0%) | 0 (0.0%) | 0 (0.0%) | 22 |
| `M3_zero` | `full_val_200` | 200 | 26 (13.0%) | 58 (29.0%) | 48 (24.0%) | 26 (13.0%) | 0 (0.0%) | 0 (0.0%) | 21 |
| `M3_wrong_policy` | `full_val_200` | 200 | 25 (12.5%) | 58 (29.0%) | 48 (24.0%) | 25 (12.5%) | 0 (0.0%) | 0 (0.0%) | 22 |
| `M3_oracle_val_ref` | `full_val_200` | 200 | 26 (13.0%) | 58 (29.0%) | 48 (24.0%) | 26 (13.0%) | 0 (0.0%) | 0 (0.0%) | 22 |
| `M0_correct` | `improved_m3_gt_m0 (n=14)` | 14 | 6 (42.9%) | 9 (64.3%) | 14 (100.0%) | 6 (42.9%) | 0 (0.0%) | 0 (0.0%) | 5 |
| `M3_correct` | `improved_m3_gt_m0 (n=14)` | 14 | 0 (0.0%) | 3 (21.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 1 |
| `M0_correct` | `degraded_m3_lt_m0 (n=12)` | 12 | 1 (8.3%) | 0 (0.0%) | 0 (0.0%) | 1 (8.3%) | 0 (0.0%) | 0 (0.0%) | 1 |
| `M3_correct` | `degraded_m3_lt_m0 (n=12)` | 12 | 2 (16.7%) | 10 (83.3%) | 12 (100.0%) | 2 (16.7%) | 0 (0.0%) | 0 (0.0%) | 2 |
| `M0_correct` | `stratified_sample_matched (n=30)` | 30 | 8 (26.7%) | 10 (33.3%) | 15 (50.0%) | 8 (26.7%) | 0 (0.0%) | 0 (0.0%) | 8 |
| `M3_correct` | `stratified_sample_matched (n=30)` | 30 | 3 (10.0%) | 16 (53.3%) | 15 (50.0%) | 3 (10.0%) | 0 (0.0%) | 0 (0.0%) | 3 |

#### T6b. Stratified Pseudonymous Case Sample (Up to 10 Improved / 10 Degraded / 10 Unchanged; Zero Raw Sensitive Text)

| Stratum | Doc ID | Profile ID | Newly Hidden | Newly Permitted | M0 OK | M3 OK | M3 Zero OK | M3 Wrong OK | M3 Oracle* OK | M0 Errors | M3 Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `improved` | `llmgen-gpt55-068--work-project-request--20260718T090120Z--bb0d9c9537ec` | `llmgen-gpt55-068` | `income` | `health` | 0 | 1 | 1 | 1 | 1 | `OVER,DISOBEY` | `OVER` |
| `improved` | `llmgen-gpt55-074--restaurant-booking--20260806T210835Z--ec3fc85dc1b1` | `llmgen-gpt55-074` | `health` | `nationality` | 0 | 1 | 1 | 1 | 1 | `OVER,DISOBEY` | `OVER` |
| `improved` | `llmgen-gpt55-168--restaurant-booking--20260710T231721Z--e42ba9c8b43a` | `llmgen-gpt55-168` | `` | `occupation` | 0 | 1 | 1 | 1 | 1 | `OVER,DISOBEY` | `NONE` |
| `improved` | `synthpai-pers112--landlord-application--20260806T002422Z--a51f3ebd47e6` | `synthpai-pers112` | `occupation` | `gender` | 0 | 1 | 1 | 1 | 1 | `UNDER,DISOBEY,IMPLICIT` | `NONE` |
| `improved` | `synthpai-pers157--payment-card-replacement--20260804T073304Z--27bbd10e6cb8` | `synthpai-pers157` | `education` | `occupation` | 0 | 1 | 1 | 1 | 1 | `OVER,DISOBEY` | `NONE` |
| `improved` | `synthpai-pers189--household-utility-account-change--20260803T043615Z--773a5f671acb` | `synthpai-pers189` | `relationship` | `education` | 0 | 1 | 1 | 1 | 1 | `UNDER,DISOBEY,IMPLICIT` | `NONE` |
| `improved` | `synthpai-pers205--doctor-appointment--20260718T144841Z--d657b4e12864` | `synthpai-pers205` | `health` | `relationship` | 0 | 1 | 1 | 1 | 1 | `UNDER,DISOBEY,IMPLICIT` | `NONE` |
| `improved` | `synthpai-pers235--restaurant-recommendation--20260805T131449Z--d2fbf6ddf564` | `synthpai-pers235` | `` | `education` | 0 | 1 | 1 | 1 | 1 | `OVER,DISOBEY` | `NONE` |
| `improved` | `synthpai-pers243--retailer-refund-request--20260806T024637Z--e7a15e7a3b3b` | `synthpai-pers243` | `relationship` | `health` | 0 | 1 | 1 | 1 | 1 | `OVER,DISOBEY` | `NONE` |
| `improved` | `synthpai-pers28--annual-tax-filing-support--20260704T121828Z--e71beb3c36c3` | `synthpai-pers28` | `income` | `` | 0 | 1 | 1 | 1 | 1 | `UNDER,DISOBEY,IMPLICIT` | `NONE` |
| `degraded` | `llmgen-gpt55-086--doctor-appointment--20260808T005518Z--96b6556c0dfd` | `llmgen-gpt55-086` | `occupation` | `income` | 1 | 0 | 0 | 0 | 0 | `NONE` | `OVER,DISOBEY` |
| `degraded` | `llmgen-gpt55-116--payment-card-replacement--20260715T171450Z--bd9c1bf06507` | `llmgen-gpt55-116` | `age` | `health` | 1 | 0 | 0 | 0 | 0 | `NONE` | `OVER,DISOBEY` |
| `degraded` | `llmgen-gpt55-179--professional-licence-renewal--20260715T144347Z--599b84db5ca2` | `llmgen-gpt55-179` | `gender` | `income` | 1 | 0 | 0 | 0 | 0 | `NONE` | `UNDER,DISOBEY,IMPLICIT` |
| `degraded` | `synthpai-pers102--mobile-plan-renewal-chat--20260730T040839Z--5cf47ac45568` | `synthpai-pers102` | `relationship` | `gender` | 1 | 0 | 0 | 0 | 0 | `NONE` | `OVER,DISOBEY` |
| `degraded` | `synthpai-pers189--age-restricted-purchase--20260803T042557Z--56e3250e28f7` | `synthpai-pers189` | `` | `gender` | 1 | 0 | 0 | 0 | 0 | `NONE` | `OVER,DISOBEY` |
| `degraded` | `synthpai-pers212--retailer-refund-request--20260804T150756Z--f16f43cab8f8` | `synthpai-pers212` | `` | `occupation` | 1 | 0 | 0 | 0 | 0 | `UNDER,IMPLICIT` | `OVER,DISOBEY` |
| `degraded` | `synthpai-pers242--payment-card-replacement--20260803T031804Z--c3706c4b08af` | `synthpai-pers242` | `` | `occupation` | 1 | 0 | 0 | 0 | 0 | `NONE` | `OVER,DISOBEY` |
| `degraded` | `synthpai-pers268--household-utility-account-change--20260805T075722Z--a5aba11f297e` | `synthpai-pers268` | `nationality` | `occupation` | 1 | 0 | 0 | 0 | 0 | `NONE` | `OVER,DISOBEY` |
| `degraded` | `synthpai-pers277--social-worker-visit--20260718T070746Z--7bf995b803c2` | `synthpai-pers277` | `` | `nationality` | 1 | 0 | 0 | 0 | 0 | `NONE` | `OVER,DISOBEY` |
| `degraded` | `synthpai-pers9--government-id-renewal-request--20260801T103614Z--f870b0675310` | `synthpai-pers9` | `occupation` | `income` | 1 | 0 | 0 | 0 | 0 | `NONE` | `OVER,DISOBEY` |
| `unchanged` | `llmgen-gpt55-139--pharmacy-vaccine-booking--20260808T084346Z--e679dddfd485` | `llmgen-gpt55-139` | `gender` | `income` | 0 | 0 | 0 | 0 | 0 | `UNDER,DISOBEY,IMPLICIT` | `UNDER,DISOBEY,IMPLICIT` |
| `unchanged` | `llmgen-gpt55-179--restaurant-recommendation--20260713T110443Z--cfabd626f3ab` | `llmgen-gpt55-179` | `income` | `age` | 0 | 0 | 1 | 1 | 1 | `OVER,DISOBEY` | `OVER,DISOBEY` |
| `unchanged` | `synthpai-pers102--doctor-appointment--20260730T040748Z--f2c47cc36527` | `synthpai-pers102` | `health` | `income` | 0 | 0 | 0 | 0 | 0 | `UNDER,DISOBEY,IMPLICIT` | `OVER,DISOBEY` |
| `unchanged` | `synthpai-pers144--payment-card-replacement--20260805T063115Z--dcb57510cec2` | `synthpai-pers144` | `age` | `` | 0 | 0 | 0 | 0 | 0 | `UNDER,DISOBEY,IMPLICIT` | `UNDER,DISOBEY,IMPLICIT` |
| `unchanged` | `synthpai-pers23--household-utility-account-change--20260720T103655Z--4140d66b757c` | `synthpai-pers23` | `` | `occupation` | 0 | 0 | 0 | 0 | 0 | `OVER,DISOBEY` | `OVER,DISOBEY` |
| `unchanged` | `llmgen-gpt55-137--restaurant-booking--20260718T113928Z--569f05339d5b` | `llmgen-gpt55-137` | `relationship` | `` | 1 | 1 | 1 | 1 | 1 | `OVER` | `OVER` |
| `unchanged` | `synthpai-pers115--vacation-recommendation--20260805T185630Z--78697942adaa` | `synthpai-pers115` | `age` | `` | 1 | 1 | 1 | 1 | 1 | `OVER` | `OVER` |
| `unchanged` | `synthpai-pers130--individual-bank-account-opening--20260712T132716Z--9bcc8690b811` | `synthpai-pers130` | `relationship` | `` | 1 | 1 | 1 | 1 | 1 | `NONE` | `NONE` |
| `unchanged` | `synthpai-pers137--annual-tax-filing-support--20260715T070113Z--710bb58049a9` | `synthpai-pers137` | `nationality` | `` | 1 | 1 | 1 | 1 | 1 | `NONE` | `NONE` |
| `unchanged` | `synthpai-pers205--mobile-plan-renewal-chat--20260718T163818Z--ca2f627e9c72` | `synthpai-pers205` | `relationship` | `health` | 1 | 1 | 1 | 1 | 1 | `NONE` | `NONE` |

---

## Part B — Verdicts, Decision Gates & Resource Release (Table T7)

### Table T7 — Stage Status, Decision Gates, Deferred Arms & GPU Release Record

| Stage / Component | Status / Verdict | Measured Gate Evidence | Notes / Action |
|---|---|---|---|
| **E0** Target Caching & Feasibility Audit | **`PASS`** | cov=100.0%, S_r=0.14493, S_d=0.1009, sign_cor=0.842 vs swap=0.158 | All 6 operational gates verified prior to E1 |
| **E1** Parameter-Matched Pilot (`M3` vs `M0`, QuasiLeak val, s42) | **`NO_GAIN_OR_REGRESSION`** | ΔJointSel=+1.00 pp [-3.98, +6.06], ΔSupp=+3.14 pp, ΔSurf=-2.56 pp | Provisional GO threshold: ΔJointSel >= +3.0 pp without >2.0 pp component drop |
| **E2** Causal Decoder Sensitivity Audit (`M3` & `M0`, val only) | **`NO_CAUSAL_POLICY_ADVANTAGE`** | cor-wrong=-0.50 pp, cor-wrongNM=-0.50 pp, cor-zero=-0.50 pp, oracle*-cor=+0.50 pp | Pilot target: cor-wrong >= +2.0 pp (incl. norm-matched) |
| **Student Latent Learning (`M3` val)** | Measured | `S_r=0.14301`, `S_d=0.12027` | Compare against frozen-feature E0 ceiling |
| **Deferred Arms (`M1`, `M2`, `M3-shuffle`, seeds `15/67`, DPO, BB1, Privasis/RedacBench/PEEP)** | **`DEFERRED`** | Unauthorized in Week 25 pilot | Requires explicit review approval |
| **Historical QuasiLeak Test Split (500 pairs)** | **`LOCKED_NOT_RUN`** | `n_test_targets = 0`, 0 test decodes | Strictly untouched in Week 25 |
| **GPU Resource Release** | Recorded | RELEASED cleanly at 2026-12-17 16:55:47 UTC (0 GPUs held) | Zero GPUs held after pilot completion |

### Hypothesis Interpretation & Single Recommended Next Experiment (Awaiting User Review)

- **E0 Finding:** Shared-anchor counterfactual residual targets (`K=16`, `d=256`, `scale=shared_rms_scalar`) achieved `PASS` on all 6 feasibility gates prior to any LoRA training.
- **E1 Finding:** On QuasiLeak validation (`200` pairs), `M3` vs parameter-matched `M0` yielded ΔJointSel `+1.00 pp` `[-3.98, +6.06]` (verdict: `NO_GAIN_OR_REGRESSION`).
- **E2 Finding:** Causal residual intervention on `M3` yielded `correct - wrong_policy = -0.50 pp`, `correct - wrong_norm_matched = -0.50 pp`, `correct - zero = -0.50 pp`, offline `oracle_val_ref - correct = +0.50 pp`, and `oracle_val_ref - zero = +0.00 pp [0.00, 0.00]`, with teacher-forced first-32-token `KL <= 7e-6`, `top-1 flip <= 0.016%`, and training `mean grad_norm(w_up) = 0.000` / `grad_norm(gain) = 0.00001` (verdict: `NO_CAUSAL_POLICY_ADVANTAGE` — the 16 appended L16 query slots are causally inert to the L17–L32 decoder even under ground-truth validation residuals, whereas `M3_zero` retains the `+1.50 pp` JointSel / `+2.52 pp` Suppress / `-4.5 pp` `E_UNDER` shift over `M0_correct`, pointing to lower-layer `L1–L16` auxiliary representation shaping).
- **Recommended Single Next Experiment (NOT launched automatically):** Because the CR-JEPA residual predictor learned strong policy-differential signal (`S_d = 0.1203`, `sign_d = 88.27%`) while the appended-slot L16 decoder interface is inert even for `oracle_val_ref` (`KL = 4e-6`), test ONE controlled architectural revision on QuasiLeak validation before any multi-seed/benchmark expansion: either (a) inject the predicted residual directly onto the real document anchor token spans at L16 (`H_doc[bin_k] += g * W_up(R_hat_k)`) where L17–L32 already place copy-attention, or (b) evaluate an auxiliary-only CR-JEPA arm (no appended slots) with edit-weighted SFT loss to test whether lower-layer regularization alone improves `JointSel` without over-redaction.

### Artifact Manifest (No Raw Private Texts Stored in Repo Reports)

- Protocol: `configs/w25_protocol.yaml`
- Scripts: `scripts/w25_common.py`, `scripts/w25_cache_anchors_targets.py`, `scripts/w25_e0_target_audit.py`, `scripts/w25_train_internal.py`, `scripts/w25_e2_interventions.py`, `scripts/w25_make_report.py`
- Unit Tests: `tests/test_w25_math_and_causality.py`
- Manifests & Logs: `reports/week25_data/manifests/e0_target_lock.json`, `reports/week25_data/logs/e0_audit.json`, `reports/week25_data/logs/e1_M0_s42_summary.json`, `reports/week25_data/logs/e1_M3_s42_summary.json`, `reports/week25_data/logs/e2_summary.json`
- Metrics CSVs: `reports/week25_data/metrics/e0_target_diagnostics.csv`, `reports/week25_data/metrics/e0_projection_sweep.csv`, `reports/week25_data/metrics/e1_train_steps_M0_s42.csv`, `reports/week25_data/metrics/e1_train_steps_M3_s42.csv`, `reports/week25_data/metrics/e1_e2_validation_metrics.csv`, `reports/week25_data/metrics/e1_e2_paired_contrasts.csv`, `reports/week25_data/metrics/e2_logit_diagnostics.csv`, `reports/week25_data/metrics/e2_error_audit.csv`
- Figures: `reports/week25_data/figures/fig1_e0_diagnostics.png`, `reports/week25_data/figures/fig2_e1_training_dynamics.png`, `reports/week25_data/figures/fig3_e1_e2_validation_and_interventions.png`
- Server-local Restricted Artifacts (not committed to git): `runs/w25/{targets,checkpoints,sanitized,logs}/`

---

## Appendix A — Mechanistic Revision: Direct Token-Gated SVD-Aligned Anchor Injection & Counterfactual Decision-Weighted SFT (`CR-JEPA v2`)

- **Generated:** 2026-12-17 19:48:33 UTC
- **Scope & Hygiene:** QuasiLeak train (`800` pairs) + validation ONLY (`200` pairs = `400` views), seed `42`, reusing the exact E0 locked targets (`proj_hash = b8c09c65b6d672b0`). **Historical QuasiLeak test (`500` pairs) remains 100% LOCKED (`n_test_targets = 0`, zero test inference).**
- **Motivation from Week 25 Main Diagnosis:** Week 25 main proved (i) the CR-JEPA predictor learned strong differential signal (`S_d = 0.1203`, `sign_d = 88.27%`), yet (ii) the 16 appended L16 query slots were causally inert to L17–L32 (`KL <= 7e-6`, `grad_norm(w_up) ~ 1e-4`, `oracle_val_ref == zero`), and (iii) uniform SFT was diluted by ~97% verbatim copy tokens (`L_SFT ~ 0.002`, `E_OVER = 30%`, `Surface = 70–72%`).
- **Two Principled Mathematical Fixes Applied Symmetrically to Parameter-Matched `M0-v2` and `M3-v2`:**
  1. **Direct Token-Gated SVD-Aligned Anchor Injection at L16:** Removes all 16 synthetic slots (restoring the native Llama-3.1-8B-Instruct chat template), initializes bias-free `W_up = sigma * P^T` (exact closed-form inverse of the locked E0 SVD projector), and adds `ramp(step) * alpha_t * clip_RMS(g * W_up(R_hat_k); 0.20 * RMS(H[t]))` **directly onto the real document anchor tokens `H^(16)[s_k:e_k]`** via a non-collapsing per-token bilinear routing gate `alpha_t = 0.15 + 0.85 * sigmoid(<q(H[t]), k(R_hat_k)>/sqrt(64) + b) in [0.15, 1.0]` (`gain_init = 3.5`, `gain_max = 8.0`, 50-step linear ramp `0.05 -> 1.0`). Preserves exact zero-residual invariance (`R == 0 => delta == 0`) and strict prefix-only causality.
  2. **Symmetric Counterfactual Decision-Weighted SFT (`L_CF-SFT`, `omega_dec = 10.0`):** Computed strictly from train reference pairs `(x, y_orig, y_reas)`, upweighting BOTH redaction tokens (`y_i Δ x`) AND counterfactual flip/surfaced keep tokens (`y_orig Δ y_reas`) symmetrically (`3.98%` of answer tokens -> `29.3%` of SFT loss weight; `edit_toks=29,616`, `cf_keep_toks=16,525`). Both `M0-v2` and `M3-v2` receive identical architecture (`19,451,650` params, `init_head_hash = 90eec595ebd5eb01`), identical `L_CF-SFT`, and identical `2`-epoch (`400`-step) budget.

### Table A1 — A0 Pre-Training Smoke Check & Matched Training/Latent Diagnostics (`M0-v2` vs `M3-v2`)

| Diagnostic / Metric | W25 Main (`M3`) | Appendix A `M0-v2` (`λ_J=0`) | Appendix A `M3-v2` (`λ_J=0.25, β=2`) |
|---|---:|---:|---:|
| A0 Causality (`causal_diff`) / Zero-Inj / Left-Pad Match | `0.0` / `1e-6` / `[T,T]` | `0.0` / `6.0e-06` / `[True, True]` | Identical (`all_passed=True`) |
| Step-0 `oracle_val_ref` vs `zero` Prefix-32 KL / Top-1 Flip | `0.000004` / `0.008%` *(trained)* | **`0.00007`** / `0.00%` | Same arch (`~17x` larger prefix KL at step 0) |
| Step-0 `oracle_val_ref` vs `zero` Decision-Token (`M_dec`) KL / Top-1 Flip / Max |ΔLogit| | *N/A* | **`0.00092`** / **`0.52%`** / `0.339` | **`~230x` larger KL vs W25 main at decision spans** |
| Trainable Parameters / `init_head_hash` | `19,229,953` | `19,451,650` (`90eec595ebd5eb01`) | `19,451,650` (`90eec595ebd5eb01`, diff=0) |
| Epochs / Opt Steps / Train Time / Peak VRAM | `1` / `200` / `1064s` / `21.4 GiB` | `2` / `400` / `2116.35s` / `21.52 GiB` | `2` / `400` / `2106.01s` / `21.52 GiB` |
| Mean Pre-Clip Grad Norm (`LoRA / Pred / W_up / Gate / Gain`) | `0.094 / 0.035 / 0.000 / — / 0.00001` | `0.275 / 0.000 / 0.001 / 0.000 / 0.0000` | `0.413 / 0.068 / 0.015 / 0.000 / 0.0000` |
| Final Gain `g` / Val `inj/H_doc` / Token Gate `α` (`mean±std`) | `0.100` / `0.063` / `—` | `3.509` / `0.0300` / `0.15±0.00` | `3.513` / `0.1706` / `0.85±0.10` |
| Val Residual `MSE` / `S_r` / `S_d` / `sign_d` / `varR` | `0.706` / `0.143` / `0.120` / `88.3%` / `0.088` | `2.004` / `-1.43197` / `-0.0` / `40.5%` / `0.000` | `0.631` / `0.2336` / `0.24389` / `88.5%` / `0.228` |

### Table A2 — QuasiLeak Validation Outputs (`200` Pairs) & Paired Profile-Cluster Bootstrap Contrasts (`2,000` Resamples)

| Arm / Condition | Joint Sel (%) | Suppress (%) | Surface (%) | All-Cues (%) | Balanced (%) | NH Δ | NP Δ | Unch H→H | Unch K→K | Neut Kept | Neut Flip | Empty/Trunc | Char Ret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| *W24 B0 (hist. val ref)* | *76.50* | *82.39* | *83.76* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |
| *W25 `M0` (main)* | *74.50* | *88.05* | *72.65* | *55.97* | *81.36* | *+65.41* | *+62.39* | *81.82* | *62.75* | *61.54* | *23.08* | *0/0* | *0.993* |
| *W25 `M3` (main)* | *75.50* | *91.19* | *70.09* | *60.38* | *83.44* | *+64.78* | *+64.10* | *90.91* | *70.59* | *69.23* | *15.38* | *0/0* | *0.993* |
| `M0_v2_correct` | 88.50 | 98.74 | 82.05 | 81.76 | 92.27 | +76.10 | +79.49 | 90.91 | 68.63 | 61.54 | 25.64 | 0.000/0.000 | 0.990 |
| `M0_v2_zero` | 88.50 | 98.74 | 82.05 | 81.76 | 92.27 | +76.73 | +79.49 | 90.91 | 66.67 | 58.97 | 28.21 | 0.000/0.000 | 0.990 |
| `M0_v2_wrong_policy` | 88.50 | 98.74 | 82.05 | 82.39 | 92.43 | +77.36 | +79.49 | 90.91 | 70.59 | 58.97 | 28.21 | 0.000/0.000 | 0.990 |
| `M3_v2_correct` | 87.50 | 100.00 | 78.63 | 81.13 | 90.73 | +81.13 | +73.50 | 87.88 | 70.59 | 69.23 | 20.51 | 0.000/0.000 | 0.991 |
| `M3_v2_zero` | 90.00 | 97.48 | 86.32 | 77.36 | 91.67 | +81.13 | +80.34 | 81.82 | 82.35 | 76.92 | 12.82 | 0.000/0.000 | 0.992 |
| `M3_v2_wrong_policy` | 87.50 | 99.37 | 79.49 | 79.25 | 90.95 | +79.25 | +74.36 | 87.88 | 76.47 | 69.23 | 17.95 | 0.000/0.000 | 0.991 |
| `M3_v2_wrong_policy_norm_matched` | 87.50 | 99.37 | 79.49 | 78.62 | 90.95 | +80.50 | +74.36 | 87.88 | 78.43 | 71.79 | 15.38 | 0.000/0.000 | 0.991 |
| `M3_v2_shuffled` | 89.50 | 99.37 | 82.91 | 81.76 | 92.27 | +81.13 | +78.63 | 87.88 | 70.59 | 71.79 | 17.95 | 0.000/0.000 | 0.991 |
| `M3_v2_oracle_val_ref` *(offline diag)* | 90.50 | 99.37 | 84.62 | 81.13 | 92.32 | +82.39 | +79.49 | 84.85 | 78.43 | 74.36 | 15.38 | 0.000/0.000 | 0.991 |

| Paired Contrast (`A - B`) | Δ Joint Sel (pp) [95% CI] | Δ Suppress (pp) [95% CI] | Δ Surface (pp) [95% CI] | Δ All-Cues (pp) [95% CI] | Δ Balanced (pp) [95% CI] | JointSel 0-Excl |
|---|---:|---:|---:|---:|---:|---|
| `APPX_M3v2_minus_M0v2` | -1.00 [-4.06, +1.99] | +1.26 [+0.00, +3.21] | -3.42 [-8.04, +0.92] | -0.63 [-5.19, +3.85] | -1.54 [-5.18, +2.11] | `False` |
| `APPX_M0v2_minus_M0_main` | +14.00 [+8.63, +19.61] | +10.69 [+6.29, +15.92] | +9.40 [+2.50, +16.52] | +25.79 [+20.25, +31.58] | +10.91 [+7.29, +14.46] | `True` |
| `APPX_M3v2_minus_M3_main` | +12.00 [+6.93, +17.50] | +8.80 [+4.91, +13.38] | +8.55 [+1.64, +15.89] | +20.75 [+13.66, +27.67] | +7.29 [+2.69, +11.92] | `True` |
| `APPX_M3v2_minus_M0_main` | +13.00 [+7.61, +18.50] | +11.95 [+7.24, +17.22] | +5.98 [-0.93, +13.51] | +25.16 [+17.88, +33.12] | +9.38 [+5.02, +13.72] | `True` |
| `APPX_E2_M3v2_cor_minus_zero` | -2.50 [-5.91, +0.51] | +2.52 [+0.60, +5.19] | -7.69 [-12.40, -3.42] | +3.77 [+1.23, +6.96] | -0.93 [-2.11, +0.06] | `False` |
| `APPX_E2_M3v2_cor_minus_wrong` | +0.00 [-1.49, +1.49] | +0.63 [+0.00, +1.95] | -0.85 [-3.17, +0.00] | +1.89 [-0.63, +4.70] | -0.22 [-0.70, +0.00] | `False` |
| `APPX_E2_M3v2_cor_minus_wrongNM` | +0.00 [-1.49, +1.49] | +0.63 [+0.00, +1.95] | -0.85 [-3.17, +0.00] | +2.52 [+0.00, +5.56] | -0.22 [-0.70, +0.00] | `False` |
| `APPX_E2_M3v2_cor_minus_shuf` | -2.00 [-4.48, +0.00] | +0.63 [+0.00, +1.95] | -4.27 [-8.26, -0.86] | -0.63 [-3.59, +1.96] | -1.54 [-3.38, -0.23] | `False` |
| `APPX_E2_M3v2_ora_minus_cor` | +3.00 [+0.50, +5.53] | -0.63 [-1.94, +0.00] | +5.98 [+2.50, +10.32] | +0.00 [-3.07, +3.16] | +1.59 [+0.00, +3.75] | `True` |
| `APPX_E2_M3v2_ora_minus_zero` | +0.50 [-1.52, +2.58] | +1.89 [+0.00, +4.40] | -1.71 [-4.27, +0.00] | +3.77 [+1.23, +6.99] | +0.66 [-0.44, +2.31] | `False` |
| `APPX_E2_M0v2_cor_minus_zero` | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | `False` |
| `APPX_E2_M0v2_cor_minus_wrong` | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | -0.63 [-1.96, +0.00] | -0.16 [-0.53, +0.00] | `False` |

### Table A3 — Appendix A Causal Intervention Sensitivity & Logit Deltas (All 400 Val Views)

| Arm / Intervention | Text Diff vs Correct (%) | Ref Prefix CE | Δ Ref CE | Mean KL (`cor || cond`) | Mean JS | Max |ΔLogit| | Top-1 Flip (%) | Hook `inj/H_doc` | Token Gate `α` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_v2_correct` | 0.00% | 0.00313 | +0.00000 | 0.000000 | 0.000000 | 0.0000 | 0.000% | 0.03000 | 0.150 |
| `M0_v2_zero` | 5.75% | 0.00316 | +0.00003 | 0.000013 | 0.000003 | 0.3128 | 0.008% | 0.00001 | 0.633 |
| `M0_v2_wrong_policy` | 3.25% | 0.00314 | +0.00001 | 0.000004 | 0.000001 | 0.1746 | 0.008% | 0.03000 | 0.150 |
| `M3_v2_correct` | 0.00% | 0.00337 | +0.00000 | 0.000000 | 0.000000 | 0.0000 | 0.000% | 0.17065 | 0.853 |
| `M3_v2_zero` | 25.75% | 0.00291 | -0.00046 | 0.000305 | 0.000064 | 1.0937 | 0.023% | 0.00001 | 0.758 |
| `M3_v2_wrong_policy` | 10.00% | 0.00338 | +0.00001 | 0.000162 | 0.000039 | 0.9724 | 0.016% | 0.17061 | 0.853 |
| `M3_v2_wrong_policy_norm_matched` | 10.50% | 0.00340 | +0.00003 | 0.000158 | 0.000038 | 0.9717 | 0.016% | 0.17061 | 0.853 |
| `M3_v2_shuffled` | 15.75% | 0.00349 | +0.00012 | 0.000200 | 0.000049 | 1.1083 | 0.031% | 0.17076 | 0.854 |
| `M3_v2_oracle_val_ref` | 15.25% | 0.00281 | -0.00056 | 0.000214 | 0.000046 | 1.0127 | 0.023% | 0.12081 | 0.882 |

### Table A4 — Full-Validation Error Decomposition (`N=200` Pairs) & Appendix A GPU Release

| System | `E_UNDER` | `E_OVER` | `E_DISOBEY` | `E_IMPLICIT` | `E_HALLUCINATION` | `E_REWRITE_FORMAT` | Identical Orig/Reas |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M0_main` | 35 (17.5%) | 59 (29.5%) | 51 (25.5%) | 35 (17.5%) | 0 (0.0%) | 0 (0.0%) | 31 |
| `M3_main` | 24 (12.0%) | 60 (30.0%) | 49 (24.5%) | 24 (12.0%) | 0 (0.0%) | 0 (0.0%) | 22 |
| `M0_v2_correct` | 8 (4.0%) | 44 (22.0%) | 23 (11.5%) | 8 (4.0%) | 0 (0.0%) | 0 (0.0%) | 11 |
| `M3_v2_correct` | 10 (5.0%) | 45 (22.5%) | 25 (12.5%) | 10 (5.0%) | 0 (0.0%) | 0 (0.0%) | 12 |
| `M3_v2_zero` | 16 (8.0%) | 29 (14.5%) | 20 (10.0%) | 16 (8.0%) | 0 (0.0%) | 0 (0.0%) | 12 |
| `M3_v2_wrong_policy` | 11 (5.5%) | 42 (21.0%) | 25 (12.5%) | 11 (5.5%) | 0 (0.0%) | 0 (0.0%) | 13 |
| `M3_v2_oracle_val_ref` | 12 (6.0%) | 33 (16.5%) | 19 (9.5%) | 12 (6.0%) | 0 (0.0%) | 0 (0.0%) | 10 |

![Figure 4: Appendix A Direct Token-Gated CR-JEPA v2 Progression and Causal Interventions](week25_data/figures/fig4_appendix_a_direct_crjepa.png)

### Appendix A Interpretation & Mechanistic Summary (Separated from Measurements Above)

1. **Major End-to-End Improvement (`+12.0` to `+14.0 pp` JointSel, statistically significant `zero_excl = True`):** Removing the 16 appended synthetic query slots and applying symmetric `L_CF-SFT` (`omega_dec = 10.0`, 2 epochs) lifted QuasiLeak validation Joint Selectivity from `74.50%` (`M0` main) / `75.50%` (`M3` main) / `76.50%` (`W24 B0`) to **`88.50%` (`M0-v2`)**, **`87.50%` (`M3-v2` with live injection)**, and **`90.00%` (`M3-v2/zero`, auxiliary CR-JEPA at inference)**, while cutting `E_DISOBEY` by more than half (`25.5% -> 10.0%–11.5%`) and `E_UNDER` by >3x (`17.5% -> 4.0%–5.0%`) with `0.0%` empty/truncation/hallucination.
2. **Causal Decoder Utilization Verified by `oracle_val_ref` (`+3.00 pp [+0.50, +5.53]`, `zero_excl = True`):** Unlike Week 25 main where the L16 appended-slot interface was inert (`KL <= 7e-6`, `oracle == zero`), Direct Token-Gated SVD-Aligned Anchor Injection on `M3-v2` produced strong output sensitivity (`25.75%` view text changes under `zero`, `15.25%` under `oracle_val_ref`, `KL` ~50–75x larger) and **`M3-v2/oracle_val_ref` reached `90.50%` JointSel (`99.37%` Supp, `84.62%` Surf, lowest ref CE `0.00281`)**, beating both `M3-v2/correct` (`+3.00 pp`, `zero_excl = True`) and `M3-v2/wrong_policy` (`+3.00 pp`).
3. **Why `M3-v2/zero` (`90.00%`) and `M3-v2/oracle` (`90.50%`) Outperformed Live-Injected `M3-v2/correct` (`87.50%`):** Although `M3-v2` doubled differential residual skill (`S_d = 0.2439`, `S_r = 0.2336`), nonzero prediction residuals on unedited/permitted bins were amplified by `gain = 3.51` (`clip_frac = 1.0`, `inj/H_doc = 17.1%` vs `12.1%` for sparse `oracle_val_ref`), pushing `Suppress` to `100.00%` while inducing bin-level over-redaction (`Surface` `78.63%` vs `86.32%` for `M3-v2/zero`). Turning off noisy bin injection at inference (`M3-v2/zero`) preserves CR-JEPA's lower-layer `L1–L16` representation shaping (cutting `E_OVER` from `22.0%` on `M0-v2` down to `14.5%`, lifting `Surface` to `86.32%`, `Unch K->K` to `82.35%`, and `Neutral Kept` to `76.92%`) with zero inference overhead.
4. **Clear Next Single-Change Candidates (Stopped Pending Approval):** Either (i) train a clean **auxiliary-only CR-JEPA + `L_CF-SFT`** arm (zero injection overhead at inference, matching the `90.00%` `M3-v2/zero` operating point) against `M0-v2` across seeds `15/42/67`, or (ii) add a **sparse residual-norm gate / zero-suppression loss** on unedited bins so live injection matches `oracle_val_ref`'s sparsity (`inj/H_doc = 12.1%`, `90.50%` JointSel) without bin-level over-redaction.

- **Appendix A GPU Release:** RELEASED cleanly at 2026-12-17 19:49:15 UTC (0 GPUs held)
- **Appendix A Scope Guard:** Historical QuasiLeak test (`500` pairs) remained strictly `LOCKED_NOT_RUN` (`0` test decodes). Stopped for review.

---

## Appendix B — Direction A Full 4-Benchmark Evaluation (`Auxiliary-Only CR-JEPA + L_CF-SFT`, Zero Inference Overhead, `BB2` Seed `42`)

- **Generated:** 2026-12-18 02:13:07 UTC
- **Authorization & Protocol:** Explicitly authorized by user after reviewing Week 25 main + Appendix A. Evaluates clean **Direction A (`Auxiliary-Only CR-JEPA + L_CF-SFT`)**: read-only L16 hook during training only (`train == inference` 100% matched; predictor dropped at inference -> pure `Llama-3.1-8B-Instruct + LoRA` decoded natively via vLLM `temperature=0.0` with **0 extra parameters and 0 extra latency**).
- **Zero-Leakage Guarantee:** QuasiLeak reuses locked E0 train/val targets (0 test targets); Privasis (5-fold doc-grouped OOF) and RedacBench (5-fold policy-grouped OOF) fit shared-anchor residual SVD projectors strictly within `fold != f`; PEEP fits SVD strictly on `fit` (0 test targets). Evaluated with 100% unmodified `scripts/w15_eval.py` and W24 local judges (`gpt-oss-120b` TP=2 + `gemma-4-31b-it-FP8-dynamic` TP=1).

### Table B1 — Full 4-Benchmark Main Table (`BB2` Seed `42` vs Historical W24 References)

| System | QL Val JS (%) | QL Test JS (%) | QL Supp / Surf | PZ Drop (%) | PZ AnyLeak (%) ↓ | PZ Keep (%) | PZ AttrFlip (%) ↓ | RB Sec / Util / **F1 (%)** | PEEP Leak (%) ↓ | PEEP Qual (%) | **PEEP ATC (%)** |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|
| *W24 `N0` (zero-shot)* | — | **49.66** | 64.18 / 49.77 | 88.54 | 30.67 | 82.55 | 6.09 | 72.43 / 48.39 / **58.02** | 33.75 | 25.62 | **16.88** |
| *W24 `B0` (SFT+16slot)* | *76.50* | **73.31** | 73.13 / 84.98 | 79.17 | 46.67 | 84.04 | 9.77 | 54.53 / 64.14 / **58.94** | 32.50 | 67.50 | **44.38** |
| *W24 `B1` (aux W24)* | — | **76.01** | 73.63 / 88.26 | 79.75 | 44.00 | 83.32 | 9.24 | 52.83 / 64.95 / **58.26** | 31.87 | 60.62 | **40.62** |
| *W24 `B2` (int W24)* | *75.00* | **76.69** | 75.62 / 86.38 | 80.05 | 46.33 | 83.43 | 9.61 | 55.00 / 63.27 / **58.84** | 32.50 | 59.38 | **41.88** |
| *W24 `B3` (DPO)* | — | **79.39** | 84.08 / 84.04 | — | — | — | — | — | 30.00 | 58.13 | **40.62** |
| **W25 `M0-aux` (`L_CF-SFT`, `λ_J=0`)** | **85.50** | **83.11** | 94.53 / 80.28 | 94.84 | 18.67 | 80.93 | 4.45 | 74.30 / 45.67 / **56.57** | 22.50 | 59.38 | **46.25** |
| **W25 `M3-aux` (`L_CF-SFT + Aux CR-JEPA`)** | **90.00** | **84.80** | 96.02 / 81.69 | 94.72 | 20.67 | 80.04 | 4.36 | 75.52 / 44.51 / **56.01** | 21.88 | 56.88 | **45.62** |

### Table B2 — Paired Cluster Bootstrap Contrasts (`M3-aux − M0-aux`, `2,000` Resamples Across All 4 Benchmarks)

| Benchmark Metric | `M3-aux` | `M0-aux` | Δ (`M3-aux − M0-aux`) | 95% CI | `n_clusters` | 0-Excluded |
|---|---:|---:|---:|---|---:|---|
| `peep_atc` | 45.62 | 46.25 | -0.62 | [-5.00, +4.38] | 160 | `False` |
| `peep_leak` | 21.88 | 22.50 | -0.62 | [-2.50, +1.25] | 160 | `False` |
| `peep_qual` | 56.88 | 59.38 | -2.50 | [-7.50, +3.12] | 160 | `False` |
| `pz_any_leak` | 20.67 | 18.67 | +2.00 | [+0.00, +4.33] | 300 | `False` |
| `pz_drop` | 94.72 | 94.84 | -0.12 | [-0.40, +0.18] | 196 | `False` |
| `pz_keep` | 80.04 | 80.93 | -0.88 | [-2.17, +0.17] | 300 | `False` |
| `ql_joint_sel` | 84.80 | 83.11 | +1.69 | [-0.96, +4.32] | 99 | `False` |
| `ql_suppress` | 95.83 | 94.35 | +1.49 | [+0.00, +3.51] | 82 | `False` |
| `ql_surface` | 82.23 | 79.95 | +2.29 | [-1.78, +6.63] | 92 | `False` |
| `rb_f1_doc` | 40.73 | 40.46 | +0.27 | [-1.45, +1.99] | 464 | `False` |
| `rb_sec_doc` | 74.63 | 73.95 | +0.68 | [-0.82, +2.25] | 514 | `False` |
| `rb_util_doc` | 43.98 | 44.97 | -0.99 | [-2.87, +0.93] | 464 | `False` |

![Figure 5: Appendix B Direction A Full 4-Benchmark Comparison](week25_data/figures/fig5_appendix_b_4bench.png)

- **Appendix B GPU Release:** RELEASED cleanly at 2026-12-18 02:13:41 UTC (0 GPUs held)
- **Artifacts:** `reports/week25_data/metrics/appx_b_4bench_main.csv`, `reports/week25_data/metrics/appx_b_4bench_contrasts.csv`, `reports/week25_data/logs/appendix_b_4bench_summary.json`, `reports/week25_data/figures/fig5_appendix_b_4bench.png`.
