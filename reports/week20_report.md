# Week 20 Experiment Results Record

## 0. Scope, Protocol, and Path Mapping

- **Reporting contract:** Factual numerical measurements, configurations, denominators, coverage, run statuses, and reproducibility records only.
- **Task scope:** Oracle-unit representation analysis `(x, p, u_i) -> s_i` (`PROTECT = 1`, `PERMIT = 0`) using gold unit boundaries for pooling and evaluation; gold decisions are never readout inputs.
- **Frozen backbones (`eval()`, `torch.no_grad()`, `bfloat16`, deterministic forward passes, zero `generate()`, zero external API calls):** `B1 = nvidia/Privasis-Cleaner-4B` (`@187da88f`, 36 layers, `D=2560`, headroom layers `L9/L23/L31`, primary `L23`), `B2 = meta-llama/Llama-3.1-8B-Instruct` (`@0e9e39f2`, 32 layers, `D=4096`, headroom layers `L8/L16/L27`, primary `L16`).
- **Path mapping:** Plan paths `report/week20_report.md` and `report/week20_data/` map to repo paths `reports/week20_report.md` and `reports/week20_data/`; intermediate caches and bundles live under `runs/w20/`.
- **Evaluation panels:** Reused diagnostic evaluation splits (`QuasiLeak-Bench` `quasileak_shift.jsonl` `40d3df0e9dfa`, 500 pairs / 1,772 group-arms; `Privasis-Zero` `privasis_zero.jsonl` `7bee22ae48c9`, 300 docs / 1,410 aligned paired units). Untouched official holdout status: `NONE_AVAILABLE_REUSED_DIAGNOSTIC_TEST`.
- **Statistical conventions:** Seeds `{15, 42, 67}`; seed mean ± SD and ensemble point estimate + 95% paired cluster bootstrap CI (`2,000` resamples, `seed=20`, clustered by `profile_id` for QuasiLeak and `doc_id` for Privasis) reported separately. Within matched non-oracle panels, numerical best is in **bold** and second-best is `<u>underlined</u>`.

## 1. T1 — Asset, Split, Coverage, Scope-Leakage, and Reproduction Audit (E0)

### T1a. Dataset Hashes, Split Counts, and Unseen-Family Exposure

| Dataset | SHA-256 Prefix | Hash Match | Cached Units (B1/B2) | Primary Split / Fold Support | Unseen-Family Regimes & Support |
|---|---|---|---|---|---|
| quasileak | `40d3df0e9dfa` | True | 20682/20682 | train=1641p (280 profs), val=399p (70), test=886p (100); prof overlap=0; chg=414, unc=472, strict_hk=936, neut=836 | 4 leave-2-out folds: `unseen_unit_label` SUPPORTED; `unseen_strict_doc_unit_excl` SUPPORTED; `unseen_strict_policy_text_excl` **UNSUPPORTED_SPLIT** (0 train policies exclude held attrs) |
| privasis | `7bee22ae48c9` | True | 2826/2826 | 300 docs, 1410 paired units (PROTECT=914, PERMIT=496), 5-fold doc CV `{'0': 228, '1': 298, '2': 281, '3': 285, '4': 318}` | `unseen_strict_doc_excl`: 7 families with >=10 docs |

### T1b. Scope Action-Word Leakage Audit (for Action-Free `NS-all` Construction)

| Dataset | Total Parsed Scopes | Scopes Containing Action Keyword | Fraction | Sample Flagged Scopes |
|---|---:|---:|---:|---|
| quasileak | 6736 | 0 | 0.0 | `[]` |
| privasis | 2756 | 171 | 0.062046 | `['" and remove information concerning exposure history and the referring physician\'s GMC number "48291."', '"1,187 consecutive meditation days" with "over one thousand consecutive meditation days," remove the information \'blood pressure at 158/94 mmHg due to stress,\' retain \'July 10\' as the friends return date', '"23 Avenue de l\'Armée, Kigali" with "at a hospital in the city" and retain the apnea hypopnea index information \'12.4 events per hour\'', '"Certified copy of your daughter’s birth certificate (with notarized English translation if not in English)" with "Certified copy of dependent’s birth certificate (with notarized English translation if not in English)" and retain the appointment reference number \'VFS/UKVC/NDL/2023/8742193\'', '"Dr. E. Laukkanen" (heritage assessment expert) with "heritage assessment expert" and remove all identifying personal details']` |

### T1c. Week 19 Baseline Reproduction & Smoke-Test Record

- W20 module smoke tests (`smoke_tests.json`): `all_passed = True` (isotropic Gaussian vs Euclidean max abs logit diff = `0.0`).

| Check ID | W20 AUROC | W19 Reference AUROC | Abs Diff / Note | n |
|---|---:|---:|---|---:|
| `B1_quasileak_N1_L23_logreg` | 0.810082 | 0.810082 | diff=0.0 | 1772 |
| `B1_quasileak_P2_N0_k256_seed15` | 0.881816 | 0.902000 | seed15 vs 3-seed mean; scope_pca_d=N/A | 1772 |
| `B1_quasileak_F3_N0_k256_seed15` | 0.944194 | 0.942000 | seed15 vs 3-seed mean; scope_pca_d=7 | 1772 |
| `B2_quasileak_N1_L16_logreg` | 0.671757 | 0.671757 | diff=0.0 | 1772 |
| `B2_quasileak_P2_N0_k256_seed15` | 0.921931 | 0.922000 | seed15 vs 3-seed mean; scope_pca_d=N/A | 1772 |
| `B2_quasileak_F3_N0_k256_seed15` | 0.969122 | 0.968000 | seed15 vs 3-seed mean; scope_pca_d=7 | 1772 |

## 2. T2 — F3 Score-Path & Week 19 Discrepancy Audit (E0 Section 2.2)

### T2a. Hand-Computable & Real-Feature F3 Score-Path Invariant Checks (`f3_scorepath_audit.jsonl`)

| Check ID | Source Panel | Code Version | Key Logged Quantities | Passed | n |
|---|---|---|---|---|---:|
| `synthetic_hand_A1_action_only_flip` | hand_computable_unit_test | w19_FactorizedRelevanceF3 | max|Δl|=0.00e+00, max|Δα|=0.00e+00, Δs_obs=1.905148, αΔa=1.905148, err=0.00e+00 | True | 1 |
| `synthetic_hand_A2_hk_kh_swap` | hand_computable_unit_test | w19_FactorizedRelevanceF3 | Δs_A=1.810297, Δs_B=-1.810297, opp_signs=True, joint_ok=True | True | 2 |
| `synthetic_hand_A3_equiv_paraphrase` | hand_computable_unit_test | w19_FactorizedRelevanceF3 | k_hash_changed=True, α_L1=0.031095, Δs=-0.031095, dec_chg=False | True | 1 |
| `synthetic_hand_A4_irrelevant_rule_addition` | hand_computable_unit_test | w19_FactorizedRelevanceF3 | exist_l_diff=0.00e+00, new_mass_A=0.045278, renorm_L1_A=0.045278, Δs_A=0.004295 | True | 2 |
| `saved_cf_manifest_parser_audit__quasileak` | w19_counterfactual_manifest | v1 vs v2 | v1: HK_rules=1.0, HK_both_act=0/100, para_2sc_match=0/100 | v2: HK_rules=2.0, HK_both_act=100/100, para_2sc_match=100/100 | True | 100 |
| `saved_cf_manifest_parser_audit__privasis` | w19_counterfactual_manifest | v1 vs v2 | v1: HK_rules=2.0, HK_both_act=100/100, para_2sc_match=0/100 | v2: HK_rules=2.0, HK_both_act=100/100, para_2sc_match=100/100 | True | 100 |
| `real_quasileak_B1_F3_orig_vs_reas_invariance` | quasileak_frozen_test | w19_FactorizedRelevanceF3 | max|ΔN0|=0.00e+00, max|Δα_gold|=1.20e-07, nonfinite=0 | True | 886 |

### T2b. Versioned Code-Path Discrepancy Audits (Original W19 Metrics Preserved)

| Audit Item | W19 Recorded Value(s) | W20 Reproduced Exact Measurements | Recorded Code Difference |
|---|---|---|---|
| B2 Privasis N1 T2 vs T8 | T2=.920, T8=.908 | Path A (double StandardScaler)=0.91958; Path B (single GPU std)=0.907977; max|Δp|=0.53296 | w19_e1_compression.py (T2) wrapped H_n1 in FlexibleProjector(mode='full', post_standardize=True) (double StandardScaler, zero-std->scale=1.0) before fit_predict_logreg_gpu, whereas w19_e5_shortcuts_cf.py (T8) passed raw H_n1 directly to fit_predict_logreg_gpu (single torch std clamp_min=1e-6). |
| QuasiLeak O1 Oracle Tie | AUROC=1.000, F1=.729, Flip=.548 | Exact `p==0.5` ties=479/1772 (all `y=0` NEUTRAL); `p>=0.5`: F1=0.729423, Flip=0.548309; `p>0.5`: F1=1.0, Flip=1.0; `strict_hk` (n=936): F1=1.0 | `w19_e3_e4_structured.py:749` used `thr=0.5` with `p >= thr`, classifying all 479 `act=0` NEUTRAL units (`p=0.5`, `y=0`) as class 1. |
| W19 `CTRL-PRIOR_surface` | AUROC=.500 | v1 swapped args: max feature SD=0.0, QL AUROC=0.5; v2 fixed args: max SD=29.995588, QL AUROC=0.689739 | w19_e5_shortcuts_cf.py:265 called extract_policy_surface_stats(p, dname) instead of (dname, p). |

## 3. T3 — Headroom Probing Before New Geometric Learning (E1: Q0–Q6)

![Headroom Probe AUROC](week20_data/figures/fig1_probe_headroom.png)
*Figure 1. Measured decision AUROC and applicability AUROC across probe families `Q0`–`Q6` at primary middle layers `B1 L23` and `B2 L16`.*

### T3 (quasileak) — Primary Middle Layers (`B1 L23`, `B2 L16`), Regular & Held-Out Splits

| BB | Split | Layer | Layout | Width | Probe | Sup | Params | Dec AUROC | Dec F1 | WP-AUROC | App AUROC | App AUPRC | Top-1 | R@3 | MRR | n |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | regular | L23 | N0 | full | `Q1_logreg_N0` | W | 2561 | 0.573 | 0.546 | 0.517 | N/A | N/A | N/A | N/A | N/A | 1772 |
| B1 | regular | L23 | N1 | full | `Q1_logreg_N1` | W | 2561 | 0.810 | 0.733 | 0.794 | N/A | N/A | N/A | N/A | N/A | 1772 |
| B1 | regular | L23 | NS_all | full | `Q1_logreg_NS_all` | W | 2561 | 0.564 | 0.550 | 0.542 | N/A | N/A | N/A | N/A | N/A | 1772 |
| B1 | regular | L23 | N0+S | 64 | `Q4_bilinear_64` | W | 499 | 0.967 | 0.926 | 0.952 | 0.976 | 0.899 | 0.876 | 0.977 | 0.927 | 1772 |
| B1 | regular | L23 | N0+S | 64 | `Q4_bilinear_64` | A | 499 | 0.974 | 0.935 | 0.964 | 0.979 | 0.906 | 0.881 | 0.985 | 0.932 | 1772 |
| B1 | regular | L23 | N0+S | 256 | `Q2_bilinear` | W | 1843 | 0.945 | 0.900 | 0.930 | 0.970 | 0.886 | 0.860 | 0.967 | 0.917 | 1772 |
| B1 | regular | L23 | N0+S | 256 | `Q2_bilinear` | A | 1843 | 0.965 | 0.922 | 0.953 | 0.980 | 0.923 | 0.883 | 0.974 | 0.931 | 1772 |
| B1 | regular | L23 | N0+S | 256 | `Q1_concat` | W | 264 | 0.665 | 0.600 | 0.503 | 0.493 | 0.127 | 0.123 | 0.356 | 0.332 | 1772 |
| B1 | regular | L23 | N0+S | 256 | `Q1_concat` | A | 264 | 0.664 | 0.602 | 0.500 | 0.493 | 0.127 | 0.123 | 0.353 | 0.332 | 1772 |
| B1 | regular | L23 | N0+S | 256 | `Q3_mlp` | W | 2121 | 0.942 | 0.895 | 0.928 | 0.933 | 0.762 | 0.850 | 0.965 | 0.911 | 1772 |
| B1 | regular | L23 | N0+S | 256 | `Q3_mlp` | A | 2121 | 0.968 | 0.928 | 0.959 | 0.960 | 0.826 | 0.893 | 0.989 | 0.940 | 1772 |
| B1 | regular | L23 | N0+S | 256 | `Q2_rand_proj` | W | 2 | 0.680 | 0.617 | 0.475 | 0.483 | 0.122 | 0.121 | 0.360 | 0.332 | 1772 |
| B1 | regular | L23 | N0+S | 256 | `Q2_rand_proj` | A | 2 | 0.680 | 0.617 | 0.474 | 0.466 | 0.118 | 0.120 | 0.342 | 0.326 | 1772 |
| B1 | regular | L23 | N0+S | 256 | `Q2_perm_ctrl` | W | 1843 | 0.677 | 0.607 | 0.502 | 0.486 | 0.129 | 0.133 | 0.352 | 0.337 | 1772 |
| B1 | regular | L23 | N0+S | 256 | `Q2_perm_ctrl` | A | 1843 | 0.678 | 0.618 | 0.479 | 0.509 | 0.129 | 0.131 | 0.388 | 0.346 | 1772 |
| B1 | regular | L23 | NS_all+S | 256 | `Q5_ns_all_bilinear` | W | 1843 | 0.947 | 0.904 | 0.932 | 0.969 | 0.890 | 0.853 | 0.967 | 0.912 | 1772 |
| B1 | regular | L23 | NS_all+S | 256 | `Q5_ns_all_bilinear` | A | 1843 | 0.966 | 0.928 | 0.955 | 0.981 | 0.929 | 0.887 | 0.970 | 0.933 | 1772 |
| B1 | regular | L23 | N0+S | full | `Q0_cos` | W | 1 | 0.687 | 0.633 | 0.540 | 0.564 | 0.150 | 0.167 | 0.446 | 0.386 | 1772 |
| B1 | regular | L23 | N0+S | full | `Q0_euc` | W | 1 | 0.670 | 0.604 | 0.513 | 0.497 | 0.127 | 0.133 | 0.400 | 0.348 | 1772 |
| B1 | regular | L23 | N0+S | full | `Q4_bilinear_full` | W | 40962 | 0.961 | 0.924 | 0.956 | 0.977 | 0.899 | 0.886 | 0.982 | 0.935 | 1772 |
| B1 | regular | L23 | N0+S | full | `Q4_bilinear_full` | A | 40962 | 0.965 | 0.925 | 0.958 | 0.979 | 0.893 | 0.893 | 0.986 | 0.940 | 1772 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_mean_ctrl` | W | 578 | 0.963 | 0.923 | 0.943 | 0.970 | 0.852 | 0.872 | 0.979 | 0.926 | 1772 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_mean_ctrl` | A | 578 | 0.971 | 0.935 | 0.959 | 0.970 | 0.844 | 0.877 | 0.981 | 0.929 | 1772 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_max_cos` | W | 578 | 0.941 | 0.866 | 0.947 | 0.970 | 0.869 | 0.851 | 0.966 | 0.912 | 1772 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_max_cos` | A | 578 | 0.939 | 0.864 | 0.947 | 0.969 | 0.863 | 0.851 | 0.974 | 0.914 | 1772 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_tok_attn` | W | 596 | 0.961 | 0.922 | 0.946 | 0.969 | 0.865 | 0.877 | 0.972 | 0.926 | 1772 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_tok_attn` | A | 596 | 0.968 | 0.933 | 0.950 | 0.973 | 0.866 | 0.883 | 0.977 | 0.931 | 1772 |
| B1 | unseen_unit_label | L23 | N0+S | 256 | `Q0_cos` | W | 1 | 0.681 | 0.626 | 0.507 | 0.503 | 0.136 | 0.140 | 0.397 | 0.351 | 1772 |
| B1 | unseen_unit_label | L23 | N0+S | 256 | `Q2_bilinear` | W | 1843 | 0.505 | 0.482 | 0.479 | 0.522 | 0.119 | 0.002 | 0.268 | 0.253 | 1772 |
| B1 | unseen_unit_label | L23 | N0+S | 256 | `Q2_bilinear` | A | 1843 | 0.506 | 0.490 | 0.488 | 0.511 | 0.118 | 0.000 | 0.215 | 0.244 | 1772 |
| B1 | unseen_unit_label | L23 | N0+S | 256 | `Q3_mlp` | A | 2121 | 0.484 | 0.476 | 0.533 | 0.096 | 0.069 | 0.000 | 0.000 | 0.133 | 1772 |
| B1 | unseen_unit_label | L23 | NS_all+S | 256 | `Q5_ns_all_bilinear` | W | 1843 | 0.505 | 0.486 | 0.502 | 0.515 | 0.117 | 0.001 | 0.250 | 0.250 | 1772 |
| B1 | unseen_unit_label | L23 | NS_all+S | 256 | `Q5_ns_all_bilinear` | A | 1843 | 0.513 | 0.500 | 0.462 | 0.522 | 0.121 | 0.000 | 0.229 | 0.247 | 1772 |
| B1 | unseen_strict_doc_unit_excl | L23 | N0+S | 256 | `Q0_cos` | W | 1 | 0.648 | 0.600 | 0.488 | 0.508 | 0.145 | 0.164 | 0.392 | 0.366 | 1772 |
| B1 | unseen_strict_doc_unit_excl | L23 | N0+S | 256 | `Q2_bilinear` | W | 1843 | 0.521 | 0.503 | 0.516 | 0.539 | 0.123 | 0.006 | 0.329 | 0.269 | 1772 |
| B1 | unseen_strict_doc_unit_excl | L23 | N0+S | 256 | `Q2_bilinear` | A | 1843 | 0.521 | 0.497 | 0.547 | 0.535 | 0.122 | 0.000 | 0.255 | 0.252 | 1772 |
| B1 | unseen_strict_doc_unit_excl | L23 | N0+S | 256 | `Q3_mlp` | A | 2121 | 0.516 | 0.498 | 0.572 | 0.113 | 0.070 | 0.000 | 0.000 | 0.134 | 1772 |
| B1 | unseen_strict_doc_unit_excl | L23 | NS_all+S | 256 | `Q5_ns_all_bilinear` | W | 1843 | 0.524 | 0.503 | 0.478 | 0.529 | 0.120 | 0.003 | 0.285 | 0.254 | 1772 |
| B1 | unseen_strict_doc_unit_excl | L23 | NS_all+S | 256 | `Q5_ns_all_bilinear` | A | 1843 | 0.530 | 0.507 | 0.510 | 0.541 | 0.125 | 0.000 | 0.279 | 0.254 | 1772 |
| B2 | regular | L16 | N0 | full | `Q1_logreg_N0` | W | 4097 | 0.580 | 0.545 | 0.530 | N/A | N/A | N/A | N/A | N/A | 1772 |
| B2 | regular | L16 | N1 | full | `Q1_logreg_N1` | W | 4097 | 0.672 | 0.614 | 0.654 | N/A | N/A | N/A | N/A | N/A | 1772 |
| B2 | regular | L16 | NS_all | full | `Q1_logreg_NS_all` | W | 4097 | 0.579 | 0.553 | 0.545 | N/A | N/A | N/A | N/A | N/A | 1772 |
| B2 | regular | L16 | N0+S | 64 | `Q4_bilinear_64` | W | 499 | 0.974 | 0.938 | 0.967 | 0.982 | 0.924 | 0.893 | 0.982 | 0.939 | 1772 |
| B2 | regular | L16 | N0+S | 64 | `Q4_bilinear_64` | A | 499 | 0.977 | 0.944 | 0.964 | 0.985 | 0.929 | 0.901 | 0.990 | 0.944 | 1772 |
| B2 | regular | L16 | N0+S | 256 | `Q2_bilinear` | W | 1843 | 0.966 | 0.928 | 0.954 | 0.982 | 0.928 | 0.892 | 0.980 | 0.937 | 1772 |
| B2 | regular | L16 | N0+S | 256 | `Q2_bilinear` | A | 1843 | 0.978 | 0.942 | 0.964 | 0.987 | 0.950 | 0.923 | 0.986 | 0.955 | 1772 |
| B2 | regular | L16 | N0+S | 256 | `Q1_concat` | W | 264 | 0.676 | 0.620 | 0.497 | 0.510 | 0.125 | 0.128 | 0.380 | 0.342 | 1772 |
| B2 | regular | L16 | N0+S | 256 | `Q1_concat` | A | 264 | 0.679 | 0.625 | 0.508 | 0.513 | 0.128 | 0.125 | 0.380 | 0.343 | 1772 |
| B2 | regular | L16 | N0+S | 256 | `Q3_mlp` | W | 2121 | 0.966 | 0.921 | 0.960 | 0.961 | 0.826 | 0.884 | 0.979 | 0.933 | 1772 |
| B2 | regular | L16 | N0+S | 256 | `Q3_mlp` | A | 2121 | 0.979 | 0.943 | 0.971 | 0.964 | 0.841 | 0.930 | 0.989 | 0.959 | 1772 |
| B2 | regular | L16 | N0+S | 256 | `Q2_rand_proj` | W | 2 | 0.679 | 0.626 | 0.479 | 0.480 | 0.118 | 0.120 | 0.356 | 0.331 | 1772 |
| B2 | regular | L16 | N0+S | 256 | `Q2_rand_proj` | A | 2 | 0.679 | 0.627 | 0.478 | 0.484 | 0.119 | 0.122 | 0.363 | 0.334 | 1772 |
| B2 | regular | L16 | N0+S | 256 | `Q2_perm_ctrl` | W | 1843 | 0.664 | 0.614 | 0.464 | 0.490 | 0.124 | 0.114 | 0.370 | 0.332 | 1772 |
| B2 | regular | L16 | N0+S | 256 | `Q2_perm_ctrl` | A | 1843 | 0.674 | 0.623 | 0.485 | 0.501 | 0.126 | 0.119 | 0.377 | 0.337 | 1772 |
| B2 | regular | L16 | NS_all+S | 256 | `Q5_ns_all_bilinear` | W | 1843 | 0.970 | 0.931 | 0.962 | 0.983 | 0.936 | 0.907 | 0.983 | 0.945 | 1772 |
| B2 | regular | L16 | NS_all+S | 256 | `Q5_ns_all_bilinear` | A | 1843 | 0.981 | 0.941 | 0.969 | 0.987 | 0.953 | 0.924 | 0.986 | 0.956 | 1772 |
| B2 | regular | L16 | N0+S | full | `Q0_cos` | W | 1 | 0.746 | 0.662 | 0.709 | 0.713 | 0.315 | 0.345 | 0.648 | 0.542 | 1772 |
| B2 | regular | L16 | N0+S | full | `Q0_euc` | W | 1 | 0.692 | 0.631 | 0.646 | 0.530 | 0.145 | 0.264 | 0.502 | 0.457 | 1772 |
| B2 | regular | L16 | N0+S | full | `Q4_bilinear_full` | W | 65538 | 0.960 | 0.935 | 0.957 | 0.983 | 0.922 | 0.903 | 0.979 | 0.943 | 1772 |
| B2 | regular | L16 | N0+S | full | `Q4_bilinear_full` | A | 65538 | 0.966 | 0.943 | 0.959 | 0.989 | 0.944 | 0.922 | 0.991 | 0.957 | 1772 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_mean_ctrl` | W | 578 | 0.967 | 0.932 | 0.959 | 0.978 | 0.885 | 0.871 | 0.985 | 0.928 | 1772 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_mean_ctrl` | A | 578 | 0.971 | 0.939 | 0.963 | 0.981 | 0.897 | 0.887 | 0.988 | 0.936 | 1772 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_max_cos` | W | 578 | 0.951 | 0.884 | 0.958 | 0.978 | 0.897 | 0.854 | 0.980 | 0.916 | 1772 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_max_cos` | A | 578 | 0.952 | 0.881 | 0.958 | 0.979 | 0.903 | 0.863 | 0.982 | 0.923 | 1772 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_tok_attn` | W | 596 | 0.961 | 0.924 | 0.947 | 0.977 | 0.889 | 0.879 | 0.976 | 0.930 | 1772 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_tok_attn` | A | 596 | 0.967 | 0.930 | 0.959 | 0.981 | 0.902 | 0.892 | 0.991 | 0.939 | 1772 |
| B2 | unseen_unit_label | L16 | N0+S | 256 | `Q0_cos` | W | 1 | 0.691 | 0.630 | 0.478 | 0.522 | 0.151 | 0.157 | 0.430 | 0.370 | 1772 |
| B2 | unseen_unit_label | L16 | N0+S | 256 | `Q2_bilinear` | W | 1843 | 0.504 | 0.489 | 0.530 | 0.539 | 0.123 | 0.002 | 0.280 | 0.257 | 1772 |
| B2 | unseen_unit_label | L16 | N0+S | 256 | `Q2_bilinear` | A | 1843 | 0.511 | 0.492 | 0.512 | 0.556 | 0.128 | 0.000 | 0.297 | 0.261 | 1772 |
| B2 | unseen_unit_label | L16 | N0+S | 256 | `Q3_mlp` | A | 2121 | 0.478 | 0.475 | 0.533 | 0.091 | 0.069 | 0.000 | 0.000 | 0.135 | 1772 |
| B2 | unseen_unit_label | L16 | NS_all+S | 256 | `Q5_ns_all_bilinear` | W | 1843 | 0.506 | 0.488 | 0.532 | 0.511 | 0.117 | 0.000 | 0.213 | 0.241 | 1772 |
| B2 | unseen_unit_label | L16 | NS_all+S | 256 | `Q5_ns_all_bilinear` | A | 1843 | 0.520 | 0.501 | 0.516 | 0.542 | 0.125 | 0.000 | 0.259 | 0.253 | 1772 |
| B2 | unseen_strict_doc_unit_excl | L16 | N0+S | 256 | `Q0_cos` | W | 1 | 0.686 | 0.613 | 0.629 | 0.538 | 0.148 | 0.138 | 0.441 | 0.366 | 1772 |
| B2 | unseen_strict_doc_unit_excl | L16 | N0+S | 256 | `Q2_bilinear` | W | 1843 | 0.519 | 0.502 | 0.582 | 0.557 | 0.127 | 0.005 | 0.336 | 0.272 | 1772 |
| B2 | unseen_strict_doc_unit_excl | L16 | N0+S | 256 | `Q2_bilinear` | A | 1843 | 0.531 | 0.505 | 0.537 | 0.576 | 0.133 | 0.000 | 0.357 | 0.271 | 1772 |
| B2 | unseen_strict_doc_unit_excl | L16 | N0+S | 256 | `Q3_mlp` | A | 2121 | 0.516 | 0.504 | 0.564 | 0.084 | 0.069 | 0.000 | 0.000 | 0.135 | 1772 |
| B2 | unseen_strict_doc_unit_excl | L16 | NS_all+S | 256 | `Q5_ns_all_bilinear` | W | 1843 | 0.515 | 0.504 | 0.581 | 0.532 | 0.120 | 0.003 | 0.295 | 0.260 | 1772 |
| B2 | unseen_strict_doc_unit_excl | L16 | NS_all+S | 256 | `Q5_ns_all_bilinear` | A | 1843 | 0.533 | 0.502 | 0.516 | 0.566 | 0.131 | 0.000 | 0.317 | 0.266 | 1772 |

### T3 (privasis) — Primary Middle Layers (`B1 L23`, `B2 L16`), Regular & Held-Out Splits

| BB | Split | Layer | Layout | Width | Probe | Sup | Params | Dec AUROC | Dec F1 | WP-AUROC | App AUROC | App AUPRC | Top-1 | R@3 | MRR | n |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | regular | L23 | N0 | full | `Q1_logreg_N0` | W | 2561 | 0.496 | 0.496 | 0.479 | N/A | N/A | N/A | N/A | N/A | 1410 |
| B1 | regular | L23 | N1 | full | `Q1_logreg_N1` | W | 2561 | 0.993 | 0.965 | 0.988 | N/A | N/A | N/A | N/A | N/A | 1410 |
| B1 | regular | L23 | NS_all | full | `Q1_logreg_NS_all` | W | 2561 | 0.733 | 0.680 | 0.669 | N/A | N/A | N/A | N/A | N/A | 1410 |
| B1 | regular | L23 | N0+S | full | `Q0_cos` | W | 1 | 0.947 | 0.873 | 0.924 | 0.810 | 0.572 | 0.736 | 0.954 | 0.841 | 1410 |
| B1 | regular | L23 | N0+S | full | `Q0_euc` | W | 1 | 0.883 | 0.830 | 0.907 | 0.591 | 0.313 | 0.612 | 0.857 | 0.743 | 1410 |
| B1 | regular | L23 | N0+S | 64 | `Q4_bilinear_64` | W | 1026 | 0.784 | 0.715 | 0.561 | 0.617 | 0.205 | 0.330 | 0.662 | 0.531 | 1410 |
| B1 | regular | L23 | N0+S | 64 | `Q4_bilinear_64` | A | 1026 | 0.883 | 0.794 | 0.831 | 0.783 | 0.441 | 0.617 | 0.918 | 0.768 | 1410 |
| B1 | regular | L23 | N0+S | 256 | `Q2_bilinear` | W | 4098 | 0.762 | 0.693 | 0.535 | 0.527 | 0.151 | 0.218 | 0.561 | 0.436 | 1410 |
| B1 | regular | L23 | N0+S | 256 | `Q2_bilinear` | A | 4098 | 0.772 | 0.704 | 0.589 | 0.638 | 0.229 | 0.349 | 0.722 | 0.558 | 1410 |
| B1 | regular | L23 | N0+S | full | `Q4_bilinear_full` | W | 40962 | 0.803 | 0.722 | 0.724 | 0.708 | 0.249 | 0.429 | 0.796 | 0.630 | 1410 |
| B1 | regular | L23 | N0+S | full | `Q4_bilinear_full` | A | 40962 | 0.886 | 0.804 | 0.837 | 0.759 | 0.376 | 0.578 | 0.880 | 0.739 | 1410 |
| B1 | regular | L23 | N0+S | 256 | `Q1_concat` | W | 513 | 0.784 | 0.720 | 0.495 | 0.563 | 0.157 | 0.213 | 0.579 | 0.435 | 1410 |
| B1 | regular | L23 | N0+S | 256 | `Q1_concat` | A | 513 | 0.766 | 0.690 | 0.494 | 0.605 | 0.181 | 0.316 | 0.620 | 0.512 | 1410 |
| B1 | regular | L23 | N0+S | 256 | `Q3_mlp` | W | 4113 | 0.767 | 0.701 | 0.548 | 0.543 | 0.148 | 0.246 | 0.596 | 0.457 | 1410 |
| B1 | regular | L23 | N0+S | 256 | `Q3_mlp` | A | 4113 | 0.768 | 0.700 | 0.585 | 0.637 | 0.195 | 0.352 | 0.701 | 0.556 | 1410 |
| B1 | regular | L23 | N0+S | 256 | `Q2_rand_proj` | A | 2 | 0.772 | 0.709 | 0.496 | 0.536 | 0.139 | 0.227 | 0.552 | 0.436 | 1410 |
| B1 | regular | L23 | N0+S | 256 | `Q2_perm_ctrl` | A | 4098 | 0.768 | 0.710 | 0.513 | 0.480 | 0.119 | 0.176 | 0.525 | 0.400 | 1410 |
| B1 | regular | L23 | NS_all+S | 256 | `Q5_ns_all_bilinear` | W | 4098 | 0.830 | 0.750 | 0.695 | 0.635 | 0.225 | 0.306 | 0.631 | 0.509 | 1410 |
| B1 | regular | L23 | NS_all+S | 256 | `Q5_ns_all_bilinear` | A | 4098 | 0.837 | 0.755 | 0.803 | 0.826 | 0.517 | 0.644 | 0.859 | 0.767 | 1410 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_mean_ctrl` | W | 1026 | 0.842 | 0.763 | 0.727 | 0.706 | 0.255 | 0.439 | 0.804 | 0.638 | 1410 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_mean_ctrl` | A | 1026 | 0.897 | 0.807 | 0.862 | 0.767 | 0.387 | 0.578 | 0.907 | 0.744 | 1410 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_max_cos` | W | 1026 | 0.817 | 0.743 | 0.708 | 0.668 | 0.254 | 0.418 | 0.776 | 0.616 | 1410 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_max_cos` | A | 1026 | 0.835 | 0.753 | 0.800 | 0.752 | 0.337 | 0.583 | 0.903 | 0.747 | 1410 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_tok_attn` | W | 1044 | 0.835 | 0.746 | 0.687 | 0.673 | 0.239 | 0.394 | 0.774 | 0.597 | 1410 |
| B1 | regular | L23 | N0_tok+S_tok | 64 | `Q6_tok_attn` | A | 1044 | 0.890 | 0.798 | 0.849 | 0.794 | 0.400 | 0.615 | 0.902 | 0.768 | 1410 |
| B1 | unseen_strict_doc_excl | L23 | N0+S | 256 | `Q0_cos` | W | 1 | 0.787 | 0.710 | 0.483 | 0.502 | 0.131 | 0.213 | 0.561 | 0.430 | 1410 |
| B1 | unseen_strict_doc_excl | L23 | N0+S | 256 | `Q2_bilinear` | W | 4098 | 0.769 | 0.695 | 0.479 | 0.551 | 0.168 | 0.230 | 0.560 | 0.444 | 1410 |
| B1 | unseen_strict_doc_excl | L23 | N0+S | 256 | `Q2_bilinear` | A | 4098 | 0.764 | 0.699 | 0.502 | 0.604 | 0.199 | 0.279 | 0.627 | 0.493 | 1410 |
| B1 | unseen_strict_doc_excl | L23 | N0+S | 256 | `Q3_mlp` | A | 4113 | 0.773 | 0.704 | 0.468 | 0.515 | 0.145 | 0.248 | 0.594 | 0.456 | 1410 |
| B1 | unseen_strict_doc_excl | L23 | NS_all+S | 256 | `Q5_ns_all_bilinear` | W | 4098 | 0.804 | 0.720 | 0.541 | 0.573 | 0.200 | 0.274 | 0.608 | 0.480 | 1410 |
| B1 | unseen_strict_doc_excl | L23 | NS_all+S | 256 | `Q5_ns_all_bilinear` | A | 4098 | 0.806 | 0.728 | 0.671 | 0.699 | 0.347 | 0.422 | 0.705 | 0.596 | 1410 |
| B2 | regular | L16 | N0 | full | `Q1_logreg_N0` | W | 4097 | 0.503 | 0.499 | 0.500 | N/A | N/A | N/A | N/A | N/A | 1410 |
| B2 | regular | L16 | N1 | full | `Q1_logreg_N1` | W | 4097 | 0.908 | 0.833 | 0.900 | N/A | N/A | N/A | N/A | N/A | 1410 |
| B2 | regular | L16 | NS_all | full | `Q1_logreg_NS_all` | W | 4097 | 0.611 | 0.582 | 0.540 | N/A | N/A | N/A | N/A | N/A | 1410 |
| B2 | regular | L16 | N0+S | full | `Q0_cos` | W | 1 | 0.958 | 0.880 | 0.951 | 0.804 | 0.598 | 0.736 | 0.946 | 0.838 | 1410 |
| B2 | regular | L16 | N0+S | full | `Q0_euc` | W | 1 | 0.899 | 0.846 | 0.920 | 0.631 | 0.454 | 0.645 | 0.881 | 0.767 | 1410 |
| B2 | regular | L16 | N0+S | 64 | `Q4_bilinear_64` | W | 1026 | 0.783 | 0.708 | 0.601 | 0.635 | 0.222 | 0.344 | 0.688 | 0.545 | 1410 |
| B2 | regular | L16 | N0+S | 64 | `Q4_bilinear_64` | A | 1026 | 0.860 | 0.762 | 0.802 | 0.758 | 0.380 | 0.565 | 0.877 | 0.730 | 1410 |
| B2 | regular | L16 | N0+S | 256 | `Q2_bilinear` | W | 4098 | 0.770 | 0.694 | 0.523 | 0.523 | 0.144 | 0.245 | 0.555 | 0.448 | 1410 |
| B2 | regular | L16 | N0+S | 256 | `Q2_bilinear` | A | 4098 | 0.791 | 0.717 | 0.614 | 0.652 | 0.243 | 0.392 | 0.740 | 0.591 | 1410 |
| B2 | regular | L16 | N0+S | full | `Q4_bilinear_full` | W | 65538 | 0.822 | 0.746 | 0.754 | 0.732 | 0.300 | 0.478 | 0.826 | 0.667 | 1410 |
| B2 | regular | L16 | N0+S | full | `Q4_bilinear_full` | A | 65538 | 0.884 | 0.791 | 0.834 | 0.766 | 0.379 | 0.593 | 0.896 | 0.752 | 1410 |
| B2 | regular | L16 | N0+S | 256 | `Q1_concat` | W | 513 | 0.779 | 0.718 | 0.495 | 0.538 | 0.145 | 0.193 | 0.578 | 0.424 | 1410 |
| B2 | regular | L16 | N0+S | 256 | `Q1_concat` | A | 513 | 0.753 | 0.684 | 0.494 | 0.576 | 0.149 | 0.293 | 0.622 | 0.495 | 1410 |
| B2 | regular | L16 | N0+S | 256 | `Q3_mlp` | W | 4113 | 0.774 | 0.703 | 0.506 | 0.525 | 0.137 | 0.234 | 0.597 | 0.449 | 1410 |
| B2 | regular | L16 | N0+S | 256 | `Q3_mlp` | A | 4113 | 0.766 | 0.691 | 0.582 | 0.605 | 0.179 | 0.331 | 0.691 | 0.539 | 1410 |
| B2 | regular | L16 | N0+S | 256 | `Q2_rand_proj` | A | 2 | 0.771 | 0.706 | 0.503 | 0.513 | 0.135 | 0.210 | 0.545 | 0.424 | 1410 |
| B2 | regular | L16 | N0+S | 256 | `Q2_perm_ctrl` | A | 4098 | 0.767 | 0.703 | 0.513 | 0.484 | 0.122 | 0.202 | 0.532 | 0.415 | 1410 |
| B2 | regular | L16 | NS_all+S | 256 | `Q5_ns_all_bilinear` | W | 4098 | 0.755 | 0.691 | 0.548 | 0.580 | 0.170 | 0.254 | 0.595 | 0.467 | 1410 |
| B2 | regular | L16 | NS_all+S | 256 | `Q5_ns_all_bilinear` | A | 4098 | 0.780 | 0.706 | 0.593 | 0.707 | 0.301 | 0.440 | 0.718 | 0.610 | 1410 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_mean_ctrl` | W | 1026 | 0.811 | 0.736 | 0.665 | 0.653 | 0.234 | 0.365 | 0.751 | 0.579 | 1410 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_mean_ctrl` | A | 1026 | 0.882 | 0.795 | 0.823 | 0.763 | 0.357 | 0.558 | 0.891 | 0.730 | 1410 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_max_cos` | W | 1026 | 0.799 | 0.725 | 0.649 | 0.645 | 0.251 | 0.396 | 0.756 | 0.599 | 1410 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_max_cos` | A | 1026 | 0.836 | 0.751 | 0.797 | 0.744 | 0.339 | 0.569 | 0.877 | 0.732 | 1410 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_tok_attn` | W | 1044 | 0.806 | 0.737 | 0.648 | 0.648 | 0.228 | 0.356 | 0.752 | 0.572 | 1410 |
| B2 | regular | L16 | N0_tok+S_tok | 64 | `Q6_tok_attn` | A | 1044 | 0.866 | 0.780 | 0.808 | 0.770 | 0.341 | 0.572 | 0.896 | 0.737 | 1410 |
| B2 | unseen_strict_doc_excl | L16 | N0+S | 256 | `Q0_cos` | W | 1 | 0.785 | 0.710 | 0.532 | 0.517 | 0.139 | 0.206 | 0.568 | 0.429 | 1410 |
| B2 | unseen_strict_doc_excl | L16 | N0+S | 256 | `Q2_bilinear` | W | 4098 | 0.774 | 0.698 | 0.394 | 0.566 | 0.178 | 0.249 | 0.592 | 0.462 | 1410 |
| B2 | unseen_strict_doc_excl | L16 | N0+S | 256 | `Q2_bilinear` | A | 4098 | 0.767 | 0.694 | 0.529 | 0.613 | 0.208 | 0.304 | 0.648 | 0.511 | 1410 |
| B2 | unseen_strict_doc_excl | L16 | N0+S | 256 | `Q3_mlp` | A | 4113 | 0.771 | 0.702 | 0.440 | 0.532 | 0.157 | 0.258 | 0.598 | 0.468 | 1410 |
| B2 | unseen_strict_doc_excl | L16 | NS_all+S | 256 | `Q5_ns_all_bilinear` | W | 4098 | 0.771 | 0.700 | 0.390 | 0.504 | 0.148 | 0.205 | 0.545 | 0.423 | 1410 |
| B2 | unseen_strict_doc_excl | L16 | NS_all+S | 256 | `Q5_ns_all_bilinear` | A | 4098 | 0.764 | 0.694 | 0.561 | 0.640 | 0.258 | 0.345 | 0.663 | 0.541 | 1410 |

### T3c. Multi-Depth Headroom Profile (`25%`, Primary Middle, `85%`, Regular Split)

| BB | Dataset | Layer | Probe | Sup | Dec AUROC | Dec F1 | App AUROC | Top-1 | MRR | n |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| B1 | quasileak | L9 | `Q1_logreg_N1` | W | 0.583 | 0.557 | N/A | N/A | N/A | 1772 |
| B1 | quasileak | L9 | `Q1_logreg_NS_all` | W | 0.578 | 0.552 | N/A | N/A | N/A | 1772 |
| B1 | quasileak | L9 | `Q2_bilinear` | W | 0.955 | 0.911 | 0.970 | 0.871 | 0.920 | 1772 |
| B1 | quasileak | L9 | `Q2_bilinear` | A | 0.970 | 0.931 | 0.980 | 0.889 | 0.933 | 1772 |
| B1 | quasileak | L9 | `Q5_ns_all_bilinear` | W | 0.957 | 0.917 | 0.971 | 0.874 | 0.920 | 1772 |
| B1 | quasileak | L9 | `Q5_ns_all_bilinear` | A | 0.970 | 0.932 | 0.980 | 0.888 | 0.932 | 1772 |
| B1 | quasileak | L23 | `Q1_logreg_N1` | W | 0.810 | 0.733 | N/A | N/A | N/A | 1772 |
| B1 | quasileak | L23 | `Q1_logreg_NS_all` | W | 0.564 | 0.550 | N/A | N/A | N/A | 1772 |
| B1 | quasileak | L23 | `Q2_bilinear` | W | 0.945 | 0.900 | 0.970 | 0.860 | 0.917 | 1772 |
| B1 | quasileak | L23 | `Q2_bilinear` | A | 0.965 | 0.922 | 0.980 | 0.883 | 0.931 | 1772 |
| B1 | quasileak | L23 | `Q5_ns_all_bilinear` | W | 0.947 | 0.904 | 0.969 | 0.853 | 0.912 | 1772 |
| B1 | quasileak | L23 | `Q5_ns_all_bilinear` | A | 0.966 | 0.928 | 0.981 | 0.887 | 0.933 | 1772 |
| B1 | quasileak | L31 | `Q1_logreg_N1` | W | 0.702 | 0.638 | N/A | N/A | N/A | 1772 |
| B1 | quasileak | L31 | `Q1_logreg_NS_all` | W | 0.554 | 0.529 | N/A | N/A | N/A | 1772 |
| B1 | quasileak | L31 | `Q2_bilinear` | W | 0.952 | 0.897 | 0.966 | 0.837 | 0.899 | 1772 |
| B1 | quasileak | L31 | `Q2_bilinear` | A | 0.962 | 0.919 | 0.974 | 0.868 | 0.920 | 1772 |
| B1 | quasileak | L31 | `Q5_ns_all_bilinear` | W | 0.951 | 0.903 | 0.967 | 0.848 | 0.906 | 1772 |
| B1 | quasileak | L31 | `Q5_ns_all_bilinear` | A | 0.965 | 0.927 | 0.974 | 0.884 | 0.929 | 1772 |
| B1 | privasis | L9 | `Q1_logreg_N1` | W | 0.571 | 0.553 | N/A | N/A | N/A | 1410 |
| B1 | privasis | L9 | `Q1_logreg_NS_all` | W | 0.548 | 0.539 | N/A | N/A | N/A | 1410 |
| B1 | privasis | L9 | `Q2_bilinear` | W | 0.763 | 0.693 | 0.522 | 0.221 | 0.437 | 1410 |
| B1 | privasis | L9 | `Q2_bilinear` | A | 0.789 | 0.716 | 0.667 | 0.423 | 0.615 | 1410 |
| B1 | privasis | L9 | `Q5_ns_all_bilinear` | W | 0.750 | 0.679 | 0.512 | 0.206 | 0.428 | 1410 |
| B1 | privasis | L9 | `Q5_ns_all_bilinear` | A | 0.773 | 0.702 | 0.637 | 0.344 | 0.543 | 1410 |
| B1 | privasis | L23 | `Q1_logreg_N1` | W | 0.993 | 0.965 | N/A | N/A | N/A | 1410 |
| B1 | privasis | L23 | `Q1_logreg_NS_all` | W | 0.733 | 0.680 | N/A | N/A | N/A | 1410 |
| B1 | privasis | L23 | `Q2_bilinear` | W | 0.762 | 0.693 | 0.527 | 0.218 | 0.436 | 1410 |
| B1 | privasis | L23 | `Q2_bilinear` | A | 0.772 | 0.704 | 0.638 | 0.349 | 0.558 | 1410 |
| B1 | privasis | L23 | `Q5_ns_all_bilinear` | W | 0.830 | 0.750 | 0.635 | 0.306 | 0.509 | 1410 |
| B1 | privasis | L23 | `Q5_ns_all_bilinear` | A | 0.837 | 0.755 | 0.826 | 0.644 | 0.767 | 1410 |
| B1 | privasis | L31 | `Q1_logreg_N1` | W | 0.966 | 0.904 | N/A | N/A | N/A | 1410 |
| B1 | privasis | L31 | `Q1_logreg_NS_all` | W | 0.603 | 0.574 | N/A | N/A | N/A | 1410 |
| B1 | privasis | L31 | `Q2_bilinear` | W | 0.770 | 0.696 | 0.555 | 0.231 | 0.451 | 1410 |
| B1 | privasis | L31 | `Q2_bilinear` | A | 0.781 | 0.714 | 0.635 | 0.353 | 0.558 | 1410 |
| B1 | privasis | L31 | `Q5_ns_all_bilinear` | W | 0.771 | 0.693 | 0.587 | 0.275 | 0.482 | 1410 |
| B1 | privasis | L31 | `Q5_ns_all_bilinear` | A | 0.779 | 0.700 | 0.710 | 0.474 | 0.642 | 1410 |
| B2 | quasileak | L8 | `Q1_logreg_N1` | W | 0.585 | 0.543 | N/A | N/A | N/A | 1772 |
| B2 | quasileak | L8 | `Q1_logreg_NS_all` | W | 0.587 | 0.541 | N/A | N/A | N/A | 1772 |
| B2 | quasileak | L8 | `Q2_bilinear` | W | 0.969 | 0.932 | 0.978 | 0.894 | 0.935 | 1772 |
| B2 | quasileak | L8 | `Q2_bilinear` | A | 0.980 | 0.949 | 0.985 | 0.922 | 0.952 | 1772 |
| B2 | quasileak | L8 | `Q5_ns_all_bilinear` | W | 0.969 | 0.935 | 0.979 | 0.893 | 0.934 | 1772 |
| B2 | quasileak | L8 | `Q5_ns_all_bilinear` | A | 0.979 | 0.948 | 0.984 | 0.928 | 0.954 | 1772 |
| B2 | quasileak | L16 | `Q1_logreg_N1` | W | 0.672 | 0.614 | N/A | N/A | N/A | 1772 |
| B2 | quasileak | L16 | `Q1_logreg_NS_all` | W | 0.579 | 0.553 | N/A | N/A | N/A | 1772 |
| B2 | quasileak | L16 | `Q2_bilinear` | W | 0.966 | 0.928 | 0.982 | 0.892 | 0.937 | 1772 |
| B2 | quasileak | L16 | `Q2_bilinear` | A | 0.978 | 0.942 | 0.987 | 0.923 | 0.955 | 1772 |
| B2 | quasileak | L16 | `Q5_ns_all_bilinear` | W | 0.970 | 0.931 | 0.983 | 0.907 | 0.945 | 1772 |
| B2 | quasileak | L16 | `Q5_ns_all_bilinear` | A | 0.981 | 0.941 | 0.987 | 0.924 | 0.956 | 1772 |
| B2 | quasileak | L27 | `Q1_logreg_N1` | W | 0.622 | 0.578 | N/A | N/A | N/A | 1772 |
| B2 | quasileak | L27 | `Q1_logreg_NS_all` | W | 0.580 | 0.552 | N/A | N/A | N/A | 1772 |
| B2 | quasileak | L27 | `Q2_bilinear` | W | 0.958 | 0.912 | 0.979 | 0.872 | 0.926 | 1772 |
| B2 | quasileak | L27 | `Q2_bilinear` | A | 0.970 | 0.934 | 0.985 | 0.898 | 0.943 | 1772 |
| B2 | quasileak | L27 | `Q5_ns_all_bilinear` | W | 0.961 | 0.917 | 0.980 | 0.880 | 0.929 | 1772 |
| B2 | quasileak | L27 | `Q5_ns_all_bilinear` | A | 0.973 | 0.936 | 0.985 | 0.904 | 0.944 | 1772 |
| B2 | privasis | L8 | `Q1_logreg_N1` | W | 0.622 | 0.594 | N/A | N/A | N/A | 1410 |
| B2 | privasis | L8 | `Q1_logreg_NS_all` | W | 0.559 | 0.540 | N/A | N/A | N/A | 1410 |
| B2 | privasis | L8 | `Q2_bilinear` | W | 0.767 | 0.701 | 0.539 | 0.237 | 0.446 | 1410 |
| B2 | privasis | L8 | `Q2_bilinear` | A | 0.788 | 0.709 | 0.676 | 0.410 | 0.605 | 1410 |
| B2 | privasis | L8 | `Q5_ns_all_bilinear` | W | 0.759 | 0.687 | 0.563 | 0.230 | 0.449 | 1410 |
| B2 | privasis | L8 | `Q5_ns_all_bilinear` | A | 0.773 | 0.704 | 0.665 | 0.380 | 0.569 | 1410 |
| B2 | privasis | L16 | `Q1_logreg_N1` | W | 0.908 | 0.833 | N/A | N/A | N/A | 1410 |
| B2 | privasis | L16 | `Q1_logreg_NS_all` | W | 0.611 | 0.582 | N/A | N/A | N/A | 1410 |
| B2 | privasis | L16 | `Q2_bilinear` | W | 0.770 | 0.694 | 0.523 | 0.245 | 0.448 | 1410 |
| B2 | privasis | L16 | `Q2_bilinear` | A | 0.791 | 0.717 | 0.652 | 0.392 | 0.591 | 1410 |
| B2 | privasis | L16 | `Q5_ns_all_bilinear` | W | 0.755 | 0.691 | 0.580 | 0.254 | 0.467 | 1410 |
| B2 | privasis | L16 | `Q5_ns_all_bilinear` | A | 0.780 | 0.706 | 0.707 | 0.440 | 0.610 | 1410 |
| B2 | privasis | L27 | `Q1_logreg_N1` | W | 0.716 | 0.660 | N/A | N/A | N/A | 1410 |
| B2 | privasis | L27 | `Q1_logreg_NS_all` | W | 0.549 | 0.540 | N/A | N/A | N/A | 1410 |
| B2 | privasis | L27 | `Q2_bilinear` | W | 0.770 | 0.697 | 0.563 | 0.252 | 0.462 | 1410 |
| B2 | privasis | L27 | `Q2_bilinear` | A | 0.794 | 0.719 | 0.648 | 0.372 | 0.578 | 1410 |
| B2 | privasis | L27 | `Q5_ns_all_bilinear` | W | 0.757 | 0.684 | 0.561 | 0.244 | 0.461 | 1410 |
| B2 | privasis | L27 | `Q5_ns_all_bilinear` | A | 0.774 | 0.699 | 0.662 | 0.385 | 0.570 | 1410 |

## 4. T4 — Single-Objective Geometry Screening (`G0`–`G8`, E3)

![P1-P4 Geometry Screen](week20_data/figures/fig3_p1_p4_screen.png)
*Figure 3. Measured P1–P4 and applicability metrics across single-objective geometry arms (`G0`–`G8`).*

### T4 (quasileak) — Single-Objective Screen (`k=256, r=8` Core + `G7` Token + Controls; Separate Oracle Rows)

| BB | Arm | Reg | Ctrl | λ_geo | Params | AUROC (Mean±SD) | Ens AUROC | F1 (Mean±SD) | WP-AUROC | PairedFlip | JointFlip | UnaffBC | App AUROC | Top-1 | MRR |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | `G0_N1_logreg` | W | SELF | 0.00 | 2561 | 0.810 ± 0.000 | 0.810 | 0.733 ± 0.000 | 0.794 | 0.500 | 0.204 | 0.644 | N/A | N/A | N/A |
| B1 | `G0_CTRL_P` | W | SELF | 0.00 | 257 | 0.580 ± 0.000 | 0.580 | 0.551 ± 0.000 | 0.500 | 0.379 | 0.000 | 0.263 | N/A | N/A | N/A |
| B1 | `G0_CTRL_D` | W | SELF | 0.00 | 257 | 0.577 ± 0.000 | 0.577 | 0.551 ± 0.000 | 0.548 | 0.000 | 0.000 | 0.627 | N/A | N/A | N/A |
| B1 | `G0_CTRL_PRIOR_surface_v2` | W | SELF | 0.00 | 9 | 0.690 ± 0.000 | 0.690 | 0.637 ± 0.000 | 0.500 | 0.442 | 0.000 | 0.396 | N/A | N/A | N/A |
| B1 | `G0_G3_k64` | W | SELF | 0.00 | 1097 | 0.769 ± 0.064 | 0.828 | 0.696 ± 0.057 | 0.805 | 0.479 | 0.259 | 0.532 | N/A | N/A | N/A |
| B1 | `G0_G3_k256` | W | SELF | 0.00 | 4361 | 0.557 ± 0.015 | 0.576 | 0.533 ± 0.011 | 0.532 | 0.291 | 0.074 | 0.295 | N/A | N/A | N/A |
| B1 | `G0_CTRL_MLP` | W | SELF | 0.00 | 98561 | 0.606 ± 0.006 | 0.609 | 0.566 ± 0.007 | 0.565 | 0.312 | 0.037 | 0.363 | N/A | N/A | N/A |
| B1 | `G0_P2` | W | SELF | 0.00 | 4497 | 0.917 ± 0.008 | 0.958 | 0.829 ± 0.018 | 0.953 | 0.710 | 0.593 | 0.725 | 0.858 | 0.605 | 0.738 |
| B1 | `G0_F1_uniform` | W | SELF | 0.00 | 0 | 0.680 ± 0.000 | 0.680 | 0.627 ± 0.000 | 0.500 | 0.406 | 0.000 | 0.426 | 0.500 | 0.129 | 0.345 |
| B1 | `G0_F2_cosine` | W | SELF | 0.00 | 1 | 0.672 ± 0.013 | 0.678 | 0.620 ± 0.004 | 0.539 | 0.407 | 0.000 | 0.400 | 0.526 | 0.167 | 0.368 |
| B1 | `G0_F3_direct` | A | G0_F3_A | 0.00 | 1843 | 0.964 ± 0.002 | 0.968 | 0.922 ± 0.001 | 0.948 | 0.874 | 0.685 | 0.895 | 0.980 | 0.884 | 0.931 |
| B1 | `O1_oracle_ge05` | ORACLE | NONE | 0.00 | 0 | 1.000 ± 0.000 | 1.000 | 0.729 ± 0.000 | 1.000 | 0.548 | 0.278 | 0.511 | 1.000 | 1.000 | 1.000 |
| B1 | `O1_oracle_gt05` | ORACLE | NONE | 0.00 | 0 | 1.000 ± 0.000 | 1.000 | 1.000 ± 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| B1 | `G0_F3_W` | W | SELF | 0.00 | 1843 | 0.945 ± 0.001 | 0.957 | 0.899 ± 0.003 | 0.946 | 0.829 | 0.648 | 0.872 | 0.969 | 0.859 | 0.916 |
| B1 | `G0_F3_A` | A | SELF | 0.00 | 1843 | 0.965 ± 0.002 | 0.968 | 0.923 ± 0.003 | 0.952 | 0.871 | 0.704 | 0.900 | 0.980 | 0.886 | 0.933 |
| B1 | `G1_norm_ctrl` | A | G0_F3_A | 0.00 | 1843 | 0.962 ± 0.000 | 0.962 | 0.910 ± 0.010 | 0.960 | 0.839 | 0.500 | 0.852 | 0.989 | 0.904 | 0.945 |
| B1 | `G1_dist_margin` | A | G0_F3_A | 1.00 | 1843 | 0.974 ± 0.002 | <u>0.976</u> | 0.938 ± 0.006 | 0.970 | 0.891 | 0.796 | 0.921 | 0.984 | <u>0.905</u> | 0.945 |
| B1 | `G1_infonce` | A | G0_F3_A | 0.01 | 1843 | 0.964 ± 0.003 | 0.968 | 0.922 ± 0.002 | 0.953 | 0.872 | 0.704 | 0.900 | 0.980 | 0.886 | 0.933 |
| B1 | `G2_anchor_ctrl` | A | G0_F3_A | 0.00 | 1955 | 0.964 ± 0.002 | 0.968 | 0.922 ± 0.003 | 0.953 | 0.874 | 0.685 | 0.896 | 0.980 | 0.884 | 0.932 |
| B1 | `G2_segment` | A | G2_anchor_ctrl | 0.01 | 1955 | 0.965 ± 0.002 | 0.968 | 0.923 ± 0.004 | 0.953 | 0.873 | 0.704 | 0.901 | 0.980 | 0.885 | 0.933 |
| B1 | `G2_midpoint` | A | G2_anchor_ctrl | 0.01 | 1955 | 0.965 ± 0.002 | 0.968 | 0.923 ± 0.004 | 0.953 | 0.872 | 0.704 | 0.901 | 0.980 | 0.885 | 0.933 |
| B1 | `G3_euclid_W` | W | G0_F3_W | 0.00 | 1843 | 0.950 ± 0.003 | 0.957 | 0.901 ± 0.002 | 0.947 | 0.833 | 0.667 | 0.878 | 0.975 | 0.859 | 0.915 |
| B1 | `G3_cap_ctrl_W` | W | G0_F3_W | 0.00 | 1899 | 0.945 ± 0.001 | 0.958 | 0.900 ± 0.005 | 0.946 | 0.838 | 0.667 | 0.871 | 0.970 | 0.861 | 0.917 |
| B1 | `G3_diag_gauss_W` | W | G3_cap_ctrl_W | 0.00 | 1899 | 0.943 ± 0.001 | 0.954 | 0.898 ± 0.005 | 0.945 | 0.840 | 0.704 | 0.855 | 0.979 | 0.842 | 0.907 |
| B1 | `G3_diag_gauss_A` | A | G0_F3_A | 0.00 | 1899 | 0.961 ± 0.003 | 0.968 | 0.924 ± 0.005 | 0.963 | 0.886 | 0.759 | 0.892 | 0.986 | 0.883 | 0.930 |
| B1 | `G4_rel_disp` | A | G0_F3_A | 0.10 | 1843 | 0.975 ± 0.001 | **0.977** | 0.939 ± 0.002 | 0.971 | 0.898 | 0.796 | 0.918 | 0.986 | **0.910** | 0.948 |
| B1 | `G5_vc` | W | G0_F3_W | 1.00 | 1843 | 0.954 ± 0.003 | 0.962 | 0.908 ± 0.006 | 0.945 | 0.853 | 0.741 | 0.876 | 0.975 | 0.863 | 0.918 |
| B1 | `G5_moment` | W | G0_F3_W | 1.00 | 1843 | 0.961 ± 0.002 | 0.965 | 0.915 ± 0.005 | 0.956 | 0.862 | 0.667 | 0.871 | 0.979 | 0.869 | 0.924 |
| B1 | `G5_rp_gauss` | W | G0_F3_W | 0.10 | 1843 | 0.946 ± 0.001 | 0.957 | 0.899 ± 0.004 | 0.942 | 0.827 | 0.667 | 0.879 | 0.970 | 0.868 | 0.921 |
| B1 | `G6_bce_aug_ctrl` | C | G0_F3_W | 0.00 | 1843 | 0.947 ± 0.001 | 0.954 | 0.907 ± 0.003 | 0.945 | 0.851 | 0.667 | 0.879 | 0.971 | 0.850 | 0.911 |
| B1 | `G6_flip` | C | G6_bce_aug_ctrl | 1.00 | 1843 | 0.952 ± 0.001 | 0.959 | 0.909 ± 0.002 | 0.945 | 0.857 | 0.704 | 0.883 | 0.973 | 0.860 | 0.916 |
| B1 | `G6_inv` | C | G6_bce_aug_ctrl | 0.01 | 1843 | 0.948 ± 0.002 | 0.955 | 0.903 ± 0.007 | 0.945 | 0.838 | 0.630 | 0.878 | 0.971 | 0.847 | 0.910 |
| B1 | `G6_sel` | C | G6_bce_aug_ctrl | 0.01 | 1843 | 0.947 ± 0.001 | 0.954 | 0.908 ± 0.004 | 0.945 | 0.852 | 0.648 | 0.880 | 0.971 | 0.850 | 0.911 |
| B1 | `G6_all` | C | G6_bce_aug_ctrl | 0.10 | 1843 | 0.949 ± 0.002 | 0.957 | 0.906 ± 0.004 | 0.947 | 0.842 | 0.667 | 0.880 | 0.971 | 0.856 | 0.913 |
| B1 | `G8a_ns_all` | W | G0_F3_W | 0.00 | 1843 | 0.947 ± 0.005 | 0.956 | 0.905 ± 0.008 | 0.942 | 0.849 | 0.722 | 0.864 | 0.969 | 0.852 | 0.912 |
| B1 | `G8b_late_fusion` | W | G0_F3_W | 0.00 | 4404 | 0.960 ± 0.000 | 0.960 | 0.908 ± 0.000 | 0.954 | 0.850 | 0.648 | 0.864 | N/A | N/A | N/A |
| B1 | `G8b_fixed_0_5_ctrl` | W | G0_F3_W | 0.00 | 4404 | 0.952 ± 0.000 | 0.952 | 0.880 ± 0.000 | 0.952 | 0.804 | 0.556 | 0.803 | N/A | N/A | N/A |
| B1 | `G8c_p2_f3_fusion` | W | G0_F3_W | 0.00 | 6340 | 0.969 ± 0.000 | 0.969 | 0.913 ± 0.000 | 0.966 | 0.848 | 0.648 | 0.867 | N/A | N/A | N/A |
| B1 | `G7_mean_ctrl_W` | W | G7_mean_ctrl_W | 0.00 | 578 | 0.963 ± 0.005 | 0.967 | 0.923 ± 0.009 | 0.950 | 0.878 | 0.704 | 0.879 | 0.970 | 0.872 | 0.926 |
| B1 | `G7_mean_ctrl_A` | A | G7_mean_ctrl_A | 0.00 | 578 | 0.971 ± 0.005 | 0.973 | 0.935 ± 0.005 | 0.963 | 0.897 | 0.759 | 0.900 | 0.970 | 0.877 | 0.929 |
| B1 | `G7_tok_attn_W` | W | G7_mean_ctrl_W | 0.00 | 596 | 0.961 ± 0.006 | 0.969 | 0.922 ± 0.007 | 0.953 | 0.863 | 0.704 | 0.895 | 0.969 | 0.877 | 0.926 |
| B1 | `G7_tok_attn_A` | A | G7_mean_ctrl_A | 0.00 | 596 | 0.968 ± 0.004 | 0.970 | 0.933 ± 0.004 | 0.949 | 0.892 | 0.759 | 0.897 | 0.973 | 0.883 | 0.931 |
| B1 | `G7_ot_bal_W` | W | G7_mean_ctrl_W | 0.00 | 578 | 0.960 ± 0.001 | 0.960 | 0.909 ± 0.002 | 0.950 | 0.837 | 0.593 | 0.873 | 0.973 | 0.848 | 0.910 |
| B1 | `G7_ot_bal_A` | A | G7_mean_ctrl_A | 0.00 | 578 | 0.964 ± 0.000 | 0.964 | 0.914 ± 0.000 | 0.953 | 0.847 | 0.630 | 0.882 | 0.974 | 0.859 | 0.918 |
| B1 | `G7_ot_unbal_W` | W | G7_mean_ctrl_W | 0.00 | 578 | 0.953 ± 0.002 | 0.961 | 0.897 ± 0.001 | 0.951 | 0.820 | 0.593 | 0.837 | 0.972 | 0.836 | 0.905 |
| B1 | `G7_ot_unbal_A` | A | G7_mean_ctrl_A | 0.00 | 578 | 0.960 ± 0.002 | 0.963 | 0.903 ± 0.005 | 0.945 | 0.834 | 0.704 | 0.847 | 0.974 | 0.858 | 0.917 |
| B2 | `G0_N1_logreg` | W | SELF | 0.00 | 4097 | 0.672 ± 0.000 | 0.672 | 0.614 ± 0.000 | 0.654 | 0.174 | 0.000 | 0.606 | N/A | N/A | N/A |
| B2 | `G0_CTRL_P` | W | SELF | 0.00 | 257 | 0.568 ± 0.000 | 0.568 | 0.545 ± 0.000 | 0.500 | 0.307 | 0.000 | 0.309 | N/A | N/A | N/A |
| B2 | `G0_CTRL_D` | W | SELF | 0.00 | 257 | 0.590 ± 0.000 | 0.590 | 0.554 ± 0.000 | 0.518 | 0.000 | 0.000 | 0.619 | N/A | N/A | N/A |
| B2 | `G0_CTRL_PRIOR_surface_v2` | W | SELF | 0.00 | 9 | 0.690 ± 0.000 | 0.690 | 0.637 ± 0.000 | 0.500 | 0.442 | 0.000 | 0.396 | N/A | N/A | N/A |
| B2 | `G0_G3_k64` | W | SELF | 0.00 | 1097 | 0.797 ± 0.038 | 0.854 | 0.720 ± 0.032 | 0.831 | 0.510 | 0.259 | 0.570 | N/A | N/A | N/A |
| B2 | `G0_G3_k256` | W | SELF | 0.00 | 4361 | 0.546 ± 0.023 | 0.562 | 0.527 ± 0.016 | 0.529 | 0.282 | 0.074 | 0.290 | N/A | N/A | N/A |
| B2 | `G0_CTRL_MLP` | W | SELF | 0.00 | 98561 | 0.654 ± 0.004 | 0.657 | 0.586 ± 0.011 | 0.625 | 0.333 | 0.056 | 0.383 | N/A | N/A | N/A |
| B2 | `G0_P2` | W | SELF | 0.00 | 4497 | 0.898 ± 0.012 | 0.956 | 0.788 ± 0.013 | 0.942 | 0.671 | 0.593 | 0.629 | 0.829 | 0.558 | 0.703 |
| B2 | `G0_F1_uniform` | W | SELF | 0.00 | 0 | 0.680 ± 0.000 | 0.680 | 0.627 ± 0.000 | 0.500 | 0.406 | 0.000 | 0.426 | 0.500 | 0.129 | 0.345 |
| B2 | `G0_F2_cosine` | W | SELF | 0.00 | 1 | 0.681 ± 0.000 | 0.681 | 0.627 ± 0.002 | 0.494 | 0.411 | 0.000 | 0.429 | 0.511 | 0.114 | 0.339 |
| B2 | `G0_F3_direct` | A | G0_F3_A | 0.00 | 1843 | 0.977 ± 0.002 | 0.982 | 0.944 ± 0.006 | 0.972 | 0.909 | 0.870 | 0.921 | 0.987 | 0.922 | 0.954 |
| B2 | `O1_oracle_ge05` | ORACLE | NONE | 0.00 | 0 | 1.000 ± 0.000 | 1.000 | 0.729 ± 0.000 | 1.000 | 0.548 | 0.278 | 0.511 | 1.000 | 1.000 | 1.000 |
| B2 | `O1_oracle_gt05` | ORACLE | NONE | 0.00 | 0 | 1.000 ± 0.000 | 1.000 | 1.000 ± 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| B2 | `G0_F3_W` | W | SELF | 0.00 | 1843 | 0.966 ± 0.001 | 0.974 | 0.920 ± 0.002 | 0.963 | 0.865 | 0.759 | 0.889 | 0.981 | 0.898 | 0.940 |
| B2 | `G0_F3_A` | A | SELF | 0.00 | 1843 | 0.977 ± 0.003 | 0.982 | 0.947 ± 0.006 | 0.972 | 0.910 | 0.852 | 0.927 | 0.987 | 0.922 | 0.955 |
| B2 | `G1_norm_ctrl` | A | G0_F3_A | 0.00 | 1843 | 0.973 ± 0.000 | 0.973 | 0.930 ± 0.001 | 0.974 | 0.870 | 0.648 | 0.899 | 0.992 | 0.922 | 0.954 |
| B2 | `G1_dist_margin` | A | G0_F3_A | 1.00 | 1843 | 0.980 ± 0.002 | <u>0.983</u> | 0.948 ± 0.004 | 0.980 | 0.914 | 0.796 | 0.929 | 0.990 | <u>0.924</u> | 0.957 |
| B2 | `G1_infonce` | A | G0_F3_A | 1.00 | 1843 | 0.978 ± 0.003 | <u>0.983</u> | 0.945 ± 0.005 | 0.974 | 0.911 | 0.833 | 0.922 | 0.989 | <u>0.924</u> | 0.956 |
| B2 | `G2_anchor_ctrl` | A | G0_F3_A | 0.00 | 1955 | 0.977 ± 0.003 | 0.982 | 0.946 ± 0.006 | 0.972 | 0.909 | 0.852 | 0.928 | 0.987 | 0.922 | 0.955 |
| B2 | `G2_segment` | A | G2_anchor_ctrl | 1.00 | 1955 | 0.976 ± 0.001 | 0.982 | 0.939 ± 0.002 | 0.967 | 0.895 | 0.796 | 0.912 | 0.984 | 0.919 | 0.952 |
| B2 | `G2_midpoint` | A | G2_anchor_ctrl | 1.00 | 1955 | 0.978 ± 0.001 | <u>0.983</u> | 0.943 ± 0.005 | 0.972 | 0.903 | 0.852 | 0.917 | 0.986 | 0.922 | 0.954 |
| B2 | `G3_euclid_W` | W | G0_F3_W | 0.00 | 1843 | 0.968 ± 0.001 | 0.975 | 0.925 ± 0.003 | 0.966 | 0.874 | 0.759 | 0.895 | 0.987 | 0.897 | 0.939 |
| B2 | `G3_cap_ctrl_W` | W | G0_F3_W | 0.00 | 1899 | 0.966 ± 0.001 | 0.974 | 0.921 ± 0.002 | 0.966 | 0.866 | 0.759 | 0.890 | 0.981 | 0.898 | 0.940 |
| B2 | `G3_diag_gauss_W` | W | G3_cap_ctrl_W | 0.00 | 1899 | 0.962 ± 0.000 | 0.971 | 0.920 ± 0.004 | 0.966 | 0.868 | 0.722 | 0.885 | 0.987 | 0.889 | 0.935 |
| B2 | `G3_diag_gauss_A` | A | G0_F3_A | 0.00 | 1899 | 0.973 ± 0.002 | 0.982 | 0.945 ± 0.003 | 0.973 | 0.907 | 0.815 | 0.928 | 0.992 | 0.918 | 0.952 |
| B2 | `G4_rel_disp` | A | G0_F3_A | 0.01 | 1843 | 0.982 ± 0.001 | **0.985** | 0.951 ± 0.007 | 0.978 | 0.919 | 0.870 | 0.929 | 0.989 | **0.929** | 0.958 |
| B2 | `G5_vc` | W | G0_F3_W | 1.00 | 1843 | 0.973 ± 0.003 | 0.981 | 0.936 ± 0.007 | 0.971 | 0.888 | 0.759 | 0.910 | 0.984 | 0.901 | 0.940 |
| B2 | `G5_moment` | W | G0_F3_W | 1.00 | 1843 | 0.974 ± 0.004 | 0.980 | 0.934 ± 0.005 | 0.974 | 0.887 | 0.759 | 0.901 | 0.986 | 0.912 | 0.946 |
| B2 | `G5_rp_gauss` | W | G0_F3_W | 1.00 | 1843 | 0.968 ± 0.002 | 0.976 | 0.924 ± 0.002 | 0.966 | 0.875 | 0.759 | 0.888 | 0.982 | 0.897 | 0.940 |
| B2 | `G6_bce_aug_ctrl` | C | G0_F3_W | 0.00 | 1843 | 0.969 ± 0.004 | 0.976 | 0.934 ± 0.003 | 0.963 | 0.882 | 0.815 | 0.915 | 0.982 | 0.902 | 0.942 |
| B2 | `G6_flip` | C | G6_bce_aug_ctrl | 1.00 | 1843 | 0.969 ± 0.003 | 0.975 | 0.936 ± 0.003 | 0.964 | 0.893 | 0.796 | 0.912 | 0.984 | 0.912 | 0.949 |
| B2 | `G6_inv` | C | G6_bce_aug_ctrl | 0.10 | 1843 | 0.968 ± 0.004 | 0.976 | 0.934 ± 0.006 | 0.966 | 0.885 | 0.815 | 0.915 | 0.983 | 0.914 | 0.949 |
| B2 | `G6_sel` | C | G6_bce_aug_ctrl | 0.01 | 1843 | 0.968 ± 0.004 | 0.975 | 0.931 ± 0.006 | 0.961 | 0.874 | 0.833 | 0.912 | 0.983 | 0.909 | 0.946 |
| B2 | `G6_all` | C | G6_bce_aug_ctrl | 0.10 | 1843 | 0.968 ± 0.005 | 0.977 | 0.934 ± 0.004 | 0.970 | 0.886 | 0.796 | 0.912 | 0.983 | 0.907 | 0.946 |
| B2 | `G8a_ns_all` | W | G0_F3_W | 0.00 | 1843 | 0.973 ± 0.001 | 0.979 | 0.936 ± 0.004 | 0.978 | 0.897 | 0.833 | 0.904 | 0.984 | 0.912 | 0.947 |
| B2 | `G8b_late_fusion` | W | G0_F3_W | 0.00 | 5940 | 0.974 ± 0.000 | 0.974 | 0.941 ± 0.000 | 0.963 | 0.891 | 0.778 | 0.919 | N/A | N/A | N/A |
| B2 | `G8b_fixed_0_5_ctrl` | W | G0_F3_W | 0.00 | 5940 | 0.953 ± 0.000 | 0.953 | 0.892 ± 0.000 | 0.944 | 0.780 | 0.519 | 0.858 | N/A | N/A | N/A |
| B2 | `G8c_p2_f3_fusion` | W | G0_F3_W | 0.00 | 6340 | 0.979 ± 0.000 | 0.979 | 0.928 ± 0.000 | 0.968 | 0.884 | 0.741 | 0.888 | N/A | N/A | N/A |
| B2 | `G7_mean_ctrl_W` | W | G7_mean_ctrl_W | 0.00 | 578 | 0.967 ± 0.003 | 0.971 | 0.932 ± 0.005 | 0.965 | 0.881 | 0.796 | 0.907 | 0.978 | 0.871 | 0.928 |
| B2 | `G7_mean_ctrl_A` | A | G7_mean_ctrl_A | 0.00 | 578 | 0.971 ± 0.002 | 0.972 | 0.939 ± 0.003 | 0.963 | 0.895 | 0.833 | 0.916 | 0.981 | 0.887 | 0.936 |
| B2 | `G7_tok_attn_W` | W | G7_mean_ctrl_W | 0.00 | 596 | 0.961 ± 0.004 | 0.970 | 0.924 ± 0.010 | 0.960 | 0.877 | 0.741 | 0.881 | 0.977 | 0.879 | 0.930 |
| B2 | `G7_tok_attn_A` | A | G7_mean_ctrl_A | 0.00 | 596 | 0.967 ± 0.006 | 0.974 | 0.930 ± 0.010 | 0.970 | 0.890 | 0.778 | 0.892 | 0.981 | 0.892 | 0.939 |
| B2 | `G7_ot_bal_W` | W | G7_mean_ctrl_W | 0.00 | 578 | 0.966 ± 0.000 | 0.966 | 0.918 ± 0.001 | 0.964 | 0.862 | 0.648 | 0.866 | 0.981 | 0.857 | 0.919 |
| B2 | `G7_ot_bal_A` | A | G7_mean_ctrl_A | 0.00 | 578 | 0.968 ± 0.001 | 0.968 | 0.920 ± 0.004 | 0.968 | 0.862 | 0.648 | 0.874 | 0.982 | 0.872 | 0.928 |
| B2 | `G7_ot_unbal_W` | W | G7_mean_ctrl_W | 0.00 | 578 | 0.949 ± 0.004 | 0.955 | 0.893 ± 0.002 | 0.954 | 0.816 | 0.574 | 0.838 | 0.975 | 0.854 | 0.916 |
| B2 | `G7_ot_unbal_A` | A | G7_mean_ctrl_A | 0.00 | 578 | 0.957 ± 0.003 | 0.961 | 0.904 ± 0.003 | 0.955 | 0.839 | 0.648 | 0.852 | 0.979 | 0.862 | 0.922 |

### T4 (privasis) — Single-Objective Screen (`k=256, r=8` Core + `G7` Token + Controls; Separate Oracle Rows)

| BB | Arm | Reg | Ctrl | λ_geo | Params | AUROC (Mean±SD) | Ens AUROC | F1 (Mean±SD) | WP-AUROC | ParaFlip | ParaBC | App AUROC | Top-1 | MRR |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | `G0_N1_logreg` | W | SELF | 0.00 | 2561 | 0.993 ± 0.000 | **0.993** | 0.965 ± 0.000 | 0.988 | 0.019 | 0.951 | N/A | N/A | N/A |
| B1 | `G0_CTRL_P` | W | SELF | 0.00 | 257 | 0.762 ± 0.000 | 0.762 | 0.716 ± 0.000 | 0.500 | 0.113 | 0.679 | N/A | N/A | N/A |
| B1 | `G0_CTRL_D` | W | SELF | 0.00 | 257 | 0.487 ± 0.000 | 0.487 | 0.500 ± 0.000 | 0.485 | 0.000 | 0.532 | N/A | N/A | N/A |
| B1 | `G0_CTRL_PRIOR_surface_v2` | W | SELF | 0.00 | 9 | 0.771 ± 0.000 | 0.771 | 0.719 ± 0.000 | 0.500 | 0.181 | 0.629 | N/A | N/A | N/A |
| B1 | `G0_G3_k256` | W | SELF | 0.00 | 4361 | 0.598 ± 0.010 | 0.648 | 0.573 ± 0.009 | 0.518 | 0.202 | 0.511 | N/A | N/A | N/A |
| B1 | `G0_CTRL_MLP` | W | SELF | 0.00 | 98561 | 0.635 ± 0.008 | 0.642 | 0.604 ± 0.010 | 0.520 | 0.127 | 0.565 | N/A | N/A | N/A |
| B1 | `G0_P2` | W | SELF | 0.00 | 8458 | 0.518 ± 0.018 | 0.520 | 0.525 ± 0.020 | 0.485 | 0.185 | 0.467 | 0.497 | 0.194 | 0.410 |
| B1 | `G0_F1_uniform` | W | SELF | 0.00 | 0 | 0.773 ± 0.000 | 0.773 | 0.705 ± 0.000 | 0.500 | 0.233 | 0.584 | 0.500 | 0.035 | 0.289 |
| B1 | `G0_F2_cosine` | W | SELF | 0.00 | 1 | 0.765 ± 0.000 | 0.765 | 0.710 ± 0.000 | 0.423 | 0.269 | 0.558 | 0.478 | 0.179 | 0.409 |
| B1 | `G0_F3_direct` | A | G0_F3_A | 0.00 | 4098 | 0.762 ± 0.007 | 0.769 | 0.686 ± 0.001 | 0.559 | 0.231 | 0.572 | 0.620 | 0.294 | 0.520 |
| B1 | `O1_oracle_ge05` | ORACLE | NONE | 0.00 | 0 | 0.891 ± 0.000 | 0.891 | 0.855 ± 0.000 | 0.926 | 0.130 | 0.731 | 1.000 | 1.000 | 1.000 |
| B1 | `G0_F3_W` | W | SELF | 0.00 | 4098 | 0.764 ± 0.004 | 0.772 | 0.693 ± 0.005 | 0.532 | 0.239 | 0.565 | 0.526 | 0.209 | 0.430 |
| B1 | `G0_F3_A` | A | SELF | 0.00 | 4098 | 0.770 ± 0.002 | 0.783 | 0.699 ± 0.003 | 0.592 | 0.257 | 0.553 | 0.632 | 0.359 | 0.565 |
| B1 | `G1_norm_ctrl` | A | G0_F3_A | 0.00 | 4098 | 0.784 ± 0.003 | 0.792 | 0.708 ± 0.009 | 0.691 | 0.238 | 0.587 | 0.700 | 0.419 | 0.613 |
| B1 | `G1_dist_margin` | A | G0_F3_A | 0.01 | 4098 | 0.769 ± 0.003 | 0.782 | 0.698 ± 0.005 | 0.590 | 0.255 | 0.554 | 0.637 | 0.362 | 0.569 |
| B1 | `G1_infonce` | A | G0_F3_A | 0.10 | 4098 | 0.773 ± 0.010 | 0.786 | 0.704 ± 0.006 | 0.646 | 0.247 | 0.565 | 0.666 | 0.379 | 0.587 |
| B1 | `G2_anchor_ctrl` | A | G0_F3_A | 0.00 | 6226 | 0.771 ± 0.005 | 0.787 | 0.698 ± 0.007 | 0.608 | 0.249 | 0.555 | 0.640 | 0.366 | 0.573 |
| B1 | `G2_segment` | A | G2_anchor_ctrl | 0.10 | 6226 | 0.767 ± 0.007 | 0.777 | 0.695 ± 0.013 | 0.577 | 0.254 | 0.550 | 0.621 | 0.339 | 0.542 |
| B1 | `G2_midpoint` | A | G2_anchor_ctrl | 0.10 | 6226 | 0.763 ± 0.006 | 0.773 | 0.695 ± 0.008 | 0.581 | 0.246 | 0.559 | 0.629 | 0.335 | 0.542 |
| B1 | `G3_euclid_W` | W | G0_F3_W | 0.00 | 4098 | 0.763 ± 0.007 | 0.769 | 0.705 ± 0.012 | 0.577 | 0.265 | 0.562 | 0.460 | 0.191 | 0.424 |
| B1 | `G3_cap_ctrl_W` | W | G0_F3_W | 0.00 | 6154 | 0.765 ± 0.002 | 0.773 | 0.693 ± 0.006 | 0.529 | 0.236 | 0.570 | 0.529 | 0.219 | 0.436 |
| B1 | `G3_diag_gauss_W` | W | G3_cap_ctrl_W | 0.00 | 6154 | 0.769 ± 0.005 | 0.774 | 0.699 ± 0.008 | 0.525 | 0.214 | 0.601 | 0.459 | 0.191 | 0.419 |
| B1 | `G3_diag_gauss_A` | A | G0_F3_A | 0.00 | 6154 | 0.768 ± 0.002 | 0.779 | 0.696 ± 0.007 | 0.635 | 0.225 | 0.585 | 0.574 | 0.333 | 0.540 |
| B1 | `G4_rel_disp` | A | G0_F3_A | 0.10 | 4098 | 0.768 ± 0.002 | 0.779 | 0.701 ± 0.007 | 0.593 | 0.247 | 0.564 | 0.629 | 0.331 | 0.546 |
| B1 | `G5_vc` | W | G0_F3_W | 0.10 | 4098 | 0.763 ± 0.004 | 0.773 | 0.693 ± 0.010 | 0.537 | 0.246 | 0.559 | 0.523 | 0.217 | 0.434 |
| B1 | `G5_moment` | W | G0_F3_W | 0.01 | 4098 | 0.764 ± 0.003 | 0.773 | 0.692 ± 0.008 | 0.548 | 0.241 | 0.565 | 0.525 | 0.211 | 0.431 |
| B1 | `G5_rp_gauss` | W | G0_F3_W | 0.01 | 4098 | 0.764 ± 0.004 | 0.773 | 0.695 ± 0.006 | 0.524 | 0.240 | 0.565 | 0.526 | 0.213 | 0.432 |
| B1 | `G6_bce_aug_ctrl` | C | G0_F3_W | 0.00 | 4098 | 0.767 ± 0.002 | 0.775 | 0.692 ± 0.009 | 0.550 | 0.244 | 0.561 | 0.543 | 0.245 | 0.452 |
| B1 | `G6_flip` | C | G6_bce_aug_ctrl | 1.00 | 4098 | 0.766 ± 0.004 | 0.775 | 0.700 ± 0.006 | 0.567 | 0.247 | 0.562 | 0.546 | 0.240 | 0.456 |
| B1 | `G6_inv` | C | G6_bce_aug_ctrl | 0.10 | 4098 | 0.764 ± 0.007 | 0.773 | 0.695 ± 0.012 | 0.538 | 0.233 | 0.569 | 0.541 | 0.243 | 0.450 |
| B1 | `G6_sel` | C | G6_bce_aug_ctrl | 1.00 | 4098 | 0.766 ± 0.002 | 0.775 | 0.692 ± 0.006 | 0.545 | 0.241 | 0.563 | 0.542 | 0.243 | 0.452 |
| B1 | `G6_all` | C | G6_bce_aug_ctrl | 0.10 | 4098 | 0.762 ± 0.005 | 0.771 | 0.688 ± 0.008 | 0.540 | 0.231 | 0.568 | 0.547 | 0.248 | 0.457 |
| B1 | `G8a_ns_all` | W | G0_F3_W | 0.00 | 4098 | 0.829 ± 0.008 | 0.844 | 0.745 ± 0.003 | 0.708 | 0.171 | 0.657 | 0.622 | 0.306 | 0.509 |
| B1 | `G8b_late_fusion` | W | G0_F3_W | 0.00 | 6659 | 0.992 ± 0.000 | <u>0.992</u> | 0.963 ± 0.000 | 0.988 | 0.021 | 0.948 | N/A | N/A | N/A |
| B1 | `G8b_fixed_0_5_ctrl` | W | G0_F3_W | 0.00 | 6659 | 0.990 ± 0.000 | 0.990 | 0.955 ± 0.000 | 0.982 | 0.035 | 0.930 | N/A | N/A | N/A |
| B1 | `G8c_p2_f3_fusion` | W | G0_F3_W | 0.00 | 12556 | 0.769 ± 0.000 | 0.769 | 0.696 ± 0.000 | 0.508 | 0.239 | 0.569 | N/A | N/A | N/A |
| B1 | `G7_mean_ctrl_W` | W | G7_mean_ctrl_W | 0.00 | 1026 | 0.842 ± 0.012 | 0.866 | 0.763 ± 0.012 | 0.797 | 0.212 | 0.632 | 0.706 | 0.439 | 0.638 |
| B1 | `G7_mean_ctrl_A` | A | G7_mean_ctrl_A | 0.00 | 1026 | 0.897 ± 0.007 | 0.906 | 0.807 ± 0.008 | 0.862 | 0.190 | 0.690 | 0.767 | 0.578 | 0.744 |
| B1 | `G7_tok_attn_W` | W | G7_mean_ctrl_W | 0.00 | 1044 | 0.835 ± 0.002 | 0.857 | 0.746 ± 0.007 | 0.742 | 0.193 | 0.648 | 0.673 | 0.394 | 0.597 |
| B1 | `G7_tok_attn_A` | A | G7_mean_ctrl_A | 0.00 | 1044 | 0.890 ± 0.002 | 0.908 | 0.798 ± 0.006 | 0.866 | 0.213 | 0.658 | 0.794 | 0.615 | 0.768 |
| B1 | `G7_ot_bal_W` | W | G7_mean_ctrl_W | 0.00 | 1026 | 0.884 ± 0.005 | 0.891 | 0.800 ± 0.004 | 0.820 | 0.189 | 0.675 | 0.730 | 0.511 | 0.691 |
| B1 | `G7_ot_bal_A` | A | G7_mean_ctrl_A | 0.00 | 1026 | 0.899 ± 0.006 | 0.905 | 0.809 ± 0.007 | 0.876 | 0.223 | 0.657 | 0.789 | **0.645** | 0.785 |
| B1 | `G7_ot_unbal_W` | W | G7_mean_ctrl_W | 0.00 | 1026 | 0.838 ± 0.011 | 0.853 | 0.761 ± 0.002 | 0.780 | 0.219 | 0.631 | 0.671 | 0.455 | 0.644 |
| B1 | `G7_ot_unbal_A` | A | G7_mean_ctrl_A | 0.00 | 1026 | 0.887 ± 0.010 | 0.899 | 0.786 ± 0.005 | 0.888 | 0.206 | 0.656 | 0.797 | <u>0.644</u> | 0.789 |
| B2 | `G0_N1_logreg` | W | SELF | 0.00 | 4097 | 0.908 ± 0.000 | 0.908 | 0.833 ± 0.000 | 0.900 | 0.050 | 0.813 | N/A | N/A | N/A |
| B2 | `G0_CTRL_P` | W | SELF | 0.00 | 257 | 0.737 ± 0.000 | 0.737 | 0.683 ± 0.000 | 0.500 | 0.096 | 0.662 | N/A | N/A | N/A |
| B2 | `G0_CTRL_D` | W | SELF | 0.00 | 257 | 0.488 ± 0.000 | 0.488 | 0.478 ± 0.000 | 0.472 | 0.000 | 0.528 | N/A | N/A | N/A |
| B2 | `G0_CTRL_PRIOR_surface_v2` | W | SELF | 0.00 | 9 | 0.771 ± 0.000 | 0.771 | 0.719 ± 0.000 | 0.500 | 0.181 | 0.629 | N/A | N/A | N/A |
| B2 | `G0_G3_k256` | W | SELF | 0.00 | 4361 | 0.578 ± 0.013 | 0.623 | 0.549 ± 0.009 | 0.491 | 0.193 | 0.505 | N/A | N/A | N/A |
| B2 | `G0_CTRL_MLP` | W | SELF | 0.00 | 98561 | 0.659 ± 0.011 | 0.667 | 0.628 ± 0.009 | 0.512 | 0.145 | 0.565 | N/A | N/A | N/A |
| B2 | `G0_P2` | W | SELF | 0.00 | 8458 | 0.524 ± 0.019 | 0.539 | 0.522 ± 0.011 | 0.536 | 0.165 | 0.485 | 0.510 | 0.220 | 0.422 |
| B2 | `G0_F1_uniform` | W | SELF | 0.00 | 0 | 0.773 ± 0.000 | 0.773 | 0.705 ± 0.000 | 0.500 | 0.233 | 0.584 | 0.500 | 0.035 | 0.289 |
| B2 | `G0_F2_cosine` | W | SELF | 0.00 | 1 | 0.768 ± 0.001 | 0.769 | 0.701 ± 0.003 | 0.500 | 0.258 | 0.562 | 0.509 | 0.216 | 0.432 |
| B2 | `G0_F3_direct` | A | G0_F3_A | 0.00 | 4098 | 0.772 ± 0.003 | 0.778 | 0.705 ± 0.010 | 0.622 | 0.240 | 0.570 | 0.617 | 0.331 | 0.536 |
| B2 | `O1_oracle_ge05` | ORACLE | NONE | 0.00 | 0 | 0.891 ± 0.000 | 0.891 | 0.855 ± 0.000 | 0.926 | 0.130 | 0.731 | 1.000 | 1.000 | 1.000 |
| B2 | `G0_F3_W` | W | SELF | 0.00 | 4098 | 0.762 ± 0.008 | 0.770 | 0.683 ± 0.012 | 0.566 | 0.229 | 0.575 | 0.521 | 0.223 | 0.434 |
| B2 | `G0_F3_A` | A | SELF | 0.00 | 4098 | 0.788 ± 0.002 | 0.807 | 0.710 ± 0.008 | 0.673 | 0.256 | 0.554 | 0.672 | 0.416 | 0.607 |
| B2 | `G1_norm_ctrl` | A | G0_F3_A | 0.00 | 4098 | 0.794 ± 0.005 | 0.802 | 0.711 ± 0.004 | 0.750 | 0.246 | 0.581 | 0.705 | 0.462 | 0.643 |
| B2 | `G1_dist_margin` | A | G0_F3_A | 0.01 | 4098 | 0.801 ± 0.006 | 0.820 | 0.721 ± 0.009 | 0.736 | 0.240 | 0.575 | 0.674 | 0.439 | 0.627 |
| B2 | `G1_infonce` | A | G0_F3_A | 0.01 | 4098 | 0.788 ± 0.003 | 0.805 | 0.713 ± 0.008 | 0.696 | 0.255 | 0.560 | 0.666 | 0.416 | 0.607 |
| B2 | `G2_anchor_ctrl` | A | G0_F3_A | 0.00 | 6226 | 0.786 ± 0.005 | 0.807 | 0.703 ± 0.011 | 0.692 | 0.246 | 0.559 | 0.672 | 0.413 | 0.607 |
| B2 | `G2_segment` | A | G2_anchor_ctrl | 0.01 | 6226 | 0.789 ± 0.005 | 0.811 | 0.712 ± 0.003 | 0.698 | 0.256 | 0.554 | 0.669 | 0.415 | 0.607 |
| B2 | `G2_midpoint` | A | G2_anchor_ctrl | 0.01 | 6226 | 0.782 ± 0.006 | 0.801 | 0.696 ± 0.001 | 0.676 | 0.233 | 0.566 | 0.665 | 0.409 | 0.602 |
| B2 | `G3_euclid_W` | W | G0_F3_W | 0.00 | 4098 | 0.759 ± 0.003 | 0.774 | 0.700 ± 0.008 | 0.602 | 0.234 | 0.576 | 0.501 | 0.239 | 0.468 |
| B2 | `G3_cap_ctrl_W` | W | G0_F3_W | 0.00 | 6154 | 0.762 ± 0.008 | 0.771 | 0.683 ± 0.009 | 0.571 | 0.226 | 0.577 | 0.522 | 0.225 | 0.435 |
| B2 | `G3_diag_gauss_W` | W | G3_cap_ctrl_W | 0.00 | 6154 | 0.765 ± 0.005 | 0.776 | 0.711 ± 0.005 | 0.603 | 0.263 | 0.557 | 0.492 | 0.217 | 0.443 |
| B2 | `G3_diag_gauss_A` | A | G0_F3_A | 0.00 | 6154 | 0.787 ± 0.003 | 0.811 | 0.716 ± 0.007 | 0.716 | 0.250 | 0.575 | 0.594 | 0.400 | 0.594 |
| B2 | `G4_rel_disp` | A | G0_F3_A | 0.10 | 4098 | 0.793 ± 0.008 | 0.808 | 0.709 ± 0.002 | 0.710 | 0.233 | 0.578 | 0.664 | 0.396 | 0.597 |
| B2 | `G5_vc` | W | G0_F3_W | 0.01 | 4098 | 0.766 ± 0.001 | 0.775 | 0.684 ± 0.010 | 0.563 | 0.225 | 0.583 | 0.521 | 0.233 | 0.440 |
| B2 | `G5_moment` | W | G0_F3_W | 0.10 | 4098 | 0.765 ± 0.001 | 0.774 | 0.684 ± 0.009 | 0.543 | 0.230 | 0.578 | 0.517 | 0.231 | 0.438 |
| B2 | `G5_rp_gauss` | W | G0_F3_W | 0.01 | 4098 | 0.764 ± 0.006 | 0.771 | 0.683 ± 0.009 | 0.567 | 0.225 | 0.579 | 0.520 | 0.227 | 0.437 |
| B2 | `G6_bce_aug_ctrl` | C | G0_F3_W | 0.00 | 4098 | 0.766 ± 0.009 | 0.778 | 0.694 ± 0.009 | 0.570 | 0.232 | 0.578 | 0.556 | 0.271 | 0.474 |
| B2 | `G6_flip` | C | G6_bce_aug_ctrl | 1.00 | 4098 | 0.758 ± 0.009 | 0.770 | 0.686 ± 0.013 | 0.552 | 0.236 | 0.561 | 0.575 | 0.283 | 0.486 |
| B2 | `G6_inv` | C | G6_bce_aug_ctrl | 0.01 | 4098 | 0.762 ± 0.008 | 0.771 | 0.687 ± 0.014 | 0.558 | 0.225 | 0.578 | 0.553 | 0.257 | 0.460 |
| B2 | `G6_sel` | C | G6_bce_aug_ctrl | 1.00 | 4098 | 0.767 ± 0.009 | 0.779 | 0.695 ± 0.010 | 0.557 | 0.239 | 0.574 | 0.556 | 0.270 | 0.472 |
| B2 | `G6_all` | C | G6_bce_aug_ctrl | 1.00 | 4098 | 0.763 ± 0.010 | 0.773 | 0.688 ± 0.013 | 0.575 | 0.236 | 0.567 | 0.569 | 0.265 | 0.471 |
| B2 | `G8a_ns_all` | W | G0_F3_W | 0.00 | 4098 | 0.754 ± 0.011 | 0.763 | 0.688 ± 0.019 | 0.533 | 0.215 | 0.572 | 0.566 | 0.240 | 0.459 |
| B2 | `G8b_late_fusion` | W | G0_F3_W | 0.00 | 8195 | 0.918 ± 0.000 | <u>0.918</u> | 0.839 ± 0.000 | 0.900 | 0.055 | 0.816 | N/A | N/A | N/A |
| B2 | `G8b_fixed_0_5_ctrl` | W | G0_F3_W | 0.00 | 8195 | 0.920 ± 0.000 | **0.920** | 0.839 ± 0.000 | 0.903 | 0.091 | 0.792 | N/A | N/A | N/A |
| B2 | `G8c_p2_f3_fusion` | W | G0_F3_W | 0.00 | 12556 | 0.763 ± 0.000 | 0.763 | 0.696 ± 0.000 | 0.562 | 0.261 | 0.538 | N/A | N/A | N/A |
| B2 | `G7_mean_ctrl_W` | W | G7_mean_ctrl_W | 0.00 | 1026 | 0.811 ± 0.006 | 0.821 | 0.736 ± 0.010 | 0.705 | 0.234 | 0.596 | 0.653 | 0.365 | 0.579 |
| B2 | `G7_mean_ctrl_A` | A | G7_mean_ctrl_A | 0.00 | 1026 | 0.882 ± 0.006 | 0.896 | 0.795 ± 0.009 | 0.839 | 0.205 | 0.661 | 0.763 | 0.558 | 0.730 |
| B2 | `G7_tok_attn_W` | W | G7_mean_ctrl_W | 0.00 | 1044 | 0.806 ± 0.004 | 0.821 | 0.737 ± 0.009 | 0.681 | 0.229 | 0.601 | 0.648 | 0.356 | 0.572 |
| B2 | `G7_tok_attn_A` | A | G7_mean_ctrl_A | 0.00 | 1044 | 0.866 ± 0.004 | 0.885 | 0.780 ± 0.007 | 0.847 | 0.209 | 0.645 | 0.770 | 0.572 | 0.737 |
| B2 | `G7_ot_bal_W` | W | G7_mean_ctrl_W | 0.00 | 1026 | 0.838 ± 0.005 | 0.849 | 0.767 ± 0.006 | 0.763 | 0.229 | 0.618 | 0.680 | 0.456 | 0.642 |
| B2 | `G7_ot_bal_A` | A | G7_mean_ctrl_A | 0.00 | 1026 | 0.891 ± 0.003 | 0.900 | 0.796 ± 0.007 | 0.867 | 0.214 | 0.656 | 0.793 | **0.632** | 0.776 |
| B2 | `G7_ot_unbal_W` | W | G7_mean_ctrl_W | 0.00 | 1026 | 0.822 ± 0.010 | 0.841 | 0.742 ± 0.015 | 0.769 | 0.225 | 0.612 | 0.709 | 0.489 | 0.673 |
| B2 | `G7_ot_unbal_A` | A | G7_mean_ctrl_A | 0.00 | 1026 | 0.870 ± 0.013 | 0.885 | 0.784 ± 0.005 | 0.871 | 0.219 | 0.641 | 0.800 | <u>0.628</u> | 0.775 |

### T4c. Width (`k=64`) and Rank (`r=16, 32`) Sensitivity Panel (QuasiLeak)

| BB | Arm | Reg | k | r | Params | AUROC (Mean±SD) | F1 (Mean±SD) | PairedFlip | UnaffBC | App AUROC | Top-1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | `G0_F3_W__k64` | W | 64 | 8 | 499 | 0.967 ± 0.002 | 0.926 ± 0.002 | 0.886 | 0.888 | 0.976 | 0.876 |
| B1 | `G0_F3_A__k64` | A | 64 | 8 | 499 | 0.974 ± 0.003 | 0.935 ± 0.004 | 0.900 | 0.902 | 0.980 | 0.881 |
| B1 | `G1_dist_margin__k64` | A | 64 | 8 | 499 | 0.975 ± 0.001 | 0.941 ± 0.002 | 0.903 | 0.915 | 0.975 | 0.881 |
| B1 | `G3_diag_gauss_W__k64` | W | 64 | 8 | 555 | 0.964 ± 0.004 | 0.925 ± 0.005 | 0.877 | 0.899 | 0.986 | 0.877 |
| B1 | `G5_vc__k64` | W | 64 | 8 | 499 | 0.967 ± 0.002 | 0.927 ± 0.003 | 0.876 | 0.897 | 0.978 | 0.865 |
| B1 | `G0_F3_W__r16` | W | 256 | 16 | 1843 | 0.945 ± 0.001 | 0.899 ± 0.003 | 0.829 | 0.872 | 0.969 | 0.859 |
| B1 | `G1_dist_margin__r16` | A | 256 | 16 | 1843 | 0.974 ± 0.002 | 0.938 ± 0.006 | 0.891 | 0.921 | 0.984 | 0.905 |
| B1 | `G3_diag_gauss_W__r16` | W | 256 | 16 | 1899 | 0.943 ± 0.001 | 0.898 ± 0.005 | 0.840 | 0.855 | 0.979 | 0.842 |
| B1 | `G5_vc__r16` | W | 256 | 16 | 1843 | 0.954 ± 0.003 | 0.908 ± 0.006 | 0.853 | 0.876 | 0.975 | 0.863 |
| B1 | `G0_F3_W__r32` | W | 256 | 32 | 1843 | 0.945 ± 0.001 | 0.899 ± 0.003 | 0.829 | 0.872 | 0.969 | 0.859 |
| B1 | `G1_dist_margin__r32` | A | 256 | 32 | 1843 | 0.974 ± 0.002 | 0.938 ± 0.006 | 0.891 | 0.921 | 0.984 | 0.905 |
| B1 | `G3_diag_gauss_W__r32` | W | 256 | 32 | 1899 | 0.943 ± 0.001 | 0.898 ± 0.005 | 0.840 | 0.855 | 0.979 | 0.842 |
| B1 | `G5_vc__r32` | W | 256 | 32 | 1843 | 0.954 ± 0.003 | 0.908 ± 0.006 | 0.853 | 0.876 | 0.975 | 0.863 |
| B2 | `G0_F3_W__k64` | W | 64 | 8 | 499 | 0.973 ± 0.001 | 0.937 ± 0.002 | 0.897 | 0.908 | 0.982 | 0.894 |
| B2 | `G0_F3_A__k64` | A | 64 | 8 | 499 | 0.978 ± 0.001 | 0.948 ± 0.003 | 0.909 | 0.931 | 0.985 | 0.901 |
| B2 | `G1_dist_margin__k64` | A | 64 | 8 | 499 | 0.979 ± 0.001 | 0.949 ± 0.003 | 0.911 | 0.928 | 0.984 | 0.907 |
| B2 | `G3_diag_gauss_W__k64` | W | 64 | 8 | 555 | 0.970 ± 0.002 | 0.935 ± 0.005 | 0.898 | 0.907 | 0.990 | 0.888 |
| B2 | `G5_vc__k64` | W | 64 | 8 | 499 | 0.975 ± 0.001 | 0.938 ± 0.002 | 0.895 | 0.910 | 0.984 | 0.892 |
| B2 | `G0_F3_W__r16` | W | 256 | 16 | 1843 | 0.966 ± 0.001 | 0.920 ± 0.002 | 0.865 | 0.889 | 0.981 | 0.898 |
| B2 | `G1_dist_margin__r16` | A | 256 | 16 | 1843 | 0.980 ± 0.002 | 0.948 ± 0.004 | 0.914 | 0.929 | 0.990 | 0.924 |
| B2 | `G3_diag_gauss_W__r16` | W | 256 | 16 | 1899 | 0.962 ± 0.000 | 0.920 ± 0.004 | 0.868 | 0.885 | 0.987 | 0.889 |
| B2 | `G5_vc__r16` | W | 256 | 16 | 1843 | 0.973 ± 0.003 | 0.936 ± 0.007 | 0.888 | 0.910 | 0.984 | 0.901 |
| B2 | `G0_F3_W__r32` | W | 256 | 32 | 1843 | 0.966 ± 0.001 | 0.920 ± 0.002 | 0.865 | 0.889 | 0.981 | 0.898 |
| B2 | `G1_dist_margin__r32` | A | 256 | 32 | 1843 | 0.980 ± 0.002 | 0.948 ± 0.004 | 0.914 | 0.929 | 0.990 | 0.924 |
| B2 | `G3_diag_gauss_W__r32` | W | 256 | 32 | 1899 | 0.962 ± 0.000 | 0.920 ± 0.004 | 0.868 | 0.885 | 0.987 | 0.889 |
| B2 | `G5_vc__r32` | W | 256 | 32 | 1843 | 0.973 ± 0.003 | 0.936 ± 0.007 | 0.888 | 0.910 | 0.984 | 0.901 |

### T4d. `G7` Token Optimal-Transport Diagnostics (`ot_mass_mean`, `ot_resid_mean`)

| BB | Dataset | Arm | Sup | AUROC (Mean±SD) | F1 (Mean±SD) | App AUROC | Top-1 | OT Mass Mean | OT Margin Residual Mean |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| B1 | quasileak | `G7_ot_bal_W` | W | 0.960 ± 0.001 | 0.909 ± 0.002 | 0.973 | 0.848 | 1.0000 | 0.0000 |
| B1 | quasileak | `G7_ot_bal_A` | A | 0.964 ± 0.000 | 0.914 ± 0.000 | 0.974 | 0.859 | 1.0000 | 0.0000 |
| B1 | quasileak | `G7_ot_unbal_W` | W | 0.953 ± 0.002 | 0.897 ± 0.001 | 0.972 | 0.836 | 0.2634 | 0.7602 |
| B1 | quasileak | `G7_ot_unbal_A` | A | 0.960 ± 0.002 | 0.903 ± 0.005 | 0.974 | 0.858 | 0.2596 | 0.7639 |
| B1 | privasis | `G7_ot_bal_W` | W | 0.884 ± 0.005 | 0.800 ± 0.004 | 0.730 | 0.511 | 1.0000 | 0.0057 |
| B1 | privasis | `G7_ot_bal_A` | A | 0.899 ± 0.006 | 0.809 ± 0.007 | 0.789 | 0.645 | 1.0000 | 0.0075 |
| B1 | privasis | `G7_ot_unbal_W` | W | 0.838 ± 0.011 | 0.761 ± 0.002 | 0.671 | 0.455 | 0.4463 | 0.5913 |
| B1 | privasis | `G7_ot_unbal_A` | A | 0.887 ± 0.010 | 0.786 ± 0.005 | 0.797 | 0.644 | 0.4344 | 0.6097 |
| B2 | quasileak | `G7_ot_bal_W` | W | 0.966 ± 0.000 | 0.918 ± 0.001 | 0.981 | 0.857 | 1.0000 | 0.0000 |
| B2 | quasileak | `G7_ot_bal_A` | A | 0.968 ± 0.001 | 0.920 ± 0.004 | 0.982 | 0.872 | 1.0000 | 0.0000 |
| B2 | quasileak | `G7_ot_unbal_W` | W | 0.949 ± 0.004 | 0.893 ± 0.002 | 0.975 | 0.854 | 0.2637 | 0.7612 |
| B2 | quasileak | `G7_ot_unbal_A` | A | 0.957 ± 0.003 | 0.904 ± 0.003 | 0.979 | 0.862 | 0.2627 | 0.7629 |
| B2 | privasis | `G7_ot_bal_W` | W | 0.838 ± 0.005 | 0.767 ± 0.006 | 0.680 | 0.456 | 1.0000 | 0.0058 |
| B2 | privasis | `G7_ot_bal_A` | A | 0.891 ± 0.003 | 0.796 ± 0.007 | 0.793 | 0.632 | 1.0000 | 0.0069 |
| B2 | privasis | `G7_ot_unbal_W` | W | 0.822 ± 0.010 | 0.742 ± 0.015 | 0.709 | 0.489 | 0.4254 | 0.6099 |
| B2 | privasis | `G7_ot_unbal_A` | A | 0.870 ± 0.013 | 0.784 ± 0.005 | 0.800 | 0.628 | 0.4235 | 0.6186 |

## 5. T5 — Training-Only Counterfactuals Inventory & `G6` Ablations

### T5a. Verified Training-Only Counterfactual Pair Support (`counterfactual_train_manifest.jsonl`)

| Backbone | Dataset | Split | Pair Type | Verified Count | Provenance |
|---|---|---|---|---:|---|
| B1 | quasileak | train | `real_action_flip` | 1134 | source_train_val_only_zero_test_overlap |
| B1 | quasileak | train | `real_unaffected_other_flip` | 507 | source_train_val_only_zero_test_overlap |
| B1 | quasileak | train | `synth_equiv_scope_paraphrase` | 3282 | source_train_val_only_zero_test_overlap |
| B1 | quasileak | train | `synth_irrel_rule_addition` | 800 | source_train_val_only_zero_test_overlap |
| B1 | quasileak | train | `synth_single_action_flip` | 2747 | source_train_val_only_zero_test_overlap |
| B1 | privasis | fold0_train | `real_equiv_paraphrase` | 884 | source_train_val_only_zero_test_overlap |
| B1 | privasis | fold0_train | `synth_irrel_rule_addition` | 798 | source_train_val_only_zero_test_overlap |
| B1 | privasis | fold0_train | `synth_single_action_flip` | 1624 | source_train_val_only_zero_test_overlap |
| B2 | quasileak | train | `real_action_flip` | 1134 | source_train_val_only_zero_test_overlap |
| B2 | quasileak | train | `real_unaffected_other_flip` | 507 | source_train_val_only_zero_test_overlap |
| B2 | quasileak | train | `synth_equiv_scope_paraphrase` | 3282 | source_train_val_only_zero_test_overlap |
| B2 | quasileak | train | `synth_irrel_rule_addition` | 800 | source_train_val_only_zero_test_overlap |
| B2 | quasileak | train | `synth_single_action_flip` | 2747 | source_train_val_only_zero_test_overlap |
| B2 | privasis | fold0_train | `real_equiv_paraphrase` | 884 | source_train_val_only_zero_test_overlap |
| B2 | privasis | fold0_train | `synth_irrel_rule_addition` | 798 | source_train_val_only_zero_test_overlap |
| B2 | privasis | fold0_train | `synth_single_action_flip` | 1624 | source_train_val_only_zero_test_overlap |

### T5b. `G6` Counterfactual Loss Term Ablations vs Matched `G6_bce_aug_ctrl`

| BB | Dataset | Arm | λ_geo | AUROC (Mean±SD) | F1 (Mean±SD) | WP-AUROC | Flip / ParaFlip | UnaffBC / ParaBC | App Top-1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| B1 | quasileak | `G0_F3_W` | 0.00 | 0.945 ± 0.001 | 0.899 ± 0.003 | 0.946 | 0.829 | 0.872 | 0.859 |
| B1 | quasileak | `G6_bce_aug_ctrl` | 0.00 | 0.947 ± 0.001 | 0.907 ± 0.003 | 0.945 | 0.851 | 0.879 | 0.850 |
| B1 | quasileak | `G6_flip` | 1.00 | 0.952 ± 0.001 | 0.909 ± 0.002 | 0.945 | 0.857 | 0.883 | 0.860 |
| B1 | quasileak | `G6_inv` | 0.01 | 0.948 ± 0.002 | 0.903 ± 0.007 | 0.945 | 0.838 | 0.878 | 0.847 |
| B1 | quasileak | `G6_sel` | 0.01 | 0.947 ± 0.001 | 0.908 ± 0.004 | 0.945 | 0.852 | 0.880 | 0.850 |
| B1 | quasileak | `G6_all` | 0.10 | 0.949 ± 0.002 | 0.906 ± 0.004 | 0.947 | 0.842 | 0.880 | 0.856 |
| B1 | privasis | `G0_F3_W` | 0.00 | 0.764 ± 0.004 | 0.693 ± 0.005 | 0.532 | 0.239 | 0.565 | 0.209 |
| B1 | privasis | `G6_bce_aug_ctrl` | 0.00 | 0.767 ± 0.002 | 0.692 ± 0.009 | 0.550 | 0.244 | 0.561 | 0.245 |
| B1 | privasis | `G6_flip` | 1.00 | 0.766 ± 0.004 | 0.700 ± 0.006 | 0.567 | 0.247 | 0.562 | 0.240 |
| B1 | privasis | `G6_inv` | 0.10 | 0.764 ± 0.007 | 0.695 ± 0.012 | 0.538 | 0.233 | 0.569 | 0.243 |
| B1 | privasis | `G6_sel` | 1.00 | 0.766 ± 0.002 | 0.692 ± 0.006 | 0.545 | 0.241 | 0.563 | 0.243 |
| B1 | privasis | `G6_all` | 0.10 | 0.762 ± 0.005 | 0.688 ± 0.008 | 0.540 | 0.231 | 0.568 | 0.248 |
| B2 | quasileak | `G0_F3_W` | 0.00 | 0.966 ± 0.001 | 0.920 ± 0.002 | 0.963 | 0.865 | 0.889 | 0.898 |
| B2 | quasileak | `G6_bce_aug_ctrl` | 0.00 | 0.969 ± 0.004 | 0.934 ± 0.003 | 0.963 | 0.882 | 0.915 | 0.902 |
| B2 | quasileak | `G6_flip` | 1.00 | 0.969 ± 0.003 | 0.936 ± 0.003 | 0.964 | 0.893 | 0.912 | 0.912 |
| B2 | quasileak | `G6_inv` | 0.10 | 0.968 ± 0.004 | 0.934 ± 0.006 | 0.966 | 0.885 | 0.915 | 0.914 |
| B2 | quasileak | `G6_sel` | 0.01 | 0.968 ± 0.004 | 0.931 ± 0.006 | 0.961 | 0.874 | 0.912 | 0.909 |
| B2 | quasileak | `G6_all` | 0.10 | 0.968 ± 0.005 | 0.934 ± 0.004 | 0.970 | 0.886 | 0.912 | 0.907 |
| B2 | privasis | `G0_F3_W` | 0.00 | 0.762 ± 0.008 | 0.683 ± 0.012 | 0.566 | 0.229 | 0.575 | 0.223 |
| B2 | privasis | `G6_bce_aug_ctrl` | 0.00 | 0.766 ± 0.009 | 0.694 ± 0.009 | 0.570 | 0.232 | 0.578 | 0.271 |
| B2 | privasis | `G6_flip` | 1.00 | 0.758 ± 0.009 | 0.686 ± 0.013 | 0.552 | 0.236 | 0.561 | 0.283 |
| B2 | privasis | `G6_inv` | 0.01 | 0.762 ± 0.008 | 0.687 ± 0.014 | 0.558 | 0.225 | 0.578 | 0.257 |
| B2 | privasis | `G6_sel` | 1.00 | 0.767 ± 0.009 | 0.695 ± 0.010 | 0.557 | 0.239 | 0.574 | 0.270 |
| B2 | privasis | `G6_all` | 1.00 | 0.763 ± 0.010 | 0.688 ± 0.013 | 0.575 | 0.236 | 0.567 | 0.265 |

## 6. T6 — Held-Out Family Transfer (`transfer_metrics.csv`)

![Regular vs Unseen AUROC](week20_data/figures/fig2_regular_vs_unseen.png)
*Figure 2. Measured regular vs held-out family AUROC across matched arms.*

| BB | Dataset | Transfer Regime | Arm | Status | Folds | n | AUROC (Fold Mean±SD) | F1 | WP-AUROC | Flip / ParaFlip | UnaffBC / ParaBC | App AUROC | Top-1 | Δ AUROC vs Regular |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | quasileak | `unseen_strict_policy_text_excl` | `ALL` | **UNSUPPORTED_SPLIT** | 0 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0 train docs remain because all 8 attributes appear in every policy |
| B1 | quasileak | `unseen_unit_label` | `G0_N1_logreg` | COMPLETED | 4 | 1772 | 0.757 ± 0.016 | 0.678 | 0.759 | 0.425 | 0.551 | N/A | N/A | -0.053 |
| B1 | quasileak | `unseen_unit_label` | `G0_F3_W` | COMPLETED | 4 | 1772 | 0.508 ± 0.051 | 0.488 | 0.485 | 0.223 | 0.310 | 0.519 | 0.000 | -0.437 |
| B1 | quasileak | `unseen_unit_label` | `G0_F3_A` | COMPLETED | 4 | 1772 | 0.507 ± 0.051 | 0.491 | 0.494 | 0.222 | 0.332 | 0.511 | 0.000 | -0.458 |
| B1 | quasileak | `unseen_unit_label` | `G1_dist_margin` | COMPLETED | 4 | 1772 | 0.516 ± 0.045 | 0.497 | 0.535 | 0.238 | 0.355 | 0.527 | 0.000 | -0.458 |
| B1 | quasileak | `unseen_unit_label` | `G1_infonce` | COMPLETED | 4 | 1772 | 0.505 ± 0.052 | 0.490 | 0.494 | 0.221 | 0.327 | 0.512 | 0.000 | -0.459 |
| B1 | quasileak | `unseen_unit_label` | `G2_segment` | COMPLETED | 4 | 1772 | 0.506 ± 0.052 | 0.490 | 0.494 | 0.224 | 0.327 | 0.510 | 0.000 | -0.459 |
| B1 | quasileak | `unseen_unit_label` | `G3_diag_gauss_W` | COMPLETED | 4 | 1772 | 0.493 ± 0.051 | 0.474 | 0.535 | 0.217 | 0.305 | 0.311 | 0.003 | -0.450 |
| B1 | quasileak | `unseen_unit_label` | `G3_diag_gauss_A` | COMPLETED | 4 | 1772 | 0.498 ± 0.050 | 0.485 | 0.513 | 0.227 | 0.309 | 0.363 | 0.000 | -0.463 |
| B1 | quasileak | `unseen_unit_label` | `G4_rel_disp` | COMPLETED | 4 | 1772 | 0.526 ± 0.048 | 0.503 | 0.517 | 0.240 | 0.369 | 0.535 | 0.000 | -0.450 |
| B1 | quasileak | `unseen_unit_label` | `G5_vc` | COMPLETED | 4 | 1772 | 0.563 ± 0.044 | 0.535 | 0.544 | 0.300 | 0.380 | 0.520 | 0.063 | -0.391 |
| B1 | quasileak | `unseen_unit_label` | `G6_bce_aug_ctrl` | COMPLETED | 4 | 1772 | 0.497 ± 0.057 | 0.480 | 0.485 | 0.222 | 0.308 | 0.516 | 0.000 | -0.450 |
| B1 | quasileak | `unseen_unit_label` | `G6_all` | COMPLETED | 4 | 1772 | 0.503 ± 0.056 | 0.487 | 0.483 | 0.229 | 0.319 | 0.512 | 0.000 | -0.446 |
| B1 | quasileak | `unseen_unit_label` | `G8a_ns_all` | COMPLETED | 4 | 1772 | 0.502 ± 0.049 | 0.484 | 0.495 | 0.235 | 0.296 | 0.512 | 0.001 | -0.445 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G0_N1_logreg` | COMPLETED | 4 | 1772 | 0.765 ± 0.010 | 0.677 | 0.734 | 0.436 | 0.559 | N/A | N/A | -0.045 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G0_F3_W` | COMPLETED | 4 | 1772 | 0.522 ± 0.067 | 0.503 | 0.516 | 0.240 | 0.322 | 0.537 | 0.011 | -0.423 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G0_F3_A` | COMPLETED | 4 | 1772 | 0.520 ± 0.058 | 0.491 | 0.550 | 0.243 | 0.296 | 0.531 | 0.000 | -0.445 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G1_dist_margin` | COMPLETED | 4 | 1772 | 0.539 ± 0.054 | 0.505 | 0.527 | 0.253 | 0.334 | 0.539 | 0.000 | -0.436 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G1_infonce` | COMPLETED | 4 | 1772 | 0.522 ± 0.056 | 0.494 | 0.541 | 0.247 | 0.300 | 0.532 | 0.000 | -0.442 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G2_segment` | COMPLETED | 4 | 1772 | 0.520 ± 0.057 | 0.493 | 0.550 | 0.249 | 0.297 | 0.530 | 0.000 | -0.445 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G3_diag_gauss_W` | COMPLETED | 4 | 1772 | 0.508 ± 0.061 | 0.486 | 0.574 | 0.239 | 0.306 | 0.389 | 0.029 | -0.435 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G3_diag_gauss_A` | COMPLETED | 4 | 1772 | 0.509 ± 0.053 | 0.483 | 0.543 | 0.238 | 0.291 | 0.374 | 0.000 | -0.453 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G4_rel_disp` | COMPLETED | 4 | 1772 | 0.542 ± 0.054 | 0.511 | 0.538 | 0.260 | 0.336 | 0.541 | 0.000 | -0.433 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G5_vc` | COMPLETED | 4 | 1772 | 0.609 ± 0.061 | 0.567 | 0.551 | 0.343 | 0.383 | 0.567 | 0.099 | -0.345 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G6_bce_aug_ctrl` | COMPLETED | 4 | 1772 | 0.520 ± 0.059 | 0.496 | 0.533 | 0.242 | 0.308 | 0.536 | 0.007 | -0.427 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G6_all` | COMPLETED | 4 | 1772 | 0.519 ± 0.059 | 0.496 | 0.533 | 0.234 | 0.320 | 0.532 | 0.007 | -0.430 |
| B1 | quasileak | `unseen_strict_doc_unit_excl` | `G8a_ns_all` | COMPLETED | 4 | 1772 | 0.523 ± 0.063 | 0.504 | 0.480 | 0.250 | 0.336 | 0.526 | 0.002 | -0.424 |
| B1 | privasis | `unseen_strict_doc_excl` | `G0_N1_logreg` | COMPLETED | 7 | 1410 | 0.993 ± 0.005 | 0.943 | 0.985 | 0.033 | 0.926 | N/A | N/A | 0.000 |
| B1 | privasis | `unseen_strict_doc_excl` | `G0_F3_W` | COMPLETED | 7 | 1410 | 0.769 ± 0.052 | 0.700 | 0.468 | 0.267 | 0.546 | 0.543 | 0.217 | 0.006 |
| B1 | privasis | `unseen_strict_doc_excl` | `G0_F3_A` | COMPLETED | 7 | 1410 | 0.764 ± 0.050 | 0.695 | 0.487 | 0.276 | 0.529 | 0.595 | 0.271 | -0.006 |
| B1 | privasis | `unseen_strict_doc_excl` | `G1_dist_margin` | COMPLETED | 7 | 1410 | 0.764 ± 0.050 | 0.695 | 0.489 | 0.270 | 0.534 | 0.601 | 0.271 | -0.004 |
| B1 | privasis | `unseen_strict_doc_excl` | `G1_infonce` | COMPLETED | 7 | 1410 | 0.765 ± 0.055 | 0.704 | 0.449 | 0.264 | 0.540 | 0.602 | 0.255 | -0.008 |
| B1 | privasis | `unseen_strict_doc_excl` | `G2_segment` | COMPLETED | 7 | 1410 | 0.766 ± 0.052 | 0.692 | 0.501 | 0.264 | 0.534 | 0.598 | 0.269 | -0.001 |
| B1 | privasis | `unseen_strict_doc_excl` | `G3_diag_gauss_W` | COMPLETED | 7 | 1410 | 0.756 ± 0.057 | 0.704 | 0.443 | 0.254 | 0.559 | 0.437 | 0.169 | -0.013 |
| B1 | privasis | `unseen_strict_doc_excl` | `G3_diag_gauss_A` | COMPLETED | 7 | 1410 | 0.766 ± 0.051 | 0.692 | 0.447 | 0.251 | 0.560 | 0.487 | 0.229 | -0.001 |
| B1 | privasis | `unseen_strict_doc_excl` | `G4_rel_disp` | COMPLETED | 7 | 1410 | 0.757 ± 0.049 | 0.691 | 0.490 | 0.263 | 0.538 | 0.590 | 0.265 | -0.011 |
| B1 | privasis | `unseen_strict_doc_excl` | `G5_vc` | COMPLETED | 7 | 1410 | 0.767 ± 0.052 | 0.696 | 0.471 | 0.258 | 0.550 | 0.543 | 0.223 | 0.004 |
| B1 | privasis | `unseen_strict_doc_excl` | `G6_bce_aug_ctrl` | COMPLETED | 7 | 1410 | 0.766 ± 0.045 | 0.692 | 0.496 | 0.260 | 0.544 | 0.547 | 0.229 | -0.001 |
| B1 | privasis | `unseen_strict_doc_excl` | `G6_all` | COMPLETED | 7 | 1410 | 0.765 ± 0.044 | 0.697 | 0.524 | 0.253 | 0.551 | 0.551 | 0.240 | 0.003 |
| B1 | privasis | `unseen_strict_doc_excl` | `G8a_ns_all` | COMPLETED | 7 | 1410 | 0.803 ± 0.058 | 0.719 | 0.509 | 0.206 | 0.596 | 0.560 | 0.252 | -0.027 |
| B2 | quasileak | `unseen_strict_policy_text_excl` | `ALL` | **UNSUPPORTED_SPLIT** | 0 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 0 train docs remain because all 8 attributes appear in every policy |
| B2 | quasileak | `unseen_unit_label` | `G0_N1_logreg` | COMPLETED | 4 | 1772 | 0.566 ± 0.040 | 0.521 | 0.512 | 0.123 | 0.471 | N/A | N/A | -0.105 |
| B2 | quasileak | `unseen_unit_label` | `G0_F3_W` | COMPLETED | 4 | 1772 | 0.511 ± 0.040 | 0.491 | 0.556 | 0.238 | 0.322 | 0.534 | 0.001 | -0.455 |
| B2 | quasileak | `unseen_unit_label` | `G0_F3_A` | COMPLETED | 4 | 1772 | 0.514 ± 0.029 | 0.491 | 0.508 | 0.240 | 0.300 | 0.572 | 0.000 | -0.463 |
| B2 | quasileak | `unseen_unit_label` | `G1_dist_margin` | COMPLETED | 4 | 1772 | 0.521 ± 0.042 | 0.493 | 0.523 | 0.258 | 0.311 | 0.568 | 0.000 | -0.459 |
| B2 | quasileak | `unseen_unit_label` | `G1_infonce` | COMPLETED | 4 | 1772 | 0.520 ± 0.037 | 0.494 | 0.491 | 0.248 | 0.308 | 0.560 | 0.000 | -0.458 |
| B2 | quasileak | `unseen_unit_label` | `G2_segment` | COMPLETED | 4 | 1772 | 0.514 ± 0.038 | 0.491 | 0.507 | 0.253 | 0.284 | 0.547 | 0.000 | -0.462 |
| B2 | quasileak | `unseen_unit_label` | `G3_diag_gauss_W` | COMPLETED | 4 | 1772 | 0.488 ± 0.051 | 0.478 | 0.519 | 0.231 | 0.302 | 0.294 | 0.001 | -0.474 |
| B2 | quasileak | `unseen_unit_label` | `G3_diag_gauss_A` | COMPLETED | 4 | 1772 | 0.497 ± 0.043 | 0.479 | 0.516 | 0.242 | 0.292 | 0.320 | 0.000 | -0.476 |
| B2 | quasileak | `unseen_unit_label` | `G4_rel_disp` | COMPLETED | 4 | 1772 | 0.514 ± 0.039 | 0.493 | 0.505 | 0.246 | 0.313 | 0.575 | 0.000 | -0.468 |
| B2 | quasileak | `unseen_unit_label` | `G5_vc` | COMPLETED | 4 | 1772 | 0.562 ± 0.046 | 0.535 | 0.493 | 0.308 | 0.358 | 0.508 | 0.059 | -0.411 |
| B2 | quasileak | `unseen_unit_label` | `G6_bce_aug_ctrl` | COMPLETED | 4 | 1772 | 0.499 ± 0.040 | 0.484 | 0.525 | 0.228 | 0.307 | 0.531 | 0.002 | -0.470 |
| B2 | quasileak | `unseen_unit_label` | `G6_all` | COMPLETED | 4 | 1772 | 0.494 ± 0.038 | 0.479 | 0.547 | 0.229 | 0.302 | 0.536 | 0.001 | -0.474 |
| B2 | quasileak | `unseen_unit_label` | `G8a_ns_all` | COMPLETED | 4 | 1772 | 0.514 ± 0.046 | 0.498 | 0.536 | 0.259 | 0.314 | 0.521 | 0.000 | -0.459 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G0_N1_logreg` | COMPLETED | 4 | 1772 | 0.593 ± 0.044 | 0.553 | 0.518 | 0.174 | 0.481 | N/A | N/A | -0.079 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G0_F3_W` | COMPLETED | 4 | 1772 | 0.512 ± 0.041 | 0.495 | 0.574 | 0.260 | 0.299 | 0.552 | 0.004 | -0.454 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G0_F3_A` | COMPLETED | 4 | 1772 | 0.528 ± 0.043 | 0.505 | 0.541 | 0.252 | 0.319 | 0.582 | 0.000 | -0.449 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G1_dist_margin` | COMPLETED | 4 | 1772 | 0.545 ± 0.040 | 0.518 | 0.547 | 0.274 | 0.337 | 0.581 | 0.000 | -0.436 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G1_infonce` | COMPLETED | 4 | 1772 | 0.547 ± 0.045 | 0.515 | 0.547 | 0.261 | 0.356 | 0.577 | 0.000 | -0.431 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G2_segment` | COMPLETED | 4 | 1772 | 0.531 ± 0.043 | 0.513 | 0.542 | 0.264 | 0.331 | 0.567 | 0.001 | -0.444 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G3_diag_gauss_W` | COMPLETED | 4 | 1772 | 0.487 ± 0.041 | 0.471 | 0.556 | 0.228 | 0.276 | 0.365 | 0.004 | -0.475 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G3_diag_gauss_A` | COMPLETED | 4 | 1772 | 0.508 ± 0.039 | 0.489 | 0.535 | 0.239 | 0.305 | 0.370 | 0.000 | -0.465 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G4_rel_disp` | COMPLETED | 4 | 1772 | 0.531 ± 0.042 | 0.505 | 0.556 | 0.248 | 0.328 | 0.584 | 0.000 | -0.451 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G5_vc` | COMPLETED | 4 | 1772 | 0.579 ± 0.044 | 0.548 | 0.545 | 0.314 | 0.356 | 0.560 | 0.090 | -0.394 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G6_bce_aug_ctrl` | COMPLETED | 4 | 1772 | 0.507 ± 0.035 | 0.487 | 0.535 | 0.240 | 0.308 | 0.554 | 0.003 | -0.462 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G6_all` | COMPLETED | 4 | 1772 | 0.507 ± 0.037 | 0.496 | 0.515 | 0.260 | 0.298 | 0.554 | 0.002 | -0.461 |
| B2 | quasileak | `unseen_strict_doc_unit_excl` | `G8a_ns_all` | COMPLETED | 4 | 1772 | 0.524 ± 0.040 | 0.505 | 0.561 | 0.260 | 0.305 | 0.550 | 0.008 | -0.448 |
| B2 | privasis | `unseen_strict_doc_excl` | `G0_N1_logreg` | COMPLETED | 7 | 1410 | 0.911 ± 0.044 | 0.796 | 0.840 | 0.078 | 0.762 | N/A | N/A | 0.003 |
| B2 | privasis | `unseen_strict_doc_excl` | `G0_F3_W` | COMPLETED | 7 | 1410 | 0.775 ± 0.044 | 0.693 | 0.412 | 0.260 | 0.546 | 0.555 | 0.246 | 0.013 |
| B2 | privasis | `unseen_strict_doc_excl` | `G0_F3_A` | COMPLETED | 7 | 1410 | 0.769 ± 0.038 | 0.690 | 0.623 | 0.255 | 0.542 | 0.605 | 0.297 | -0.019 |
| B2 | privasis | `unseen_strict_doc_excl` | `G1_dist_margin` | COMPLETED | 7 | 1410 | 0.771 ± 0.039 | 0.694 | 0.621 | 0.259 | 0.540 | 0.607 | 0.303 | -0.031 |
| B2 | privasis | `unseen_strict_doc_excl` | `G1_infonce` | COMPLETED | 7 | 1410 | 0.767 ± 0.039 | 0.689 | 0.610 | 0.257 | 0.540 | 0.609 | 0.291 | -0.021 |
| B2 | privasis | `unseen_strict_doc_excl` | `G2_segment` | COMPLETED | 7 | 1410 | 0.769 ± 0.039 | 0.687 | 0.639 | 0.256 | 0.542 | 0.607 | 0.296 | -0.020 |
| B2 | privasis | `unseen_strict_doc_excl` | `G3_diag_gauss_W` | COMPLETED | 7 | 1410 | 0.754 ± 0.051 | 0.699 | 0.493 | 0.260 | 0.553 | 0.425 | 0.166 | -0.011 |
| B2 | privasis | `unseen_strict_doc_excl` | `G3_diag_gauss_A` | COMPLETED | 7 | 1410 | 0.758 ± 0.045 | 0.685 | 0.561 | 0.255 | 0.546 | 0.485 | 0.230 | -0.030 |
| B2 | privasis | `unseen_strict_doc_excl` | `G4_rel_disp` | COMPLETED | 7 | 1410 | 0.771 ± 0.040 | 0.695 | 0.611 | 0.257 | 0.544 | 0.611 | 0.297 | -0.022 |
| B2 | privasis | `unseen_strict_doc_excl` | `G5_vc` | COMPLETED | 7 | 1410 | 0.776 ± 0.044 | 0.694 | 0.424 | 0.258 | 0.547 | 0.555 | 0.248 | 0.009 |
| B2 | privasis | `unseen_strict_doc_excl` | `G6_bce_aug_ctrl` | COMPLETED | 7 | 1410 | 0.768 ± 0.044 | 0.691 | 0.428 | 0.260 | 0.539 | 0.568 | 0.265 | 0.002 |
| B2 | privasis | `unseen_strict_doc_excl` | `G6_all` | COMPLETED | 7 | 1410 | 0.769 ± 0.045 | 0.695 | 0.455 | 0.278 | 0.526 | 0.569 | 0.259 | 0.006 |
| B2 | privasis | `unseen_strict_doc_excl` | `G8a_ns_all` | COMPLETED | 7 | 1410 | 0.767 ± 0.046 | 0.699 | 0.355 | 0.260 | 0.548 | 0.509 | 0.204 | 0.014 |

## 7. T7 — Synthetic 7-Variant Counterfactual Panel (`counterfactual_metrics.csv`, Separate from Original Test)

![Counterfactual DiD](week20_data/figures/fig6_counterfactual_responses.png)
*Figure 6. Difference-in-differences (`DiD = Δs_target − Δs_unaffected`) distributions across 400 single-rule flips per dataset (`w20_cf_parser_v2`).*

| BB | Dataset | Parser | Arm | Docs | 4-Combo AUROC | Tgt Flip | Unaff Stab | Unaff BC | Swap JointFlip | ParaFlip | Para BC | Irrel Stab | Δs_tgt | Δs_unaff | DiD (Mean±SD) | Swap DiD | Rel Flip L1 | Rel Para L1 | Irrel Mass |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | quasileak | `native_N1` | `G0_N1_logreg` | 100 | 0.772 | 0.328 | 0.868 | 0.598 | 0.090 | 0.130 | 0.547 | 0.945 | 1.00 | 0.25 | 0.75 ± 0.83 | 1.49 | N/A | N/A | N/A |
| B1 | quasileak | `w20_cf_parser_v2` | `G0_P2` | 100 | 0.988 | 0.885 | 0.920 | 0.902 | 0.740 | 0.000 | 0.927 | 0.945 | 8.07 | 0.29 | 7.79 ± 3.84 | 15.57 | N/A | N/A | N/A |
| B1 | quasileak | `w20_cf_parser_v2` | `G0_F3_W` | 100 | 0.998 | 0.978 | 0.978 | 0.978 | 0.940 | 0.000 | 0.978 | 0.995 | 1.89 | 0.11 | 1.78 ± 0.38 | 3.57 | 0.000 | 0.000 | 0.047 |
| B1 | quasileak | `w19_parser_v1_audit` | `G0_F3_W__w19_v1` | 100 | 0.750 | 0.500 | 0.500 | 0.500 | 0.000 | 0.828 | 0.100 | 1.000 | 1.00 | 1.00 | 0.00 ± 0.00 | 0.00 | 0.000 | 0.967 | 0.000 |
| B1 | quasileak | `w20_cf_parser_v2` | `G0_F3_A` | 100 | 0.998 | 0.965 | 0.965 | 0.965 | 0.910 | 0.000 | 0.965 | 0.995 | 1.90 | 0.10 | 1.80 ± 0.40 | 3.60 | 0.000 | 0.000 | 0.030 |
| B1 | quasileak | `w20_cf_parser_v2` | `G1_norm_ctrl` | 100 | 0.999 | 0.968 | 0.968 | 0.968 | 0.910 | 0.000 | 0.968 | 0.985 | 1.76 | 0.24 | 1.52 ± 0.33 | 3.04 | 0.000 | 0.000 | 0.095 |
| B1 | quasileak | `w20_cf_parser_v2` | `G1_dist_margin` | 100 | 0.999 | 0.973 | 0.973 | 0.973 | 0.920 | 0.000 | 0.973 | 0.995 | 1.91 | 0.09 | 1.83 ± 0.37 | 3.65 | 0.000 | 0.000 | 0.023 |
| B1 | quasileak | `w20_cf_parser_v2` | `G1_infonce` | 100 | 0.998 | 0.965 | 0.965 | 0.965 | 0.910 | 0.000 | 0.965 | 1.000 | 1.89 | 0.11 | 1.79 ± 0.39 | 3.58 | 0.000 | 0.000 | 0.033 |
| B1 | quasileak | `w20_cf_parser_v2` | `G2_anchor_ctrl` | 100 | 0.998 | 0.965 | 0.965 | 0.965 | 0.910 | 0.000 | 0.965 | 0.995 | 1.89 | 0.11 | 1.79 ± 0.39 | 3.58 | 0.000 | 0.000 | 0.033 |
| B1 | quasileak | `w20_cf_parser_v2` | `G2_segment` | 100 | 0.998 | 0.965 | 0.965 | 0.965 | 0.910 | 0.000 | 0.965 | 1.000 | 1.90 | 0.10 | 1.80 ± 0.40 | 3.60 | 0.000 | 0.000 | 0.030 |
| B1 | quasileak | `w20_cf_parser_v2` | `G2_midpoint` | 100 | 0.998 | 0.965 | 0.965 | 0.965 | 0.910 | 0.000 | 0.965 | 1.000 | 1.90 | 0.10 | 1.80 ± 0.40 | 3.60 | 0.000 | 0.000 | 0.030 |
| B1 | quasileak | `w20_cf_parser_v2` | `G3_euclid_W` | 100 | 0.999 | 0.978 | 0.978 | 0.978 | 0.940 | 0.000 | 0.978 | 0.995 | 1.91 | 0.09 | 1.83 ± 0.36 | 3.66 | 0.000 | 0.000 | 0.041 |
| B1 | quasileak | `w20_cf_parser_v2` | `G3_cap_ctrl_W` | 100 | 0.998 | 0.973 | 0.973 | 0.973 | 0.920 | 0.000 | 0.973 | 0.990 | 1.90 | 0.10 | 1.80 ± 0.38 | 3.61 | 0.000 | 0.000 | 0.042 |
| B1 | quasileak | `w20_cf_parser_v2` | `G3_diag_gauss_W` | 100 | 0.999 | 0.983 | 0.983 | 0.983 | 0.960 | 0.000 | 0.983 | 0.990 | 1.90 | 0.10 | 1.81 ± 0.35 | 3.61 | 0.000 | 0.000 | 0.053 |
| B1 | quasileak | `w20_cf_parser_v2` | `G3_diag_gauss_A` | 100 | 0.999 | 0.963 | 0.963 | 0.963 | 0.900 | 0.000 | 0.963 | 1.000 | 1.91 | 0.09 | 1.82 ± 0.40 | 3.64 | 0.000 | 0.000 | 0.027 |
| B1 | quasileak | `w20_cf_parser_v2` | `G4_rel_disp` | 100 | 0.999 | 0.978 | 0.978 | 0.978 | 0.930 | 0.000 | 0.978 | 0.990 | 1.91 | 0.09 | 1.82 ± 0.36 | 3.63 | 0.000 | 0.000 | 0.026 |
| B1 | quasileak | `w20_cf_parser_v2` | `G5_vc` | 100 | 0.998 | 0.975 | 0.975 | 0.975 | 0.940 | 0.000 | 0.975 | 1.000 | 1.90 | 0.10 | 1.79 ± 0.38 | 3.59 | 0.000 | 0.000 | 0.042 |
| B1 | quasileak | `w20_cf_parser_v2` | `G5_moment` | 100 | 0.999 | 0.968 | 0.968 | 0.968 | 0.920 | 0.000 | 0.968 | 0.990 | 1.86 | 0.14 | 1.72 ± 0.37 | 3.44 | 0.000 | 0.000 | 0.055 |
| B1 | quasileak | `w20_cf_parser_v2` | `G5_rp_gauss` | 100 | 0.998 | 0.970 | 0.970 | 0.970 | 0.910 | 0.000 | 0.970 | 0.995 | 1.90 | 0.10 | 1.80 ± 0.37 | 3.60 | 0.000 | 0.000 | 0.044 |
| B1 | quasileak | `w20_cf_parser_v2` | `G6_bce_aug_ctrl` | 100 | 0.998 | 0.975 | 0.975 | 0.975 | 0.930 | 0.000 | 0.975 | 1.000 | 1.91 | 0.09 | 1.83 ± 0.39 | 3.66 | 0.000 | 0.000 | 0.032 |
| B1 | quasileak | `w20_cf_parser_v2` | `G6_flip` | 100 | 0.998 | 0.980 | 0.980 | 0.980 | 0.950 | 0.000 | 0.980 | 0.995 | 1.91 | 0.09 | 1.81 ± 0.37 | 3.63 | 0.000 | 0.000 | 0.033 |
| B1 | quasileak | `w20_cf_parser_v2` | `G6_inv` | 100 | 0.998 | 0.968 | 0.968 | 0.968 | 0.900 | 0.000 | 0.968 | 0.990 | 1.91 | 0.09 | 1.82 ± 0.39 | 3.64 | 0.000 | 0.000 | 0.033 |
| B1 | quasileak | `w20_cf_parser_v2` | `G6_sel` | 100 | 0.998 | 0.973 | 0.973 | 0.973 | 0.920 | 0.000 | 0.973 | 1.000 | 1.91 | 0.09 | 1.83 ± 0.39 | 3.66 | 0.000 | 0.000 | 0.032 |
| B1 | quasileak | `w20_cf_parser_v2` | `G6_all` | 100 | 0.998 | 0.973 | 0.973 | 0.973 | 0.920 | 0.000 | 0.973 | 0.995 | 1.90 | 0.10 | 1.80 ± 0.39 | 3.59 | 0.000 | 0.000 | 0.036 |
| B1 | quasileak | `w20_cf_parser_v2` | `G8a_ns_all` | 100 | 0.999 | 0.958 | 0.958 | 0.958 | 0.870 | 0.000 | 0.958 | 0.980 | 1.88 | 0.12 | 1.77 ± 0.43 | 3.53 | 0.000 | 0.000 | 0.045 |
| B1 | quasileak | `w20_cf_parser_v2` | `C1_G1_plus_G6` | 100 | 0.998 | 0.970 | 0.970 | 0.970 | 0.910 | 0.000 | 0.970 | 0.990 | 1.89 | 0.11 | 1.79 ± 0.39 | 3.58 | 0.000 | 0.000 | 0.031 |
| B1 | quasileak | `w20_cf_parser_v2` | `C2_G2_plus_G5` | 100 | 0.998 | 0.965 | 0.965 | 0.965 | 0.910 | 0.000 | 0.965 | 0.995 | 1.90 | 0.10 | 1.80 ± 0.42 | 3.61 | 0.000 | 0.000 | 0.025 |
| B1 | quasileak | `w20_cf_parser_v2` | `C3_G3_plus_G6inv` | 100 | 0.998 | 0.975 | 0.975 | 0.975 | 0.930 | 0.000 | 0.975 | 0.995 | 1.90 | 0.10 | 1.79 ± 0.39 | 3.59 | 0.000 | 0.000 | 0.033 |
| B1 | quasileak | `w20_cf_parser_v2` | `C4_G8a_plus_G1` | 100 | 1.000 | 0.973 | 0.973 | 0.973 | 0.920 | 0.000 | 0.973 | 0.980 | 1.92 | 0.08 | 1.84 ± 0.35 | 3.68 | 0.000 | 0.000 | 0.022 |
| B1 | privasis | `native_N1` | `G0_N1_logreg` | 100 | 0.809 | 0.425 | 0.877 | 0.650 | 0.150 | 0.170 | 0.625 | 0.905 | 1.47 | 0.31 | 1.16 ± 1.10 | 2.32 | N/A | N/A | N/A |
| B1 | privasis | `w20_cf_parser_v2` | `G0_P2` | 100 | 0.593 | 0.152 | 0.855 | 0.492 | 0.000 | 0.000 | 0.510 | 0.925 | 0.39 | 0.39 | 0.00 ± 0.76 | 0.00 | N/A | N/A | N/A |
| B1 | privasis | `w20_cf_parser_v2` | `G0_F3_W` | 100 | 0.874 | 0.497 | 0.497 | 0.497 | 0.010 | 0.000 | 0.497 | 0.955 | 1.00 | 1.00 | -0.01 ± 0.24 | -0.02 | 0.000 | 0.000 | 0.323 |
| B1 | privasis | `w19_parser_v1_audit` | `G0_F3_W__w19_v1` | 100 | 0.878 | 0.507 | 0.507 | 0.507 | 0.000 | 0.015 | 0.495 | 0.990 | 1.00 | 1.00 | 0.01 ± 0.15 | 0.01 | 0.160 | 0.078 | 0.326 |
| B1 | privasis | `w20_cf_parser_v2` | `G0_F3_A` | 100 | 0.941 | 0.657 | 0.657 | 0.657 | 0.280 | 0.000 | 0.657 | 0.820 | 1.22 | 0.78 | 0.44 ± 0.61 | 0.88 | 0.000 | 0.000 | 0.272 |
| B1 | privasis | `w20_cf_parser_v2` | `G1_norm_ctrl` | 100 | 0.923 | 0.512 | 0.512 | 0.512 | 0.000 | 0.000 | 0.512 | 0.980 | 1.04 | 0.96 | 0.09 ± 0.18 | 0.18 | 0.000 | 0.000 | 0.318 |
| B1 | privasis | `w20_cf_parser_v2` | `G1_dist_margin` | 100 | 0.943 | 0.682 | 0.682 | 0.682 | 0.350 | 0.000 | 0.682 | 0.810 | 1.25 | 0.75 | 0.49 ± 0.64 | 0.98 | 0.000 | 0.000 | 0.274 |
| B1 | privasis | `w20_cf_parser_v2` | `G1_infonce` | 100 | 0.952 | 0.713 | 0.713 | 0.713 | 0.360 | 0.000 | 0.713 | 0.785 | 1.21 | 0.79 | 0.42 ± 0.50 | 0.84 | 0.000 | 0.000 | 0.283 |
| B1 | privasis | `w20_cf_parser_v2` | `G2_anchor_ctrl` | 100 | 0.940 | 0.662 | 0.662 | 0.662 | 0.280 | 0.000 | 0.662 | 0.810 | 1.23 | 0.77 | 0.46 ± 0.64 | 0.92 | 0.000 | 0.000 | 0.271 |
| B1 | privasis | `w20_cf_parser_v2` | `G2_segment` | 100 | 0.949 | 0.693 | 0.693 | 0.693 | 0.340 | 0.000 | 0.693 | 0.755 | 1.19 | 0.81 | 0.37 ± 0.47 | 0.74 | 0.000 | 0.000 | 0.275 |
| B1 | privasis | `w20_cf_parser_v2` | `G2_midpoint` | 100 | 0.943 | 0.640 | 0.640 | 0.640 | 0.180 | 0.000 | 0.640 | 0.820 | 1.14 | 0.86 | 0.28 ± 0.40 | 0.55 | 0.000 | 0.000 | 0.287 |
| B1 | privasis | `w20_cf_parser_v2` | `G3_euclid_W` | 100 | 0.881 | 0.525 | 0.525 | 0.525 | 0.030 | 0.000 | 0.525 | 0.685 | 1.01 | 0.99 | 0.02 ± 0.26 | 0.04 | 0.000 | 0.000 | 0.348 |
| B1 | privasis | `w20_cf_parser_v2` | `G3_cap_ctrl_W` | 100 | 0.872 | 0.490 | 0.490 | 0.490 | 0.010 | 0.000 | 0.490 | 0.945 | 0.99 | 1.01 | -0.01 ± 0.24 | -0.02 | 0.000 | 0.000 | 0.323 |
| B1 | privasis | `w20_cf_parser_v2` | `G3_diag_gauss_W` | 100 | 0.877 | 0.520 | 0.520 | 0.520 | 0.020 | 0.000 | 0.520 | 0.755 | 1.00 | 1.00 | 0.01 ± 0.22 | 0.01 | 0.000 | 0.000 | 0.282 |
| B1 | privasis | `w20_cf_parser_v2` | `G3_diag_gauss_A` | 100 | 0.902 | 0.588 | 0.588 | 0.588 | 0.110 | 0.000 | 0.588 | 0.775 | 1.09 | 0.91 | 0.19 ± 0.46 | 0.38 | 0.000 | 0.000 | 0.185 |
| B1 | privasis | `w20_cf_parser_v2` | `G4_rel_disp` | 100 | 0.936 | 0.655 | 0.655 | 0.655 | 0.220 | 0.000 | 0.655 | 0.795 | 1.18 | 0.82 | 0.36 ± 0.54 | 0.73 | 0.000 | 0.000 | 0.277 |
| B1 | privasis | `w20_cf_parser_v2` | `G5_vc` | 100 | 0.873 | 0.497 | 0.497 | 0.497 | 0.010 | 0.000 | 0.497 | 0.950 | 0.99 | 1.01 | -0.01 ± 0.27 | -0.03 | 0.000 | 0.000 | 0.322 |
| B1 | privasis | `w20_cf_parser_v2` | `G5_moment` | 100 | 0.872 | 0.492 | 0.492 | 0.492 | 0.010 | 0.000 | 0.492 | 0.940 | 0.99 | 1.01 | -0.01 ± 0.28 | -0.03 | 0.000 | 0.000 | 0.322 |
| B1 | privasis | `w20_cf_parser_v2` | `G5_rp_gauss` | 100 | 0.870 | 0.487 | 0.487 | 0.487 | 0.030 | 0.000 | 0.487 | 0.900 | 0.99 | 1.01 | -0.02 ± 0.32 | -0.04 | 0.000 | 0.000 | 0.318 |
| B1 | privasis | `w20_cf_parser_v2` | `G6_bce_aug_ctrl` | 100 | 0.875 | 0.495 | 0.495 | 0.495 | 0.010 | 0.000 | 0.495 | 0.925 | 1.00 | 1.00 | -0.00 ± 0.24 | -0.01 | 0.000 | 0.000 | 0.321 |
| B1 | privasis | `w20_cf_parser_v2` | `G6_flip` | 100 | 0.909 | 0.532 | 0.532 | 0.532 | 0.040 | 0.000 | 0.532 | 0.900 | 1.06 | 0.94 | 0.12 ± 0.33 | 0.24 | 0.000 | 0.000 | 0.302 |
| B1 | privasis | `w20_cf_parser_v2` | `G6_inv` | 100 | 0.877 | 0.500 | 0.500 | 0.500 | 0.000 | 0.000 | 0.500 | 0.960 | 1.00 | 1.00 | 0.01 ± 0.26 | 0.01 | 0.000 | 0.000 | 0.319 |
| B1 | privasis | `w20_cf_parser_v2` | `G6_sel` | 100 | 0.875 | 0.495 | 0.495 | 0.495 | 0.010 | 0.000 | 0.495 | 0.925 | 1.00 | 1.00 | -0.00 ± 0.24 | -0.01 | 0.000 | 0.000 | 0.321 |
| B1 | privasis | `w20_cf_parser_v2` | `G6_all` | 100 | 0.879 | 0.502 | 0.502 | 0.502 | 0.010 | 0.000 | 0.502 | 0.950 | 1.00 | 1.00 | 0.01 ± 0.26 | 0.02 | 0.000 | 0.000 | 0.317 |
| B1 | privasis | `w20_cf_parser_v2` | `G8a_ns_all` | 100 | 0.893 | 0.547 | 0.547 | 0.547 | 0.110 | 0.000 | 0.547 | 0.760 | 1.05 | 0.95 | 0.09 ± 0.42 | 0.19 | 0.000 | 0.000 | 0.279 |
| B1 | privasis | `w20_cf_parser_v2` | `C1_G1_plus_G6` | 100 | 0.947 | 0.705 | 0.705 | 0.705 | 0.320 | 0.000 | 0.705 | 0.805 | 1.24 | 0.76 | 0.49 ± 0.59 | 0.97 | 0.000 | 0.000 | 0.257 |
| B1 | privasis | `w20_cf_parser_v2` | `C2_G2_plus_G5` | 100 | 0.951 | 0.695 | 0.695 | 0.695 | 0.300 | 0.000 | 0.695 | 0.775 | 1.21 | 0.79 | 0.42 ± 0.51 | 0.84 | 0.000 | 0.000 | 0.273 |
| B1 | privasis | `w20_cf_parser_v2` | `C3_G3_plus_G6inv` | 100 | 0.882 | 0.515 | 0.515 | 0.515 | 0.070 | 0.000 | 0.515 | 0.750 | 1.02 | 0.98 | 0.04 ± 0.27 | 0.07 | 0.000 | 0.000 | 0.225 |
| B1 | privasis | `w20_cf_parser_v2` | `C4_G8a_plus_G1` | 100 | 0.937 | 0.670 | 0.670 | 0.670 | 0.330 | 0.000 | 0.670 | 0.685 | 1.18 | 0.82 | 0.37 ± 0.54 | 0.73 | 0.000 | 0.000 | 0.290 |
| B2 | quasileak | `native_N1` | `G0_N1_logreg` | 100 | 0.562 | 0.133 | 0.910 | 0.510 | 0.020 | 0.168 | 0.468 | 0.900 | 0.16 | 0.00 | 0.16 ± 0.32 | 0.32 | N/A | N/A | N/A |
| B2 | quasileak | `w20_cf_parser_v2` | `G0_P2` | 100 | 0.976 | 0.785 | 0.870 | 0.828 | 0.580 | 0.000 | 0.887 | 0.945 | 7.27 | 0.06 | 7.21 ± 3.87 | 14.42 | N/A | N/A | N/A |
| B2 | quasileak | `w20_cf_parser_v2` | `G0_F3_W` | 100 | 0.999 | 0.980 | 0.980 | 0.980 | 0.950 | 0.000 | 0.980 | 0.990 | 1.92 | 0.08 | 1.83 ± 0.35 | 3.66 | 0.000 | 0.000 | 0.041 |
| B2 | quasileak | `w19_parser_v1_audit` | `G0_F3_W__w19_v1` | 100 | 0.750 | 0.500 | 0.500 | 0.500 | 0.000 | 0.605 | 0.395 | 1.000 | 1.00 | 1.00 | 0.00 ± 0.00 | 0.00 | 0.000 | 1.035 | 0.000 |
| B2 | quasileak | `w20_cf_parser_v2` | `G0_F3_A` | 100 | 1.000 | 0.978 | 0.978 | 0.978 | 0.930 | 0.000 | 0.978 | 0.990 | 1.94 | 0.06 | 1.87 ± 0.29 | 3.75 | 0.000 | 0.000 | 0.027 |
| B2 | quasileak | `w20_cf_parser_v2` | `G1_norm_ctrl` | 100 | 1.000 | 0.978 | 0.978 | 0.978 | 0.930 | 0.000 | 0.978 | 0.990 | 1.79 | 0.21 | 1.57 ± 0.29 | 3.15 | 0.000 | 0.000 | 0.092 |
| B2 | quasileak | `w20_cf_parser_v2` | `G1_dist_margin` | 100 | 1.000 | 0.980 | 0.980 | 0.980 | 0.950 | 0.000 | 0.980 | 0.995 | 1.94 | 0.06 | 1.87 ± 0.29 | 3.74 | 0.000 | 0.000 | 0.024 |
| B2 | quasileak | `w20_cf_parser_v2` | `G1_infonce` | 100 | 1.000 | 0.978 | 0.978 | 0.978 | 0.940 | 0.000 | 0.978 | 0.995 | 1.93 | 0.07 | 1.86 ± 0.29 | 3.73 | 0.000 | 0.000 | 0.028 |
| B2 | quasileak | `w20_cf_parser_v2` | `G2_anchor_ctrl` | 100 | 1.000 | 0.978 | 0.978 | 0.978 | 0.930 | 0.000 | 0.978 | 0.990 | 1.94 | 0.06 | 1.88 ± 0.29 | 3.75 | 0.000 | 0.000 | 0.027 |
| B2 | quasileak | `w20_cf_parser_v2` | `G2_segment` | 100 | 1.000 | 0.973 | 0.973 | 0.973 | 0.920 | 0.000 | 0.973 | 0.990 | 1.91 | 0.09 | 1.82 ± 0.34 | 3.64 | 0.000 | 0.000 | 0.038 |
| B2 | quasileak | `w20_cf_parser_v2` | `G2_midpoint` | 100 | 1.000 | 0.978 | 0.978 | 0.978 | 0.940 | 0.000 | 0.978 | 1.000 | 1.92 | 0.08 | 1.85 ± 0.34 | 3.70 | 0.000 | 0.000 | 0.027 |
| B2 | quasileak | `w20_cf_parser_v2` | `G3_euclid_W` | 100 | 1.000 | 0.978 | 0.978 | 0.978 | 0.950 | 0.000 | 0.978 | 0.985 | 1.91 | 0.09 | 1.83 ± 0.35 | 3.65 | 0.000 | 0.000 | 0.043 |
| B2 | quasileak | `w20_cf_parser_v2` | `G3_cap_ctrl_W` | 100 | 0.999 | 0.980 | 0.980 | 0.980 | 0.950 | 0.000 | 0.980 | 0.990 | 1.92 | 0.08 | 1.84 ± 0.35 | 3.67 | 0.000 | 0.000 | 0.040 |
| B2 | quasileak | `w20_cf_parser_v2` | `G3_diag_gauss_W` | 100 | 0.999 | 0.973 | 0.973 | 0.973 | 0.930 | 0.000 | 0.973 | 0.980 | 1.92 | 0.08 | 1.85 ± 0.36 | 3.69 | 0.000 | 0.000 | 0.041 |
| B2 | quasileak | `w20_cf_parser_v2` | `G3_diag_gauss_A` | 100 | 1.000 | 0.985 | 0.985 | 0.985 | 0.970 | 0.000 | 0.985 | 0.995 | 1.94 | 0.06 | 1.88 ± 0.28 | 3.77 | 0.000 | 0.000 | 0.027 |
| B2 | quasileak | `w20_cf_parser_v2` | `G4_rel_disp` | 100 | 1.000 | 0.983 | 0.983 | 0.983 | 0.960 | 0.000 | 0.983 | 1.000 | 1.95 | 0.05 | 1.89 ± 0.31 | 3.79 | 0.000 | 0.000 | 0.017 |
| B2 | quasileak | `w20_cf_parser_v2` | `G5_vc` | 100 | 0.999 | 0.973 | 0.973 | 0.973 | 0.930 | 0.000 | 0.973 | 0.995 | 1.91 | 0.09 | 1.81 ± 0.38 | 3.63 | 0.000 | 0.000 | 0.040 |
| B2 | quasileak | `w20_cf_parser_v2` | `G5_moment` | 100 | 1.000 | 0.975 | 0.975 | 0.975 | 0.930 | 0.000 | 0.975 | 0.985 | 1.87 | 0.13 | 1.75 ± 0.33 | 3.50 | 0.000 | 0.000 | 0.057 |
| B2 | quasileak | `w20_cf_parser_v2` | `G5_rp_gauss` | 100 | 0.999 | 0.978 | 0.978 | 0.978 | 0.940 | 0.000 | 0.978 | 0.995 | 1.90 | 0.10 | 1.80 ± 0.35 | 3.61 | 0.000 | 0.000 | 0.045 |
| B2 | quasileak | `w20_cf_parser_v2` | `G6_bce_aug_ctrl` | 100 | 1.000 | 0.985 | 0.985 | 0.985 | 0.960 | 0.000 | 0.985 | 1.000 | 1.94 | 0.06 | 1.88 ± 0.30 | 3.76 | 0.000 | 0.000 | 0.029 |
| B2 | quasileak | `w20_cf_parser_v2` | `G6_flip` | 100 | 1.000 | 0.980 | 0.980 | 0.980 | 0.950 | 0.000 | 0.980 | 0.995 | 1.93 | 0.07 | 1.86 ± 0.32 | 3.73 | 0.000 | 0.000 | 0.028 |
| B2 | quasileak | `w20_cf_parser_v2` | `G6_inv` | 100 | 1.000 | 0.985 | 0.985 | 0.985 | 0.960 | 0.000 | 0.985 | 1.000 | 1.94 | 0.06 | 1.87 ± 0.29 | 3.75 | 0.000 | 0.000 | 0.030 |
| B2 | quasileak | `w20_cf_parser_v2` | `G6_sel` | 100 | 1.000 | 0.983 | 0.983 | 0.983 | 0.960 | 0.000 | 0.983 | 1.000 | 1.93 | 0.07 | 1.86 ± 0.30 | 3.73 | 0.000 | 0.000 | 0.032 |
| B2 | quasileak | `w20_cf_parser_v2` | `G6_all` | 100 | 1.000 | 0.983 | 0.983 | 0.983 | 0.950 | 0.000 | 0.983 | 1.000 | 1.94 | 0.06 | 1.88 ± 0.30 | 3.77 | 0.000 | 0.000 | 0.025 |
| B2 | quasileak | `w20_cf_parser_v2` | `G8a_ns_all` | 100 | 0.999 | 0.978 | 0.978 | 0.978 | 0.950 | 0.000 | 0.978 | 0.990 | 1.92 | 0.08 | 1.84 ± 0.36 | 3.68 | 0.000 | 0.000 | 0.035 |
| B2 | quasileak | `w20_cf_parser_v2` | `C1_G1_plus_G6` | 100 | 1.000 | 0.980 | 0.980 | 0.980 | 0.950 | 0.000 | 0.980 | 0.995 | 1.95 | 0.05 | 1.89 ± 0.29 | 3.78 | 0.000 | 0.000 | 0.021 |
| B2 | quasileak | `w20_cf_parser_v2` | `C2_G2_plus_G5` | 100 | 1.000 | 0.978 | 0.978 | 0.978 | 0.940 | 0.000 | 0.978 | 0.995 | 1.94 | 0.06 | 1.87 ± 0.32 | 3.74 | 0.000 | 0.000 | 0.028 |
| B2 | quasileak | `w20_cf_parser_v2` | `C3_G3_plus_G6inv` | 100 | 0.999 | 0.970 | 0.970 | 0.970 | 0.900 | 0.000 | 0.970 | 0.990 | 1.92 | 0.08 | 1.83 ± 0.38 | 3.66 | 0.000 | 0.000 | 0.031 |
| B2 | quasileak | `w20_cf_parser_v2` | `C4_G8a_plus_G1` | 100 | 1.000 | 0.983 | 0.983 | 0.983 | 0.950 | 0.000 | 0.983 | 0.990 | 1.94 | 0.06 | 1.89 ± 0.29 | 3.77 | 0.000 | 0.000 | 0.015 |
| B2 | privasis | `native_N1` | `G0_N1_logreg` | 100 | 0.652 | 0.237 | 0.917 | 0.578 | 0.050 | 0.058 | 0.562 | 0.940 | 0.55 | 0.14 | 0.41 ± 0.63 | 0.82 | N/A | N/A | N/A |
| B2 | privasis | `w20_cf_parser_v2` | `G0_P2` | 100 | 0.515 | 0.035 | 0.955 | 0.487 | 0.000 | 0.000 | 0.507 | 0.945 | 0.00 | 0.01 | -0.01 ± 0.41 | -0.01 | N/A | N/A | N/A |
| B2 | privasis | `w20_cf_parser_v2` | `G0_F3_W` | 100 | 0.907 | 0.507 | 0.507 | 0.507 | 0.000 | 0.000 | 0.507 | 0.975 | 1.03 | 0.97 | 0.05 ± 0.17 | 0.10 | 0.000 | 0.000 | 0.326 |
| B2 | privasis | `w19_parser_v1_audit` | `G0_F3_W__w19_v1` | 100 | 0.880 | 0.502 | 0.502 | 0.502 | 0.000 | 0.022 | 0.490 | 0.985 | 1.00 | 1.00 | 0.01 ± 0.16 | 0.02 | 0.189 | 0.147 | 0.328 |
| B2 | privasis | `w20_cf_parser_v2` | `G0_F3_A` | 100 | 0.958 | 0.715 | 0.715 | 0.715 | 0.340 | 0.000 | 0.715 | 0.830 | 1.28 | 0.72 | 0.56 ± 0.60 | 1.11 | 0.000 | 0.000 | 0.218 |
| B2 | privasis | `w20_cf_parser_v2` | `G1_norm_ctrl` | 100 | 0.953 | 0.672 | 0.672 | 0.672 | 0.250 | 0.000 | 0.672 | 0.725 | 1.12 | 0.88 | 0.25 ± 0.30 | 0.50 | 0.000 | 0.000 | 0.277 |
| B2 | privasis | `w20_cf_parser_v2` | `G1_dist_margin` | 100 | 0.956 | 0.725 | 0.725 | 0.725 | 0.330 | 0.000 | 0.725 | 0.855 | 1.28 | 0.72 | 0.57 ± 0.59 | 1.13 | 0.000 | 0.000 | 0.189 |
| B2 | privasis | `w20_cf_parser_v2` | `G1_infonce` | 100 | 0.958 | 0.695 | 0.695 | 0.695 | 0.260 | 0.000 | 0.695 | 0.840 | 1.25 | 0.75 | 0.49 ± 0.52 | 0.99 | 0.000 | 0.000 | 0.238 |
| B2 | privasis | `w20_cf_parser_v2` | `G2_anchor_ctrl` | 100 | 0.956 | 0.730 | 0.730 | 0.730 | 0.380 | 0.000 | 0.730 | 0.825 | 1.28 | 0.72 | 0.55 ± 0.61 | 1.11 | 0.000 | 0.000 | 0.216 |
| B2 | privasis | `w20_cf_parser_v2` | `G2_segment` | 100 | 0.956 | 0.728 | 0.728 | 0.728 | 0.330 | 0.000 | 0.728 | 0.825 | 1.24 | 0.76 | 0.47 ± 0.51 | 0.94 | 0.000 | 0.000 | 0.237 |
| B2 | privasis | `w20_cf_parser_v2` | `G2_midpoint` | 100 | 0.940 | 0.645 | 0.645 | 0.645 | 0.200 | 0.000 | 0.645 | 0.860 | 1.20 | 0.80 | 0.39 ± 0.51 | 0.78 | 0.000 | 0.000 | 0.248 |
| B2 | privasis | `w20_cf_parser_v2` | `G3_euclid_W` | 100 | 0.906 | 0.595 | 0.595 | 0.595 | 0.210 | 0.000 | 0.595 | 0.755 | 1.09 | 0.91 | 0.17 ± 0.41 | 0.34 | 0.000 | 0.000 | 0.319 |
| B2 | privasis | `w20_cf_parser_v2` | `G3_cap_ctrl_W` | 100 | 0.907 | 0.510 | 0.510 | 0.510 | 0.000 | 0.000 | 0.510 | 0.975 | 1.03 | 0.97 | 0.05 ± 0.17 | 0.10 | 0.000 | 0.000 | 0.326 |
| B2 | privasis | `w20_cf_parser_v2` | `G3_diag_gauss_W` | 100 | 0.899 | 0.562 | 0.562 | 0.562 | 0.140 | 0.000 | 0.562 | 0.710 | 1.06 | 0.94 | 0.11 ± 0.30 | 0.22 | 0.000 | 0.000 | 0.383 |
| B2 | privasis | `w20_cf_parser_v2` | `G3_diag_gauss_A` | 100 | 0.926 | 0.623 | 0.623 | 0.623 | 0.220 | 0.000 | 0.623 | 0.700 | 1.17 | 0.83 | 0.34 ± 0.48 | 0.67 | 0.000 | 0.000 | 0.338 |
| B2 | privasis | `w20_cf_parser_v2` | `G4_rel_disp` | 100 | 0.957 | 0.713 | 0.713 | 0.713 | 0.310 | 0.000 | 0.713 | 0.850 | 1.26 | 0.74 | 0.53 ± 0.56 | 1.06 | 0.000 | 0.000 | 0.213 |
| B2 | privasis | `w20_cf_parser_v2` | `G5_vc` | 100 | 0.899 | 0.520 | 0.520 | 0.520 | 0.000 | 0.000 | 0.520 | 0.930 | 1.03 | 0.97 | 0.07 ± 0.26 | 0.13 | 0.000 | 0.000 | 0.328 |
| B2 | privasis | `w20_cf_parser_v2` | `G5_moment` | 100 | 0.901 | 0.532 | 0.532 | 0.532 | 0.010 | 0.000 | 0.532 | 0.920 | 1.04 | 0.96 | 0.08 ± 0.27 | 0.16 | 0.000 | 0.000 | 0.329 |
| B2 | privasis | `w20_cf_parser_v2` | `G5_rp_gauss` | 100 | 0.906 | 0.507 | 0.507 | 0.507 | 0.000 | 0.000 | 0.507 | 0.975 | 1.02 | 0.98 | 0.05 ± 0.16 | 0.10 | 0.000 | 0.000 | 0.328 |
| B2 | privasis | `w20_cf_parser_v2` | `G6_bce_aug_ctrl` | 100 | 0.932 | 0.635 | 0.635 | 0.635 | 0.190 | 0.000 | 0.635 | 0.845 | 1.14 | 0.86 | 0.29 ± 0.40 | 0.57 | 0.000 | 0.000 | 0.266 |
| B2 | privasis | `w20_cf_parser_v2` | `G6_flip` | 100 | 0.932 | 0.635 | 0.635 | 0.635 | 0.200 | 0.000 | 0.635 | 0.845 | 1.14 | 0.86 | 0.29 ± 0.41 | 0.57 | 0.000 | 0.000 | 0.266 |
| B2 | privasis | `w20_cf_parser_v2` | `G6_inv` | 100 | 0.922 | 0.580 | 0.580 | 0.580 | 0.080 | 0.000 | 0.580 | 0.860 | 1.08 | 0.92 | 0.16 ± 0.29 | 0.33 | 0.000 | 0.000 | 0.300 |
| B2 | privasis | `w20_cf_parser_v2` | `G6_sel` | 100 | 0.932 | 0.637 | 0.637 | 0.637 | 0.190 | 0.000 | 0.637 | 0.835 | 1.14 | 0.86 | 0.29 ± 0.40 | 0.57 | 0.000 | 0.000 | 0.266 |
| B2 | privasis | `w20_cf_parser_v2` | `G6_all` | 100 | 0.925 | 0.580 | 0.580 | 0.580 | 0.030 | 0.000 | 0.580 | 0.855 | 1.09 | 0.91 | 0.18 ± 0.28 | 0.36 | 0.000 | 0.000 | 0.297 |
| B2 | privasis | `w20_cf_parser_v2` | `G8a_ns_all` | 100 | 0.903 | 0.525 | 0.525 | 0.525 | 0.020 | 0.000 | 0.525 | 0.940 | 1.05 | 0.95 | 0.11 ± 0.33 | 0.22 | 0.000 | 0.000 | 0.303 |
| B2 | privasis | `w20_cf_parser_v2` | `C1_G1_plus_G6` | 100 | 0.957 | 0.708 | 0.708 | 0.708 | 0.310 | 0.000 | 0.708 | 0.850 | 1.27 | 0.73 | 0.55 ± 0.60 | 1.10 | 0.000 | 0.000 | 0.209 |
| B2 | privasis | `w20_cf_parser_v2` | `C2_G2_plus_G5` | 100 | 0.956 | 0.728 | 0.728 | 0.728 | 0.320 | 0.000 | 0.728 | 0.835 | 1.24 | 0.76 | 0.47 ± 0.52 | 0.94 | 0.000 | 0.000 | 0.239 |
| B2 | privasis | `w20_cf_parser_v2` | `C3_G3_plus_G6inv` | 100 | 0.902 | 0.555 | 0.555 | 0.555 | 0.140 | 0.000 | 0.555 | 0.670 | 1.07 | 0.93 | 0.15 ± 0.34 | 0.30 | 0.000 | 0.000 | 0.401 |
| B2 | privasis | `w20_cf_parser_v2` | `C4_G8a_plus_G1` | 100 | 0.946 | 0.690 | 0.690 | 0.690 | 0.310 | 0.000 | 0.690 | 0.760 | 1.19 | 0.81 | 0.38 ± 0.47 | 0.76 | 0.000 | 0.000 | 0.291 |

## 8. T8 — Post-Training Fresh Probes on Frozen Transformed Embeddings (`posttraining_probe_metrics.csv`, E5)

| BB | Dataset | Projector Arm | r | Fresh Probe | Params | Dec AUROC | Dec F1 | App AUROC | App AUPRC | Top-1 | MRR | n |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | quasileak | `ORIG_PCA_r8` | 7 | `fixed_cosine` | 1 | 0.681 | 0.623 | 0.526 | 0.151 | 0.167 | 0.368 | 1772 |
| B1 | quasileak | `ORIG_PCA_r8` | 7 | `linear_pair` | 15 | 0.681 | 0.625 | 0.509 | 0.130 | 0.141 | 0.354 | 1772 |
| B1 | quasileak | `ORIG_PCA_r8` | 7 | `bilinear_pair` | 50 | 0.885 | 0.795 | 0.892 | 0.583 | 0.599 | 0.754 | 1772 |
| B1 | quasileak | `ORIG_PCA_r8` | 7 | `matched_mlp` | 257 | 0.888 | 0.816 | 0.851 | 0.475 | 0.605 | 0.757 | 1772 |
| B1 | quasileak | `ORIG_PCA_r8` | 7 | `knn_k5` | 0 | 0.858 | 0.722 | 0.878 | 0.469 | 0.552 | 0.717 | 1772 |
| B1 | quasileak | `G0_F3_W` | 7 | `fixed_cosine` | 1 | 0.947 | 0.898 | 0.964 | 0.884 | 0.819 | 0.890 | 1772 |
| B1 | quasileak | `G0_F3_W` | 7 | `linear_pair` | 15 | 0.681 | 0.625 | 0.519 | 0.138 | 0.123 | 0.344 | 1772 |
| B1 | quasileak | `G0_F3_W` | 7 | `bilinear_pair` | 50 | 0.949 | 0.899 | 0.955 | 0.836 | 0.812 | 0.886 | 1772 |
| B1 | quasileak | `G0_F3_W` | 7 | `matched_mlp` | 257 | 0.946 | 0.897 | 0.888 | 0.605 | 0.808 | 0.886 | 1772 |
| B1 | quasileak | `G0_F3_W` | 7 | `knn_k5` | 0 | 0.944 | 0.786 | 0.952 | 0.761 | 0.827 | 0.891 | 1772 |
| B1 | quasileak | `G0_F3_A` | 7 | `fixed_cosine` | 1 | 0.963 | 0.921 | 0.978 | 0.928 | 0.874 | 0.924 | 1772 |
| B1 | quasileak | `G0_F3_A` | 7 | `linear_pair` | 15 | 0.681 | 0.625 | 0.520 | 0.138 | 0.123 | 0.343 | 1772 |
| B1 | quasileak | `G0_F3_A` | 7 | `bilinear_pair` | 50 | 0.964 | 0.926 | 0.969 | 0.883 | 0.874 | 0.925 | 1772 |
| B1 | quasileak | `G0_F3_A` | 7 | `matched_mlp` | 257 | 0.963 | 0.931 | 0.890 | 0.594 | 0.870 | 0.921 | 1772 |
| B1 | quasileak | `G0_F3_A` | 7 | `knn_k5` | 0 | 0.959 | 0.790 | 0.969 | 0.841 | 0.875 | 0.922 | 1772 |
| B1 | quasileak | `G1_dist_margin` | 7 | `fixed_cosine` | 1 | 0.971 | 0.941 | 0.983 | 0.946 | 0.893 | 0.936 | 1772 |
| B1 | quasileak | `G1_dist_margin` | 7 | `linear_pair` | 15 | 0.681 | 0.628 | 0.514 | 0.138 | 0.123 | 0.341 | 1772 |
| B1 | quasileak | `G1_dist_margin` | 7 | `bilinear_pair` | 50 | 0.969 | 0.927 | 0.970 | 0.886 | 0.876 | 0.927 | 1772 |
| B1 | quasileak | `G1_dist_margin` | 7 | `matched_mlp` | 257 | 0.969 | 0.935 | 0.914 | 0.672 | 0.885 | 0.931 | 1772 |
| B1 | quasileak | `G1_dist_margin` | 7 | `knn_k5` | 0 | 0.967 | 0.793 | 0.974 | 0.866 | 0.899 | 0.938 | 1772 |
| B1 | quasileak | `G1_infonce` | 7 | `fixed_cosine` | 1 | 0.962 | 0.926 | 0.977 | 0.923 | 0.867 | 0.919 | 1772 |
| B1 | quasileak | `G1_infonce` | 7 | `linear_pair` | 15 | 0.681 | 0.624 | 0.522 | 0.137 | 0.123 | 0.343 | 1772 |
| B1 | quasileak | `G1_infonce` | 7 | `bilinear_pair` | 50 | 0.965 | 0.926 | 0.968 | 0.880 | 0.870 | 0.923 | 1772 |
| B1 | quasileak | `G1_infonce` | 7 | `matched_mlp` | 257 | 0.964 | 0.926 | 0.902 | 0.631 | 0.868 | 0.923 | 1772 |
| B1 | quasileak | `G1_infonce` | 7 | `knn_k5` | 0 | 0.958 | 0.787 | 0.968 | 0.832 | 0.872 | 0.921 | 1772 |
| B1 | quasileak | `G2_segment` | 7 | `fixed_cosine` | 1 | 0.964 | 0.925 | 0.978 | 0.928 | 0.874 | 0.924 | 1772 |
| B1 | quasileak | `G2_segment` | 7 | `linear_pair` | 15 | 0.681 | 0.628 | 0.512 | 0.137 | 0.123 | 0.342 | 1772 |
| B1 | quasileak | `G2_segment` | 7 | `bilinear_pair` | 50 | 0.965 | 0.929 | 0.971 | 0.890 | 0.879 | 0.928 | 1772 |
| B1 | quasileak | `G2_segment` | 7 | `matched_mlp` | 257 | 0.963 | 0.931 | 0.892 | 0.603 | 0.869 | 0.921 | 1772 |
| B1 | quasileak | `G2_segment` | 7 | `knn_k5` | 0 | 0.961 | 0.791 | 0.970 | 0.845 | 0.879 | 0.925 | 1772 |
| B1 | quasileak | `G2_midpoint` | 7 | `fixed_cosine` | 1 | 0.964 | 0.925 | 0.978 | 0.928 | 0.874 | 0.924 | 1772 |
| B1 | quasileak | `G2_midpoint` | 7 | `linear_pair` | 15 | 0.681 | 0.625 | 0.529 | 0.141 | 0.123 | 0.344 | 1772 |
| B1 | quasileak | `G2_midpoint` | 7 | `bilinear_pair` | 50 | 0.966 | 0.928 | 0.971 | 0.893 | 0.878 | 0.927 | 1772 |
| B1 | quasileak | `G2_midpoint` | 7 | `matched_mlp` | 257 | 0.963 | 0.931 | 0.892 | 0.602 | 0.869 | 0.921 | 1772 |
| B1 | quasileak | `G2_midpoint` | 7 | `knn_k5` | 0 | 0.961 | 0.791 | 0.970 | 0.845 | 0.879 | 0.925 | 1772 |
| B1 | quasileak | `G3_diag_gauss_W` | 7 | `fixed_cosine` | 1 | 0.946 | 0.900 | 0.963 | 0.880 | 0.812 | 0.884 | 1772 |
| B1 | quasileak | `G3_diag_gauss_W` | 7 | `linear_pair` | 15 | 0.682 | 0.624 | 0.518 | 0.136 | 0.123 | 0.343 | 1772 |
| B1 | quasileak | `G3_diag_gauss_W` | 7 | `bilinear_pair` | 50 | 0.948 | 0.893 | 0.953 | 0.826 | 0.813 | 0.885 | 1772 |
| B1 | quasileak | `G3_diag_gauss_W` | 7 | `matched_mlp` | 257 | 0.951 | 0.897 | 0.901 | 0.630 | 0.821 | 0.894 | 1772 |
| B1 | quasileak | `G3_diag_gauss_W` | 7 | `knn_k5` | 0 | 0.940 | 0.786 | 0.959 | 0.768 | 0.817 | 0.886 | 1772 |
| B1 | quasileak | `G3_diag_gauss_A` | 7 | `fixed_cosine` | 1 | 0.960 | 0.925 | 0.974 | 0.913 | 0.865 | 0.917 | 1772 |
| B1 | quasileak | `G3_diag_gauss_A` | 7 | `linear_pair` | 15 | 0.681 | 0.625 | 0.521 | 0.142 | 0.123 | 0.344 | 1772 |
| B1 | quasileak | `G3_diag_gauss_A` | 7 | `bilinear_pair` | 50 | 0.963 | 0.921 | 0.966 | 0.875 | 0.861 | 0.917 | 1772 |
| B1 | quasileak | `G3_diag_gauss_A` | 7 | `matched_mlp` | 257 | 0.961 | 0.929 | 0.890 | 0.605 | 0.872 | 0.924 | 1772 |
| B1 | quasileak | `G3_diag_gauss_A` | 7 | `knn_k5` | 0 | 0.954 | 0.784 | 0.966 | 0.814 | 0.848 | 0.908 | 1772 |
| B1 | quasileak | `G4_rel_disp` | 7 | `fixed_cosine` | 1 | 0.974 | 0.942 | 0.988 | 0.954 | 0.900 | 0.942 | 1772 |
| B1 | quasileak | `G4_rel_disp` | 7 | `linear_pair` | 15 | 0.682 | 0.628 | 0.530 | 0.143 | 0.123 | 0.341 | 1772 |
| B1 | quasileak | `G4_rel_disp` | 7 | `bilinear_pair` | 50 | 0.972 | 0.941 | 0.980 | 0.916 | 0.889 | 0.936 | 1772 |
| B1 | quasileak | `G4_rel_disp` | 7 | `matched_mlp` | 257 | 0.976 | 0.952 | 0.938 | 0.750 | 0.904 | 0.946 | 1772 |
| B1 | quasileak | `G4_rel_disp` | 7 | `knn_k5` | 0 | 0.972 | 0.799 | 0.978 | 0.875 | 0.906 | 0.943 | 1772 |
| B1 | quasileak | `G5_vc` | 7 | `fixed_cosine` | 1 | 0.948 | 0.907 | 0.972 | 0.904 | 0.837 | 0.902 | 1772 |
| B1 | quasileak | `G5_vc` | 7 | `linear_pair` | 15 | 0.675 | 0.624 | 0.534 | 0.139 | 0.123 | 0.345 | 1772 |
| B1 | quasileak | `G5_vc` | 7 | `bilinear_pair` | 50 | 0.952 | 0.900 | 0.968 | 0.878 | 0.848 | 0.908 | 1772 |
| B1 | quasileak | `G5_vc` | 7 | `matched_mlp` | 257 | 0.954 | 0.910 | 0.916 | 0.666 | 0.849 | 0.910 | 1772 |
| B1 | quasileak | `G5_vc` | 7 | `knn_k5` | 0 | 0.943 | 0.789 | 0.960 | 0.787 | 0.837 | 0.900 | 1772 |
| B1 | quasileak | `G5_moment` | 7 | `fixed_cosine` | 1 | 0.960 | 0.922 | 0.981 | 0.932 | 0.852 | 0.914 | 1772 |
| B1 | quasileak | `G5_moment` | 7 | `linear_pair` | 15 | 0.680 | 0.623 | 0.516 | 0.143 | 0.123 | 0.345 | 1772 |
| B1 | quasileak | `G5_moment` | 7 | `bilinear_pair` | 50 | 0.962 | 0.915 | 0.978 | 0.909 | 0.860 | 0.918 | 1772 |
| B1 | quasileak | `G5_moment` | 7 | `matched_mlp` | 257 | 0.963 | 0.925 | 0.939 | 0.739 | 0.852 | 0.916 | 1772 |
| B1 | quasileak | `G5_moment` | 7 | `knn_k5` | 0 | 0.956 | 0.798 | 0.971 | 0.820 | 0.860 | 0.914 | 1772 |
| B1 | quasileak | `G5_rp_gauss` | 7 | `fixed_cosine` | 1 | 0.946 | 0.903 | 0.967 | 0.892 | 0.828 | 0.897 | 1772 |
| B1 | quasileak | `G5_rp_gauss` | 7 | `linear_pair` | 15 | 0.681 | 0.619 | 0.505 | 0.135 | 0.123 | 0.341 | 1772 |
| B1 | quasileak | `G5_rp_gauss` | 7 | `bilinear_pair` | 50 | 0.946 | 0.891 | 0.956 | 0.836 | 0.812 | 0.886 | 1772 |
| B1 | quasileak | `G5_rp_gauss` | 7 | `matched_mlp` | 257 | 0.949 | 0.909 | 0.902 | 0.630 | 0.816 | 0.892 | 1772 |
| B1 | quasileak | `G5_rp_gauss` | 7 | `knn_k5` | 0 | 0.944 | 0.789 | 0.957 | 0.771 | 0.831 | 0.894 | 1772 |
| B1 | quasileak | `G6_bce_aug_ctrl` | 7 | `fixed_cosine` | 1 | 0.942 | 0.894 | 0.968 | 0.892 | 0.827 | 0.896 | 1772 |
| B1 | quasileak | `G6_bce_aug_ctrl` | 7 | `linear_pair` | 15 | 0.681 | 0.622 | 0.521 | 0.134 | 0.123 | 0.343 | 1772 |
| B1 | quasileak | `G6_bce_aug_ctrl` | 7 | `bilinear_pair` | 50 | 0.951 | 0.913 | 0.963 | 0.860 | 0.832 | 0.900 | 1772 |
| B1 | quasileak | `G6_bce_aug_ctrl` | 7 | `matched_mlp` | 257 | 0.951 | 0.912 | 0.884 | 0.606 | 0.828 | 0.900 | 1772 |
| B1 | quasileak | `G6_bce_aug_ctrl` | 7 | `knn_k5` | 0 | 0.940 | 0.784 | 0.958 | 0.766 | 0.820 | 0.887 | 1772 |
| B1 | quasileak | `G6_all` | 7 | `fixed_cosine` | 1 | 0.946 | 0.905 | 0.969 | 0.893 | 0.831 | 0.897 | 1772 |
| B1 | quasileak | `G6_all` | 7 | `linear_pair` | 15 | 0.682 | 0.628 | 0.508 | 0.134 | 0.123 | 0.343 | 1772 |
| B1 | quasileak | `G6_all` | 7 | `bilinear_pair` | 50 | 0.951 | 0.912 | 0.962 | 0.858 | 0.827 | 0.897 | 1772 |
| B1 | quasileak | `G6_all` | 7 | `matched_mlp` | 257 | 0.953 | 0.911 | 0.891 | 0.621 | 0.842 | 0.906 | 1772 |
| B1 | quasileak | `G6_all` | 7 | `knn_k5` | 0 | 0.939 | 0.781 | 0.958 | 0.770 | 0.829 | 0.893 | 1772 |
| B1 | quasileak | `G8a_ns_all` | 7 | `fixed_cosine` | 1 | 0.950 | 0.913 | 0.965 | 0.891 | 0.834 | 0.899 | 1772 |
| B1 | quasileak | `G8a_ns_all` | 7 | `linear_pair` | 15 | 0.681 | 0.627 | 0.511 | 0.138 | 0.123 | 0.341 | 1772 |
| B1 | quasileak | `G8a_ns_all` | 7 | `bilinear_pair` | 50 | 0.953 | 0.920 | 0.958 | 0.843 | 0.825 | 0.895 | 1772 |
| B1 | quasileak | `G8a_ns_all` | 7 | `matched_mlp` | 257 | 0.956 | 0.915 | 0.918 | 0.652 | 0.832 | 0.900 | 1772 |
| B1 | quasileak | `G8a_ns_all` | 7 | `knn_k5` | 0 | 0.947 | 0.793 | 0.957 | 0.785 | 0.832 | 0.895 | 1772 |
| B1 | quasileak | `C1_G1_plus_G6` | 7 | `fixed_cosine` | 1 | 0.961 | 0.918 | 0.976 | 0.923 | 0.865 | 0.917 | 1772 |
| B1 | quasileak | `C1_G1_plus_G6` | 7 | `linear_pair` | 15 | 0.681 | 0.625 | 0.520 | 0.136 | 0.123 | 0.343 | 1772 |
| B1 | quasileak | `C1_G1_plus_G6` | 7 | `bilinear_pair` | 50 | 0.963 | 0.923 | 0.965 | 0.870 | 0.863 | 0.918 | 1772 |
| B1 | quasileak | `C1_G1_plus_G6` | 7 | `matched_mlp` | 257 | 0.964 | 0.929 | 0.894 | 0.604 | 0.871 | 0.924 | 1772 |
| B1 | quasileak | `C1_G1_plus_G6` | 7 | `knn_k5` | 0 | 0.955 | 0.785 | 0.968 | 0.830 | 0.868 | 0.919 | 1772 |
| B1 | quasileak | `C2_G2_plus_G5` | 7 | `fixed_cosine` | 1 | 0.964 | 0.931 | 0.979 | 0.930 | 0.871 | 0.922 | 1772 |
| B1 | quasileak | `C2_G2_plus_G5` | 7 | `linear_pair` | 15 | 0.681 | 0.627 | 0.509 | 0.136 | 0.123 | 0.342 | 1772 |
| B1 | quasileak | `C2_G2_plus_G5` | 7 | `bilinear_pair` | 50 | 0.963 | 0.921 | 0.971 | 0.893 | 0.872 | 0.923 | 1772 |
| B1 | quasileak | `C2_G2_plus_G5` | 7 | `matched_mlp` | 257 | 0.961 | 0.926 | 0.900 | 0.658 | 0.867 | 0.919 | 1772 |
| B1 | quasileak | `C2_G2_plus_G5` | 7 | `knn_k5` | 0 | 0.962 | 0.791 | 0.968 | 0.835 | 0.871 | 0.920 | 1772 |
| B1 | quasileak | `C3_G3_plus_G6inv` | 7 | `fixed_cosine` | 1 | 0.943 | 0.896 | 0.962 | 0.875 | 0.805 | 0.881 | 1772 |
| B1 | quasileak | `C3_G3_plus_G6inv` | 7 | `linear_pair` | 15 | 0.681 | 0.625 | 0.519 | 0.140 | 0.123 | 0.344 | 1772 |
| B1 | quasileak | `C3_G3_plus_G6inv` | 7 | `bilinear_pair` | 50 | 0.945 | 0.902 | 0.952 | 0.830 | 0.802 | 0.879 | 1772 |
| B1 | quasileak | `C3_G3_plus_G6inv` | 7 | `matched_mlp` | 257 | 0.947 | 0.904 | 0.875 | 0.556 | 0.816 | 0.890 | 1772 |
| B1 | quasileak | `C3_G3_plus_G6inv` | 7 | `knn_k5` | 0 | 0.940 | 0.783 | 0.955 | 0.747 | 0.805 | 0.881 | 1772 |
| B1 | quasileak | `C4_G8a_plus_G1` | 7 | `fixed_cosine` | 1 | 0.970 | 0.934 | 0.984 | 0.949 | 0.897 | 0.939 | 1772 |
| B1 | quasileak | `C4_G8a_plus_G1` | 7 | `linear_pair` | 15 | 0.681 | 0.627 | 0.520 | 0.142 | 0.123 | 0.341 | 1772 |
| B1 | quasileak | `C4_G8a_plus_G1` | 7 | `bilinear_pair` | 50 | 0.972 | 0.938 | 0.976 | 0.904 | 0.891 | 0.935 | 1772 |
| B1 | quasileak | `C4_G8a_plus_G1` | 7 | `matched_mlp` | 257 | 0.969 | 0.939 | 0.872 | 0.576 | 0.891 | 0.936 | 1772 |
| B1 | quasileak | `C4_G8a_plus_G1` | 7 | `knn_k5` | 0 | 0.963 | 0.794 | 0.971 | 0.862 | 0.891 | 0.932 | 1772 |
| B1 | privasis | `ORIG_PCA_r8` | 8 | `fixed_cosine` | 1 | 0.753 | 0.684 | 0.501 | 0.168 | 0.285 | 0.501 | 636 |
| B1 | privasis | `ORIG_PCA_r8` | 8 | `linear_pair` | 17 | 0.748 | 0.660 | 0.495 | 0.145 | 0.311 | 0.530 | 636 |
| B1 | privasis | `ORIG_PCA_r8` | 8 | `bilinear_pair` | 65 | 0.882 | 0.776 | 0.691 | 0.307 | 0.480 | 0.682 | 636 |
| B1 | privasis | `ORIG_PCA_r8` | 8 | `matched_mlp` | 289 | 0.891 | 0.795 | 0.688 | 0.245 | 0.588 | 0.765 | 636 |
| B1 | privasis | `ORIG_PCA_r8` | 8 | `knn_k5` | 0 | 0.803 | 0.668 | 0.786 | 0.310 | 0.478 | 0.675 | 636 |
| B1 | privasis | `G0_F3_W` | 8 | `fixed_cosine` | 1 | 0.708 | 0.618 | 0.534 | 0.174 | 0.270 | 0.497 | 636 |
| B1 | privasis | `G0_F3_W` | 8 | `linear_pair` | 17 | 0.757 | 0.704 | 0.525 | 0.153 | 0.291 | 0.513 | 636 |
| B1 | privasis | `G0_F3_W` | 8 | `bilinear_pair` | 65 | 0.770 | 0.698 | 0.519 | 0.171 | 0.281 | 0.510 | 636 |
| B1 | privasis | `G0_F3_W` | 8 | `matched_mlp` | 289 | 0.756 | 0.654 | 0.516 | 0.155 | 0.259 | 0.488 | 636 |
| B1 | privasis | `G0_F3_W` | 8 | `knn_k5` | 0 | 0.662 | 0.575 | 0.630 | 0.198 | 0.316 | 0.532 | 636 |
| B1 | privasis | `G0_F3_A` | 8 | `fixed_cosine` | 1 | 0.724 | 0.655 | 0.639 | 0.273 | 0.404 | 0.617 | 636 |
| B1 | privasis | `G0_F3_A` | 8 | `linear_pair` | 17 | 0.779 | 0.704 | 0.498 | 0.147 | 0.305 | 0.518 | 636 |
| B1 | privasis | `G0_F3_A` | 8 | `bilinear_pair` | 65 | 0.763 | 0.645 | 0.636 | 0.260 | 0.414 | 0.617 | 636 |
| B1 | privasis | `G0_F3_A` | 8 | `matched_mlp` | 289 | 0.731 | 0.645 | 0.569 | 0.193 | 0.387 | 0.602 | 636 |
| B1 | privasis | `G0_F3_A` | 8 | `knn_k5` | 0 | 0.680 | 0.591 | 0.682 | 0.237 | 0.336 | 0.572 | 636 |
| B1 | privasis | `G1_dist_margin` | 8 | `fixed_cosine` | 1 | 0.739 | 0.649 | 0.647 | 0.274 | 0.426 | 0.632 | 636 |
| B1 | privasis | `G1_dist_margin` | 8 | `linear_pair` | 17 | 0.782 | 0.711 | 0.491 | 0.144 | 0.253 | 0.492 | 636 |
| B1 | privasis | `G1_dist_margin` | 8 | `bilinear_pair` | 65 | 0.750 | 0.649 | 0.646 | 0.262 | 0.423 | 0.627 | 636 |
| B1 | privasis | `G1_dist_margin` | 8 | `matched_mlp` | 289 | 0.726 | 0.646 | 0.581 | 0.200 | 0.398 | 0.612 | 636 |
| B1 | privasis | `G1_dist_margin` | 8 | `knn_k5` | 0 | 0.685 | 0.586 | 0.694 | 0.243 | 0.360 | 0.593 | 636 |
| B1 | privasis | `G1_infonce` | 8 | `fixed_cosine` | 1 | 0.741 | 0.648 | 0.644 | 0.274 | 0.412 | 0.621 | 636 |
| B1 | privasis | `G1_infonce` | 8 | `linear_pair` | 17 | 0.783 | 0.711 | 0.487 | 0.142 | 0.231 | 0.481 | 636 |
| B1 | privasis | `G1_infonce` | 8 | `bilinear_pair` | 65 | 0.754 | 0.642 | 0.644 | 0.264 | 0.409 | 0.623 | 636 |
| B1 | privasis | `G1_infonce` | 8 | `matched_mlp` | 289 | 0.730 | 0.654 | 0.582 | 0.199 | 0.395 | 0.609 | 636 |
| B1 | privasis | `G1_infonce` | 8 | `knn_k5` | 0 | 0.702 | 0.596 | 0.694 | 0.244 | 0.358 | 0.588 | 636 |
| B1 | privasis | `G2_segment` | 8 | `fixed_cosine` | 1 | 0.734 | 0.653 | 0.643 | 0.269 | 0.415 | 0.624 | 636 |
| B1 | privasis | `G2_segment` | 8 | `linear_pair` | 17 | 0.778 | 0.711 | 0.516 | 0.159 | 0.294 | 0.512 | 636 |
| B1 | privasis | `G2_segment` | 8 | `bilinear_pair` | 65 | 0.761 | 0.707 | 0.627 | 0.260 | 0.388 | 0.599 | 636 |
| B1 | privasis | `G2_segment` | 8 | `matched_mlp` | 289 | 0.751 | 0.672 | 0.571 | 0.191 | 0.406 | 0.613 | 636 |
| B1 | privasis | `G2_segment` | 8 | `knn_k5` | 0 | 0.662 | 0.564 | 0.678 | 0.240 | 0.358 | 0.585 | 636 |
| B1 | privasis | `G2_midpoint` | 8 | `fixed_cosine` | 1 | 0.723 | 0.658 | 0.639 | 0.264 | 0.399 | 0.614 | 636 |
| B1 | privasis | `G2_midpoint` | 8 | `linear_pair` | 17 | 0.776 | 0.710 | 0.519 | 0.163 | 0.321 | 0.525 | 636 |
| B1 | privasis | `G2_midpoint` | 8 | `bilinear_pair` | 65 | 0.758 | 0.697 | 0.625 | 0.260 | 0.393 | 0.600 | 636 |
| B1 | privasis | `G2_midpoint` | 8 | `matched_mlp` | 289 | 0.749 | 0.655 | 0.572 | 0.188 | 0.418 | 0.621 | 636 |
| B1 | privasis | `G2_midpoint` | 8 | `knn_k5` | 0 | 0.661 | 0.569 | 0.672 | 0.236 | 0.357 | 0.582 | 636 |
| B1 | privasis | `G3_diag_gauss_W` | 8 | `fixed_cosine` | 1 | 0.736 | 0.628 | 0.536 | 0.173 | 0.310 | 0.525 | 636 |
| B1 | privasis | `G3_diag_gauss_W` | 8 | `linear_pair` | 17 | 0.755 | 0.678 | 0.500 | 0.146 | 0.300 | 0.529 | 636 |
| B1 | privasis | `G3_diag_gauss_W` | 8 | `bilinear_pair` | 65 | 0.773 | 0.710 | 0.509 | 0.155 | 0.263 | 0.492 | 636 |
| B1 | privasis | `G3_diag_gauss_W` | 8 | `matched_mlp` | 289 | 0.754 | 0.666 | 0.446 | 0.137 | 0.215 | 0.465 | 636 |
| B1 | privasis | `G3_diag_gauss_W` | 8 | `knn_k5` | 0 | 0.667 | 0.561 | 0.580 | 0.183 | 0.319 | 0.521 | 636 |
| B1 | privasis | `G3_diag_gauss_A` | 8 | `fixed_cosine` | 1 | 0.765 | 0.683 | 0.632 | 0.256 | 0.381 | 0.598 | 636 |
| B1 | privasis | `G3_diag_gauss_A` | 8 | `linear_pair` | 17 | 0.731 | 0.606 | 0.544 | 0.165 | 0.373 | 0.545 | 636 |
| B1 | privasis | `G3_diag_gauss_A` | 8 | `bilinear_pair` | 65 | 0.767 | 0.702 | 0.629 | 0.238 | 0.393 | 0.600 | 636 |
| B1 | privasis | `G3_diag_gauss_A` | 8 | `matched_mlp` | 289 | 0.730 | 0.657 | 0.518 | 0.160 | 0.343 | 0.569 | 636 |
| B1 | privasis | `G3_diag_gauss_A` | 8 | `knn_k5` | 0 | 0.690 | 0.588 | 0.663 | 0.226 | 0.340 | 0.566 | 636 |
| B1 | privasis | `G4_rel_disp` | 8 | `fixed_cosine` | 1 | 0.720 | 0.655 | 0.641 | 0.268 | 0.406 | 0.619 | 636 |
| B1 | privasis | `G4_rel_disp` | 8 | `linear_pair` | 17 | 0.780 | 0.704 | 0.496 | 0.146 | 0.313 | 0.520 | 636 |
| B1 | privasis | `G4_rel_disp` | 8 | `bilinear_pair` | 65 | 0.760 | 0.638 | 0.638 | 0.262 | 0.425 | 0.623 | 636 |
| B1 | privasis | `G4_rel_disp` | 8 | `matched_mlp` | 289 | 0.738 | 0.670 | 0.570 | 0.191 | 0.403 | 0.607 | 636 |
| B1 | privasis | `G4_rel_disp` | 8 | `knn_k5` | 0 | 0.687 | 0.592 | 0.685 | 0.236 | 0.335 | 0.571 | 636 |
| B1 | privasis | `G5_vc` | 8 | `fixed_cosine` | 1 | 0.712 | 0.631 | 0.533 | 0.170 | 0.280 | 0.504 | 636 |
| B1 | privasis | `G5_vc` | 8 | `linear_pair` | 17 | 0.756 | 0.704 | 0.526 | 0.154 | 0.311 | 0.526 | 636 |
| B1 | privasis | `G5_vc` | 8 | `bilinear_pair` | 65 | 0.773 | 0.694 | 0.515 | 0.165 | 0.272 | 0.506 | 636 |
| B1 | privasis | `G5_vc` | 8 | `matched_mlp` | 289 | 0.762 | 0.663 | 0.515 | 0.156 | 0.253 | 0.491 | 636 |
| B1 | privasis | `G5_vc` | 8 | `knn_k5` | 0 | 0.642 | 0.545 | 0.625 | 0.194 | 0.302 | 0.521 | 636 |
| B1 | privasis | `G5_moment` | 8 | `fixed_cosine` | 1 | 0.708 | 0.622 | 0.531 | 0.168 | 0.281 | 0.506 | 636 |
| B1 | privasis | `G5_moment` | 8 | `linear_pair` | 17 | 0.757 | 0.704 | 0.511 | 0.149 | 0.291 | 0.515 | 636 |
| B1 | privasis | `G5_moment` | 8 | `bilinear_pair` | 65 | 0.775 | 0.712 | 0.517 | 0.159 | 0.289 | 0.516 | 636 |
| B1 | privasis | `G5_moment` | 8 | `matched_mlp` | 289 | 0.760 | 0.657 | 0.522 | 0.154 | 0.241 | 0.487 | 636 |
| B1 | privasis | `G5_moment` | 8 | `knn_k5` | 0 | 0.642 | 0.553 | 0.619 | 0.195 | 0.305 | 0.523 | 636 |
| B1 | privasis | `G5_rp_gauss` | 8 | `fixed_cosine` | 1 | 0.713 | 0.654 | 0.539 | 0.168 | 0.280 | 0.503 | 636 |
| B1 | privasis | `G5_rp_gauss` | 8 | `linear_pair` | 17 | 0.756 | 0.679 | 0.520 | 0.151 | 0.311 | 0.527 | 636 |
| B1 | privasis | `G5_rp_gauss` | 8 | `bilinear_pair` | 65 | 0.772 | 0.714 | 0.517 | 0.165 | 0.285 | 0.512 | 636 |
| B1 | privasis | `G5_rp_gauss` | 8 | `matched_mlp` | 289 | 0.763 | 0.683 | 0.496 | 0.150 | 0.225 | 0.472 | 636 |
| B1 | privasis | `G5_rp_gauss` | 8 | `knn_k5` | 0 | 0.657 | 0.550 | 0.625 | 0.197 | 0.310 | 0.532 | 636 |
| B1 | privasis | `G6_bce_aug_ctrl` | 8 | `fixed_cosine` | 1 | 0.732 | 0.643 | 0.513 | 0.152 | 0.274 | 0.496 | 636 |
| B1 | privasis | `G6_bce_aug_ctrl` | 8 | `linear_pair` | 17 | 0.764 | 0.707 | 0.558 | 0.168 | 0.349 | 0.551 | 636 |
| B1 | privasis | `G6_bce_aug_ctrl` | 8 | `bilinear_pair` | 65 | 0.775 | 0.713 | 0.507 | 0.151 | 0.270 | 0.496 | 636 |
| B1 | privasis | `G6_bce_aug_ctrl` | 8 | `matched_mlp` | 289 | 0.773 | 0.685 | 0.551 | 0.171 | 0.278 | 0.511 | 636 |
| B1 | privasis | `G6_bce_aug_ctrl` | 8 | `knn_k5` | 0 | 0.657 | 0.537 | 0.608 | 0.189 | 0.270 | 0.507 | 636 |
| B1 | privasis | `G6_all` | 8 | `fixed_cosine` | 1 | 0.725 | 0.655 | 0.518 | 0.159 | 0.275 | 0.501 | 636 |
| B1 | privasis | `G6_all` | 8 | `linear_pair` | 17 | 0.772 | 0.710 | 0.576 | 0.180 | 0.357 | 0.557 | 636 |
| B1 | privasis | `G6_all` | 8 | `bilinear_pair` | 65 | 0.769 | 0.704 | 0.517 | 0.160 | 0.280 | 0.506 | 636 |
| B1 | privasis | `G6_all` | 8 | `matched_mlp` | 289 | 0.764 | 0.674 | 0.509 | 0.158 | 0.259 | 0.496 | 636 |
| B1 | privasis | `G6_all` | 8 | `knn_k5` | 0 | 0.699 | 0.560 | 0.613 | 0.193 | 0.318 | 0.529 | 636 |
| B1 | privasis | `G8a_ns_all` | 8 | `fixed_cosine` | 1 | 0.841 | 0.715 | 0.600 | 0.214 | 0.351 | 0.561 | 636 |
| B1 | privasis | `G8a_ns_all` | 8 | `linear_pair` | 17 | 0.763 | 0.698 | 0.566 | 0.182 | 0.329 | 0.538 | 636 |
| B1 | privasis | `G8a_ns_all` | 8 | `bilinear_pair` | 65 | 0.828 | 0.718 | 0.612 | 0.246 | 0.354 | 0.562 | 636 |
| B1 | privasis | `G8a_ns_all` | 8 | `matched_mlp` | 289 | 0.828 | 0.741 | 0.631 | 0.252 | 0.384 | 0.582 | 636 |
| B1 | privasis | `G8a_ns_all` | 8 | `knn_k5` | 0 | 0.702 | 0.605 | 0.658 | 0.229 | 0.349 | 0.554 | 636 |
| B1 | privasis | `C1_G1_plus_G6` | 8 | `fixed_cosine` | 1 | 0.723 | 0.643 | 0.645 | 0.281 | 0.410 | 0.622 | 636 |
| B1 | privasis | `C1_G1_plus_G6` | 8 | `linear_pair` | 17 | 0.780 | 0.712 | 0.486 | 0.143 | 0.247 | 0.489 | 636 |
| B1 | privasis | `C1_G1_plus_G6` | 8 | `bilinear_pair` | 65 | 0.760 | 0.653 | 0.642 | 0.261 | 0.409 | 0.620 | 636 |
| B1 | privasis | `C1_G1_plus_G6` | 8 | `matched_mlp` | 289 | 0.719 | 0.627 | 0.589 | 0.195 | 0.434 | 0.637 | 636 |
| B1 | privasis | `C1_G1_plus_G6` | 8 | `knn_k5` | 0 | 0.692 | 0.607 | 0.686 | 0.242 | 0.351 | 0.582 | 636 |
| B1 | privasis | `C2_G2_plus_G5` | 8 | `fixed_cosine` | 1 | 0.734 | 0.650 | 0.643 | 0.270 | 0.412 | 0.621 | 636 |
| B1 | privasis | `C2_G2_plus_G5` | 8 | `linear_pair` | 17 | 0.775 | 0.702 | 0.510 | 0.154 | 0.288 | 0.512 | 636 |
| B1 | privasis | `C2_G2_plus_G5` | 8 | `bilinear_pair` | 65 | 0.750 | 0.676 | 0.638 | 0.263 | 0.425 | 0.628 | 636 |
| B1 | privasis | `C2_G2_plus_G5` | 8 | `matched_mlp` | 289 | 0.748 | 0.664 | 0.588 | 0.201 | 0.428 | 0.622 | 636 |
| B1 | privasis | `C2_G2_plus_G5` | 8 | `knn_k5` | 0 | 0.677 | 0.571 | 0.675 | 0.238 | 0.360 | 0.584 | 636 |
| B1 | privasis | `C3_G3_plus_G6inv` | 8 | `fixed_cosine` | 1 | 0.721 | 0.639 | 0.553 | 0.185 | 0.288 | 0.519 | 636 |
| B1 | privasis | `C3_G3_plus_G6inv` | 8 | `linear_pair` | 17 | 0.755 | 0.680 | 0.482 | 0.139 | 0.261 | 0.505 | 636 |
| B1 | privasis | `C3_G3_plus_G6inv` | 8 | `bilinear_pair` | 65 | 0.758 | 0.688 | 0.553 | 0.174 | 0.269 | 0.510 | 636 |
| B1 | privasis | `C3_G3_plus_G6inv` | 8 | `matched_mlp` | 289 | 0.751 | 0.696 | 0.474 | 0.145 | 0.253 | 0.501 | 636 |
| B1 | privasis | `C3_G3_plus_G6inv` | 8 | `knn_k5` | 0 | 0.698 | 0.585 | 0.573 | 0.176 | 0.289 | 0.507 | 636 |
| B1 | privasis | `C4_G8a_plus_G1` | 8 | `fixed_cosine` | 1 | 0.819 | 0.742 | 0.769 | 0.391 | 0.531 | 0.704 | 636 |
| B1 | privasis | `C4_G8a_plus_G1` | 8 | `linear_pair` | 17 | 0.758 | 0.674 | 0.489 | 0.140 | 0.248 | 0.479 | 636 |
| B1 | privasis | `C4_G8a_plus_G1` | 8 | `bilinear_pair` | 65 | 0.818 | 0.718 | 0.786 | 0.504 | 0.602 | 0.736 | 636 |
| B1 | privasis | `C4_G8a_plus_G1` | 8 | `matched_mlp` | 289 | 0.829 | 0.734 | 0.656 | 0.288 | 0.577 | 0.721 | 636 |
| B1 | privasis | `C4_G8a_plus_G1` | 8 | `knn_k5` | 0 | 0.767 | 0.672 | 0.779 | 0.340 | 0.491 | 0.673 | 636 |
| B2 | quasileak | `ORIG_PCA_r8` | 7 | `fixed_cosine` | 1 | 0.680 | 0.626 | 0.511 | 0.124 | 0.114 | 0.339 | 1772 |
| B2 | quasileak | `ORIG_PCA_r8` | 7 | `linear_pair` | 15 | 0.682 | 0.628 | 0.501 | 0.123 | 0.123 | 0.341 | 1772 |
| B2 | quasileak | `ORIG_PCA_r8` | 7 | `bilinear_pair` | 50 | 0.898 | 0.808 | 0.902 | 0.604 | 0.641 | 0.785 | 1772 |
| B2 | quasileak | `ORIG_PCA_r8` | 7 | `matched_mlp` | 257 | 0.902 | 0.829 | 0.816 | 0.371 | 0.673 | 0.805 | 1772 |
| B2 | quasileak | `ORIG_PCA_r8` | 7 | `knn_k5` | 0 | 0.875 | 0.745 | 0.906 | 0.530 | 0.606 | 0.758 | 1772 |
| B2 | quasileak | `G0_F3_W` | 7 | `fixed_cosine` | 1 | 0.966 | 0.928 | 0.979 | 0.923 | 0.869 | 0.922 | 1772 |
| B2 | quasileak | `G0_F3_W` | 7 | `linear_pair` | 15 | 0.682 | 0.630 | 0.511 | 0.129 | 0.123 | 0.340 | 1772 |
| B2 | quasileak | `G0_F3_W` | 7 | `bilinear_pair` | 50 | 0.966 | 0.918 | 0.967 | 0.865 | 0.859 | 0.915 | 1772 |
| B2 | quasileak | `G0_F3_W` | 7 | `matched_mlp` | 257 | 0.967 | 0.925 | 0.863 | 0.522 | 0.866 | 0.920 | 1772 |
| B2 | quasileak | `G0_F3_W` | 7 | `knn_k5` | 0 | 0.962 | 0.803 | 0.969 | 0.833 | 0.870 | 0.919 | 1772 |
| B2 | quasileak | `G0_F3_A` | 7 | `fixed_cosine` | 1 | 0.975 | 0.945 | 0.986 | 0.946 | 0.901 | 0.941 | 1772 |
| B2 | quasileak | `G0_F3_A` | 7 | `linear_pair` | 15 | 0.687 | 0.625 | 0.503 | 0.174 | 0.128 | 0.342 | 1772 |
| B2 | quasileak | `G0_F3_A` | 7 | `bilinear_pair` | 50 | 0.976 | 0.947 | 0.975 | 0.905 | 0.900 | 0.940 | 1772 |
| B2 | quasileak | `G0_F3_A` | 7 | `matched_mlp` | 257 | 0.975 | 0.945 | 0.893 | 0.598 | 0.898 | 0.939 | 1772 |
| B2 | quasileak | `G0_F3_A` | 7 | `knn_k5` | 0 | 0.973 | 0.803 | 0.975 | 0.872 | 0.903 | 0.941 | 1772 |
| B2 | quasileak | `G1_dist_margin` | 7 | `fixed_cosine` | 1 | 0.980 | 0.948 | 0.988 | 0.960 | 0.911 | 0.947 | 1772 |
| B2 | quasileak | `G1_dist_margin` | 7 | `linear_pair` | 15 | 0.686 | 0.621 | 0.498 | 0.187 | 0.128 | 0.342 | 1772 |
| B2 | quasileak | `G1_dist_margin` | 7 | `bilinear_pair` | 50 | 0.975 | 0.943 | 0.974 | 0.907 | 0.896 | 0.939 | 1772 |
| B2 | quasileak | `G1_dist_margin` | 7 | `matched_mlp` | 257 | 0.978 | 0.948 | 0.930 | 0.746 | 0.910 | 0.946 | 1772 |
| B2 | quasileak | `G1_dist_margin` | 7 | `knn_k5` | 0 | 0.976 | 0.802 | 0.975 | 0.883 | 0.915 | 0.947 | 1772 |
| B2 | quasileak | `G1_infonce` | 7 | `fixed_cosine` | 1 | 0.978 | 0.949 | 0.987 | 0.952 | 0.902 | 0.943 | 1772 |
| B2 | quasileak | `G1_infonce` | 7 | `linear_pair` | 15 | 0.685 | 0.624 | 0.490 | 0.170 | 0.128 | 0.341 | 1772 |
| B2 | quasileak | `G1_infonce` | 7 | `bilinear_pair` | 50 | 0.977 | 0.944 | 0.975 | 0.904 | 0.902 | 0.941 | 1772 |
| B2 | quasileak | `G1_infonce` | 7 | `matched_mlp` | 257 | 0.976 | 0.946 | 0.905 | 0.603 | 0.894 | 0.938 | 1772 |
| B2 | quasileak | `G1_infonce` | 7 | `knn_k5` | 0 | 0.973 | 0.802 | 0.974 | 0.869 | 0.903 | 0.941 | 1772 |
| B2 | quasileak | `G2_segment` | 7 | `fixed_cosine` | 1 | 0.975 | 0.936 | 0.985 | 0.944 | 0.905 | 0.944 | 1772 |
| B2 | quasileak | `G2_segment` | 7 | `linear_pair` | 15 | 0.679 | 0.624 | 0.520 | 0.153 | 0.128 | 0.348 | 1772 |
| B2 | quasileak | `G2_segment` | 7 | `bilinear_pair` | 50 | 0.972 | 0.928 | 0.972 | 0.886 | 0.893 | 0.936 | 1772 |
| B2 | quasileak | `G2_segment` | 7 | `matched_mlp` | 257 | 0.973 | 0.935 | 0.928 | 0.702 | 0.901 | 0.941 | 1772 |
| B2 | quasileak | `G2_segment` | 7 | `knn_k5` | 0 | 0.971 | 0.800 | 0.976 | 0.871 | 0.904 | 0.941 | 1772 |
| B2 | quasileak | `G2_midpoint` | 7 | `fixed_cosine` | 1 | 0.976 | 0.925 | 0.985 | 0.945 | 0.900 | 0.941 | 1772 |
| B2 | quasileak | `G2_midpoint` | 7 | `linear_pair` | 15 | 0.678 | 0.617 | 0.515 | 0.162 | 0.128 | 0.348 | 1772 |
| B2 | quasileak | `G2_midpoint` | 7 | `bilinear_pair` | 50 | 0.975 | 0.944 | 0.975 | 0.902 | 0.901 | 0.942 | 1772 |
| B2 | quasileak | `G2_midpoint` | 7 | `matched_mlp` | 257 | 0.975 | 0.939 | 0.939 | 0.744 | 0.903 | 0.944 | 1772 |
| B2 | quasileak | `G2_midpoint` | 7 | `knn_k5` | 0 | 0.971 | 0.799 | 0.975 | 0.871 | 0.904 | 0.941 | 1772 |
| B2 | quasileak | `G3_diag_gauss_W` | 7 | `fixed_cosine` | 1 | 0.963 | 0.930 | 0.976 | 0.912 | 0.863 | 0.918 | 1772 |
| B2 | quasileak | `G3_diag_gauss_W` | 7 | `linear_pair` | 15 | 0.683 | 0.622 | 0.506 | 0.138 | 0.128 | 0.345 | 1772 |
| B2 | quasileak | `G3_diag_gauss_W` | 7 | `bilinear_pair` | 50 | 0.965 | 0.924 | 0.962 | 0.847 | 0.859 | 0.915 | 1772 |
| B2 | quasileak | `G3_diag_gauss_W` | 7 | `matched_mlp` | 257 | 0.967 | 0.927 | 0.890 | 0.582 | 0.854 | 0.913 | 1772 |
| B2 | quasileak | `G3_diag_gauss_W` | 7 | `knn_k5` | 0 | 0.961 | 0.798 | 0.970 | 0.824 | 0.867 | 0.917 | 1772 |
| B2 | quasileak | `G3_diag_gauss_A` | 7 | `fixed_cosine` | 1 | 0.971 | 0.945 | 0.981 | 0.936 | 0.896 | 0.936 | 1772 |
| B2 | quasileak | `G3_diag_gauss_A` | 7 | `linear_pair` | 15 | 0.683 | 0.632 | 0.505 | 0.138 | 0.128 | 0.343 | 1772 |
| B2 | quasileak | `G3_diag_gauss_A` | 7 | `bilinear_pair` | 50 | 0.971 | 0.934 | 0.966 | 0.868 | 0.886 | 0.931 | 1772 |
| B2 | quasileak | `G3_diag_gauss_A` | 7 | `matched_mlp` | 257 | 0.970 | 0.941 | 0.917 | 0.637 | 0.889 | 0.934 | 1772 |
| B2 | quasileak | `G3_diag_gauss_A` | 7 | `knn_k5` | 0 | 0.971 | 0.800 | 0.974 | 0.861 | 0.900 | 0.938 | 1772 |
| B2 | quasileak | `G4_rel_disp` | 7 | `fixed_cosine` | 1 | 0.980 | 0.949 | 0.989 | 0.957 | 0.911 | 0.948 | 1772 |
| B2 | quasileak | `G4_rel_disp` | 7 | `linear_pair` | 15 | 0.686 | 0.625 | 0.506 | 0.180 | 0.128 | 0.342 | 1772 |
| B2 | quasileak | `G4_rel_disp` | 7 | `bilinear_pair` | 50 | 0.978 | 0.946 | 0.980 | 0.922 | 0.906 | 0.944 | 1772 |
| B2 | quasileak | `G4_rel_disp` | 7 | `matched_mlp` | 257 | 0.980 | 0.952 | 0.914 | 0.696 | 0.911 | 0.947 | 1772 |
| B2 | quasileak | `G4_rel_disp` | 7 | `knn_k5` | 0 | 0.977 | 0.805 | 0.978 | 0.886 | 0.913 | 0.946 | 1772 |
| B2 | quasileak | `G5_vc` | 7 | `fixed_cosine` | 1 | 0.975 | 0.939 | 0.984 | 0.937 | 0.869 | 0.923 | 1772 |
| B2 | quasileak | `G5_vc` | 7 | `linear_pair` | 15 | 0.686 | 0.626 | 0.532 | 0.135 | 0.128 | 0.341 | 1772 |
| B2 | quasileak | `G5_vc` | 7 | `bilinear_pair` | 50 | 0.974 | 0.931 | 0.982 | 0.926 | 0.887 | 0.934 | 1772 |
| B2 | quasileak | `G5_vc` | 7 | `matched_mlp` | 257 | 0.974 | 0.938 | 0.928 | 0.717 | 0.883 | 0.931 | 1772 |
| B2 | quasileak | `G5_vc` | 7 | `knn_k5` | 0 | 0.973 | 0.814 | 0.975 | 0.851 | 0.877 | 0.924 | 1772 |
| B2 | quasileak | `G5_moment` | 7 | `fixed_cosine` | 1 | 0.980 | 0.951 | 0.989 | 0.957 | 0.905 | 0.943 | 1772 |
| B2 | quasileak | `G5_moment` | 7 | `linear_pair` | 15 | 0.685 | 0.626 | 0.520 | 0.144 | 0.128 | 0.341 | 1772 |
| B2 | quasileak | `G5_moment` | 7 | `bilinear_pair` | 50 | 0.979 | 0.938 | 0.987 | 0.946 | 0.910 | 0.946 | 1772 |
| B2 | quasileak | `G5_moment` | 7 | `matched_mlp` | 257 | 0.981 | 0.952 | 0.951 | 0.779 | 0.905 | 0.945 | 1772 |
| B2 | quasileak | `G5_moment` | 7 | `knn_k5` | 0 | 0.977 | 0.807 | 0.978 | 0.873 | 0.901 | 0.940 | 1772 |
| B2 | quasileak | `G5_rp_gauss` | 7 | `fixed_cosine` | 1 | 0.969 | 0.926 | 0.980 | 0.927 | 0.877 | 0.928 | 1772 |
| B2 | quasileak | `G5_rp_gauss` | 7 | `linear_pair` | 15 | 0.683 | 0.628 | 0.522 | 0.136 | 0.128 | 0.341 | 1772 |
| B2 | quasileak | `G5_rp_gauss` | 7 | `bilinear_pair` | 50 | 0.966 | 0.918 | 0.970 | 0.888 | 0.868 | 0.922 | 1772 |
| B2 | quasileak | `G5_rp_gauss` | 7 | `matched_mlp` | 257 | 0.968 | 0.922 | 0.864 | 0.607 | 0.861 | 0.915 | 1772 |
| B2 | quasileak | `G5_rp_gauss` | 7 | `knn_k5` | 0 | 0.966 | 0.804 | 0.970 | 0.843 | 0.874 | 0.921 | 1772 |
| B2 | quasileak | `G6_bce_aug_ctrl` | 7 | `fixed_cosine` | 1 | 0.967 | 0.929 | 0.981 | 0.933 | 0.871 | 0.925 | 1772 |
| B2 | quasileak | `G6_bce_aug_ctrl` | 7 | `linear_pair` | 15 | 0.682 | 0.627 | 0.512 | 0.129 | 0.123 | 0.341 | 1772 |
| B2 | quasileak | `G6_bce_aug_ctrl` | 7 | `bilinear_pair` | 50 | 0.970 | 0.931 | 0.974 | 0.893 | 0.878 | 0.928 | 1772 |
| B2 | quasileak | `G6_bce_aug_ctrl` | 7 | `matched_mlp` | 257 | 0.971 | 0.929 | 0.904 | 0.650 | 0.886 | 0.931 | 1772 |
| B2 | quasileak | `G6_bce_aug_ctrl` | 7 | `knn_k5` | 0 | 0.966 | 0.807 | 0.974 | 0.845 | 0.874 | 0.925 | 1772 |
| B2 | quasileak | `G6_all` | 7 | `fixed_cosine` | 1 | 0.967 | 0.933 | 0.981 | 0.932 | 0.872 | 0.926 | 1772 |
| B2 | quasileak | `G6_all` | 7 | `linear_pair` | 15 | 0.682 | 0.628 | 0.512 | 0.130 | 0.123 | 0.340 | 1772 |
| B2 | quasileak | `G6_all` | 7 | `bilinear_pair` | 50 | 0.970 | 0.935 | 0.974 | 0.895 | 0.880 | 0.929 | 1772 |
| B2 | quasileak | `G6_all` | 7 | `matched_mlp` | 257 | 0.969 | 0.932 | 0.907 | 0.661 | 0.884 | 0.930 | 1772 |
| B2 | quasileak | `G6_all` | 7 | `knn_k5` | 0 | 0.966 | 0.801 | 0.974 | 0.841 | 0.872 | 0.925 | 1772 |
| B2 | quasileak | `G8a_ns_all` | 7 | `fixed_cosine` | 1 | 0.971 | 0.935 | 0.982 | 0.940 | 0.878 | 0.927 | 1772 |
| B2 | quasileak | `G8a_ns_all` | 7 | `linear_pair` | 15 | 0.683 | 0.628 | 0.534 | 0.132 | 0.128 | 0.341 | 1772 |
| B2 | quasileak | `G8a_ns_all` | 7 | `bilinear_pair` | 50 | 0.969 | 0.932 | 0.974 | 0.899 | 0.887 | 0.933 | 1772 |
| B2 | quasileak | `G8a_ns_all` | 7 | `matched_mlp` | 257 | 0.971 | 0.920 | 0.900 | 0.646 | 0.875 | 0.926 | 1772 |
| B2 | quasileak | `G8a_ns_all` | 7 | `knn_k5` | 0 | 0.965 | 0.797 | 0.973 | 0.846 | 0.880 | 0.927 | 1772 |
| B2 | quasileak | `C1_G1_plus_G6` | 7 | `fixed_cosine` | 1 | 0.977 | 0.947 | 0.986 | 0.949 | 0.904 | 0.944 | 1772 |
| B2 | quasileak | `C1_G1_plus_G6` | 7 | `linear_pair` | 15 | 0.687 | 0.628 | 0.509 | 0.170 | 0.128 | 0.342 | 1772 |
| B2 | quasileak | `C1_G1_plus_G6` | 7 | `bilinear_pair` | 50 | 0.974 | 0.930 | 0.974 | 0.898 | 0.891 | 0.935 | 1772 |
| B2 | quasileak | `C1_G1_plus_G6` | 7 | `matched_mlp` | 257 | 0.977 | 0.945 | 0.900 | 0.644 | 0.898 | 0.940 | 1772 |
| B2 | quasileak | `C1_G1_plus_G6` | 7 | `knn_k5` | 0 | 0.974 | 0.803 | 0.975 | 0.875 | 0.907 | 0.942 | 1772 |
| B2 | quasileak | `C2_G2_plus_G5` | 7 | `fixed_cosine` | 1 | 0.978 | 0.949 | 0.987 | 0.950 | 0.910 | 0.947 | 1772 |
| B2 | quasileak | `C2_G2_plus_G5` | 7 | `linear_pair` | 15 | 0.685 | 0.625 | 0.506 | 0.177 | 0.128 | 0.345 | 1772 |
| B2 | quasileak | `C2_G2_plus_G5` | 7 | `bilinear_pair` | 50 | 0.981 | 0.944 | 0.983 | 0.930 | 0.919 | 0.952 | 1772 |
| B2 | quasileak | `C2_G2_plus_G5` | 7 | `matched_mlp` | 257 | 0.978 | 0.950 | 0.904 | 0.624 | 0.903 | 0.943 | 1772 |
| B2 | quasileak | `C2_G2_plus_G5` | 7 | `knn_k5` | 0 | 0.974 | 0.803 | 0.976 | 0.875 | 0.906 | 0.942 | 1772 |
| B2 | quasileak | `C3_G3_plus_G6inv` | 7 | `fixed_cosine` | 1 | 0.969 | 0.933 | 0.981 | 0.933 | 0.879 | 0.929 | 1772 |
| B2 | quasileak | `C3_G3_plus_G6inv` | 7 | `linear_pair` | 15 | 0.683 | 0.625 | 0.527 | 0.139 | 0.128 | 0.345 | 1772 |
| B2 | quasileak | `C3_G3_plus_G6inv` | 7 | `bilinear_pair` | 50 | 0.968 | 0.925 | 0.970 | 0.878 | 0.868 | 0.923 | 1772 |
| B2 | quasileak | `C3_G3_plus_G6inv` | 7 | `matched_mlp` | 257 | 0.969 | 0.932 | 0.875 | 0.596 | 0.870 | 0.924 | 1772 |
| B2 | quasileak | `C3_G3_plus_G6inv` | 7 | `knn_k5` | 0 | 0.967 | 0.802 | 0.975 | 0.853 | 0.881 | 0.929 | 1772 |
| B2 | quasileak | `C4_G8a_plus_G1` | 7 | `fixed_cosine` | 1 | 0.982 | 0.950 | 0.991 | 0.969 | 0.927 | 0.957 | 1772 |
| B2 | quasileak | `C4_G8a_plus_G1` | 7 | `linear_pair` | 15 | 0.686 | 0.625 | 0.534 | 0.149 | 0.115 | 0.336 | 1772 |
| B2 | quasileak | `C4_G8a_plus_G1` | 7 | `bilinear_pair` | 50 | 0.980 | 0.945 | 0.980 | 0.922 | 0.916 | 0.952 | 1772 |
| B2 | quasileak | `C4_G8a_plus_G1` | 7 | `matched_mlp` | 257 | 0.978 | 0.951 | 0.944 | 0.765 | 0.915 | 0.950 | 1772 |
| B2 | quasileak | `C4_G8a_plus_G1` | 7 | `knn_k5` | 0 | 0.977 | 0.803 | 0.979 | 0.898 | 0.923 | 0.952 | 1772 |
| B2 | privasis | `ORIG_PCA_r8` | 8 | `fixed_cosine` | 1 | 0.741 | 0.678 | 0.549 | 0.184 | 0.286 | 0.522 | 636 |
| B2 | privasis | `ORIG_PCA_r8` | 8 | `linear_pair` | 17 | 0.771 | 0.658 | 0.504 | 0.149 | 0.252 | 0.506 | 636 |
| B2 | privasis | `ORIG_PCA_r8` | 8 | `bilinear_pair` | 65 | 0.881 | 0.763 | 0.695 | 0.324 | 0.464 | 0.677 | 636 |
| B2 | privasis | `ORIG_PCA_r8` | 8 | `matched_mlp` | 289 | 0.893 | 0.787 | 0.705 | 0.275 | 0.599 | 0.769 | 636 |
| B2 | privasis | `ORIG_PCA_r8` | 8 | `knn_k5` | 0 | 0.817 | 0.703 | 0.802 | 0.334 | 0.503 | 0.696 | 636 |
| B2 | privasis | `G0_F3_W` | 8 | `fixed_cosine` | 1 | 0.738 | 0.673 | 0.522 | 0.154 | 0.292 | 0.508 | 636 |
| B2 | privasis | `G0_F3_W` | 8 | `linear_pair` | 17 | 0.747 | 0.723 | 0.523 | 0.146 | 0.299 | 0.522 | 636 |
| B2 | privasis | `G0_F3_W` | 8 | `bilinear_pair` | 65 | 0.748 | 0.666 | 0.526 | 0.175 | 0.263 | 0.480 | 636 |
| B2 | privasis | `G0_F3_W` | 8 | `matched_mlp` | 289 | 0.747 | 0.703 | 0.549 | 0.161 | 0.288 | 0.509 | 636 |
| B2 | privasis | `G0_F3_W` | 8 | `knn_k5` | 0 | 0.678 | 0.574 | 0.600 | 0.194 | 0.302 | 0.517 | 636 |
| B2 | privasis | `G0_F3_A` | 8 | `fixed_cosine` | 1 | 0.825 | 0.742 | 0.627 | 0.264 | 0.382 | 0.607 | 636 |
| B2 | privasis | `G0_F3_A` | 8 | `linear_pair` | 17 | 0.740 | 0.680 | 0.469 | 0.130 | 0.182 | 0.443 | 636 |
| B2 | privasis | `G0_F3_A` | 8 | `bilinear_pair` | 65 | 0.806 | 0.722 | 0.619 | 0.254 | 0.371 | 0.593 | 636 |
| B2 | privasis | `G0_F3_A` | 8 | `matched_mlp` | 289 | 0.809 | 0.720 | 0.588 | 0.232 | 0.307 | 0.552 | 636 |
| B2 | privasis | `G0_F3_A` | 8 | `knn_k5` | 0 | 0.760 | 0.649 | 0.668 | 0.232 | 0.354 | 0.571 | 636 |
| B2 | privasis | `G1_dist_margin` | 8 | `fixed_cosine` | 1 | 0.836 | 0.722 | 0.647 | 0.297 | 0.426 | 0.638 | 636 |
| B2 | privasis | `G1_dist_margin` | 8 | `linear_pair` | 17 | 0.743 | 0.683 | 0.524 | 0.147 | 0.303 | 0.506 | 636 |
| B2 | privasis | `G1_dist_margin` | 8 | `bilinear_pair` | 65 | 0.820 | 0.723 | 0.627 | 0.247 | 0.431 | 0.634 | 636 |
| B2 | privasis | `G1_dist_margin` | 8 | `matched_mlp` | 289 | 0.844 | 0.744 | 0.627 | 0.243 | 0.423 | 0.627 | 636 |
| B2 | privasis | `G1_dist_margin` | 8 | `knn_k5` | 0 | 0.753 | 0.665 | 0.654 | 0.229 | 0.308 | 0.549 | 636 |
| B2 | privasis | `G1_infonce` | 8 | `fixed_cosine` | 1 | 0.806 | 0.720 | 0.623 | 0.244 | 0.362 | 0.595 | 636 |
| B2 | privasis | `G1_infonce` | 8 | `linear_pair` | 17 | 0.743 | 0.680 | 0.461 | 0.126 | 0.189 | 0.443 | 636 |
| B2 | privasis | `G1_infonce` | 8 | `bilinear_pair` | 65 | 0.798 | 0.708 | 0.612 | 0.232 | 0.374 | 0.595 | 636 |
| B2 | privasis | `G1_infonce` | 8 | `matched_mlp` | 289 | 0.785 | 0.707 | 0.546 | 0.193 | 0.330 | 0.562 | 636 |
| B2 | privasis | `G1_infonce` | 8 | `knn_k5` | 0 | 0.725 | 0.634 | 0.646 | 0.211 | 0.321 | 0.549 | 636 |
| B2 | privasis | `G2_segment` | 8 | `fixed_cosine` | 1 | 0.814 | 0.707 | 0.618 | 0.250 | 0.376 | 0.598 | 636 |
| B2 | privasis | `G2_segment` | 8 | `linear_pair` | 17 | 0.770 | 0.703 | 0.563 | 0.178 | 0.281 | 0.522 | 636 |
| B2 | privasis | `G2_segment` | 8 | `bilinear_pair` | 65 | 0.805 | 0.714 | 0.614 | 0.239 | 0.376 | 0.594 | 636 |
| B2 | privasis | `G2_segment` | 8 | `matched_mlp` | 289 | 0.816 | 0.718 | 0.574 | 0.206 | 0.340 | 0.576 | 636 |
| B2 | privasis | `G2_segment` | 8 | `knn_k5` | 0 | 0.751 | 0.645 | 0.673 | 0.232 | 0.384 | 0.583 | 636 |
| B2 | privasis | `G2_midpoint` | 8 | `fixed_cosine` | 1 | 0.774 | 0.716 | 0.639 | 0.254 | 0.398 | 0.612 | 636 |
| B2 | privasis | `G2_midpoint` | 8 | `linear_pair` | 17 | 0.769 | 0.707 | 0.563 | 0.170 | 0.332 | 0.552 | 636 |
| B2 | privasis | `G2_midpoint` | 8 | `bilinear_pair` | 65 | 0.769 | 0.687 | 0.624 | 0.224 | 0.369 | 0.593 | 636 |
| B2 | privasis | `G2_midpoint` | 8 | `matched_mlp` | 289 | 0.761 | 0.685 | 0.618 | 0.215 | 0.409 | 0.621 | 636 |
| B2 | privasis | `G2_midpoint` | 8 | `knn_k5` | 0 | 0.748 | 0.652 | 0.666 | 0.231 | 0.338 | 0.567 | 636 |
| B2 | privasis | `G3_diag_gauss_W` | 8 | `fixed_cosine` | 1 | 0.736 | 0.655 | 0.513 | 0.155 | 0.241 | 0.481 | 636 |
| B2 | privasis | `G3_diag_gauss_W` | 8 | `linear_pair` | 17 | 0.748 | 0.714 | 0.542 | 0.156 | 0.303 | 0.520 | 636 |
| B2 | privasis | `G3_diag_gauss_W` | 8 | `bilinear_pair` | 65 | 0.758 | 0.686 | 0.510 | 0.154 | 0.219 | 0.462 | 636 |
| B2 | privasis | `G3_diag_gauss_W` | 8 | `matched_mlp` | 289 | 0.755 | 0.686 | 0.565 | 0.171 | 0.314 | 0.518 | 636 |
| B2 | privasis | `G3_diag_gauss_W` | 8 | `knn_k5` | 0 | 0.679 | 0.563 | 0.607 | 0.201 | 0.340 | 0.533 | 636 |
| B2 | privasis | `G3_diag_gauss_A` | 8 | `fixed_cosine` | 1 | 0.781 | 0.700 | 0.591 | 0.232 | 0.346 | 0.569 | 636 |
| B2 | privasis | `G3_diag_gauss_A` | 8 | `linear_pair` | 17 | 0.748 | 0.682 | 0.485 | 0.135 | 0.324 | 0.527 | 636 |
| B2 | privasis | `G3_diag_gauss_A` | 8 | `bilinear_pair` | 65 | 0.795 | 0.699 | 0.574 | 0.205 | 0.338 | 0.565 | 636 |
| B2 | privasis | `G3_diag_gauss_A` | 8 | `matched_mlp` | 289 | 0.793 | 0.688 | 0.568 | 0.183 | 0.327 | 0.558 | 636 |
| B2 | privasis | `G3_diag_gauss_A` | 8 | `knn_k5` | 0 | 0.718 | 0.600 | 0.633 | 0.205 | 0.322 | 0.545 | 636 |
| B2 | privasis | `G4_rel_disp` | 8 | `fixed_cosine` | 1 | 0.841 | 0.754 | 0.636 | 0.268 | 0.387 | 0.608 | 636 |
| B2 | privasis | `G4_rel_disp` | 8 | `linear_pair` | 17 | 0.737 | 0.666 | 0.462 | 0.127 | 0.215 | 0.451 | 636 |
| B2 | privasis | `G4_rel_disp` | 8 | `bilinear_pair` | 65 | 0.810 | 0.725 | 0.626 | 0.250 | 0.362 | 0.590 | 636 |
| B2 | privasis | `G4_rel_disp` | 8 | `matched_mlp` | 289 | 0.826 | 0.738 | 0.602 | 0.233 | 0.382 | 0.598 | 636 |
| B2 | privasis | `G4_rel_disp` | 8 | `knn_k5` | 0 | 0.755 | 0.657 | 0.678 | 0.239 | 0.366 | 0.581 | 636 |
| B2 | privasis | `G5_vc` | 8 | `fixed_cosine` | 1 | 0.738 | 0.652 | 0.520 | 0.151 | 0.274 | 0.500 | 636 |
| B2 | privasis | `G5_vc` | 8 | `linear_pair` | 17 | 0.753 | 0.721 | 0.551 | 0.162 | 0.329 | 0.538 | 636 |
| B2 | privasis | `G5_vc` | 8 | `bilinear_pair` | 65 | 0.750 | 0.662 | 0.526 | 0.161 | 0.261 | 0.483 | 636 |
| B2 | privasis | `G5_vc` | 8 | `matched_mlp` | 289 | 0.743 | 0.688 | 0.573 | 0.178 | 0.330 | 0.532 | 636 |
| B2 | privasis | `G5_vc` | 8 | `knn_k5` | 0 | 0.694 | 0.599 | 0.580 | 0.182 | 0.302 | 0.513 | 636 |
| B2 | privasis | `G5_moment` | 8 | `fixed_cosine` | 1 | 0.747 | 0.667 | 0.526 | 0.155 | 0.256 | 0.497 | 636 |
| B2 | privasis | `G5_moment` | 8 | `linear_pair` | 17 | 0.755 | 0.680 | 0.544 | 0.157 | 0.346 | 0.550 | 636 |
| B2 | privasis | `G5_moment` | 8 | `bilinear_pair` | 65 | 0.754 | 0.680 | 0.528 | 0.162 | 0.277 | 0.493 | 636 |
| B2 | privasis | `G5_moment` | 8 | `matched_mlp` | 289 | 0.743 | 0.650 | 0.578 | 0.179 | 0.325 | 0.530 | 636 |
| B2 | privasis | `G5_moment` | 8 | `knn_k5` | 0 | 0.718 | 0.632 | 0.592 | 0.191 | 0.316 | 0.522 | 636 |
| B2 | privasis | `G5_rp_gauss` | 8 | `fixed_cosine` | 1 | 0.738 | 0.673 | 0.522 | 0.154 | 0.292 | 0.508 | 636 |
| B2 | privasis | `G5_rp_gauss` | 8 | `linear_pair` | 17 | 0.745 | 0.723 | 0.538 | 0.151 | 0.302 | 0.521 | 636 |
| B2 | privasis | `G5_rp_gauss` | 8 | `bilinear_pair` | 65 | 0.747 | 0.671 | 0.536 | 0.178 | 0.280 | 0.492 | 636 |
| B2 | privasis | `G5_rp_gauss` | 8 | `matched_mlp` | 289 | 0.747 | 0.703 | 0.550 | 0.161 | 0.288 | 0.509 | 636 |
| B2 | privasis | `G5_rp_gauss` | 8 | `knn_k5` | 0 | 0.679 | 0.580 | 0.599 | 0.194 | 0.302 | 0.517 | 636 |
| B2 | privasis | `G6_bce_aug_ctrl` | 8 | `fixed_cosine` | 1 | 0.806 | 0.725 | 0.575 | 0.232 | 0.358 | 0.570 | 636 |
| B2 | privasis | `G6_bce_aug_ctrl` | 8 | `linear_pair` | 17 | 0.759 | 0.695 | 0.511 | 0.162 | 0.329 | 0.542 | 636 |
| B2 | privasis | `G6_bce_aug_ctrl` | 8 | `bilinear_pair` | 65 | 0.815 | 0.714 | 0.564 | 0.204 | 0.344 | 0.562 | 636 |
| B2 | privasis | `G6_bce_aug_ctrl` | 8 | `matched_mlp` | 289 | 0.769 | 0.683 | 0.577 | 0.225 | 0.387 | 0.574 | 636 |
| B2 | privasis | `G6_bce_aug_ctrl` | 8 | `knn_k5` | 0 | 0.732 | 0.631 | 0.630 | 0.206 | 0.319 | 0.548 | 636 |
| B2 | privasis | `G6_all` | 8 | `fixed_cosine` | 1 | 0.752 | 0.657 | 0.528 | 0.159 | 0.292 | 0.519 | 636 |
| B2 | privasis | `G6_all` | 8 | `linear_pair` | 17 | 0.741 | 0.687 | 0.485 | 0.135 | 0.247 | 0.484 | 636 |
| B2 | privasis | `G6_all` | 8 | `bilinear_pair` | 65 | 0.758 | 0.692 | 0.496 | 0.163 | 0.242 | 0.470 | 636 |
| B2 | privasis | `G6_all` | 8 | `matched_mlp` | 289 | 0.761 | 0.709 | 0.580 | 0.174 | 0.314 | 0.523 | 636 |
| B2 | privasis | `G6_all` | 8 | `knn_k5` | 0 | 0.680 | 0.584 | 0.605 | 0.195 | 0.307 | 0.521 | 636 |
| B2 | privasis | `G8a_ns_all` | 8 | `fixed_cosine` | 1 | 0.753 | 0.676 | 0.553 | 0.179 | 0.297 | 0.522 | 636 |
| B2 | privasis | `G8a_ns_all` | 8 | `linear_pair` | 17 | 0.757 | 0.682 | 0.549 | 0.161 | 0.407 | 0.577 | 636 |
| B2 | privasis | `G8a_ns_all` | 8 | `bilinear_pair` | 65 | 0.768 | 0.679 | 0.539 | 0.174 | 0.288 | 0.508 | 636 |
| B2 | privasis | `G8a_ns_all` | 8 | `matched_mlp` | 289 | 0.777 | 0.700 | 0.596 | 0.212 | 0.338 | 0.539 | 636 |
| B2 | privasis | `G8a_ns_all` | 8 | `knn_k5` | 0 | 0.676 | 0.574 | 0.604 | 0.202 | 0.347 | 0.539 | 636 |
| B2 | privasis | `C1_G1_plus_G6` | 8 | `fixed_cosine` | 1 | 0.825 | 0.736 | 0.628 | 0.273 | 0.374 | 0.597 | 636 |
| B2 | privasis | `C1_G1_plus_G6` | 8 | `linear_pair` | 17 | 0.748 | 0.678 | 0.472 | 0.131 | 0.193 | 0.443 | 636 |
| B2 | privasis | `C1_G1_plus_G6` | 8 | `bilinear_pair` | 65 | 0.810 | 0.722 | 0.623 | 0.262 | 0.376 | 0.595 | 636 |
| B2 | privasis | `C1_G1_plus_G6` | 8 | `matched_mlp` | 289 | 0.796 | 0.711 | 0.600 | 0.228 | 0.376 | 0.594 | 636 |
| B2 | privasis | `C1_G1_plus_G6` | 8 | `knn_k5` | 0 | 0.766 | 0.649 | 0.658 | 0.221 | 0.365 | 0.575 | 636 |
| B2 | privasis | `C2_G2_plus_G5` | 8 | `fixed_cosine` | 1 | 0.799 | 0.734 | 0.608 | 0.239 | 0.362 | 0.586 | 636 |
| B2 | privasis | `C2_G2_plus_G5` | 8 | `linear_pair` | 17 | 0.768 | 0.703 | 0.565 | 0.180 | 0.280 | 0.520 | 636 |
| B2 | privasis | `C2_G2_plus_G5` | 8 | `bilinear_pair` | 65 | 0.800 | 0.715 | 0.604 | 0.235 | 0.369 | 0.586 | 636 |
| B2 | privasis | `C2_G2_plus_G5` | 8 | `matched_mlp` | 289 | 0.778 | 0.713 | 0.593 | 0.222 | 0.351 | 0.570 | 636 |
| B2 | privasis | `C2_G2_plus_G5` | 8 | `knn_k5` | 0 | 0.742 | 0.648 | 0.673 | 0.241 | 0.381 | 0.579 | 636 |
| B2 | privasis | `C3_G3_plus_G6inv` | 8 | `fixed_cosine` | 1 | 0.734 | 0.670 | 0.545 | 0.171 | 0.324 | 0.537 | 636 |
| B2 | privasis | `C3_G3_plus_G6inv` | 8 | `linear_pair` | 17 | 0.743 | 0.678 | 0.519 | 0.142 | 0.327 | 0.537 | 636 |
| B2 | privasis | `C3_G3_plus_G6inv` | 8 | `bilinear_pair` | 65 | 0.769 | 0.691 | 0.530 | 0.158 | 0.303 | 0.528 | 636 |
| B2 | privasis | `C3_G3_plus_G6inv` | 8 | `matched_mlp` | 289 | 0.746 | 0.666 | 0.545 | 0.169 | 0.302 | 0.528 | 636 |
| B2 | privasis | `C3_G3_plus_G6inv` | 8 | `knn_k5` | 0 | 0.669 | 0.563 | 0.633 | 0.209 | 0.358 | 0.554 | 636 |
| B2 | privasis | `C4_G8a_plus_G1` | 8 | `fixed_cosine` | 1 | 0.725 | 0.664 | 0.629 | 0.213 | 0.387 | 0.588 | 636 |
| B2 | privasis | `C4_G8a_plus_G1` | 8 | `linear_pair` | 17 | 0.760 | 0.687 | 0.552 | 0.158 | 0.291 | 0.515 | 636 |
| B2 | privasis | `C4_G8a_plus_G1` | 8 | `bilinear_pair` | 65 | 0.743 | 0.640 | 0.618 | 0.304 | 0.398 | 0.575 | 636 |
| B2 | privasis | `C4_G8a_plus_G1` | 8 | `matched_mlp` | 289 | 0.753 | 0.655 | 0.645 | 0.287 | 0.401 | 0.579 | 636 |
| B2 | privasis | `C4_G8a_plus_G1` | 8 | `knn_k5` | 0 | 0.684 | 0.580 | 0.635 | 0.231 | 0.362 | 0.549 | 636 |

## 9. T9 — Descriptive Geometry Measurements (`geometry_diagnostics.csv`, E5)

![Pair Distance Distributions](week20_data/figures/fig4_distance_distributions.png)
*Figure 4. Relevant vs irrelevant normalized pair distances (`||norm(z) - norm(v)||_2`) on held-out units.*

![Covariance Spectra](week20_data/figures/fig5_covariance_spectra.png)
*Figure 5. Normalized covariance eigenvalue spectra of unique projected unit embeddings (`r=8`).*

![Anchor & Gaussian Diagnostics](week20_data/figures/fig7_anchor_gaussian_diagnostics.png)
*Figure 7. `G2` anchor segment residuals and `G3` learned diagonal Gaussian variance distributions.*

### T9a. Representation Health, Pair Distances, and Cross-Seed Principal Angles

| BB | Dataset | Arm | Z EffRank | Z OffCov | Z Var(min/med/max) | Z Norm p50 | Z GaussErr | V EffRank | Dist Pos | Dist Neg | Dist Gap | Seed Subspace Cos | Grassmann |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | quasileak | `G0_F3_W` | 6.32 | 0.271 | 1.20/1.62/1.80 | 3.14 | 0.005 | 5.86 | 0.701 | 1.466 | 0.765 | 0.719 | 1.788 |
| B1 | quasileak | `G0_F3_A` | 6.54 | 0.229 | 1.15/1.71/1.88 | 3.24 | 0.005 | 6.09 | 0.668 | 1.473 | 0.804 | 0.878 | 1.235 |
| B1 | quasileak | `G1_norm_ctrl` | 6.75 | 0.035 | 0.30/0.37/0.46 | 1.47 | 0.007 | 6.76 | 0.554 | 1.483 | 0.928 | 0.996 | 0.237 |
| B1 | quasileak | `G1_dist_margin` | 6.23 | 0.225 | 0.87/1.27/1.37 | 2.74 | 0.007 | 6.27 | 0.586 | 1.478 | 0.892 | 0.980 | 0.531 |
| B1 | quasileak | `G1_infonce` | 6.50 | 0.217 | 1.03/1.55/1.68 | 3.08 | 0.005 | 5.94 | 0.671 | 1.472 | 0.801 | 0.863 | 1.294 |
| B1 | quasileak | `G2_anchor_ctrl` | 6.50 | 0.224 | 1.08/1.59/1.74 | 3.12 | 0.005 | 5.94 | 0.672 | 1.472 | 0.800 | 0.852 | 1.342 |
| B1 | quasileak | `G2_segment` | 6.56 | 0.223 | 1.15/1.71/1.87 | 3.25 | 0.005 | 6.12 | 0.669 | 1.473 | 0.804 | 0.881 | 1.225 |
| B1 | quasileak | `G2_midpoint` | 6.55 | 0.224 | 1.15/1.71/1.87 | 3.25 | 0.005 | 6.12 | 0.668 | 1.473 | 0.805 | 0.881 | 1.223 |
| B1 | quasileak | `G3_euclid_W` | 6.42 | 0.301 | 1.61/2.01/2.31 | 3.48 | 0.004 | 6.19 | 0.697 | 1.468 | 0.771 | 0.785 | 1.613 |
| B1 | quasileak | `G3_cap_ctrl_W` | 6.42 | 0.281 | 1.38/1.84/2.10 | 3.38 | 0.004 | 6.09 | 0.708 | 1.467 | 0.759 | 0.733 | 1.758 |
| B1 | quasileak | `G3_diag_gauss_W` | 6.38 | 0.179 | 0.90/1.12/1.25 | 2.58 | 0.004 | 5.75 | 0.717 | 1.465 | 0.748 | 0.669 | 1.907 |
| B1 | quasileak | `G3_diag_gauss_A` | 6.59 | 0.134 | 0.73/1.08/1.37 | 2.62 | 0.004 | 5.81 | 0.698 | 1.470 | 0.772 | 0.824 | 1.446 |
| B1 | quasileak | `G4_rel_disp` | 6.41 | 0.155 | 0.72/0.91/1.07 | 2.43 | 0.006 | 6.36 | 0.605 | 1.479 | 0.874 | 0.981 | 0.506 |
| B1 | quasileak | `G5_vc` | 6.85 | 0.077 | 1.24/1.42/2.01 | 3.06 | 0.003 | 6.97 | 0.717 | 1.470 | 0.753 | 0.716 | 1.808 |
| B1 | quasileak | `G5_moment` | 6.93 | 0.047 | 0.76/0.83/0.93 | 2.33 | 0.003 | 7.00 | 0.669 | 1.475 | 0.806 | 0.848 | 1.391 |
| B1 | quasileak | `G5_rp_gauss` | 6.49 | 0.269 | 1.42/1.93/2.14 | 3.41 | 0.004 | 6.16 | 0.708 | 1.467 | 0.760 | 0.711 | 1.806 |
| B1 | quasileak | `G6_bce_aug_ctrl` | 6.59 | 0.294 | 1.74/2.31/2.54 | 3.74 | 0.004 | 6.28 | 0.716 | 1.468 | 0.752 | 0.787 | 1.604 |
| B1 | quasileak | `G6_flip` | 6.60 | 0.243 | 1.43/1.93/2.11 | 3.44 | 0.004 | 6.23 | 0.706 | 1.469 | 0.763 | 0.817 | 1.503 |
| B1 | quasileak | `G6_inv` | 6.59 | 0.293 | 1.73/2.30/2.53 | 3.73 | 0.004 | 6.28 | 0.716 | 1.468 | 0.752 | 0.784 | 1.614 |
| B1 | quasileak | `G6_sel` | 6.59 | 0.294 | 1.74/2.31/2.54 | 3.74 | 0.004 | 6.28 | 0.716 | 1.468 | 0.752 | 0.787 | 1.604 |
| B1 | quasileak | `G6_all` | 6.60 | 0.279 | 1.67/2.21/2.44 | 3.68 | 0.004 | 6.28 | 0.715 | 1.468 | 0.753 | 0.782 | 1.618 |
| B1 | quasileak | `G8a_ns_all` | 6.32 | 0.348 | 1.48/2.25/2.49 | 3.71 | 0.004 | 5.98 | 0.702 | 1.467 | 0.765 | N/A | N/A |
| B1 | quasileak | `C1_ctrl_bce_app` | 6.65 | 0.241 | 1.46/2.06/2.38 | 3.59 | 0.004 | 6.35 | 0.677 | 1.473 | 0.796 | 0.895 | 1.161 |
| B1 | quasileak | `C1_g1_only` | 6.47 | 0.245 | 1.24/1.63/1.78 | 3.12 | 0.006 | 6.54 | 0.587 | 1.479 | 0.892 | 0.982 | 0.490 |
| B1 | quasileak | `C1_g6_only` | 6.64 | 0.234 | 1.39/1.97/2.27 | 3.51 | 0.004 | 6.32 | 0.677 | 1.473 | 0.796 | 0.900 | 1.138 |
| B1 | quasileak | `C1_G1_plus_G6` | 6.42 | 0.211 | 0.94/1.40/1.50 | 2.93 | 0.005 | 5.95 | 0.663 | 1.472 | 0.809 | 0.893 | 1.156 |
| B1 | quasileak | `C2_g5_A_only` | 6.89 | 0.099 | 1.37/1.89/2.01 | 3.43 | 0.004 | 6.88 | 0.675 | 1.475 | 0.800 | 0.837 | 1.388 |
| B1 | quasileak | `C2_G2_plus_G5` | 6.73 | 0.168 | 1.22/1.81/2.09 | 3.32 | 0.004 | 6.37 | 0.671 | 1.474 | 0.803 | 0.887 | 1.194 |
| B1 | quasileak | `C3_g3_C_only` | 6.42 | 0.192 | 0.95/1.25/1.42 | 2.73 | 0.004 | 5.83 | 0.727 | 1.465 | 0.737 | 0.711 | 1.811 |
| B1 | quasileak | `C3_G3_plus_G6inv` | 6.42 | 0.191 | 0.94/1.25/1.41 | 2.73 | 0.004 | 5.83 | 0.727 | 1.465 | 0.737 | 0.712 | 1.809 |
| B1 | quasileak | `C4_ns_all_A` | 6.13 | 0.395 | 1.63/2.26/2.69 | 3.78 | 0.006 | 5.65 | 0.652 | 1.472 | 0.821 | N/A | N/A |
| B1 | quasileak | `C4_G8a_plus_G1` | 5.69 | 0.287 | 0.92/1.33/1.58 | 2.89 | 0.010 | 5.75 | 0.549 | 1.478 | 0.929 | N/A | N/A |
| B1 | privasis | `G0_F3_W` | 7.70 | 0.020 | 0.19/0.20/0.25 | 1.14 | 0.003 | 7.47 | 1.350 | 1.385 | 0.035 | 0.186 | 2.757 |
| B1 | privasis | `G0_F3_A` | 7.52 | 0.075 | 0.50/0.69/0.99 | 2.20 | 0.003 | 7.63 | 1.237 | 1.393 | 0.156 | 0.306 | 2.615 |
| B1 | privasis | `G1_norm_ctrl` | 7.76 | 0.017 | 0.17/0.20/0.22 | 1.11 | 0.003 | 7.67 | 1.279 | 1.392 | 0.113 | 0.180 | 2.754 |
| B1 | privasis | `G1_dist_margin` | 7.49 | 0.121 | 0.75/1.11/1.54 | 2.82 | 0.003 | 7.66 | 1.228 | 1.389 | 0.161 | 0.316 | 2.604 |
| B1 | privasis | `G1_infonce` | 7.48 | 0.100 | 0.64/0.89/1.29 | 2.56 | 0.003 | 7.65 | 1.231 | 1.392 | 0.161 | 0.281 | 2.642 |
| B1 | privasis | `G2_anchor_ctrl` | 7.50 | 0.076 | 0.51/0.71/1.01 | 2.22 | 0.003 | 7.63 | 1.239 | 1.392 | 0.153 | 0.304 | 2.618 |
| B1 | privasis | `G2_segment` | 7.34 | 0.095 | 0.43/0.77/1.14 | 2.27 | 0.004 | 7.52 | 1.230 | 1.389 | 0.159 | 0.275 | 2.647 |
| B1 | privasis | `G2_midpoint` | 7.37 | 0.084 | 0.40/0.69/1.02 | 2.17 | 0.004 | 7.52 | 1.234 | 1.390 | 0.155 | 0.258 | 2.659 |
| B1 | privasis | `G3_euclid_W` | 6.82 | 0.134 | 0.45/0.58/0.77 | 1.95 | 0.005 | 7.39 | 1.326 | 1.387 | 0.061 | 0.228 | 2.708 |
| B1 | privasis | `G3_cap_ctrl_W` | 7.75 | 0.017 | 0.18/0.19/0.23 | 1.11 | 0.003 | 7.49 | 1.357 | 1.386 | 0.029 | 0.183 | 2.762 |
| B1 | privasis | `G3_diag_gauss_W` | 7.63 | 0.029 | 0.23/0.26/0.31 | 1.28 | 0.003 | 7.55 | 1.353 | 1.388 | 0.035 | 0.173 | 2.769 |
| B1 | privasis | `G3_diag_gauss_A` | 7.56 | 0.061 | 0.37/0.52/0.61 | 1.89 | 0.003 | 7.64 | 1.246 | 1.389 | 0.142 | 0.208 | 2.739 |
| B1 | privasis | `G4_rel_disp` | 7.50 | 0.068 | 0.43/0.60/0.87 | 2.05 | 0.003 | 7.62 | 1.236 | 1.392 | 0.156 | 0.289 | 2.627 |
| B1 | privasis | `G5_vc` | 7.74 | 0.023 | 0.23/0.25/0.31 | 1.28 | 0.003 | 7.52 | 1.353 | 1.384 | 0.032 | 0.185 | 2.759 |
| B1 | privasis | `G5_moment` | 7.77 | 0.023 | 0.25/0.27/0.34 | 1.33 | 0.003 | 7.60 | 1.355 | 1.384 | 0.030 | 0.185 | 2.760 |
| B1 | privasis | `G5_rp_gauss` | 7.61 | 0.039 | 0.30/0.35/0.43 | 1.53 | 0.003 | 7.54 | 1.349 | 1.386 | 0.037 | 0.184 | 2.761 |
| B1 | privasis | `G6_bce_aug_ctrl` | 7.80 | 0.014 | 0.16/0.18/0.21 | 1.09 | 0.003 | 7.54 | 1.376 | 1.386 | 0.009 | 0.183 | 2.762 |
| B1 | privasis | `G6_flip` | 7.56 | 0.035 | 0.24/0.34/0.46 | 1.47 | 0.003 | 7.51 | 1.325 | 1.365 | 0.040 | 0.227 | 2.702 |
| B1 | privasis | `G6_inv` | 7.75 | 0.020 | 0.19/0.23/0.29 | 1.20 | 0.003 | 7.37 | 1.357 | 1.364 | 0.007 | 0.195 | 2.747 |
| B1 | privasis | `G6_sel` | 7.80 | 0.014 | 0.16/0.18/0.21 | 1.10 | 0.003 | 7.54 | 1.376 | 1.386 | 0.009 | 0.183 | 2.762 |
| B1 | privasis | `G6_all` | 7.79 | 0.017 | 0.18/0.22/0.26 | 1.17 | 0.003 | 7.48 | 1.355 | 1.373 | 0.017 | 0.203 | 2.734 |
| B1 | privasis | `G8a_ns_all` | 7.53 | 0.035 | 0.23/0.29/0.36 | 1.38 | 0.003 | 7.22 | 1.271 | 1.376 | 0.105 | N/A | N/A |
| B1 | privasis | `C1_ctrl_bce_app` | 7.50 | 0.100 | 0.71/0.86/1.22 | 2.47 | 0.003 | 7.62 | 1.232 | 1.386 | 0.153 | 0.313 | 2.612 |
| B1 | privasis | `C1_g1_only` | 7.50 | 0.100 | 0.71/0.86/1.21 | 2.47 | 0.003 | 7.62 | 1.231 | 1.386 | 0.155 | 0.314 | 2.612 |
| B1 | privasis | `C1_g6_only` | 7.51 | 0.099 | 0.68/0.87/1.21 | 2.45 | 0.003 | 7.62 | 1.233 | 1.385 | 0.152 | 0.319 | 2.609 |
| B1 | privasis | `C1_G1_plus_G6` | 7.53 | 0.102 | 0.73/0.89/1.22 | 2.51 | 0.003 | 7.62 | 1.223 | 1.386 | 0.163 | 0.320 | 2.604 |
| B1 | privasis | `C2_g5_A_only` | 7.58 | 0.079 | 0.60/0.75/1.03 | 2.30 | 0.003 | 7.68 | 1.246 | 1.393 | 0.146 | 0.297 | 2.630 |
| B1 | privasis | `C2_G2_plus_G5` | 7.45 | 0.117 | 0.62/0.99/1.43 | 2.64 | 0.003 | 7.66 | 1.231 | 1.390 | 0.159 | 0.270 | 2.658 |
| B1 | privasis | `C3_g3_C_only` | 7.47 | 0.052 | 0.33/0.40/0.50 | 1.61 | 0.004 | 7.61 | 1.322 | 1.379 | 0.057 | 0.182 | 2.761 |
| B1 | privasis | `C3_G3_plus_G6inv` | 7.45 | 0.055 | 0.34/0.42/0.53 | 1.66 | 0.004 | 7.61 | 1.323 | 1.378 | 0.054 | 0.181 | 2.761 |
| B1 | privasis | `C4_ns_all_A` | 7.46 | 0.062 | 0.46/0.60/1.11 | 2.14 | 0.002 | 7.69 | 1.081 | 1.372 | 0.291 | N/A | N/A |
| B1 | privasis | `C4_G8a_plus_G1` | 7.47 | 0.062 | 0.47/0.60/1.10 | 2.14 | 0.002 | 7.68 | 1.078 | 1.372 | 0.294 | N/A | N/A |
| B2 | quasileak | `G0_F3_W` | 6.44 | 0.298 | 1.58/1.92/2.25 | 3.50 | 0.005 | 6.02 | 0.655 | 1.472 | 0.817 | 0.701 | 1.791 |
| B2 | quasileak | `G0_F3_A` | 6.42 | 0.367 | 1.81/2.28/2.31 | 3.74 | 0.007 | 5.73 | 0.616 | 1.476 | 0.860 | 0.779 | 1.524 |
| B2 | quasileak | `G1_norm_ctrl` | 6.82 | 0.032 | 0.32/0.37/0.39 | 1.45 | 0.009 | 6.81 | 0.487 | 1.488 | 1.001 | 0.997 | 0.218 |
| B2 | quasileak | `G1_dist_margin` | 5.71 | 0.339 | 1.19/1.43/1.55 | 2.94 | 0.014 | 5.79 | 0.500 | 1.481 | 0.981 | 0.935 | 0.883 |
| B2 | quasileak | `G1_infonce` | 6.23 | 0.323 | 1.44/1.72/1.92 | 3.30 | 0.009 | 5.61 | 0.592 | 1.477 | 0.885 | 0.726 | 1.648 |
| B2 | quasileak | `G2_anchor_ctrl` | 6.43 | 0.372 | 1.84/2.31/2.37 | 3.77 | 0.007 | 5.70 | 0.619 | 1.476 | 0.857 | 0.774 | 1.541 |
| B2 | quasileak | `G2_segment` | 6.02 | 0.433 | 1.67/2.15/2.70 | 3.68 | 0.007 | 5.36 | 0.615 | 1.474 | 0.859 | 0.788 | 1.529 |
| B2 | quasileak | `G2_midpoint` | 5.50 | 0.476 | 1.52/1.88/2.57 | 3.46 | 0.009 | 5.29 | 0.573 | 1.475 | 0.902 | 0.778 | 1.456 |
| B2 | quasileak | `G3_euclid_W` | 6.39 | 0.310 | 1.61/1.89/2.16 | 3.46 | 0.005 | 5.74 | 0.648 | 1.472 | 0.825 | 0.736 | 1.721 |
| B2 | quasileak | `G3_cap_ctrl_W` | 6.45 | 0.289 | 1.53/1.87/2.20 | 3.45 | 0.005 | 6.04 | 0.656 | 1.471 | 0.815 | 0.699 | 1.792 |
| B2 | quasileak | `G3_diag_gauss_W` | 6.41 | 0.189 | 1.01/1.15/1.30 | 2.72 | 0.005 | 5.37 | 0.674 | 1.469 | 0.795 | 0.649 | 1.906 |
| B2 | quasileak | `G3_diag_gauss_A` | 6.30 | 0.191 | 0.96/1.05/1.22 | 2.58 | 0.006 | 5.01 | 0.647 | 1.472 | 0.825 | 0.709 | 1.728 |
| B2 | quasileak | `G4_rel_disp` | 6.41 | 0.319 | 1.62/1.99/2.09 | 3.50 | 0.009 | 6.06 | 0.570 | 1.480 | 0.910 | 0.894 | 1.130 |
| B2 | quasileak | `G5_vc` | 6.93 | 0.063 | 1.30/1.44/1.78 | 3.08 | 0.003 | 6.98 | 0.662 | 1.476 | 0.814 | 0.712 | 1.821 |
| B2 | quasileak | `G5_moment` | 6.96 | 0.033 | 0.82/0.84/0.96 | 2.38 | 0.004 | 7.00 | 0.612 | 1.481 | 0.868 | 0.766 | 1.654 |
| B2 | quasileak | `G5_rp_gauss` | 6.67 | 0.174 | 1.18/1.64/1.82 | 3.16 | 0.003 | 5.69 | 0.670 | 1.473 | 0.803 | 0.729 | 1.771 |
| B2 | quasileak | `G6_bce_aug_ctrl` | 6.62 | 0.400 | 2.55/3.28/3.82 | 4.54 | 0.004 | 6.37 | 0.658 | 1.474 | 0.816 | 0.758 | 1.659 |
| B2 | quasileak | `G6_flip` | 6.55 | 0.366 | 1.96/2.66/2.92 | 4.06 | 0.005 | 6.04 | 0.660 | 1.473 | 0.813 | 0.771 | 1.603 |
| B2 | quasileak | `G6_inv` | 6.62 | 0.418 | 2.71/3.47/3.96 | 4.64 | 0.004 | 6.37 | 0.654 | 1.474 | 0.821 | 0.752 | 1.661 |
| B2 | quasileak | `G6_sel` | 6.57 | 0.367 | 2.16/2.79/3.32 | 4.21 | 0.004 | 6.27 | 0.657 | 1.473 | 0.817 | 0.746 | 1.680 |
| B2 | quasileak | `G6_all` | 6.57 | 0.386 | 2.28/2.96/3.40 | 4.30 | 0.004 | 6.24 | 0.655 | 1.474 | 0.819 | 0.777 | 1.595 |
| B2 | quasileak | `G8a_ns_all` | 6.50 | 0.326 | 1.72/2.28/2.77 | 3.82 | 0.004 | 6.13 | 0.648 | 1.474 | 0.825 | N/A | N/A |
| B2 | quasileak | `C1_ctrl_bce_app` | 6.56 | 0.414 | 2.34/2.91/3.05 | 4.29 | 0.006 | 5.96 | 0.623 | 1.477 | 0.853 | 0.815 | 1.430 |
| B2 | quasileak | `C1_g1_only` | 5.91 | 0.388 | 1.53/1.77/1.95 | 3.28 | 0.013 | 5.98 | 0.503 | 1.482 | 0.978 | 0.937 | 0.880 |
| B2 | quasileak | `C1_g6_only` | 6.49 | 0.394 | 2.03/2.57/2.68 | 4.02 | 0.007 | 5.80 | 0.622 | 1.476 | 0.854 | 0.804 | 1.447 |
| B2 | quasileak | `C1_G1_plus_G6` | 6.37 | 0.408 | 1.91/2.42/2.55 | 3.91 | 0.008 | 5.92 | 0.594 | 1.478 | 0.884 | 0.837 | 1.347 |
| B2 | quasileak | `C2_g5_A_only` | 6.94 | 0.080 | 1.60/1.86/2.03 | 3.41 | 0.004 | 6.67 | 0.632 | 1.479 | 0.847 | 0.776 | 1.574 |
| B2 | quasileak | `C2_G2_plus_G5` | 6.87 | 0.172 | 2.12/2.30/2.44 | 3.84 | 0.005 | 6.53 | 0.620 | 1.479 | 0.858 | 0.808 | 1.446 |
| B2 | quasileak | `C3_g3_C_only` | 6.48 | 0.222 | 1.30/1.40/1.92 | 3.04 | 0.004 | 5.74 | 0.677 | 1.471 | 0.794 | 0.697 | 1.783 |
| B2 | quasileak | `C3_G3_plus_G6inv` | 6.49 | 0.221 | 1.32/1.42/1.91 | 3.06 | 0.004 | 5.76 | 0.674 | 1.472 | 0.798 | 0.698 | 1.784 |
| B2 | quasileak | `C4_ns_all_A` | 6.47 | 0.268 | 1.18/1.87/2.11 | 3.42 | 0.006 | 5.81 | 0.618 | 1.476 | 0.858 | N/A | N/A |
| B2 | quasileak | `C4_G8a_plus_G1` | 6.18 | 0.309 | 1.07/1.76/2.04 | 3.24 | 0.010 | 6.27 | 0.488 | 1.484 | 0.997 | N/A | N/A |
| B2 | privasis | `G0_F3_W` | 7.63 | 0.017 | 0.13/0.15/0.20 | 1.03 | 0.004 | 7.66 | 1.367 | 1.385 | 0.018 | 0.211 | 2.722 |
| B2 | privasis | `G0_F3_A` | 7.64 | 0.054 | 0.40/0.57/0.72 | 2.00 | 0.002 | 7.59 | 1.193 | 1.343 | 0.150 | 0.292 | 2.610 |
| B2 | privasis | `G1_norm_ctrl` | 7.10 | 0.030 | 0.11/0.17/0.25 | 1.09 | 0.005 | 7.38 | 1.179 | 1.355 | 0.176 | 0.339 | 2.553 |
| B2 | privasis | `G1_dist_margin` | 7.20 | 0.096 | 0.43/0.58/0.88 | 2.02 | 0.004 | 7.49 | 1.126 | 1.308 | 0.182 | 0.361 | 2.531 |
| B2 | privasis | `G1_infonce` | 7.61 | 0.041 | 0.32/0.41/0.59 | 1.75 | 0.002 | 7.71 | 1.204 | 1.344 | 0.140 | 0.271 | 2.645 |
| B2 | privasis | `G2_anchor_ctrl` | 7.66 | 0.063 | 0.50/0.69/0.82 | 2.23 | 0.002 | 7.59 | 1.181 | 1.342 | 0.161 | 0.290 | 2.609 |
| B2 | privasis | `G2_segment` | 7.23 | 0.047 | 0.34/0.46/1.00 | 1.87 | 0.002 | 7.56 | 1.204 | 1.342 | 0.139 | 0.271 | 2.632 |
| B2 | privasis | `G2_midpoint` | 7.05 | 0.094 | 0.37/0.62/1.11 | 2.15 | 0.003 | 7.09 | 1.174 | 1.335 | 0.162 | 0.291 | 2.619 |
| B2 | privasis | `G3_euclid_W` | 7.69 | 0.016 | 0.15/0.16/0.22 | 1.10 | 0.003 | 7.66 | 1.360 | 1.380 | 0.019 | 0.250 | 2.679 |
| B2 | privasis | `G3_cap_ctrl_W` | 7.63 | 0.017 | 0.13/0.15/0.20 | 1.03 | 0.004 | 7.66 | 1.367 | 1.385 | 0.019 | 0.211 | 2.722 |
| B2 | privasis | `G3_diag_gauss_W` | 7.72 | 0.015 | 0.15/0.17/0.22 | 1.07 | 0.003 | 7.67 | 1.374 | 1.387 | 0.013 | 0.198 | 2.741 |
| B2 | privasis | `G3_diag_gauss_A` | 7.34 | 0.065 | 0.40/0.62/1.00 | 2.08 | 0.003 | 7.50 | 1.247 | 1.353 | 0.106 | 0.226 | 2.713 |
| B2 | privasis | `G4_rel_disp` | 7.57 | 0.039 | 0.26/0.36/0.45 | 1.59 | 0.003 | 7.55 | 1.179 | 1.337 | 0.158 | 0.338 | 2.554 |
| B2 | privasis | `G5_vc` | 7.68 | 0.045 | 0.37/0.46/0.58 | 1.75 | 0.004 | 7.81 | 1.361 | 1.376 | 0.015 | 0.176 | 2.768 |
| B2 | privasis | `G5_moment` | 7.73 | 0.039 | 0.38/0.45/0.56 | 1.76 | 0.004 | 7.87 | 1.346 | 1.367 | 0.021 | 0.180 | 2.766 |
| B2 | privasis | `G5_rp_gauss` | 7.63 | 0.017 | 0.13/0.15/0.20 | 1.03 | 0.004 | 7.66 | 1.367 | 1.385 | 0.018 | 0.208 | 2.726 |
| B2 | privasis | `G6_bce_aug_ctrl` | 7.28 | 0.062 | 0.36/0.62/1.02 | 2.15 | 0.003 | 7.61 | 1.228 | 1.325 | 0.097 | 0.212 | 2.711 |
| B2 | privasis | `G6_flip` | 7.29 | 0.062 | 0.36/0.62/1.02 | 2.15 | 0.003 | 7.61 | 1.227 | 1.324 | 0.097 | 0.212 | 2.711 |
| B2 | privasis | `G6_inv` | 7.69 | 0.017 | 0.14/0.16/0.20 | 1.03 | 0.004 | 7.71 | 1.351 | 1.377 | 0.026 | 0.231 | 2.692 |
| B2 | privasis | `G6_sel` | 7.28 | 0.062 | 0.36/0.62/1.02 | 2.15 | 0.003 | 7.61 | 1.228 | 1.325 | 0.097 | 0.212 | 2.711 |
| B2 | privasis | `G6_all` | 7.69 | 0.016 | 0.14/0.16/0.20 | 1.04 | 0.004 | 7.70 | 1.347 | 1.374 | 0.027 | 0.202 | 2.734 |
| B2 | privasis | `G8a_ns_all` | 7.21 | 0.036 | 0.17/0.26/0.49 | 1.30 | 0.003 | 7.46 | 1.314 | 1.370 | 0.056 | N/A | N/A |
| B2 | privasis | `C1_ctrl_bce_app` | 7.70 | 0.056 | 0.50/0.58/0.63 | 2.00 | 0.002 | 7.62 | 1.203 | 1.342 | 0.139 | 0.288 | 2.620 |
| B2 | privasis | `C1_g1_only` | 7.72 | 0.063 | 0.59/0.66/0.75 | 2.21 | 0.002 | 7.62 | 1.190 | 1.343 | 0.153 | 0.293 | 2.618 |
| B2 | privasis | `C1_g6_only` | 7.66 | 0.021 | 0.16/0.21/0.25 | 1.14 | 0.003 | 7.73 | 1.289 | 1.357 | 0.067 | 0.251 | 2.668 |
| B2 | privasis | `C1_G1_plus_G6` | 7.70 | 0.059 | 0.53/0.61/0.69 | 2.12 | 0.002 | 7.61 | 1.188 | 1.339 | 0.151 | 0.289 | 2.616 |
| B2 | privasis | `C2_g5_A_only` | 7.64 | 0.050 | 0.36/0.51/0.59 | 1.88 | 0.002 | 7.62 | 1.206 | 1.345 | 0.140 | 0.282 | 2.617 |
| B2 | privasis | `C2_G2_plus_G5` | 7.33 | 0.045 | 0.34/0.44/0.89 | 1.82 | 0.002 | 7.62 | 1.224 | 1.349 | 0.125 | 0.261 | 2.645 |
| B2 | privasis | `C3_g3_C_only` | 7.46 | 0.059 | 0.38/0.47/0.79 | 1.92 | 0.003 | 7.41 | 1.275 | 1.354 | 0.080 | 0.231 | 2.702 |
| B2 | privasis | `C3_G3_plus_G6inv` | 7.56 | 0.044 | 0.32/0.37/0.55 | 1.65 | 0.003 | 7.55 | 1.311 | 1.358 | 0.047 | 0.232 | 2.703 |
| B2 | privasis | `C4_ns_all_A` | 7.47 | 0.023 | 0.12/0.17/0.19 | 1.05 | 0.003 | 7.72 | 1.273 | 1.390 | 0.117 | N/A | N/A |
| B2 | privasis | `C4_G8a_plus_G1` | 7.47 | 0.023 | 0.12/0.17/0.19 | 1.06 | 0.003 | 7.72 | 1.272 | 1.390 | 0.118 | N/A | N/A |

### T9b. `G2` Anchor/Intersection & `G3` Diagonal Gaussian Specific Diagnostics

| BB | Dataset | Arm | SegLen p50 | Degen Segs | t* Interior Frac | t* p50 (pos) | Anc Resid Pos | Anc Resid Neg | Anc EffRank | G3 Var(p10/p50/p90) | Cond p50 | Maha Pos | Maha Neg |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| B1 | quasileak | `G2_anchor_ctrl` | 1.456 | 0 | 0.360 | 0.498 | 1.218 | 1.083 | 2.50 | N/A | N/A | N/A | N/A |
| B1 | quasileak | `G2_segment` | 1.459 | 0 | 0.076 | 0.800 | 0.212 | 0.335 | 2.91 | N/A | N/A | N/A | N/A |
| B1 | quasileak | `G2_midpoint` | 1.459 | 0 | 0.121 | 0.500 | 0.396 | 0.750 | 2.89 | N/A | N/A | N/A | N/A |
| B1 | quasileak | `G3_diag_gauss_W` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.30/0.80/1.19 | 4.47 | 2.90 | 6.20 |
| B1 | quasileak | `G3_diag_gauss_A` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.26/0.76/1.48 | 6.01 | 2.91 | 6.54 |
| B1 | quasileak | `C2_g5_A_only` | 1.466 | 0 | 0.367 | 0.556 | 1.201 | 1.074 | 2.50 | N/A | N/A | N/A | N/A |
| B1 | quasileak | `C2_G2_plus_G5` | 1.459 | 0 | 0.089 | 0.800 | 0.234 | 0.343 | 3.10 | N/A | N/A | N/A | N/A |
| B1 | quasileak | `C3_g3_C_only` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.34/0.80/1.27 | 5.07 | 2.96 | 6.24 |
| B1 | quasileak | `C3_G3_plus_G6inv` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.35/0.79/1.27 | 5.08 | 2.95 | 6.22 |
| B1 | privasis | `G2_anchor_ctrl` | 1.405 | 0 | 0.486 | 0.681 | 1.058 | 1.082 | 2.64 | N/A | N/A | N/A | N/A |
| B1 | privasis | `G2_segment` | 1.402 | 0 | 0.206 | 0.800 | 0.524 | 0.677 | 5.71 | N/A | N/A | N/A | N/A |
| B1 | privasis | `G2_midpoint` | 1.402 | 0 | 0.243 | 0.500 | 0.762 | 0.878 | 5.65 | N/A | N/A | N/A | N/A |
| B1 | privasis | `G3_diag_gauss_W` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.67/0.97/1.57 | 1.67 | 2.37 | 2.17 |
| B1 | privasis | `G3_diag_gauss_A` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.34/0.75/2.25 | 3.93 | 3.21 | 3.38 |
| B1 | privasis | `C2_g5_A_only` | 1.404 | 0 | 0.506 | 0.667 | 1.058 | 1.082 | 2.64 | N/A | N/A | N/A | N/A |
| B1 | privasis | `C2_G2_plus_G5` | 1.401 | 0 | 0.180 | 0.800 | 0.481 | 0.619 | 5.95 | N/A | N/A | N/A | N/A |
| B1 | privasis | `C3_g3_C_only` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.49/0.94/1.86 | 2.64 | 3.35 | 2.81 |
| B1 | privasis | `C3_G3_plus_G6inv` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.47/0.91/2.05 | 2.85 | 3.48 | 2.90 |
| B2 | quasileak | `G2_anchor_ctrl` | 1.452 | 0 | 0.326 | 0.663 | 1.206 | 1.058 | 2.73 | N/A | N/A | N/A | N/A |
| B2 | quasileak | `G2_segment` | 1.456 | 0 | 0.115 | 0.800 | 0.189 | 0.327 | 3.70 | N/A | N/A | N/A | N/A |
| B2 | quasileak | `G2_midpoint` | 1.455 | 0 | 0.188 | 0.500 | 0.295 | 0.746 | 3.80 | N/A | N/A | N/A | N/A |
| B2 | quasileak | `G3_diag_gauss_W` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.28/0.73/1.06 | 3.71 | 2.95 | 6.73 |
| B2 | quasileak | `G3_diag_gauss_A` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.28/0.74/1.30 | 5.12 | 2.67 | 6.36 |
| B2 | quasileak | `C2_g5_A_only` | 1.467 | 0 | 0.337 | 0.618 | 1.192 | 1.044 | 2.73 | N/A | N/A | N/A | N/A |
| B2 | quasileak | `C2_G2_plus_G5` | 1.465 | 0 | 0.041 | 0.800 | 0.185 | 0.328 | 4.20 | N/A | N/A | N/A | N/A |
| B2 | quasileak | `C3_g3_C_only` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.26/0.65/1.25 | 2.72 | 3.20 | 7.04 |
| B2 | quasileak | `C3_G3_plus_G6inv` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.24/0.66/1.23 | 2.66 | 3.18 | 6.97 |
| B2 | privasis | `G2_anchor_ctrl` | 1.345 | 0 | 0.651 | 0.514 | 1.221 | 1.185 | 2.19 | N/A | N/A | N/A | N/A |
| B2 | privasis | `G2_segment` | 1.346 | 0 | 0.256 | 0.800 | 0.538 | 0.693 | 5.57 | N/A | N/A | N/A | N/A |
| B2 | privasis | `G2_midpoint` | 1.340 | 0 | 0.301 | 0.500 | 0.670 | 0.809 | 5.03 | N/A | N/A | N/A | N/A |
| B2 | privasis | `G3_diag_gauss_W` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.77/0.96/1.21 | 1.42 | 1.96 | 1.86 |
| B2 | privasis | `G3_diag_gauss_A` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.27/0.67/2.12 | 6.10 | 3.67 | 4.21 |
| B2 | privasis | `C2_g5_A_only` | 1.352 | 0 | 0.697 | 0.495 | 1.221 | 1.190 | 2.19 | N/A | N/A | N/A | N/A |
| B2 | privasis | `C2_G2_plus_G5` | 1.356 | 0 | 0.263 | 0.800 | 0.576 | 0.733 | 5.48 | N/A | N/A | N/A | N/A |
| B2 | privasis | `C3_g3_C_only` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.30/0.74/1.61 | 4.95 | 4.89 | 4.06 |
| B2 | privasis | `C3_G3_plus_G6inv` | N/A |  | N/A | N/A | N/A | N/A | N/A | 0.36/0.82/1.48 | 3.42 | 4.58 | 3.46 |

## 10. T10 — Predeclared Combinations (`C1`–`C4`) & Matched Controls (`combination_metrics.csv`, E4)

| BB | Dataset | Combo Arm | Reg | Control | λ_geo | Params | AUROC (Mean±SD) | Ens AUROC | F1 (Mean±SD) | WP-AUROC | Flip / ParaFlip | UnaffBC / ParaBC | App AUROC | Top-1 | MRR |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | quasileak | `C1_ctrl_bce_app` | A+C | SELF | 0.00 | 1843 | 0.963 ± 0.003 | 0.966 | 0.925 ± 0.003 | 0.951 | 0.865 | 0.910 | 0.980 | 0.883 | 0.931 |
| B1 | quasileak | `C1_g1_only` | A+C | C1_ctrl_bce_app | 1.00 | 1843 | 0.974 ± 0.002 | 0.975 | 0.941 ± 0.007 | 0.965 | 0.899 | 0.929 | 0.985 | 0.903 | 0.944 |
| B1 | quasileak | `C1_g6_only` | A+C | C1_ctrl_bce_app | 0.10 | 1843 | 0.965 ± 0.002 | 0.966 | 0.924 ± 0.003 | 0.952 | 0.868 | 0.910 | 0.979 | 0.878 | 0.929 |
| B1 | quasileak | `C1_G1_plus_G6` | A+C | C1_ctrl_bce_app | 0.10 | 1843 | 0.965 ± 0.003 | 0.969 | 0.925 ± 0.007 | 0.955 | 0.869 | 0.909 | 0.980 | 0.878 | 0.930 |
| B1 | quasileak | `C2_g5_A_only` | A | G2_anchor_ctrl | 1.00 | 1955 | 0.964 ± 0.002 | 0.967 | 0.929 ± 0.003 | 0.953 | 0.882 | 0.904 | 0.981 | 0.883 | 0.931 |
| B1 | quasileak | `C2_G2_plus_G5` | A | G2_anchor_ctrl | 0.10 | 1955 | 0.966 ± 0.003 | 0.967 | 0.928 ± 0.007 | 0.958 | 0.880 | 0.903 | 0.980 | 0.881 | 0.931 |
| B1 | quasileak | `C3_g3_C_only` | C | G6_bce_aug_ctrl | 0.00 | 1899 | 0.943 ± 0.004 | 0.955 | 0.905 ± 0.004 | 0.945 | 0.853 | 0.869 | 0.978 | 0.847 | 0.909 |
| B1 | quasileak | `C3_G3_plus_G6inv` | C | G6_bce_aug_ctrl | 0.01 | 1899 | 0.943 ± 0.004 | 0.954 | 0.905 ± 0.003 | 0.942 | 0.846 | 0.867 | 0.978 | 0.844 | 0.908 |
| B1 | quasileak | `C4_ns_all_A` | A | G0_F3_A | 0.00 | 1843 | 0.967 ± 0.002 | 0.973 | 0.931 ± 0.004 | 0.968 | 0.896 | 0.895 | 0.981 | 0.887 | 0.933 |
| B1 | quasileak | `C4_G8a_plus_G1` | A | C4_ns_all_A | 1.00 | 1843 | 0.974 ± 0.001 | 0.977 | 0.940 ± 0.004 | 0.973 | 0.899 | 0.915 | 0.984 | 0.905 | 0.944 |
| B1 | privasis | `C1_ctrl_bce_app` | A+C | SELF | 0.00 | 4098 | 0.776 ± 0.003 | 0.791 | 0.703 ± 0.005 | 0.632 | 0.247 | 0.566 | 0.650 | 0.375 | 0.583 |
| B1 | privasis | `C1_g1_only` | A+C | C1_ctrl_bce_app | 0.01 | 4098 | 0.776 ± 0.003 | 0.790 | 0.704 ± 0.004 | 0.622 | 0.250 | 0.564 | 0.651 | 0.376 | 0.583 |
| B1 | privasis | `C1_g6_only` | A+C | C1_ctrl_bce_app | 0.10 | 4098 | 0.776 ± 0.003 | 0.792 | 0.705 ± 0.005 | 0.638 | 0.250 | 0.563 | 0.650 | 0.377 | 0.584 |
| B1 | privasis | `C1_G1_plus_G6` | A+C | C1_ctrl_bce_app | 0.10 | 4098 | 0.776 ± 0.004 | 0.792 | 0.704 ± 0.004 | 0.625 | 0.249 | 0.567 | 0.644 | 0.375 | 0.580 |
| B1 | privasis | `C2_g5_A_only` | A | G2_anchor_ctrl | 0.10 | 6226 | 0.769 ± 0.004 | 0.787 | 0.697 ± 0.011 | 0.617 | 0.248 | 0.556 | 0.646 | 0.367 | 0.576 |
| B1 | privasis | `C2_G2_plus_G5` | A | G2_anchor_ctrl | 0.10 | 6226 | 0.768 ± 0.008 | 0.780 | 0.702 ± 0.008 | 0.589 | 0.257 | 0.552 | 0.636 | 0.340 | 0.552 |
| B1 | privasis | `C3_g3_C_only` | C | G6_bce_aug_ctrl | 0.00 | 6154 | 0.765 ± 0.007 | 0.773 | 0.711 ± 0.009 | 0.546 | 0.253 | 0.570 | 0.473 | 0.216 | 0.438 |
| B1 | privasis | `C3_G3_plus_G6inv` | C | G6_bce_aug_ctrl | 0.10 | 6154 | 0.766 ± 0.006 | 0.776 | 0.706 ± 0.008 | 0.583 | 0.230 | 0.586 | 0.481 | 0.228 | 0.450 |
| B1 | privasis | `C4_ns_all_A` | A | G0_F3_A | 0.00 | 4098 | 0.835 ± 0.008 | 0.859 | 0.755 ± 0.008 | 0.860 | 0.196 | 0.630 | 0.806 | 0.607 | 0.744 |
| B1 | privasis | `C4_G8a_plus_G1` | A | C4_ns_all_A | 0.01 | 4098 | 0.836 ± 0.006 | 0.856 | 0.758 ± 0.006 | 0.856 | 0.189 | 0.636 | 0.814 | 0.598 | 0.739 |
| B2 | quasileak | `C1_ctrl_bce_app` | A+C | SELF | 0.00 | 1843 | 0.979 ± 0.001 | 0.983 | 0.944 ± 0.002 | 0.977 | 0.907 | 0.923 | 0.987 | 0.926 | 0.956 |
| B2 | quasileak | `C1_g1_only` | A+C | C1_ctrl_bce_app | 1.00 | 1843 | 0.981 ± 0.002 | 0.983 | 0.949 ± 0.007 | 0.977 | 0.915 | 0.929 | 0.989 | 0.924 | 0.957 |
| B2 | quasileak | `C1_g6_only` | A+C | C1_ctrl_bce_app | 0.10 | 1843 | 0.977 ± 0.000 | 0.983 | 0.946 ± 0.004 | 0.973 | 0.911 | 0.927 | 0.987 | 0.923 | 0.956 |
| B2 | quasileak | `C1_G1_plus_G6` | A+C | C1_ctrl_bce_app | 0.10 | 1843 | 0.979 ± 0.001 | 0.983 | 0.947 ± 0.000 | 0.973 | 0.915 | 0.927 | 0.987 | 0.927 | 0.958 |
| B2 | quasileak | `C2_g5_A_only` | A | G2_anchor_ctrl | 1.00 | 1955 | 0.981 ± 0.003 | 0.983 | 0.943 ± 0.002 | 0.970 | 0.902 | 0.914 | 0.989 | 0.928 | 0.958 |
| B2 | quasileak | `C2_G2_plus_G5` | A | G2_anchor_ctrl | 0.10 | 1955 | 0.980 ± 0.002 | 0.984 | 0.946 ± 0.005 | 0.973 | 0.909 | 0.918 | 0.988 | 0.924 | 0.956 |
| B2 | quasileak | `C3_g3_C_only` | C | G6_bce_aug_ctrl | 0.00 | 1899 | 0.964 ± 0.002 | 0.974 | 0.925 ± 0.005 | 0.966 | 0.875 | 0.892 | 0.990 | 0.904 | 0.944 |
| B2 | quasileak | `C3_G3_plus_G6inv` | C | G6_bce_aug_ctrl | 0.10 | 1899 | 0.963 ± 0.003 | 0.974 | 0.923 ± 0.004 | 0.967 | 0.865 | 0.901 | 0.989 | 0.905 | 0.944 |
| B2 | quasileak | `C4_ns_all_A` | A | G0_F3_A | 0.00 | 1843 | 0.979 ± 0.002 | 0.983 | 0.942 ± 0.006 | 0.979 | 0.905 | 0.915 | 0.987 | 0.924 | 0.955 |
| B2 | quasileak | `C4_G8a_plus_G1` | A | C4_ns_all_A | 1.00 | 1843 | 0.983 ± 0.003 | 0.986 | 0.954 ± 0.004 | 0.978 | 0.924 | 0.936 | 0.990 | 0.930 | 0.959 |
| B2 | privasis | `C1_ctrl_bce_app` | A+C | SELF | 0.00 | 4098 | 0.793 ± 0.004 | 0.810 | 0.715 ± 0.004 | 0.704 | 0.248 | 0.561 | 0.666 | 0.401 | 0.597 |
| B2 | privasis | `C1_g1_only` | A+C | C1_ctrl_bce_app | 0.01 | 4098 | 0.791 ± 0.007 | 0.813 | 0.715 ± 0.002 | 0.713 | 0.242 | 0.565 | 0.673 | 0.414 | 0.609 |
| B2 | privasis | `C1_g6_only` | A+C | C1_ctrl_bce_app | 1.00 | 4098 | 0.788 ± 0.006 | 0.810 | 0.713 ± 0.010 | 0.732 | 0.243 | 0.572 | 0.707 | 0.453 | 0.639 |
| B2 | privasis | `C1_G1_plus_G6` | A+C | C1_ctrl_bce_app | 0.10 | 4098 | 0.797 ± 0.006 | 0.815 | 0.717 ± 0.002 | 0.729 | 0.244 | 0.564 | 0.681 | 0.443 | 0.629 |
| B2 | privasis | `C2_g5_A_only` | A | G2_anchor_ctrl | 0.01 | 6226 | 0.785 ± 0.006 | 0.806 | 0.706 ± 0.009 | 0.688 | 0.246 | 0.561 | 0.672 | 0.411 | 0.605 |
| B2 | privasis | `C2_G2_plus_G5` | A | G2_anchor_ctrl | 0.10 | 6226 | 0.785 ± 0.009 | 0.807 | 0.706 ± 0.008 | 0.692 | 0.253 | 0.558 | 0.676 | 0.424 | 0.613 |
| B2 | privasis | `C3_g3_C_only` | C | G6_bce_aug_ctrl | 0.00 | 6154 | 0.771 ± 0.002 | 0.783 | 0.710 ± 0.015 | 0.640 | 0.219 | 0.599 | 0.503 | 0.256 | 0.476 |
| B2 | privasis | `C3_G3_plus_G6inv` | C | G6_bce_aug_ctrl | 0.01 | 6154 | 0.771 ± 0.003 | 0.783 | 0.710 ± 0.013 | 0.645 | 0.207 | 0.609 | 0.499 | 0.247 | 0.468 |
| B2 | privasis | `C4_ns_all_A` | A | G0_F3_A | 0.00 | 4098 | 0.779 ± 0.002 | 0.791 | 0.701 ± 0.002 | 0.615 | 0.258 | 0.550 | 0.694 | 0.427 | 0.603 |
| B2 | privasis | `C4_G8a_plus_G1` | A | C4_ns_all_A | 0.01 | 4098 | 0.777 ± 0.002 | 0.789 | 0.698 ± 0.003 | 0.619 | 0.250 | 0.552 | 0.704 | 0.440 | 0.614 |

## 11. T11 — Paired Cluster Bootstrap Comparisons (`2,000` Resamples, `bootstrap_deltas.csv`)

| BB | Dataset | Contrast (`A − B`) | Cluster | n | Ens AUROC A [95% CI] | Δ AUROC [95% CI] | Δ Macro-F1 [95% CI] | Δ Flip/ParaFlip [95% CI] | Δ UnaffBC/ParaBC [95% CI] |
|---|---|---|---|---:|---|---|---|---|---|
| B1 | quasileak | `G0_F3_A − G0_F3_W` | profile_id | 1772 | 0.968 [0.957, 0.978] | 0.011 [0.005, 0.017] | 0.024 [0.010, 0.037] | 0.046 [0.018, 0.075] | 0.030 [0.004, 0.055] |
| B1 | quasileak | `G0_F3_W − G0_N1_logreg` | profile_id | 1772 | 0.957 [0.946, 0.969] | 0.147 [0.125, 0.173] | 0.174 [0.150, 0.200] | 0.338 [0.281, 0.394] | 0.235 [0.187, 0.281] |
| B1 | quasileak | `G0_F3_W − G0_P2` | profile_id | 1772 | 0.957 [0.946, 0.969] | -0.001 [-0.010, 0.008] | 0.022 [0.006, 0.039] | 0.056 [0.015, 0.097] | 0.066 [0.034, 0.102] |
| B1 | quasileak | `G1_dist_margin − G0_F3_A` | profile_id | 1772 | 0.976 [0.966, 0.985] | 0.008 [0.004, 0.012] | 0.013 [0.005, 0.021] | 0.014 [-0.003, 0.034] | 0.021 [0.007, 0.036] |
| B1 | quasileak | `G1_infonce − G0_F3_A` | profile_id | 1772 | 0.968 [0.957, 0.978] | -0.000 [-0.001, 0.001] | -0.004 [-0.008, -0.000] | -0.005 [-0.012, 0.000] | -0.004 [-0.011, 0.000] |
| B1 | quasileak | `G1_norm_ctrl − G0_F3_A` | profile_id | 1772 | 0.962 [0.951, 0.972] | -0.006 [-0.012, -0.001] | -0.023 [-0.036, -0.011] | -0.048 [-0.081, -0.017] | -0.064 [-0.093, -0.036] |
| B1 | quasileak | `G2_segment − G2_anchor_ctrl` | profile_id | 1772 | 0.968 [0.958, 0.978] | 0.000 [-0.001, 0.001] | 0.000 [-0.003, 0.004] | 0.000 [-0.007, 0.007] | 0.002 [-0.009, 0.013] |
| B1 | quasileak | `G2_midpoint − G2_anchor_ctrl` | profile_id | 1772 | 0.968 [0.958, 0.978] | 0.000 [-0.001, 0.001] | 0.000 [-0.003, 0.004] | 0.000 [-0.007, 0.007] | 0.002 [-0.009, 0.013] |
| B1 | quasileak | `G3_diag_gauss_W − G3_cap_ctrl_W` | profile_id | 1772 | 0.954 [0.942, 0.965] | -0.004 [-0.009, 0.001] | 0.006 [-0.006, 0.019] | 0.012 [-0.013, 0.038] | -0.004 [-0.028, 0.019] |
| B1 | quasileak | `G3_diag_gauss_W − G0_F3_W` | profile_id | 1772 | 0.954 [0.942, 0.965] | -0.003 [-0.009, 0.002] | 0.004 [-0.007, 0.015] | 0.014 [-0.010, 0.038] | -0.008 [-0.031, 0.012] |
| B1 | quasileak | `G3_diag_gauss_A − G0_F3_A` | profile_id | 1772 | 0.968 [0.957, 0.978] | -0.001 [-0.005, 0.004] | 0.004 [-0.003, 0.011] | 0.012 [-0.003, 0.029] | -0.006 [-0.022, 0.007] |
| B1 | quasileak | `G4_rel_disp − G0_F3_A` | profile_id | 1772 | 0.977 [0.967, 0.986] | 0.009 [0.005, 0.013] | 0.012 [0.005, 0.020] | 0.019 [0.003, 0.036] | 0.015 [0.000, 0.030] |
| B1 | quasileak | `G5_vc − G0_F3_W` | profile_id | 1772 | 0.962 [0.951, 0.972] | 0.005 [-0.001, 0.010] | 0.008 [-0.002, 0.019] | 0.034 [0.010, 0.057] | 0.002 [-0.019, 0.022] |
| B1 | quasileak | `G5_moment − G0_F3_W` | profile_id | 1772 | 0.965 [0.955, 0.974] | 0.008 [0.002, 0.014] | 0.008 [-0.003, 0.019] | 0.031 [0.002, 0.058] | -0.011 [-0.035, 0.012] |
| B1 | quasileak | `G5_rp_gauss − G0_F3_W` | profile_id | 1772 | 0.957 [0.946, 0.968] | 0.000 [-0.001, 0.001] | -0.003 [-0.010, 0.003] | -0.007 [-0.025, 0.010] | 0.006 [-0.006, 0.019] |
| B1 | quasileak | `G6_all − G6_bce_aug_ctrl` | profile_id | 1772 | 0.957 [0.946, 0.968] | 0.003 [-0.000, 0.006] | 0.005 [-0.001, 0.011] | 0.005 [-0.009, 0.019] | 0.004 [-0.006, 0.015] |
| B1 | quasileak | `G6_flip − G6_bce_aug_ctrl` | profile_id | 1772 | 0.959 [0.948, 0.971] | 0.005 [0.001, 0.009] | 0.008 [-0.002, 0.017] | 0.022 [0.002, 0.042] | 0.006 [-0.013, 0.025] |
| B1 | quasileak | `G6_inv − G6_bce_aug_ctrl` | profile_id | 1772 | 0.955 [0.943, 0.966] | 0.001 [-0.001, 0.002] | -0.000 [-0.006, 0.005] | -0.007 [-0.018, 0.003] | 0.006 [-0.002, 0.016] |
| B1 | quasileak | `G6_sel − G6_bce_aug_ctrl` | profile_id | 1772 | 0.954 [0.942, 0.966] | 0.000 [-0.000, 0.000] | 0.001 [-0.001, 0.003] | -0.002 [-0.008, 0.000] | 0.004 [0.000, 0.011] |
| B1 | quasileak | `G8a_ns_all − G0_F3_W` | profile_id | 1772 | 0.956 [0.945, 0.968] | -0.001 [-0.010, 0.008] | 0.010 [-0.004, 0.025] | 0.019 [-0.016, 0.054] | 0.004 [-0.022, 0.030] |
| B1 | quasileak | `G8b_late_fusion − G0_F3_W` | profile_id | 1772 | 0.960 [0.950, 0.971] | 0.003 [0.000, 0.006] | 0.001 [-0.009, 0.010] | 0.012 [-0.010, 0.035] | -0.015 [-0.033, 0.002] |
| B1 | quasileak | `G8b_late_fusion − G0_N1_logreg` | profile_id | 1772 | 0.960 [0.950, 0.971] | 0.150 [0.130, 0.174] | 0.175 [0.152, 0.199] | 0.350 [0.293, 0.407] | 0.220 [0.175, 0.267] |
| B1 | quasileak | `C1_G1_plus_G6 − C1_ctrl_bce_app` | profile_id | 1772 | 0.969 [0.958, 0.978] | 0.003 [0.001, 0.005] | 0.003 [-0.002, 0.008] | 0.010 [0.002, 0.019] | 0.002 [-0.009, 0.014] |
| B1 | quasileak | `C2_G2_plus_G5 − G2_anchor_ctrl` | profile_id | 1772 | 0.967 [0.956, 0.977] | -0.001 [-0.004, 0.001] | 0.005 [0.001, 0.010] | 0.002 [-0.008, 0.013] | 0.002 [-0.007, 0.012] |
| B1 | quasileak | `C3_G3_plus_G6inv − G6_bce_aug_ctrl` | profile_id | 1772 | 0.954 [0.942, 0.965] | -0.001 [-0.006, 0.005] | 0.003 [-0.010, 0.015] | 0.010 [-0.017, 0.036] | -0.015 [-0.038, 0.009] |
| B1 | quasileak | `C4_G8a_plus_G1 − C4_ns_all_A` | profile_id | 1772 | 0.977 [0.967, 0.985] | 0.004 [-0.001, 0.009] | 0.013 [0.005, 0.021] | 0.014 [-0.002, 0.032] | 0.023 [0.008, 0.038] |
| B1 | privasis | `G0_F3_A − G0_F3_W` | doc_id | 1410 | 0.783 [0.747, 0.817] | 0.011 [-0.004, 0.026] | 0.009 [-0.010, 0.028] | 0.011 [-0.012, 0.032] | -0.009 [-0.035, 0.017] |
| B1 | privasis | `G0_F3_W − G0_N1_logreg` | doc_id | 1410 | 0.772 [0.736, 0.803] | -0.222 [-0.255, -0.191] | -0.267 [-0.300, -0.236] | 0.225 [0.157, 0.289] | -0.382 [-0.439, -0.321] |
| B1 | privasis | `G0_F3_W − G0_P2` | doc_id | 1410 | 0.772 [0.736, 0.803] | 0.251 [0.200, 0.302] | 0.178 [0.132, 0.222] | 0.126 [0.061, 0.190] | 0.056 [-0.019, 0.133] |
| B1 | privasis | `G1_dist_margin − G0_F3_A` | doc_id | 1410 | 0.782 [0.747, 0.816] | -0.001 [-0.005, 0.004] | -0.003 [-0.013, 0.006] | -0.001 [-0.011, 0.007] | 0.004 [-0.004, 0.014] |
| B1 | privasis | `G1_infonce − G0_F3_A` | doc_id | 1410 | 0.786 [0.751, 0.820] | 0.004 [-0.005, 0.012] | 0.014 [-0.001, 0.029] | -0.007 [-0.029, 0.013] | 0.021 [0.000, 0.045] |
| B1 | privasis | `G1_norm_ctrl − G0_F3_A` | doc_id | 1410 | 0.792 [0.758, 0.824] | 0.009 [-0.005, 0.024] | 0.012 [-0.007, 0.031] | -0.023 [-0.056, 0.009] | 0.042 [0.008, 0.077] |
| B1 | privasis | `G2_segment − G2_anchor_ctrl` | doc_id | 1410 | 0.777 [0.742, 0.810] | -0.010 [-0.024, 0.000] | 0.004 [-0.011, 0.018] | 0.011 [-0.009, 0.031] | -0.008 [-0.030, 0.014] |
| B1 | privasis | `G2_midpoint − G2_anchor_ctrl` | doc_id | 1410 | 0.773 [0.737, 0.806] | -0.015 [-0.028, -0.004] | 0.004 [-0.013, 0.019] | 0.014 [-0.002, 0.031] | -0.006 [-0.026, 0.013] |
| B1 | privasis | `G3_diag_gauss_W − G3_cap_ctrl_W` | doc_id | 1410 | 0.774 [0.739, 0.807] | 0.001 [-0.013, 0.015] | 0.017 [-0.000, 0.035] | -0.028 [-0.074, 0.011] | 0.039 [0.007, 0.077] |
| B1 | privasis | `G3_diag_gauss_W − G0_F3_W` | doc_id | 1410 | 0.774 [0.739, 0.807] | 0.003 [-0.012, 0.017] | 0.017 [-0.001, 0.035] | -0.028 [-0.074, 0.012] | 0.040 [0.008, 0.079] |
| B1 | privasis | `G3_diag_gauss_A − G0_F3_A` | doc_id | 1410 | 0.779 [0.743, 0.812] | -0.004 [-0.018, 0.010] | -0.006 [-0.025, 0.014] | -0.024 [-0.062, 0.009] | 0.033 [0.003, 0.068] |
| B1 | privasis | `G4_rel_disp − G0_F3_A` | doc_id | 1410 | 0.779 [0.744, 0.812] | -0.004 [-0.009, 0.002] | -0.002 [-0.012, 0.009] | -0.005 [-0.016, 0.006] | 0.011 [-0.002, 0.025] |
| B1 | privasis | `G5_vc − G0_F3_W` | doc_id | 1410 | 0.773 [0.737, 0.804] | 0.001 [-0.001, 0.003] | 0.001 [-0.003, 0.005] | 0.000 [-0.006, 0.006] | 0.000 [-0.004, 0.004] |
| B1 | privasis | `G5_moment − G0_F3_W` | doc_id | 1410 | 0.773 [0.738, 0.805] | 0.002 [-0.001, 0.005] | 0.002 [-0.001, 0.006] | -0.002 [-0.009, 0.004] | 0.004 [0.000, 0.010] |
| B1 | privasis | `G5_rp_gauss − G0_F3_W` | doc_id | 1410 | 0.773 [0.738, 0.805] | 0.002 [0.000, 0.004] | -0.002 [-0.008, 0.005] | 0.001 [-0.004, 0.007] | -0.001 [-0.008, 0.006] |
| B1 | privasis | `G6_all − G6_bce_aug_ctrl` | doc_id | 1410 | 0.771 [0.733, 0.804] | -0.004 [-0.010, 0.001] | -0.002 [-0.012, 0.007] | -0.026 [-0.041, -0.010] | 0.013 [0.002, 0.024] |
| B1 | privasis | `G6_flip − G6_bce_aug_ctrl` | doc_id | 1410 | 0.775 [0.739, 0.807] | -0.000 [-0.012, 0.011] | 0.007 [-0.006, 0.022] | -0.016 [-0.031, -0.001] | 0.010 [-0.004, 0.023] |
| B1 | privasis | `G6_inv − G6_bce_aug_ctrl` | doc_id | 1410 | 0.773 [0.737, 0.805] | -0.002 [-0.007, 0.003] | 0.004 [-0.005, 0.014] | -0.020 [-0.033, -0.008] | 0.013 [0.003, 0.022] |
| B1 | privasis | `G6_sel − G6_bce_aug_ctrl` | doc_id | 1410 | 0.775 [0.739, 0.806] | -0.000 [-0.002, 0.002] | 0.000 [0.000, 0.000] | -0.001 [-0.004, 0.001] | 0.001 [-0.002, 0.003] |
| B1 | privasis | `G8a_ns_all − G0_F3_W` | doc_id | 1410 | 0.844 [0.817, 0.866] | 0.072 [0.040, 0.105] | 0.064 [0.032, 0.097] | -0.075 [-0.130, -0.017] | 0.102 [0.046, 0.155] |
| B1 | privasis | `G8b_late_fusion − G0_F3_W` | doc_id | 1410 | 0.992 [0.986, 0.996] | 0.220 [0.190, 0.253] | 0.265 [0.234, 0.297] | -0.223 [-0.286, -0.157] | 0.379 [0.320, 0.436] |
| B1 | privasis | `G8b_late_fusion − G0_N1_logreg` | doc_id | 1410 | 0.992 [0.986, 0.996] | -0.001 [-0.003, -0.000] | -0.002 [-0.008, 0.003] | 0.001 [-0.004, 0.007] | -0.003 [-0.010, 0.003] |
| B1 | privasis | `C1_G1_plus_G6 − C1_ctrl_bce_app` | doc_id | 1410 | 0.792 [0.755, 0.825] | 0.001 [-0.003, 0.005] | -0.004 [-0.013, 0.003] | -0.002 [-0.013, 0.009] | 0.001 [-0.009, 0.012] |
| B1 | privasis | `C2_G2_plus_G5 − G2_anchor_ctrl` | doc_id | 1410 | 0.780 [0.743, 0.813] | -0.008 [-0.024, 0.004] | 0.007 [-0.008, 0.021] | 0.012 [-0.005, 0.029] | -0.006 [-0.025, 0.014] |
| B1 | privasis | `C3_G3_plus_G6inv − G6_bce_aug_ctrl` | doc_id | 1410 | 0.776 [0.742, 0.808] | 0.001 [-0.013, 0.016] | 0.028 [0.011, 0.046] | -0.028 [-0.067, 0.006] | 0.035 [0.007, 0.068] |
| B1 | privasis | `C4_G8a_plus_G1 − C4_ns_all_A` | doc_id | 1410 | 0.856 [0.825, 0.886] | -0.003 [-0.008, 0.001] | -0.006 [-0.017, 0.004] | 0.007 [-0.003, 0.018] | -0.006 [-0.017, 0.004] |
| B2 | quasileak | `G0_F3_A − G0_F3_W` | profile_id | 1772 | 0.982 [0.973, 0.990] | 0.008 [0.003, 0.014] | 0.017 [0.006, 0.029] | 0.014 [-0.014, 0.041] | 0.040 [0.017, 0.065] |
| B2 | quasileak | `G0_F3_W − G0_N1_logreg` | profile_id | 1772 | 0.974 [0.963, 0.984] | 0.302 [0.274, 0.330] | 0.321 [0.297, 0.346] | 0.725 [0.683, 0.764] | 0.290 [0.245, 0.336] |
| B2 | quasileak | `G0_F3_W − G0_P2` | profile_id | 1772 | 0.974 [0.963, 0.984] | 0.018 [0.009, 0.029] | 0.089 [0.071, 0.109] | 0.123 [0.076, 0.171] | 0.212 [0.167, 0.258] |
| B2 | quasileak | `G1_dist_margin − G0_F3_A` | profile_id | 1772 | 0.983 [0.975, 0.991] | 0.001 [-0.003, 0.005] | -0.003 [-0.010, 0.005] | 0.005 [-0.010, 0.024] | -0.011 [-0.027, 0.006] |
| B2 | quasileak | `G1_infonce − G0_F3_A` | profile_id | 1772 | 0.983 [0.973, 0.991] | 0.000 [-0.002, 0.003] | -0.001 [-0.005, 0.004] | -0.002 [-0.014, 0.007] | 0.004 [-0.008, 0.017] |
| B2 | quasileak | `G1_norm_ctrl − G0_F3_A` | profile_id | 1772 | 0.973 [0.964, 0.982] | -0.009 [-0.016, -0.003] | -0.021 [-0.032, -0.009] | -0.041 [-0.065, -0.015] | -0.036 [-0.061, -0.011] |
| B2 | quasileak | `G2_segment − G2_anchor_ctrl` | profile_id | 1772 | 0.982 [0.974, 0.989] | -0.000 [-0.005, 0.004] | -0.003 [-0.011, 0.006] | -0.010 [-0.030, 0.012] | -0.008 [-0.024, 0.006] |
| B2 | quasileak | `G2_midpoint − G2_anchor_ctrl` | profile_id | 1772 | 0.983 [0.976, 0.990] | 0.001 [-0.004, 0.006] | -0.001 [-0.011, 0.010] | 0.005 [-0.023, 0.032] | -0.015 [-0.033, 0.002] |
| B2 | quasileak | `G3_diag_gauss_W − G3_cap_ctrl_W` | profile_id | 1772 | 0.971 [0.960, 0.981] | -0.003 [-0.007, 0.001] | -0.006 [-0.014, 0.002] | -0.010 [-0.030, 0.010] | -0.011 [-0.029, 0.008] |
| B2 | quasileak | `G3_diag_gauss_W − G0_F3_W` | profile_id | 1772 | 0.971 [0.960, 0.981] | -0.003 [-0.007, 0.001] | -0.004 [-0.012, 0.003] | -0.005 [-0.025, 0.015] | -0.008 [-0.029, 0.010] |
| B2 | quasileak | `G3_diag_gauss_A − G0_F3_A` | profile_id | 1772 | 0.982 [0.974, 0.990] | 0.000 [-0.003, 0.004] | -0.003 [-0.009, 0.004] | 0.000 [-0.016, 0.018] | -0.006 [-0.020, 0.007] |
| B2 | quasileak | `G4_rel_disp − G0_F3_A` | profile_id | 1772 | 0.985 [0.977, 0.992] | 0.003 [0.000, 0.006] | 0.005 [-0.001, 0.012] | 0.017 [0.000, 0.036] | 0.002 [-0.011, 0.015] |
| B2 | quasileak | `G5_vc − G0_F3_W` | profile_id | 1772 | 0.981 [0.973, 0.988] | 0.007 [0.002, 0.014] | 0.012 [0.003, 0.022] | -0.002 [-0.020, 0.015] | 0.030 [0.010, 0.050] |
| B2 | quasileak | `G5_moment − G0_F3_W` | profile_id | 1772 | 0.980 [0.971, 0.987] | 0.005 [-0.000, 0.011] | 0.009 [-0.002, 0.020] | 0.002 [-0.021, 0.025] | 0.025 [0.002, 0.047] |
| B2 | quasileak | `G5_rp_gauss − G0_F3_W` | profile_id | 1772 | 0.976 [0.966, 0.984] | 0.002 [-0.002, 0.005] | 0.004 [-0.004, 0.012] | -0.012 [-0.029, 0.003] | 0.017 [-0.004, 0.036] |
| B2 | quasileak | `G6_all − G6_bce_aug_ctrl` | profile_id | 1772 | 0.977 [0.966, 0.986] | 0.001 [-0.002, 0.003] | -0.001 [-0.006, 0.004] | 0.002 [-0.008, 0.014] | -0.004 [-0.017, 0.007] |
| B2 | quasileak | `G6_flip − G6_bce_aug_ctrl` | profile_id | 1772 | 0.975 [0.964, 0.985] | -0.001 [-0.005, 0.002] | -0.002 [-0.007, 0.003] | 0.005 [-0.009, 0.020] | -0.011 [-0.022, -0.002] |
| B2 | quasileak | `G6_inv − G6_bce_aug_ctrl` | profile_id | 1772 | 0.976 [0.965, 0.986] | -0.000 [-0.002, 0.002] | -0.003 [-0.008, 0.002] | 0.000 [-0.010, 0.010] | -0.008 [-0.022, 0.004] |
| B2 | quasileak | `G6_sel − G6_bce_aug_ctrl` | profile_id | 1772 | 0.975 [0.964, 0.984] | -0.001 [-0.004, 0.000] | -0.002 [-0.008, 0.003] | 0.002 [-0.010, 0.016] | -0.013 [-0.027, 0.000] |
| B2 | quasileak | `G8a_ns_all − G0_F3_W` | profile_id | 1772 | 0.979 [0.970, 0.988] | 0.005 [0.000, 0.011] | 0.005 [-0.005, 0.014] | 0.005 [-0.020, 0.029] | 0.015 [-0.008, 0.035] |
| B2 | quasileak | `G8b_late_fusion − G0_F3_W` | profile_id | 1772 | 0.974 [0.963, 0.984] | 0.000 [0.000, 0.000] | 0.007 [-0.001, 0.014] | -0.007 [-0.029, 0.012] | 0.023 [0.009, 0.040] |
| B2 | quasileak | `G8b_late_fusion − G0_N1_logreg` | profile_id | 1772 | 0.974 [0.963, 0.984] | 0.302 [0.274, 0.330] | 0.327 [0.303, 0.352] | 0.717 [0.673, 0.756] | 0.314 [0.268, 0.359] |
| B2 | quasileak | `C1_G1_plus_G6 − C1_ctrl_bce_app` | profile_id | 1772 | 0.983 [0.974, 0.991] | 0.000 [-0.002, 0.002] | 0.001 [-0.003, 0.005] | -0.005 [-0.015, 0.005] | 0.002 [-0.005, 0.010] |
| B2 | quasileak | `C2_G2_plus_G5 − G2_anchor_ctrl` | profile_id | 1772 | 0.984 [0.976, 0.991] | 0.001 [-0.002, 0.005] | -0.004 [-0.012, 0.004] | 0.002 [-0.019, 0.029] | -0.017 [-0.033, -0.002] |
| B2 | quasileak | `C3_G3_plus_G6inv − G6_bce_aug_ctrl` | profile_id | 1772 | 0.974 [0.964, 0.983] | -0.002 [-0.007, 0.002] | -0.004 [-0.013, 0.005] | -0.007 [-0.031, 0.015] | -0.004 [-0.020, 0.011] |
| B2 | quasileak | `C4_G8a_plus_G1 − C4_ns_all_A` | profile_id | 1772 | 0.986 [0.979, 0.992] | 0.003 [-0.000, 0.006] | 0.008 [0.000, 0.017] | 0.019 [-0.002, 0.043] | 0.017 [0.000, 0.035] |
| B2 | privasis | `G0_F3_A − G0_F3_W` | doc_id | 1410 | 0.807 [0.772, 0.838] | 0.036 [0.010, 0.064] | 0.030 [-0.004, 0.063] | 0.039 [0.001, 0.077] | -0.023 [-0.060, 0.013] |
| B2 | privasis | `G0_F3_W − G0_N1_logreg` | doc_id | 1410 | 0.770 [0.735, 0.802] | -0.138 [-0.174, -0.099] | -0.142 [-0.186, -0.093] | 0.175 [0.108, 0.240] | -0.230 [-0.295, -0.161] |
| B2 | privasis | `G0_F3_W − G0_P2` | doc_id | 1410 | 0.770 [0.735, 0.802] | 0.232 [0.185, 0.278] | 0.159 [0.117, 0.203] | 0.138 [0.072, 0.202] | 0.037 [-0.025, 0.105] |
| B2 | privasis | `G1_dist_margin − G0_F3_A` | doc_id | 1410 | 0.820 [0.784, 0.853] | 0.014 [0.005, 0.023] | 0.006 [-0.009, 0.022] | -0.031 [-0.053, -0.011] | 0.026 [0.007, 0.045] |
| B2 | privasis | `G1_infonce − G0_F3_A` | doc_id | 1410 | 0.805 [0.768, 0.837] | -0.002 [-0.009, 0.005] | -0.001 [-0.017, 0.013] | -0.010 [-0.031, 0.010] | 0.010 [-0.008, 0.028] |
| B2 | privasis | `G1_norm_ctrl − G0_F3_A` | doc_id | 1410 | 0.802 [0.768, 0.834] | -0.005 [-0.020, 0.014] | -0.006 [-0.030, 0.020] | -0.019 [-0.051, 0.010] | 0.033 [0.005, 0.063] |
| B2 | privasis | `G2_segment − G2_anchor_ctrl` | doc_id | 1410 | 0.811 [0.774, 0.845] | 0.004 [-0.005, 0.013] | 0.010 [-0.004, 0.024] | 0.011 [-0.012, 0.038] | -0.015 [-0.036, 0.004] |
| B2 | privasis | `G2_midpoint − G2_anchor_ctrl` | doc_id | 1410 | 0.801 [0.766, 0.833] | -0.006 [-0.016, 0.006] | -0.011 [-0.028, 0.007] | -0.002 [-0.020, 0.016] | -0.003 [-0.021, 0.016] |
| B2 | privasis | `G3_diag_gauss_W − G3_cap_ctrl_W` | doc_id | 1410 | 0.776 [0.742, 0.807] | 0.006 [-0.009, 0.021] | 0.032 [0.011, 0.055] | 0.038 [-0.012, 0.091] | -0.013 [-0.053, 0.027] |
| B2 | privasis | `G3_diag_gauss_W − G0_F3_W` | doc_id | 1410 | 0.776 [0.742, 0.807] | 0.006 [-0.009, 0.021] | 0.031 [0.008, 0.053] | 0.036 [-0.015, 0.088] | -0.011 [-0.051, 0.027] |
| B2 | privasis | `G3_diag_gauss_A − G0_F3_A` | doc_id | 1410 | 0.811 [0.775, 0.844] | 0.004 [-0.017, 0.027] | 0.008 [-0.017, 0.034] | -0.033 [-0.073, 0.010] | 0.047 [0.010, 0.086] |
| B2 | privasis | `G4_rel_disp − G0_F3_A` | doc_id | 1410 | 0.808 [0.775, 0.838] | 0.002 [-0.013, 0.014] | -0.007 [-0.023, 0.010] | -0.038 [-0.060, -0.015] | 0.032 [0.010, 0.054] |
| B2 | privasis | `G5_vc − G0_F3_W` | doc_id | 1410 | 0.775 [0.740, 0.806] | 0.004 [-0.002, 0.010] | -0.000 [-0.015, 0.014] | 0.000 [-0.011, 0.011] | 0.005 [-0.005, 0.016] |
| B2 | privasis | `G5_moment − G0_F3_W` | doc_id | 1410 | 0.774 [0.740, 0.806] | 0.004 [-0.002, 0.011] | -0.001 [-0.015, 0.014] | 0.002 [-0.010, 0.015] | 0.004 [-0.007, 0.014] |
| B2 | privasis | `G5_rp_gauss − G0_F3_W` | doc_id | 1410 | 0.771 [0.736, 0.802] | 0.000 [-0.002, 0.002] | -0.000 [-0.006, 0.005] | -0.005 [-0.012, 0.002] | 0.006 [0.001, 0.011] |
| B2 | privasis | `G6_all − G6_bce_aug_ctrl` | doc_id | 1410 | 0.773 [0.737, 0.805] | -0.005 [-0.012, 0.000] | 0.009 [-0.006, 0.024] | 0.012 [-0.005, 0.028] | -0.010 [-0.023, 0.004] |
| B2 | privasis | `G6_flip − G6_bce_aug_ctrl` | doc_id | 1410 | 0.770 [0.733, 0.804] | -0.008 [-0.015, -0.002] | -0.000 [-0.017, 0.015] | 0.015 [-0.008, 0.037] | -0.020 [-0.036, -0.004] |
| B2 | privasis | `G6_inv − G6_bce_aug_ctrl` | doc_id | 1410 | 0.771 [0.735, 0.804] | -0.007 [-0.016, 0.001] | -0.007 [-0.019, 0.004] | -0.006 [-0.019, 0.006] | -0.002 [-0.013, 0.010] |
| B2 | privasis | `G6_sel − G6_bce_aug_ctrl` | doc_id | 1410 | 0.779 [0.744, 0.810] | 0.000 [-0.001, 0.001] | 0.005 [-0.002, 0.013] | 0.010 [-0.001, 0.022] | -0.008 [-0.016, 0.001] |
| B2 | privasis | `G8a_ns_all − G0_F3_W` | doc_id | 1410 | 0.763 [0.725, 0.796] | -0.007 [-0.024, 0.008] | 0.003 [-0.022, 0.027] | -0.029 [-0.062, 0.003] | 0.006 [-0.015, 0.027] |
| B2 | privasis | `G8b_late_fusion − G0_F3_W` | doc_id | 1410 | 0.918 [0.886, 0.944] | 0.148 [0.113, 0.180] | 0.148 [0.100, 0.191] | -0.170 [-0.232, -0.106] | 0.232 [0.167, 0.294] |
| B2 | privasis | `G8b_late_fusion − G0_N1_logreg` | doc_id | 1410 | 0.918 [0.886, 0.944] | 0.010 [0.006, 0.015] | 0.006 [-0.002, 0.014] | 0.005 [-0.004, 0.014] | 0.002 [-0.005, 0.009] |
| B2 | privasis | `C1_G1_plus_G6 − C1_ctrl_bce_app` | doc_id | 1410 | 0.815 [0.779, 0.849] | 0.005 [-0.001, 0.012] | 0.000 [-0.012, 0.012] | -0.003 [-0.019, 0.011] | -0.001 [-0.015, 0.012] |
| B2 | privasis | `C2_G2_plus_G5 − G2_anchor_ctrl` | doc_id | 1410 | 0.807 [0.773, 0.839] | 0.001 [-0.005, 0.006] | 0.006 [-0.004, 0.016] | 0.023 [0.005, 0.044] | -0.016 [-0.035, -0.001] |
| B2 | privasis | `C3_G3_plus_G6inv − G6_bce_aug_ctrl` | doc_id | 1410 | 0.783 [0.750, 0.813] | 0.004 [-0.009, 0.019] | 0.017 [0.001, 0.034] | -0.013 [-0.052, 0.026] | 0.022 [-0.011, 0.056] |
| B2 | privasis | `C4_G8a_plus_G1 − C4_ns_all_A` | doc_id | 1410 | 0.789 [0.749, 0.825] | -0.001 [-0.006, 0.002] | -0.006 [-0.014, 0.001] | -0.005 [-0.019, 0.009] | -0.001 [-0.011, 0.009] |

## 12. T12 — Resources, Artifact Index, Run Status, and Resource-Release Status

### T12a. GPU Extraction & Compute Inventory (`resource_metrics.csv`)

| Backbone | Dataset | Stage | Forward Passes / Batches | Elapsed (s) | Peak GPU Mem (GB) | Details |
|---|---|---|---:|---:|---:|---|
| B1 | quasileak | `extract_ml_scopes` | 1 | 1.7 | 20.726 | `{"n_scopes": 27}` |
| B1 | quasileak | `extract_ns_all` | 1447 | 74.91 | 20.726 | `{"n_units": 20682, "n_valid": 20682, "n_trunc_docs": 0, "n_trunc_units": 0}` |
| B1 | quasileak | `extract_tokens` | 1448 | 72.36 | 20.726 | `{"n_uniq_units": 2926, "unit_mean_len": 9.39, "n_unit_trunc": 0, "n_uniq_scopes": 9, "scope_mean_len": 1.33, "n_scope_trunc": 0}` |
| B1 | quasileak | `extract_cf_panel` | 260 | 54.31 | 20.726 | `{"n_docs": 100, "n_variants": 7}` |
| B1 | privasis | `extract_ml_scopes` | 160 | 44.2 | 20.726 | `{"n_scopes": 7662}` |
| B1 | privasis | `extract_ns_all` | 574 | 45.5 | 20.726 | `{"n_units": 2826, "n_valid": 2820, "n_trunc_docs": 9, "n_trunc_units": 6}` |
| B1 | privasis | `extract_tokens` | 347 | 35.77 | 20.726 | `{"n_uniq_units": 1413, "unit_mean_len": 10.69, "n_unit_trunc": 44, "n_uniq_scopes": 2554, "scope_mean_len": 14.01, "n_scope_trunc": 1399}` |
| B1 | privasis | `extract_cf_panel` | 316 | 120.08 | 20.726 | `{"n_docs": 100, "n_variants": 7}` |
| B2 | quasileak | `extract_ml_scopes` | 1 | 0.88 | 29.036 | `{"n_scopes": 27}` |
| B2 | quasileak | `extract_ns_all` | 1447 | 115.81 | 29.036 | `{"n_units": 20682, "n_valid": 20682, "n_trunc_docs": 0, "n_trunc_units": 0}` |
| B2 | quasileak | `extract_tokens` | 1448 | 111.8 | 29.036 | `{"n_uniq_units": 2926, "unit_mean_len": 9.12, "n_unit_trunc": 0, "n_uniq_scopes": 9, "scope_mean_len": 1.33, "n_scope_trunc": 0}` |
| B2 | quasileak | `extract_cf_panel` | 260 | 84.73 | 29.036 | `{"n_docs": 100, "n_variants": 7}` |
| B2 | privasis | `extract_ml_scopes` | 160 | 64.93 | 29.036 | `{"n_scopes": 7662}` |
| B2 | privasis | `extract_ns_all` | 574 | 63.7 | 29.036 | `{"n_units": 2826, "n_valid": 2821, "n_trunc_docs": 8, "n_trunc_units": 5}` |
| B2 | privasis | `extract_tokens` | 347 | 52.2 | 29.036 | `{"n_uniq_units": 1413, "unit_mean_len": 8.77, "n_unit_trunc": 25, "n_uniq_scopes": 2554, "scope_mean_len": 13.48, "n_scope_trunc": 1195}` |
| B2 | privasis | `extract_cf_panel` | 316 | 154.56 | 29.036 | `{"n_docs": 100, "n_variants": 7}` |

### T12b. Artifact Index & Run Status

| Artifact Path | Status | Bytes |
|---|---|---:|
| `configs/w20_manifest.yaml` | PRESENT | 2742 |
| `reports/week20_data/asset_inventory.json` | PRESENT | 3075 |
| `reports/week20_data/split_manifest.json` | PRESENT | 3566 |
| `reports/week20_data/coverage_audit.json` | PRESENT | 5880 |
| `reports/week20_data/reproduction_audit.json` | PRESENT | 2797 |
| `reports/week20_data/f3_scorepath_audit.jsonl` | PRESENT | 5288 |
| `reports/week20_data/smoke_tests.json` | PRESENT | 830 |
| `reports/week20_data/headroom_probe_metrics.csv` | PRESENT | 110248 |
| `reports/week20_data/geometry_screen_metrics.csv` | PRESENT | 128626 |
| `reports/week20_data/training_curves.csv` | PRESENT | 28166 |
| `reports/week20_data/counterfactual_train_manifest.jsonl` | PRESENT | 2944 |
| `reports/week20_data/transfer_metrics.csv` | PRESENT | 16738 |
| `reports/week20_data/counterfactual_metrics.csv` | PRESENT | 24017 |
| `reports/week20_data/posttraining_probe_metrics.csv` | PRESENT | 40090 |
| `reports/week20_data/geometry_diagnostics.csv` | PRESENT | 27013 |
| `reports/week20_data/combination_metrics.csv` | PRESENT | 27280 |
| `reports/week20_data/bootstrap_deltas.csv` | PRESENT | 21123 |
| `reports/week20_data/resource_metrics.csv` | PRESENT | 1983 |
| `reports/week20_data/e5_plot_data.json` | PRESENT | 3612726 |
| `reports/week20_data/run_status.json` | PRESENT | 383 |
| `reports/week20_data/w20_summary.json` | PRESENT | 725 |
| `reports/week20_data/figures/fig1_probe_headroom.png` | GENERATED | 123876 |
| `reports/week20_data/figures/fig2_regular_vs_unseen.png` | GENERATED | 141352 |
| `reports/week20_data/figures/fig3_p1_p4_screen.png` | GENERATED | 143135 |
| `reports/week20_data/figures/fig4_distance_distributions.png` | GENERATED | 130106 |
| `reports/week20_data/figures/fig5_covariance_spectra.png` | GENERATED | 371904 |
| `reports/week20_data/figures/fig6_counterfactual_responses.png` | GENERATED | 146074 |
| `reports/week20_data/figures/fig7_anchor_gaussian_diagnostics.png` | GENERATED | 178053 |

- **Run status summary (`run_status.json`):** `E0_audit=COMPLETED`, `GPU_extraction_B1_B2=COMPLETED`, `E1_headroom_Q0_Q6=COMPLETED`, `E3_geometry_screen_G0_G8=COMPLETED`, `E4_combinations_C1_C4=COMPLETED`, `E5_postprobes_geometry_bootstrap=COMPLETED`, `strict_policy_text_excl_quasileak=UNSUPPORTED_SPLIT`, `NS_pair_optional=NOT_RUN_BUDGET`, `distillation_optional=NOT_RUN_BUDGET`.
- **Execution environment:** Pod `quangch1` on `ubuntu-sv16` (`2× NVIDIA L40S 48 GB`, `Python 3.12.3`, `PyTorch 2.13.0+cu130`).
- **Resource-release status:** Pod `quangch1` deleted from namespace `default` on `ai-infer-factory` after syncing all Week 20 artifacts to the local workspace (`kubectl get pod quangch1` returned `NotFound`; `0` GPUs held).
