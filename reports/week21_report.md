# Week 21 Measurement Record

## Protocol and Execution Scope
- Protocol file: `configs/w21_protocol.yaml` (`None`)
- Environment: Python `3.12.3`, PyTorch `2.13.0+cu130`, Transformers `5.14.1`, NumPy `2.2.6`, GPUs: `NVIDIA L40S, NVIDIA L40S`
- Untouched external holdout status: `NONE_AVAILABLE_REUSED_DIAGNOSTIC_TEST`
- Weights: frozen, `eval()`, `torch.no_grad()`, `bfloat16` forward passes, `float32`/`float64` metric computation, zero `generate()`, zero external API calls.
- Bootstrap specification: paired cluster bootstrap (`n_boot=2000`, `seed=21`), clustered by `profile_id` (QuasiLeak) and `doc_id` (Privasis).

## T1. Assets, Model Versions, Splits, Scope Audit, Truncation, Reproduction and Smoke Audit
### T1a. Backbones and Datasets
| Backbone | Repo ID | Revision | D | Layers | Primary | Compact | Tokenizer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | nvidia/Privasis-Cleaner-4B | 187da88f | 2560 | 36 | L23 | [9, 23, 31] | Qwen2Tokenizer |
| B2 | meta-llama/Llama-3.1-8B-Instruct | 0e9e39f2 | 4096 | 32 | L16 | [8, 16, 27] | PreTrainedTokenizerFast |

| Dataset | Frozen File | SHA256[:16] | Hash OK | Split Counts | Class Support |
| --- | --- | --- | --- | --- | --- |
| quasileak | data/w15/prepared/quasileak_shift.jsonl | 40d3df0e9dfa4c29 | True | tr=1641 va=399 te=886 (1772 arms) | P=674 / N=1098 (strict_HK=936, neutral=836) |
| privasis | data/w15/prepared/privasis_zero.jsonl | 7bee22ae48c96226 | True | docs=293, paired_units=1410 (5-fold CV) | P=914 / N=496 |

### T1b. Deep Scope Audit, Truncation, Smoke Tests and W20 Reproduction
| Dataset | Uniq Scopes | Occ | Action KW | Action Frac | Compound | Negation | Quoted | Audited Clean Frac |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| quasileak | 8 | 6736 | 0 | 0.0000 | 0 | 0 | 0 | 1.0000 |
| privasis | 2553 | 2756 | 259 | 0.0940 | 149 | 34 | 2447 | 0.9060 |

| Backbone | Dataset | Uniq Units | Max U Toks | W20 U Trunc | W21 U Trunc | Uniq Scopes | Max S Toks | W20 S Trunc | W21 S Trunc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | 2926 | 32 | 0 | 0 | 9 | 3 | 0 | 0 |
| B1 | privasis | 1413 | 64 | 44 | 0 | 2554 | 264 | 1399 | 2 |
| B2 | quasileak | 2926 | 24 | 0 | 0 | 9 | 3 | 0 | 0 |
| B2 | privasis | 1413 | 56 | 25 | 0 | 2554 | 263 | 1195 | 1 |

- Smoke tests: `all_passed=True` (hand fixture=True, multi-span=True; N0 cross-arm diff=0.0 across all 4 cells; N2 cross-arm median rel L2=0.0 across all 4 cells).
- W20 reproduction: `30/30` checks within tolerance (`deterministic_tol=0.002`).
| Check ID | Det | W21 AUROC | W20 Ref | Abs Diff | Within Tol | n |
| --- | --- | --- | --- | --- | --- | --- |
| B1_quasileak_Q1_logreg_N0 | True | 0.572500 | 0.572500 | 0.000000 | True | 1772 |
| B1_quasileak_Q1_logreg_N1 | True | 0.810082 | 0.810082 | 0.000000 | True | 1772 |
| B1_quasileak_Q0_cos_full | True | 0.686992 | 0.686992 | 0.000000 | True | 1772 |
| B1_quasileak_Q4_bilinear_full_W | False | 0.960865 | 0.960865 | 0.000000 | True | 1772 |
| B1_quasileak_Q4_bilinear_full_A | False | 0.965211 | 0.965211 | 0.000000 | True | 1772 |
| B1_quasileak_Q2_bilinear_W | False | 0.945413 | 0.945413 | 0.000000 | True | 1772 |
| B1_quasileak_Q2_bilinear_A | False | 0.964684 | 0.964683 | 0.000001 | True | 1772 |
| B1_quasileak_unseen_strict_doc_F3_A | False | 0.520498 | 0.520507 | 0.000009 | True | 1772 |
| B1_privasis_Q1_logreg_N0 | True | 0.496035 | 0.496035 | 0.000000 | True | 1410 |
| B1_privasis_Q1_logreg_N1 | True | 0.993215 | 0.993215 | 0.000000 | True | 1410 |
| B1_privasis_Q0_cos_W | True | 0.947475 | 0.947475 | 0.000000 | True | 1410 |
| B1_privasis_Q4_bilinear_full_W | False | 0.802670 | 0.802670 | 0.000000 | True | 1410 |
| B1_privasis_Q4_bilinear_full_A | False | 0.886301 | 0.886301 | 0.000000 | True | 1410 |
| B1_privasis_Q2_bilinear_W | False | 0.761877 | 0.761885 | 0.000008 | True | 1410 |
| B1_privasis_Q2_bilinear_A | False | 0.772384 | 0.772388 | 0.000004 | True | 1410 |
| B2_quasileak_Q1_logreg_N0 | True | 0.579851 | 0.579851 | 0.000000 | True | 1772 |
| B2_quasileak_Q1_logreg_N1 | True | 0.671757 | 0.671757 | 0.000000 | True | 1772 |
| B2_quasileak_Q0_cos_full | True | 0.745891 | 0.745891 | 0.000000 | True | 1772 |
| B2_quasileak_Q4_bilinear_full_W | False | 0.959704 | 0.959704 | 0.000000 | True | 1772 |
| B2_quasileak_Q4_bilinear_full_A | False | 0.966354 | 0.966354 | 0.000000 | True | 1772 |
| B2_quasileak_Q2_bilinear_W | False | 0.966071 | 0.966071 | 0.000000 | True | 1772 |
| B2_quasileak_Q2_bilinear_A | False | 0.977627 | 0.977628 | 0.000001 | True | 1772 |
| B2_quasileak_unseen_strict_doc_F3_A | False | 0.529345 | 0.530642 | 0.001298 | True | 1772 |
| B2_privasis_Q1_logreg_N0 | True | 0.503480 | 0.503480 | 0.000000 | True | 1410 |
| B2_privasis_Q1_logreg_N1 | True | 0.907977 | 0.907977 | 0.000000 | True | 1410 |
| B2_privasis_Q0_cos_W | True | 0.957721 | 0.957721 | 0.000000 | True | 1410 |
| B2_privasis_Q4_bilinear_full_W | False | 0.821712 | 0.821712 | 0.000000 | True | 1410 |
| B2_privasis_Q4_bilinear_full_A | False | 0.883677 | 0.883677 | 0.000000 | True | 1410 |
| B2_privasis_Q2_bilinear_W | False | 0.769968 | 0.769966 | 0.000001 | True | 1410 |
| B2_privasis_Q2_bilinear_A | False | 0.790526 | 0.790523 | 0.000003 | True | 1410 |

## T2. Matched Cosine, Compression, Normalization Sweep and Pair Geometry (E1.1)
| BB | Dataset | Arm | k_act | Centering | Dec AUROC | Macro-F1 | WP AUROC | App AUROC | Top-1 | MRR | EVR | ρ vs R1 | Cos Gap | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | R1_raw_cos_val_temp | 2560 | none | 0.6832 | 0.6280 | 0.5668 | 0.5004 | 0.1275 | 0.3478 | 1.000 | 1.000 | 0.0001 | 1772 |
| B1 | quasileak | R1_raw_cos_fixed_t5 | 2560 | none | 0.6832 | 0.6280 | 0.5668 | 0.5004 | 0.1275 | 0.3478 | 1.000 | 1.000 | 0.0001 | 1772 |
| B1 | quasileak | R0_hist_Q0_cos | 2560 | separate_zscore_modality | 0.6870 | 0.6332 | 0.5402 | 0.5644 | 0.1670 | 0.3860 | 1.000 | 0.010 | 0.0045 | 1772 |
| B1 | quasileak | R2_shared_center_bal | 2560 | shared_balanced_50_50 | 0.6820 | 0.6270 | 0.5579 | 0.5049 | 0.1275 | 0.3404 | 1.000 | 0.040 | 0.0000 | 1772 |
| B1 | quasileak | R2_shared_center_unw | 2560 | shared_unweighted | 0.6872 | 0.6270 | 0.5727 | 0.5005 | 0.1840 | 0.4063 | 1.000 | 0.143 | 0.0000 | 1772 |
| B1 | quasileak | R3_shared_pca_64 | 64 | shared_bal_50_50 | 0.6820 | 0.6270 | 0.5565 | 0.5059 | 0.1275 | 0.3405 | 1.000 | 0.047 | 0.0000 | 1772 |
| B1 | quasileak | R3_shared_pca_128 | 128 | shared_bal_50_50 | 0.6820 | 0.6270 | 0.5609 | 0.5058 | 0.1275 | 0.3405 | 1.000 | 0.045 | 0.0000 | 1772 |
| B1 | quasileak | R3_shared_pca_256 | 256 | shared_bal_50_50 | 0.6820 | 0.6270 | 0.5572 | 0.5057 | 0.1275 | 0.3405 | 1.000 | 0.044 | 0.0000 | 1772 |
| B1 | quasileak | R3_shared_pca_512 | 512 | shared_bal_50_50 | 0.6820 | 0.6270 | 0.5572 | 0.5055 | 0.1275 | 0.3406 | 1.000 | 0.042 | 0.0000 | 1772 |
| B1 | quasileak | R3_shared_pca_full_rank | 1648 | shared_bal_50_50 | 0.6820 | 0.6270 | 0.5579 | 0.5052 | 0.1275 | 0.3406 | 1.000 | 0.040 | 0.0000 | 1772 |
| B1 | quasileak | R3_pca256_residual_cos | 2304 | shared_bal_50_50 | 0.6799 | 0.6098 | 0.4879 | 0.4960 | 0.1309 | 0.3427 | — | -0.007 | -0.0004 | 1772 |
| B1 | quasileak | R3_pca256_residual_logreg_N0 | 2304 | shared_bal_50_50 | 0.5034 | 0.4916 | 0.5027 | — | — | — | — | — | — | 1772 |
| B1 | quasileak | R4_shared_rand_64 | 64 | none | 0.6796 | 0.6235 | 0.4692 | 0.5001 | 0.1366 | 0.3450 | 0.019 | 0.454 | 0.0000 | 1772 |
| B1 | quasileak | R4_shared_rand_128 | 128 | none | 0.6801 | 0.6270 | 0.5148 | 0.5001 | 0.1275 | 0.3360 | 0.057 | 0.670 | 0.0000 | 1772 |
| B1 | quasileak | R4_shared_rand_256 | 256 | none | 0.6830 | 0.6270 | 0.5424 | 0.5003 | 0.1275 | 0.3499 | 0.092 | 0.791 | 0.0001 | 1772 |
| B1 | quasileak | R4_shared_rand_256_centered | 256 | shared_bal_50_50 | 0.6823 | 0.6270 | 0.5727 | 0.5056 | 0.1275 | 0.3464 | 0.092 | 0.036 | 0.0000 | 1772 |
| B1 | quasileak | R4_shared_rand_512 | 512 | none | 0.6833 | 0.6263 | 0.5831 | 0.5003 | 0.1275 | 0.3501 | 0.208 | 0.879 | 0.0001 | 1772 |
| B1 | quasileak | R5_hist_sep_pca_64 | 7 | separate_zscore_modality | 0.6815 | 0.6226 | 0.5229 | 0.5279 | 0.1670 | 0.3702 | — | 0.002 | 0.0463 | 1772 |
| B1 | quasileak | R5_hist_sep_pca_256 | 7 | separate_zscore_modality | 0.6815 | 0.6226 | 0.5229 | 0.5279 | 0.1670 | 0.3702 | — | 0.002 | 0.0463 | 1772 |
| B1 | quasileak | R5_hist_sep_pca_full | 2560 | separate_zscore_modality | 0.6870 | 0.6332 | 0.5402 | 0.5644 | 0.1670 | 0.3860 | — | 0.010 | 0.0045 | 1772 |
| B1 | quasileak | R6_shared_orth_rot | 2560 | none | 0.6832 | 0.6280 | 0.5668 | 0.5004 | 0.1275 | 0.3478 | 1.000 | 1.000 | 0.0001 | 1772 |
| B1 | privasis | R1_raw_cos_val_temp | 2560 | none | 0.7853 | 0.7164 | 0.8603 | 0.5299 | 0.2220 | 0.4538 | 1.000 | 1.000 | 0.0149 | 1410 |
| B1 | privasis | R1_raw_cos_fixed_t5 | 2560 | none | 0.7832 | 0.7169 | 0.8625 | 0.5488 | 0.2220 | 0.4538 | 1.000 | 1.000 | 0.0149 | 1410 |
| B1 | privasis | R0_hist_Q0_cos | 2560 | separate_zscore_modality | 0.9475 | 0.8727 | 0.9243 | 0.8101 | 0.7362 | 0.8409 | 1.000 | 0.066 | 0.2224 | 1410 |
| B1 | privasis | R2_shared_center_bal | 2560 | shared_balanced_50_50 | 0.7401 | 0.6865 | 0.7739 | 0.4837 | 0.1574 | 0.4000 | 1.000 | 0.161 | -0.0911 | 1410 |
| B1 | privasis | R2_shared_center_unw | 2560 | shared_unweighted | 0.7226 | 0.6384 | 0.8084 | 0.4916 | 0.1468 | 0.3832 | 1.000 | 0.146 | -0.1024 | 1410 |
| B1 | privasis | R3_shared_pca_64 | 64 | shared_bal_50_50 | 0.7430 | 0.6896 | 0.7401 | 0.4812 | 0.1582 | 0.4008 | 0.997 | 0.137 | -0.0934 | 1410 |
| B1 | privasis | R3_shared_pca_128 | 128 | shared_bal_50_50 | 0.7457 | 0.6973 | 0.7538 | 0.4833 | 0.1582 | 0.4015 | 0.998 | 0.143 | -0.0930 | 1410 |
| B1 | privasis | R3_shared_pca_256 | 256 | shared_bal_50_50 | 0.7407 | 0.6881 | 0.7537 | 0.4837 | 0.1582 | 0.4012 | 0.999 | 0.151 | -0.0925 | 1410 |
| B1 | privasis | R3_shared_pca_512 | 512 | shared_bal_50_50 | 0.7404 | 0.6870 | 0.7664 | 0.4840 | 0.1582 | 0.4010 | 1.000 | 0.156 | -0.0920 | 1410 |
| B1 | privasis | R3_shared_pca_full_rank | 2306 | shared_bal_50_50 | 0.7401 | 0.6865 | 0.7738 | 0.4838 | 0.1574 | 0.4000 | 1.000 | 0.161 | -0.0911 | 1410 |
| B1 | privasis | R3_pca256_residual_cos | 2304 | shared_bal_50_50 | 0.9448 | 0.8654 | 0.9085 | 0.8099 | 0.7433 | 0.8427 | — | 0.075 | 0.1928 | 1410 |
| B1 | privasis | R3_pca256_residual_logreg_N0 | 2304 | shared_bal_50_50 | 0.5196 | 0.5179 | 0.5405 | — | — | — | — | — | — | 1410 |
| B1 | privasis | R4_shared_rand_64 | 64 | none | 0.7844 | 0.7239 | 0.7893 | 0.5160 | 0.2241 | 0.4558 | 0.024 | 0.558 | 0.0105 | 1410 |
| B1 | privasis | R4_shared_rand_128 | 128 | none | 0.7843 | 0.7253 | 0.8172 | 0.5339 | 0.2234 | 0.4575 | 0.049 | 0.711 | 0.0197 | 1410 |
| B1 | privasis | R4_shared_rand_256 | 256 | none | 0.7867 | 0.7244 | 0.8406 | 0.5358 | 0.2191 | 0.4516 | 0.097 | 0.874 | 0.0103 | 1410 |
| B1 | privasis | R4_shared_rand_256_centered | 256 | shared_bal_50_50 | 0.7450 | 0.6862 | 0.7562 | 0.4610 | 0.1511 | 0.3979 | 0.097 | 0.155 | -0.0907 | 1410 |
| B1 | privasis | R4_shared_rand_512 | 512 | none | 0.7850 | 0.7126 | 0.8522 | 0.5302 | 0.2227 | 0.4543 | 0.203 | 0.924 | 0.0115 | 1410 |
| B1 | privasis | R5_hist_sep_pca_64 | 64 | separate_zscore_modality | 0.7689 | 0.7044 | 0.4518 | 0.4817 | 0.1950 | 0.4150 | — | -0.022 | -0.0101 | 1410 |
| B1 | privasis | R5_hist_sep_pca_256 | 256 | separate_zscore_modality | 0.7647 | 0.6961 | 0.4381 | 0.4789 | 0.1872 | 0.4152 | — | -0.020 | -0.0058 | 1410 |
| B1 | privasis | R5_hist_sep_pca_full | 2560 | separate_zscore_modality | 0.9475 | 0.8727 | 0.9243 | 0.8101 | 0.7362 | 0.8409 | — | 0.066 | 0.2224 | 1410 |
| B1 | privasis | R6_shared_orth_rot | 2560 | none | 0.7853 | 0.7164 | 0.8603 | 0.5299 | 0.2220 | 0.4538 | 1.000 | 1.000 | 0.0149 | 1410 |
| B2 | quasileak | R1_raw_cos_val_temp | 4096 | none | 0.6858 | 0.6213 | 0.6778 | 0.5071 | 0.1275 | 0.3898 | 1.000 | 1.000 | 0.0004 | 1772 |
| B2 | quasileak | R1_raw_cos_fixed_t5 | 4096 | none | 0.6858 | 0.6213 | 0.6768 | 0.5071 | 0.1275 | 0.3898 | 1.000 | 1.000 | 0.0004 | 1772 |
| B2 | quasileak | R0_hist_Q0_cos | 4096 | separate_zscore_modality | 0.7459 | 0.6623 | 0.7093 | 0.7130 | 0.3454 | 0.5417 | 1.000 | 0.010 | 0.0189 | 1772 |
| B2 | quasileak | R2_shared_center_bal | 4096 | shared_balanced_50_50 | 0.6863 | 0.6306 | 0.6531 | 0.5568 | 0.1275 | 0.4248 | 1.000 | -0.028 | 0.0001 | 1772 |
| B2 | quasileak | R2_shared_center_unw | 4096 | shared_unweighted | 0.6978 | 0.6304 | 0.6807 | 0.5051 | 0.3589 | 0.5678 | 1.000 | 0.568 | 0.0006 | 1772 |
| B2 | quasileak | R3_shared_pca_64 | 64 | shared_bal_50_50 | 0.6863 | 0.6306 | 0.6516 | 0.5799 | 0.1275 | 0.4245 | 1.000 | 0.021 | 0.0001 | 1772 |
| B2 | quasileak | R3_shared_pca_128 | 128 | shared_bal_50_50 | 0.6863 | 0.6306 | 0.6516 | 0.5764 | 0.1275 | 0.4246 | 1.000 | 0.009 | 0.0001 | 1772 |
| B2 | quasileak | R3_shared_pca_256 | 256 | shared_bal_50_50 | 0.6863 | 0.6306 | 0.6531 | 0.5724 | 0.1275 | 0.4248 | 1.000 | 0.002 | 0.0001 | 1772 |
| B2 | quasileak | R3_shared_pca_512 | 512 | shared_bal_50_50 | 0.6863 | 0.6306 | 0.6531 | 0.5685 | 0.1275 | 0.4248 | 1.000 | -0.006 | 0.0001 | 1772 |
| B2 | quasileak | R3_shared_pca_full_rank | 1648 | shared_bal_50_50 | 0.6863 | 0.6306 | 0.6531 | 0.5625 | 0.1275 | 0.4250 | 1.000 | -0.017 | 0.0001 | 1772 |
| B2 | quasileak | R3_pca256_residual_cos | 3840 | shared_bal_50_50 | 0.6795 | 0.6224 | 0.4980 | 0.4804 | 0.1321 | 0.3378 | — | 0.005 | -0.0018 | 1772 |
| B2 | quasileak | R3_pca256_residual_logreg_N0 | 3840 | shared_bal_50_50 | 0.5051 | 0.5046 | 0.5123 | — | — | — | — | — | — | 1772 |
| B2 | quasileak | R4_shared_rand_64 | 64 | none | 0.6840 | 0.6092 | 0.5819 | 0.5020 | 0.1388 | 0.3628 | 0.016 | 0.057 | 0.0003 | 1772 |
| B2 | quasileak | R4_shared_rand_128 | 128 | none | 0.6855 | 0.6290 | 0.6282 | 0.5026 | 0.1321 | 0.3652 | 0.035 | 0.230 | 0.0005 | 1772 |
| B2 | quasileak | R4_shared_rand_256 | 256 | none | 0.6848 | 0.6164 | 0.6196 | 0.5024 | 0.1275 | 0.3595 | 0.065 | 0.341 | 0.0003 | 1772 |
| B2 | quasileak | R4_shared_rand_256_centered | 256 | shared_bal_50_50 | 0.6839 | 0.6270 | 0.6090 | 0.5512 | 0.1275 | 0.3898 | 0.062 | -0.044 | 0.0001 | 1772 |
| B2 | quasileak | R4_shared_rand_512 | 512 | none | 0.6859 | 0.6188 | 0.6220 | 0.5039 | 0.1275 | 0.3775 | 0.126 | 0.532 | 0.0004 | 1772 |
| B2 | quasileak | R5_hist_sep_pca_64 | 7 | separate_zscore_modality | 0.6850 | 0.6324 | 0.5823 | 0.5852 | 0.1749 | 0.3974 | — | 0.000 | 0.1142 | 1772 |
| B2 | quasileak | R5_hist_sep_pca_256 | 7 | separate_zscore_modality | 0.6850 | 0.6324 | 0.5823 | 0.5852 | 0.1749 | 0.3974 | — | 0.000 | 0.1142 | 1772 |
| B2 | quasileak | R5_hist_sep_pca_full | 4096 | separate_zscore_modality | 0.7459 | 0.6623 | 0.7093 | 0.7130 | 0.3454 | 0.5417 | — | 0.010 | 0.0189 | 1772 |
| B2 | quasileak | R6_shared_orth_rot | 4096 | none | 0.6858 | 0.6213 | 0.6778 | 0.5071 | 0.1275 | 0.3898 | 1.000 | 1.000 | 0.0004 | 1772 |
| B2 | privasis | R1_raw_cos_val_temp | 4096 | none | 0.7918 | 0.7340 | 0.8663 | 0.5459 | 0.2014 | 0.4394 | 1.000 | 1.000 | 0.0177 | 1410 |
| B2 | privasis | R1_raw_cos_fixed_t5 | 4096 | none | 0.7913 | 0.7333 | 0.8702 | 0.5462 | 0.2014 | 0.4394 | 1.000 | 1.000 | 0.0177 | 1410 |
| B2 | privasis | R0_hist_Q0_cos | 4096 | separate_zscore_modality | 0.9577 | 0.8803 | 0.9511 | 0.8041 | 0.7362 | 0.8379 | 1.000 | 0.313 | 0.2435 | 1410 |
| B2 | privasis | R2_shared_center_bal | 4096 | shared_balanced_50_50 | 0.7541 | 0.7075 | 0.8313 | 0.5000 | 0.1674 | 0.4174 | 1.000 | 0.714 | 0.0037 | 1410 |
| B2 | privasis | R2_shared_center_unw | 4096 | shared_unweighted | 0.7481 | 0.7084 | 0.8544 | 0.4912 | 0.1617 | 0.3981 | 1.000 | 0.784 | -0.0453 | 1410 |
| B2 | privasis | R3_shared_pca_64 | 64 | shared_bal_50_50 | 0.7489 | 0.7093 | 0.7706 | 0.4935 | 0.1801 | 0.4299 | 0.969 | 0.714 | 0.0013 | 1410 |
| B2 | privasis | R3_shared_pca_128 | 128 | shared_bal_50_50 | 0.7501 | 0.7105 | 0.7922 | 0.4971 | 0.1745 | 0.4261 | 0.978 | 0.718 | 0.0012 | 1410 |
| B2 | privasis | R3_shared_pca_256 | 256 | shared_bal_50_50 | 0.7498 | 0.7092 | 0.7941 | 0.4969 | 0.1723 | 0.4240 | 0.988 | 0.722 | 0.0014 | 1410 |
| B2 | privasis | R3_shared_pca_512 | 512 | shared_bal_50_50 | 0.7496 | 0.7076 | 0.8135 | 0.4990 | 0.1723 | 0.4227 | 0.995 | 0.725 | 0.0018 | 1410 |
| B2 | privasis | R3_shared_pca_full_rank | 2307 | shared_bal_50_50 | 0.7537 | 0.7075 | 0.8335 | 0.4983 | 0.1674 | 0.4181 | 1.000 | 0.723 | 0.0030 | 1410 |
| B2 | privasis | R3_pca256_residual_cos | 3840 | shared_bal_50_50 | 0.9433 | 0.8419 | 0.9306 | 0.7977 | 0.7433 | 0.8392 | — | 0.307 | 0.1995 | 1410 |
| B2 | privasis | R3_pca256_residual_logreg_N0 | 3840 | shared_bal_50_50 | 0.5033 | 0.4999 | 0.5261 | — | — | — | — | — | — | 1410 |
| B2 | privasis | R4_shared_rand_64 | 64 | none | 0.7876 | 0.7208 | 0.8061 | 0.5372 | 0.2113 | 0.4453 | 0.015 | 0.518 | 0.0196 | 1410 |
| B2 | privasis | R4_shared_rand_128 | 128 | none | 0.7917 | 0.7229 | 0.8559 | 0.5482 | 0.2043 | 0.4381 | 0.032 | 0.635 | 0.0233 | 1410 |
| B2 | privasis | R4_shared_rand_256 | 256 | none | 0.7921 | 0.7233 | 0.8594 | 0.5477 | 0.2085 | 0.4450 | 0.063 | 0.748 | 0.0199 | 1410 |
| B2 | privasis | R4_shared_rand_256_centered | 256 | shared_bal_50_50 | 0.7338 | 0.6973 | 0.8011 | 0.5216 | 0.1709 | 0.4194 | 0.064 | 0.704 | 0.0036 | 1410 |
| B2 | privasis | R4_shared_rand_512 | 512 | none | 0.7923 | 0.7300 | 0.8643 | 0.5425 | 0.2021 | 0.4389 | 0.126 | 0.822 | 0.0176 | 1410 |
| B2 | privasis | R5_hist_sep_pca_64 | 64 | separate_zscore_modality | 0.7637 | 0.6899 | 0.5133 | 0.5008 | 0.2064 | 0.4251 | — | -0.019 | 0.0000 | 1410 |
| B2 | privasis | R5_hist_sep_pca_256 | 256 | separate_zscore_modality | 0.7706 | 0.6943 | 0.5077 | 0.5099 | 0.2113 | 0.4308 | — | 0.017 | 0.0022 | 1410 |
| B2 | privasis | R5_hist_sep_pca_full | 4096 | separate_zscore_modality | 0.9577 | 0.8803 | 0.9511 | 0.8041 | 0.7362 | 0.8379 | — | 0.313 | 0.2435 | 1410 |
| B2 | privasis | R6_shared_orth_rot | 4096 | none | 0.7918 | 0.7340 | 0.8663 | 0.5459 | 0.2014 | 0.4394 | 1.000 | 1.000 | 0.0177 | 1410 |

### T2b. Compact Early/Late Layer Replication and Audited Action-Free Scope Subset
| BB | Dataset | Layer | Subset | Arm | Dec AUROC | App AUROC | Top-1 | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | L9 | all_parsed | R1_raw_cos_val_temp | 0.6835 | 0.5005 | 0.1275 | 1772 |
| B1 | quasileak | L9 | all_parsed | R3_shared_pca_256 | 0.6817 | 0.5099 | 0.1275 | 1772 |
| B1 | quasileak | L31 | all_parsed | R1_raw_cos_val_temp | 0.6831 | 0.5005 | 0.1275 | 1772 |
| B1 | quasileak | L31 | all_parsed | R3_shared_pca_256 | 0.6825 | 0.5190 | 0.1275 | 1772 |
| B1 | privasis | L23 | audited_action_free | R1_raw_cos_val_temp | 0.7917 | 0.5052 | 0.2482 | 1092 |
| B1 | privasis | L23 | audited_action_free | R3_shared_pca_256 | 0.7606 | 0.5120 | 0.1859 | 1092 |
| B1 | privasis | L9 | all_parsed | R1_raw_cos_val_temp | 0.7847 | 0.5231 | 0.1993 | 1410 |
| B1 | privasis | L9 | all_parsed | R3_shared_pca_256 | 0.7341 | 0.5094 | 0.1617 | 1410 |
| B1 | privasis | L31 | all_parsed | R1_raw_cos_val_temp | 0.8107 | 0.5201 | 0.3270 | 1410 |
| B1 | privasis | L31 | all_parsed | R3_shared_pca_256 | 0.7423 | 0.4818 | 0.1610 | 1410 |
| B2 | quasileak | L8 | all_parsed | R1_raw_cos_val_temp | 0.6884 | 0.5071 | 0.1275 | 1772 |
| B2 | quasileak | L8 | all_parsed | R3_shared_pca_256 | 0.6878 | 0.5982 | 0.1275 | 1772 |
| B2 | quasileak | L27 | all_parsed | R1_raw_cos_val_temp | 0.6841 | 0.5126 | 0.1275 | 1772 |
| B2 | quasileak | L27 | all_parsed | R3_shared_pca_256 | 0.6846 | 0.5511 | 0.1275 | 1772 |
| B2 | privasis | L16 | audited_action_free | R1_raw_cos_val_temp | 0.7989 | 0.5522 | 0.2216 | 1092 |
| B2 | privasis | L16 | audited_action_free | R3_shared_pca_256 | 0.7727 | 0.5117 | 0.2005 | 1092 |
| B2 | privasis | L8 | all_parsed | R1_raw_cos_val_temp | 0.7930 | 0.5898 | 0.2191 | 1410 |
| B2 | privasis | L8 | all_parsed | R3_shared_pca_256 | 0.7407 | 0.4842 | 0.1631 | 1410 |
| B2 | privasis | L27 | all_parsed | R1_raw_cos_val_temp | 0.7847 | 0.5153 | 0.2135 | 1410 |
| B2 | privasis | L27 | all_parsed | R3_shared_pca_256 | 0.7600 | 0.5217 | 0.1901 | 1410 |

![Figure 1](week21_data/figures/fig1_auroc_vs_width.png)
*Figure 1: Decision and applicability AUROC versus retained width `k_actual` (log2 scale) at primary layers for `R3_shared_pca`, `R4_shared_rand`, `R5_hist_sep_pca`, with horizontal reference lines for `R1_raw_cos_val_temp` and `R0_hist_Q0_cos`.*

## T3. Pooling, Token-Level Interaction, Common Coverage and Strata (E1.2)
| BB | Dataset | Panel | Coverage | Arm | Sup | Dec AUROC | Macro-F1 | App AUROC | Top-1 | MRR | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | pure_pooling | all_valid | P0_hist_w18_w20 | W | 0.6832 | 0.6280 | 0.5004 | 0.1275 | 0.3478 | 1772 |
| B1 | quasileak | pure_pooling | common_untruncated_in_w20 | P0_hist_w18_w20 | W | 0.6832 | 0.6280 | 0.5004 | 0.1275 | 0.3478 | 1772 |
| B1 | quasileak | pure_pooling | all_valid | P1_mean | W | 0.6830 | 0.6270 | 0.5005 | 0.1275 | 0.3476 | 1772 |
| B1 | quasileak | pure_pooling | common_untruncated_in_w20 | P1_mean | W | 0.6830 | 0.6270 | 0.5005 | 0.1275 | 0.3476 | 1772 |
| B1 | quasileak | pure_pooling | all_valid | P2_last | W | 0.6828 | 0.6257 | 0.5073 | 0.1321 | 0.3532 | 1772 |
| B1 | quasileak | pure_pooling | common_untruncated_in_w20 | P2_last | W | 0.6828 | 0.6257 | 0.5073 | 0.1321 | 0.3532 | 1772 |
| B1 | quasileak | pure_pooling | all_valid | P3_first | W | 0.6824 | 0.6270 | 0.5002 | 0.1400 | 0.3645 | 1772 |
| B1 | quasileak | pure_pooling | common_untruncated_in_w20 | P3_first | W | 0.6824 | 0.6270 | 0.5002 | 0.1400 | 0.3645 | 1772 |
| B1 | quasileak | pure_pooling | all_valid | P4_norm_mean | W | 0.6823 | 0.6275 | 0.5077 | 0.1275 | 0.3451 | 1772 |
| B1 | quasileak | pure_pooling | common_untruncated_in_w20 | P4_norm_mean | W | 0.6823 | 0.6275 | 0.5077 | 0.1275 | 0.3451 | 1772 |
| B1 | quasileak | token_interaction | all_valid | P5_all_pair_mean_cos | W | 0.6818 | 0.6255 | 0.5092 | 0.1298 | 0.3477 | 1772 |
| B1 | quasileak | token_interaction | common_untruncated_in_w20 | P5_all_pair_mean_cos | W | 0.6818 | 0.6255 | 0.5092 | 0.1298 | 0.3477 | 1772 |
| B1 | quasileak | token_interaction | all_valid | P6_bidir_mean_max_cos | W | 0.6823 | 0.6268 | 0.5102 | 0.1287 | 0.3496 | 1772 |
| B1 | quasileak | token_interaction | common_untruncated_in_w20 | P6_bidir_mean_max_cos | W | 0.6823 | 0.6268 | 0.5102 | 0.1287 | 0.3496 | 1772 |
| B1 | quasileak | learned_token_64d | w20_trunc | P7_Q6_mean_ctrl_W_w20_trunc | W | 0.9635 | 0.9189 | 0.9648 | 0.8499 | 0.9114 | 1772 |
| B1 | quasileak | learned_token_64d | w20_trunc | P7_Q6_mean_ctrl_A_w20_trunc | A | 0.9703 | 0.9310 | 0.9677 | 0.8631 | 0.9205 | 1772 |
| B1 | quasileak | learned_token_64d | w20_trunc | P7_Q6_max_cos_W_w20_trunc | W | 0.9504 | 0.8858 | 0.9703 | 0.8446 | 0.9088 | 1772 |
| B1 | quasileak | learned_token_64d | w20_trunc | P7_Q6_max_cos_A_w20_trunc | A | 0.9510 | 0.8873 | 0.9704 | 0.8484 | 0.9113 | 1772 |
| B1 | quasileak | learned_token_64d | w20_trunc | P7_Q6_tok_attn_W_w20_trunc | W | 0.9593 | 0.9105 | 0.9553 | 0.8318 | 0.8988 | 1772 |
| B1 | quasileak | learned_token_64d | w20_trunc | P7_Q6_tok_attn_A_w20_trunc | A | 0.9665 | 0.9288 | 0.9658 | 0.8634 | 0.9191 | 1772 |
| B1 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_mean_ctrl_W_w21_untrunc | W | 0.9635 | 0.9189 | 0.9648 | 0.8499 | 0.9114 | 1772 |
| B1 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_mean_ctrl_A_w21_untrunc | A | 0.9703 | 0.9310 | 0.9677 | 0.8631 | 0.9205 | 1772 |
| B1 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_max_cos_W_w21_untrunc | W | 0.9504 | 0.8858 | 0.9703 | 0.8446 | 0.9088 | 1772 |
| B1 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_max_cos_A_w21_untrunc | A | 0.9510 | 0.8873 | 0.9704 | 0.8484 | 0.9114 | 1772 |
| B1 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_tok_attn_W_w21_untrunc | W | 0.9593 | 0.9105 | 0.9553 | 0.8318 | 0.8988 | 1772 |
| B1 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_tok_attn_A_w21_untrunc | A | 0.9665 | 0.9288 | 0.9658 | 0.8634 | 0.9191 | 1772 |
| B1 | privasis | pure_pooling | all_valid | P0_hist_w18_w20 | W | 0.7853 | 0.7164 | 0.5299 | 0.2220 | 0.4538 | 1410 |
| B1 | privasis | pure_pooling | common_untruncated_in_w20 | P0_hist_w18_w20 | W | 0.7651 | 0.7559 | 0.4814 | 0.1839 | 0.4990 | 87 |
| B1 | privasis | pure_pooling | all_valid | P1_mean | W | 0.7849 | 0.7171 | 0.5360 | 0.2227 | 0.4545 | 1410 |
| B1 | privasis | pure_pooling | common_untruncated_in_w20 | P1_mean | W | 0.7614 | 0.7559 | 0.4884 | 0.1839 | 0.4990 | 87 |
| B1 | privasis | pure_pooling | all_valid | P2_last | W | 0.8714 | 0.7844 | 0.6226 | 0.5390 | 0.7147 | 1410 |
| B1 | privasis | pure_pooling | common_untruncated_in_w20 | P2_last | W | 0.8712 | 0.7244 | 0.4473 | 0.2989 | 0.5824 | 87 |
| B1 | privasis | pure_pooling | all_valid | P3_first | W | 0.7698 | 0.7090 | 0.5201 | 0.1879 | 0.4022 | 1410 |
| B1 | privasis | pure_pooling | common_untruncated_in_w20 | P3_first | W | 0.7619 | 0.7559 | 0.5211 | 0.5172 | 0.6889 | 87 |
| B1 | privasis | pure_pooling | all_valid | P4_norm_mean | W | 0.9168 | 0.8508 | 0.6897 | 0.6546 | 0.7724 | 1410 |
| B1 | privasis | pure_pooling | common_untruncated_in_w20 | P4_norm_mean | W | 0.8563 | 0.8180 | 0.5169 | 0.2874 | 0.5565 | 87 |
| B1 | privasis | token_interaction | all_valid | P5_all_pair_mean_cos | W | 0.9316 | 0.8575 | 0.7167 | 0.6745 | 0.7932 | 1410 |
| B1 | privasis | token_interaction | common_untruncated_in_w20 | P5_all_pair_mean_cos | W | 0.8908 | 0.8354 | 0.5914 | 0.3793 | 0.6284 | 87 |
| B1 | privasis | token_interaction | all_valid | P6_bidir_mean_max_cos | W | 0.9416 | 0.8589 | 0.7659 | 0.7092 | 0.8092 | 1410 |
| B1 | privasis | token_interaction | common_untruncated_in_w20 | P6_bidir_mean_max_cos | W | 0.8632 | 0.7559 | 0.5796 | 0.3563 | 0.6006 | 87 |
| B1 | privasis | learned_token_64d | w20_trunc | P7_Q6_mean_ctrl_W_w20_trunc | W | 0.8280 | 0.7565 | 0.6535 | 0.3579 | 0.5669 | 1410 |
| B1 | privasis | learned_token_64d | w20_trunc | P7_Q6_mean_ctrl_A_w20_trunc | A | 0.8959 | 0.8104 | 0.7457 | 0.5277 | 0.7083 | 1410 |
| B1 | privasis | learned_token_64d | w20_trunc | P7_Q6_max_cos_W_w20_trunc | W | 0.8067 | 0.7291 | 0.5996 | 0.3210 | 0.5368 | 1410 |
| B1 | privasis | learned_token_64d | w20_trunc | P7_Q6_max_cos_A_w20_trunc | A | 0.8371 | 0.7521 | 0.7031 | 0.4567 | 0.6520 | 1410 |
| B1 | privasis | learned_token_64d | w20_trunc | P7_Q6_tok_attn_W_w20_trunc | W | 0.8365 | 0.7629 | 0.6456 | 0.3565 | 0.5664 | 1410 |
| B1 | privasis | learned_token_64d | w20_trunc | P7_Q6_tok_attn_A_w20_trunc | A | 0.8913 | 0.8079 | 0.7392 | 0.5118 | 0.6949 | 1410 |
| B1 | privasis | learned_token_64d | w21_untrunc | P7_Q6_mean_ctrl_W_w21_untrunc | W | 0.8494 | 0.7588 | 0.6694 | 0.3683 | 0.5787 | 1410 |
| B1 | privasis | learned_token_64d | w21_untrunc | P7_Q6_mean_ctrl_A_w21_untrunc | A | 0.9147 | 0.8274 | 0.7695 | 0.5584 | 0.7292 | 1410 |
| B1 | privasis | learned_token_64d | w21_untrunc | P7_Q6_max_cos_W_w21_untrunc | W | 0.8163 | 0.7420 | 0.6320 | 0.3499 | 0.5517 | 1410 |
| B1 | privasis | learned_token_64d | w21_untrunc | P7_Q6_max_cos_A_w21_untrunc | A | 0.8498 | 0.7573 | 0.7661 | 0.5371 | 0.7086 | 1410 |
| B1 | privasis | learned_token_64d | w21_untrunc | P7_Q6_tok_attn_W_w21_untrunc | W | 0.8665 | 0.7910 | 0.6764 | 0.3740 | 0.5881 | 1410 |
| B1 | privasis | learned_token_64d | w21_untrunc | P7_Q6_tok_attn_A_w21_untrunc | A | 0.9052 | 0.8035 | 0.7656 | 0.5426 | 0.7175 | 1410 |
| B2 | quasileak | pure_pooling | all_valid | P0_hist_w18_w20 | W | 0.6858 | 0.6213 | 0.5071 | 0.1275 | 0.3898 | 1772 |
| B2 | quasileak | pure_pooling | common_untruncated_in_w20 | P0_hist_w18_w20 | W | 0.6858 | 0.6213 | 0.5071 | 0.1275 | 0.3898 | 1772 |
| B2 | quasileak | pure_pooling | all_valid | P1_mean | W | 0.7248 | 0.6596 | 0.5745 | 0.2799 | 0.4833 | 1772 |
| B2 | quasileak | pure_pooling | common_untruncated_in_w20 | P1_mean | W | 0.7248 | 0.6596 | 0.5745 | 0.2799 | 0.4833 | 1772 |
| B2 | quasileak | pure_pooling | all_valid | P2_last | W | 0.6949 | 0.6339 | 0.5413 | 0.2201 | 0.4305 | 1772 |
| B2 | quasileak | pure_pooling | common_untruncated_in_w20 | P2_last | W | 0.6949 | 0.6339 | 0.5413 | 0.2201 | 0.4305 | 1772 |
| B2 | quasileak | pure_pooling | all_valid | P3_first | W | 0.7085 | 0.6438 | 0.5502 | 0.2077 | 0.4240 | 1772 |
| B2 | quasileak | pure_pooling | common_untruncated_in_w20 | P3_first | W | 0.7085 | 0.6438 | 0.5502 | 0.2077 | 0.4240 | 1772 |
| B2 | quasileak | pure_pooling | all_valid | P4_norm_mean | W | 0.7244 | 0.6492 | 0.5746 | 0.2799 | 0.4830 | 1772 |
| B2 | quasileak | pure_pooling | common_untruncated_in_w20 | P4_norm_mean | W | 0.7244 | 0.6492 | 0.5746 | 0.2799 | 0.4830 | 1772 |
| B2 | quasileak | token_interaction | all_valid | P5_all_pair_mean_cos | W | 0.7151 | 0.6322 | 0.5735 | 0.2540 | 0.4675 | 1772 |
| B2 | quasileak | token_interaction | common_untruncated_in_w20 | P5_all_pair_mean_cos | W | 0.7151 | 0.6322 | 0.5735 | 0.2540 | 0.4675 | 1772 |
| B2 | quasileak | token_interaction | all_valid | P6_bidir_mean_max_cos | W | 0.7098 | 0.6468 | 0.5824 | 0.2438 | 0.4683 | 1772 |
| B2 | quasileak | token_interaction | common_untruncated_in_w20 | P6_bidir_mean_max_cos | W | 0.7098 | 0.6468 | 0.5824 | 0.2438 | 0.4683 | 1772 |
| B2 | quasileak | learned_token_64d | w20_trunc | P7_Q6_mean_ctrl_W_w20_trunc | W | 0.9690 | 0.9353 | 0.9755 | 0.8710 | 0.9262 | 1772 |
| B2 | quasileak | learned_token_64d | w20_trunc | P7_Q6_mean_ctrl_A_w20_trunc | A | 0.9718 | 0.9383 | 0.9795 | 0.8804 | 0.9323 | 1772 |
| B2 | quasileak | learned_token_64d | w20_trunc | P7_Q6_max_cos_W_w20_trunc | W | 0.9560 | 0.8951 | 0.9792 | 0.8612 | 0.9203 | 1772 |
| B2 | quasileak | learned_token_64d | w20_trunc | P7_Q6_max_cos_A_w20_trunc | A | 0.9611 | 0.9053 | 0.9809 | 0.8657 | 0.9239 | 1772 |
| B2 | quasileak | learned_token_64d | w20_trunc | P7_Q6_tok_attn_W_w20_trunc | W | 0.9624 | 0.9238 | 0.9667 | 0.8548 | 0.9144 | 1772 |
| B2 | quasileak | learned_token_64d | w20_trunc | P7_Q6_tok_attn_A_w20_trunc | A | 0.9687 | 0.9305 | 0.9752 | 0.8777 | 0.9293 | 1772 |
| B2 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_mean_ctrl_W_w21_untrunc | W | 0.9690 | 0.9353 | 0.9755 | 0.8710 | 0.9262 | 1772 |
| B2 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_mean_ctrl_A_w21_untrunc | A | 0.9718 | 0.9383 | 0.9795 | 0.8804 | 0.9323 | 1772 |
| B2 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_max_cos_W_w21_untrunc | W | 0.9560 | 0.8951 | 0.9792 | 0.8612 | 0.9203 | 1772 |
| B2 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_max_cos_A_w21_untrunc | A | 0.9611 | 0.9053 | 0.9809 | 0.8657 | 0.9239 | 1772 |
| B2 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_tok_attn_W_w21_untrunc | W | 0.9624 | 0.9238 | 0.9667 | 0.8548 | 0.9144 | 1772 |
| B2 | quasileak | learned_token_64d | w21_untrunc | P7_Q6_tok_attn_A_w21_untrunc | A | 0.9687 | 0.9305 | 0.9752 | 0.8777 | 0.9293 | 1772 |
| B2 | privasis | pure_pooling | all_valid | P0_hist_w18_w20 | W | 0.7918 | 0.7340 | 0.5459 | 0.2014 | 0.4394 | 1410 |
| B2 | privasis | pure_pooling | common_untruncated_in_w20 | P0_hist_w18_w20 | W | 0.7956 | 0.7642 | 0.3740 | 0.2661 | 0.5482 | 109 |
| B2 | privasis | pure_pooling | all_valid | P1_mean | W | 0.9198 | 0.8591 | 0.6980 | 0.6702 | 0.7813 | 1410 |
| B2 | privasis | pure_pooling | common_untruncated_in_w20 | P1_mean | W | 0.8842 | 0.8307 | 0.5401 | 0.3303 | 0.5910 | 109 |
| B2 | privasis | pure_pooling | all_valid | P2_last | W | 0.8878 | 0.8063 | 0.6468 | 0.5227 | 0.7049 | 1410 |
| B2 | privasis | pure_pooling | common_untruncated_in_w20 | P2_last | W | 0.8764 | 0.7816 | 0.5836 | 0.4312 | 0.6603 | 109 |
| B2 | privasis | pure_pooling | all_valid | P3_first | W | 0.7828 | 0.7013 | 0.6100 | 0.2589 | 0.4875 | 1410 |
| B2 | privasis | pure_pooling | common_untruncated_in_w20 | P3_first | W | 0.8108 | 0.7590 | 0.6079 | 0.3761 | 0.6021 | 109 |
| B2 | privasis | pure_pooling | all_valid | P4_norm_mean | W | 0.9200 | 0.8572 | 0.6983 | 0.6681 | 0.7800 | 1410 |
| B2 | privasis | pure_pooling | common_untruncated_in_w20 | P4_norm_mean | W | 0.8869 | 0.8307 | 0.5330 | 0.3303 | 0.5910 | 109 |
| B2 | privasis | token_interaction | all_valid | P5_all_pair_mean_cos | W | 0.9470 | 0.8709 | 0.7402 | 0.6794 | 0.7974 | 1410 |
| B2 | privasis | token_interaction | common_untruncated_in_w20 | P5_all_pair_mean_cos | W | 0.9340 | 0.8307 | 0.5955 | 0.3945 | 0.6292 | 109 |
| B2 | privasis | token_interaction | all_valid | P6_bidir_mean_max_cos | W | 0.9467 | 0.8564 | 0.7704 | 0.7135 | 0.8098 | 1410 |
| B2 | privasis | token_interaction | common_untruncated_in_w20 | P6_bidir_mean_max_cos | W | 0.9071 | 0.7800 | 0.5907 | 0.4037 | 0.6338 | 109 |
| B2 | privasis | learned_token_64d | w20_trunc | P7_Q6_mean_ctrl_W_w20_trunc | W | 0.8237 | 0.7369 | 0.6603 | 0.3830 | 0.5892 | 1410 |
| B2 | privasis | learned_token_64d | w20_trunc | P7_Q6_mean_ctrl_A_w20_trunc | A | 0.8813 | 0.7861 | 0.7278 | 0.5151 | 0.6935 | 1410 |
| B2 | privasis | learned_token_64d | w20_trunc | P7_Q6_max_cos_W_w20_trunc | W | 0.8011 | 0.7249 | 0.6132 | 0.3303 | 0.5409 | 1410 |
| B2 | privasis | learned_token_64d | w20_trunc | P7_Q6_max_cos_A_w20_trunc | A | 0.8378 | 0.7437 | 0.7034 | 0.4690 | 0.6593 | 1410 |
| B2 | privasis | learned_token_64d | w20_trunc | P7_Q6_tok_attn_W_w20_trunc | W | 0.8184 | 0.7381 | 0.6401 | 0.3558 | 0.5653 | 1410 |
| B2 | privasis | learned_token_64d | w20_trunc | P7_Q6_tok_attn_A_w20_trunc | A | 0.8786 | 0.7912 | 0.7241 | 0.5102 | 0.6905 | 1410 |
| B2 | privasis | learned_token_64d | w21_untrunc | P7_Q6_mean_ctrl_W_w21_untrunc | W | 0.8542 | 0.7681 | 0.7081 | 0.4473 | 0.6410 | 1410 |
| B2 | privasis | learned_token_64d | w21_untrunc | P7_Q6_mean_ctrl_A_w21_untrunc | A | 0.9031 | 0.8172 | 0.7687 | 0.5565 | 0.7294 | 1410 |
| B2 | privasis | learned_token_64d | w21_untrunc | P7_Q6_max_cos_W_w21_untrunc | W | 0.8029 | 0.7300 | 0.6014 | 0.2825 | 0.5047 | 1410 |
| B2 | privasis | learned_token_64d | w21_untrunc | P7_Q6_max_cos_A_w21_untrunc | A | 0.8407 | 0.7398 | 0.7229 | 0.4813 | 0.6650 | 1410 |
| B2 | privasis | learned_token_64d | w21_untrunc | P7_Q6_tok_attn_W_w21_untrunc | W | 0.8565 | 0.7760 | 0.6930 | 0.4402 | 0.6328 | 1410 |
| B2 | privasis | learned_token_64d | w21_untrunc | P7_Q6_tok_attn_A_w21_untrunc | A | 0.9023 | 0.8098 | 0.7680 | 0.5650 | 0.7323 | 1410 |

### T3b. Token-Length, Span-Count, Lexical-Overlap and Truncation Strata (P1, P2, P6)
| BB | Dataset | Stratum | Arm | Dec AUROC | App AUROC | Top-1 | n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | multi_tok_unit | P1_mean | 0.6830 | 0.5005 | 0.1275 | 1772 |
| B1 | quasileak | multi_span_group | P1_mean | 0.6830 | 0.5005 | 0.1275 | 1772 |
| B1 | quasileak | scope_len_le8 | P1_mean | 0.6830 | 0.5005 | 0.1275 | 1772 |
| B1 | quasileak | lex_overlap_low | P1_mean | 0.6830 | 0.5005 | 0.1275 | 1772 |
| B1 | quasileak | w20_untruncated_case | P1_mean | 0.6830 | 0.5005 | 0.1275 | 1772 |
| B1 | quasileak | multi_tok_unit | P2_last | 0.6828 | 0.5073 | 0.1321 | 1772 |
| B1 | quasileak | multi_span_group | P2_last | 0.6828 | 0.5073 | 0.1321 | 1772 |
| B1 | quasileak | scope_len_le8 | P2_last | 0.6828 | 0.5073 | 0.1321 | 1772 |
| B1 | quasileak | lex_overlap_low | P2_last | 0.6828 | 0.5073 | 0.1321 | 1772 |
| B1 | quasileak | w20_untruncated_case | P2_last | 0.6828 | 0.5073 | 0.1321 | 1772 |
| B1 | quasileak | multi_tok_unit | P6_bidir_mean_max_cos | 0.6823 | 0.5102 | 0.1287 | 1772 |
| B1 | quasileak | multi_span_group | P6_bidir_mean_max_cos | 0.6823 | 0.5102 | 0.1287 | 1772 |
| B1 | quasileak | scope_len_le8 | P6_bidir_mean_max_cos | 0.6823 | 0.5102 | 0.1287 | 1772 |
| B1 | quasileak | lex_overlap_low | P6_bidir_mean_max_cos | 0.6823 | 0.5102 | 0.1287 | 1772 |
| B1 | quasileak | w20_untruncated_case | P6_bidir_mean_max_cos | 0.6823 | 0.5102 | 0.1287 | 1772 |
| B1 | privasis | single_tok_unit | P1_mean | 0.7706 | 0.5207 | 0.1395 | 43 |
| B1 | privasis | multi_tok_unit | P1_mean | 0.7866 | 0.5370 | 0.2253 | 1367 |
| B1 | privasis | single_span_group | P1_mean | 0.7857 | 0.5316 | 0.2317 | 1187 |
| B1 | privasis | multi_span_group | P1_mean | 0.7808 | 0.5586 | 0.1749 | 223 |
| B1 | privasis | scope_len_9_16 | P1_mean | 0.7414 | 0.4909 | 0.1860 | 86 |
| B1 | privasis | scope_len_gt16 | P1_mean | 0.7845 | 0.5352 | 0.2258 | 1320 |
| B1 | privasis | lex_overlap_low | P1_mean | 0.7849 | 0.5360 | 0.2227 | 1410 |
| B1 | privasis | w20_truncated_case | P1_mean | 0.7849 | 0.5351 | 0.2252 | 1323 |
| B1 | privasis | w20_untruncated_case | P1_mean | 0.7614 | 0.4884 | 0.1839 | 87 |
| B1 | privasis | single_tok_unit | P2_last | 0.8398 | 0.6354 | 0.5814 | 43 |
| B1 | privasis | multi_tok_unit | P2_last | 0.8714 | 0.6222 | 0.5377 | 1367 |
| B1 | privasis | single_span_group | P2_last | 0.8679 | 0.6213 | 0.5257 | 1187 |
| B1 | privasis | multi_span_group | P2_last | 0.8878 | 0.6357 | 0.6099 | 223 |
| B1 | privasis | scope_len_9_16 | P2_last | 0.8582 | 0.4517 | 0.3023 | 86 |
| B1 | privasis | scope_len_gt16 | P2_last | 0.8729 | 0.6282 | 0.5553 | 1320 |
| B1 | privasis | lex_overlap_low | P2_last | 0.8714 | 0.6226 | 0.5390 | 1410 |
| B1 | privasis | w20_truncated_case | P2_last | 0.8729 | 0.6279 | 0.5548 | 1323 |
| B1 | privasis | w20_untruncated_case | P2_last | 0.8712 | 0.4473 | 0.2989 | 87 |
| B1 | privasis | single_tok_unit | P6_bidir_mean_max_cos | 0.9545 | 0.7158 | 0.6047 | 43 |
| B1 | privasis | multi_tok_unit | P6_bidir_mean_max_cos | 0.9425 | 0.7690 | 0.7125 | 1367 |
| B1 | privasis | single_span_group | P6_bidir_mean_max_cos | 0.9420 | 0.7496 | 0.6976 | 1187 |
| B1 | privasis | multi_span_group | P6_bidir_mean_max_cos | 0.9403 | 0.8391 | 0.7713 | 223 |
| B1 | privasis | scope_len_9_16 | P6_bidir_mean_max_cos | 0.8500 | 0.5803 | 0.3605 | 86 |
| B1 | privasis | scope_len_gt16 | P6_bidir_mean_max_cos | 0.9465 | 0.7770 | 0.7341 | 1320 |
| B1 | privasis | lex_overlap_low | P6_bidir_mean_max_cos | 0.9416 | 0.7659 | 0.7092 | 1410 |
| B1 | privasis | w20_truncated_case | P6_bidir_mean_max_cos | 0.9464 | 0.7760 | 0.7324 | 1323 |
| B1 | privasis | w20_untruncated_case | P6_bidir_mean_max_cos | 0.8632 | 0.5796 | 0.3563 | 87 |
| B2 | quasileak | multi_tok_unit | P1_mean | 0.7248 | 0.5745 | 0.2799 | 1772 |
| B2 | quasileak | multi_span_group | P1_mean | 0.7248 | 0.5745 | 0.2799 | 1772 |
| B2 | quasileak | scope_len_le8 | P1_mean | 0.7248 | 0.5745 | 0.2799 | 1772 |
| B2 | quasileak | lex_overlap_low | P1_mean | 0.7248 | 0.5745 | 0.2799 | 1772 |
| B2 | quasileak | w20_untruncated_case | P1_mean | 0.7248 | 0.5745 | 0.2799 | 1772 |
| B2 | quasileak | multi_tok_unit | P2_last | 0.6949 | 0.5413 | 0.2201 | 1772 |
| B2 | quasileak | multi_span_group | P2_last | 0.6949 | 0.5413 | 0.2201 | 1772 |
| B2 | quasileak | scope_len_le8 | P2_last | 0.6949 | 0.5413 | 0.2201 | 1772 |
| B2 | quasileak | lex_overlap_low | P2_last | 0.6949 | 0.5413 | 0.2201 | 1772 |
| B2 | quasileak | w20_untruncated_case | P2_last | 0.6949 | 0.5413 | 0.2201 | 1772 |
| B2 | quasileak | multi_tok_unit | P6_bidir_mean_max_cos | 0.7098 | 0.5824 | 0.2438 | 1772 |
| B2 | quasileak | multi_span_group | P6_bidir_mean_max_cos | 0.7098 | 0.5824 | 0.2438 | 1772 |
| B2 | quasileak | scope_len_le8 | P6_bidir_mean_max_cos | 0.7098 | 0.5824 | 0.2438 | 1772 |
| B2 | quasileak | lex_overlap_low | P6_bidir_mean_max_cos | 0.7098 | 0.5824 | 0.2438 | 1772 |
| B2 | quasileak | w20_untruncated_case | P6_bidir_mean_max_cos | 0.7098 | 0.5824 | 0.2438 | 1772 |
| B2 | privasis | single_tok_unit | P1_mean | 0.7933 | 0.7070 | 0.5441 | 68 |
| B2 | privasis | multi_tok_unit | P1_mean | 0.9259 | 0.7042 | 0.6766 | 1342 |
| B2 | privasis | single_span_group | P1_mean | 0.9209 | 0.6899 | 0.6681 | 1187 |
| B2 | privasis | multi_span_group | P1_mean | 0.9118 | 0.7381 | 0.6816 | 223 |
| B2 | privasis | scope_len_9_16 | P1_mean | 0.8752 | 0.5419 | 0.3364 | 107 |
| B2 | privasis | scope_len_gt16 | P1_mean | 0.9237 | 0.7141 | 0.6998 | 1299 |
| B2 | privasis | lex_overlap_low | P1_mean | 0.9198 | 0.6980 | 0.6702 | 1410 |
| B2 | privasis | w20_truncated_case | P1_mean | 0.9235 | 0.7134 | 0.6987 | 1301 |
| B2 | privasis | w20_untruncated_case | P1_mean | 0.8842 | 0.5401 | 0.3303 | 109 |
| B2 | privasis | single_tok_unit | P2_last | 0.8019 | 0.6983 | 0.6618 | 68 |
| B2 | privasis | multi_tok_unit | P2_last | 0.8907 | 0.6447 | 0.5156 | 1342 |
| B2 | privasis | single_span_group | P2_last | 0.8854 | 0.6475 | 0.5147 | 1187 |
| B2 | privasis | multi_span_group | P2_last | 0.8963 | 0.6461 | 0.5650 | 223 |
| B2 | privasis | scope_len_9_16 | P2_last | 0.8640 | 0.5845 | 0.4019 | 107 |
| B2 | privasis | scope_len_gt16 | P2_last | 0.8902 | 0.6488 | 0.5312 | 1299 |
| B2 | privasis | lex_overlap_low | P2_last | 0.8878 | 0.6468 | 0.5227 | 1410 |
| B2 | privasis | w20_truncated_case | P2_last | 0.8899 | 0.6485 | 0.5304 | 1301 |
| B2 | privasis | w20_untruncated_case | P2_last | 0.8764 | 0.5836 | 0.4312 | 109 |
| B2 | privasis | single_tok_unit | P6_bidir_mean_max_cos | 0.8988 | 0.7575 | 0.6765 | 68 |
| B2 | privasis | multi_tok_unit | P6_bidir_mean_max_cos | 0.9494 | 0.7716 | 0.7154 | 1342 |
| B2 | privasis | single_span_group | P6_bidir_mean_max_cos | 0.9467 | 0.7624 | 0.7085 | 1187 |
| B2 | privasis | multi_span_group | P6_bidir_mean_max_cos | 0.9468 | 0.8118 | 0.7399 | 223 |
| B2 | privasis | scope_len_9_16 | P6_bidir_mean_max_cos | 0.8972 | 0.5942 | 0.4019 | 107 |
| B2 | privasis | scope_len_gt16 | P6_bidir_mean_max_cos | 0.9498 | 0.7856 | 0.7406 | 1299 |
| B2 | privasis | lex_overlap_low | P6_bidir_mean_max_cos | 0.9467 | 0.7704 | 0.7135 | 1410 |
| B2 | privasis | w20_truncated_case | P6_bidir_mean_max_cos | 0.9496 | 0.7849 | 0.7394 | 1301 |
| B2 | privasis | w20_untruncated_case | P6_bidir_mean_max_cos | 0.9071 | 0.5907 | 0.4037 | 109 |

![Figure 2](week21_data/figures/fig2_pooling_token_readout.png)
*Figure 2: Decision and applicability AUROC at primary layers for pure pooling (`P0`–`P4`), token-interaction (`P5`–`P6`), and learned 64-D token probes (`P7_Q6_max_cos_A` on W20 truncated vs W21 untruncated caches).*

## T4. Native and Learned Readouts, Rank, Parameter Counts and Fresh Post-Probes (E1.3)
| BB | Dataset | Arm | Scorer | In Width | Rank | Sup | Params | Dec AUROC | SD | Macro-F1 | App AUROC | Top-1 | ρ vs R1 | WF Cos | BF Cos | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | L0_id_cos_val_temp | cosine_temp | full | 2560 | W | 1 | 0.6832 | 0.0000 | 0.6280 | 0.5004 | 0.1275 | 1.000 | 0.656 | 0.612 | 1772 |
| B1 | quasileak | L6_fresh_logreg_on_L0_id_cos_val_temp | logreg_on_frozen_z | 2560 | 1 | W | 2561 | 0.5725 | 0.0000 | 0.5461 | — | — | — | 0.656 | 0.612 | 1772 |
| B1 | quasileak | L1_shared_orth_cos_r8_W | cosine_shared_proj | full | 8 | W | 20481 | 0.7903 | 0.1127 | 0.7273 | 0.6585 | 0.6939 | 0.646 | 0.470 | -0.020 | 1772 |
| B1 | quasileak | L1_shared_orth_cos_r8_A | cosine_shared_proj | full | 8 | A | 20481 | 0.9626 | 0.0007 | 0.9273 | 0.9766 | 0.8676 | 0.001 | 0.568 | -0.069 | 1772 |
| B1 | quasileak | L1_shared_orth_cos_r64_W | cosine_shared_proj | full | 64 | W | 163841 | 0.9556 | 0.0012 | 0.9202 | 0.9690 | 0.8570 | -0.013 | 0.545 | -0.061 | 1772 |
| B1 | quasileak | L6_fresh_logreg_on_L1_shared_orth_cos_r64_W | logreg_on_frozen_z | 64 | 1 | W | 65 | 0.5469 | 0.0000 | 0.5365 | — | — | — | 0.545 | -0.061 | 1772 |
| B1 | quasileak | L1_shared_orth_cos_r64_A | cosine_shared_proj | full | 64 | A | 163841 | 0.9672 | 0.0009 | 0.9321 | 0.9817 | 0.8834 | 0.013 | 0.583 | -0.079 | 1772 |
| B1 | quasileak | L1_shared_resid_full_r8_W | cosine_shared_resid | full | 2560 | W | 40961 | 0.8305 | 0.0088 | 0.7496 | 0.8522 | 0.5203 | 0.037 | 0.620 | -0.061 | 1772 |
| B1 | quasileak | L1_shared_resid_full_r8_A | cosine_shared_resid | full | 2560 | A | 40961 | 0.8488 | 0.0017 | 0.7694 | 0.9018 | 0.5877 | 0.011 | 0.666 | -0.087 | 1772 |
| B1 | quasileak | L2_sep_proj_cos_r8_W | cosine_sep_proj | full | 8 | W | 40961 | 0.9478 | 0.0074 | 0.9072 | 0.9635 | 0.8431 | -0.012 | 0.530 | -0.050 | 1772 |
| B1 | quasileak | L2_sep_proj_cos_r8_A | cosine_sep_proj | full | 8 | A | 40961 | 0.9621 | 0.0003 | 0.9219 | 0.9765 | 0.8796 | -0.001 | 0.604 | -0.079 | 1772 |
| B1 | quasileak | L2_sep_proj_cos_r64_W | cosine_sep_proj | full | 64 | W | 327681 | 0.9563 | 0.0056 | 0.9195 | 0.9714 | 0.8627 | -0.001 | 0.583 | -0.071 | 1772 |
| B1 | quasileak | L6_fresh_logreg_on_L2_sep_proj_cos_r64_W | logreg_on_frozen_z | 64 | 1 | W | 65 | 0.5468 | 0.0000 | 0.5398 | — | — | — | 0.583 | -0.071 | 1772 |
| B1 | quasileak | L2_sep_proj_cos_r64_A | cosine_sep_proj | full | 64 | A | 327681 | 0.9683 | 0.0011 | 0.9294 | 0.9796 | 0.8811 | -0.002 | 0.653 | -0.074 | 1772 |
| B1 | quasileak | L3_f3_bilinear_64_sep_W | dot_bilinear_r8 | 64_sep | 8 | W | 499 | 0.9649 | 0.0029 | 0.9255 | 0.9689 | 0.8521 | 0.001 | 0.554 | -0.077 | 1772 |
| B1 | quasileak | L3_f3_bilinear_64_sep_A | dot_bilinear_r8 | 64_sep | 8 | A | 499 | 0.9742 | 0.0020 | 0.9399 | 0.9762 | 0.8743 | 0.005 | 0.566 | -0.079 | 1772 |
| B1 | quasileak | L3_f3_bilinear_256_sep_W | dot_bilinear_r8 | 256_sep | 8 | W | 1843 | 0.9456 | 0.0011 | 0.9004 | 0.9581 | 0.8164 | -0.001 | 0.491 | -0.068 | 1772 |
| B1 | quasileak | L3_f3_bilinear_256_sep_A | dot_bilinear_r8 | 256_sep | 8 | A | 1843 | 0.9632 | 0.0031 | 0.9216 | 0.9731 | 0.8668 | 0.003 | 0.552 | -0.076 | 1772 |
| B1 | quasileak | L3_f3_bilinear_256_shared_W | dot_bilinear_r8 | 256_shared | 8 | W | 4098 | 0.5655 | 0.0186 | 0.5637 | 0.5015 | 0.1321 | 0.072 | 1.000 | 1.000 | 1772 |
| B1 | quasileak | L3_f3_bilinear_256_shared_A | dot_bilinear_r8 | 256_shared | 8 | A | 4098 | 0.7367 | 0.0408 | 0.6884 | 0.5683 | 0.3965 | -0.094 | 1.000 | 1.000 | 1772 |
| B1 | quasileak | L3_f3_bilinear_full_W | dot_bilinear_r8 | full | 8 | W | 40962 | 0.9530 | 0.0033 | 0.9117 | 0.9604 | 0.8292 | -0.004 | 0.517 | -0.073 | 1772 |
| B1 | quasileak | L6_fresh_logreg_on_L3_f3_bilinear_full_W | logreg_on_frozen_z | 8 | 1 | W | 9 | 0.5326 | 0.0000 | 0.5236 | — | — | — | 0.517 | -0.073 | 1772 |
| B1 | quasileak | L3_f3_bilinear_full_A | dot_bilinear_r8 | full | 8 | A | 40962 | 0.9733 | 0.0030 | 0.9386 | 0.9728 | 0.8785 | -0.001 | 0.599 | -0.082 | 1772 |
| B1 | quasileak | L6_fresh_logreg_on_L3_f3_bilinear_full_A | logreg_on_frozen_z | 8 | 1 | A | 9 | 0.5483 | 0.0000 | 0.5353 | — | — | — | 0.599 | -0.082 | 1772 |
| B1 | quasileak | L4_rand_frozen_proj_r8 | cosine_rand_frozen | full | 8 | W | 1 | 0.6812 | 0.0009 | 0.6233 | 0.5002 | 0.1452 | 0.101 | 0.658 | 0.600 | 1772 |
| B1 | quasileak | L4_rand_frozen_proj_r64 | cosine_rand_frozen | full | 64 | W | 1 | 0.6823 | 0.0028 | 0.6228 | 0.5003 | 0.1460 | 0.138 | 0.618 | 0.570 | 1772 |
| B1 | quasileak | L5_shuffled_labels_f3_256_W | dot_bilinear_r8_shuffled | 256_sep | 8 | W | 1843 | 0.6793 | 0.0000 | 0.6204 | 0.5089 | 0.1411 | 0.000 | 0.039 | -0.004 | 1772 |
| B1 | quasileak | L5_shuffled_labels_f3_256_A | dot_bilinear_r8_shuffled | 256_sep | 8 | A | 1843 | 0.6785 | 0.0000 | 0.6164 | 0.5045 | 0.1411 | -0.002 | 0.036 | -0.003 | 1772 |
| B1 | privasis | L0_id_cos_val_temp | cosine_temp | full | 2560 | W | 1 | 0.7853 | 0.0000 | 0.7164 | 0.5299 | 0.2220 | 0.889 | 0.425 | 0.368 | 1410 |
| B1 | privasis | L6_fresh_logreg_on_L0_id_cos_val_temp | logreg_on_frozen_z | 2560 | 1 | W | 2561 | 0.4960 | 0.0000 | 0.4961 | — | — | — | 0.425 | 0.368 | 1410 |
| B1 | privasis | L1_shared_orth_cos_r8_W | cosine_shared_proj | full | 8 | W | 20481 | 0.8159 | 0.0002 | 0.7348 | 0.5693 | 0.3364 | 0.149 | 0.069 | 0.035 | 1410 |
| B1 | privasis | L1_shared_orth_cos_r8_A | cosine_shared_proj | full | 8 | A | 20481 | 0.8888 | 0.0017 | 0.7926 | 0.7445 | 0.5697 | 0.005 | 0.074 | 0.046 | 1410 |
| B1 | privasis | L1_shared_orth_cos_r64_W | cosine_shared_proj | full | 64 | W | 163841 | 0.8273 | 0.0043 | 0.7416 | 0.6281 | 0.3839 | 0.175 | 0.074 | 0.031 | 1410 |
| B1 | privasis | L6_fresh_logreg_on_L1_shared_orth_cos_r64_W | logreg_on_frozen_z | 64 | 1 | W | 65 | 0.4836 | 0.0000 | 0.4849 | — | — | — | 0.074 | 0.031 | 1410 |
| B1 | privasis | L1_shared_orth_cos_r64_A | cosine_shared_proj | full | 64 | A | 163841 | 0.9038 | 0.0010 | 0.8056 | 0.7800 | 0.6584 | 0.011 | 0.049 | 0.014 | 1410 |
| B1 | privasis | L1_shared_resid_full_r8_W | cosine_shared_resid | full | 2560 | W | 40961 | 0.8063 | 0.0096 | 0.7315 | 0.6148 | 0.2842 | 0.451 | 0.361 | 0.280 | 1410 |
| B1 | privasis | L1_shared_resid_full_r8_A | cosine_shared_resid | full | 2560 | A | 40961 | 0.8361 | 0.0061 | 0.7543 | 0.6980 | 0.4111 | 0.268 | 0.431 | 0.289 | 1410 |
| B1 | privasis | L2_sep_proj_cos_r8_W | cosine_sep_proj | full | 8 | W | 40961 | 0.7939 | 0.0027 | 0.7148 | 0.5575 | 0.2861 | 0.804 | 0.093 | 0.050 | 1410 |
| B1 | privasis | L2_sep_proj_cos_r8_A | cosine_sep_proj | full | 8 | A | 40961 | 0.8293 | 0.0074 | 0.7468 | 0.6230 | 0.4239 | 0.452 | 0.070 | 0.045 | 1410 |
| B1 | privasis | L2_sep_proj_cos_r64_W | cosine_sep_proj | full | 64 | W | 327681 | 0.7930 | 0.0012 | 0.7238 | 0.5470 | 0.2759 | 0.642 | 0.085 | 0.064 | 1410 |
| B1 | privasis | L6_fresh_logreg_on_L2_sep_proj_cos_r64_W | logreg_on_frozen_z | 64 | 1 | W | 65 | 0.5287 | 0.0000 | 0.5179 | — | — | — | 0.085 | 0.064 | 1410 |
| B1 | privasis | L2_sep_proj_cos_r64_A | cosine_sep_proj | full | 64 | A | 327681 | 0.8372 | 0.0157 | 0.7444 | 0.6818 | 0.5028 | 0.267 | 0.074 | 0.051 | 1410 |
| B1 | privasis | L3_f3_bilinear_64_sep_W | dot_bilinear_r8 | 64_sep | 8 | W | 1026 | 0.7826 | 0.0112 | 0.7168 | 0.5784 | 0.2719 | 0.041 | 0.030 | -0.003 | 1410 |
| B1 | privasis | L3_f3_bilinear_64_sep_A | dot_bilinear_r8 | 64_sep | 8 | A | 1026 | 0.8823 | 0.0106 | 0.7898 | 0.7313 | 0.5026 | 0.032 | 0.034 | -0.006 | 1410 |
| B1 | privasis | L3_f3_bilinear_256_sep_W | dot_bilinear_r8 | 256_sep | 8 | W | 4098 | 0.7674 | 0.0017 | 0.6962 | 0.5160 | 0.2142 | 0.010 | 0.012 | 0.002 | 1410 |
| B1 | privasis | L3_f3_bilinear_256_sep_A | dot_bilinear_r8 | 256_sep | 8 | A | 4098 | 0.7654 | 0.0033 | 0.6948 | 0.5640 | 0.2544 | 0.032 | 0.010 | -0.001 | 1410 |
| B1 | privasis | L3_f3_bilinear_256_shared_W | dot_bilinear_r8 | 256_shared | 8 | W | 4098 | 0.5877 | 0.0354 | 0.5147 | 0.4554 | 0.1475 | 0.040 | 0.882 | 0.904 | 1410 |
| B1 | privasis | L3_f3_bilinear_256_shared_A | dot_bilinear_r8 | 256_shared | 8 | A | 4098 | 0.6565 | 0.0102 | 0.6177 | 0.5019 | 0.2381 | 0.017 | 0.887 | 0.910 | 1410 |
| B1 | privasis | L3_f3_bilinear_full_W | dot_bilinear_r8 | full | 8 | W | 40962 | 0.8026 | 0.0050 | 0.7218 | 0.6797 | 0.3740 | -0.018 | 0.140 | -0.030 | 1410 |
| B1 | privasis | L6_fresh_logreg_on_L3_f3_bilinear_full_W | logreg_on_frozen_z | 8 | 1 | W | 9 | 0.4943 | 0.0000 | 0.5000 | — | — | — | 0.140 | -0.030 | 1410 |
| B1 | privasis | L3_f3_bilinear_full_A | dot_bilinear_r8 | full | 8 | A | 40962 | 0.8794 | 0.0138 | 0.7960 | 0.7396 | 0.5177 | 0.006 | 0.152 | -0.029 | 1410 |
| B1 | privasis | L6_fresh_logreg_on_L3_f3_bilinear_full_A | logreg_on_frozen_z | 8 | 1 | A | 9 | 0.4827 | 0.0000 | 0.4876 | — | — | — | 0.152 | -0.029 | 1410 |
| B1 | privasis | L4_rand_frozen_proj_r8 | cosine_rand_frozen | full | 8 | W | 1 | 0.7698 | 0.0037 | 0.7037 | 0.5078 | 0.2047 | 0.086 | 0.288 | 0.204 | 1410 |
| B1 | privasis | L4_rand_frozen_proj_r64 | cosine_rand_frozen | full | 64 | W | 1 | 0.7724 | 0.0011 | 0.7089 | 0.4923 | 0.1960 | -0.035 | 0.370 | 0.308 | 1410 |
| B1 | privasis | L5_shuffled_labels_f3_256_W | dot_bilinear_r8_shuffled | 256_sep | 8 | W | 4098 | 0.7662 | 0.0000 | 0.6919 | 0.4980 | 0.2000 | 0.016 | 0.012 | 0.001 | 1410 |
| B1 | privasis | L5_shuffled_labels_f3_256_A | dot_bilinear_r8_shuffled | 256_sep | 8 | A | 4098 | 0.7729 | 0.0000 | 0.7149 | 0.4904 | 0.1894 | 0.023 | 0.013 | 0.001 | 1410 |
| B2 | quasileak | L0_id_cos_val_temp | cosine_temp | full | 4096 | W | 1 | 0.6858 | 0.0000 | 0.6213 | 0.5071 | 0.1275 | 1.000 | 0.662 | 0.621 | 1772 |
| B2 | quasileak | L6_fresh_logreg_on_L0_id_cos_val_temp | logreg_on_frozen_z | 4096 | 1 | W | 4097 | 0.5799 | 0.0000 | 0.5452 | — | — | — | 0.662 | 0.621 | 1772 |
| B2 | quasileak | L1_shared_orth_cos_r8_W | cosine_shared_proj | full | 8 | W | 32769 | 0.9674 | 0.0018 | 0.9336 | 0.9779 | 0.8698 | 0.004 | 0.578 | -0.074 | 1772 |
| B2 | quasileak | L1_shared_orth_cos_r8_A | cosine_shared_proj | full | 8 | A | 32769 | 0.9767 | 0.0003 | 0.9492 | 0.9851 | 0.9052 | 0.002 | 0.635 | -0.088 | 1772 |
| B2 | quasileak | L1_shared_orth_cos_r64_W | cosine_shared_proj | full | 64 | W | 262145 | 0.9707 | 0.0014 | 0.9326 | 0.9815 | 0.8721 | 0.016 | 0.608 | -0.066 | 1772 |
| B2 | quasileak | L6_fresh_logreg_on_L1_shared_orth_cos_r64_W | logreg_on_frozen_z | 64 | 1 | W | 65 | 0.5502 | 0.0000 | 0.5404 | — | — | — | 0.608 | -0.066 | 1772 |
| B2 | quasileak | L1_shared_orth_cos_r64_A | cosine_shared_proj | full | 64 | A | 262145 | 0.9782 | 0.0007 | 0.9494 | 0.9870 | 0.9059 | 0.006 | 0.641 | -0.089 | 1772 |
| B2 | quasileak | L1_shared_resid_full_r8_W | cosine_shared_resid | full | 4096 | W | 65537 | 0.8979 | 0.0266 | 0.8349 | 0.9176 | 0.6606 | 0.016 | 0.696 | -0.090 | 1772 |
| B2 | quasileak | L1_shared_resid_full_r8_A | cosine_shared_resid | full | 4096 | A | 65537 | 0.9527 | 0.0029 | 0.9131 | 0.9655 | 0.8352 | 0.004 | 0.715 | -0.099 | 1772 |
| B2 | quasileak | L2_sep_proj_cos_r8_W | cosine_sep_proj | full | 8 | W | 65537 | 0.9796 | 0.0024 | 0.9470 | 0.9858 | 0.8962 | -0.001 | 0.656 | -0.073 | 1772 |
| B2 | quasileak | L2_sep_proj_cos_r8_A | cosine_sep_proj | full | 8 | A | 65537 | 0.9797 | 0.0007 | 0.9527 | 0.9856 | 0.9153 | -0.002 | 0.691 | -0.095 | 1772 |
| B2 | quasileak | L2_sep_proj_cos_r64_W | cosine_sep_proj | full | 64 | W | 524289 | 0.9801 | 0.0033 | 0.9553 | 0.9899 | 0.9142 | 0.005 | 0.650 | -0.070 | 1772 |
| B2 | quasileak | L6_fresh_logreg_on_L2_sep_proj_cos_r64_W | logreg_on_frozen_z | 64 | 1 | W | 65 | 0.5716 | 0.0000 | 0.5510 | — | — | — | 0.650 | -0.070 | 1772 |
| B2 | quasileak | L2_sep_proj_cos_r64_A | cosine_sep_proj | full | 64 | A | 524289 | 0.9853 | 0.0004 | 0.9605 | 0.9915 | 0.9285 | 0.009 | 0.698 | -0.097 | 1772 |
| B2 | quasileak | L3_f3_bilinear_64_sep_W | dot_bilinear_r8 | 64_sep | 8 | W | 499 | 0.9734 | 0.0002 | 0.9381 | 0.9756 | 0.8770 | 0.005 | 0.574 | -0.083 | 1772 |
| B2 | quasileak | L3_f3_bilinear_64_sep_A | dot_bilinear_r8 | 64_sep | 8 | A | 499 | 0.9774 | 0.0013 | 0.9436 | 0.9810 | 0.8901 | 0.005 | 0.591 | -0.085 | 1772 |
| B2 | quasileak | L3_f3_bilinear_256_sep_W | dot_bilinear_r8 | 256_sep | 8 | W | 1843 | 0.9652 | 0.0020 | 0.9275 | 0.9697 | 0.8582 | 0.014 | 0.539 | -0.077 | 1772 |
| B2 | quasileak | L3_f3_bilinear_256_sep_A | dot_bilinear_r8 | 256_sep | 8 | A | 1843 | 0.9770 | 0.0009 | 0.9379 | 0.9811 | 0.9097 | 0.013 | 0.601 | -0.085 | 1772 |
| B2 | quasileak | L3_f3_bilinear_256_shared_W | dot_bilinear_r8 | 256_shared | 8 | W | 4098 | 0.9480 | 0.0098 | 0.8997 | 0.6351 | 0.7897 | 0.004 | 0.958 | 0.859 | 1772 |
| B2 | quasileak | L3_f3_bilinear_256_shared_A | dot_bilinear_r8 | 256_shared | 8 | A | 4098 | 0.9788 | 0.0007 | 0.9500 | 0.7092 | 0.9011 | 0.114 | 0.959 | 0.850 | 1772 |
| B2 | quasileak | L3_f3_bilinear_full_W | dot_bilinear_r8 | full | 8 | W | 65538 | 0.9569 | 0.0059 | 0.9356 | 0.9725 | 0.8597 | 0.013 | 0.588 | -0.083 | 1772 |
| B2 | quasileak | L6_fresh_logreg_on_L3_f3_bilinear_full_W | logreg_on_frozen_z | 8 | 1 | W | 9 | 0.5400 | 0.0000 | 0.5277 | — | — | — | 0.588 | -0.083 | 1772 |
| B2 | quasileak | L3_f3_bilinear_full_A | dot_bilinear_r8 | full | 8 | A | 65538 | 0.9753 | 0.0041 | 0.9474 | 0.9777 | 0.8939 | 0.004 | 0.624 | -0.088 | 1772 |
| B2 | quasileak | L6_fresh_logreg_on_L3_f3_bilinear_full_A | logreg_on_frozen_z | 8 | 1 | A | 9 | 0.5488 | 0.0000 | 0.5392 | — | — | — | 0.624 | -0.088 | 1772 |
| B2 | quasileak | L4_rand_frozen_proj_r8 | cosine_rand_frozen | full | 8 | W | 1 | 0.6785 | 0.0017 | 0.6203 | 0.4997 | 0.1140 | -0.295 | 0.805 | 0.785 | 1772 |
| B2 | quasileak | L4_rand_frozen_proj_r64 | cosine_rand_frozen | full | 64 | W | 1 | 0.6801 | 0.0007 | 0.6312 | 0.5004 | 0.1377 | 0.186 | 0.674 | 0.635 | 1772 |
| B2 | quasileak | L5_shuffled_labels_f3_256_W | dot_bilinear_r8_shuffled | 256_sep | 8 | W | 1843 | 0.6710 | 0.0000 | 0.5977 | 0.4960 | 0.1208 | 0.004 | 0.025 | -0.003 | 1772 |
| B2 | quasileak | L5_shuffled_labels_f3_256_A | dot_bilinear_r8_shuffled | 256_sep | 8 | A | 1843 | 0.6767 | 0.0000 | 0.6285 | 0.5272 | 0.1490 | 0.007 | 0.028 | -0.002 | 1772 |
| B2 | privasis | L0_id_cos_val_temp | cosine_temp | full | 4096 | W | 1 | 0.7918 | 0.0000 | 0.7340 | 0.5459 | 0.2014 | 0.999 | 0.418 | 0.373 | 1410 |
| B2 | privasis | L6_fresh_logreg_on_L0_id_cos_val_temp | logreg_on_frozen_z | 4096 | 1 | W | 4097 | 0.5035 | 0.0000 | 0.4989 | — | — | — | 0.418 | 0.373 | 1410 |
| B2 | privasis | L1_shared_orth_cos_r8_W | cosine_shared_proj | full | 8 | W | 32769 | 0.8605 | 0.0009 | 0.7793 | 0.6727 | 0.4652 | -0.050 | 0.067 | 0.031 | 1410 |
| B2 | privasis | L1_shared_orth_cos_r8_A | cosine_shared_proj | full | 8 | A | 32769 | 0.8923 | 0.0017 | 0.7935 | 0.7353 | 0.6076 | -0.117 | 0.050 | 0.011 | 1410 |
| B2 | privasis | L1_shared_orth_cos_r64_W | cosine_shared_proj | full | 64 | W | 262145 | 0.8631 | 0.0029 | 0.7791 | 0.7012 | 0.5118 | 0.003 | 0.068 | 0.038 | 1410 |
| B2 | privasis | L6_fresh_logreg_on_L1_shared_orth_cos_r64_W | logreg_on_frozen_z | 64 | 1 | W | 65 | 0.4950 | 0.0000 | 0.4859 | — | — | — | 0.068 | 0.038 | 1410 |
| B2 | privasis | L1_shared_orth_cos_r64_A | cosine_shared_proj | full | 64 | A | 262145 | 0.9077 | 0.0019 | 0.7960 | 0.7740 | 0.6839 | -0.094 | 0.053 | 0.021 | 1410 |
| B2 | privasis | L1_shared_resid_full_r8_W | cosine_shared_resid | full | 4096 | W | 65537 | 0.8530 | 0.0030 | 0.7828 | 0.6813 | 0.3390 | 0.249 | 0.299 | 0.053 | 1410 |
| B2 | privasis | L1_shared_resid_full_r8_A | cosine_shared_resid | full | 4096 | A | 65537 | 0.8487 | 0.0054 | 0.7625 | 0.7165 | 0.4563 | -0.048 | 0.356 | 0.154 | 1410 |
| B2 | privasis | L2_sep_proj_cos_r8_W | cosine_sep_proj | full | 8 | W | 65537 | 0.8365 | 0.0042 | 0.7562 | 0.6695 | 0.3950 | 0.144 | 0.070 | 0.018 | 1410 |
| B2 | privasis | L2_sep_proj_cos_r8_A | cosine_sep_proj | full | 8 | A | 65537 | 0.8728 | 0.0007 | 0.7758 | 0.7363 | 0.5513 | -0.071 | 0.050 | 0.010 | 1410 |
| B2 | privasis | L2_sep_proj_cos_r64_W | cosine_sep_proj | full | 64 | W | 524289 | 0.8314 | 0.0038 | 0.7508 | 0.7100 | 0.4468 | 0.160 | 0.056 | 0.035 | 1410 |
| B2 | privasis | L6_fresh_logreg_on_L2_sep_proj_cos_r64_W | logreg_on_frozen_z | 64 | 1 | W | 65 | 0.5082 | 0.0000 | 0.4959 | — | — | — | 0.056 | 0.035 | 1410 |
| B2 | privasis | L2_sep_proj_cos_r64_A | cosine_sep_proj | full | 64 | A | 524289 | 0.9095 | 0.0030 | 0.8099 | 0.8112 | 0.6820 | -0.060 | 0.048 | 0.022 | 1410 |
| B2 | privasis | L3_f3_bilinear_64_sep_W | dot_bilinear_r8 | 64_sep | 8 | W | 1026 | 0.7822 | 0.0068 | 0.7068 | 0.5962 | 0.2849 | 0.041 | 0.029 | -0.003 | 1410 |
| B2 | privasis | L3_f3_bilinear_64_sep_A | dot_bilinear_r8 | 64_sep | 8 | A | 1026 | 0.8625 | 0.0027 | 0.7711 | 0.7252 | 0.4809 | 0.066 | 0.057 | -0.011 | 1410 |
| B2 | privasis | L3_f3_bilinear_256_sep_W | dot_bilinear_r8 | 256_sep | 8 | W | 4098 | 0.7545 | 0.0005 | 0.6957 | 0.5220 | 0.2128 | -0.016 | 0.012 | 0.003 | 1410 |
| B2 | privasis | L3_f3_bilinear_256_sep_A | dot_bilinear_r8 | 256_sep | 8 | A | 4098 | 0.7867 | 0.0049 | 0.7075 | 0.6081 | 0.3116 | 0.052 | 0.018 | -0.001 | 1410 |
| B2 | privasis | L3_f3_bilinear_256_shared_W | dot_bilinear_r8 | 256_shared | 8 | W | 4098 | 0.7495 | 0.0025 | 0.6934 | 0.5041 | 0.1901 | 0.526 | 0.914 | 0.912 | 1410 |
| B2 | privasis | L3_f3_bilinear_256_shared_A | dot_bilinear_r8 | 256_shared | 8 | A | 4098 | 0.7939 | 0.0186 | 0.7154 | 0.6280 | 0.3404 | -0.128 | 0.886 | 0.874 | 1410 |
| B2 | privasis | L3_f3_bilinear_full_W | dot_bilinear_r8 | full | 8 | W | 65538 | 0.8146 | 0.0019 | 0.7330 | 0.6900 | 0.4054 | 0.029 | 0.087 | -0.011 | 1410 |
| B2 | privasis | L6_fresh_logreg_on_L3_f3_bilinear_full_W | logreg_on_frozen_z | 8 | 1 | W | 9 | 0.4831 | 0.0000 | 0.5124 | — | — | — | 0.087 | -0.011 | 1410 |
| B2 | privasis | L3_f3_bilinear_full_A | dot_bilinear_r8 | full | 8 | A | 65538 | 0.8890 | 0.0065 | 0.8041 | 0.7460 | 0.5303 | 0.119 | 0.118 | -0.022 | 1410 |
| B2 | privasis | L6_fresh_logreg_on_L3_f3_bilinear_full_A | logreg_on_frozen_z | 8 | 1 | A | 9 | 0.4869 | 0.0000 | 0.4945 | — | — | — | 0.118 | -0.022 | 1410 |
| B2 | privasis | L4_rand_frozen_proj_r8 | cosine_rand_frozen | full | 8 | W | 1 | 0.7680 | 0.0055 | 0.6982 | 0.5036 | 0.2158 | -0.056 | 0.472 | 0.417 | 1410 |
| B2 | privasis | L4_rand_frozen_proj_r64 | cosine_rand_frozen | full | 64 | W | 1 | 0.7688 | 0.0053 | 0.7028 | 0.4991 | 0.1972 | 0.048 | 0.474 | 0.440 | 1410 |
| B2 | privasis | L5_shuffled_labels_f3_256_W | dot_bilinear_r8_shuffled | 256_sep | 8 | W | 4098 | 0.7684 | 0.0000 | 0.7051 | 0.4976 | 0.2064 | -0.007 | 0.011 | 0.000 | 1410 |
| B2 | privasis | L5_shuffled_labels_f3_256_A | dot_bilinear_r8_shuffled | 256_sep | 8 | A | 4098 | 0.7634 | 0.0000 | 0.6855 | 0.4871 | 0.1801 | 0.006 | 0.010 | 0.002 | 1410 |

## T5. Contextual Interaction and Layout Controls (E1.4)
| BB | Dataset | Layer | Panel | Layout | Arm | Width | Sup | Dec AUROC | Macro-F1 | WP AUROC | P-Flip | Unaff BC | App AUROC | Top-1 | Pairs | Ext(s) | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | L23 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.5725 | 0.5461 | 0.5168 | 0.0000 | 0.6081 | — | — | — | — | 1772 |
| B1 | quasileak | L23 | native_linear_probe | N0 | P1_logreg_N0_256 | 256 | W | 0.5826 | 0.5458 | 0.5313 | 0.0000 | 0.5996 | — | — | — | — | 1772 |
| B1 | quasileak | L23 | native_linear_probe | N2 | P1_logreg_N2_full | full | W | 0.5720 | 0.5441 | 0.5160 | 0.0000 | 0.6038 | — | — | — | — | 1772 |
| B1 | quasileak | L23 | native_linear_probe | N2 | P1_logreg_N2_256 | 256 | W | 0.5821 | 0.5468 | 0.5392 | 0.0000 | 0.5996 | — | — | — | — | 1772 |
| B1 | quasileak | L23 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.8101 | 0.7329 | 0.7939 | 0.5000 | 0.6441 | — | — | — | — | 1772 |
| B1 | quasileak | L23 | native_linear_probe | N1 | P1_logreg_N1_256 | 256 | W | 0.7877 | 0.7095 | 0.7668 | 0.4638 | 0.5932 | — | — | — | — | 1772 |
| B1 | quasileak | L23 | native_linear_probe | NS_all | P1_logreg_NS_all_full | full | W | 0.5639 | 0.5499 | 0.5419 | 0.0000 | 0.6398 | — | — | — | — | 1772 |
| B1 | quasileak | L23 | native_linear_probe | NS_all | P1_logreg_NS_all_256 | 256 | W | 0.5766 | 0.5448 | 0.5348 | 0.0000 | 0.5996 | — | — | — | — | 1772 |
| B1 | quasileak | L23 | native_linear_probe | N1_reordered | P1_logreg_N1_reordered_full | full | W | 0.7363 | 0.6618 | 0.7138 | 0.3575 | 0.5932 | — | — | — | — | 1772 |
| B1 | quasileak | L23 | native_linear_probe | N1_irrel_policy | P1_logreg_N1_irrel_policy_full | full | W | 0.4749 | 0.4320 | 0.4921 | 0.0048 | 0.6907 | — | — | — | — | 1772 |
| B1 | quasileak | L9 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.5789 | 0.5482 | 0.5456 | 0.0000 | 0.6271 | — | — | — | — | 1772 |
| B1 | quasileak | L9 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.5832 | 0.5569 | 0.5831 | 0.0773 | 0.5911 | — | — | — | — | 1772 |
| B1 | quasileak | L31 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.5640 | 0.5395 | 0.5399 | 0.0000 | 0.6144 | — | — | — | — | 1772 |
| B1 | quasileak | L31 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.7018 | 0.6377 | 0.7175 | 0.3333 | 0.5657 | — | — | — | — | 1772 |
| B1 | quasileak | L23 | rule_matching_layout | N0+S | P2_cos_N0+S | full | W | 0.6832 | 0.6280 | 0.5668 | 0.3889 | 0.4301 | 0.5004 | 0.1275 | — | — | 1772 |
| B1 | quasileak | L23 | rule_matching_layout | NS_all+S | P2_cos_NS_all+S | full | W | 0.6827 | 0.6283 | 0.5579 | 0.3889 | 0.4301 | 0.5004 | 0.1275 | — | — | 1772 |
| B1 | quasileak | L23 | rule_matching_layout | NS_pair+S | P2_cos_NS_pair+S | full | W | 0.6980 | 0.6114 | 0.7347 | 0.4082 | 0.3475 | 0.5601 | 0.3928 | 11576 | 519.77 | 1772 |
| B1 | quasileak | L23 | rule_matching_layout | N0+S | P2_f3_full_N0+S_W | full | W | 0.9530 | 0.9117 | 0.9453 | 0.8647 | 0.8757 | 0.9604 | 0.8292 | — | — | 1772 |
| B1 | quasileak | L23 | rule_matching_layout | N0+S | P2_f3_full_N0+S_A | full | A | 0.9733 | 0.9386 | 0.9673 | 0.9002 | 0.9160 | 0.9728 | 0.8785 | — | — | 1772 |
| B1 | quasileak | L23 | rule_matching_layout | NS_all+S | P2_f3_full_NS_all+S_W | full | W | 0.9647 | 0.9294 | 0.9598 | 0.8897 | 0.8983 | 0.9655 | 0.8563 | — | — | 1772 |
| B1 | quasileak | L23 | rule_matching_layout | NS_all+S | P2_f3_full_NS_all+S_A | full | A | 0.9744 | 0.9463 | 0.9639 | 0.9082 | 0.9301 | 0.9747 | 0.8804 | — | — | 1772 |
| B1 | quasileak | L23 | rule_matching_layout | NS_pair+S | P2_f3_full_NS_pair+S_W | full | W | 0.9613 | 0.9238 | 0.9554 | 0.8728 | 0.8997 | 0.9625 | 0.8465 | 11576 | 519.77 | 1772 |
| B1 | quasileak | L23 | rule_matching_layout | NS_pair+S | P2_f3_full_NS_pair+S_A | full | A | 0.9726 | 0.9340 | 0.9689 | 0.9090 | 0.8912 | 0.9703 | 0.8687 | 11576 | 519.77 | 1772 |
| B1 | privasis | L23 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.4960 | 0.4961 | 0.4791 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L23 | native_linear_probe | N0 | P1_logreg_N0_256 | 256 | W | 0.4910 | 0.4966 | 0.4820 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L23 | native_linear_probe | N2 | P1_logreg_N2_full | full | W | 0.4941 | 0.4992 | 0.4809 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L23 | native_linear_probe | N2 | P1_logreg_N2_256 | 256 | W | 0.4899 | 0.4978 | 0.4851 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L23 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.9932 | 0.9647 | 0.9882 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L23 | native_linear_probe | N1 | P1_logreg_N1_256 | 256 | W | 0.9896 | 0.9632 | 0.9898 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L23 | native_linear_probe | NS_all | P1_logreg_NS_all_full | full | W | 0.7329 | 0.6803 | 0.6689 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L23 | native_linear_probe | NS_all | P1_logreg_NS_all_256 | 256 | W | 0.7064 | 0.6661 | 0.6704 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L23 | native_linear_probe | N1_reordered | P1_logreg_N1_reordered_full | full | W | 0.9918 | 0.9594 | 0.9854 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L23 | native_linear_probe | N1_irrel_policy | P1_logreg_N1_irrel_policy_full | full | W | 0.5166 | 0.3696 | 0.4435 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L9 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.5278 | 0.5321 | 0.5465 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L9 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.5707 | 0.5533 | 0.5824 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L31 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.5243 | 0.5339 | 0.5434 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L31 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.9664 | 0.9036 | 0.9698 | — | — | — | — | — | — | 1410 |
| B1 | privasis | L23 | rule_matching_layout | N0+S | P2_cos_N0+S | full | W | 0.7853 | 0.7164 | 0.8603 | — | — | 0.5299 | 0.2220 | — | — | 1410 |
| B1 | privasis | L23 | rule_matching_layout | NS_all+S | P2_cos_NS_all+S | full | W | 0.7856 | 0.7243 | 0.8838 | — | — | 0.6284 | 0.2191 | — | — | 1410 |
| B1 | privasis | L23 | rule_matching_layout | NS_pair+S | P2_cos_NS_pair+S | full | W | 0.8181 | 0.7105 | 0.7310 | — | — | 0.5749 | 0.3277 | 2815 | 254.81 | 1410 |
| B1 | privasis | L23 | rule_matching_layout | N0+S | P2_f3_full_N0+S_W | full | W | 0.8026 | 0.7218 | 0.7209 | — | — | 0.6797 | 0.3740 | — | — | 1410 |
| B1 | privasis | L23 | rule_matching_layout | N0+S | P2_f3_full_N0+S_A | full | A | 0.8794 | 0.7960 | 0.8374 | — | — | 0.7396 | 0.5177 | — | — | 1410 |
| B1 | privasis | L23 | rule_matching_layout | NS_all+S | P2_f3_full_NS_all+S_W | full | W | 0.9114 | 0.8405 | 0.8931 | — | — | 0.7612 | 0.4882 | — | — | 1410 |
| B1 | privasis | L23 | rule_matching_layout | NS_all+S | P2_f3_full_NS_all+S_A | full | A | 0.9376 | 0.8531 | 0.9208 | — | — | 0.8409 | 0.6721 | — | — | 1410 |
| B1 | privasis | L23 | rule_matching_layout | NS_pair+S | P2_f3_full_NS_pair+S_W | full | W | 0.9556 | 0.8774 | 0.9359 | — | — | 0.8239 | 0.7232 | 2815 | 254.81 | 1410 |
| B1 | privasis | L23 | rule_matching_layout | NS_pair+S | P2_f3_full_NS_pair+S_A | full | A | 0.9590 | 0.8710 | 0.9388 | — | — | 0.8831 | 0.8324 | 2815 | 254.81 | 1410 |
| B2 | quasileak | L16 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.5799 | 0.5452 | 0.5303 | 0.0000 | 0.5932 | — | — | — | — | 1772 |
| B2 | quasileak | L16 | native_linear_probe | N0 | P1_logreg_N0_256 | 256 | W | 0.5936 | 0.5576 | 0.5367 | 0.0000 | 0.6208 | — | — | — | — | 1772 |
| B2 | quasileak | L16 | native_linear_probe | N2 | P1_logreg_N2_full | full | W | 0.5800 | 0.5515 | 0.5308 | 0.0000 | 0.6165 | — | — | — | — | 1772 |
| B2 | quasileak | L16 | native_linear_probe | N2 | P1_logreg_N2_256 | 256 | W | 0.5933 | 0.5585 | 0.5338 | 0.0000 | 0.6229 | — | — | — | — | 1772 |
| B2 | quasileak | L16 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.6718 | 0.6140 | 0.6543 | 0.1739 | 0.6059 | — | — | — | — | 1772 |
| B2 | quasileak | L16 | native_linear_probe | N1 | P1_logreg_N1_256 | 256 | W | 0.6192 | 0.5794 | 0.5732 | 0.0918 | 0.6081 | — | — | — | — | 1772 |
| B2 | quasileak | L16 | native_linear_probe | NS_all | P1_logreg_NS_all_full | full | W | 0.5785 | 0.5532 | 0.5449 | 0.0000 | 0.6292 | — | — | — | — | 1772 |
| B2 | quasileak | L16 | native_linear_probe | NS_all | P1_logreg_NS_all_256 | 256 | W | 0.5930 | 0.5611 | 0.5367 | 0.0000 | 0.6229 | — | — | — | — | 1772 |
| B2 | quasileak | L16 | native_linear_probe | N1_reordered | P1_logreg_N1_reordered_full | full | W | 0.6268 | 0.5560 | 0.6043 | 0.1014 | 0.5169 | — | — | — | — | 1772 |
| B2 | quasileak | L16 | native_linear_probe | N1_irrel_policy | P1_logreg_N1_irrel_policy_full | full | W | 0.5582 | 0.5062 | 0.5281 | 0.0024 | 0.5106 | — | — | — | — | 1772 |
| B2 | quasileak | L8 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.5868 | 0.5633 | 0.5335 | 0.0000 | 0.6419 | — | — | — | — | 1772 |
| B2 | quasileak | L8 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.5848 | 0.5434 | 0.5232 | 0.1014 | 0.5064 | — | — | — | — | 1772 |
| B2 | quasileak | L27 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.5792 | 0.5520 | 0.5274 | 0.0000 | 0.6250 | — | — | — | — | 1772 |
| B2 | quasileak | L27 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.6225 | 0.5775 | 0.6063 | 0.1256 | 0.5996 | — | — | — | — | 1772 |
| B2 | quasileak | L16 | rule_matching_layout | N0+S | P2_cos_N0+S | full | W | 0.6858 | 0.6213 | 0.6778 | 0.3841 | 0.4174 | 0.5071 | 0.1275 | — | — | 1772 |
| B2 | quasileak | L16 | rule_matching_layout | NS_all+S | P2_cos_NS_all+S | full | W | 0.6862 | 0.6290 | 0.6928 | 0.4058 | 0.4322 | 0.5071 | 0.1275 | — | — | 1772 |
| B2 | quasileak | L16 | rule_matching_layout | NS_pair+S | P2_cos_NS_pair+S | full | W | 0.6796 | 0.6159 | 0.5439 | 0.3816 | 0.4004 | 0.5003 | 0.1287 | 11576 | 853.66 | 1772 |
| B2 | quasileak | L16 | rule_matching_layout | N0+S | P2_f3_full_N0+S_W | full | W | 0.9569 | 0.9356 | 0.9427 | 0.8913 | 0.9216 | 0.9725 | 0.8597 | — | — | 1772 |
| B2 | quasileak | L16 | rule_matching_layout | N0+S | P2_f3_full_N0+S_A | full | A | 0.9753 | 0.9474 | 0.9700 | 0.9187 | 0.9336 | 0.9777 | 0.8939 | — | — | 1772 |
| B2 | quasileak | L16 | rule_matching_layout | NS_all+S | P2_f3_full_NS_all+S_W | full | W | 0.9514 | 0.9310 | 0.9420 | 0.9026 | 0.9018 | 0.9723 | 0.8600 | — | — | 1772 |
| B2 | quasileak | L16 | rule_matching_layout | NS_all+S | P2_f3_full_NS_all+S_A | full | A | 0.9752 | 0.9498 | 0.9657 | 0.9283 | 0.9251 | 0.9795 | 0.9011 | — | — | 1772 |
| B2 | quasileak | L16 | rule_matching_layout | NS_pair+S | P2_f3_full_NS_pair+S_W | full | W | 0.9595 | 0.9264 | 0.9527 | 0.8994 | 0.8842 | 0.9696 | 0.8574 | 11576 | 853.66 | 1772 |
| B2 | quasileak | L16 | rule_matching_layout | NS_pair+S | P2_f3_full_NS_pair+S_A | full | A | 0.9696 | 0.9485 | 0.9628 | 0.9316 | 0.9153 | 0.9787 | 0.8962 | 11576 | 853.66 | 1772 |
| B2 | privasis | L16 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.5035 | 0.4989 | 0.5001 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L16 | native_linear_probe | N0 | P1_logreg_N0_256 | 256 | W | 0.5156 | 0.5041 | 0.4844 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L16 | native_linear_probe | N2 | P1_logreg_N2_full | full | W | 0.5034 | 0.5060 | 0.4976 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L16 | native_linear_probe | N2 | P1_logreg_N2_256 | 256 | W | 0.5143 | 0.4962 | 0.4863 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L16 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.9080 | 0.8331 | 0.9004 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L16 | native_linear_probe | N1 | P1_logreg_N1_256 | 256 | W | 0.8717 | 0.7960 | 0.8921 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L16 | native_linear_probe | NS_all | P1_logreg_NS_all_full | full | W | 0.6108 | 0.5816 | 0.5400 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L16 | native_linear_probe | NS_all | P1_logreg_NS_all_256 | 256 | W | 0.6101 | 0.5648 | 0.5210 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L16 | native_linear_probe | N1_reordered | P1_logreg_N1_reordered_full | full | W | 0.8895 | 0.8031 | 0.8838 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L16 | native_linear_probe | N1_irrel_policy | P1_logreg_N1_irrel_policy_full | full | W | 0.5030 | 0.4853 | 0.4739 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L8 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.5325 | 0.5159 | 0.5391 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L8 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.6218 | 0.5941 | 0.5974 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L27 | native_linear_probe | N0 | P1_logreg_N0_full | full | W | 0.5249 | 0.5322 | 0.5592 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L27 | native_linear_probe | N1 | P1_logreg_N1_full | full | W | 0.7164 | 0.6601 | 0.7760 | — | — | — | — | — | — | 1410 |
| B2 | privasis | L16 | rule_matching_layout | N0+S | P2_cos_N0+S | full | W | 0.7918 | 0.7340 | 0.8663 | — | — | 0.5459 | 0.2014 | — | — | 1410 |
| B2 | privasis | L16 | rule_matching_layout | NS_all+S | P2_cos_NS_all+S | full | W | 0.7921 | 0.7350 | 0.8911 | — | — | 0.6065 | 0.2014 | — | — | 1410 |
| B2 | privasis | L16 | rule_matching_layout | NS_pair+S | P2_cos_NS_pair+S | full | W | 0.7848 | 0.7200 | 0.7380 | — | — | 0.4820 | 0.1674 | 2815 | 345.94 | 1410 |
| B2 | privasis | L16 | rule_matching_layout | N0+S | P2_f3_full_N0+S_W | full | W | 0.8146 | 0.7330 | 0.7216 | — | — | 0.6900 | 0.4054 | — | — | 1410 |
| B2 | privasis | L16 | rule_matching_layout | N0+S | P2_f3_full_N0+S_A | full | A | 0.8890 | 0.8041 | 0.8268 | — | — | 0.7460 | 0.5303 | — | — | 1410 |
| B2 | privasis | L16 | rule_matching_layout | NS_all+S | P2_f3_full_NS_all+S_W | full | W | 0.8572 | 0.7754 | 0.7784 | — | — | 0.7172 | 0.4515 | — | — | 1410 |
| B2 | privasis | L16 | rule_matching_layout | NS_all+S | P2_f3_full_NS_all+S_A | full | A | 0.9041 | 0.8152 | 0.8650 | — | — | 0.8133 | 0.6206 | — | — | 1410 |
| B2 | privasis | L16 | rule_matching_layout | NS_pair+S | P2_f3_full_NS_pair+S_W | full | W | 0.8992 | 0.8147 | 0.8607 | — | — | 0.7739 | 0.6589 | 2815 | 345.94 | 1410 |
| B2 | privasis | L16 | rule_matching_layout | NS_pair+S | P2_f3_full_NS_pair+S_A | full | A | 0.9393 | 0.8520 | 0.8901 | — | — | 0.8369 | 0.7518 | 2815 | 345.94 | 1410 |

## T6. Family Transfer Regimes, Support, REG/SIZE/U-DOC Contrasts and Learning Curves (E2.1–E2.2)
### T6a. Per-Fold Training Support and Exposure Audit
| Dataset | Regime | Fold | Held Families | Status | N_tr | G_tr | Pos Rate | N_ev | Pol Mention | Grp Ov |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| quasileak | REG | 0 | ALL | SUPPORTED | 3282 | 280 | 0.450 | 1772 | 1.000 | 0 |
| quasileak | U-LABEL | 0 | age|education | SUPPORTED | 2404 | 279 | 0.449 | 448 | 1.000 | 0 |
| quasileak | U-DOC | 0 | age|education | SUPPORTED | 1392 | 240 | 0.473 | 448 | 1.000 | 0 |
| quasileak | U-TEXT | 0 | age|education | UNSUPPORTED_SPLIT | 0 |  | — | 448 | — |  |
| quasileak | SIZE | 0 | age|education | SUPPORTED | 2762 | 240 | 0.453 | 448 | 1.000 | 0 |
| quasileak | RAND | 0 | rand_cohort_0 | SUPPORTED | 2762 | 240 | 0.453 | 418 | 0.000 | 0 |
| quasileak | U-LABEL | 1 | gender|health | SUPPORTED | 2392 | 279 | 0.446 | 458 | 1.000 | 0 |
| quasileak | U-DOC | 1 | gender|health | SUPPORTED | 1424 | 237 | 0.455 | 458 | 1.000 | 0 |
| quasileak | U-TEXT | 1 | gender|health | UNSUPPORTED_SPLIT | 0 |  | — | 458 | — |  |
| quasileak | SIZE | 1 | gender|health | SUPPORTED | 2714 | 237 | 0.452 | 458 | 1.000 | 0 |
| quasileak | RAND | 1 | rand_cohort_1 | SUPPORTED | 2714 | 237 | 0.452 | 424 | 0.000 | 0 |
| quasileak | U-LABEL | 2 | income|nationality | SUPPORTED | 2554 | 279 | 0.452 | 430 | 1.000 | 0 |
| quasileak | U-DOC | 2 | income|nationality | SUPPORTED | 1656 | 252 | 0.465 | 430 | 1.000 | 0 |
| quasileak | U-TEXT | 2 | income|nationality | UNSUPPORTED_SPLIT | 0 |  | — | 430 | — |  |
| quasileak | SIZE | 2 | income|nationality | SUPPORTED | 2910 | 252 | 0.453 | 430 | 1.000 | 0 |
| quasileak | RAND | 2 | rand_cohort_2 | SUPPORTED | 2910 | 252 | 0.453 | 446 | 0.000 | 0 |
| quasileak | U-LABEL | 3 | occupation|relationship | SUPPORTED | 2496 | 279 | 0.452 | 436 | 1.000 | 0 |
| quasileak | U-DOC | 3 | occupation|relationship | SUPPORTED | 1542 | 251 | 0.466 | 436 | 1.000 | 0 |
| quasileak | U-TEXT | 3 | occupation|relationship | UNSUPPORTED_SPLIT | 0 |  | — | 436 | — |  |
| quasileak | SIZE | 3 | occupation|relationship | SUPPORTED | 2894 | 251 | 0.459 | 436 | 1.000 | 0 |
| quasileak | RAND | 3 | rand_cohort_3 | SUPPORTED | 2894 | 251 | 0.459 | 484 | 0.000 | 0 |
| privasis | REG | 0 | doc_fold_0 | SUPPORTED | 1768 | 175 | 0.654 | 456 | 0.000 | 0 |
| privasis | REG | 1 | doc_fold_1 | SUPPORTED | 1662 | 175 | 0.632 | 596 | 0.000 | 0 |
| privasis | REG | 2 | doc_fold_2 | SUPPORTED | 1688 | 176 | 0.643 | 562 | 0.000 | 0 |
| privasis | REG | 3 | doc_fold_3 | SUPPORTED | 1614 | 177 | 0.646 | 570 | 0.000 | 0 |
| privasis | REG | 4 | doc_fold_4 | SUPPORTED | 1728 | 176 | 0.666 | 636 | 0.000 | 0 |
| privasis | U-LABEL | 0 | contact_location | SUPPORTED | 1802 | 229 | 0.646 | 456 | 0.000 | 82 |
| privasis | U-DOC | 0 | contact_location | SUPPORTED | 932 | 144 | 0.547 | 456 | 0.000 | 0 |
| privasis | U-TEXT | 0 | contact_location | SUPPORTED | 998 | 144 | 0.553 | 456 | 0.000 | 0 |
| privasis | SIZE | 0 | contact_location | SUPPORTED | 1322 | 144 | 0.608 | 456 | 0.000 | 57 |
| privasis | RAND | 0 | rand_cohort_0 | SUPPORTED | 1186 | 144 | 0.602 | 470 | 0.000 | 0 |
| privasis | U-LABEL | 1 | demographic_org | SUPPORTED | 2144 | 233 | 0.649 | 170 | 0.000 | 40 |
| privasis | U-DOC | 1 | demographic_org | SUPPORTED | 1478 | 194 | 0.595 | 170 | 0.000 | 0 |
| privasis | U-TEXT | 1 | demographic_org | SUPPORTED | 1550 | 194 | 0.608 | 170 | 0.000 | 0 |
| privasis | SIZE | 1 | demographic_org | SUPPORTED | 1576 | 163 | 0.636 | 170 | 0.000 | 25 |
| privasis | RAND | 1 | rand_cohort_1 | SUPPORTED | 1776 | 194 | 0.622 | 316 | 0.000 | 0 |
| privasis | U-LABEL | 2 | financial_id | SUPPORTED | 1922 | 228 | 0.638 | 370 | 0.000 | 67 |
| privasis | U-DOC | 2 | financial_id | SUPPORTED | 1170 | 158 | 0.586 | 370 | 0.000 | 0 |
| privasis | U-TEXT | 2 | financial_id | SUPPORTED | 1168 | 158 | 0.562 | 370 | 0.000 | 0 |
| privasis | SIZE | 2 | financial_id | SUPPORTED | 1460 | 158 | 0.627 | 370 | 0.000 | 57 |
| privasis | RAND | 2 | rand_cohort_2 | SUPPORTED | 1330 | 158 | 0.594 | 418 | 0.000 | 0 |
| privasis | U-LABEL | 3 | identity_name | SUPPORTED | 1886 | 229 | 0.642 | 302 | 0.000 | 57 |
| privasis | U-DOC | 3 | identity_name | SUPPORTED | 1298 | 170 | 0.606 | 302 | 0.000 | 0 |
| privasis | U-TEXT | 3 | identity_name | SUPPORTED | 1230 | 170 | 0.584 | 302 | 0.000 | 0 |
| privasis | SIZE | 3 | identity_name | SUPPORTED | 1572 | 163 | 0.634 | 302 | 0.000 | 40 |
| privasis | RAND | 3 | rand_cohort_3 | SUPPORTED | 1392 | 170 | 0.609 | 472 | 0.000 | 0 |
| privasis | U-LABEL | 4 | medical_health | SUPPORTED | 2070 | 229 | 0.638 | 136 | 0.000 | 33 |
| privasis | U-DOC | 4 | medical_health | SUPPORTED | 1822 | 197 | 0.634 | 136 | 0.000 | 0 |
| privasis | U-TEXT | 4 | medical_health | SUPPORTED | 1728 | 197 | 0.620 | 136 | 0.000 | 0 |
| privasis | SIZE | 4 | medical_health | SUPPORTED | 1726 | 163 | 0.662 | 136 | 0.000 | 23 |
| privasis | RAND | 4 | rand_cohort_4 | SUPPORTED | 1816 | 197 | 0.637 | 380 | 0.000 | 0 |
| privasis | U-LABEL | 5 | other | SUPPORTED | 1634 | 217 | 0.634 | 740 | 0.068 | 109 |
| privasis | U-DOC | 5 | other | SUPPORTED | 642 | 106 | 0.526 | 740 | 0.019 | 0 |
| privasis | U-TEXT | 5 | other | SUPPORTED | 570 | 102 | 0.488 | 740 | 0.000 | 0 |
| privasis | SIZE | 5 | other | SUPPORTED | 910 | 106 | 0.585 | 740 | 0.029 | 58 |
| privasis | RAND | 5 | rand_cohort_5 | SUPPORTED | 806 | 106 | 0.558 | 388 | 0.000 | 0 |
| privasis | U-LABEL | 6 | temporal_age | SUPPORTED | 1812 | 209 | 0.661 | 646 | 0.000 | 100 |
| privasis | U-DOC | 6 | temporal_age | SUPPORTED | 730 | 112 | 0.485 | 646 | 0.000 | 0 |
| privasis | U-TEXT | 6 | temporal_age | SUPPORTED | 672 | 112 | 0.473 | 646 | 0.000 | 0 |
| privasis | SIZE | 6 | temporal_age | SUPPORTED | 1012 | 112 | 0.599 | 646 | 0.000 | 51 |
| privasis | RAND | 6 | rand_cohort_6 | SUPPORTED | 846 | 112 | 0.572 | 376 | 0.000 | 0 |

### T6b. Fold Mean ± SD Across Regimes (All Predeclared Arms A0–A7)
| BB | Dataset | Regime | Arm | Status | AUROC (mean±SD) | Macro-F1 | WP AUROC | Strict HK | App AUROC | Top-1 | MRR | n_tot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | REG | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3826 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B1 | quasileak | REG_on_held | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3825 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B1 | quasileak | U-LABEL | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3825 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B1 | quasileak | U-DOC | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3825 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B1 | quasileak | U-TEXT | A0_prior | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3825 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B1 | quasileak | RAND | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3827 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B1 | quasileak | REG | A0_uniform | COMPLETED | 0.6803 ± 0.0000 | 0.6270 | 0.5000 | 0.7462 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | quasileak | REG_on_held | A0_uniform | COMPLETED | 0.6801 ± 0.0678 | 0.6259 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B1 | quasileak | U-LABEL | A0_uniform | COMPLETED | 0.6801 ± 0.0678 | 0.6128 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B1 | quasileak | U-DOC | A0_uniform | COMPLETED | 0.6801 ± 0.0678 | 0.6253 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B1 | quasileak | U-TEXT | A0_uniform | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A0_uniform | COMPLETED | 0.6801 ± 0.0678 | 0.6259 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B1 | quasileak | RAND | A0_uniform | COMPLETED | 0.6820 ± 0.0196 | 0.6277 | 0.5000 | 0.7475 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | quasileak | REG | A1_cos_raw | COMPLETED | 0.6832 ± 0.0000 | 0.6280 | 0.5639 | 0.7501 | 0.5004 | 0.1275 | 0.3479 | 1772 |
| B1 | quasileak | REG_on_held | A1_cos_raw | COMPLETED | 0.6823 ± 0.0508 | 0.6270 | 0.5810 | 0.7454 | 0.5007 | 0.1314 | 0.3503 | 1772 |
| B1 | quasileak | U-LABEL | A1_cos_raw | COMPLETED | 0.6823 ± 0.0508 | 0.5984 | 0.5810 | 0.7454 | 0.5007 | 0.1314 | 0.3503 | 1772 |
| B1 | quasileak | U-DOC | A1_cos_raw | COMPLETED | 0.6823 ± 0.0508 | 0.6081 | 0.5810 | 0.7454 | 0.5007 | 0.1314 | 0.3503 | 1772 |
| B1 | quasileak | U-TEXT | A1_cos_raw | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A1_cos_raw | COMPLETED | 0.6823 ± 0.0508 | 0.6273 | 0.5810 | 0.7454 | 0.5007 | 0.1314 | 0.3503 | 1772 |
| B1 | quasileak | RAND | A1_cos_raw | COMPLETED | 0.6847 ± 0.0215 | 0.6274 | 0.5649 | 0.7513 | 0.5005 | 0.1273 | 0.3478 | 1772 |
| B1 | quasileak | REG | A1_cos_hist | COMPLETED | 0.6870 ± 0.0000 | 0.6332 | 0.5402 | 0.7533 | 0.5644 | 0.1670 | 0.3860 | 1772 |
| B1 | quasileak | REG_on_held | A1_cos_hist | COMPLETED | 0.6861 ± 0.0653 | 0.6319 | 0.5253 | 0.7510 | 0.5650 | 0.1682 | 0.3868 | 1772 |
| B1 | quasileak | U-LABEL | A1_cos_hist | COMPLETED | 0.6863 ± 0.0644 | 0.6139 | 0.4913 | 0.7509 | 0.5541 | 0.1605 | 0.3754 | 1772 |
| B1 | quasileak | U-DOC | A1_cos_hist | COMPLETED | 0.6851 ± 0.0643 | 0.6280 | 0.5140 | 0.7495 | 0.5447 | 0.1616 | 0.3733 | 1772 |
| B1 | quasileak | U-TEXT | A1_cos_hist | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A1_cos_hist | COMPLETED | 0.6862 ± 0.0654 | 0.6336 | 0.5253 | 0.7512 | 0.5653 | 0.1692 | 0.3879 | 1772 |
| B1 | quasileak | RAND | A1_cos_hist | COMPLETED | 0.6884 ± 0.0190 | 0.6367 | 0.5404 | 0.7541 | 0.5642 | 0.1683 | 0.3870 | 1772 |
| B1 | quasileak | REG | A2_shared_pca256_cos | COMPLETED | 0.6820 ± 0.0000 | 0.6270 | 0.5579 | 0.7480 | 0.5057 | 0.1275 | 0.3406 | 1772 |
| B1 | quasileak | REG_on_held | A2_shared_pca256_cos | COMPLETED | 0.6817 ± 0.0521 | 0.6259 | 0.5794 | 0.7447 | 0.4945 | 0.1314 | 0.3429 | 1772 |
| B1 | quasileak | U-LABEL | A2_shared_pca256_cos | COMPLETED | 0.6816 ± 0.0521 | 0.5920 | 0.5794 | 0.7446 | 0.4871 | 0.1314 | 0.3336 | 1772 |
| B1 | quasileak | U-DOC | A2_shared_pca256_cos | COMPLETED | 0.6816 ± 0.0521 | 0.5926 | 0.5794 | 0.7446 | 0.4983 | 0.1314 | 0.3349 | 1772 |
| B1 | quasileak | U-TEXT | A2_shared_pca256_cos | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A2_shared_pca256_cos | COMPLETED | 0.6817 ± 0.0521 | 0.6298 | 0.5794 | 0.7448 | 0.4942 | 0.1314 | 0.3425 | 1772 |
| B1 | quasileak | RAND | A2_shared_pca256_cos | COMPLETED | 0.6830 ± 0.0212 | 0.6283 | 0.5608 | 0.7491 | 0.5056 | 0.1273 | 0.3403 | 1772 |
| B1 | quasileak | REG | A2_shared_rand256_cos | COMPLETED | 0.6830 ± 0.0000 | 0.6270 | 0.5424 | 0.7507 | 0.5003 | 0.1275 | 0.3499 | 1772 |
| B1 | quasileak | REG_on_held | A2_shared_rand256_cos | COMPLETED | 0.6813 ± 0.0505 | 0.6259 | 0.4971 | 0.7454 | 0.5004 | 0.1314 | 0.3528 | 1772 |
| B1 | quasileak | U-LABEL | A2_shared_rand256_cos | COMPLETED | 0.6824 ± 0.0524 | 0.6076 | 0.5123 | 0.7456 | 0.5006 | 0.1314 | 0.3494 | 1772 |
| B1 | quasileak | U-DOC | A2_shared_rand256_cos | COMPLETED | 0.6824 ± 0.0524 | 0.6087 | 0.5123 | 0.7456 | 0.5006 | 0.1314 | 0.3494 | 1772 |
| B1 | quasileak | U-TEXT | A2_shared_rand256_cos | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A2_shared_rand256_cos | COMPLETED | 0.6824 ± 0.0524 | 0.6192 | 0.5123 | 0.7456 | 0.5006 | 0.1314 | 0.3494 | 1772 |
| B1 | quasileak | RAND | A2_shared_rand256_cos | COMPLETED | 0.6836 ± 0.0213 | 0.6180 | 0.5269 | 0.7497 | 0.5004 | 0.1273 | 0.3472 | 1772 |
| B1 | quasileak | REG | A3_f3_256_sep_W | COMPLETED | 0.9435 ± 0.0000 | 0.8951 | 0.9277 | 0.9800 | 0.9566 | 0.8149 | 0.8869 | 1772 |
| B1 | quasileak | REG_on_held | A3_f3_256_sep_W | COMPLETED | 0.9420 ± 0.0256 | 0.8947 | 0.9245 | 0.9789 | 0.9558 | 0.8144 | 0.8866 | 1772 |
| B1 | quasileak | U-LABEL | A3_f3_256_sep_W | COMPLETED | 0.5020 ± 0.0580 | 0.4814 | 0.4971 | 0.5179 | 0.5111 | 0.0011 | 0.2485 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_W | COMPLETED | 0.5180 ± 0.0528 | 0.4986 | 0.5317 | 0.5473 | 0.5108 | 0.0101 | 0.2587 | 1772 |
| B1 | quasileak | U-TEXT | A3_f3_256_sep_W | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A3_f3_256_sep_W | COMPLETED | 0.9418 ± 0.0264 | 0.8969 | 0.9042 | 0.9786 | 0.9558 | 0.8133 | 0.8870 | 1772 |
| B1 | quasileak | RAND | A3_f3_256_sep_W | COMPLETED | 0.9430 ± 0.0132 | 0.8975 | 0.9315 | 0.9782 | 0.9558 | 0.8102 | 0.8855 | 1772 |
| B1 | quasileak | REG | A3_f3_256_sep_A | COMPLETED | 0.9635 ± 0.0000 | 0.9228 | 0.9567 | 0.9863 | 0.9739 | 0.8683 | 0.9221 | 1772 |
| B1 | quasileak | REG_on_held | A3_f3_256_sep_A | COMPLETED | 0.9626 ± 0.0144 | 0.9228 | 0.9464 | 0.9856 | 0.9736 | 0.8685 | 0.9222 | 1772 |
| B1 | quasileak | U-LABEL | A3_f3_256_sep_A | COMPLETED | 0.5047 ± 0.0596 | 0.4862 | 0.4871 | 0.5237 | 0.5134 | 0.0004 | 0.2476 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_A | COMPLETED | 0.5201 ± 0.0527 | 0.4896 | 0.5240 | 0.5482 | 0.5224 | 0.0004 | 0.2500 | 1772 |
| B1 | quasileak | U-TEXT | A3_f3_256_sep_A | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A3_f3_256_sep_A | COMPLETED | 0.9603 ± 0.0130 | 0.9143 | 0.9192 | 0.9865 | 0.9716 | 0.8614 | 0.9171 | 1772 |
| B1 | quasileak | RAND | A3_f3_256_sep_A | COMPLETED | 0.9642 ± 0.0126 | 0.9227 | 0.9465 | 0.9887 | 0.9717 | 0.8612 | 0.9185 | 1772 |
| B1 | quasileak | REG | A3_f3_256_shared_W | COMPLETED | 0.5655 ± 0.0000 | 0.5637 | 0.5000 | 0.6170 | 0.5015 | 0.1321 | 0.3451 | 1772 |
| B1 | quasileak | REG_on_held | A3_f3_256_shared_W | COMPLETED | 0.5663 ± 0.1142 | 0.5647 | 0.5000 | 0.6201 | 0.5000 | 0.1354 | 0.3469 | 1772 |
| B1 | quasileak | U-LABEL | A3_f3_256_shared_W | COMPLETED | 0.5663 ± 0.1142 | 0.5647 | 0.5000 | 0.6201 | 0.5050 | 0.1354 | 0.3535 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_shared_W | COMPLETED | 0.5663 ± 0.1142 | 0.5309 | 0.5000 | 0.6201 | 0.5050 | 0.1354 | 0.3535 | 1772 |
| B1 | quasileak | U-TEXT | A3_f3_256_shared_W | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A3_f3_256_shared_W | COMPLETED | 0.5663 ± 0.1142 | 0.5647 | 0.5000 | 0.6201 | 0.4962 | 0.1354 | 0.3407 | 1772 |
| B1 | quasileak | RAND | A3_f3_256_shared_W | COMPLETED | 0.5671 ± 0.0270 | 0.5641 | 0.5000 | 0.6163 | 0.4987 | 0.1316 | 0.3439 | 1772 |
| B1 | quasileak | REG | A3_f3_256_shared_A | COMPLETED | 0.7367 ± 0.0000 | 0.6884 | 0.6881 | 0.8215 | 0.5683 | 0.3965 | 0.5808 | 1772 |
| B1 | quasileak | REG_on_held | A3_f3_256_shared_A | COMPLETED | 0.7350 ± 0.0303 | 0.6890 | 0.6533 | 0.8237 | 0.5941 | 0.3985 | 0.5819 | 1772 |
| B1 | quasileak | U-LABEL | A3_f3_256_shared_A | COMPLETED | 0.5096 ± 0.0560 | 0.4984 | 0.4666 | 0.5276 | 0.2606 | 0.0000 | 0.1519 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_shared_A | COMPLETED | 0.5041 ± 0.0625 | 0.4905 | 0.4597 | 0.5179 | 0.2626 | 0.0000 | 0.1525 | 1772 |
| B1 | quasileak | U-TEXT | A3_f3_256_shared_A | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A3_f3_256_shared_A | COMPLETED | 0.7450 ± 0.0365 | 0.6901 | 0.6679 | 0.8243 | 0.6009 | 0.3971 | 0.5929 | 1772 |
| B1 | quasileak | RAND | A3_f3_256_shared_A | COMPLETED | 0.7401 ± 0.0138 | 0.6897 | 0.7090 | 0.8229 | 0.5696 | 0.3917 | 0.5849 | 1772 |
| B1 | quasileak | REG | A4_f3_full_W | COMPLETED | 0.9530 ± 0.0000 | 0.9117 | 0.9453 | 0.9865 | 0.9604 | 0.8292 | 0.8987 | 1772 |
| B1 | quasileak | REG_on_held | A4_f3_full_W | COMPLETED | 0.9525 ± 0.0092 | 0.9117 | 0.9173 | 0.9865 | 0.9602 | 0.8293 | 0.8987 | 1772 |
| B1 | quasileak | U-LABEL | A4_f3_full_W | COMPLETED | 0.5049 ± 0.0430 | 0.4771 | 0.5732 | 0.5128 | 0.5445 | 0.0035 | 0.2676 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_W | COMPLETED | 0.5067 ± 0.0589 | 0.4895 | 0.5320 | 0.5120 | 0.5040 | 0.0023 | 0.2514 | 1772 |
| B1 | quasileak | U-TEXT | A4_f3_full_W | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A4_f3_full_W | COMPLETED | 0.9576 ± 0.0136 | 0.9254 | 0.9544 | 0.9889 | 0.9616 | 0.8455 | 0.9067 | 1772 |
| B1 | quasileak | RAND | A4_f3_full_W | COMPLETED | 0.9588 ± 0.0056 | 0.9205 | 0.9501 | 0.9866 | 0.9595 | 0.8331 | 0.9012 | 1772 |
| B1 | quasileak | REG | A4_f3_full_A | COMPLETED | 0.9733 ± 0.0000 | 0.9386 | 0.9673 | 0.9921 | 0.9728 | 0.8785 | 0.9296 | 1772 |
| B1 | quasileak | REG_on_held | A4_f3_full_A | COMPLETED | 0.9725 ± 0.0091 | 0.9386 | 0.9624 | 0.9923 | 0.9733 | 0.8784 | 0.9296 | 1772 |
| B1 | quasileak | U-LABEL | A4_f3_full_A | COMPLETED | 0.4903 ± 0.0371 | 0.4675 | 0.5334 | 0.4919 | 0.5259 | 0.0000 | 0.2516 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_A | COMPLETED | 0.4980 ± 0.0546 | 0.4772 | 0.5275 | 0.4998 | 0.5124 | 0.0000 | 0.2451 | 1772 |
| B1 | quasileak | U-TEXT | A4_f3_full_A | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A4_f3_full_A | COMPLETED | 0.9661 ± 0.0082 | 0.9313 | 0.9544 | 0.9887 | 0.9692 | 0.8661 | 0.9222 | 1772 |
| B1 | quasileak | RAND | A4_f3_full_A | COMPLETED | 0.9709 ± 0.0089 | 0.9371 | 0.9582 | 0.9908 | 0.9697 | 0.8717 | 0.9259 | 1772 |
| B1 | quasileak | REG | A5_n1_logreg | COMPLETED | 0.8101 ± 0.0000 | 0.7329 | 0.7939 | 0.8290 | — | — | — | 1772 |
| B1 | quasileak | REG_on_held | A5_n1_logreg | COMPLETED | 0.8103 ± 0.0189 | 0.7326 | 0.8110 | 0.8308 | — | — | — | 1772 |
| B1 | quasileak | U-LABEL | A5_n1_logreg | COMPLETED | 0.7572 ± 0.0161 | 0.6777 | 0.7588 | 0.7730 | — | — | — | 1772 |
| B1 | quasileak | U-DOC | A5_n1_logreg | COMPLETED | 0.7650 ± 0.0096 | 0.6767 | 0.7344 | 0.7826 | — | — | — | 1772 |
| B1 | quasileak | U-TEXT | A5_n1_logreg | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A5_n1_logreg | COMPLETED | 0.8122 ± 0.0121 | 0.7232 | 0.8008 | 0.8341 | — | — | — | 1772 |
| B1 | quasileak | RAND | A5_n1_logreg | COMPLETED | 0.8089 ± 0.0160 | 0.7331 | 0.7804 | 0.8288 | — | — | — | 1772 |
| B1 | quasileak | REG | A6_ns_all_cos | COMPLETED | 0.6827 ± 0.0000 | 0.6283 | 0.5579 | 0.7492 | 0.5004 | 0.1275 | 0.3471 | 1772 |
| B1 | quasileak | REG_on_held | A6_ns_all_cos | COMPLETED | 0.6821 ± 0.0509 | 0.6273 | 0.5476 | 0.7451 | 0.5006 | 0.1314 | 0.3495 | 1772 |
| B1 | quasileak | U-LABEL | A6_ns_all_cos | COMPLETED | 0.6821 ± 0.0509 | 0.5991 | 0.5476 | 0.7451 | 0.5006 | 0.1314 | 0.3495 | 1772 |
| B1 | quasileak | U-DOC | A6_ns_all_cos | COMPLETED | 0.6821 ± 0.0509 | 0.6098 | 0.5476 | 0.7451 | 0.5006 | 0.1314 | 0.3495 | 1772 |
| B1 | quasileak | U-TEXT | A6_ns_all_cos | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A6_ns_all_cos | COMPLETED | 0.6821 ± 0.0509 | 0.6240 | 0.5476 | 0.7451 | 0.5006 | 0.1314 | 0.3495 | 1772 |
| B1 | quasileak | RAND | A6_ns_all_cos | COMPLETED | 0.6840 ± 0.0224 | 0.6262 | 0.5584 | 0.7499 | 0.5004 | 0.1273 | 0.3469 | 1772 |
| B1 | quasileak | REG | A6_ns_all_f3_W | COMPLETED | 0.9647 ± 0.0000 | 0.9294 | 0.9598 | 0.9909 | 0.9655 | 0.8563 | 0.9149 | 1772 |
| B1 | quasileak | REG_on_held | A6_ns_all_f3_W | COMPLETED | 0.9631 ± 0.0187 | 0.9295 | 0.9599 | 0.9896 | 0.9646 | 0.8561 | 0.9148 | 1772 |
| B1 | quasileak | U-LABEL | A6_ns_all_f3_W | COMPLETED | 0.4916 ± 0.0415 | 0.4669 | 0.5045 | 0.5003 | 0.5276 | 0.0027 | 0.2595 | 1772 |
| B1 | quasileak | U-DOC | A6_ns_all_f3_W | COMPLETED | 0.4990 ± 0.0399 | 0.4756 | 0.5090 | 0.5197 | 0.5168 | 0.0042 | 0.2556 | 1772 |
| B1 | quasileak | U-TEXT | A6_ns_all_f3_W | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A6_ns_all_f3_W | COMPLETED | 0.9583 ± 0.0172 | 0.9230 | 0.9451 | 0.9888 | 0.9589 | 0.8373 | 0.9031 | 1772 |
| B1 | quasileak | RAND | A6_ns_all_f3_W | COMPLETED | 0.9649 ± 0.0072 | 0.9235 | 0.9478 | 0.9905 | 0.9625 | 0.8494 | 0.9107 | 1772 |
| B1 | quasileak | REG | A6_ns_all_f3_A | COMPLETED | 0.9744 ± 0.0000 | 0.9463 | 0.9639 | 0.9937 | 0.9747 | 0.8804 | 0.9308 | 1772 |
| B1 | quasileak | REG_on_held | A6_ns_all_f3_A | COMPLETED | 0.9738 ± 0.0106 | 0.9463 | 0.9703 | 0.9940 | 0.9748 | 0.8805 | 0.9308 | 1772 |
| B1 | quasileak | U-LABEL | A6_ns_all_f3_A | COMPLETED | 0.5047 ± 0.0389 | 0.4770 | 0.5109 | 0.5113 | 0.5330 | 0.0008 | 0.2570 | 1772 |
| B1 | quasileak | U-DOC | A6_ns_all_f3_A | COMPLETED | 0.4951 ± 0.0590 | 0.4742 | 0.5160 | 0.5119 | 0.5315 | 0.0004 | 0.2536 | 1772 |
| B1 | quasileak | U-TEXT | A6_ns_all_f3_A | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A6_ns_all_f3_A | COMPLETED | 0.9708 ± 0.0087 | 0.9384 | 0.9586 | 0.9909 | 0.9720 | 0.8779 | 0.9290 | 1772 |
| B1 | quasileak | RAND | A6_ns_all_f3_A | COMPLETED | 0.9765 ± 0.0086 | 0.9456 | 0.9655 | 0.9942 | 0.9729 | 0.8868 | 0.9338 | 1772 |
| B1 | quasileak | REG | A6_ns_pair_cos | COMPLETED | 0.6980 ± 0.0000 | 0.6114 | 0.7347 | 0.7659 | 0.5601 | 0.3928 | 0.5746 | 1772 |
| B1 | quasileak | REG_on_held | A6_ns_pair_cos | COMPLETED | 0.6958 ± 0.0723 | 0.6101 | 0.7277 | 0.7615 | 0.5599 | 0.3919 | 0.5734 | 1772 |
| B1 | quasileak | U-LABEL | A6_ns_pair_cos | COMPLETED | 0.6958 ± 0.0723 | 0.6191 | 0.7277 | 0.7615 | 0.5599 | 0.3919 | 0.5734 | 1772 |
| B1 | quasileak | U-DOC | A6_ns_pair_cos | COMPLETED | 0.6958 ± 0.0723 | 0.6148 | 0.7277 | 0.7615 | 0.5599 | 0.3919 | 0.5734 | 1772 |
| B1 | quasileak | U-TEXT | A6_ns_pair_cos | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A6_ns_pair_cos | COMPLETED | 0.6958 ± 0.0723 | 0.6285 | 0.7277 | 0.7615 | 0.5599 | 0.3919 | 0.5734 | 1772 |
| B1 | quasileak | RAND | A6_ns_pair_cos | COMPLETED | 0.7000 ± 0.0196 | 0.6313 | 0.7351 | 0.7672 | 0.5604 | 0.3931 | 0.5750 | 1772 |
| B1 | quasileak | REG | A6_ns_pair_f3_W | COMPLETED | 0.9613 ± 0.0000 | 0.9238 | 0.9554 | 0.9868 | 0.9625 | 0.8465 | 0.9088 | 1772 |
| B1 | quasileak | REG_on_held | A6_ns_pair_f3_W | COMPLETED | 0.9594 ± 0.0215 | 0.9240 | 0.9379 | 0.9853 | 0.9623 | 0.8465 | 0.9088 | 1772 |
| B1 | quasileak | U-LABEL | A6_ns_pair_f3_W | COMPLETED | 0.4979 ± 0.0475 | 0.4744 | 0.5247 | 0.4979 | 0.4931 | 0.0015 | 0.2455 | 1772 |
| B1 | quasileak | U-DOC | A6_ns_pair_f3_W | COMPLETED | 0.4966 ± 0.0571 | 0.4757 | 0.5011 | 0.4976 | 0.4880 | 0.0015 | 0.2387 | 1772 |
| B1 | quasileak | U-TEXT | A6_ns_pair_f3_W | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A6_ns_pair_f3_W | COMPLETED | 0.9562 ± 0.0185 | 0.9183 | 0.9341 | 0.9871 | 0.9607 | 0.8333 | 0.9005 | 1772 |
| B1 | quasileak | RAND | A6_ns_pair_f3_W | COMPLETED | 0.9641 ± 0.0072 | 0.9281 | 0.9533 | 0.9919 | 0.9623 | 0.8444 | 0.9082 | 1772 |
| B1 | quasileak | REG | A6_ns_pair_f3_A | COMPLETED | 0.9726 ± 0.0000 | 0.9340 | 0.9689 | 0.9917 | 0.9703 | 0.8687 | 0.9241 | 1772 |
| B1 | quasileak | REG_on_held | A6_ns_pair_f3_A | COMPLETED | 0.9709 ± 0.0126 | 0.9344 | 0.9430 | 0.9917 | 0.9703 | 0.8690 | 0.9242 | 1772 |
| B1 | quasileak | U-LABEL | A6_ns_pair_f3_A | COMPLETED | 0.4920 ± 0.0425 | 0.4722 | 0.4998 | 0.4974 | 0.5185 | 0.0000 | 0.2490 | 1772 |
| B1 | quasileak | U-DOC | A6_ns_pair_f3_A | COMPLETED | 0.4884 ± 0.0475 | 0.4633 | 0.4907 | 0.4984 | 0.5018 | 0.0000 | 0.2410 | 1772 |
| B1 | quasileak | U-TEXT | A6_ns_pair_f3_A | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A6_ns_pair_f3_A | COMPLETED | 0.9696 ± 0.0100 | 0.9359 | 0.9618 | 0.9899 | 0.9702 | 0.8767 | 0.9275 | 1772 |
| B1 | quasileak | RAND | A6_ns_pair_f3_A | COMPLETED | 0.9721 ± 0.0087 | 0.9373 | 0.9629 | 0.9923 | 0.9694 | 0.8784 | 0.9292 | 1772 |
| B1 | quasileak | REG | A7_lexical_bm25 | COMPLETED | 0.6803 ± 0.0000 | 0.6270 | 0.5000 | 0.7462 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | quasileak | REG_on_held | A7_lexical_bm25 | COMPLETED | 0.6801 ± 0.0678 | 0.6259 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B1 | quasileak | U-LABEL | A7_lexical_bm25 | COMPLETED | 0.6801 ± 0.0678 | 0.6128 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B1 | quasileak | U-DOC | A7_lexical_bm25 | COMPLETED | 0.6801 ± 0.0678 | 0.6253 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B1 | quasileak | U-TEXT | A7_lexical_bm25 | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B1 | quasileak | SIZE | A7_lexical_bm25 | COMPLETED | 0.6801 ± 0.0678 | 0.6259 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B1 | quasileak | RAND | A7_lexical_bm25 | COMPLETED | 0.6820 ± 0.0196 | 0.6277 | 0.5000 | 0.7475 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | privasis | REG | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3918 | 0.5000 | 0.5000 | — | — | — | 1410 |
| B1 | privasis | REG_on_held | A0_prior | COMPLETED | 0.4603 ± 0.0805 | 0.3922 | 0.5000 | 0.4603 | — | — | — | 1410 |
| B1 | privasis | U-LABEL | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3922 | 0.5000 | 0.5000 | — | — | — | 1410 |
| B1 | privasis | U-DOC | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3746 | 0.5000 | 0.5000 | — | — | — | 1410 |
| B1 | privasis | U-TEXT | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3527 | 0.5000 | 0.5000 | — | — | — | 1410 |
| B1 | privasis | SIZE | A0_prior | COMPLETED | 0.5116 ± 0.0824 | 0.3922 | 0.5000 | 0.5116 | — | — | — | 1410 |
| B1 | privasis | RAND | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3917 | 0.5000 | 0.5000 | — | — | — | 1410 |
| B1 | privasis | REG | A0_uniform | COMPLETED | 0.7710 ± 0.0283 | 0.6992 | 0.5000 | 0.7710 | 0.5000 | 0.0348 | 0.2893 | 1410 |
| B1 | privasis | REG_on_held | A0_uniform | COMPLETED | 0.7837 ± 0.0506 | 0.7276 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B1 | privasis | U-LABEL | A0_uniform | COMPLETED | 0.7837 ± 0.0506 | 0.7095 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B1 | privasis | U-DOC | A0_uniform | COMPLETED | 0.7837 ± 0.0506 | 0.7072 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B1 | privasis | U-TEXT | A0_uniform | COMPLETED | 0.7837 ± 0.0506 | 0.7193 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B1 | privasis | SIZE | A0_uniform | COMPLETED | 0.7837 ± 0.0506 | 0.7231 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B1 | privasis | RAND | A0_uniform | COMPLETED | 0.7689 ± 0.0298 | 0.7101 | 0.5000 | 0.7689 | 0.5000 | 0.0365 | 0.2916 | 1410 |
| B1 | privasis | REG | A1_cos_raw | COMPLETED | 0.7895 ± 0.0321 | 0.6925 | 0.8572 | 0.7895 | 0.5499 | 0.2249 | 0.4560 | 1410 |
| B1 | privasis | REG_on_held | A1_cos_raw | COMPLETED | 0.7952 ± 0.0471 | 0.7254 | 0.8643 | 0.7952 | 0.5345 | 0.2174 | 0.4528 | 1410 |
| B1 | privasis | U-LABEL | A1_cos_raw | COMPLETED | 0.7951 ± 0.0456 | 0.7063 | 0.8691 | 0.7951 | 0.5552 | 0.2174 | 0.4528 | 1410 |
| B1 | privasis | U-DOC | A1_cos_raw | COMPLETED | 0.7950 ± 0.0441 | 0.7136 | 0.8707 | 0.7950 | 0.5552 | 0.2174 | 0.4528 | 1410 |
| B1 | privasis | U-TEXT | A1_cos_raw | COMPLETED | 0.7939 ± 0.0449 | 0.7343 | 0.8707 | 0.7939 | 0.5552 | 0.2174 | 0.4528 | 1410 |
| B1 | privasis | SIZE | A1_cos_raw | COMPLETED | 0.7925 ± 0.0452 | 0.7122 | 0.8676 | 0.7925 | 0.5377 | 0.2174 | 0.4528 | 1410 |
| B1 | privasis | RAND | A1_cos_raw | COMPLETED | 0.7846 ± 0.0316 | 0.7066 | 0.8575 | 0.7846 | 0.5438 | 0.2213 | 0.4551 | 1410 |
| B1 | privasis | REG | A1_cos_hist | COMPLETED | 0.9487 ± 0.0062 | 0.8658 | 0.9240 | 0.9487 | 0.8135 | 0.7387 | 0.8428 | 1410 |
| B1 | privasis | REG_on_held | A1_cos_hist | COMPLETED | 0.9496 ± 0.0157 | 0.8752 | 0.7819 | 0.9496 | 0.8149 | 0.7419 | 0.8442 | 1410 |
| B1 | privasis | U-LABEL | A1_cos_hist | COMPLETED | 0.9493 ± 0.0156 | 0.8647 | 0.7771 | 0.9493 | 0.8186 | 0.7410 | 0.8446 | 1410 |
| B1 | privasis | U-DOC | A1_cos_hist | COMPLETED | 0.9445 ± 0.0145 | 0.8679 | 0.7832 | 0.9445 | 0.8130 | 0.7348 | 0.8389 | 1410 |
| B1 | privasis | U-TEXT | A1_cos_hist | COMPLETED | 0.9470 ± 0.0164 | 0.8660 | 0.7832 | 0.9470 | 0.8128 | 0.7353 | 0.8391 | 1410 |
| B1 | privasis | SIZE | A1_cos_hist | COMPLETED | 0.9382 ± 0.0166 | 0.8396 | 0.8195 | 0.9382 | 0.8131 | 0.7445 | 0.8455 | 1410 |
| B1 | privasis | RAND | A1_cos_hist | COMPLETED | 0.9371 ± 0.0342 | 0.8510 | 0.9359 | 0.9371 | 0.8108 | 0.7379 | 0.8422 | 1410 |
| B1 | privasis | REG | A2_shared_pca256_cos | COMPLETED | 0.7429 ± 0.0400 | 0.6915 | 0.7536 | 0.7429 | 0.5175 | 0.1602 | 0.4028 | 1410 |
| B1 | privasis | REG_on_held | A2_shared_pca256_cos | COMPLETED | 0.7461 ± 0.0465 | 0.6995 | 0.6435 | 0.7461 | 0.4873 | 0.1616 | 0.4028 | 1410 |
| B1 | privasis | U-LABEL | A2_shared_pca256_cos | COMPLETED | 0.7380 ± 0.0754 | 0.6931 | 0.7534 | 0.7380 | 0.5202 | 0.1612 | 0.4020 | 1410 |
| B1 | privasis | U-DOC | A2_shared_pca256_cos | COMPLETED | 0.7651 ± 0.0536 | 0.7157 | 0.6689 | 0.7651 | 0.5199 | 0.1612 | 0.4011 | 1410 |
| B1 | privasis | U-TEXT | A2_shared_pca256_cos | COMPLETED | 0.7271 ± 0.0546 | 0.6963 | 0.6700 | 0.7271 | 0.5200 | 0.1617 | 0.4016 | 1410 |
| B1 | privasis | SIZE | A2_shared_pca256_cos | COMPLETED | 0.7220 ± 0.0588 | 0.6455 | 0.6425 | 0.7220 | 0.4969 | 0.1635 | 0.4053 | 1410 |
| B1 | privasis | RAND | A2_shared_pca256_cos | COMPLETED | 0.7488 ± 0.0425 | 0.6853 | 0.7762 | 0.7488 | 0.5186 | 0.1596 | 0.4044 | 1410 |
| B1 | privasis | REG | A2_shared_rand256_cos | COMPLETED | 0.7899 ± 0.0347 | 0.6921 | 0.8477 | 0.7899 | 0.5385 | 0.2339 | 0.4638 | 1410 |
| B1 | privasis | REG_on_held | A2_shared_rand256_cos | COMPLETED | 0.7938 ± 0.0460 | 0.7363 | 0.7974 | 0.7938 | 0.5268 | 0.2357 | 0.4651 | 1410 |
| B1 | privasis | U-LABEL | A2_shared_rand256_cos | COMPLETED | 0.7970 ± 0.0448 | 0.6966 | 0.8170 | 0.7970 | 0.5433 | 0.2289 | 0.4628 | 1410 |
| B1 | privasis | U-DOC | A2_shared_rand256_cos | COMPLETED | 0.7953 ± 0.0447 | 0.7208 | 0.8227 | 0.7953 | 0.5433 | 0.2289 | 0.4628 | 1410 |
| B1 | privasis | U-TEXT | A2_shared_rand256_cos | COMPLETED | 0.7955 ± 0.0439 | 0.7345 | 0.8241 | 0.7955 | 0.5433 | 0.2289 | 0.4628 | 1410 |
| B1 | privasis | SIZE | A2_shared_rand256_cos | COMPLETED | 0.7917 ± 0.0462 | 0.7132 | 0.8359 | 0.7917 | 0.5277 | 0.2176 | 0.4512 | 1410 |
| B1 | privasis | RAND | A2_shared_rand256_cos | COMPLETED | 0.7878 ± 0.0310 | 0.7194 | 0.8449 | 0.7878 | 0.5349 | 0.2268 | 0.4619 | 1410 |
| B1 | privasis | REG | A3_f3_256_sep_W | COMPLETED | 0.7628 ± 0.0310 | 0.6938 | 0.5228 | 0.7710 | 0.5111 | 0.2147 | 0.4264 | 1410 |
| B1 | privasis | REG_on_held | A3_f3_256_sep_W | COMPLETED | 0.7740 ± 0.0472 | 0.7076 | 0.5361 | 0.7813 | 0.5099 | 0.2131 | 0.4239 | 1410 |
| B1 | privasis | U-LABEL | A3_f3_256_sep_W | COMPLETED | 0.7757 ± 0.0411 | 0.6960 | 0.4826 | 0.7833 | 0.5008 | 0.1968 | 0.4188 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_W | COMPLETED | 0.7713 ± 0.0542 | 0.6946 | 0.5123 | 0.7804 | 0.5081 | 0.2094 | 0.4236 | 1410 |
| B1 | privasis | U-TEXT | A3_f3_256_sep_W | COMPLETED | 0.7587 ± 0.0644 | 0.6891 | 0.4686 | 0.7669 | 0.5108 | 0.2102 | 0.4272 | 1410 |
| B1 | privasis | SIZE | A3_f3_256_sep_W | COMPLETED | 0.7571 ± 0.0595 | 0.6584 | 0.5433 | 0.7706 | 0.5149 | 0.2189 | 0.4305 | 1410 |
| B1 | privasis | RAND | A3_f3_256_sep_W | COMPLETED | 0.7662 ± 0.0228 | 0.6978 | 0.5240 | 0.7803 | 0.5048 | 0.2025 | 0.4212 | 1410 |
| B1 | privasis | REG | A3_f3_256_sep_A | COMPLETED | 0.7656 ± 0.0324 | 0.6944 | 0.5669 | 0.7759 | 0.5739 | 0.2711 | 0.4820 | 1410 |
| B1 | privasis | REG_on_held | A3_f3_256_sep_A | COMPLETED | 0.7730 ± 0.0350 | 0.7049 | 0.5521 | 0.7853 | 0.5782 | 0.2665 | 0.4785 | 1410 |
| B1 | privasis | U-LABEL | A3_f3_256_sep_A | COMPLETED | 0.7808 ± 0.0414 | 0.7023 | 0.5284 | 0.7898 | 0.5284 | 0.2181 | 0.4391 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_A | COMPLETED | 0.7698 ± 0.0476 | 0.6892 | 0.5086 | 0.7831 | 0.5533 | 0.2427 | 0.4622 | 1410 |
| B1 | privasis | U-TEXT | A3_f3_256_sep_A | COMPLETED | 0.7792 ± 0.0483 | 0.6985 | 0.5484 | 0.7854 | 0.5445 | 0.2514 | 0.4613 | 1410 |
| B1 | privasis | SIZE | A3_f3_256_sep_A | COMPLETED | 0.7850 ± 0.0447 | 0.7100 | 0.5589 | 0.7914 | 0.5398 | 0.2323 | 0.4484 | 1410 |
| B1 | privasis | RAND | A3_f3_256_sep_A | COMPLETED | 0.7744 ± 0.0270 | 0.7054 | 0.5420 | 0.7824 | 0.5299 | 0.2257 | 0.4417 | 1410 |
| B1 | privasis | REG | A3_f3_256_shared_W | COMPLETED | 0.5862 ± 0.0350 | 0.5228 | 0.5040 | 0.6440 | 0.4446 | 0.1469 | 0.3729 | 1410 |
| B1 | privasis | REG_on_held | A3_f3_256_shared_W | COMPLETED | 0.5787 ± 0.0531 | 0.5065 | 0.4849 | 0.6149 | 0.4581 | 0.1501 | 0.3731 | 1410 |
| B1 | privasis | U-LABEL | A3_f3_256_shared_W | COMPLETED | 0.5622 ± 0.0613 | 0.4940 | 0.5207 | 0.5871 | 0.4298 | 0.1314 | 0.3633 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_shared_W | COMPLETED | 0.5859 ± 0.0482 | 0.5015 | 0.4706 | 0.6226 | 0.4524 | 0.1453 | 0.3746 | 1410 |
| B1 | privasis | U-TEXT | A3_f3_256_shared_W | COMPLETED | 0.5869 ± 0.0457 | 0.5273 | 0.4761 | 0.6124 | 0.4397 | 0.1516 | 0.3761 | 1410 |
| B1 | privasis | SIZE | A3_f3_256_shared_W | COMPLETED | 0.5925 ± 0.0350 | 0.4929 | 0.5066 | 0.6145 | 0.4419 | 0.1425 | 0.3717 | 1410 |
| B1 | privasis | RAND | A3_f3_256_shared_W | COMPLETED | 0.5846 ± 0.0440 | 0.5095 | 0.4824 | 0.6247 | 0.4366 | 0.1434 | 0.3718 | 1410 |
| B1 | privasis | REG | A3_f3_256_shared_A | COMPLETED | 0.6598 ± 0.0426 | 0.6110 | 0.5212 | 0.7004 | 0.5042 | 0.2382 | 0.4570 | 1410 |
| B1 | privasis | REG_on_held | A3_f3_256_shared_A | COMPLETED | 0.6525 ± 0.0437 | 0.6151 | 0.5286 | 0.6863 | 0.5088 | 0.2412 | 0.4600 | 1410 |
| B1 | privasis | U-LABEL | A3_f3_256_shared_A | COMPLETED | 0.6304 ± 0.0818 | 0.6044 | 0.4839 | 0.6498 | 0.4906 | 0.2283 | 0.4391 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_shared_A | COMPLETED | 0.6497 ± 0.0681 | 0.6067 | 0.5703 | 0.6851 | 0.5030 | 0.2176 | 0.4387 | 1410 |
| B1 | privasis | U-TEXT | A3_f3_256_shared_A | COMPLETED | 0.6477 ± 0.0581 | 0.6180 | 0.4924 | 0.6803 | 0.4876 | 0.2134 | 0.4326 | 1410 |
| B1 | privasis | SIZE | A3_f3_256_shared_A | COMPLETED | 0.6518 ± 0.0515 | 0.5948 | 0.5163 | 0.6916 | 0.4817 | 0.1944 | 0.4267 | 1410 |
| B1 | privasis | RAND | A3_f3_256_shared_A | COMPLETED | 0.6368 ± 0.0395 | 0.5966 | 0.5397 | 0.6766 | 0.4858 | 0.2121 | 0.4308 | 1410 |
| B1 | privasis | REG | A4_f3_full_W | COMPLETED | 0.8044 ± 0.0372 | 0.7142 | 0.7243 | 0.8389 | 0.6866 | 0.3743 | 0.5865 | 1410 |
| B1 | privasis | REG_on_held | A4_f3_full_W | COMPLETED | 0.7964 ± 0.0622 | 0.7225 | 0.7060 | 0.8365 | 0.6783 | 0.3638 | 0.5800 | 1410 |
| B1 | privasis | U-LABEL | A4_f3_full_W | COMPLETED | 0.8055 ± 0.0342 | 0.7151 | 0.7799 | 0.8472 | 0.6441 | 0.3107 | 0.5273 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_W | COMPLETED | 0.7242 ± 0.0556 | 0.6559 | 0.5567 | 0.7633 | 0.6078 | 0.2757 | 0.4957 | 1410 |
| B1 | privasis | U-TEXT | A4_f3_full_W | COMPLETED | 0.6900 ± 0.0742 | 0.6264 | 0.6087 | 0.7286 | 0.6183 | 0.2649 | 0.4874 | 1410 |
| B1 | privasis | SIZE | A4_f3_full_W | COMPLETED | 0.7569 ± 0.0843 | 0.6599 | 0.7142 | 0.7958 | 0.6486 | 0.3167 | 0.5408 | 1410 |
| B1 | privasis | RAND | A4_f3_full_W | COMPLETED | 0.7902 ± 0.0293 | 0.7055 | 0.6924 | 0.8279 | 0.6529 | 0.3570 | 0.5660 | 1410 |
| B1 | privasis | REG | A4_f3_full_A | COMPLETED | 0.8775 ± 0.0314 | 0.7910 | 0.8395 | 0.8994 | 0.7434 | 0.5209 | 0.6977 | 1410 |
| B1 | privasis | REG_on_held | A4_f3_full_A | COMPLETED | 0.8806 ± 0.0369 | 0.8009 | 0.7665 | 0.9043 | 0.7439 | 0.5378 | 0.7087 | 1410 |
| B1 | privasis | U-LABEL | A4_f3_full_A | COMPLETED | 0.8548 ± 0.0540 | 0.7564 | 0.8378 | 0.8824 | 0.7071 | 0.4096 | 0.6128 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_A | COMPLETED | 0.8254 ± 0.0609 | 0.7371 | 0.7036 | 0.8589 | 0.6809 | 0.3899 | 0.5986 | 1410 |
| B1 | privasis | U-TEXT | A4_f3_full_A | COMPLETED | 0.8242 ± 0.0492 | 0.7302 | 0.6838 | 0.8557 | 0.6692 | 0.3846 | 0.5961 | 1410 |
| B1 | privasis | SIZE | A4_f3_full_A | COMPLETED | 0.8610 ± 0.0542 | 0.7697 | 0.7516 | 0.8919 | 0.7149 | 0.4778 | 0.6652 | 1410 |
| B1 | privasis | RAND | A4_f3_full_A | COMPLETED | 0.8776 ± 0.0262 | 0.7763 | 0.8302 | 0.9036 | 0.7344 | 0.5220 | 0.6964 | 1410 |
| B1 | privasis | REG | A5_n1_logreg | COMPLETED | 0.9925 ± 0.0043 | 0.9617 | 0.9883 | 0.9925 | — | — | — | 1410 |
| B1 | privasis | REG_on_held | A5_n1_logreg | COMPLETED | 0.9949 ± 0.0040 | 0.9709 | 0.9865 | 0.9949 | — | — | — | 1410 |
| B1 | privasis | U-LABEL | A5_n1_logreg | COMPLETED | 0.9932 ± 0.0058 | 0.9547 | 0.9944 | 0.9932 | — | — | — | 1410 |
| B1 | privasis | U-DOC | A5_n1_logreg | COMPLETED | 0.9930 ± 0.0057 | 0.9575 | 0.9920 | 0.9930 | — | — | — | 1410 |
| B1 | privasis | U-TEXT | A5_n1_logreg | COMPLETED | 0.9928 ± 0.0069 | 0.9590 | 0.9903 | 0.9928 | — | — | — | 1410 |
| B1 | privasis | SIZE | A5_n1_logreg | COMPLETED | 0.9949 ± 0.0048 | 0.9665 | 0.9865 | 0.9949 | — | — | — | 1410 |
| B1 | privasis | RAND | A5_n1_logreg | COMPLETED | 0.9919 ± 0.0029 | 0.9550 | 0.9906 | 0.9919 | — | — | — | 1410 |
| B1 | privasis | REG | A6_ns_all_cos | COMPLETED | 0.7914 ± 0.0332 | 0.7010 | 0.8821 | 0.7914 | 0.6311 | 0.2220 | 0.4545 | 1410 |
| B1 | privasis | REG_on_held | A6_ns_all_cos | COMPLETED | 0.7947 ± 0.0463 | 0.7349 | 0.8925 | 0.7947 | 0.6299 | 0.2181 | 0.4529 | 1410 |
| B1 | privasis | U-LABEL | A6_ns_all_cos | COMPLETED | 0.7955 ± 0.0466 | 0.7198 | 0.8930 | 0.7955 | 0.6375 | 0.2181 | 0.4529 | 1410 |
| B1 | privasis | U-DOC | A6_ns_all_cos | COMPLETED | 0.7944 ± 0.0454 | 0.7159 | 0.8975 | 0.7944 | 0.6375 | 0.2181 | 0.4529 | 1410 |
| B1 | privasis | U-TEXT | A6_ns_all_cos | COMPLETED | 0.7943 ± 0.0449 | 0.7160 | 0.8930 | 0.7943 | 0.6375 | 0.2181 | 0.4529 | 1410 |
| B1 | privasis | SIZE | A6_ns_all_cos | COMPLETED | 0.7924 ± 0.0461 | 0.7131 | 0.8975 | 0.7924 | 0.6082 | 0.2181 | 0.4529 | 1410 |
| B1 | privasis | RAND | A6_ns_all_cos | COMPLETED | 0.7862 ± 0.0290 | 0.6997 | 0.8835 | 0.7862 | 0.6233 | 0.2175 | 0.4529 | 1410 |
| B1 | privasis | REG | A6_ns_all_f3_W | COMPLETED | 0.9141 ± 0.0226 | 0.8364 | 0.8939 | 0.9353 | 0.7717 | 0.4918 | 0.6677 | 1410 |
| B1 | privasis | REG_on_held | A6_ns_all_f3_W | COMPLETED | 0.9073 ± 0.0454 | 0.8369 | 0.8963 | 0.9340 | 0.7595 | 0.4870 | 0.6647 | 1410 |
| B1 | privasis | U-LABEL | A6_ns_all_f3_W | COMPLETED | 0.8904 ± 0.0349 | 0.8135 | 0.9057 | 0.9169 | 0.7183 | 0.3991 | 0.5990 | 1410 |
| B1 | privasis | U-DOC | A6_ns_all_f3_W | COMPLETED | 0.8007 ± 0.0622 | 0.7233 | 0.7033 | 0.8427 | 0.7150 | 0.3691 | 0.5712 | 1410 |
| B1 | privasis | U-TEXT | A6_ns_all_f3_W | COMPLETED | 0.7983 ± 0.0757 | 0.7270 | 0.7582 | 0.8348 | 0.7354 | 0.3849 | 0.5853 | 1410 |
| B1 | privasis | SIZE | A6_ns_all_f3_W | COMPLETED | 0.8650 ± 0.0502 | 0.7751 | 0.8266 | 0.9025 | 0.7208 | 0.4063 | 0.6082 | 1410 |
| B1 | privasis | RAND | A6_ns_all_f3_W | COMPLETED | 0.8966 ± 0.0234 | 0.8167 | 0.8740 | 0.9225 | 0.7612 | 0.4836 | 0.6596 | 1410 |
| B1 | privasis | REG | A6_ns_all_f3_A | COMPLETED | 0.9394 ± 0.0212 | 0.8461 | 0.9218 | 0.9500 | 0.8441 | 0.6728 | 0.7998 | 1410 |
| B1 | privasis | REG_on_held | A6_ns_all_f3_A | COMPLETED | 0.9420 ± 0.0332 | 0.8639 | 0.9256 | 0.9536 | 0.8391 | 0.6822 | 0.8053 | 1410 |
| B1 | privasis | U-LABEL | A6_ns_all_f3_A | COMPLETED | 0.9174 ± 0.0271 | 0.8280 | 0.9417 | 0.9315 | 0.8095 | 0.5400 | 0.7082 | 1410 |
| B1 | privasis | U-DOC | A6_ns_all_f3_A | COMPLETED | 0.8934 ± 0.0441 | 0.8095 | 0.8761 | 0.9211 | 0.7882 | 0.5333 | 0.7005 | 1410 |
| B1 | privasis | U-TEXT | A6_ns_all_f3_A | COMPLETED | 0.8861 ± 0.0435 | 0.7886 | 0.8408 | 0.9110 | 0.7962 | 0.5484 | 0.7068 | 1410 |
| B1 | privasis | SIZE | A6_ns_all_f3_A | COMPLETED | 0.9227 ± 0.0359 | 0.8241 | 0.8511 | 0.9472 | 0.8176 | 0.6205 | 0.7621 | 1410 |
| B1 | privasis | RAND | A6_ns_all_f3_A | COMPLETED | 0.9266 ± 0.0217 | 0.8391 | 0.9203 | 0.9434 | 0.8327 | 0.6517 | 0.7846 | 1410 |
| B1 | privasis | REG | A6_ns_pair_cos | COMPLETED | 0.8163 ± 0.0337 | 0.7160 | 0.7302 | 0.8163 | 0.5855 | 0.3320 | 0.5266 | 1410 |
| B1 | privasis | REG_on_held | A6_ns_pair_cos | COMPLETED | 0.8261 ± 0.0427 | 0.7152 | 0.8456 | 0.8261 | 0.5831 | 0.3425 | 0.5342 | 1410 |
| B1 | privasis | U-LABEL | A6_ns_pair_cos | COMPLETED | 0.8278 ± 0.0445 | 0.7620 | 0.8138 | 0.8278 | 0.5914 | 0.3425 | 0.5342 | 1410 |
| B1 | privasis | U-DOC | A6_ns_pair_cos | COMPLETED | 0.8175 ± 0.0469 | 0.7460 | 0.8124 | 0.8175 | 0.5914 | 0.3425 | 0.5342 | 1410 |
| B1 | privasis | U-TEXT | A6_ns_pair_cos | COMPLETED | 0.8216 ± 0.0516 | 0.7514 | 0.8124 | 0.8216 | 0.5914 | 0.3425 | 0.5342 | 1410 |
| B1 | privasis | SIZE | A6_ns_pair_cos | COMPLETED | 0.8180 ± 0.0423 | 0.7433 | 0.8138 | 0.8180 | 0.5779 | 0.3425 | 0.5342 | 1410 |
| B1 | privasis | RAND | A6_ns_pair_cos | COMPLETED | 0.8116 ± 0.0298 | 0.7470 | 0.7321 | 0.8116 | 0.5786 | 0.3266 | 0.5238 | 1410 |
| B1 | privasis | REG | A6_ns_pair_f3_W | COMPLETED | 0.9564 ± 0.0093 | 0.8713 | 0.9367 | 0.9686 | 0.8282 | 0.7272 | 0.8294 | 1410 |
| B1 | privasis | REG_on_held | A6_ns_pair_f3_W | COMPLETED | 0.9526 ± 0.0189 | 0.8710 | 0.9052 | 0.9688 | 0.8285 | 0.7223 | 0.8264 | 1410 |
| B1 | privasis | U-LABEL | A6_ns_pair_f3_W | COMPLETED | 0.9194 ± 0.0485 | 0.8265 | 0.8719 | 0.9443 | 0.7334 | 0.5819 | 0.7137 | 1410 |
| B1 | privasis | U-DOC | A6_ns_pair_f3_W | COMPLETED | 0.8766 ± 0.0842 | 0.7882 | 0.8023 | 0.9087 | 0.7906 | 0.6437 | 0.7733 | 1410 |
| B1 | privasis | U-TEXT | A6_ns_pair_f3_W | COMPLETED | 0.8668 ± 0.0957 | 0.7685 | 0.8045 | 0.8970 | 0.7988 | 0.6397 | 0.7684 | 1410 |
| B1 | privasis | SIZE | A6_ns_pair_f3_W | COMPLETED | 0.9211 ± 0.0261 | 0.8267 | 0.9462 | 0.9455 | 0.7966 | 0.6954 | 0.8043 | 1410 |
| B1 | privasis | RAND | A6_ns_pair_f3_W | COMPLETED | 0.9322 ± 0.0297 | 0.8449 | 0.9191 | 0.9465 | 0.8112 | 0.7092 | 0.8162 | 1410 |
| B1 | privasis | REG | A6_ns_pair_f3_A | COMPLETED | 0.9603 ± 0.0159 | 0.8711 | 0.9392 | 0.9691 | 0.8864 | 0.8353 | 0.9020 | 1410 |
| B1 | privasis | REG_on_held | A6_ns_pair_f3_A | COMPLETED | 0.9613 ± 0.0106 | 0.8740 | 0.9230 | 0.9709 | 0.8869 | 0.8392 | 0.9044 | 1410 |
| B1 | privasis | U-LABEL | A6_ns_pair_f3_A | COMPLETED | 0.9310 ± 0.0396 | 0.8345 | 0.8538 | 0.9546 | 0.8056 | 0.6835 | 0.7884 | 1410 |
| B1 | privasis | U-DOC | A6_ns_pair_f3_A | COMPLETED | 0.9499 ± 0.0198 | 0.8620 | 0.8678 | 0.9660 | 0.8521 | 0.7513 | 0.8471 | 1410 |
| B1 | privasis | U-TEXT | A6_ns_pair_f3_A | COMPLETED | 0.9282 ± 0.0317 | 0.8237 | 0.8387 | 0.9451 | 0.8233 | 0.7166 | 0.8207 | 1410 |
| B1 | privasis | SIZE | A6_ns_pair_f3_A | COMPLETED | 0.9564 ± 0.0154 | 0.8690 | 0.8713 | 0.9680 | 0.8691 | 0.7966 | 0.8782 | 1410 |
| B1 | privasis | RAND | A6_ns_pair_f3_A | COMPLETED | 0.9617 ± 0.0154 | 0.8811 | 0.9532 | 0.9697 | 0.8742 | 0.7961 | 0.8782 | 1410 |
| B1 | privasis | REG | A7_lexical_bm25 | COMPLETED | 0.7710 ± 0.0283 | 0.6992 | 0.5000 | 0.7710 | 0.5000 | 0.0348 | 0.2893 | 1410 |
| B1 | privasis | REG_on_held | A7_lexical_bm25 | COMPLETED | 0.7837 ± 0.0506 | 0.7276 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B1 | privasis | U-LABEL | A7_lexical_bm25 | COMPLETED | 0.7837 ± 0.0506 | 0.7095 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B1 | privasis | U-DOC | A7_lexical_bm25 | COMPLETED | 0.7837 ± 0.0506 | 0.7072 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B1 | privasis | U-TEXT | A7_lexical_bm25 | COMPLETED | 0.7837 ± 0.0506 | 0.7193 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B1 | privasis | SIZE | A7_lexical_bm25 | COMPLETED | 0.7837 ± 0.0506 | 0.7231 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B1 | privasis | RAND | A7_lexical_bm25 | COMPLETED | 0.7689 ± 0.0298 | 0.7101 | 0.5000 | 0.7689 | 0.5000 | 0.0365 | 0.2916 | 1410 |
| B2 | quasileak | REG | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3826 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B2 | quasileak | REG_on_held | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3825 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B2 | quasileak | U-LABEL | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3825 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B2 | quasileak | U-DOC | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3825 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B2 | quasileak | U-TEXT | A0_prior | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3825 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B2 | quasileak | RAND | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3827 | 0.5000 | 0.5000 | — | — | — | 1772 |
| B2 | quasileak | REG | A0_uniform | COMPLETED | 0.6803 ± 0.0000 | 0.6270 | 0.5000 | 0.7462 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | quasileak | REG_on_held | A0_uniform | COMPLETED | 0.6801 ± 0.0678 | 0.6259 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B2 | quasileak | U-LABEL | A0_uniform | COMPLETED | 0.6801 ± 0.0678 | 0.6128 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B2 | quasileak | U-DOC | A0_uniform | COMPLETED | 0.6801 ± 0.0678 | 0.6253 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B2 | quasileak | U-TEXT | A0_uniform | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A0_uniform | COMPLETED | 0.6801 ± 0.0678 | 0.6259 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B2 | quasileak | RAND | A0_uniform | COMPLETED | 0.6820 ± 0.0196 | 0.6277 | 0.5000 | 0.7475 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | quasileak | REG | A1_cos_raw | COMPLETED | 0.6858 ± 0.0000 | 0.6213 | 0.6778 | 0.7517 | 0.5071 | 0.1275 | 0.3898 | 1772 |
| B2 | quasileak | REG_on_held | A1_cos_raw | COMPLETED | 0.6846 ± 0.0503 | 0.6203 | 0.7013 | 0.7473 | 0.5088 | 0.1314 | 0.3916 | 1772 |
| B2 | quasileak | U-LABEL | A1_cos_raw | COMPLETED | 0.6846 ± 0.0503 | 0.6108 | 0.7013 | 0.7473 | 0.5088 | 0.1314 | 0.3916 | 1772 |
| B2 | quasileak | U-DOC | A1_cos_raw | COMPLETED | 0.6846 ± 0.0503 | 0.6056 | 0.7013 | 0.7473 | 0.5088 | 0.1314 | 0.3916 | 1772 |
| B2 | quasileak | U-TEXT | A1_cos_raw | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A1_cos_raw | COMPLETED | 0.6846 ± 0.0503 | 0.6256 | 0.7013 | 0.7473 | 0.5088 | 0.1314 | 0.3916 | 1772 |
| B2 | quasileak | RAND | A1_cos_raw | COMPLETED | 0.6878 ± 0.0211 | 0.6273 | 0.6772 | 0.7536 | 0.5073 | 0.1273 | 0.3896 | 1772 |
| B2 | quasileak | REG | A1_cos_hist | COMPLETED | 0.7459 ± 0.0000 | 0.6623 | 0.7093 | 0.8037 | 0.7130 | 0.3454 | 0.5417 | 1772 |
| B2 | quasileak | REG_on_held | A1_cos_hist | COMPLETED | 0.7459 ± 0.0450 | 0.6617 | 0.6332 | 0.8026 | 0.7117 | 0.3465 | 0.5425 | 1772 |
| B2 | quasileak | U-LABEL | A1_cos_hist | COMPLETED | 0.7610 ± 0.0502 | 0.6795 | 0.6440 | 0.8179 | 0.7336 | 0.3758 | 0.5645 | 1772 |
| B2 | quasileak | U-DOC | A1_cos_hist | COMPLETED | 0.7250 ± 0.0442 | 0.6513 | 0.6105 | 0.7905 | 0.7318 | 0.3712 | 0.5623 | 1772 |
| B2 | quasileak | U-TEXT | A1_cos_hist | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A1_cos_hist | COMPLETED | 0.7453 ± 0.0439 | 0.6591 | 0.6332 | 0.8021 | 0.7117 | 0.3476 | 0.5430 | 1772 |
| B2 | quasileak | RAND | A1_cos_hist | COMPLETED | 0.7487 ± 0.0198 | 0.6688 | 0.7093 | 0.8058 | 0.7127 | 0.3436 | 0.5405 | 1772 |
| B2 | quasileak | REG | A2_shared_pca256_cos | COMPLETED | 0.6863 ± 0.0000 | 0.6306 | 0.6516 | 0.7522 | 0.5724 | 0.1275 | 0.4248 | 1772 |
| B2 | quasileak | REG_on_held | A2_shared_pca256_cos | COMPLETED | 0.6842 ± 0.0492 | 0.6293 | 0.6628 | 0.7470 | 0.5736 | 0.1314 | 0.4286 | 1772 |
| B2 | quasileak | U-LABEL | A2_shared_pca256_cos | COMPLETED | 0.6845 ± 0.0492 | 0.5987 | 0.6646 | 0.7474 | 0.5862 | 0.1314 | 0.4368 | 1772 |
| B2 | quasileak | U-DOC | A2_shared_pca256_cos | COMPLETED | 0.6845 ± 0.0492 | 0.6103 | 0.6646 | 0.7474 | 0.5883 | 0.1314 | 0.4377 | 1772 |
| B2 | quasileak | U-TEXT | A2_shared_pca256_cos | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A2_shared_pca256_cos | COMPLETED | 0.6842 ± 0.0492 | 0.6265 | 0.6628 | 0.7470 | 0.5741 | 0.1314 | 0.4287 | 1772 |
| B2 | quasileak | RAND | A2_shared_pca256_cos | COMPLETED | 0.6874 ± 0.0205 | 0.6303 | 0.6544 | 0.7532 | 0.5722 | 0.1273 | 0.4246 | 1772 |
| B2 | quasileak | REG | A2_shared_rand256_cos | COMPLETED | 0.6848 ± 0.0000 | 0.6164 | 0.6196 | 0.7499 | 0.5024 | 0.1275 | 0.3595 | 1772 |
| B2 | quasileak | REG_on_held | A2_shared_rand256_cos | COMPLETED | 0.6842 ± 0.0525 | 0.6150 | 0.6605 | 0.7464 | 0.5015 | 0.1314 | 0.3611 | 1772 |
| B2 | quasileak | U-LABEL | A2_shared_rand256_cos | COMPLETED | 0.6839 ± 0.0503 | 0.5971 | 0.6492 | 0.7453 | 0.5025 | 0.1314 | 0.3371 | 1772 |
| B2 | quasileak | U-DOC | A2_shared_rand256_cos | COMPLETED | 0.6839 ± 0.0503 | 0.6124 | 0.6492 | 0.7454 | 0.5025 | 0.1314 | 0.3371 | 1772 |
| B2 | quasileak | U-TEXT | A2_shared_rand256_cos | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A2_shared_rand256_cos | COMPLETED | 0.6839 ± 0.0503 | 0.6226 | 0.6492 | 0.7454 | 0.5025 | 0.1314 | 0.3371 | 1772 |
| B2 | quasileak | RAND | A2_shared_rand256_cos | COMPLETED | 0.6869 ± 0.0218 | 0.6276 | 0.6303 | 0.7515 | 0.5034 | 0.1273 | 0.3630 | 1772 |
| B2 | quasileak | REG | A3_f3_256_sep_W | COMPLETED | 0.9668 ± 0.0000 | 0.9259 | 0.9554 | 0.9934 | 0.9694 | 0.8642 | 0.9196 | 1772 |
| B2 | quasileak | REG_on_held | A3_f3_256_sep_W | COMPLETED | 0.9656 ± 0.0158 | 0.9257 | 0.9468 | 0.9941 | 0.9689 | 0.8639 | 0.9194 | 1772 |
| B2 | quasileak | U-LABEL | A3_f3_256_sep_W | COMPLETED | 0.5119 ± 0.0362 | 0.4950 | 0.5349 | 0.5472 | 0.5235 | 0.0027 | 0.2544 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_W | COMPLETED | 0.5240 ± 0.0415 | 0.5088 | 0.5851 | 0.5605 | 0.5336 | 0.0079 | 0.2673 | 1772 |
| B2 | quasileak | U-TEXT | A3_f3_256_sep_W | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A3_f3_256_sep_W | COMPLETED | 0.9643 ± 0.0105 | 0.9224 | 0.9355 | 0.9940 | 0.9662 | 0.8538 | 0.9127 | 1772 |
| B2 | quasileak | RAND | A3_f3_256_sep_W | COMPLETED | 0.9648 ± 0.0082 | 0.9210 | 0.9578 | 0.9919 | 0.9653 | 0.8473 | 0.9081 | 1772 |
| B2 | quasileak | REG | A3_f3_256_sep_A | COMPLETED | 0.9777 ± 0.0000 | 0.9404 | 0.9677 | 0.9957 | 0.9807 | 0.9052 | 0.9442 | 1772 |
| B2 | quasileak | REG_on_held | A3_f3_256_sep_A | COMPLETED | 0.9769 ± 0.0076 | 0.9403 | 0.9398 | 0.9962 | 0.9805 | 0.9053 | 0.9443 | 1772 |
| B2 | quasileak | U-LABEL | A3_f3_256_sep_A | COMPLETED | 0.5123 ± 0.0381 | 0.4908 | 0.5312 | 0.5449 | 0.5386 | 0.0007 | 0.2563 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_A | COMPLETED | 0.5287 ± 0.0394 | 0.5022 | 0.5294 | 0.5685 | 0.5497 | 0.0004 | 0.2612 | 1772 |
| B2 | quasileak | U-TEXT | A3_f3_256_sep_A | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A3_f3_256_sep_A | COMPLETED | 0.9762 ± 0.0036 | 0.9414 | 0.9317 | 0.9967 | 0.9800 | 0.9052 | 0.9453 | 1772 |
| B2 | quasileak | RAND | A3_f3_256_sep_A | COMPLETED | 0.9780 ± 0.0062 | 0.9462 | 0.9693 | 0.9962 | 0.9793 | 0.9090 | 0.9460 | 1772 |
| B2 | quasileak | REG | A3_f3_256_shared_W | COMPLETED | 0.9480 ± 0.0000 | 0.8997 | 0.9435 | 0.9867 | 0.6351 | 0.7897 | 0.8529 | 1772 |
| B2 | quasileak | REG_on_held | A3_f3_256_shared_W | COMPLETED | 0.9403 ± 0.0529 | 0.8980 | 0.9380 | 0.9814 | 0.6797 | 0.7872 | 0.8508 | 1772 |
| B2 | quasileak | U-LABEL | A3_f3_256_shared_W | COMPLETED | 0.5066 ± 0.0441 | 0.4898 | 0.5263 | 0.5338 | 0.3539 | 0.0000 | 0.1674 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_shared_W | COMPLETED | 0.5256 ± 0.0666 | 0.5050 | 0.5860 | 0.5657 | 0.3070 | 0.0000 | 0.1570 | 1772 |
| B2 | quasileak | U-TEXT | A3_f3_256_shared_W | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A3_f3_256_shared_W | COMPLETED | 0.8225 ± 0.1166 | 0.7674 | 0.7837 | 0.9280 | 0.6280 | 0.4915 | 0.6384 | 1772 |
| B2 | quasileak | RAND | A3_f3_256_shared_W | COMPLETED | 0.8291 ± 0.0458 | 0.7687 | 0.7787 | 0.9662 | 0.6043 | 0.5125 | 0.6452 | 1772 |
| B2 | quasileak | REG | A3_f3_256_shared_A | COMPLETED | 0.9788 ± 0.0000 | 0.9500 | 0.9736 | 0.9955 | 0.7092 | 0.9011 | 0.9430 | 1772 |
| B2 | quasileak | REG_on_held | A3_f3_256_shared_A | COMPLETED | 0.9780 ± 0.0054 | 0.9499 | 0.9665 | 0.9957 | 0.7528 | 0.9013 | 0.9431 | 1772 |
| B2 | quasileak | U-LABEL | A3_f3_256_shared_A | COMPLETED | 0.4896 ± 0.0536 | 0.4878 | 0.5899 | 0.5105 | 0.2525 | 0.0000 | 0.1377 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_shared_A | COMPLETED | 0.5043 ± 0.0617 | 0.5021 | 0.5343 | 0.5285 | 0.2066 | 0.0000 | 0.1359 | 1772 |
| B2 | quasileak | U-TEXT | A3_f3_256_shared_A | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A3_f3_256_shared_A | COMPLETED | 0.9751 ± 0.0078 | 0.9429 | 0.9661 | 0.9964 | 0.7430 | 0.9015 | 0.9430 | 1772 |
| B2 | quasileak | RAND | A3_f3_256_shared_A | COMPLETED | 0.9791 ± 0.0082 | 0.9444 | 0.9720 | 0.9954 | 0.7009 | 0.9026 | 0.9433 | 1772 |
| B2 | quasileak | REG | A4_f3_full_W | COMPLETED | 0.9569 ± 0.0000 | 0.9356 | 0.9427 | 0.9912 | 0.9725 | 0.8597 | 0.9168 | 1772 |
| B2 | quasileak | REG_on_held | A4_f3_full_W | COMPLETED | 0.9562 ± 0.0136 | 0.9358 | 0.9640 | 0.9918 | 0.9717 | 0.8596 | 0.9167 | 1772 |
| B2 | quasileak | U-LABEL | A4_f3_full_W | COMPLETED | 0.4990 ± 0.0413 | 0.4796 | 0.5544 | 0.5028 | 0.4903 | 0.0019 | 0.2443 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_W | COMPLETED | 0.5034 ± 0.0376 | 0.4832 | 0.5251 | 0.5168 | 0.4437 | 0.0039 | 0.2309 | 1772 |
| B2 | quasileak | U-TEXT | A4_f3_full_W | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A4_f3_full_W | COMPLETED | 0.9532 ± 0.0164 | 0.9283 | 0.9476 | 0.9907 | 0.9682 | 0.8486 | 0.9123 | 1772 |
| B2 | quasileak | RAND | A4_f3_full_W | COMPLETED | 0.9582 ± 0.0070 | 0.9309 | 0.9532 | 0.9888 | 0.9676 | 0.8458 | 0.9090 | 1772 |
| B2 | quasileak | REG | A4_f3_full_A | COMPLETED | 0.9753 ± 0.0000 | 0.9474 | 0.9700 | 0.9957 | 0.9777 | 0.8939 | 0.9390 | 1772 |
| B2 | quasileak | REG_on_held | A4_f3_full_A | COMPLETED | 0.9749 ± 0.0063 | 0.9474 | 0.9595 | 0.9959 | 0.9774 | 0.8940 | 0.9391 | 1772 |
| B2 | quasileak | U-LABEL | A4_f3_full_A | COMPLETED | 0.4930 ± 0.0464 | 0.4754 | 0.5234 | 0.5045 | 0.5177 | 0.0011 | 0.2513 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_A | COMPLETED | 0.4961 ± 0.0486 | 0.4727 | 0.5205 | 0.5092 | 0.5161 | 0.0004 | 0.2472 | 1772 |
| B2 | quasileak | U-TEXT | A4_f3_full_A | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A4_f3_full_A | COMPLETED | 0.9686 ± 0.0051 | 0.9381 | 0.9669 | 0.9927 | 0.9757 | 0.8837 | 0.9329 | 1772 |
| B2 | quasileak | RAND | A4_f3_full_A | COMPLETED | 0.9706 ± 0.0038 | 0.9423 | 0.9679 | 0.9939 | 0.9762 | 0.8844 | 0.9339 | 1772 |
| B2 | quasileak | REG | A5_n1_logreg | COMPLETED | 0.6718 ± 0.0000 | 0.6140 | 0.6543 | 0.6945 | — | — | — | 1772 |
| B2 | quasileak | REG_on_held | A5_n1_logreg | COMPLETED | 0.6680 ± 0.0961 | 0.6120 | 0.6494 | 0.6866 | — | — | — | 1772 |
| B2 | quasileak | U-LABEL | A5_n1_logreg | COMPLETED | 0.5663 ± 0.0398 | 0.5214 | 0.5125 | 0.5756 | — | — | — | 1772 |
| B2 | quasileak | U-DOC | A5_n1_logreg | COMPLETED | 0.5927 ± 0.0435 | 0.5532 | 0.5183 | 0.6085 | — | — | — | 1772 |
| B2 | quasileak | U-TEXT | A5_n1_logreg | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A5_n1_logreg | COMPLETED | 0.6498 ± 0.0784 | 0.6004 | 0.6221 | 0.6634 | — | — | — | 1772 |
| B2 | quasileak | RAND | A5_n1_logreg | COMPLETED | 0.6665 ± 0.0175 | 0.6154 | 0.6408 | 0.6802 | — | — | — | 1772 |
| B2 | quasileak | REG | A6_ns_all_cos | COMPLETED | 0.6862 ± 0.0000 | 0.6290 | 0.6928 | 0.7522 | 0.5071 | 0.1275 | 0.3957 | 1772 |
| B2 | quasileak | REG_on_held | A6_ns_all_cos | COMPLETED | 0.6850 ± 0.0505 | 0.6278 | 0.6821 | 0.7476 | 0.5087 | 0.1314 | 0.3975 | 1772 |
| B2 | quasileak | U-LABEL | A6_ns_all_cos | COMPLETED | 0.6850 ± 0.0505 | 0.6074 | 0.6821 | 0.7477 | 0.5087 | 0.1314 | 0.3975 | 1772 |
| B2 | quasileak | U-DOC | A6_ns_all_cos | COMPLETED | 0.6850 ± 0.0505 | 0.5868 | 0.6821 | 0.7477 | 0.5087 | 0.1314 | 0.3975 | 1772 |
| B2 | quasileak | U-TEXT | A6_ns_all_cos | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A6_ns_all_cos | COMPLETED | 0.6849 ± 0.0505 | 0.6276 | 0.6821 | 0.7476 | 0.5087 | 0.1314 | 0.3975 | 1772 |
| B2 | quasileak | RAND | A6_ns_all_cos | COMPLETED | 0.6881 ± 0.0211 | 0.6294 | 0.6914 | 0.7542 | 0.5071 | 0.1273 | 0.3955 | 1772 |
| B2 | quasileak | REG | A6_ns_all_f3_W | COMPLETED | 0.9514 ± 0.0000 | 0.9310 | 0.9420 | 0.9892 | 0.9723 | 0.8600 | 0.9177 | 1772 |
| B2 | quasileak | REG_on_held | A6_ns_all_f3_W | COMPLETED | 0.9501 ± 0.0207 | 0.9309 | 0.9620 | 0.9884 | 0.9712 | 0.8594 | 0.9174 | 1772 |
| B2 | quasileak | U-LABEL | A6_ns_all_f3_W | COMPLETED | 0.4994 ± 0.0383 | 0.4848 | 0.5547 | 0.5130 | 0.4917 | 0.0038 | 0.2464 | 1772 |
| B2 | quasileak | U-DOC | A6_ns_all_f3_W | COMPLETED | 0.4930 ± 0.0298 | 0.4783 | 0.5213 | 0.5150 | 0.5089 | 0.0026 | 0.2506 | 1772 |
| B2 | quasileak | U-TEXT | A6_ns_all_f3_W | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A6_ns_all_f3_W | COMPLETED | 0.9499 ± 0.0176 | 0.9244 | 0.9344 | 0.9906 | 0.9641 | 0.8440 | 0.9085 | 1772 |
| B2 | quasileak | RAND | A6_ns_all_f3_W | COMPLETED | 0.9521 ± 0.0026 | 0.9241 | 0.9511 | 0.9914 | 0.9673 | 0.8460 | 0.9097 | 1772 |
| B2 | quasileak | REG | A6_ns_all_f3_A | COMPLETED | 0.9752 ± 0.0000 | 0.9498 | 0.9657 | 0.9954 | 0.9795 | 0.9011 | 0.9427 | 1772 |
| B2 | quasileak | REG_on_held | A6_ns_all_f3_A | COMPLETED | 0.9746 ± 0.0076 | 0.9498 | 0.9716 | 0.9957 | 0.9789 | 0.9012 | 0.9428 | 1772 |
| B2 | quasileak | U-LABEL | A6_ns_all_f3_A | COMPLETED | 0.4970 ± 0.0574 | 0.4734 | 0.5263 | 0.5120 | 0.4870 | 0.0000 | 0.2372 | 1772 |
| B2 | quasileak | U-DOC | A6_ns_all_f3_A | COMPLETED | 0.4994 ± 0.0455 | 0.4789 | 0.5403 | 0.5128 | 0.5079 | 0.0000 | 0.2457 | 1772 |
| B2 | quasileak | U-TEXT | A6_ns_all_f3_A | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A6_ns_all_f3_A | COMPLETED | 0.9715 ± 0.0074 | 0.9465 | 0.9651 | 0.9916 | 0.9773 | 0.8987 | 0.9410 | 1772 |
| B2 | quasileak | RAND | A6_ns_all_f3_A | COMPLETED | 0.9738 ± 0.0039 | 0.9475 | 0.9673 | 0.9948 | 0.9784 | 0.8950 | 0.9399 | 1772 |
| B2 | quasileak | REG | A6_ns_pair_cos | COMPLETED | 0.6796 ± 0.0000 | 0.6159 | 0.5439 | 0.7450 | 0.5003 | 0.1287 | 0.3403 | 1772 |
| B2 | quasileak | REG_on_held | A6_ns_pair_cos | COMPLETED | 0.6794 ± 0.0477 | 0.6148 | 0.4744 | 0.7416 | 0.5022 | 0.1325 | 0.3446 | 1772 |
| B2 | quasileak | U-LABEL | A6_ns_pair_cos | COMPLETED | 0.6795 ± 0.0477 | 0.5936 | 0.4744 | 0.7416 | 0.5022 | 0.1325 | 0.3446 | 1772 |
| B2 | quasileak | U-DOC | A6_ns_pair_cos | COMPLETED | 0.6794 ± 0.0477 | 0.6026 | 0.4744 | 0.7416 | 0.5022 | 0.1325 | 0.3446 | 1772 |
| B2 | quasileak | U-TEXT | A6_ns_pair_cos | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A6_ns_pair_cos | COMPLETED | 0.6794 ± 0.0477 | 0.6209 | 0.4744 | 0.7416 | 0.5022 | 0.1325 | 0.3446 | 1772 |
| B2 | quasileak | RAND | A6_ns_pair_cos | COMPLETED | 0.6807 ± 0.0199 | 0.6218 | 0.5445 | 0.7454 | 0.4995 | 0.1287 | 0.3402 | 1772 |
| B2 | quasileak | REG | A6_ns_pair_f3_W | COMPLETED | 0.9595 ± 0.0000 | 0.9264 | 0.9527 | 0.9887 | 0.9696 | 0.8574 | 0.9160 | 1772 |
| B2 | quasileak | REG_on_held | A6_ns_pair_f3_W | COMPLETED | 0.9582 ± 0.0139 | 0.9265 | 0.9508 | 0.9891 | 0.9692 | 0.8575 | 0.9160 | 1772 |
| B2 | quasileak | U-LABEL | A6_ns_pair_f3_W | COMPLETED | 0.4942 ± 0.0395 | 0.4758 | 0.5306 | 0.5103 | 0.5073 | 0.0057 | 0.2541 | 1772 |
| B2 | quasileak | U-DOC | A6_ns_pair_f3_W | COMPLETED | 0.4954 ± 0.0468 | 0.4862 | 0.5491 | 0.5028 | 0.4750 | 0.0012 | 0.2371 | 1772 |
| B2 | quasileak | U-TEXT | A6_ns_pair_f3_W | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A6_ns_pair_f3_W | COMPLETED | 0.9522 ± 0.0178 | 0.9267 | 0.9433 | 0.9907 | 0.9683 | 0.8580 | 0.9151 | 1772 |
| B2 | quasileak | RAND | A6_ns_pair_f3_W | COMPLETED | 0.9524 ± 0.0069 | 0.9267 | 0.9484 | 0.9886 | 0.9712 | 0.8547 | 0.9152 | 1772 |
| B2 | quasileak | REG | A6_ns_pair_f3_A | COMPLETED | 0.9696 ± 0.0000 | 0.9485 | 0.9628 | 0.9958 | 0.9787 | 0.8962 | 0.9398 | 1772 |
| B2 | quasileak | REG_on_held | A6_ns_pair_f3_A | COMPLETED | 0.9685 ± 0.0133 | 0.9484 | 0.9684 | 0.9958 | 0.9781 | 0.8961 | 0.9398 | 1772 |
| B2 | quasileak | U-LABEL | A6_ns_pair_f3_A | COMPLETED | 0.4940 ± 0.0398 | 0.4750 | 0.5431 | 0.5059 | 0.5028 | 0.0000 | 0.2415 | 1772 |
| B2 | quasileak | U-DOC | A6_ns_pair_f3_A | COMPLETED | 0.4944 ± 0.0434 | 0.4813 | 0.5289 | 0.5051 | 0.5183 | 0.0004 | 0.2492 | 1772 |
| B2 | quasileak | U-TEXT | A6_ns_pair_f3_A | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A6_ns_pair_f3_A | COMPLETED | 0.9667 ± 0.0053 | 0.9432 | 0.9616 | 0.9911 | 0.9768 | 0.8859 | 0.9342 | 1772 |
| B2 | quasileak | RAND | A6_ns_pair_f3_A | COMPLETED | 0.9703 ± 0.0070 | 0.9437 | 0.9655 | 0.9945 | 0.9773 | 0.8860 | 0.9340 | 1772 |
| B2 | quasileak | REG | A7_lexical_bm25 | COMPLETED | 0.6803 ± 0.0000 | 0.6270 | 0.5000 | 0.7462 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | quasileak | REG_on_held | A7_lexical_bm25 | COMPLETED | 0.6801 ± 0.0678 | 0.6259 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B2 | quasileak | U-LABEL | A7_lexical_bm25 | COMPLETED | 0.6801 ± 0.0678 | 0.6128 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B2 | quasileak | U-DOC | A7_lexical_bm25 | COMPLETED | 0.6801 ± 0.0678 | 0.6253 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B2 | quasileak | U-TEXT | A7_lexical_bm25 | UNSUPPORTED_SPLIT | — | — | — | — | — | — | — |  |
| B2 | quasileak | SIZE | A7_lexical_bm25 | COMPLETED | 0.6801 ± 0.0678 | 0.6259 | 0.5000 | 0.7432 | 0.5000 | 0.1283 | 0.3443 | 1772 |
| B2 | quasileak | RAND | A7_lexical_bm25 | COMPLETED | 0.6820 ± 0.0196 | 0.6277 | 0.5000 | 0.7475 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | privasis | REG | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3918 | 0.5000 | 0.5000 | — | — | — | 1410 |
| B2 | privasis | REG_on_held | A0_prior | COMPLETED | 0.4603 ± 0.0805 | 0.3922 | 0.5000 | 0.4603 | — | — | — | 1410 |
| B2 | privasis | U-LABEL | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3922 | 0.5000 | 0.5000 | — | — | — | 1410 |
| B2 | privasis | U-DOC | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3746 | 0.5000 | 0.5000 | — | — | — | 1410 |
| B2 | privasis | U-TEXT | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3527 | 0.5000 | 0.5000 | — | — | — | 1410 |
| B2 | privasis | SIZE | A0_prior | COMPLETED | 0.5116 ± 0.0824 | 0.3922 | 0.5000 | 0.5116 | — | — | — | 1410 |
| B2 | privasis | RAND | A0_prior | COMPLETED | 0.5000 ± 0.0000 | 0.3917 | 0.5000 | 0.5000 | — | — | — | 1410 |
| B2 | privasis | REG | A0_uniform | COMPLETED | 0.7710 ± 0.0283 | 0.6992 | 0.5000 | 0.7710 | 0.5000 | 0.0348 | 0.2893 | 1410 |
| B2 | privasis | REG_on_held | A0_uniform | COMPLETED | 0.7837 ± 0.0506 | 0.7276 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B2 | privasis | U-LABEL | A0_uniform | COMPLETED | 0.7837 ± 0.0506 | 0.7095 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B2 | privasis | U-DOC | A0_uniform | COMPLETED | 0.7837 ± 0.0506 | 0.7072 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B2 | privasis | U-TEXT | A0_uniform | COMPLETED | 0.7837 ± 0.0506 | 0.7193 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B2 | privasis | SIZE | A0_uniform | COMPLETED | 0.7837 ± 0.0506 | 0.7231 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B2 | privasis | RAND | A0_uniform | COMPLETED | 0.7689 ± 0.0298 | 0.7101 | 0.5000 | 0.7689 | 0.5000 | 0.0365 | 0.2916 | 1410 |
| B2 | privasis | REG | A1_cos_raw | COMPLETED | 0.7942 ± 0.0339 | 0.7034 | 0.8652 | 0.7942 | 0.5440 | 0.2035 | 0.4415 | 1410 |
| B2 | privasis | REG_on_held | A1_cos_raw | COMPLETED | 0.7972 ± 0.0464 | 0.7474 | 0.8625 | 0.7972 | 0.5478 | 0.2116 | 0.4437 | 1410 |
| B2 | privasis | U-LABEL | A1_cos_raw | COMPLETED | 0.7958 ± 0.0472 | 0.7256 | 0.8625 | 0.7958 | 0.5482 | 0.2116 | 0.4437 | 1410 |
| B2 | privasis | U-DOC | A1_cos_raw | COMPLETED | 0.7969 ± 0.0470 | 0.7312 | 0.8653 | 0.7969 | 0.5482 | 0.2116 | 0.4437 | 1410 |
| B2 | privasis | U-TEXT | A1_cos_raw | COMPLETED | 0.7959 ± 0.0465 | 0.7357 | 0.8698 | 0.7959 | 0.5482 | 0.2116 | 0.4437 | 1410 |
| B2 | privasis | SIZE | A1_cos_raw | COMPLETED | 0.7968 ± 0.0467 | 0.7271 | 0.8653 | 0.7968 | 0.5477 | 0.2116 | 0.4437 | 1410 |
| B2 | privasis | RAND | A1_cos_raw | COMPLETED | 0.7928 ± 0.0283 | 0.7128 | 0.8683 | 0.7928 | 0.5381 | 0.1987 | 0.4395 | 1410 |
| B2 | privasis | REG | A1_cos_hist | COMPLETED | 0.9598 ± 0.0083 | 0.8698 | 0.9519 | 0.9598 | 0.8073 | 0.7407 | 0.8411 | 1410 |
| B2 | privasis | REG_on_held | A1_cos_hist | COMPLETED | 0.9591 ± 0.0143 | 0.8803 | 0.8855 | 0.9591 | 0.8106 | 0.7435 | 0.8430 | 1410 |
| B2 | privasis | U-LABEL | A1_cos_hist | COMPLETED | 0.9588 ± 0.0144 | 0.8612 | 0.8847 | 0.9588 | 0.8150 | 0.7446 | 0.8438 | 1410 |
| B2 | privasis | U-DOC | A1_cos_hist | COMPLETED | 0.9530 ± 0.0172 | 0.8566 | 0.8847 | 0.9530 | 0.8103 | 0.7459 | 0.8418 | 1410 |
| B2 | privasis | U-TEXT | A1_cos_hist | COMPLETED | 0.9557 ± 0.0154 | 0.8647 | 0.8855 | 0.9557 | 0.8108 | 0.7437 | 0.8409 | 1410 |
| B2 | privasis | SIZE | A1_cos_hist | COMPLETED | 0.9500 ± 0.0121 | 0.8392 | 0.8858 | 0.9500 | 0.8104 | 0.7432 | 0.8434 | 1410 |
| B2 | privasis | RAND | A1_cos_hist | COMPLETED | 0.9509 ± 0.0310 | 0.8523 | 0.9528 | 0.9509 | 0.8032 | 0.7341 | 0.8371 | 1410 |
| B2 | privasis | REG | A2_shared_pca256_cos | COMPLETED | 0.7532 ± 0.0105 | 0.6959 | 0.7931 | 0.7532 | 0.5459 | 0.1746 | 0.4256 | 1410 |
| B2 | privasis | REG_on_held | A2_shared_pca256_cos | COMPLETED | 0.7567 ± 0.0523 | 0.7237 | 0.8198 | 0.7567 | 0.4954 | 0.1767 | 0.4239 | 1410 |
| B2 | privasis | U-LABEL | A2_shared_pca256_cos | COMPLETED | 0.7448 ± 0.0679 | 0.7062 | 0.7369 | 0.7448 | 0.5523 | 0.1750 | 0.4201 | 1410 |
| B2 | privasis | U-DOC | A2_shared_pca256_cos | COMPLETED | 0.7458 ± 0.0538 | 0.7132 | 0.7152 | 0.7458 | 0.5537 | 0.1742 | 0.4185 | 1410 |
| B2 | privasis | U-TEXT | A2_shared_pca256_cos | COMPLETED | 0.7492 ± 0.0405 | 0.7103 | 0.7035 | 0.7492 | 0.5541 | 0.1763 | 0.4204 | 1410 |
| B2 | privasis | SIZE | A2_shared_pca256_cos | COMPLETED | 0.7386 ± 0.0636 | 0.6482 | 0.7907 | 0.7386 | 0.5362 | 0.1781 | 0.4262 | 1410 |
| B2 | privasis | RAND | A2_shared_pca256_cos | COMPLETED | 0.7407 ± 0.0393 | 0.6929 | 0.7918 | 0.7407 | 0.5446 | 0.1709 | 0.4253 | 1410 |
| B2 | privasis | REG | A2_shared_rand256_cos | COMPLETED | 0.7940 ± 0.0311 | 0.7172 | 0.8712 | 0.7940 | 0.5396 | 0.2086 | 0.4475 | 1410 |
| B2 | privasis | REG_on_held | A2_shared_rand256_cos | COMPLETED | 0.7982 ± 0.0477 | 0.7366 | 0.8815 | 0.7982 | 0.5328 | 0.2169 | 0.4492 | 1410 |
| B2 | privasis | U-LABEL | A2_shared_rand256_cos | COMPLETED | 0.7952 ± 0.0490 | 0.7315 | 0.8780 | 0.7952 | 0.5505 | 0.2158 | 0.4457 | 1410 |
| B2 | privasis | U-DOC | A2_shared_rand256_cos | COMPLETED | 0.7969 ± 0.0468 | 0.7255 | 0.8781 | 0.7969 | 0.5505 | 0.2158 | 0.4457 | 1410 |
| B2 | privasis | U-TEXT | A2_shared_rand256_cos | COMPLETED | 0.7962 ± 0.0484 | 0.7226 | 0.8765 | 0.7962 | 0.5505 | 0.2158 | 0.4457 | 1410 |
| B2 | privasis | SIZE | A2_shared_rand256_cos | COMPLETED | 0.7961 ± 0.0488 | 0.7269 | 0.8751 | 0.7961 | 0.5313 | 0.2118 | 0.4410 | 1410 |
| B2 | privasis | RAND | A2_shared_rand256_cos | COMPLETED | 0.7924 ± 0.0287 | 0.7097 | 0.8685 | 0.7924 | 0.5379 | 0.2101 | 0.4468 | 1410 |
| B2 | privasis | REG | A3_f3_256_sep_W | COMPLETED | 0.7604 ± 0.0268 | 0.6798 | 0.5013 | 0.7678 | 0.5209 | 0.2147 | 0.4306 | 1410 |
| B2 | privasis | REG_on_held | A3_f3_256_sep_W | COMPLETED | 0.7701 ± 0.0381 | 0.6936 | 0.4818 | 0.7784 | 0.5232 | 0.2168 | 0.4336 | 1410 |
| B2 | privasis | U-LABEL | A3_f3_256_sep_W | COMPLETED | 0.7765 ± 0.0389 | 0.6994 | 0.5880 | 0.7884 | 0.5080 | 0.2036 | 0.4246 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_W | COMPLETED | 0.7707 ± 0.0475 | 0.7031 | 0.5005 | 0.7772 | 0.5098 | 0.2012 | 0.4192 | 1410 |
| B2 | privasis | U-TEXT | A3_f3_256_sep_W | COMPLETED | 0.7620 ± 0.0568 | 0.6965 | 0.5018 | 0.7691 | 0.5180 | 0.2040 | 0.4259 | 1410 |
| B2 | privasis | SIZE | A3_f3_256_sep_W | COMPLETED | 0.7474 ± 0.0552 | 0.6649 | 0.4304 | 0.7550 | 0.5345 | 0.2117 | 0.4308 | 1410 |
| B2 | privasis | RAND | A3_f3_256_sep_W | COMPLETED | 0.7480 ± 0.0249 | 0.6852 | 0.5220 | 0.7530 | 0.5068 | 0.2095 | 0.4257 | 1410 |
| B2 | privasis | REG | A3_f3_256_sep_A | COMPLETED | 0.7879 ± 0.0284 | 0.7024 | 0.6236 | 0.8063 | 0.6072 | 0.3137 | 0.5225 | 1410 |
| B2 | privasis | REG_on_held | A3_f3_256_sep_A | COMPLETED | 0.7981 ± 0.0297 | 0.7194 | 0.6076 | 0.8211 | 0.6145 | 0.3205 | 0.5293 | 1410 |
| B2 | privasis | U-LABEL | A3_f3_256_sep_A | COMPLETED | 0.7851 ± 0.0371 | 0.7103 | 0.6487 | 0.7942 | 0.5551 | 0.2492 | 0.4618 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_A | COMPLETED | 0.7731 ± 0.0457 | 0.6877 | 0.5262 | 0.7835 | 0.5579 | 0.2512 | 0.4657 | 1410 |
| B2 | privasis | U-TEXT | A3_f3_256_sep_A | COMPLETED | 0.7670 ± 0.0420 | 0.7028 | 0.5055 | 0.7747 | 0.5451 | 0.2306 | 0.4541 | 1410 |
| B2 | privasis | SIZE | A3_f3_256_sep_A | COMPLETED | 0.7808 ± 0.0478 | 0.7031 | 0.4865 | 0.7877 | 0.5829 | 0.2753 | 0.4895 | 1410 |
| B2 | privasis | RAND | A3_f3_256_sep_A | COMPLETED | 0.7705 ± 0.0299 | 0.6973 | 0.5665 | 0.7805 | 0.5507 | 0.2483 | 0.4646 | 1410 |
| B2 | privasis | REG | A3_f3_256_shared_W | COMPLETED | 0.7516 ± 0.0472 | 0.6895 | 0.5039 | 0.7593 | 0.4943 | 0.1893 | 0.4059 | 1410 |
| B2 | privasis | REG_on_held | A3_f3_256_shared_W | COMPLETED | 0.7523 ± 0.0327 | 0.6991 | 0.5222 | 0.7572 | 0.5030 | 0.1862 | 0.4037 | 1410 |
| B2 | privasis | U-LABEL | A3_f3_256_shared_W | COMPLETED | 0.7657 ± 0.0613 | 0.6845 | 0.5363 | 0.7716 | 0.4524 | 0.1826 | 0.3848 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_shared_W | COMPLETED | 0.7435 ± 0.0559 | 0.7017 | 0.4388 | 0.7469 | 0.4862 | 0.1810 | 0.3944 | 1410 |
| B2 | privasis | U-TEXT | A3_f3_256_shared_W | COMPLETED | 0.7467 ± 0.0515 | 0.7007 | 0.4195 | 0.7477 | 0.4738 | 0.1912 | 0.3972 | 1410 |
| B2 | privasis | SIZE | A3_f3_256_shared_W | COMPLETED | 0.7491 ± 0.0494 | 0.6735 | 0.4777 | 0.7565 | 0.5073 | 0.1843 | 0.4078 | 1410 |
| B2 | privasis | RAND | A3_f3_256_shared_W | COMPLETED | 0.7560 ± 0.0319 | 0.6941 | 0.5164 | 0.7615 | 0.4960 | 0.1965 | 0.4168 | 1410 |
| B2 | privasis | REG | A3_f3_256_shared_A | COMPLETED | 0.7850 ± 0.0559 | 0.7064 | 0.5963 | 0.8023 | 0.6302 | 0.3333 | 0.5378 | 1410 |
| B2 | privasis | REG_on_held | A3_f3_256_shared_A | COMPLETED | 0.7985 ± 0.0406 | 0.7218 | 0.6181 | 0.8156 | 0.6315 | 0.3424 | 0.5450 | 1410 |
| B2 | privasis | U-LABEL | A3_f3_256_shared_A | COMPLETED | 0.7764 ± 0.0487 | 0.6835 | 0.6284 | 0.7868 | 0.5345 | 0.2476 | 0.4429 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_shared_A | COMPLETED | 0.7554 ± 0.0606 | 0.6890 | 0.5495 | 0.7581 | 0.5361 | 0.2488 | 0.4521 | 1410 |
| B2 | privasis | U-TEXT | A3_f3_256_shared_A | COMPLETED | 0.7641 ± 0.0657 | 0.6963 | 0.5332 | 0.7702 | 0.5315 | 0.2618 | 0.4624 | 1410 |
| B2 | privasis | SIZE | A3_f3_256_shared_A | COMPLETED | 0.7687 ± 0.0431 | 0.6858 | 0.5695 | 0.7764 | 0.5619 | 0.2544 | 0.4678 | 1410 |
| B2 | privasis | RAND | A3_f3_256_shared_A | COMPLETED | 0.7603 ± 0.0298 | 0.6894 | 0.5206 | 0.7683 | 0.5746 | 0.2869 | 0.4959 | 1410 |
| B2 | privasis | REG | A4_f3_full_W | COMPLETED | 0.8169 ± 0.0403 | 0.7232 | 0.7239 | 0.8536 | 0.6982 | 0.4052 | 0.6060 | 1410 |
| B2 | privasis | REG_on_held | A4_f3_full_W | COMPLETED | 0.8057 ± 0.0665 | 0.7326 | 0.6849 | 0.8455 | 0.6889 | 0.4048 | 0.6051 | 1410 |
| B2 | privasis | U-LABEL | A4_f3_full_W | COMPLETED | 0.8038 ± 0.0287 | 0.7260 | 0.7448 | 0.8448 | 0.6555 | 0.3399 | 0.5512 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_W | COMPLETED | 0.7030 ± 0.0551 | 0.6337 | 0.5488 | 0.7414 | 0.6352 | 0.3053 | 0.5205 | 1410 |
| B2 | privasis | U-TEXT | A4_f3_full_W | COMPLETED | 0.6969 ± 0.0697 | 0.6360 | 0.5660 | 0.7389 | 0.6477 | 0.3165 | 0.5289 | 1410 |
| B2 | privasis | SIZE | A4_f3_full_W | COMPLETED | 0.7722 ± 0.0709 | 0.6932 | 0.7036 | 0.8163 | 0.6693 | 0.3778 | 0.5850 | 1410 |
| B2 | privasis | RAND | A4_f3_full_W | COMPLETED | 0.8091 ± 0.0475 | 0.7192 | 0.7092 | 0.8471 | 0.6753 | 0.3922 | 0.5934 | 1410 |
| B2 | privasis | REG | A4_f3_full_A | COMPLETED | 0.8888 ± 0.0186 | 0.7922 | 0.8279 | 0.9159 | 0.7476 | 0.5329 | 0.7064 | 1410 |
| B2 | privasis | REG_on_held | A4_f3_full_A | COMPLETED | 0.8805 ± 0.0535 | 0.8007 | 0.7406 | 0.9130 | 0.7507 | 0.5436 | 0.7138 | 1410 |
| B2 | privasis | U-LABEL | A4_f3_full_A | COMPLETED | 0.8387 ± 0.0315 | 0.7416 | 0.7704 | 0.8746 | 0.7013 | 0.3994 | 0.6075 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_A | COMPLETED | 0.8017 ± 0.0466 | 0.7304 | 0.7015 | 0.8419 | 0.6702 | 0.3612 | 0.5800 | 1410 |
| B2 | privasis | U-TEXT | A4_f3_full_A | COMPLETED | 0.8105 ± 0.0432 | 0.7202 | 0.6285 | 0.8471 | 0.6760 | 0.3706 | 0.5840 | 1410 |
| B2 | privasis | SIZE | A4_f3_full_A | COMPLETED | 0.8627 ± 0.0536 | 0.7614 | 0.7911 | 0.8935 | 0.7269 | 0.4902 | 0.6758 | 1410 |
| B2 | privasis | RAND | A4_f3_full_A | COMPLETED | 0.8711 ± 0.0398 | 0.7772 | 0.8269 | 0.8937 | 0.7398 | 0.5231 | 0.6977 | 1410 |
| B2 | privasis | REG | A5_n1_logreg | COMPLETED | 0.9244 ± 0.0230 | 0.8196 | 0.9004 | 0.9244 | — | — | — | 1410 |
| B2 | privasis | REG_on_held | A5_n1_logreg | COMPLETED | 0.9172 ± 0.0390 | 0.8459 | 0.8600 | 0.9172 | — | — | — | 1410 |
| B2 | privasis | U-LABEL | A5_n1_logreg | COMPLETED | 0.9385 ± 0.0283 | 0.8463 | 0.8608 | 0.9385 | — | — | — | 1410 |
| B2 | privasis | U-DOC | A5_n1_logreg | COMPLETED | 0.9140 ± 0.0430 | 0.8079 | 0.8490 | 0.9140 | — | — | — | 1410 |
| B2 | privasis | U-TEXT | A5_n1_logreg | COMPLETED | 0.9002 ± 0.0498 | 0.7949 | 0.8967 | 0.9002 | — | — | — | 1410 |
| B2 | privasis | SIZE | A5_n1_logreg | COMPLETED | 0.8990 ± 0.0315 | 0.7782 | 0.8414 | 0.8990 | — | — | — | 1410 |
| B2 | privasis | RAND | A5_n1_logreg | COMPLETED | 0.9186 ± 0.0298 | 0.8142 | 0.9070 | 0.9186 | — | — | — | 1410 |
| B2 | privasis | REG | A6_ns_all_cos | COMPLETED | 0.7945 ± 0.0337 | 0.7022 | 0.8897 | 0.7945 | 0.6052 | 0.2038 | 0.4419 | 1410 |
| B2 | privasis | REG_on_held | A6_ns_all_cos | COMPLETED | 0.7964 ± 0.0460 | 0.7472 | 0.8968 | 0.7964 | 0.6076 | 0.2101 | 0.4419 | 1410 |
| B2 | privasis | U-LABEL | A6_ns_all_cos | COMPLETED | 0.7966 ± 0.0472 | 0.7338 | 0.8968 | 0.7966 | 0.6079 | 0.2101 | 0.4419 | 1410 |
| B2 | privasis | U-DOC | A6_ns_all_cos | COMPLETED | 0.7958 ± 0.0451 | 0.7307 | 0.8873 | 0.7958 | 0.6079 | 0.2101 | 0.4419 | 1410 |
| B2 | privasis | U-TEXT | A6_ns_all_cos | COMPLETED | 0.7965 ± 0.0449 | 0.7352 | 0.8881 | 0.7965 | 0.6079 | 0.2101 | 0.4419 | 1410 |
| B2 | privasis | SIZE | A6_ns_all_cos | COMPLETED | 0.7956 ± 0.0472 | 0.7247 | 0.8865 | 0.7956 | 0.6074 | 0.2101 | 0.4419 | 1410 |
| B2 | privasis | RAND | A6_ns_all_cos | COMPLETED | 0.7944 ± 0.0297 | 0.7137 | 0.8911 | 0.7944 | 0.5981 | 0.1985 | 0.4401 | 1410 |
| B2 | privasis | REG | A6_ns_all_f3_W | COMPLETED | 0.8589 ± 0.0373 | 0.7786 | 0.7805 | 0.8941 | 0.7283 | 0.4526 | 0.6416 | 1410 |
| B2 | privasis | REG_on_held | A6_ns_all_f3_W | COMPLETED | 0.8510 ± 0.0620 | 0.7796 | 0.7612 | 0.8882 | 0.7206 | 0.4542 | 0.6423 | 1410 |
| B2 | privasis | U-LABEL | A6_ns_all_f3_W | COMPLETED | 0.8266 ± 0.0307 | 0.7479 | 0.7346 | 0.8688 | 0.6882 | 0.3606 | 0.5662 | 1410 |
| B2 | privasis | U-DOC | A6_ns_all_f3_W | COMPLETED | 0.7536 ± 0.0416 | 0.6960 | 0.5873 | 0.8064 | 0.6837 | 0.3439 | 0.5555 | 1410 |
| B2 | privasis | U-TEXT | A6_ns_all_f3_W | COMPLETED | 0.7490 ± 0.0490 | 0.6794 | 0.6735 | 0.7949 | 0.6990 | 0.3575 | 0.5622 | 1410 |
| B2 | privasis | SIZE | A6_ns_all_f3_W | COMPLETED | 0.7957 ± 0.0662 | 0.7220 | 0.7154 | 0.8485 | 0.6783 | 0.3867 | 0.5924 | 1410 |
| B2 | privasis | RAND | A6_ns_all_f3_W | COMPLETED | 0.8328 ± 0.0329 | 0.7560 | 0.7846 | 0.8710 | 0.7406 | 0.4656 | 0.6534 | 1410 |
| B2 | privasis | REG | A6_ns_all_f3_A | COMPLETED | 0.9048 ± 0.0330 | 0.8163 | 0.8656 | 0.9297 | 0.8133 | 0.6219 | 0.7669 | 1410 |
| B2 | privasis | REG_on_held | A6_ns_all_f3_A | COMPLETED | 0.9020 ± 0.0474 | 0.8121 | 0.7642 | 0.9273 | 0.8172 | 0.6290 | 0.7719 | 1410 |
| B2 | privasis | U-LABEL | A6_ns_all_f3_A | COMPLETED | 0.8686 ± 0.0221 | 0.7552 | 0.8786 | 0.8963 | 0.7691 | 0.4663 | 0.6494 | 1410 |
| B2 | privasis | U-DOC | A6_ns_all_f3_A | COMPLETED | 0.8178 ± 0.0568 | 0.7191 | 0.7194 | 0.8512 | 0.7525 | 0.4712 | 0.6534 | 1410 |
| B2 | privasis | U-TEXT | A6_ns_all_f3_A | COMPLETED | 0.8318 ± 0.0244 | 0.7233 | 0.7198 | 0.8684 | 0.7599 | 0.4708 | 0.6531 | 1410 |
| B2 | privasis | SIZE | A6_ns_all_f3_A | COMPLETED | 0.8892 ± 0.0445 | 0.7851 | 0.8022 | 0.9207 | 0.7954 | 0.5765 | 0.7366 | 1410 |
| B2 | privasis | RAND | A6_ns_all_f3_A | COMPLETED | 0.8966 ± 0.0332 | 0.8030 | 0.8725 | 0.9188 | 0.8215 | 0.6193 | 0.7662 | 1410 |
| B2 | privasis | REG | A6_ns_pair_cos | COMPLETED | 0.7857 ± 0.0338 | 0.6956 | 0.7337 | 0.7857 | 0.4778 | 0.1703 | 0.3951 | 1410 |
| B2 | privasis | REG_on_held | A6_ns_pair_cos | COMPLETED | 0.7889 ± 0.0523 | 0.7377 | 0.7532 | 0.7889 | 0.4808 | 0.1791 | 0.3979 | 1410 |
| B2 | privasis | U-LABEL | A6_ns_pair_cos | COMPLETED | 0.7888 ± 0.0530 | 0.7287 | 0.7532 | 0.7888 | 0.4810 | 0.1791 | 0.3979 | 1410 |
| B2 | privasis | U-DOC | A6_ns_pair_cos | COMPLETED | 0.7895 ± 0.0523 | 0.7180 | 0.7532 | 0.7895 | 0.4810 | 0.1791 | 0.3979 | 1410 |
| B2 | privasis | U-TEXT | A6_ns_pair_cos | COMPLETED | 0.7891 ± 0.0512 | 0.7174 | 0.7532 | 0.7891 | 0.4810 | 0.1791 | 0.3979 | 1410 |
| B2 | privasis | SIZE | A6_ns_pair_cos | COMPLETED | 0.7893 ± 0.0523 | 0.7151 | 0.7532 | 0.7893 | 0.4810 | 0.1791 | 0.3979 | 1410 |
| B2 | privasis | RAND | A6_ns_pair_cos | COMPLETED | 0.7833 ± 0.0296 | 0.7055 | 0.7416 | 0.7833 | 0.4735 | 0.1636 | 0.3923 | 1410 |
| B2 | privasis | REG | A6_ns_pair_f3_W | COMPLETED | 0.9007 ± 0.0198 | 0.8187 | 0.8622 | 0.9209 | 0.7790 | 0.6579 | 0.7812 | 1410 |
| B2 | privasis | REG_on_held | A6_ns_pair_f3_W | COMPLETED | 0.8989 ± 0.0294 | 0.8156 | 0.7200 | 0.9218 | 0.7739 | 0.6474 | 0.7736 | 1410 |
| B2 | privasis | U-LABEL | A6_ns_pair_f3_W | COMPLETED | 0.8820 ± 0.0438 | 0.7847 | 0.8443 | 0.9147 | 0.7115 | 0.5349 | 0.6893 | 1410 |
| B2 | privasis | U-DOC | A6_ns_pair_f3_W | COMPLETED | 0.8147 ± 0.0276 | 0.7279 | 0.6207 | 0.8524 | 0.7166 | 0.5374 | 0.6972 | 1410 |
| B2 | privasis | U-TEXT | A6_ns_pair_f3_W | COMPLETED | 0.8174 ± 0.0515 | 0.7362 | 0.6672 | 0.8526 | 0.7302 | 0.5426 | 0.7020 | 1410 |
| B2 | privasis | SIZE | A6_ns_pair_f3_W | COMPLETED | 0.8586 ± 0.0516 | 0.7787 | 0.7529 | 0.8918 | 0.7536 | 0.6061 | 0.7469 | 1410 |
| B2 | privasis | RAND | A6_ns_pair_f3_W | COMPLETED | 0.8890 ± 0.0369 | 0.8041 | 0.8500 | 0.9115 | 0.7627 | 0.6383 | 0.7693 | 1410 |
| B2 | privasis | REG | A6_ns_pair_f3_A | COMPLETED | 0.9401 ± 0.0133 | 0.8431 | 0.8903 | 0.9522 | 0.8378 | 0.7544 | 0.8514 | 1410 |
| B2 | privasis | REG_on_held | A6_ns_pair_f3_A | COMPLETED | 0.9415 ± 0.0165 | 0.8565 | 0.8126 | 0.9548 | 0.8395 | 0.7559 | 0.8530 | 1410 |
| B2 | privasis | U-LABEL | A6_ns_pair_f3_A | COMPLETED | 0.9141 ± 0.0358 | 0.7842 | 0.8718 | 0.9432 | 0.7786 | 0.6336 | 0.7634 | 1410 |
| B2 | privasis | U-DOC | A6_ns_pair_f3_A | COMPLETED | 0.9031 ± 0.0402 | 0.8005 | 0.7892 | 0.9230 | 0.7604 | 0.6347 | 0.7651 | 1410 |
| B2 | privasis | U-TEXT | A6_ns_pair_f3_A | COMPLETED | 0.9028 ± 0.0243 | 0.8054 | 0.8081 | 0.9269 | 0.7661 | 0.6290 | 0.7630 | 1410 |
| B2 | privasis | SIZE | A6_ns_pair_f3_A | COMPLETED | 0.9336 ± 0.0236 | 0.8412 | 0.8320 | 0.9500 | 0.8269 | 0.7394 | 0.8400 | 1410 |
| B2 | privasis | RAND | A6_ns_pair_f3_A | COMPLETED | 0.9340 ± 0.0243 | 0.8397 | 0.8987 | 0.9467 | 0.8305 | 0.7498 | 0.8477 | 1410 |
| B2 | privasis | REG | A7_lexical_bm25 | COMPLETED | 0.7710 ± 0.0283 | 0.6992 | 0.5000 | 0.7710 | 0.5000 | 0.0348 | 0.2893 | 1410 |
| B2 | privasis | REG_on_held | A7_lexical_bm25 | COMPLETED | 0.7837 ± 0.0506 | 0.7276 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B2 | privasis | U-LABEL | A7_lexical_bm25 | COMPLETED | 0.7837 ± 0.0506 | 0.7095 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B2 | privasis | U-DOC | A7_lexical_bm25 | COMPLETED | 0.7837 ± 0.0506 | 0.7072 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B2 | privasis | U-TEXT | A7_lexical_bm25 | COMPLETED | 0.7837 ± 0.0506 | 0.7193 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B2 | privasis | SIZE | A7_lexical_bm25 | COMPLETED | 0.7837 ± 0.0506 | 0.7231 | 0.5000 | 0.7837 | 0.5000 | 0.0349 | 0.2907 | 1410 |
| B2 | privasis | RAND | A7_lexical_bm25 | COMPLETED | 0.7689 ± 0.0298 | 0.7101 | 0.5000 | 0.7689 | 0.5000 | 0.0365 | 0.2916 | 1410 |

### T6c. Pooled Disjoint OOF Metrics (REG_on_held, SIZE, U-DOC, U-LABEL, U-TEXT)
| BB | Dataset | Regime | Arm | OOF AUROC | OOF Macro-F1 | OOF App AUROC | OOF Top-1 | OOF MRR | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | REG_on_held | A0_uniform | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | quasileak | U-LABEL | A0_uniform | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | quasileak | U-DOC | A0_uniform | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | quasileak | SIZE | A0_uniform | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | quasileak | REG_on_held | A1_cos_raw | 0.6832 | 0.6280 | 0.5004 | 0.1275 | 0.3479 | 1772 |
| B1 | quasileak | U-LABEL | A1_cos_raw | 0.6786 | 0.6270 | 0.4999 | 0.1275 | 0.3479 | 1772 |
| B1 | quasileak | U-DOC | A1_cos_raw | 0.6798 | 0.6270 | 0.5001 | 0.1275 | 0.3479 | 1772 |
| B1 | quasileak | SIZE | A1_cos_raw | 0.6830 | 0.6263 | 0.5004 | 0.1275 | 0.3479 | 1772 |
| B1 | quasileak | REG_on_held | A1_cos_hist | 0.6870 | 0.6332 | 0.5644 | 0.1670 | 0.3860 | 1772 |
| B1 | quasileak | U-LABEL | A1_cos_hist | 0.6872 | 0.6211 | 0.5455 | 0.1591 | 0.3743 | 1772 |
| B1 | quasileak | U-DOC | A1_cos_hist | 0.6858 | 0.6314 | 0.5395 | 0.1603 | 0.3721 | 1772 |
| B1 | quasileak | SIZE | A1_cos_hist | 0.6869 | 0.6341 | 0.5662 | 0.1682 | 0.3872 | 1772 |
| B1 | quasileak | REG_on_held | A2_shared_pca256_cos | 0.6820 | 0.6270 | 0.5057 | 0.1275 | 0.3406 | 1772 |
| B1 | quasileak | U-LABEL | A2_shared_pca256_cos | 0.6734 | 0.6133 | 0.4962 | 0.1275 | 0.3312 | 1772 |
| B1 | quasileak | U-DOC | A2_shared_pca256_cos | 0.6733 | 0.6270 | 0.4991 | 0.1275 | 0.3325 | 1772 |
| B1 | quasileak | SIZE | A2_shared_pca256_cos | 0.6790 | 0.6270 | 0.4980 | 0.1275 | 0.3402 | 1772 |
| B1 | quasileak | REG_on_held | A3_f3_256_sep_W | 0.9530 | 0.9084 | 0.9681 | 0.8634 | 0.9166 | 1772 |
| B1 | quasileak | U-LABEL | A3_f3_256_sep_W | 0.5012 | 0.4821 | 0.5184 | 0.0011 | 0.2497 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_W | 0.5167 | 0.4987 | 0.5126 | 0.0045 | 0.2543 | 1772 |
| B1 | quasileak | SIZE | A3_f3_256_sep_W | 0.9544 | 0.9080 | 0.9683 | 0.8612 | 0.9153 | 1772 |
| B1 | quasileak | REG_on_held | A3_f3_256_sep_A | 0.9652 | 0.9272 | 0.9787 | 0.8815 | 0.9296 | 1772 |
| B1 | quasileak | U-LABEL | A3_f3_256_sep_A | 0.5039 | 0.4883 | 0.5174 | 0.0000 | 0.2452 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_A | 0.5211 | 0.4934 | 0.5312 | 0.0000 | 0.2502 | 1772 |
| B1 | quasileak | SIZE | A3_f3_256_sep_A | 0.9655 | 0.9189 | 0.9789 | 0.8781 | 0.9283 | 1772 |
| B1 | quasileak | REG_on_held | A4_f3_full_W | 0.9684 | 0.9268 | 0.9753 | 0.8815 | 0.9307 | 1772 |
| B1 | quasileak | U-LABEL | A4_f3_full_W | 0.5016 | 0.4816 | 0.5506 | 0.0000 | 0.2648 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_W | 0.4977 | 0.4916 | 0.5056 | 0.0000 | 0.2455 | 1772 |
| B1 | quasileak | SIZE | A4_f3_full_W | 0.9727 | 0.9329 | 0.9732 | 0.8905 | 0.9347 | 1772 |
| B1 | quasileak | REG_on_held | A4_f3_full_A | 0.9797 | 0.9356 | 0.9794 | 0.9018 | 0.9449 | 1772 |
| B1 | quasileak | U-LABEL | A4_f3_full_A | 0.4849 | 0.4652 | 0.5272 | 0.0000 | 0.2538 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_A | 0.4885 | 0.4722 | 0.5157 | 0.0000 | 0.2448 | 1772 |
| B1 | quasileak | SIZE | A4_f3_full_A | 0.9719 | 0.9383 | 0.9753 | 0.8962 | 0.9407 | 1772 |
| B1 | quasileak | REG_on_held | A5_n1_logreg | 0.8101 | 0.7329 | — | — | — | 1772 |
| B1 | quasileak | U-LABEL | A5_n1_logreg | 0.7495 | 0.6781 | — | — | — | 1772 |
| B1 | quasileak | U-DOC | A5_n1_logreg | 0.7499 | 0.6757 | — | — | — | 1772 |
| B1 | quasileak | SIZE | A5_n1_logreg | 0.8117 | 0.7273 | — | — | — | 1772 |
| B1 | quasileak | REG_on_held | A6_ns_all_cos | 0.6827 | 0.6283 | 0.5004 | 0.1275 | 0.3471 | 1772 |
| B1 | quasileak | U-LABEL | A6_ns_all_cos | 0.6783 | 0.6270 | 0.4998 | 0.1275 | 0.3471 | 1772 |
| B1 | quasileak | U-DOC | A6_ns_all_cos | 0.6795 | 0.6270 | 0.5000 | 0.1275 | 0.3471 | 1772 |
| B1 | quasileak | SIZE | A6_ns_all_cos | 0.6826 | 0.6270 | 0.5004 | 0.1275 | 0.3471 | 1772 |
| B1 | quasileak | REG_on_held | A6_ns_all_f3_A | 0.9793 | 0.9553 | 0.9801 | 0.8973 | 0.9413 | 1772 |
| B1 | quasileak | U-LABEL | A6_ns_all_f3_A | 0.4967 | 0.4733 | 0.5394 | 0.0000 | 0.2582 | 1772 |
| B1 | quasileak | U-DOC | A6_ns_all_f3_A | 0.4939 | 0.4753 | 0.5402 | 0.0000 | 0.2575 | 1772 |
| B1 | quasileak | SIZE | A6_ns_all_f3_A | 0.9778 | 0.9510 | 0.9792 | 0.9029 | 0.9432 | 1772 |
| B1 | quasileak | REG_on_held | A6_ns_pair_cos | 0.6980 | 0.6114 | 0.5601 | 0.3928 | 0.5746 | 1772 |
| B1 | quasileak | U-LABEL | A6_ns_pair_cos | 0.6979 | 0.6302 | 0.5510 | 0.3928 | 0.5746 | 1772 |
| B1 | quasileak | U-DOC | A6_ns_pair_cos | 0.6980 | 0.6009 | 0.5585 | 0.3928 | 0.5746 | 1772 |
| B1 | quasileak | SIZE | A6_ns_pair_cos | 0.6976 | 0.6297 | 0.5483 | 0.3928 | 0.5746 | 1772 |
| B1 | quasileak | REG_on_held | A6_ns_pair_f3_A | 0.9790 | 0.9446 | 0.9790 | 0.8962 | 0.9397 | 1772 |
| B1 | quasileak | U-LABEL | A6_ns_pair_f3_A | 0.4854 | 0.4634 | 0.5239 | 0.0000 | 0.2537 | 1772 |
| B1 | quasileak | U-DOC | A6_ns_pair_f3_A | 0.4835 | 0.4632 | 0.5045 | 0.0000 | 0.2401 | 1772 |
| B1 | quasileak | SIZE | A6_ns_pair_f3_A | 0.9782 | 0.9412 | 0.9771 | 0.9052 | 0.9445 | 1772 |
| B1 | quasileak | REG_on_held | A7_lexical_bm25 | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | quasileak | U-LABEL | A7_lexical_bm25 | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | quasileak | U-DOC | A7_lexical_bm25 | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | quasileak | SIZE | A7_lexical_bm25 | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B1 | privasis | REG_on_held | A0_uniform | 0.7731 | 0.7142 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B1 | privasis | U-LABEL | A0_uniform | 0.7731 | 0.7199 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B1 | privasis | U-DOC | A0_uniform | 0.7731 | 0.6878 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B1 | privasis | U-TEXT | A0_uniform | 0.7731 | 0.7015 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B1 | privasis | SIZE | A0_uniform | 0.7731 | 0.7166 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B1 | privasis | REG_on_held | A1_cos_raw | 0.7853 | 0.7164 | 0.5299 | 0.2220 | 0.4538 | 1410 |
| B1 | privasis | U-LABEL | A1_cos_raw | 0.7867 | 0.7224 | 0.5438 | 0.2220 | 0.4538 | 1410 |
| B1 | privasis | U-DOC | A1_cos_raw | 0.7857 | 0.7155 | 0.5488 | 0.2220 | 0.4538 | 1410 |
| B1 | privasis | U-TEXT | A1_cos_raw | 0.7846 | 0.7220 | 0.5509 | 0.2220 | 0.4538 | 1410 |
| B1 | privasis | SIZE | A1_cos_raw | 0.7830 | 0.7228 | 0.5186 | 0.2220 | 0.4538 | 1410 |
| B1 | privasis | REG_on_held | A1_cos_hist | 0.9475 | 0.8727 | 0.8101 | 0.7362 | 0.8409 | 1410 |
| B1 | privasis | U-LABEL | A1_cos_hist | 0.9467 | 0.8704 | 0.8132 | 0.7348 | 0.8411 | 1410 |
| B1 | privasis | U-DOC | A1_cos_hist | 0.9426 | 0.8687 | 0.8065 | 0.7319 | 0.8369 | 1410 |
| B1 | privasis | U-TEXT | A1_cos_hist | 0.9429 | 0.8621 | 0.8077 | 0.7326 | 0.8370 | 1410 |
| B1 | privasis | SIZE | A1_cos_hist | 0.9385 | 0.8515 | 0.8072 | 0.7376 | 0.8416 | 1410 |
| B1 | privasis | REG_on_held | A2_shared_pca256_cos | 0.7407 | 0.6881 | 0.4837 | 0.1582 | 0.4012 | 1410 |
| B1 | privasis | U-LABEL | A2_shared_pca256_cos | 0.7366 | 0.6939 | 0.4838 | 0.1574 | 0.3998 | 1410 |
| B1 | privasis | U-DOC | A2_shared_pca256_cos | 0.7438 | 0.6906 | 0.4876 | 0.1582 | 0.3996 | 1410 |
| B1 | privasis | U-TEXT | A2_shared_pca256_cos | 0.7210 | 0.6878 | 0.4647 | 0.1596 | 0.4012 | 1410 |
| B1 | privasis | SIZE | A2_shared_pca256_cos | 0.7171 | 0.6788 | 0.4734 | 0.1610 | 0.4049 | 1410 |
| B1 | privasis | REG_on_held | A3_f3_256_sep_W | 0.7714 | 0.7026 | 0.5130 | 0.2121 | 0.4250 | 1410 |
| B1 | privasis | U-LABEL | A3_f3_256_sep_W | 0.7758 | 0.6984 | 0.5059 | 0.2050 | 0.4211 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_W | 0.7669 | 0.7071 | 0.5156 | 0.2057 | 0.4200 | 1410 |
| B1 | privasis | U-TEXT | A3_f3_256_sep_W | 0.7353 | 0.6875 | 0.5223 | 0.2213 | 0.4279 | 1410 |
| B1 | privasis | SIZE | A3_f3_256_sep_W | 0.7613 | 0.6691 | 0.5324 | 0.2312 | 0.4421 | 1410 |
| B1 | privasis | REG_on_held | A3_f3_256_sep_A | 0.7777 | 0.7023 | 0.6131 | 0.3206 | 0.5268 | 1410 |
| B1 | privasis | U-LABEL | A3_f3_256_sep_A | 0.7798 | 0.7149 | 0.5528 | 0.2390 | 0.4581 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_A | 0.7665 | 0.7051 | 0.5675 | 0.2489 | 0.4652 | 1410 |
| B1 | privasis | U-TEXT | A3_f3_256_sep_A | 0.7733 | 0.6992 | 0.5602 | 0.2574 | 0.4619 | 1410 |
| B1 | privasis | SIZE | A3_f3_256_sep_A | 0.7842 | 0.7107 | 0.5737 | 0.2532 | 0.4711 | 1410 |
| B1 | privasis | REG_on_held | A4_f3_full_W | 0.8391 | 0.7533 | 0.7048 | 0.4355 | 0.6345 | 1410 |
| B1 | privasis | U-LABEL | A4_f3_full_W | 0.8272 | 0.7180 | 0.6566 | 0.3326 | 0.5482 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_W | 0.7483 | 0.6616 | 0.6385 | 0.2950 | 0.5099 | 1410 |
| B1 | privasis | U-TEXT | A4_f3_full_W | 0.6782 | 0.6314 | 0.6515 | 0.2957 | 0.5192 | 1410 |
| B1 | privasis | SIZE | A4_f3_full_W | 0.7949 | 0.6399 | 0.6761 | 0.3688 | 0.5826 | 1410 |
| B1 | privasis | REG_on_held | A4_f3_full_A | 0.9004 | 0.8140 | 0.7566 | 0.5766 | 0.7367 | 1410 |
| B1 | privasis | U-LABEL | A4_f3_full_A | 0.8698 | 0.7627 | 0.7148 | 0.4355 | 0.6402 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_A | 0.8411 | 0.7362 | 0.6942 | 0.4213 | 0.6265 | 1410 |
| B1 | privasis | U-TEXT | A4_f3_full_A | 0.8378 | 0.7363 | 0.6779 | 0.4206 | 0.6236 | 1410 |
| B1 | privasis | SIZE | A4_f3_full_A | 0.8940 | 0.7763 | 0.7418 | 0.5362 | 0.7075 | 1410 |
| B1 | privasis | REG_on_held | A5_n1_logreg | 0.9932 | 0.9647 | — | — | — | 1410 |
| B1 | privasis | U-LABEL | A5_n1_logreg | 0.9863 | 0.9569 | — | — | — | 1410 |
| B1 | privasis | U-DOC | A5_n1_logreg | 0.9861 | 0.9455 | — | — | — | 1410 |
| B1 | privasis | U-TEXT | A5_n1_logreg | 0.9872 | 0.9312 | — | — | — | 1410 |
| B1 | privasis | SIZE | A5_n1_logreg | 0.9930 | 0.9581 | — | — | — | 1410 |
| B1 | privasis | REG_on_held | A6_ns_all_cos | 0.7856 | 0.7243 | 0.6284 | 0.2191 | 0.4524 | 1410 |
| B1 | privasis | U-LABEL | A6_ns_all_cos | 0.7847 | 0.7200 | 0.6016 | 0.2191 | 0.4524 | 1410 |
| B1 | privasis | U-DOC | A6_ns_all_cos | 0.7847 | 0.7178 | 0.6233 | 0.2191 | 0.4524 | 1410 |
| B1 | privasis | U-TEXT | A6_ns_all_cos | 0.7853 | 0.7200 | 0.6217 | 0.2191 | 0.4524 | 1410 |
| B1 | privasis | SIZE | A6_ns_all_cos | 0.7833 | 0.7197 | 0.5999 | 0.2191 | 0.4524 | 1410 |
| B1 | privasis | REG_on_held | A6_ns_all_f3_A | 0.9503 | 0.8774 | 0.8614 | 0.7213 | 0.8326 | 1410 |
| B1 | privasis | U-LABEL | A6_ns_all_f3_A | 0.9307 | 0.8321 | 0.8287 | 0.5745 | 0.7348 | 1410 |
| B1 | privasis | U-DOC | A6_ns_all_f3_A | 0.9098 | 0.8208 | 0.8080 | 0.5837 | 0.7340 | 1410 |
| B1 | privasis | U-TEXT | A6_ns_all_f3_A | 0.8938 | 0.7946 | 0.8154 | 0.5887 | 0.7374 | 1410 |
| B1 | privasis | SIZE | A6_ns_all_f3_A | 0.9454 | 0.8214 | 0.8396 | 0.6830 | 0.8054 | 1410 |
| B1 | privasis | REG_on_held | A6_ns_pair_cos | 0.8181 | 0.7105 | 0.5749 | 0.3277 | 0.5229 | 1410 |
| B1 | privasis | U-LABEL | A6_ns_pair_cos | 0.8208 | 0.7516 | 0.5482 | 0.3277 | 0.5229 | 1410 |
| B1 | privasis | U-DOC | A6_ns_pair_cos | 0.8078 | 0.7524 | 0.5870 | 0.3277 | 0.5229 | 1410 |
| B1 | privasis | U-TEXT | A6_ns_pair_cos | 0.8117 | 0.7286 | 0.5711 | 0.3277 | 0.5229 | 1410 |
| B1 | privasis | SIZE | A6_ns_pair_cos | 0.8096 | 0.7272 | 0.5626 | 0.3277 | 0.5229 | 1410 |
| B1 | privasis | REG_on_held | A6_ns_pair_f3_A | 0.9672 | 0.8918 | 0.8974 | 0.8589 | 0.9157 | 1410 |
| B1 | privasis | U-LABEL | A6_ns_pair_f3_A | 0.9501 | 0.8375 | 0.8075 | 0.7113 | 0.8056 | 1410 |
| B1 | privasis | U-DOC | A6_ns_pair_f3_A | 0.9605 | 0.8883 | 0.8557 | 0.7709 | 0.8585 | 1410 |
| B1 | privasis | U-TEXT | A6_ns_pair_f3_A | 0.9366 | 0.8504 | 0.8266 | 0.7404 | 0.8351 | 1410 |
| B1 | privasis | SIZE | A6_ns_pair_f3_A | 0.9672 | 0.8765 | 0.8812 | 0.8206 | 0.8913 | 1410 |
| B1 | privasis | REG_on_held | A7_lexical_bm25 | 0.7731 | 0.7142 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B1 | privasis | U-LABEL | A7_lexical_bm25 | 0.7731 | 0.7199 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B1 | privasis | U-DOC | A7_lexical_bm25 | 0.7731 | 0.6878 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B1 | privasis | U-TEXT | A7_lexical_bm25 | 0.7731 | 0.7015 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B1 | privasis | SIZE | A7_lexical_bm25 | 0.7731 | 0.7166 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B2 | quasileak | REG_on_held | A0_uniform | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | quasileak | U-LABEL | A0_uniform | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | quasileak | U-DOC | A0_uniform | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | quasileak | SIZE | A0_uniform | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | quasileak | REG_on_held | A1_cos_raw | 0.6858 | 0.6213 | 0.5071 | 0.1275 | 0.3898 | 1772 |
| B2 | quasileak | U-LABEL | A1_cos_raw | 0.6816 | 0.6268 | 0.5030 | 0.1275 | 0.3898 | 1772 |
| B2 | quasileak | U-DOC | A1_cos_raw | 0.6826 | 0.6270 | 0.5049 | 0.1275 | 0.3898 | 1772 |
| B2 | quasileak | SIZE | A1_cos_raw | 0.6853 | 0.6270 | 0.5055 | 0.1275 | 0.3898 | 1772 |
| B2 | quasileak | REG_on_held | A1_cos_hist | 0.7459 | 0.6623 | 0.7130 | 0.3454 | 0.5417 | 1772 |
| B2 | quasileak | U-LABEL | A1_cos_hist | 0.7603 | 0.6836 | 0.7337 | 0.3747 | 0.5637 | 1772 |
| B2 | quasileak | U-DOC | A1_cos_hist | 0.7238 | 0.6655 | 0.7166 | 0.3702 | 0.5616 | 1772 |
| B2 | quasileak | SIZE | A1_cos_hist | 0.7449 | 0.6610 | 0.7122 | 0.3465 | 0.5421 | 1772 |
| B2 | quasileak | REG_on_held | A2_shared_pca256_cos | 0.6863 | 0.6306 | 0.5724 | 0.1275 | 0.4248 | 1772 |
| B2 | quasileak | U-LABEL | A2_shared_pca256_cos | 0.6767 | 0.6187 | 0.5199 | 0.1275 | 0.4330 | 1772 |
| B2 | quasileak | U-DOC | A2_shared_pca256_cos | 0.6786 | 0.6087 | 0.5205 | 0.1275 | 0.4339 | 1772 |
| B2 | quasileak | SIZE | A2_shared_pca256_cos | 0.6862 | 0.6270 | 0.5170 | 0.1275 | 0.4249 | 1772 |
| B2 | quasileak | REG_on_held | A3_f3_256_sep_W | 0.9742 | 0.9386 | 0.9811 | 0.8995 | 0.9402 | 1772 |
| B2 | quasileak | U-LABEL | A3_f3_256_sep_W | 0.5121 | 0.5007 | 0.5288 | 0.0000 | 0.2536 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_W | 0.5226 | 0.4983 | 0.5477 | 0.0023 | 0.2676 | 1772 |
| B2 | quasileak | SIZE | A3_f3_256_sep_W | 0.9742 | 0.9371 | 0.9815 | 0.8860 | 0.9340 | 1772 |
| B2 | quasileak | REG_on_held | A3_f3_256_sep_A | 0.9806 | 0.9409 | 0.9871 | 0.9233 | 0.9552 | 1772 |
| B2 | quasileak | U-LABEL | A3_f3_256_sep_A | 0.5113 | 0.4861 | 0.5547 | 0.0000 | 0.2575 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_A | 0.5291 | 0.5031 | 0.5671 | 0.0000 | 0.2648 | 1772 |
| B2 | quasileak | SIZE | A3_f3_256_sep_A | 0.9781 | 0.9469 | 0.9878 | 0.9142 | 0.9518 | 1772 |
| B2 | quasileak | REG_on_held | A4_f3_full_W | 0.9774 | 0.9338 | 0.9842 | 0.9097 | 0.9483 | 1772 |
| B2 | quasileak | U-LABEL | A4_f3_full_W | 0.4951 | 0.4837 | 0.4911 | 0.0000 | 0.2434 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_W | 0.4978 | 0.4818 | 0.4334 | 0.0011 | 0.2234 | 1772 |
| B2 | quasileak | SIZE | A4_f3_full_W | 0.9753 | 0.9327 | 0.9816 | 0.9086 | 0.9484 | 1772 |
| B2 | quasileak | REG_on_held | A4_f3_full_A | 0.9829 | 0.9474 | 0.9858 | 0.9131 | 0.9520 | 1772 |
| B2 | quasileak | U-LABEL | A4_f3_full_A | 0.4931 | 0.4804 | 0.5243 | 0.0000 | 0.2504 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_A | 0.4907 | 0.4727 | 0.5267 | 0.0000 | 0.2476 | 1772 |
| B2 | quasileak | SIZE | A4_f3_full_A | 0.9790 | 0.9442 | 0.9848 | 0.9176 | 0.9532 | 1772 |
| B2 | quasileak | REG_on_held | A5_n1_logreg | 0.6718 | 0.6140 | — | — | — | 1772 |
| B2 | quasileak | U-LABEL | A5_n1_logreg | 0.5577 | 0.5318 | — | — | — | 1772 |
| B2 | quasileak | U-DOC | A5_n1_logreg | 0.5864 | 0.5608 | — | — | — | 1772 |
| B2 | quasileak | SIZE | A5_n1_logreg | 0.6414 | 0.6031 | — | — | — | 1772 |
| B2 | quasileak | REG_on_held | A6_ns_all_cos | 0.6862 | 0.6290 | 0.5071 | 0.1275 | 0.3957 | 1772 |
| B2 | quasileak | U-LABEL | A6_ns_all_cos | 0.6825 | 0.6191 | 0.5044 | 0.1275 | 0.3957 | 1772 |
| B2 | quasileak | U-DOC | A6_ns_all_cos | 0.6836 | 0.6088 | 0.5052 | 0.1275 | 0.3957 | 1772 |
| B2 | quasileak | SIZE | A6_ns_all_cos | 0.6842 | 0.6268 | 0.5044 | 0.1275 | 0.3957 | 1772 |
| B2 | quasileak | REG_on_held | A6_ns_all_f3_A | 0.9849 | 0.9547 | 0.9875 | 0.9221 | 0.9565 | 1772 |
| B2 | quasileak | U-LABEL | A6_ns_all_f3_A | 0.4961 | 0.4710 | 0.4964 | 0.0000 | 0.2383 | 1772 |
| B2 | quasileak | U-DOC | A6_ns_all_f3_A | 0.4955 | 0.4721 | 0.5110 | 0.0000 | 0.2493 | 1772 |
| B2 | quasileak | SIZE | A6_ns_all_f3_A | 0.9817 | 0.9490 | 0.9858 | 0.9312 | 0.9602 | 1772 |
| B2 | quasileak | REG_on_held | A6_ns_pair_cos | 0.6796 | 0.6159 | 0.5003 | 0.1287 | 0.3403 | 1772 |
| B2 | quasileak | U-LABEL | A6_ns_pair_cos | 0.6726 | 0.6270 | 0.4918 | 0.1287 | 0.3403 | 1772 |
| B2 | quasileak | U-DOC | A6_ns_pair_cos | 0.6770 | 0.6170 | 0.4983 | 0.1287 | 0.3403 | 1772 |
| B2 | quasileak | SIZE | A6_ns_pair_cos | 0.6791 | 0.6270 | 0.4999 | 0.1287 | 0.3403 | 1772 |
| B2 | quasileak | REG_on_held | A6_ns_pair_f3_A | 0.9803 | 0.9473 | 0.9880 | 0.9289 | 0.9590 | 1772 |
| B2 | quasileak | U-LABEL | A6_ns_pair_f3_A | 0.4922 | 0.4709 | 0.5031 | 0.0000 | 0.2442 | 1772 |
| B2 | quasileak | U-DOC | A6_ns_pair_f3_A | 0.4944 | 0.4804 | 0.5254 | 0.0000 | 0.2543 | 1772 |
| B2 | quasileak | SIZE | A6_ns_pair_f3_A | 0.9797 | 0.9496 | 0.9851 | 0.9255 | 0.9585 | 1772 |
| B2 | quasileak | REG_on_held | A7_lexical_bm25 | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | quasileak | U-LABEL | A7_lexical_bm25 | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | quasileak | U-DOC | A7_lexical_bm25 | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | quasileak | SIZE | A7_lexical_bm25 | 0.6803 | 0.6270 | 0.5000 | 0.1292 | 0.3454 | 1772 |
| B2 | privasis | REG_on_held | A0_uniform | 0.7731 | 0.7142 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B2 | privasis | U-LABEL | A0_uniform | 0.7731 | 0.7199 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B2 | privasis | U-DOC | A0_uniform | 0.7731 | 0.6878 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B2 | privasis | U-TEXT | A0_uniform | 0.7731 | 0.7015 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B2 | privasis | SIZE | A0_uniform | 0.7731 | 0.7166 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B2 | privasis | REG_on_held | A1_cos_raw | 0.7918 | 0.7340 | 0.5459 | 0.2014 | 0.4394 | 1410 |
| B2 | privasis | U-LABEL | A1_cos_raw | 0.7913 | 0.7261 | 0.5460 | 0.2014 | 0.4394 | 1410 |
| B2 | privasis | U-DOC | A1_cos_raw | 0.7917 | 0.7231 | 0.5474 | 0.2014 | 0.4394 | 1410 |
| B2 | privasis | U-TEXT | A1_cos_raw | 0.7917 | 0.7305 | 0.5464 | 0.2014 | 0.4394 | 1410 |
| B2 | privasis | SIZE | A1_cos_raw | 0.7917 | 0.7250 | 0.5461 | 0.2014 | 0.4394 | 1410 |
| B2 | privasis | REG_on_held | A1_cos_hist | 0.9577 | 0.8803 | 0.8041 | 0.7362 | 0.8379 | 1410 |
| B2 | privasis | U-LABEL | A1_cos_hist | 0.9568 | 0.8718 | 0.8088 | 0.7383 | 0.8394 | 1410 |
| B2 | privasis | U-DOC | A1_cos_hist | 0.9502 | 0.8680 | 0.8023 | 0.7426 | 0.8387 | 1410 |
| B2 | privasis | U-TEXT | A1_cos_hist | 0.9529 | 0.8745 | 0.8035 | 0.7383 | 0.8368 | 1410 |
| B2 | privasis | SIZE | A1_cos_hist | 0.9507 | 0.8381 | 0.8036 | 0.7355 | 0.8382 | 1410 |
| B2 | privasis | REG_on_held | A2_shared_pca256_cos | 0.7498 | 0.7092 | 0.4969 | 0.1723 | 0.4240 | 1410 |
| B2 | privasis | U-LABEL | A2_shared_pca256_cos | 0.7380 | 0.6866 | 0.5044 | 0.1695 | 0.4194 | 1410 |
| B2 | privasis | U-DOC | A2_shared_pca256_cos | 0.7311 | 0.7062 | 0.5280 | 0.1681 | 0.4172 | 1410 |
| B2 | privasis | U-TEXT | A2_shared_pca256_cos | 0.7377 | 0.7079 | 0.5151 | 0.1716 | 0.4196 | 1410 |
| B2 | privasis | SIZE | A2_shared_pca256_cos | 0.7307 | 0.6932 | 0.4934 | 0.1723 | 0.4259 | 1410 |
| B2 | privasis | REG_on_held | A3_f3_256_sep_W | 0.7689 | 0.7064 | 0.5410 | 0.2270 | 0.4416 | 1410 |
| B2 | privasis | U-LABEL | A3_f3_256_sep_W | 0.7768 | 0.6967 | 0.5113 | 0.2043 | 0.4268 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_W | 0.7667 | 0.7056 | 0.5150 | 0.2071 | 0.4201 | 1410 |
| B2 | privasis | U-TEXT | A3_f3_256_sep_W | 0.7450 | 0.6855 | 0.5380 | 0.2277 | 0.4404 | 1410 |
| B2 | privasis | SIZE | A3_f3_256_sep_W | 0.7586 | 0.6640 | 0.5648 | 0.2355 | 0.4465 | 1410 |
| B2 | privasis | REG_on_held | A3_f3_256_sep_A | 0.8137 | 0.7225 | 0.6641 | 0.4163 | 0.6065 | 1410 |
| B2 | privasis | U-LABEL | A3_f3_256_sep_A | 0.7859 | 0.7078 | 0.5741 | 0.2730 | 0.4827 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_A | 0.7699 | 0.7001 | 0.5742 | 0.2532 | 0.4707 | 1410 |
| B2 | privasis | U-TEXT | A3_f3_256_sep_A | 0.7615 | 0.6948 | 0.5765 | 0.2603 | 0.4762 | 1410 |
| B2 | privasis | SIZE | A3_f3_256_sep_A | 0.7837 | 0.6993 | 0.6356 | 0.3206 | 0.5281 | 1410 |
| B2 | privasis | REG_on_held | A4_f3_full_W | 0.8552 | 0.7727 | 0.7221 | 0.4801 | 0.6626 | 1410 |
| B2 | privasis | U-LABEL | A4_f3_full_W | 0.8449 | 0.7467 | 0.6869 | 0.3652 | 0.5767 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_W | 0.7324 | 0.6424 | 0.6645 | 0.3496 | 0.5589 | 1410 |
| B2 | privasis | U-TEXT | A4_f3_full_W | 0.6975 | 0.6432 | 0.6708 | 0.3532 | 0.5623 | 1410 |
| B2 | privasis | SIZE | A4_f3_full_W | 0.8224 | 0.7129 | 0.7027 | 0.4177 | 0.6200 | 1410 |
| B2 | privasis | REG_on_held | A4_f3_full_A | 0.9163 | 0.8290 | 0.7689 | 0.5879 | 0.7492 | 1410 |
| B2 | privasis | U-LABEL | A4_f3_full_A | 0.8739 | 0.7810 | 0.7196 | 0.4695 | 0.6604 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_A | 0.8345 | 0.7366 | 0.6661 | 0.3972 | 0.6100 | 1410 |
| B2 | privasis | U-TEXT | A4_f3_full_A | 0.8272 | 0.7297 | 0.6710 | 0.4078 | 0.6184 | 1410 |
| B2 | privasis | SIZE | A4_f3_full_A | 0.8989 | 0.7732 | 0.7482 | 0.5475 | 0.7197 | 1410 |
| B2 | privasis | REG_on_held | A5_n1_logreg | 0.9080 | 0.8331 | — | — | — | 1410 |
| B2 | privasis | U-LABEL | A5_n1_logreg | 0.9253 | 0.8504 | — | — | — | 1410 |
| B2 | privasis | U-DOC | A5_n1_logreg | 0.8777 | 0.7842 | — | — | — | 1410 |
| B2 | privasis | U-TEXT | A5_n1_logreg | 0.8549 | 0.7841 | — | — | — | 1410 |
| B2 | privasis | SIZE | A5_n1_logreg | 0.8900 | 0.7900 | — | — | — | 1410 |
| B2 | privasis | REG_on_held | A6_ns_all_cos | 0.7921 | 0.7350 | 0.6065 | 0.2014 | 0.4399 | 1410 |
| B2 | privasis | U-LABEL | A6_ns_all_cos | 0.7918 | 0.7299 | 0.6063 | 0.2014 | 0.4399 | 1410 |
| B2 | privasis | U-DOC | A6_ns_all_cos | 0.7913 | 0.7258 | 0.6072 | 0.2014 | 0.4399 | 1410 |
| B2 | privasis | U-TEXT | A6_ns_all_cos | 0.7919 | 0.7350 | 0.6076 | 0.2014 | 0.4399 | 1410 |
| B2 | privasis | SIZE | A6_ns_all_cos | 0.7913 | 0.7292 | 0.6054 | 0.2014 | 0.4399 | 1410 |
| B2 | privasis | REG_on_held | A6_ns_all_f3_A | 0.9291 | 0.8379 | 0.8391 | 0.6887 | 0.8135 | 1410 |
| B2 | privasis | U-LABEL | A6_ns_all_f3_A | 0.8950 | 0.7593 | 0.8021 | 0.5177 | 0.6943 | 1410 |
| B2 | privasis | U-DOC | A6_ns_all_f3_A | 0.8346 | 0.7199 | 0.7738 | 0.5284 | 0.7002 | 1410 |
| B2 | privasis | U-TEXT | A6_ns_all_f3_A | 0.8514 | 0.7457 | 0.7813 | 0.5426 | 0.7080 | 1410 |
| B2 | privasis | SIZE | A6_ns_all_f3_A | 0.9149 | 0.7879 | 0.8151 | 0.6532 | 0.7900 | 1410 |
| B2 | privasis | REG_on_held | A6_ns_pair_cos | 0.7848 | 0.7200 | 0.4820 | 0.1674 | 0.3931 | 1410 |
| B2 | privasis | U-LABEL | A6_ns_pair_cos | 0.7846 | 0.7229 | 0.4822 | 0.1674 | 0.3931 | 1410 |
| B2 | privasis | U-DOC | A6_ns_pair_cos | 0.7851 | 0.7110 | 0.4822 | 0.1674 | 0.3931 | 1410 |
| B2 | privasis | U-TEXT | A6_ns_pair_cos | 0.7848 | 0.7266 | 0.4825 | 0.1674 | 0.3931 | 1410 |
| B2 | privasis | SIZE | A6_ns_pair_cos | 0.7850 | 0.7152 | 0.4821 | 0.1674 | 0.3931 | 1410 |
| B2 | privasis | REG_on_held | A6_ns_pair_f3_A | 0.9507 | 0.8740 | 0.8571 | 0.7922 | 0.8747 | 1410 |
| B2 | privasis | U-LABEL | A6_ns_pair_f3_A | 0.9343 | 0.7525 | 0.7926 | 0.6809 | 0.7938 | 1410 |
| B2 | privasis | U-DOC | A6_ns_pair_f3_A | 0.9065 | 0.7972 | 0.7485 | 0.6475 | 0.7750 | 1410 |
| B2 | privasis | U-TEXT | A6_ns_pair_f3_A | 0.9209 | 0.8428 | 0.7775 | 0.6823 | 0.7952 | 1410 |
| B2 | privasis | SIZE | A6_ns_pair_f3_A | 0.9453 | 0.8537 | 0.8519 | 0.7780 | 0.8659 | 1410 |
| B2 | privasis | REG_on_held | A7_lexical_bm25 | 0.7731 | 0.7142 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B2 | privasis | U-LABEL | A7_lexical_bm25 | 0.7731 | 0.7199 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B2 | privasis | U-DOC | A7_lexical_bm25 | 0.7731 | 0.6878 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B2 | privasis | U-TEXT | A7_lexical_bm25 | 0.7731 | 0.7015 | 0.5000 | 0.0355 | 0.2889 | 1410 |
| B2 | privasis | SIZE | A7_lexical_bm25 | 0.7731 | 0.7166 | 0.5000 | 0.0355 | 0.2889 | 1410 |

### T6d. Regular-Split Learning Curves (25%, 50%, 100% Training Groups)
| BB | Dataset | Arm | Frac | N_tr | Dec AUROC | Macro-F1 | App AUROC | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | LC_A1_cos_raw | 0.25 | 820 | 0.6832 | 0.6280 | 0.5004 | 1772 |
| B1 | quasileak | LC_A3_f3_256_sep_W | 0.25 | 820 | 0.8703 | 0.8096 | 0.8789 | 1772 |
| B1 | quasileak | LC_A3_f3_256_sep_A | 0.25 | 820 | 0.9163 | 0.8591 | 0.9341 | 1772 |
| B1 | quasileak | LC_A4_f3_full_W | 0.25 | 820 | 0.9107 | 0.8539 | 0.9204 | 1772 |
| B1 | quasileak | LC_A4_f3_full_A | 0.25 | 820 | 0.9457 | 0.9011 | 0.9471 | 1772 |
| B1 | quasileak | LC_A5_n1_logreg | 0.25 | 820 | 0.7747 | 0.6891 | — | 1772 |
| B1 | quasileak | LC_A1_cos_raw | 0.5 | 1640 | 0.6832 | 0.6280 | 0.5004 | 1772 |
| B1 | quasileak | LC_A3_f3_256_sep_W | 0.5 | 1640 | 0.9208 | 0.8602 | 0.9324 | 1772 |
| B1 | quasileak | LC_A3_f3_256_sep_A | 0.5 | 1640 | 0.9495 | 0.9015 | 0.9613 | 1772 |
| B1 | quasileak | LC_A4_f3_full_W | 0.5 | 1640 | 0.9484 | 0.9010 | 0.9493 | 1772 |
| B1 | quasileak | LC_A4_f3_full_A | 0.5 | 1640 | 0.9560 | 0.9163 | 0.9580 | 1772 |
| B1 | quasileak | LC_A5_n1_logreg | 0.5 | 1640 | 0.7929 | 0.7090 | — | 1772 |
| B1 | quasileak | LC_A1_cos_raw | 1.0 | 3282 | 0.6832 | 0.6280 | 0.5004 | 1772 |
| B1 | quasileak | LC_A3_f3_256_sep_W | 1.0 | 3282 | 0.9530 | 0.9084 | 0.9681 | 1772 |
| B1 | quasileak | LC_A3_f3_256_sep_A | 1.0 | 3282 | 0.9652 | 0.9272 | 0.9787 | 1772 |
| B1 | quasileak | LC_A4_f3_full_W | 1.0 | 3282 | 0.9684 | 0.9268 | 0.9753 | 1772 |
| B1 | quasileak | LC_A4_f3_full_A | 1.0 | 3282 | 0.9797 | 0.9356 | 0.9794 | 1772 |
| B1 | quasileak | LC_A5_n1_logreg | 1.0 | 3282 | 0.8101 | 0.7329 | — | 1772 |
| B1 | privasis | LC_A1_cos_raw | 0.25 | 423 | 0.7846 | 0.7204 | 0.5526 | 1410 |
| B1 | privasis | LC_A3_f3_256_sep_W | 0.25 | 423 | 0.5937 | 0.5597 | 0.5030 | 1410 |
| B1 | privasis | LC_A3_f3_256_sep_A | 0.25 | 423 | 0.6005 | 0.5659 | 0.5052 | 1410 |
| B1 | privasis | LC_A4_f3_full_W | 0.25 | 423 | 0.6914 | 0.6287 | 0.6049 | 1410 |
| B1 | privasis | LC_A4_f3_full_A | 0.25 | 423 | 0.8236 | 0.7433 | 0.6928 | 1410 |
| B1 | privasis | LC_A5_n1_logreg | 0.25 | 423 | 0.9890 | 0.9502 | — | 1410 |
| B1 | privasis | LC_A1_cos_raw | 0.5 | 847 | 0.7847 | 0.7200 | 0.5441 | 1410 |
| B1 | privasis | LC_A3_f3_256_sep_W | 0.5 | 847 | 0.7662 | 0.6962 | 0.5027 | 1410 |
| B1 | privasis | LC_A3_f3_256_sep_A | 0.5 | 847 | 0.7548 | 0.6979 | 0.5411 | 1410 |
| B1 | privasis | LC_A4_f3_full_W | 0.5 | 847 | 0.7546 | 0.6888 | 0.6455 | 1410 |
| B1 | privasis | LC_A4_f3_full_A | 0.5 | 847 | 0.8686 | 0.7786 | 0.7208 | 1410 |
| B1 | privasis | LC_A5_n1_logreg | 0.5 | 847 | 0.9923 | 0.9550 | — | 1410 |
| B1 | privasis | LC_A1_cos_raw | 1.0 | 1692 | 0.7853 | 0.7164 | 0.5299 | 1410 |
| B1 | privasis | LC_A3_f3_256_sep_W | 1.0 | 1692 | 0.7714 | 0.7026 | 0.5130 | 1410 |
| B1 | privasis | LC_A3_f3_256_sep_A | 1.0 | 1692 | 0.7777 | 0.7152 | 0.6131 | 1410 |
| B1 | privasis | LC_A4_f3_full_W | 1.0 | 1692 | 0.8391 | 0.7555 | 0.7048 | 1410 |
| B1 | privasis | LC_A4_f3_full_A | 1.0 | 1692 | 0.9004 | 0.8138 | 0.7566 | 1410 |
| B1 | privasis | LC_A5_n1_logreg | 1.0 | 1692 | 0.9932 | 0.9647 | — | 1410 |
| B2 | quasileak | LC_A1_cos_raw | 0.25 | 820 | 0.6858 | 0.6213 | 0.5071 | 1772 |
| B2 | quasileak | LC_A3_f3_256_sep_W | 0.25 | 820 | 0.8840 | 0.8121 | 0.8915 | 1772 |
| B2 | quasileak | LC_A3_f3_256_sep_A | 0.25 | 820 | 0.9488 | 0.8927 | 0.9548 | 1772 |
| B2 | quasileak | LC_A4_f3_full_W | 0.25 | 820 | 0.9386 | 0.8891 | 0.9436 | 1772 |
| B2 | quasileak | LC_A4_f3_full_A | 0.25 | 820 | 0.9462 | 0.9043 | 0.9558 | 1772 |
| B2 | quasileak | LC_A5_n1_logreg | 0.25 | 820 | 0.6289 | 0.5852 | — | 1772 |
| B2 | quasileak | LC_A1_cos_raw | 0.5 | 1640 | 0.6858 | 0.6283 | 0.5071 | 1772 |
| B2 | quasileak | LC_A3_f3_256_sep_W | 0.5 | 1640 | 0.9423 | 0.8946 | 0.9486 | 1772 |
| B2 | quasileak | LC_A3_f3_256_sep_A | 0.5 | 1640 | 0.9692 | 0.9300 | 0.9723 | 1772 |
| B2 | quasileak | LC_A4_f3_full_W | 0.5 | 1640 | 0.9484 | 0.9126 | 0.9586 | 1772 |
| B2 | quasileak | LC_A4_f3_full_A | 0.5 | 1640 | 0.9662 | 0.9282 | 0.9726 | 1772 |
| B2 | quasileak | LC_A5_n1_logreg | 0.5 | 1640 | 0.6492 | 0.5945 | — | 1772 |
| B2 | quasileak | LC_A1_cos_raw | 1.0 | 3282 | 0.6858 | 0.6213 | 0.5071 | 1772 |
| B2 | quasileak | LC_A3_f3_256_sep_W | 1.0 | 3282 | 0.9742 | 0.9386 | 0.9811 | 1772 |
| B2 | quasileak | LC_A3_f3_256_sep_A | 1.0 | 3282 | 0.9806 | 0.9409 | 0.9871 | 1772 |
| B2 | quasileak | LC_A4_f3_full_W | 1.0 | 3282 | 0.9774 | 0.9338 | 0.9842 | 1772 |
| B2 | quasileak | LC_A4_f3_full_A | 1.0 | 3282 | 0.9829 | 0.9474 | 0.9858 | 1772 |
| B2 | quasileak | LC_A5_n1_logreg | 1.0 | 3282 | 0.6718 | 0.6140 | — | 1772 |
| B2 | privasis | LC_A1_cos_raw | 0.25 | 423 | 0.7919 | 0.7313 | 0.5466 | 1410 |
| B2 | privasis | LC_A3_f3_256_sep_W | 0.25 | 423 | 0.5695 | 0.5406 | 0.4941 | 1410 |
| B2 | privasis | LC_A3_f3_256_sep_A | 0.25 | 423 | 0.5731 | 0.5467 | 0.4955 | 1410 |
| B2 | privasis | LC_A4_f3_full_W | 0.25 | 423 | 0.7146 | 0.6520 | 0.6065 | 1410 |
| B2 | privasis | LC_A4_f3_full_A | 0.25 | 423 | 0.8412 | 0.7623 | 0.6983 | 1410 |
| B2 | privasis | LC_A5_n1_logreg | 0.25 | 423 | 0.8122 | 0.7348 | — | 1410 |
| B2 | privasis | LC_A1_cos_raw | 0.5 | 847 | 0.7918 | 0.7303 | 0.5459 | 1410 |
| B2 | privasis | LC_A3_f3_256_sep_W | 0.5 | 847 | 0.7655 | 0.6991 | 0.5172 | 1410 |
| B2 | privasis | LC_A3_f3_256_sep_A | 0.5 | 847 | 0.7703 | 0.6960 | 0.5464 | 1410 |
| B2 | privasis | LC_A4_f3_full_W | 0.5 | 847 | 0.7856 | 0.7158 | 0.6789 | 1410 |
| B2 | privasis | LC_A4_f3_full_A | 0.5 | 847 | 0.8688 | 0.7825 | 0.7242 | 1410 |
| B2 | privasis | LC_A5_n1_logreg | 0.5 | 847 | 0.8661 | 0.7851 | — | 1410 |
| B2 | privasis | LC_A1_cos_raw | 1.0 | 1692 | 0.7918 | 0.7340 | 0.5459 | 1410 |
| B2 | privasis | LC_A3_f3_256_sep_W | 1.0 | 1692 | 0.7689 | 0.7010 | 0.5410 | 1410 |
| B2 | privasis | LC_A3_f3_256_sep_A | 1.0 | 1692 | 0.8137 | 0.7225 | 0.6641 | 1410 |
| B2 | privasis | LC_A4_f3_full_W | 1.0 | 1692 | 0.8552 | 0.7735 | 0.7221 | 1410 |
| B2 | privasis | LC_A4_f3_full_A | 1.0 | 1692 | 0.9163 | 0.8302 | 0.7689 | 1410 |
| B2 | privasis | LC_A5_n1_logreg | 1.0 | 1692 | 0.9080 | 0.8331 | — | 1410 |

![Figure 3](week21_data/figures/fig3_transfer_per_fold.png)
*Figure 3: Per-fold held-family AUROC points and fold mean ± SD bars for `REG_on_held`, `SIZE`, and `U-DOC` across six predeclared arms.*

## T7. Family Probes, Policy/Action Controls and 2x2 Offline Applicability × Action Oracles (E2.3–E2.4)
### T7a. Multiclass Attribute-Family Probes (Offline Diagnostic)
| BB | Dataset | Feature Space | Classes | n | Bal Acc | Macro-F1 | Top-1 | Top Confusions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | N0_full | 8 | 886 | 0.9213 | 0.9198 | 0.9187 | occupation->education:8; education->occupation:7; gender->relationship:6 |
| B1 | quasileak | S_gold_scope_full | 8 | 886 | 1.0000 | 1.0000 | 1.0000 |  |
| B1 | quasileak | Shared_PCA256_N0 | 8 | 886 | 0.8956 | 0.8946 | 0.8928 | occupation->education:12; education->occupation:9; occupation->health:4 |
| B1 | quasileak | A3_f3_256_sep_W_z | 8 | 886 | 0.8266 | 0.8229 | 0.8239 | occupation->education:15; education->occupation:10; occupation->health:9 |
| B1 | quasileak | A3_f3_256_sep_A_z | 8 | 886 | 0.8748 | 0.8733 | 0.8725 | occupation->education:15; education->occupation:10; gender->health:7 |
| B1 | quasileak | A4_f3_full_W_z | 8 | 886 | 0.8403 | 0.8386 | 0.8375 | education->occupation:14; occupation->gender:10; health->occupation:9 |
| B1 | quasileak | A4_f3_full_A_z | 8 | 886 | 0.8846 | 0.8831 | 0.8815 | education->occupation:11; gender->health:7; occupation->education:7 |
| B1 | privasis | N0_full | 7 | 1410 | 0.6484 | 0.6548 | 0.7028 | contact_location->other:44; other->financial_id:40; financial_id->other:32 |
| B1 | privasis | S_gold_scope_full | 7 | 1410 | 0.5240 | 0.5225 | 0.5546 | other->contact_location:97; temporal_age->contact_location:65; other->medical_health:49 |
| B1 | privasis | Shared_PCA256_N0 | 7 | 1410 | 0.5926 | 0.5969 | 0.6511 | other->financial_id:41; financial_id->other:40; contact_location->other:37 |
| B1 | privasis | A3_f3_256_sep_W_z | 7 | 1410 | 0.2325 | 0.2065 | 0.2199 | other->contact_location:79; other->identity_name:55; other->medical_health:54 |
| B1 | privasis | A3_f3_256_sep_A_z | 7 | 1410 | 0.2332 | 0.2160 | 0.2305 | other->contact_location:58; other->medical_health:55; temporal_age->medical_health:54 |
| B1 | privasis | A4_f3_full_W_z | 7 | 1410 | 0.4866 | 0.4542 | 0.4943 | other->medical_health:101; other->demographic_org:43; other->temporal_age:43 |
| B1 | privasis | A4_f3_full_A_z | 7 | 1410 | 0.5241 | 0.5012 | 0.5475 | other->medical_health:76; other->demographic_org:42; other->financial_id:42 |
| B2 | quasileak | N0_full | 8 | 886 | 0.9381 | 0.9370 | 0.9357 | occupation->education:9; health->gender:5; education->occupation:4 |
| B2 | quasileak | S_gold_scope_full | 8 | 886 | 1.0000 | 1.0000 | 1.0000 |  |
| B2 | quasileak | Shared_PCA256_N0 | 8 | 886 | 0.9276 | 0.9263 | 0.9255 | occupation->education:9; nationality->income:4; education->occupation:4 |
| B2 | quasileak | A3_f3_256_sep_W_z | 8 | 886 | 0.8810 | 0.8791 | 0.8792 | occupation->education:10; age->relationship:6; income->nationality:5 |
| B2 | quasileak | A3_f3_256_sep_A_z | 8 | 886 | 0.9148 | 0.9130 | 0.9120 | occupation->education:13; health->occupation:5; gender->relationship:5 |
| B2 | quasileak | A4_f3_full_W_z | 8 | 886 | 0.8894 | 0.8866 | 0.8860 | occupation->education:10; occupation->income:6; occupation->health:5 |
| B2 | quasileak | A4_f3_full_A_z | 8 | 886 | 0.9156 | 0.9138 | 0.9131 | occupation->education:13; occupation->gender:6; gender->relationship:5 |
| B2 | privasis | N0_full | 7 | 1410 | 0.6786 | 0.6859 | 0.7269 | contact_location->other:38; other->financial_id:34; financial_id->other:31 |
| B2 | privasis | S_gold_scope_full | 7 | 1410 | 0.5337 | 0.5289 | 0.5546 | other->contact_location:98; temporal_age->contact_location:66; other->medical_health:55 |
| B2 | privasis | Shared_PCA256_N0 | 7 | 1410 | 0.6254 | 0.6330 | 0.6809 | financial_id->other:44; contact_location->other:42; other->financial_id:34 |
| B2 | privasis | A3_f3_256_sep_W_z | 7 | 1410 | 0.2416 | 0.2204 | 0.2333 | other->temporal_age:65; other->demographic_org:61; other->financial_id:54 |
| B2 | privasis | A3_f3_256_sep_A_z | 7 | 1410 | 0.2715 | 0.2552 | 0.2709 | other->demographic_org:60; other->temporal_age:58; other->medical_health:56 |
| B2 | privasis | A4_f3_full_W_z | 7 | 1410 | 0.4922 | 0.4605 | 0.5064 | other->medical_health:86; other->demographic_org:48; contact_location->identity_name:43 |
| B2 | privasis | A4_f3_full_A_z | 7 | 1410 | 0.4939 | 0.4669 | 0.5156 | other->medical_health:76; other->demographic_org:59; other->temporal_age:50 |

### T7b. Policy, Action, Shuffle, Scope-Permutation Controls and Separate Oracle Reference
| BB | Dataset | Panel | Control ID | Oracle | AUROC | Macro-F1 | WP AUROC | Unchanged Frac | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | shortcut_control | CTRL_PRIOR_surface_v2 | False | 0.6897 | 0.6369 | 0.5000 | — | 1772 |
| B1 | quasileak | shortcut_control | CTRL_ACTION_DIST | False | 0.6900 | 0.6383 | 0.5000 | — | 1772 |
| B1 | quasileak | shortcut_control | CTRL_P_signed_scope_mean | False | 0.6829 | 0.6281 | 0.5000 | — | 1772 |
| B1 | quasileak | shortcut_control | CTRL_MATCHED_SHUFFLE_on_R1_cos | False | 0.5873 | 0.5568 | 0.5000 | 0.141648 | 1772 |
| B1 | quasileak | shortcut_control | CTRL_SCOPE_PERM_on_R1_cos | False | 0.6788 | 0.6210 | 0.5074 | — | 1772 |
| B1 | quasileak | offline_oracle_reference | ORACLE_FAMILY_LOOKUP | True | 1.0000 | 0.7294 | 1.0000 | — | 1772 |
| B1 | privasis | shortcut_control | CTRL_PRIOR_surface_v2 | False | 0.7668 | 0.7042 | 0.5000 | — | 1410 |
| B1 | privasis | shortcut_control | CTRL_ACTION_DIST | False | 0.7619 | 0.7008 | 0.5000 | — | 1410 |
| B1 | privasis | shortcut_control | CTRL_P_signed_scope_mean | False | 0.7844 | 0.7347 | 0.5000 | — | 1410 |
| B1 | privasis | shortcut_control | CTRL_MATCHED_SHUFFLE_on_R1_cos | False | 0.5695 | 0.5734 | 0.4991 | 0.0 | 1410 |
| B1 | privasis | shortcut_control | CTRL_SCOPE_PERM_on_R1_cos | False | 0.7738 | 0.7066 | 0.5417 | — | 1410 |
| B1 | privasis | offline_oracle_reference | ORACLE_FAMILY_LOOKUP | True | 0.8906 | 0.8555 | 0.9259 | — | 1410 |
| B2 | quasileak | shortcut_control | CTRL_PRIOR_surface_v2 | False | 0.6897 | 0.6369 | 0.5000 | — | 1772 |
| B2 | quasileak | shortcut_control | CTRL_ACTION_DIST | False | 0.6900 | 0.6383 | 0.5000 | — | 1772 |
| B2 | quasileak | shortcut_control | CTRL_P_signed_scope_mean | False | 0.6829 | 0.6275 | 0.5000 | — | 1772 |
| B2 | quasileak | shortcut_control | CTRL_MATCHED_SHUFFLE_on_R1_cos | False | 0.5879 | 0.5578 | 0.5392 | 0.141648 | 1772 |
| B2 | quasileak | shortcut_control | CTRL_SCOPE_PERM_on_R1_cos | False | 0.6783 | 0.6160 | 0.4822 | — | 1772 |
| B2 | quasileak | offline_oracle_reference | ORACLE_FAMILY_LOOKUP | True | 1.0000 | 0.7294 | 1.0000 | — | 1772 |
| B2 | privasis | shortcut_control | CTRL_PRIOR_surface_v2 | False | 0.7668 | 0.7042 | 0.5000 | — | 1410 |
| B2 | privasis | shortcut_control | CTRL_ACTION_DIST | False | 0.7619 | 0.7008 | 0.5000 | — | 1410 |
| B2 | privasis | shortcut_control | CTRL_P_signed_scope_mean | False | 0.7859 | 0.7380 | 0.5000 | — | 1410 |
| B2 | privasis | shortcut_control | CTRL_MATCHED_SHUFFLE_on_R1_cos | False | 0.5685 | 0.5589 | 0.4948 | 0.0 | 1410 |
| B2 | privasis | shortcut_control | CTRL_SCOPE_PERM_on_R1_cos | False | 0.7631 | 0.6827 | 0.5379 | — | 1410 |
| B2 | privasis | offline_oracle_reference | ORACLE_FAMILY_LOOKUP | True | 0.8906 | 0.8555 | 0.9259 | — | 1410 |

### T7c. Offline 2x2 Applicability × Action Factorial (Applicability Metadata-Derived)
| BB | Dataset | Regime | Arm | Rel | Act | Oracle | AUROC | ΔAUROC | Macro-F1 | F1(>=0.5) | F1(>0.5) | Multi-Gold | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | REG | A1_cos_raw | Predicted | Parsed | False | 0.6832 | 0.0000 | 0.6280 | 0.6014 | 0.6014 | 0 | 1772 |
| B1 | quasileak | REG | A1_cos_raw | Gold | Parsed | True | 1.0000 | 0.3168 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | REG | A1_cos_raw | Predicted | Gold | True | 0.7319 | 0.0487 | 0.6388 | 0.6388 | 0.6388 | 0 | 1772 |
| B1 | quasileak | REG | A1_cos_raw | Gold | Gold | True | 1.0000 | 0.3168 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | quasileak | REG | A3_f3_256_sep_W | Predicted | Parsed | False | 0.9540 | 0.0000 | 0.9183 | 0.8111 | 0.8111 | 0 | 1772 |
| B1 | quasileak | REG | A3_f3_256_sep_W | Gold | Parsed | True | 1.0000 | 0.0460 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | REG | A3_f3_256_sep_W | Predicted | Gold | True | 0.9803 | 0.0262 | 0.9309 | 0.9309 | 0.9309 | 0 | 1772 |
| B1 | quasileak | REG | A3_f3_256_sep_W | Gold | Gold | True | 1.0000 | 0.0460 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | quasileak | REG | A3_f3_256_sep_A | Predicted | Parsed | False | 0.9654 | 0.0000 | 0.9294 | 0.8037 | 0.8037 | 0 | 1772 |
| B1 | quasileak | REG | A3_f3_256_sep_A | Gold | Parsed | True | 1.0000 | 0.0346 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | REG | A3_f3_256_sep_A | Predicted | Gold | True | 0.9883 | 0.0229 | 0.9393 | 0.9393 | 0.9393 | 0 | 1772 |
| B1 | quasileak | REG | A3_f3_256_sep_A | Gold | Gold | True | 1.0000 | 0.0346 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | quasileak | REG | A4_f3_full_W | Predicted | Parsed | False | 0.9720 | 0.0000 | 0.9397 | 0.7998 | 0.8180 | 0 | 1772 |
| B1 | quasileak | REG | A4_f3_full_W | Gold | Parsed | True | 1.0000 | 0.0280 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | REG | A4_f3_full_W | Predicted | Gold | True | 0.9871 | 0.0151 | 0.9467 | 0.9467 | 0.9467 | 0 | 1772 |
| B1 | quasileak | REG | A4_f3_full_W | Gold | Gold | True | 1.0000 | 0.0280 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | quasileak | REG | A4_f3_full_A | Predicted | Parsed | False | 0.9805 | 0.0000 | 0.9472 | 0.8094 | 0.8182 | 0 | 1772 |
| B1 | quasileak | REG | A4_f3_full_A | Gold | Parsed | True | 1.0000 | 0.0195 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | REG | A4_f3_full_A | Predicted | Gold | True | 0.9922 | 0.0117 | 0.9596 | 0.9596 | 0.9596 | 0 | 1772 |
| B1 | quasileak | REG | A4_f3_full_A | Gold | Gold | True | 1.0000 | 0.0195 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | quasileak | REG | A7_lexical_bm25 | Predicted | Parsed | False | 0.6803 | 0.0000 | 0.6270 | 0.5846 | 0.6036 | 0 | 1772 |
| B1 | quasileak | REG | A7_lexical_bm25 | Gold | Parsed | True | 1.0000 | 0.3197 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | REG | A7_lexical_bm25 | Predicted | Gold | True | 0.7278 | 0.0475 | 0.6193 | 0.6193 | 0.6470 | 0 | 1772 |
| B1 | quasileak | REG | A7_lexical_bm25 | Gold | Gold | True | 1.0000 | 0.3197 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A1_cos_raw | Predicted | Parsed | False | 0.6798 | 0.0000 | 0.6270 | 0.6014 | 0.6014 | 0 | 1772 |
| B1 | quasileak | U-DOC | A1_cos_raw | Gold | Parsed | True | 1.0000 | 0.3202 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A1_cos_raw | Predicted | Gold | True | 0.7290 | 0.0492 | 0.6388 | 0.6388 | 0.6388 | 0 | 1772 |
| B1 | quasileak | U-DOC | A1_cos_raw | Gold | Gold | True | 1.0000 | 0.3202 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_W | Predicted | Parsed | False | 0.5190 | 0.0000 | 0.5015 | 0.5042 | 0.5042 | 0 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_W | Gold | Parsed | True | 1.0000 | 0.4810 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_W | Predicted | Gold | True | 0.5314 | 0.0124 | 0.5206 | 0.5206 | 0.5206 | 0 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_W | Gold | Gold | True | 1.0000 | 0.4810 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_A | Predicted | Parsed | False | 0.5230 | 0.0000 | 0.4964 | 0.5076 | 0.5076 | 0 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_A | Gold | Parsed | True | 1.0000 | 0.4770 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_A | Predicted | Gold | True | 0.5336 | 0.0106 | 0.5174 | 0.5174 | 0.5174 | 0 | 1772 |
| B1 | quasileak | U-DOC | A3_f3_256_sep_A | Gold | Gold | True | 1.0000 | 0.4770 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_W | Predicted | Parsed | False | 0.5010 | 0.0000 | 0.4795 | 0.4970 | 0.4970 | 0 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_W | Gold | Parsed | True | 1.0000 | 0.4990 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_W | Predicted | Gold | True | 0.5041 | 0.0031 | 0.5052 | 0.5052 | 0.5052 | 0 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_W | Gold | Gold | True | 1.0000 | 0.4990 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_A | Predicted | Parsed | False | 0.4921 | 0.0000 | 0.4661 | 0.4795 | 0.4795 | 0 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_A | Gold | Parsed | True | 1.0000 | 0.5079 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_A | Predicted | Gold | True | 0.4945 | 0.0025 | 0.4878 | 0.4878 | 0.4878 | 0 | 1772 |
| B1 | quasileak | U-DOC | A4_f3_full_A | Gold | Gold | True | 1.0000 | 0.5079 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A7_lexical_bm25 | Predicted | Parsed | False | 0.6803 | 0.0000 | 0.6270 | 0.5846 | 0.6036 | 0 | 1772 |
| B1 | quasileak | U-DOC | A7_lexical_bm25 | Gold | Parsed | True | 1.0000 | 0.3197 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B1 | quasileak | U-DOC | A7_lexical_bm25 | Predicted | Gold | True | 0.7278 | 0.0475 | 0.6193 | 0.6193 | 0.6470 | 0 | 1772 |
| B1 | quasileak | U-DOC | A7_lexical_bm25 | Gold | Gold | True | 1.0000 | 0.3197 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B1 | privasis | REG | A1_cos_raw | Predicted | Parsed | False | 0.7853 | 0.0000 | 0.7164 | 0.7207 | 0.7207 | 134 | 1410 |
| B1 | privasis | REG | A1_cos_raw | Gold | Parsed | True | 0.8906 | 0.1053 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | REG | A1_cos_raw | Predicted | Gold | True | 0.8613 | 0.0760 | 0.7363 | 0.7363 | 0.7363 | 134 | 1410 |
| B1 | privasis | REG | A1_cos_raw | Gold | Gold | True | 1.0000 | 0.2147 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B1 | privasis | REG | A3_f3_256_sep_W | Predicted | Parsed | False | 0.7709 | 0.0000 | 0.7042 | 0.6826 | 0.6826 | 134 | 1410 |
| B1 | privasis | REG | A3_f3_256_sep_W | Gold | Parsed | True | 0.8906 | 0.1198 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | REG | A3_f3_256_sep_W | Predicted | Gold | True | 0.8460 | 0.0752 | 0.7508 | 0.7508 | 0.7508 | 134 | 1410 |
| B1 | privasis | REG | A3_f3_256_sep_W | Gold | Gold | True | 1.0000 | 0.2291 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B1 | privasis | REG | A3_f3_256_sep_A | Predicted | Parsed | False | 0.7764 | 0.0000 | 0.7091 | 0.6876 | 0.6876 | 134 | 1410 |
| B1 | privasis | REG | A3_f3_256_sep_A | Gold | Parsed | True | 0.8906 | 0.1142 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | REG | A3_f3_256_sep_A | Predicted | Gold | True | 0.8533 | 0.0769 | 0.7622 | 0.7622 | 0.7622 | 134 | 1410 |
| B1 | privasis | REG | A3_f3_256_sep_A | Gold | Gold | True | 1.0000 | 0.2236 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B1 | privasis | REG | A4_f3_full_W | Predicted | Parsed | False | 0.8285 | 0.0000 | 0.7406 | 0.7476 | 0.7476 | 134 | 1410 |
| B1 | privasis | REG | A4_f3_full_W | Gold | Parsed | True | 0.8906 | 0.0621 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | REG | A4_f3_full_W | Predicted | Gold | True | 0.8764 | 0.0479 | 0.8092 | 0.8092 | 0.8092 | 134 | 1410 |
| B1 | privasis | REG | A4_f3_full_W | Gold | Gold | True | 1.0000 | 0.1715 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B1 | privasis | REG | A4_f3_full_A | Predicted | Parsed | False | 0.9017 | 0.0000 | 0.8056 | 0.8126 | 0.8126 | 134 | 1410 |
| B1 | privasis | REG | A4_f3_full_A | Gold | Parsed | True | 0.8906 | -0.0110 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | REG | A4_f3_full_A | Predicted | Gold | True | 0.9374 | 0.0358 | 0.8708 | 0.8708 | 0.8708 | 134 | 1410 |
| B1 | privasis | REG | A4_f3_full_A | Gold | Gold | True | 1.0000 | 0.0983 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B1 | privasis | REG | A7_lexical_bm25 | Predicted | Parsed | False | 0.7731 | 0.0000 | 0.7142 | 0.7199 | 0.6340 | 134 | 1410 |
| B1 | privasis | REG | A7_lexical_bm25 | Gold | Parsed | True | 0.8906 | 0.1175 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | REG | A7_lexical_bm25 | Predicted | Gold | True | 0.8468 | 0.0737 | 0.7356 | 0.7356 | 0.7488 | 134 | 1410 |
| B1 | privasis | REG | A7_lexical_bm25 | Gold | Gold | True | 1.0000 | 0.2269 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B1 | privasis | U-DOC | A1_cos_raw | Predicted | Parsed | False | 0.7857 | 0.0000 | 0.7155 | 0.7226 | 0.7226 | 134 | 1410 |
| B1 | privasis | U-DOC | A1_cos_raw | Gold | Parsed | True | 0.8906 | 0.1049 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | U-DOC | A1_cos_raw | Predicted | Gold | True | 0.8623 | 0.0765 | 0.7383 | 0.7383 | 0.7383 | 134 | 1410 |
| B1 | privasis | U-DOC | A1_cos_raw | Gold | Gold | True | 1.0000 | 0.2143 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_W | Predicted | Parsed | False | 0.7664 | 0.0000 | 0.7075 | 0.6627 | 0.6627 | 134 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_W | Gold | Parsed | True | 0.8906 | 0.1242 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_W | Predicted | Gold | True | 0.8428 | 0.0764 | 0.7408 | 0.7408 | 0.7408 | 134 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_W | Gold | Gold | True | 1.0000 | 0.2336 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_A | Predicted | Parsed | False | 0.7651 | 0.0000 | 0.7036 | 0.6571 | 0.6571 | 134 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_A | Gold | Parsed | True | 0.8906 | 0.1255 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_A | Predicted | Gold | True | 0.8437 | 0.0786 | 0.7404 | 0.7404 | 0.7404 | 134 | 1410 |
| B1 | privasis | U-DOC | A3_f3_256_sep_A | Gold | Gold | True | 1.0000 | 0.2349 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_W | Predicted | Parsed | False | 0.7293 | 0.0000 | 0.6605 | 0.6354 | 0.6354 | 134 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_W | Gold | Parsed | True | 0.8906 | 0.1613 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_W | Predicted | Gold | True | 0.8144 | 0.0851 | 0.7106 | 0.7106 | 0.7106 | 134 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_W | Gold | Gold | True | 1.0000 | 0.2707 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_A | Predicted | Parsed | False | 0.8406 | 0.0000 | 0.7454 | 0.7418 | 0.7418 | 134 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_A | Gold | Parsed | True | 0.8906 | 0.0500 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_A | Predicted | Gold | True | 0.8920 | 0.0514 | 0.8077 | 0.8077 | 0.8077 | 134 | 1410 |
| B1 | privasis | U-DOC | A4_f3_full_A | Gold | Gold | True | 1.0000 | 0.1594 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B1 | privasis | U-DOC | A7_lexical_bm25 | Predicted | Parsed | False | 0.7731 | 0.0000 | 0.6878 | 0.7199 | 0.6340 | 134 | 1410 |
| B1 | privasis | U-DOC | A7_lexical_bm25 | Gold | Parsed | True | 0.8906 | 0.1175 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B1 | privasis | U-DOC | A7_lexical_bm25 | Predicted | Gold | True | 0.8468 | 0.0737 | 0.7356 | 0.7356 | 0.7488 | 134 | 1410 |
| B1 | privasis | U-DOC | A7_lexical_bm25 | Gold | Gold | True | 1.0000 | 0.2269 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | quasileak | REG | A1_cos_raw | Predicted | Parsed | False | 0.6858 | 0.0000 | 0.6213 | 0.6014 | 0.6014 | 0 | 1772 |
| B2 | quasileak | REG | A1_cos_raw | Gold | Parsed | True | 1.0000 | 0.3142 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | REG | A1_cos_raw | Predicted | Gold | True | 0.7352 | 0.0494 | 0.6521 | 0.6521 | 0.6521 | 0 | 1772 |
| B2 | quasileak | REG | A1_cos_raw | Gold | Gold | True | 1.0000 | 0.3142 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | quasileak | REG | A3_f3_256_sep_W | Predicted | Parsed | False | 0.9747 | 0.0000 | 0.9430 | 0.8283 | 0.8283 | 0 | 1772 |
| B2 | quasileak | REG | A3_f3_256_sep_W | Gold | Parsed | True | 1.0000 | 0.0253 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | REG | A3_f3_256_sep_W | Predicted | Gold | True | 0.9919 | 0.0171 | 0.9542 | 0.9542 | 0.9542 | 0 | 1772 |
| B2 | quasileak | REG | A3_f3_256_sep_W | Gold | Gold | True | 1.0000 | 0.0253 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | quasileak | REG | A3_f3_256_sep_A | Predicted | Parsed | False | 0.9813 | 0.0000 | 0.9519 | 0.8192 | 0.8192 | 0 | 1772 |
| B2 | quasileak | REG | A3_f3_256_sep_A | Gold | Parsed | True | 1.0000 | 0.0187 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | REG | A3_f3_256_sep_A | Predicted | Gold | True | 0.9951 | 0.0137 | 0.9607 | 0.9607 | 0.9607 | 0 | 1772 |
| B2 | quasileak | REG | A3_f3_256_sep_A | Gold | Gold | True | 1.0000 | 0.0187 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | quasileak | REG | A4_f3_full_W | Predicted | Parsed | False | 0.9668 | 0.0000 | 0.9564 | 0.7285 | 0.9347 | 0 | 1772 |
| B2 | quasileak | REG | A4_f3_full_W | Gold | Parsed | True | 1.0000 | 0.0332 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | REG | A4_f3_full_W | Predicted | Gold | True | 0.9762 | 0.0093 | 0.9561 | 0.9561 | 0.9590 | 0 | 1772 |
| B2 | quasileak | REG | A4_f3_full_W | Gold | Gold | True | 1.0000 | 0.0332 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | quasileak | REG | A4_f3_full_A | Predicted | Parsed | False | 0.9829 | 0.0000 | 0.9628 | 0.7851 | 0.8513 | 0 | 1772 |
| B2 | quasileak | REG | A4_f3_full_A | Gold | Parsed | True | 1.0000 | 0.0171 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | REG | A4_f3_full_A | Predicted | Gold | True | 0.9937 | 0.0108 | 0.9620 | 0.9620 | 0.9620 | 0 | 1772 |
| B2 | quasileak | REG | A4_f3_full_A | Gold | Gold | True | 1.0000 | 0.0171 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | quasileak | REG | A7_lexical_bm25 | Predicted | Parsed | False | 0.6803 | 0.0000 | 0.6270 | 0.5846 | 0.6036 | 0 | 1772 |
| B2 | quasileak | REG | A7_lexical_bm25 | Gold | Parsed | True | 1.0000 | 0.3197 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | REG | A7_lexical_bm25 | Predicted | Gold | True | 0.7278 | 0.0475 | 0.6193 | 0.6193 | 0.6470 | 0 | 1772 |
| B2 | quasileak | REG | A7_lexical_bm25 | Gold | Gold | True | 1.0000 | 0.3197 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A1_cos_raw | Predicted | Parsed | False | 0.6826 | 0.0000 | 0.6270 | 0.6014 | 0.6014 | 0 | 1772 |
| B2 | quasileak | U-DOC | A1_cos_raw | Gold | Parsed | True | 1.0000 | 0.3174 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A1_cos_raw | Predicted | Gold | True | 0.7326 | 0.0500 | 0.6521 | 0.6521 | 0.6521 | 0 | 1772 |
| B2 | quasileak | U-DOC | A1_cos_raw | Gold | Gold | True | 1.0000 | 0.3174 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_W | Predicted | Parsed | False | 0.5247 | 0.0000 | 0.5016 | 0.5072 | 0.5072 | 0 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_W | Gold | Parsed | True | 1.0000 | 0.4753 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_W | Predicted | Gold | True | 0.5378 | 0.0131 | 0.5215 | 0.5215 | 0.5215 | 0 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_W | Gold | Gold | True | 1.0000 | 0.4753 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_A | Predicted | Parsed | False | 0.5298 | 0.0000 | 0.5035 | 0.5113 | 0.5113 | 0 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_A | Gold | Parsed | True | 1.0000 | 0.4702 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_A | Predicted | Gold | True | 0.5436 | 0.0138 | 0.5276 | 0.5276 | 0.5276 | 0 | 1772 |
| B2 | quasileak | U-DOC | A3_f3_256_sep_A | Gold | Gold | True | 1.0000 | 0.4702 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_W | Predicted | Parsed | False | 0.4968 | 0.0000 | 0.4743 | 0.4801 | 0.4813 | 0 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_W | Gold | Parsed | True | 1.0000 | 0.5032 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_W | Predicted | Gold | True | 0.4978 | 0.0011 | 0.4837 | 0.4837 | 0.4849 | 0 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_W | Gold | Gold | True | 1.0000 | 0.5032 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_A | Predicted | Parsed | False | 0.4893 | 0.0000 | 0.4696 | 0.4860 | 0.4873 | 0 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_A | Gold | Parsed | True | 1.0000 | 0.5107 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_A | Predicted | Gold | True | 0.4906 | 0.0013 | 0.4933 | 0.4933 | 0.4945 | 0 | 1772 |
| B2 | quasileak | U-DOC | A4_f3_full_A | Gold | Gold | True | 1.0000 | 0.5107 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A7_lexical_bm25 | Predicted | Parsed | False | 0.6803 | 0.0000 | 0.6270 | 0.5846 | 0.6036 | 0 | 1772 |
| B2 | quasileak | U-DOC | A7_lexical_bm25 | Gold | Parsed | True | 1.0000 | 0.3197 | 0.7294 | 0.7294 | 1.0000 | 0 | 1772 |
| B2 | quasileak | U-DOC | A7_lexical_bm25 | Predicted | Gold | True | 0.7278 | 0.0475 | 0.6193 | 0.6193 | 0.6470 | 0 | 1772 |
| B2 | quasileak | U-DOC | A7_lexical_bm25 | Gold | Gold | True | 1.0000 | 0.3197 | 1.0000 | 1.0000 | 1.0000 | 0 | 1772 |
| B2 | privasis | REG | A1_cos_raw | Predicted | Parsed | False | 0.7918 | 0.0000 | 0.7340 | 0.7267 | 0.7267 | 134 | 1410 |
| B2 | privasis | REG | A1_cos_raw | Gold | Parsed | True | 0.8906 | 0.0988 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | REG | A1_cos_raw | Predicted | Gold | True | 0.8606 | 0.0688 | 0.7460 | 0.7460 | 0.7460 | 134 | 1410 |
| B2 | privasis | REG | A1_cos_raw | Gold | Gold | True | 1.0000 | 0.2082 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | privasis | REG | A3_f3_256_sep_W | Predicted | Parsed | False | 0.7667 | 0.0000 | 0.6980 | 0.6780 | 0.6780 | 134 | 1410 |
| B2 | privasis | REG | A3_f3_256_sep_W | Gold | Parsed | True | 0.8906 | 0.1239 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | REG | A3_f3_256_sep_W | Predicted | Gold | True | 0.8467 | 0.0800 | 0.7534 | 0.7534 | 0.7534 | 134 | 1410 |
| B2 | privasis | REG | A3_f3_256_sep_W | Gold | Gold | True | 1.0000 | 0.2333 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | privasis | REG | A3_f3_256_sep_A | Predicted | Parsed | False | 0.8138 | 0.0000 | 0.7275 | 0.7224 | 0.7224 | 134 | 1410 |
| B2 | privasis | REG | A3_f3_256_sep_A | Gold | Parsed | True | 0.8906 | 0.0768 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | REG | A3_f3_256_sep_A | Predicted | Gold | True | 0.8879 | 0.0741 | 0.7950 | 0.7950 | 0.7950 | 134 | 1410 |
| B2 | privasis | REG | A3_f3_256_sep_A | Gold | Gold | True | 1.0000 | 0.1862 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | privasis | REG | A4_f3_full_W | Predicted | Parsed | False | 0.8464 | 0.0000 | 0.7631 | 0.7624 | 0.7624 | 134 | 1410 |
| B2 | privasis | REG | A4_f3_full_W | Gold | Parsed | True | 0.8906 | 0.0442 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | REG | A4_f3_full_W | Predicted | Gold | True | 0.8909 | 0.0445 | 0.8327 | 0.8327 | 0.8327 | 134 | 1410 |
| B2 | privasis | REG | A4_f3_full_W | Gold | Gold | True | 1.0000 | 0.1536 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | privasis | REG | A4_f3_full_A | Predicted | Parsed | False | 0.9180 | 0.0000 | 0.8314 | 0.8248 | 0.8248 | 134 | 1410 |
| B2 | privasis | REG | A4_f3_full_A | Gold | Parsed | True | 0.8906 | -0.0273 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | REG | A4_f3_full_A | Predicted | Gold | True | 0.9485 | 0.0305 | 0.8836 | 0.8836 | 0.8836 | 134 | 1410 |
| B2 | privasis | REG | A4_f3_full_A | Gold | Gold | True | 1.0000 | 0.0820 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | privasis | REG | A7_lexical_bm25 | Predicted | Parsed | False | 0.7731 | 0.0000 | 0.7142 | 0.7199 | 0.6340 | 134 | 1410 |
| B2 | privasis | REG | A7_lexical_bm25 | Gold | Parsed | True | 0.8906 | 0.1175 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | REG | A7_lexical_bm25 | Predicted | Gold | True | 0.8468 | 0.0737 | 0.7356 | 0.7356 | 0.7488 | 134 | 1410 |
| B2 | privasis | REG | A7_lexical_bm25 | Gold | Gold | True | 1.0000 | 0.2269 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | privasis | U-DOC | A1_cos_raw | Predicted | Parsed | False | 0.7917 | 0.0000 | 0.7231 | 0.7281 | 0.7281 | 134 | 1410 |
| B2 | privasis | U-DOC | A1_cos_raw | Gold | Parsed | True | 0.8906 | 0.0989 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | U-DOC | A1_cos_raw | Predicted | Gold | True | 0.8600 | 0.0683 | 0.7473 | 0.7473 | 0.7473 | 134 | 1410 |
| B2 | privasis | U-DOC | A1_cos_raw | Gold | Gold | True | 1.0000 | 0.2083 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_W | Predicted | Parsed | False | 0.7662 | 0.0000 | 0.7063 | 0.6618 | 0.6618 | 134 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_W | Gold | Parsed | True | 0.8906 | 0.1244 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_W | Predicted | Gold | True | 0.8447 | 0.0784 | 0.7385 | 0.7385 | 0.7385 | 134 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_W | Gold | Gold | True | 1.0000 | 0.2338 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_A | Predicted | Parsed | False | 0.7679 | 0.0000 | 0.6992 | 0.6689 | 0.6689 | 134 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_A | Gold | Parsed | True | 0.8906 | 0.1227 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_A | Predicted | Gold | True | 0.8429 | 0.0750 | 0.7422 | 0.7422 | 0.7422 | 134 | 1410 |
| B2 | privasis | U-DOC | A3_f3_256_sep_A | Gold | Gold | True | 1.0000 | 0.2321 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_W | Predicted | Parsed | False | 0.7148 | 0.0000 | 0.6588 | 0.6622 | 0.6622 | 134 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_W | Gold | Parsed | True | 0.8906 | 0.1759 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_W | Predicted | Gold | True | 0.7915 | 0.0767 | 0.7373 | 0.7373 | 0.7373 | 134 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_W | Gold | Gold | True | 1.0000 | 0.2852 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_A | Predicted | Parsed | False | 0.8382 | 0.0000 | 0.7592 | 0.7522 | 0.7522 | 134 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_A | Gold | Parsed | True | 0.8906 | 0.0524 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_A | Predicted | Gold | True | 0.8833 | 0.0450 | 0.8106 | 0.8106 | 0.8106 | 134 | 1410 |
| B2 | privasis | U-DOC | A4_f3_full_A | Gold | Gold | True | 1.0000 | 0.1618 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |
| B2 | privasis | U-DOC | A7_lexical_bm25 | Predicted | Parsed | False | 0.7731 | 0.0000 | 0.6878 | 0.7199 | 0.6340 | 134 | 1410 |
| B2 | privasis | U-DOC | A7_lexical_bm25 | Gold | Parsed | True | 0.8906 | 0.1175 | 0.8555 | 0.8555 | 0.8355 | 134 | 1410 |
| B2 | privasis | U-DOC | A7_lexical_bm25 | Predicted | Gold | True | 0.8468 | 0.0737 | 0.7356 | 0.7356 | 0.7488 | 134 | 1410 |
| B2 | privasis | U-DOC | A7_lexical_bm25 | Gold | Gold | True | 1.0000 | 0.2269 | 1.0000 | 1.0000 | 1.0000 | 134 | 1410 |

## T8. Counterfactual Alignment, Parser v2 Coverage and Ambiguity Audit (E3.1)
| BB | Dataset | Variant | Category | Docs | Clean | Parse OK | Fail | Mean Len | Max Δdoc_t0 | Pos-Match | PM Frac |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | HH | CF1_base_HH | 100 | 100 | 100 | 0 | 776.03 | 1 | 0 | 0.000 |
| B1 | quasileak | HK | CF1_CF2_base_HK | 100 | 100 | 100 | 0 | 775.03 | 0 | 100 | 1.000 |
| B1 | quasileak | KH | CF1_CF2_swap_KH | 100 | 100 | 100 | 0 | 775.03 | 0 | 100 | 1.000 |
| B1 | quasileak | KK | CF1_base_KK | 100 | 100 | 100 | 0 | 774.03 | 1 | 0 | 0.000 |
| B1 | quasileak | HK_para | CF3_paraphrase | 100 | 100 | 100 | 0 | 771.03 | 4 | 0 | 0.000 |
| B1 | quasileak | KH_para | CF3_paraphrase | 100 | 100 | 100 | 0 | 771.03 | 4 | 0 | 0.000 |
| B1 | quasileak | HK_irrel | CF4_irrel_rule | 100 | 100 | 100 | 0 | 793.03 | 18 | 0 | 0.000 |
| B1 | quasileak | HK_repeat | CF0_repeat | 100 | 100 | 100 | 0 | 775.03 | 0 | 100 | 1.000 |
| B1 | quasileak | HK_reorder | CF5_reorder | 100 | 100 | 100 | 0 | 775.03 | 0 | 100 | 1.000 |
| B1 | quasileak | HK_neutral_edit | CF6_neutral_edit | 100 | 100 | 100 | 0 | 775.03 | 0 | 100 | 1.000 |
| B1 | privasis | HH | CF1_base_HH | 100 | 96 | 100 | 0 | 1073.42 | 1 | 0 | 0.000 |
| B1 | privasis | HK | CF1_CF2_base_HK | 100 | 96 | 100 | 0 | 1072.42 | 0 | 100 | 1.000 |
| B1 | privasis | KH | CF1_CF2_swap_KH | 100 | 96 | 100 | 0 | 1072.42 | 0 | 100 | 1.000 |
| B1 | privasis | KK | CF1_base_KK | 100 | 96 | 100 | 0 | 1071.42 | 1 | 0 | 0.000 |
| B1 | privasis | HK_para | CF3_paraphrase | 100 | 96 | 100 | 0 | 1068.44 | 4 | 0 | 0.000 |
| B1 | privasis | KH_para | CF3_paraphrase | 100 | 96 | 100 | 0 | 1068.44 | 4 | 0 | 0.000 |
| B1 | privasis | HK_irrel | CF4_irrel_rule | 100 | 96 | 100 | 0 | 1089.68 | 19 | 0 | 0.000 |
| B1 | privasis | HK_repeat | CF0_repeat | 100 | 96 | 100 | 0 | 1072.42 | 0 | 100 | 1.000 |
| B1 | privasis | HK_reorder | CF5_reorder | 100 | 96 | 100 | 0 | 1072.42 | 0 | 100 | 1.000 |
| B1 | privasis | HK_neutral_edit | CF6_neutral_edit | 100 | 96 | 100 | 0 | 1072.42 | 0 | 100 | 1.000 |
| B2 | quasileak | HH | CF1_base_HH | 100 | 100 | 100 | 0 | 773.32 | 1 | 0 | 0.000 |
| B2 | quasileak | HK | CF1_CF2_base_HK | 100 | 100 | 100 | 0 | 772.32 | 0 | 100 | 1.000 |
| B2 | quasileak | KH | CF1_CF2_swap_KH | 100 | 100 | 100 | 0 | 772.32 | 0 | 100 | 1.000 |
| B2 | quasileak | KK | CF1_base_KK | 100 | 100 | 100 | 0 | 771.32 | 1 | 0 | 0.000 |
| B2 | quasileak | HK_para | CF3_paraphrase | 100 | 100 | 100 | 0 | 768.32 | 4 | 0 | 0.000 |
| B2 | quasileak | KH_para | CF3_paraphrase | 100 | 100 | 100 | 0 | 768.32 | 4 | 0 | 0.000 |
| B2 | quasileak | HK_irrel | CF4_irrel_rule | 100 | 100 | 100 | 0 | 790.32 | 18 | 0 | 0.000 |
| B2 | quasileak | HK_repeat | CF0_repeat | 100 | 100 | 100 | 0 | 772.32 | 0 | 100 | 1.000 |
| B2 | quasileak | HK_reorder | CF5_reorder | 100 | 100 | 100 | 0 | 772.32 | 0 | 100 | 1.000 |
| B2 | quasileak | HK_neutral_edit | CF6_neutral_edit | 100 | 100 | 100 | 0 | 772.32 | 0 | 100 | 1.000 |
| B2 | privasis | HH | CF1_base_HH | 100 | 96 | 100 | 0 | 991.05 | 1 | 0 | 0.000 |
| B2 | privasis | HK | CF1_CF2_base_HK | 100 | 96 | 100 | 0 | 990.05 | 0 | 100 | 1.000 |
| B2 | privasis | KH | CF1_CF2_swap_KH | 100 | 96 | 100 | 0 | 990.05 | 0 | 100 | 1.000 |
| B2 | privasis | KK | CF1_base_KK | 100 | 96 | 100 | 0 | 989.06 | 1 | 0 | 0.000 |
| B2 | privasis | HK_para | CF3_paraphrase | 100 | 96 | 100 | 0 | 986.08 | 4 | 0 | 0.000 |
| B2 | privasis | KH_para | CF3_paraphrase | 100 | 96 | 100 | 0 | 986.08 | 4 | 0 | 0.000 |
| B2 | privasis | HK_irrel | CF4_irrel_rule | 100 | 96 | 100 | 0 | 1007.26 | 19 | 0 | 0.000 |
| B2 | privasis | HK_repeat | CF0_repeat | 100 | 96 | 100 | 0 | 990.05 | 0 | 100 | 1.000 |
| B2 | privasis | HK_reorder | CF5_reorder | 100 | 96 | 100 | 0 | 990.05 | 0 | 100 | 1.000 |
| B2 | privasis | HK_neutral_edit | CF6_neutral_edit | 100 | 96 | 100 | 0 | 990.05 | 0 | 100 | 1.000 |

## T9. Layerwise Displacement, Selective Response, Score-Path Audit and Direction Transfer (E3.2–E3.4)
### T9a. State Displacement and Native N1 Readout Projection
| BB | Dataset | Panel | Layer | Layout | Transition | n | Tgt rel_d | Unaff rel_d | WD Δrel_d | Tgt Δlogit | Unaff |Δl| | SVD k1 | SVD k4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | synthetic_cf | L9 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.0166 | 0.0162 | 0.0004 | -0.0042 | 0.3908 | 0.274 | 0.409 |
| B1 | quasileak | synthetic_cf | L9 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0002 | 0.0002 | 0.0000 | — | — | 0.413 | 1.000 |
| B1 | quasileak | synthetic_cf | L18 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.0668 | 0.1591 | -0.0924 | 0.6883 | 0.2845 | 0.338 | 0.486 |
| B1 | quasileak | synthetic_cf | L18 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0003 | 0.0004 | -0.0000 | — | — | 0.415 | 1.000 |
| B1 | quasileak | synthetic_cf | L23 | N1 | CF0_HK_to_repeat | 100 | — | 0.0000 | — | — | 0.0000 | 0.000 | 0.000 |
| B1 | quasileak | synthetic_cf | L23 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.1274 | 0.1833 | -0.0559 | 1.3189 | 0.5745 | 0.295 | 0.413 |
| B1 | quasileak | synthetic_cf | L23 | N1 | CF1_KK_to_HK_A_K2H | 100 | 0.1991 | 0.1213 | 0.0778 | 0.7304 | 0.3061 | 0.979 | 0.985 |
| B1 | quasileak | synthetic_cf | L23 | N1 | CF3_HK_to_HK_para | 100 | — | 0.2574 | — | — | 0.3725 | 0.967 | 0.976 |
| B1 | quasileak | synthetic_cf | L23 | N1 | CF4_HK_to_HK_irrel | 100 | — | 0.0941 | — | — | 0.3375 | 0.961 | 0.971 |
| B1 | quasileak | synthetic_cf | L23 | N2 | CF0_HK_to_repeat | 100 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B1 | quasileak | synthetic_cf | L23 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0005 | 0.0004 | 0.0000 | — | — | 0.423 | 1.000 |
| B1 | quasileak | synthetic_cf | L23 | N2 | CF1_KK_to_HK_A_K2H | 100 | 0.0001 | 0.0002 | -0.0000 | — | — | 1.000 | 1.000 |
| B1 | quasileak | synthetic_cf | L23 | N2 | CF3_HK_to_HK_para | 100 | — | 0.0010 | — | — | — | 0.800 | 0.864 |
| B1 | quasileak | synthetic_cf | L23 | N2 | CF4_HK_to_HK_irrel | 100 | — | 0.0051 | — | — | — | 0.968 | 0.974 |
| B1 | quasileak | synthetic_cf | L23 | NS_all | CF0_HK_to_repeat | 100 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B1 | quasileak | synthetic_cf | L23 | NS_all | CF1_HH_to_HK_B_H2K | 100 | 0.0000 | 0.0000 | 0.0000 | — | — | 0.000 | 0.000 |
| B1 | quasileak | synthetic_cf | L23 | NS_all | CF1_KK_to_HK_A_K2H | 100 | 0.0000 | 0.0000 | 0.0000 | — | — | 0.000 | 0.000 |
| B1 | quasileak | synthetic_cf | L23 | NS_all | CF3_HK_to_HK_para | 100 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B1 | quasileak | synthetic_cf | L23 | NS_all | CF4_HK_to_HK_irrel | 100 | — | 0.1028 | — | — | — | 0.720 | 0.791 |
| B1 | quasileak | synthetic_cf | L27 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.1214 | 0.1523 | -0.0308 | 0.7173 | 0.3189 | 0.186 | 0.302 |
| B1 | quasileak | synthetic_cf | L27 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0005 | 0.0004 | 0.0001 | — | — | 0.430 | 1.000 |
| B1 | quasileak | synthetic_cf | L31 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.1351 | 0.1487 | -0.0136 | 0.4906 | 0.2169 | 0.115 | 0.227 |
| B1 | quasileak | synthetic_cf | L31 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0006 | 0.0005 | 0.0001 | — | — | 0.414 | 1.000 |
| B1 | quasileak | synthetic_cf | L36 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.1874 | 0.1706 | 0.0168 | 0.5215 | 0.3199 | 0.109 | 0.209 |
| B1 | quasileak | synthetic_cf | L36 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0009 | 0.0007 | 0.0002 | — | — | 0.405 | 1.000 |
| B1 | quasileak | natural | L23 | N1 | natural_H2K | 213 | 0.1667 | — | — | 1.6598 | — | 0.282 | 0.492 |
| B1 | quasileak | natural | L23 | N1 | natural_K2H | 201 | 0.2221 | — | — | 1.1653 | — | 0.956 | 0.968 |
| B1 | quasileak | natural | L23 | N2 | natural_H2K | 213 | 0.0010 | — | — | — | — | 0.106 | 0.379 |
| B1 | quasileak | natural | L23 | N2 | natural_K2H | 201 | 0.0010 | — | — | — | — | 0.102 | 0.355 |
| B1 | quasileak | natural | L23 | N0 | natural_H2K | 213 | 0.0000 | — | — | — | — | 0.000 | 0.000 |
| B1 | quasileak | natural | L23 | N0 | natural_K2H | 201 | 0.0000 | — | — | — | — | 0.000 | 0.000 |
| B1 | privasis | synthetic_cf | L9 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.0221 | 0.0159 | 0.0061 | 0.0133 | 0.0389 | 0.339 | 0.523 |
| B1 | privasis | synthetic_cf | L9 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0004 | 0.0003 | 0.0001 | — | — | 0.625 | 0.951 |
| B1 | privasis | synthetic_cf | L18 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.2485 | 0.0830 | 0.1655 | 3.5091 | 0.6107 | 0.970 | 0.982 |
| B1 | privasis | synthetic_cf | L18 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0006 | 0.0007 | -0.0001 | — | — | 0.588 | 0.946 |
| B1 | privasis | synthetic_cf | L23 | N1 | CF0_HK_to_repeat | 96 | — | 0.0000 | — | — | 0.0000 | 0.000 | 0.000 |
| B1 | privasis | synthetic_cf | L23 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.3567 | 0.1442 | 0.2125 | 3.1319 | 0.5165 | 0.837 | 0.903 |
| B1 | privasis | synthetic_cf | L23 | N1 | CF1_KK_to_HK_A_K2H | 96 | 0.2575 | 0.3093 | -0.0518 | 2.7419 | 0.7293 | 0.446 | 0.626 |
| B1 | privasis | synthetic_cf | L23 | N1 | CF3_HK_to_HK_para | 96 | — | 0.2756 | — | — | 0.9509 | 0.934 | 0.950 |
| B1 | privasis | synthetic_cf | L23 | N1 | CF4_HK_to_HK_irrel | 96 | — | 0.1427 | — | — | 0.3626 | 0.951 | 0.960 |
| B1 | privasis | synthetic_cf | L23 | N2 | CF0_HK_to_repeat | 96 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B1 | privasis | synthetic_cf | L23 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0008 | 0.0008 | -0.0001 | — | — | 0.474 | 0.944 |
| B1 | privasis | synthetic_cf | L23 | N2 | CF1_KK_to_HK_A_K2H | 96 | 0.0003 | 0.0003 | -0.0001 | — | — | 0.684 | 1.000 |
| B1 | privasis | synthetic_cf | L23 | N2 | CF3_HK_to_HK_para | 96 | — | 0.0013 | — | — | — | 0.170 | 0.489 |
| B1 | privasis | synthetic_cf | L23 | N2 | CF4_HK_to_HK_irrel | 96 | — | 0.0049 | — | — | — | 0.550 | 0.615 |
| B1 | privasis | synthetic_cf | L23 | NS_all | CF0_HK_to_repeat | 96 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B1 | privasis | synthetic_cf | L23 | NS_all | CF1_HH_to_HK_B_H2K | 96 | 0.0000 | 0.0000 | 0.0000 | — | — | 0.000 | 0.000 |
| B1 | privasis | synthetic_cf | L23 | NS_all | CF1_KK_to_HK_A_K2H | 96 | 0.0000 | 0.0000 | 0.0000 | — | — | 0.000 | 0.000 |
| B1 | privasis | synthetic_cf | L23 | NS_all | CF3_HK_to_HK_para | 96 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B1 | privasis | synthetic_cf | L23 | NS_all | CF4_HK_to_HK_irrel | 96 | — | 0.2500 | — | — | — | 0.981 | 0.985 |
| B1 | privasis | synthetic_cf | L27 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.2970 | 0.1390 | 0.1580 | 4.4193 | 0.7848 | 0.667 | 0.752 |
| B1 | privasis | synthetic_cf | L27 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0008 | 0.0009 | -0.0001 | — | — | 0.428 | 0.933 |
| B1 | privasis | synthetic_cf | L31 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.3183 | 0.1654 | 0.1529 | 3.7970 | 0.8011 | 0.380 | 0.488 |
| B1 | privasis | synthetic_cf | L31 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0011 | 0.0010 | 0.0001 | — | — | 0.412 | 0.935 |
| B1 | privasis | synthetic_cf | L36 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.3529 | 0.2271 | 0.1258 | 4.7220 | 1.4450 | 0.058 | 0.169 |
| B1 | privasis | synthetic_cf | L36 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0016 | 0.0014 | 0.0003 | — | — | 0.384 | 0.937 |
| B1 | privasis | natural | L23 | N1 | natural_base_to_smoothed | 1410 | — | 0.2707 | — | — | 0.8654 | 0.840 | 0.862 |
| B1 | privasis | natural | L23 | N2 | natural_base_to_smoothed | 1410 | — | 0.0066 | — | — | — | 0.706 | 0.737 |
| B1 | privasis | natural | L23 | N0 | natural_base_to_smoothed | 1410 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B2 | quasileak | synthetic_cf | L8 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.0284 | 0.0288 | -0.0004 | 0.0465 | 0.1086 | 0.229 | 0.411 |
| B2 | quasileak | synthetic_cf | L8 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0002 | 0.0002 | -0.0000 | — | — | 0.511 | 1.000 |
| B2 | quasileak | synthetic_cf | L16 | N1 | CF0_HK_to_repeat | 100 | — | 0.0000 | — | — | 0.0000 | 0.000 | 0.000 |
| B2 | quasileak | synthetic_cf | L16 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.0612 | 0.0648 | -0.0036 | 0.1804 | 0.1634 | 0.278 | 0.477 |
| B2 | quasileak | synthetic_cf | L16 | N1 | CF1_KK_to_HK_A_K2H | 100 | 0.0759 | 0.0679 | 0.0080 | 0.0925 | 0.1062 | 0.383 | 0.516 |
| B2 | quasileak | synthetic_cf | L16 | N1 | CF3_HK_to_HK_para | 100 | — | 0.0927 | — | — | 0.2059 | 0.279 | 0.455 |
| B2 | quasileak | synthetic_cf | L16 | N1 | CF4_HK_to_HK_irrel | 100 | — | 0.0555 | — | — | 0.2083 | 0.272 | 0.455 |
| B2 | quasileak | synthetic_cf | L16 | N2 | CF0_HK_to_repeat | 100 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B2 | quasileak | synthetic_cf | L16 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0002 | 0.0002 | 0.0000 | — | — | 0.531 | 1.000 |
| B2 | quasileak | synthetic_cf | L16 | N2 | CF1_KK_to_HK_A_K2H | 100 | 0.0001 | 0.0001 | 0.0000 | — | — | 1.000 | 1.000 |
| B2 | quasileak | synthetic_cf | L16 | N2 | CF3_HK_to_HK_para | 100 | — | 0.0003 | — | — | — | 0.169 | 0.610 |
| B2 | quasileak | synthetic_cf | L16 | N2 | CF4_HK_to_HK_irrel | 100 | — | 0.0020 | — | — | — | 0.063 | 0.194 |
| B2 | quasileak | synthetic_cf | L16 | NS_all | CF0_HK_to_repeat | 100 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B2 | quasileak | synthetic_cf | L16 | NS_all | CF1_HH_to_HK_B_H2K | 100 | 0.0000 | 0.0000 | 0.0000 | — | — | 0.000 | 0.000 |
| B2 | quasileak | synthetic_cf | L16 | NS_all | CF1_KK_to_HK_A_K2H | 100 | 0.0000 | 0.0000 | 0.0000 | — | — | 0.000 | 0.000 |
| B2 | quasileak | synthetic_cf | L16 | NS_all | CF3_HK_to_HK_para | 100 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B2 | quasileak | synthetic_cf | L16 | NS_all | CF4_HK_to_HK_irrel | 100 | — | 0.0518 | — | — | — | 0.186 | 0.384 |
| B2 | quasileak | synthetic_cf | L21 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.0510 | 0.0549 | -0.0039 | 0.8670 | 0.9333 | 0.266 | 0.451 |
| B2 | quasileak | synthetic_cf | L21 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0001 | 0.0001 | 0.0000 | — | — | 0.527 | 1.000 |
| B2 | quasileak | synthetic_cf | L24 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.0463 | 0.0507 | -0.0044 | 0.2721 | 0.2840 | 0.243 | 0.427 |
| B2 | quasileak | synthetic_cf | L24 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0001 | 0.0001 | 0.0000 | — | — | 0.531 | 1.000 |
| B2 | quasileak | synthetic_cf | L27 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.0419 | 0.0461 | -0.0042 | 0.1969 | 0.2366 | 0.221 | 0.381 |
| B2 | quasileak | synthetic_cf | L27 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0001 | 0.0001 | 0.0000 | — | — | 0.510 | 1.000 |
| B2 | quasileak | synthetic_cf | L32 | N1 | CF1_HH_to_HK_B_H2K | 100 | 0.0534 | 0.0595 | -0.0061 | 0.0228 | 0.0670 | 0.241 | 0.407 |
| B2 | quasileak | synthetic_cf | L32 | N2 | CF1_HH_to_HK_B_H2K | 100 | 0.0002 | 0.0002 | 0.0000 | — | — | 0.540 | 1.000 |
| B2 | quasileak | natural | L16 | N1 | natural_H2K | 213 | 0.0620 | — | — | 0.3872 | — | 0.131 | 0.354 |
| B2 | quasileak | natural | L16 | N1 | natural_K2H | 201 | 0.0606 | — | — | 0.3031 | — | 0.110 | 0.340 |
| B2 | quasileak | natural | L16 | N2 | natural_H2K | 213 | 0.0002 | — | — | — | — | 0.304 | 0.874 |
| B2 | quasileak | natural | L16 | N2 | natural_K2H | 201 | 0.0002 | — | — | — | — | 0.406 | 1.000 |
| B2 | quasileak | natural | L16 | N0 | natural_H2K | 213 | 0.0000 | — | — | — | — | 0.000 | 0.000 |
| B2 | quasileak | natural | L16 | N0 | natural_K2H | 201 | 0.0000 | — | — | — | — | 0.000 | 0.000 |
| B2 | privasis | synthetic_cf | L8 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.0399 | 0.0311 | 0.0088 | 0.0276 | 0.0759 | 0.227 | 0.394 |
| B2 | privasis | synthetic_cf | L8 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0001 | 0.0001 | 0.0000 | — | — | 1.000 | 1.000 |
| B2 | privasis | synthetic_cf | L16 | N1 | CF0_HK_to_repeat | 96 | — | 0.0000 | — | — | 0.0000 | 0.000 | 0.000 |
| B2 | privasis | synthetic_cf | L16 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.1247 | 0.0857 | 0.0391 | 1.1648 | 0.3250 | 0.226 | 0.361 |
| B2 | privasis | synthetic_cf | L16 | N1 | CF1_KK_to_HK_A_K2H | 96 | 0.1246 | 0.1224 | 0.0022 | 1.0138 | 0.3607 | 0.240 | 0.458 |
| B2 | privasis | synthetic_cf | L16 | N1 | CF3_HK_to_HK_para | 96 | — | 0.1559 | — | — | 0.4648 | 0.144 | 0.308 |
| B2 | privasis | synthetic_cf | L16 | N1 | CF4_HK_to_HK_irrel | 96 | — | 0.0969 | — | — | 0.3100 | 0.160 | 0.310 |
| B2 | privasis | synthetic_cf | L16 | N2 | CF0_HK_to_repeat | 96 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B2 | privasis | synthetic_cf | L16 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0002 | 0.0001 | 0.0000 | — | — | 1.000 | 1.000 |
| B2 | privasis | synthetic_cf | L16 | N2 | CF1_KK_to_HK_A_K2H | 96 | 0.0000 | 0.0000 | 0.0000 | — | — | 0.000 | 0.000 |
| B2 | privasis | synthetic_cf | L16 | N2 | CF3_HK_to_HK_para | 96 | — | 0.0005 | — | — | — | 0.296 | 0.768 |
| B2 | privasis | synthetic_cf | L16 | N2 | CF4_HK_to_HK_irrel | 96 | — | 0.0018 | — | — | — | 0.122 | 0.334 |
| B2 | privasis | synthetic_cf | L16 | NS_all | CF0_HK_to_repeat | 96 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B2 | privasis | synthetic_cf | L16 | NS_all | CF1_HH_to_HK_B_H2K | 96 | 0.0000 | 0.0000 | 0.0000 | — | — | 0.000 | 0.000 |
| B2 | privasis | synthetic_cf | L16 | NS_all | CF1_KK_to_HK_A_K2H | 96 | 0.0000 | 0.0000 | 0.0000 | — | — | 0.000 | 0.000 |
| B2 | privasis | synthetic_cf | L16 | NS_all | CF3_HK_to_HK_para | 96 | — | 0.0000 | — | — | — | 0.000 | 0.000 |
| B2 | privasis | synthetic_cf | L16 | NS_all | CF4_HK_to_HK_irrel | 96 | — | 0.1138 | — | — | — | 0.257 | 0.448 |
| B2 | privasis | synthetic_cf | L21 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.1013 | 0.0715 | 0.0298 | 2.2172 | 0.8212 | 0.196 | 0.350 |
| B2 | privasis | synthetic_cf | L21 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0001 | 0.0001 | 0.0000 | — | — | 1.000 | 1.000 |
| B2 | privasis | synthetic_cf | L24 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.0953 | 0.0681 | 0.0272 | 1.3309 | 0.5242 | 0.185 | 0.340 |
| B2 | privasis | synthetic_cf | L24 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0001 | 0.0001 | 0.0000 | — | — | 1.000 | 1.000 |
| B2 | privasis | synthetic_cf | L27 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.0905 | 0.0675 | 0.0230 | 0.4854 | 0.2535 | 0.160 | 0.306 |
| B2 | privasis | synthetic_cf | L27 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0001 | 0.0001 | 0.0000 | — | — | 1.000 | 1.000 |
| B2 | privasis | synthetic_cf | L32 | N1 | CF1_HH_to_HK_B_H2K | 96 | 0.1059 | 0.0888 | 0.0171 | 0.6478 | 0.4576 | 0.268 | 0.483 |
| B2 | privasis | synthetic_cf | L32 | N2 | CF1_HH_to_HK_B_H2K | 96 | 0.0001 | 0.0001 | 0.0000 | — | — | 1.000 | 1.000 |
| B2 | privasis | natural | L16 | N1 | natural_base_to_smoothed | 1410 | — | 0.2309 | — | — | 0.8936 | 0.093 | 0.186 |
| B2 | privasis | natural | L16 | N2 | natural_base_to_smoothed | 1410 | — | 0.0031 | — | — | — | 0.028 | 0.093 |
| B2 | privasis | natural | L16 | N0 | natural_base_to_smoothed | 1410 | — | 0.0000 | — | — | — | 0.000 | 0.000 |

### T9b. Natural and Synthetic Selectivity Metrics (Reported Separately)
| BB | Dataset | Panel | Subset | Arm | n | Tgt BC | Unaff St | Unaff BC | DiD(same) | DiD(|u|) | CF2 Swap | CF3 Para BC | CF4 Irr BC | CF5 Reord | CF6 Neut | CF4 Irr Mass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | synthetic_cf | all_clean | N1_logreg | 100 | 0.3325 | 0.8825 | 0.6075 | 0.1421 | 0.1101 | 0.0600 | 0.5250 | 0.5850 | 0.5250 | 0.5600 | — |
| B1 | quasileak | synthetic_cf | all_clean | R1_cos_raw | 100 | 0.5000 | 0.5000 | 0.5000 | 0.0002 | 0.0002 | 0.0000 | 0.5000 | 0.0000 | 0.5000 | 0.5000 | 0.3329 |
| B1 | quasileak | synthetic_cf | all_clean | R0_cos_hist | 100 | 0.4975 | 0.4975 | 0.4975 | 0.0151 | 0.0151 | 0.0000 | 0.4900 | 0.0750 | 0.4900 | 0.4900 | 0.3275 |
| B1 | quasileak | synthetic_cf | all_clean | F3_256_sep_W | 100 | 0.9675 | 0.9675 | 0.9675 | 0.8980 | 0.8980 | 0.9200 | 0.9650 | 0.9650 | 0.9650 | 0.9650 | 0.0450 |
| B1 | quasileak | synthetic_cf | all_clean | F3_256_sep_A | 100 | 0.9650 | 0.9650 | 0.9650 | 0.9075 | 0.9075 | 0.9200 | 0.9600 | 0.9600 | 0.9600 | 0.9600 | 0.0257 |
| B1 | quasileak | synthetic_cf | all_clean | F3_full_W | 100 | 0.9625 | 0.9625 | 0.9625 | 0.9173 | 0.9173 | 0.9200 | 0.9600 | 0.9600 | 0.9600 | 0.9600 | 0.0181 |
| B1 | quasileak | synthetic_cf | all_clean | F3_full_A | 100 | 0.9750 | 0.9750 | 0.9750 | 0.9521 | 0.9521 | 0.9400 | 0.9700 | 0.9700 | 0.9700 | 0.9700 | 0.0235 |
| B1 | quasileak | synthetic_cf | all_clean | NS_all_cos | 100 | 0.5000 | 0.5000 | 0.5000 | 0.0002 | 0.0002 | 0.0000 | 0.5000 | 0.0000 | 0.5000 | 0.5000 | 0.3329 |
| B1 | quasileak | synthetic_cf | all_clean | NS_all_f3_W | 100 | 0.9650 | 0.9650 | 0.9650 | 0.9324 | 0.9324 | 0.8800 | 0.9700 | 0.9700 | 0.9700 | 0.9700 | 0.0088 |
| B1 | quasileak | synthetic_cf | all_clean | NS_all_f3_A | 100 | 0.9825 | 0.9825 | 0.9825 | 0.9488 | 0.9488 | 0.9500 | 0.9800 | 0.9750 | 0.9800 | 0.9800 | 0.0063 |
| B1 | quasileak | synthetic_cf | all_clean | NS_pair_cos | 100 | 0.7575 | 0.7575 | 0.7575 | 0.0264 | 0.0264 | 0.4200 | 0.7500 | 0.3300 | 0.7500 | 0.7500 | 0.3280 |
| B1 | quasileak | synthetic_cf | all_clean | NS_pair_f3_W | 100 | 0.9825 | 0.9825 | 0.9825 | 0.9400 | 0.9400 | 0.9600 | 0.9800 | 0.9750 | 0.9800 | 0.9800 | 0.0216 |
| B1 | quasileak | synthetic_cf | all_clean | NS_pair_f3_A | 100 | 0.9675 | 0.9675 | 0.9675 | 0.9338 | 0.9338 | 0.9200 | 0.9700 | 0.9650 | 0.9700 | 0.9700 | 0.0175 |
| B1 | quasileak | natural | all_test | N1_logreg | 447 | 0.5000 | 0.7712 | 0.6441 | — | 0.0986 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | R1_cos_raw | 447 | 0.3889 | 0.5254 | 0.4301 | — | -0.0762 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | R0_cos_hist | 447 | 0.3986 | 0.5593 | 0.4703 | — | -0.0726 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | F3_256_sep_W | 447 | 0.8430 | 0.9089 | 0.8750 | — | 0.3379 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | F3_256_sep_A | 447 | 0.8816 | 0.9343 | 0.9089 | — | 0.3600 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | F3_full_W | 447 | 0.8768 | 0.9025 | 0.8856 | — | 0.4014 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | F3_full_A | 447 | 0.8961 | 0.9153 | 0.8962 | — | 0.4617 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | NS_all_cos | 447 | 0.3889 | 0.5233 | 0.4301 | — | -0.0762 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | NS_all_f3_W | 447 | 0.9010 | 0.9470 | 0.9280 | — | 0.4461 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | NS_all_f3_A | 447 | 0.9082 | 0.9640 | 0.9513 | — | 0.4601 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | NS_pair_cos | 447 | 0.4082 | 0.4831 | 0.3475 | — | -0.0732 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | NS_pair_f3_W | 447 | 0.8696 | 0.9131 | 0.8877 | — | 0.4409 | — | — | — | — | — | — |
| B1 | quasileak | natural | all_test | NS_pair_f3_A | 447 | 0.9203 | 0.9216 | 0.9047 | — | 0.4515 | — | — | — | — | — | — |
| B1 | privasis | synthetic_cf | all_clean | N1_logreg | 96 | 0.3099 | 0.8932 | 0.6016 | 0.2474 | 0.2133 | 0.0729 | 0.5990 | 0.6354 | 0.5573 | 0.6458 | — |
| B1 | privasis | synthetic_cf | all_clean | R1_cos_raw | 96 | 0.5417 | 0.5417 | 0.5417 | 0.0011 | 0.0011 | 0.0000 | 0.5469 | 0.1458 | 0.5469 | 0.5469 | 0.3312 |
| B1 | privasis | synthetic_cf | all_clean | R0_cos_hist | 96 | 0.6302 | 0.6302 | 0.6302 | 0.1570 | 0.1570 | 0.0729 | 0.6354 | 0.5208 | 0.6354 | 0.6354 | 0.2652 |
| B1 | privasis | synthetic_cf | all_clean | F3_256_sep_W | 96 | 0.4766 | 0.4766 | 0.4766 | -0.0043 | -0.0043 | 0.0208 | 0.4688 | 0.4323 | 0.4688 | 0.4688 | 0.3148 |
| B1 | privasis | synthetic_cf | all_clean | F3_256_sep_A | 96 | 0.4922 | 0.4922 | 0.4922 | 0.0031 | 0.0031 | 0.0104 | 0.4792 | 0.4635 | 0.4792 | 0.4792 | 0.3162 |
| B1 | privasis | synthetic_cf | all_clean | F3_full_W | 96 | 0.6120 | 0.6120 | 0.6120 | 0.2636 | 0.2636 | 0.0521 | 0.6094 | 0.5469 | 0.6094 | 0.6094 | 0.2523 |
| B1 | privasis | synthetic_cf | all_clean | F3_full_A | 96 | 0.7448 | 0.7448 | 0.7448 | 0.3997 | 0.3997 | 0.3021 | 0.7500 | 0.6719 | 0.7500 | 0.7500 | 0.1374 |
| B1 | privasis | synthetic_cf | all_clean | NS_all_cos | 96 | 0.5286 | 0.5286 | 0.5286 | 0.0016 | 0.0016 | 0.0000 | 0.5312 | 0.1146 | 0.5312 | 0.5312 | 0.3307 |
| B1 | privasis | synthetic_cf | all_clean | NS_all_f3_W | 96 | 0.6328 | 0.6328 | 0.6328 | 0.2466 | 0.2466 | 0.1458 | 0.6198 | 0.5312 | 0.6198 | 0.6198 | 0.0667 |
| B1 | privasis | synthetic_cf | all_clean | NS_all_f3_A | 96 | 0.6615 | 0.6615 | 0.6615 | 0.2999 | 0.2999 | 0.1354 | 0.6615 | 0.5677 | 0.6615 | 0.6615 | 0.1373 |
| B1 | privasis | synthetic_cf | all_clean | NS_pair_cos | 96 | 0.7656 | 0.7656 | 0.7656 | 0.1312 | 0.1312 | 0.5417 | 0.7656 | 0.4323 | 0.7656 | 0.7656 | 0.2560 |
| B1 | privasis | synthetic_cf | all_clean | NS_pair_f3_W | 96 | 0.3438 | 0.3438 | 0.3438 | -0.2284 | -0.2284 | 0.0938 | 0.3438 | 0.2344 | 0.3438 | 0.3438 | 0.4127 |
| B1 | privasis | synthetic_cf | all_clean | NS_pair_f3_A | 96 | 0.3516 | 0.3516 | 0.3516 | -0.2742 | -0.2742 | 0.0104 | 0.3594 | 0.3125 | 0.3594 | 0.3594 | 0.4758 |
| B1 | privasis | natural | all_units_paraphrase | N1_logreg | 293 | — | — | — | — | — | — | 0.9511 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | R1_cos_raw | 293 | — | — | — | — | — | — | 0.6454 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | R0_cos_hist | 293 | — | — | — | — | — | — | 0.7723 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | F3_256_sep_W | 293 | — | — | — | — | — | — | 0.5901 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | F3_256_sep_A | 293 | — | — | — | — | — | — | 0.5738 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | F3_full_W | 293 | — | — | — | — | — | — | 0.6475 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | F3_full_A | 293 | — | — | — | — | — | — | 0.7014 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | NS_all_cos | 293 | — | — | — | — | — | — | 0.6369 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | NS_all_f3_W | 293 | — | — | — | — | — | — | 0.7823 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | NS_all_f3_A | 293 | — | — | — | — | — | — | 0.7660 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | NS_pair_cos | 293 | — | — | — | — | — | — | 0.6482 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | NS_pair_f3_W | 293 | — | — | — | — | — | — | 0.8149 | — | — | — | — |
| B1 | privasis | natural | all_units_paraphrase | NS_pair_f3_A | 293 | — | — | — | — | — | — | 0.8248 | — | — | — | — |
| B2 | quasileak | synthetic_cf | all_clean | N1_logreg | 100 | 0.1000 | 0.9475 | 0.5175 | 0.0298 | 0.0066 | 0.0000 | 0.4800 | 0.5150 | 0.4800 | 0.5200 | — |
| B2 | quasileak | synthetic_cf | all_clean | R1_cos_raw | 100 | 0.5000 | 0.5000 | 0.5000 | 0.0010 | 0.0010 | 0.0000 | 0.5000 | 0.0000 | 0.5000 | 0.5000 | 0.3312 |
| B2 | quasileak | synthetic_cf | all_clean | R0_cos_hist | 100 | 0.6750 | 0.6750 | 0.6750 | 0.2459 | 0.2459 | 0.1600 | 0.6750 | 0.5150 | 0.6750 | 0.6750 | 0.2880 |
| B2 | quasileak | synthetic_cf | all_clean | F3_256_sep_W | 100 | 0.9800 | 0.9800 | 0.9800 | 0.9227 | 0.9227 | 0.9500 | 0.9800 | 0.9800 | 0.9800 | 0.9800 | 0.0393 |
| B2 | quasileak | synthetic_cf | all_clean | F3_256_sep_A | 100 | 0.9825 | 0.9825 | 0.9825 | 0.9334 | 0.9334 | 0.9600 | 0.9800 | 0.9800 | 0.9800 | 0.9800 | 0.0196 |
| B2 | quasileak | synthetic_cf | all_clean | F3_full_W | 100 | 0.9625 | 0.9625 | 0.9625 | 0.9340 | 0.9340 | 0.8600 | 0.9600 | 0.9600 | 0.9600 | 0.9600 | 0.0300 |
| B2 | quasileak | synthetic_cf | all_clean | F3_full_A | 100 | 0.9775 | 0.9775 | 0.9775 | 0.9636 | 0.9636 | 0.9100 | 0.9800 | 0.9800 | 0.9800 | 0.9800 | 0.0001 |
| B2 | quasileak | synthetic_cf | all_clean | NS_all_cos | 100 | 0.5000 | 0.5000 | 0.5000 | 0.0014 | 0.0014 | 0.0000 | 0.5000 | 0.0000 | 0.5000 | 0.5000 | 0.3308 |
| B2 | quasileak | synthetic_cf | all_clean | NS_all_f3_W | 100 | 0.9750 | 0.9750 | 0.9750 | 0.9493 | 0.9493 | 0.9500 | 0.9750 | 0.9750 | 0.9750 | 0.9750 | 0.0200 |
| B2 | quasileak | synthetic_cf | all_clean | NS_all_f3_A | 100 | 0.9800 | 0.9800 | 0.9800 | 0.9430 | 0.9430 | 0.9400 | 0.9750 | 0.9750 | 0.9750 | 0.9750 | 0.0285 |
| B2 | quasileak | synthetic_cf | all_clean | NS_pair_cos | 100 | 0.5000 | 0.5000 | 0.5000 | 0.0003 | 0.0003 | 0.0000 | 0.5000 | 0.0000 | 0.5000 | 0.5000 | 0.3309 |
| B2 | quasileak | synthetic_cf | all_clean | NS_pair_f3_W | 100 | 0.9800 | 0.9800 | 0.9800 | 0.9380 | 0.9380 | 0.9600 | 0.9800 | 0.9750 | 0.9800 | 0.9800 | 0.0461 |
| B2 | quasileak | synthetic_cf | all_clean | NS_pair_f3_A | 100 | 0.9800 | 0.9800 | 0.9800 | 0.9610 | 0.9610 | 0.9600 | 0.9800 | 0.9800 | 0.9800 | 0.9800 | 0.0161 |
| B2 | quasileak | natural | all_test | N1_logreg | 447 | 0.1739 | 0.8750 | 0.6059 | — | -0.0020 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | R1_cos_raw | 447 | 0.3841 | 0.5212 | 0.4174 | — | -0.0758 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | R0_cos_hist | 447 | 0.4444 | 0.6186 | 0.5169 | — | -0.0235 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | F3_256_sep_W | 447 | 0.8913 | 0.9216 | 0.8983 | — | 0.4027 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | F3_256_sep_A | 447 | 0.9010 | 0.9216 | 0.9068 | — | 0.4394 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | F3_full_W | 447 | 0.8502 | 0.9619 | 0.9386 | — | 0.4327 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | F3_full_A | 447 | 0.8768 | 0.9725 | 0.9513 | — | 0.4676 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | NS_all_cos | 447 | 0.4058 | 0.5191 | 0.4322 | — | -0.0757 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | NS_all_f3_W | 447 | 0.9034 | 0.9089 | 0.8877 | — | 0.4429 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | NS_all_f3_A | 447 | 0.9275 | 0.9386 | 0.9258 | — | 0.4756 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | NS_pair_cos | 447 | 0.3816 | 0.5085 | 0.4004 | — | -0.0758 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | NS_pair_f3_W | 447 | 0.8937 | 0.9025 | 0.8750 | — | 0.4593 | — | — | — | — | — | — |
| B2 | quasileak | natural | all_test | NS_pair_f3_A | 447 | 0.9300 | 0.9110 | 0.8983 | — | 0.4719 | — | — | — | — | — | — |
| B2 | privasis | synthetic_cf | all_clean | N1_logreg | 96 | 0.1172 | 0.9505 | 0.5339 | 0.0894 | 0.0706 | 0.0000 | 0.5365 | 0.5312 | 0.5469 | 0.5521 | — |
| B2 | privasis | synthetic_cf | all_clean | R1_cos_raw | 96 | 0.5417 | 0.5417 | 0.5417 | 0.0045 | 0.0045 | 0.0000 | 0.5417 | 0.1042 | 0.5417 | 0.5417 | 0.3288 |
| B2 | privasis | synthetic_cf | all_clean | R0_cos_hist | 96 | 0.8281 | 0.8281 | 0.8281 | 0.2974 | 0.2974 | 0.4688 | 0.8333 | 0.6250 | 0.8333 | 0.8333 | 0.2116 |
| B2 | privasis | synthetic_cf | all_clean | F3_256_sep_W | 96 | 0.4948 | 0.4948 | 0.4948 | 0.0133 | 0.0133 | 0.0104 | 0.4792 | 0.4635 | 0.4792 | 0.4792 | 0.3375 |
| B2 | privasis | synthetic_cf | all_clean | F3_256_sep_A | 96 | 0.5104 | 0.5104 | 0.5104 | 0.0215 | 0.0215 | 0.0208 | 0.4948 | 0.4844 | 0.4948 | 0.4948 | 0.3356 |
| B2 | privasis | synthetic_cf | all_clean | F3_full_W | 96 | 0.5729 | 0.5729 | 0.5729 | 0.2547 | 0.2547 | 0.0417 | 0.5938 | 0.5521 | 0.5938 | 0.5938 | 0.1569 |
| B2 | privasis | synthetic_cf | all_clean | F3_full_A | 96 | 0.7135 | 0.7135 | 0.7135 | 0.4113 | 0.4113 | 0.2604 | 0.7448 | 0.6562 | 0.7448 | 0.7448 | 0.1571 |
| B2 | privasis | synthetic_cf | all_clean | NS_all_cos | 96 | 0.5573 | 0.5573 | 0.5573 | 0.0048 | 0.0048 | 0.0000 | 0.5573 | 0.1198 | 0.5573 | 0.5573 | 0.3289 |
| B2 | privasis | synthetic_cf | all_clean | NS_all_f3_W | 96 | 0.6901 | 0.6901 | 0.6901 | 0.2838 | 0.2838 | 0.3021 | 0.7135 | 0.5573 | 0.7135 | 0.7135 | 0.2177 |
| B2 | privasis | synthetic_cf | all_clean | NS_all_f3_A | 96 | 0.6771 | 0.6771 | 0.6771 | 0.3149 | 0.3149 | 0.1875 | 0.6875 | 0.5729 | 0.6875 | 0.6875 | 0.2259 |
| B2 | privasis | synthetic_cf | all_clean | NS_pair_cos | 96 | 0.5859 | 0.5859 | 0.5859 | 0.0080 | 0.0080 | 0.0104 | 0.5885 | 0.1458 | 0.5885 | 0.5885 | 0.3272 |
| B2 | privasis | synthetic_cf | all_clean | NS_pair_f3_W | 96 | 0.6667 | 0.6667 | 0.6667 | 0.3300 | 0.3300 | 0.1042 | 0.6823 | 0.6042 | 0.6823 | 0.6823 | 0.1443 |
| B2 | privasis | synthetic_cf | all_clean | NS_pair_f3_A | 96 | 0.6042 | 0.6042 | 0.6042 | 0.2579 | 0.2579 | 0.0521 | 0.5885 | 0.4948 | 0.5885 | 0.5885 | 0.2578 |
| B2 | privasis | natural | all_units_paraphrase | N1_logreg | 293 | — | — | — | — | — | — | 0.8135 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | R1_cos_raw | 293 | — | — | — | — | — | — | 0.6199 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | R0_cos_hist | 293 | — | — | — | — | — | — | 0.7532 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | F3_256_sep_W | 293 | — | — | — | — | — | — | 0.5681 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | F3_256_sep_A | 293 | — | — | — | — | — | — | 0.5809 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | F3_full_W | 293 | — | — | — | — | — | — | 0.7014 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | F3_full_A | 293 | — | — | — | — | — | — | 0.7248 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | NS_all_cos | 293 | — | — | — | — | — | — | 0.6262 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | NS_all_f3_W | 293 | — | — | — | — | — | — | 0.7191 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | NS_all_f3_A | 293 | — | — | — | — | — | — | 0.7326 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | NS_pair_cos | 293 | — | — | — | — | — | — | 0.5887 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | NS_pair_f3_W | 293 | — | — | — | — | — | — | 0.7787 | — | — | — | — |
| B2 | privasis | natural | all_units_paraphrase | NS_pair_f3_A | 293 | — | — | — | — | — | — | 0.7794 | — | — | — | — |

### T9c. Counterfactual Geometry Direction Transfer (E3.4)
| BB | Dataset | Disp Type | Regime | Fold | Method | Center | Oracle | Status | N_tr | N_te | Align Cos | Flip AUROC | E@k1 | E@k4 | E@k16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | natural_action_flip | REG | ALL | global_train_dir | uncentered | False | COMPLETED | 1134 | 414 | 0.2592 | 0.9055 | 0.912 | 0.933 | 0.947 |
| B1 | quasileak | natural_action_flip | REG | ALL | random_orthonormal_ctrl | uncentered | False | COMPLETED | 1134 | 414 | -0.0005 | 0.4764 | 0.000 | 0.000 | 0.003 |
| B1 | quasileak | natural_action_flip | REG | ALL | label_permuted_ctrl | uncentered | False | COMPLETED | 1134 | 414 | 0.0753 | 0.8175 | 0.912 | 0.933 | 0.947 |
| B1 | quasileak | natural_action_flip | REG | ALL | global_train_dir | centered | False | COMPLETED | 1134 | 414 | 0.2592 | 0.9055 | 0.904 | 0.933 | 0.947 |
| B1 | quasileak | natural_action_flip | REG | ALL | random_orthonormal_ctrl | centered | False | COMPLETED | 1134 | 414 | -0.0005 | 0.4764 | 0.000 | 0.000 | 0.003 |
| B1 | quasileak | natural_action_flip | REG | ALL | label_permuted_ctrl | centered | False | COMPLETED | 1134 | 414 | 0.0753 | 0.8175 | 0.912 | 0.933 | 0.947 |
| B1 | quasileak | natural_action_flip | REG | age | train_family_specific | uncentered | False | COMPLETED | 139 | 39 | 0.1659 | 0.8026 | 0.743 | 0.785 | 0.816 |
| B1 | quasileak | natural_action_flip | REG | education | train_family_specific | uncentered | False | COMPLETED | 157 | 53 | 0.3878 | 0.9770 | 0.239 | 0.281 | 0.404 |
| B1 | quasileak | natural_action_flip | REG | gender | train_family_specific | uncentered | False | COMPLETED | 140 | 57 | 0.1983 | 0.9193 | 0.163 | 0.229 | 0.324 |
| B1 | quasileak | natural_action_flip | REG | health | train_family_specific | uncentered | False | COMPLETED | 166 | 56 | 0.3949 | 0.9898 | 0.275 | 0.320 | 0.418 |
| B1 | quasileak | natural_action_flip | REG | income | train_family_specific | uncentered | False | COMPLETED | 109 | 56 | 0.3297 | 0.9714 | 0.182 | 0.248 | 0.337 |
| B1 | quasileak | natural_action_flip | REG | nationality | train_family_specific | uncentered | False | COMPLETED | 150 | 46 | 0.2244 | 0.9594 | 0.985 | 0.988 | 0.989 |
| B1 | quasileak | natural_action_flip | REG | occupation | train_family_specific | uncentered | False | COMPLETED | 149 | 64 | 0.3661 | 0.9771 | 0.203 | 0.262 | 0.351 |
| B1 | quasileak | natural_action_flip | REG | relationship | train_family_specific | uncentered | False | COMPLETED | 124 | 43 | 0.2493 | 0.9699 | 0.140 | 0.200 | 0.300 |
| B1 | quasileak | natural_action_flip | U-DOC | fold0_age+education | global_train_dir | uncentered | False | COMPLETED | 536 | 92 | 0.2203 | 0.8586 | 0.262 | 0.586 | 0.661 |
| B1 | quasileak | natural_action_flip | U-DOC | fold0_age+education | random_orthonormal_ctrl | uncentered | False | COMPLETED | 536 | 92 | 0.0002 | 0.5050 | 0.000 | 0.001 | 0.005 |
| B1 | quasileak | natural_action_flip | U-DOC | fold0_age+education | label_permuted_ctrl | uncentered | False | COMPLETED | 536 | 92 | -0.1252 | 0.1884 | 0.262 | 0.586 | 0.661 |
| B1 | quasileak | natural_action_flip | U-DOC | fold0_age+education | ORACLE_FAMILY_REF | uncentered | True | COMPLETED | 296 | 92 | 0.2454 | 0.8709 | 0.467 | 0.590 | 0.670 |
| B1 | quasileak | natural_action_flip | U-DOC | fold1_gender+health | global_train_dir | uncentered | False | COMPLETED | 536 | 113 | 0.2305 | 0.8792 | 0.008 | 0.248 | 0.384 |
| B1 | quasileak | natural_action_flip | U-DOC | fold1_gender+health | random_orthonormal_ctrl | uncentered | False | COMPLETED | 536 | 113 | -0.0014 | 0.4603 | 0.000 | 0.001 | 0.007 |
| B1 | quasileak | natural_action_flip | U-DOC | fold1_gender+health | label_permuted_ctrl | uncentered | False | COMPLETED | 536 | 113 | -0.0378 | 0.2817 | 0.008 | 0.248 | 0.384 |
| B1 | quasileak | natural_action_flip | U-DOC | fold1_gender+health | ORACLE_FAMILY_REF | uncentered | True | COMPLETED | 306 | 113 | 0.2770 | 0.8958 | 0.235 | 0.289 | 0.407 |
| B1 | quasileak | natural_action_flip | U-DOC | fold2_income+nationality | global_train_dir | uncentered | False | COMPLETED | 602 | 102 | 0.2422 | 0.9426 | 0.977 | 0.982 | 0.985 |
| B1 | quasileak | natural_action_flip | U-DOC | fold2_income+nationality | random_orthonormal_ctrl | uncentered | False | COMPLETED | 602 | 102 | 0.0017 | 0.5360 | 0.000 | 0.003 | 0.014 |
| B1 | quasileak | natural_action_flip | U-DOC | fold2_income+nationality | label_permuted_ctrl | uncentered | False | COMPLETED | 602 | 102 | -0.0630 | 0.1163 | 0.977 | 0.982 | 0.985 |
| B1 | quasileak | natural_action_flip | U-DOC | fold2_income+nationality | ORACLE_FAMILY_REF | uncentered | True | COMPLETED | 259 | 102 | 0.2601 | 0.9573 | 0.958 | 0.978 | 0.981 |
| B1 | quasileak | natural_action_flip | U-DOC | fold3_occupation+relationship | global_train_dir | uncentered | False | COMPLETED | 587 | 107 | 0.2670 | 0.9503 | 0.006 | 0.194 | 0.348 |
| B1 | quasileak | natural_action_flip | U-DOC | fold3_occupation+relationship | random_orthonormal_ctrl | uncentered | False | COMPLETED | 587 | 107 | -0.0031 | 0.3817 | 0.000 | 0.002 | 0.006 |
| B1 | quasileak | natural_action_flip | U-DOC | fold3_occupation+relationship | label_permuted_ctrl | uncentered | False | COMPLETED | 587 | 107 | 0.0977 | 0.8904 | 0.006 | 0.194 | 0.348 |
| B1 | quasileak | natural_action_flip | U-DOC | fold3_occupation+relationship | ORACLE_FAMILY_REF | uncentered | True | COMPLETED | 273 | 107 | 0.3091 | 0.9758 | 0.172 | 0.240 | 0.360 |
| B1 | privasis | natural_action_flip | REG | ALL | ALL | NA | False | UNSUPPORTED_LABEL | 0 | 0 | — | — | — | — | — |
| B1 | privasis | paraphrase_base_to_smoothed | REG_fold0 | ALL | global_train_dir | uncentered | False | COMPLETED | 1182 | 228 | 0.0945 | — | 0.918 | 0.924 | 0.935 |
| B1 | privasis | paraphrase_base_to_smoothed | REG_fold0 | ALL | random_orthonormal_ctrl | uncentered | False | COMPLETED | 1182 | 228 | 0.0045 | — | 0.000 | 0.001 | 0.003 |
| B1 | privasis | paraphrase_base_to_smoothed | REG_fold0 | ALL | global_train_dir | centered | False | COMPLETED | 1182 | 228 | 0.0945 | — | 0.920 | 0.925 | 0.935 |
| B1 | privasis | paraphrase_base_to_smoothed | REG_fold0 | ALL | random_orthonormal_ctrl | centered | False | COMPLETED | 1182 | 228 | 0.0045 | — | 0.000 | 0.001 | 0.003 |
| B2 | quasileak | natural_action_flip | REG | ALL | global_train_dir | uncentered | False | COMPLETED | 1134 | 414 | 0.1372 | 0.8205 | 0.102 | 0.273 | 0.498 |
| B2 | quasileak | natural_action_flip | REG | ALL | random_orthonormal_ctrl | uncentered | False | COMPLETED | 1134 | 414 | -0.0006 | 0.4670 | 0.000 | 0.001 | 0.004 |
| B2 | quasileak | natural_action_flip | REG | ALL | label_permuted_ctrl | uncentered | False | COMPLETED | 1134 | 414 | 0.0048 | 0.5341 | 0.102 | 0.273 | 0.498 |
| B2 | quasileak | natural_action_flip | REG | ALL | global_train_dir | centered | False | COMPLETED | 1134 | 414 | 0.1372 | 0.8205 | 0.120 | 0.292 | 0.513 |
| B2 | quasileak | natural_action_flip | REG | ALL | random_orthonormal_ctrl | centered | False | COMPLETED | 1134 | 414 | -0.0006 | 0.4670 | 0.000 | 0.001 | 0.004 |
| B2 | quasileak | natural_action_flip | REG | ALL | label_permuted_ctrl | centered | False | COMPLETED | 1134 | 414 | 0.0048 | 0.5341 | 0.102 | 0.272 | 0.498 |
| B2 | quasileak | natural_action_flip | REG | age | train_family_specific | uncentered | False | COMPLETED | 139 | 39 | 0.3695 | 1.0000 | 0.209 | 0.315 | 0.495 |
| B2 | quasileak | natural_action_flip | REG | education | train_family_specific | uncentered | False | COMPLETED | 157 | 53 | 0.3187 | 0.9842 | 0.176 | 0.268 | 0.457 |
| B2 | quasileak | natural_action_flip | REG | gender | train_family_specific | uncentered | False | COMPLETED | 140 | 57 | 0.1965 | 0.9325 | 0.099 | 0.278 | 0.432 |
| B2 | quasileak | natural_action_flip | REG | health | train_family_specific | uncentered | False | COMPLETED | 166 | 56 | 0.2939 | 0.9949 | 0.150 | 0.269 | 0.443 |
| B2 | quasileak | natural_action_flip | REG | income | train_family_specific | uncentered | False | COMPLETED | 109 | 56 | 0.2339 | 0.9701 | 0.091 | 0.164 | 0.334 |
| B2 | quasileak | natural_action_flip | REG | nationality | train_family_specific | uncentered | False | COMPLETED | 150 | 46 | 0.1590 | 0.9331 | 0.080 | 0.226 | 0.396 |
| B2 | quasileak | natural_action_flip | REG | occupation | train_family_specific | uncentered | False | COMPLETED | 149 | 64 | 0.2079 | 0.9771 | 0.088 | 0.213 | 0.428 |
| B2 | quasileak | natural_action_flip | REG | relationship | train_family_specific | uncentered | False | COMPLETED | 124 | 43 | 0.2923 | 0.9977 | 0.156 | 0.253 | 0.440 |
| B2 | quasileak | natural_action_flip | U-DOC | fold0_age+education | global_train_dir | uncentered | False | COMPLETED | 536 | 92 | 0.1179 | 0.7926 | 0.069 | 0.209 | 0.431 |
| B2 | quasileak | natural_action_flip | U-DOC | fold0_age+education | random_orthonormal_ctrl | uncentered | False | COMPLETED | 536 | 92 | 0.0030 | 0.6265 | 0.000 | 0.001 | 0.004 |
| B2 | quasileak | natural_action_flip | U-DOC | fold0_age+education | label_permuted_ctrl | uncentered | False | COMPLETED | 536 | 92 | -0.0795 | 0.1405 | 0.069 | 0.209 | 0.431 |
| B2 | quasileak | natural_action_flip | U-DOC | fold0_age+education | ORACLE_FAMILY_REF | uncentered | True | COMPLETED | 296 | 92 | 0.2979 | 0.9843 | 0.171 | 0.314 | 0.504 |
| B2 | quasileak | natural_action_flip | U-DOC | fold1_gender+health | global_train_dir | uncentered | False | COMPLETED | 536 | 113 | 0.1413 | 0.8256 | 0.077 | 0.245 | 0.441 |
| B2 | quasileak | natural_action_flip | U-DOC | fold1_gender+health | random_orthonormal_ctrl | uncentered | False | COMPLETED | 536 | 113 | 0.0061 | 0.7038 | 0.000 | 0.001 | 0.005 |
| B2 | quasileak | natural_action_flip | U-DOC | fold1_gender+health | label_permuted_ctrl | uncentered | False | COMPLETED | 536 | 113 | 0.0573 | 0.7375 | 0.077 | 0.245 | 0.441 |
| B2 | quasileak | natural_action_flip | U-DOC | fold1_gender+health | ORACLE_FAMILY_REF | uncentered | True | COMPLETED | 306 | 113 | 0.1792 | 0.8554 | 0.128 | 0.271 | 0.471 |
| B2 | quasileak | natural_action_flip | U-DOC | fold2_income+nationality | global_train_dir | uncentered | False | COMPLETED | 602 | 102 | 0.0517 | 0.6688 | 0.047 | 0.174 | 0.411 |
| B2 | quasileak | natural_action_flip | U-DOC | fold2_income+nationality | random_orthonormal_ctrl | uncentered | False | COMPLETED | 602 | 102 | -0.0032 | 0.3700 | 0.000 | 0.001 | 0.004 |
| B2 | quasileak | natural_action_flip | U-DOC | fold2_income+nationality | label_permuted_ctrl | uncentered | False | COMPLETED | 602 | 102 | -0.0002 | 0.4859 | 0.047 | 0.174 | 0.411 |
| B2 | quasileak | natural_action_flip | U-DOC | fold2_income+nationality | ORACLE_FAMILY_REF | uncentered | True | COMPLETED | 259 | 102 | 0.1590 | 0.8914 | 0.087 | 0.229 | 0.398 |
| B2 | quasileak | natural_action_flip | U-DOC | fold3_occupation+relationship | global_train_dir | uncentered | False | COMPLETED | 587 | 107 | 0.0824 | 0.7461 | 0.046 | 0.212 | 0.440 |
| B2 | quasileak | natural_action_flip | U-DOC | fold3_occupation+relationship | random_orthonormal_ctrl | uncentered | False | COMPLETED | 587 | 107 | -0.0046 | 0.3473 | 0.000 | 0.001 | 0.004 |
| B2 | quasileak | natural_action_flip | U-DOC | fold3_occupation+relationship | label_permuted_ctrl | uncentered | False | COMPLETED | 587 | 107 | 0.0439 | 0.6684 | 0.046 | 0.212 | 0.440 |
| B2 | quasileak | natural_action_flip | U-DOC | fold3_occupation+relationship | ORACLE_FAMILY_REF | uncentered | True | COMPLETED | 273 | 107 | 0.1527 | 0.8669 | 0.102 | 0.237 | 0.465 |
| B2 | privasis | natural_action_flip | REG | ALL | ALL | NA | False | UNSUPPORTED_LABEL | 0 | 0 | — | — | — | — | — |
| B2 | privasis | paraphrase_base_to_smoothed | REG_fold0 | ALL | global_train_dir | uncentered | False | COMPLETED | 1182 | 228 | 0.2401 | — | 0.066 | 0.126 | 0.204 |
| B2 | privasis | paraphrase_base_to_smoothed | REG_fold0 | ALL | random_orthonormal_ctrl | uncentered | False | COMPLETED | 1182 | 228 | 0.0036 | — | 0.000 | 0.001 | 0.004 |
| B2 | privasis | paraphrase_base_to_smoothed | REG_fold0 | ALL | global_train_dir | centered | False | COMPLETED | 1182 | 228 | 0.2401 | — | 0.029 | 0.082 | 0.164 |
| B2 | privasis | paraphrase_base_to_smoothed | REG_fold0 | ALL | random_orthonormal_ctrl | centered | False | COMPLETED | 1182 | 228 | 0.0036 | — | 0.000 | 0.001 | 0.004 |

![Figure 4](week21_data/figures/fig4_layerwise_displacement.png)
*Figure 4: Layerwise FP32 relative L2 state displacement (`N1` target, `N1` unaffected, `N2` causal control) and native `N1` linear readout signed logit shift across all six probe layers on `CF1_HH_to_HK_B_H2K`.*

![Figure 5](week21_data/figures/fig5_cf_score_drift.png)
*Figure 5: Paired synthetic counterfactual probability drift distributions (median and interquartile boxplots, fliers omitted) for CF1 target aligned Δp, CF1 unaffected |Δp|, CF3 paraphrase |Δp|, and CF4 irrelevant-rule |Δp|.*

## T10. Paired Cluster Bootstrap Differences (n_boot=2000, seed=21)
| Group | Contrast (A - B) | BB | Dataset | Metric | n | Clusters | Point A | Point B | Delta [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1.1 | R1_vs_R3_256 | B1 | quasileak | app_auroc | 1772 | 100 | 0.5004 | 0.5057 | -0.0052 [-0.0236, 0.0123] |
| E1.1 | R1_vs_R3_256 | B1 | quasileak | auroc | 1772 | 100 | 0.6832 | 0.6820 | 0.0012 [-0.0005, 0.0028] |
| E1.1 | R1_vs_R3_256 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6280 | 0.6270 | 0.0010 [-0.0075, 0.0092] |
| E1.1 | R2_vs_R3_256 | B1 | quasileak | app_auroc | 1772 | 100 | 0.5049 | 0.5057 | -0.0008 [-0.0017, 0.0001] |
| E1.1 | R2_vs_R3_256 | B1 | quasileak | auroc | 1772 | 100 | 0.6820 | 0.6820 | 0.0000 [-0.0000, 0.0001] |
| E1.1 | R2_vs_R3_256 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.6270 | 0.0000 [0.0000, 0.0000] |
| E1.1 | R3_256_vs_R4_256 | B1 | quasileak | app_auroc | 1772 | 100 | 0.5057 | 0.5003 | 0.0054 [-0.0121, 0.0235] |
| E1.1 | R3_256_vs_R4_256 | B1 | quasileak | auroc | 1772 | 100 | 0.6820 | 0.6830 | -0.0010 [-0.0026, 0.0008] |
| E1.1 | R3_256_vs_R4_256 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.6270 | 0.0000 [0.0000, 0.0000] |
| E1.1 | R0_vs_R1 | B1 | quasileak | app_auroc | 1772 | 100 | 0.5644 | 0.5004 | 0.0640 [0.0423, 0.0852] |
| E1.1 | R0_vs_R1 | B1 | quasileak | auroc | 1772 | 100 | 0.6870 | 0.6832 | 0.0038 [-0.0009, 0.0084] |
| E1.1 | R0_vs_R1 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6332 | 0.6280 | 0.0052 [-0.0091, 0.0203] |
| E1.1 | R1_vs_R6_invariance | B1 | quasileak | app_auroc | 1772 | 100 | 0.5004 | 0.5004 | -0.0000 [-0.0000, 0.0000] |
| E1.1 | R1_vs_R6_invariance | B1 | quasileak | auroc | 1772 | 100 | 0.6832 | 0.6832 | 0.0000 [-0.0000, 0.0000] |
| E1.1 | R1_vs_R6_invariance | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6280 | 0.6280 | 0.0000 [0.0000, 0.0000] |
| E1.1 | R3_256_vs_R5_hist_256 | B1 | quasileak | app_auroc | 1772 | 100 | 0.5057 | 0.5279 | -0.0223 [-0.0519, 0.0053] |
| E1.1 | R3_256_vs_R5_hist_256 | B1 | quasileak | auroc | 1772 | 100 | 0.6820 | 0.6815 | 0.0005 [-0.0039, 0.0048] |
| E1.1 | R3_256_vs_R5_hist_256 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.6226 | 0.0044 [-0.0061, 0.0143] |
| E1.2 | P1_vs_P2 | B1 | quasileak | app_auroc | 1772 | 100 | 0.5005 | 0.5073 | -0.0068 [-0.0150, 0.0015] |
| E1.2 | P1_vs_P2 | B1 | quasileak | auroc | 1772 | 100 | 0.6830 | 0.6828 | 0.0003 [-0.0025, 0.0033] |
| E1.2 | P1_vs_P2 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.6257 | 0.0013 [-0.0038, 0.0070] |
| E1.2 | P1_vs_P4 | B1 | quasileak | app_auroc | 1772 | 100 | 0.5005 | 0.5077 | -0.0072 [-0.0183, 0.0039] |
| E1.2 | P1_vs_P4 | B1 | quasileak | auroc | 1772 | 100 | 0.6830 | 0.6823 | 0.0007 [-0.0007, 0.0020] |
| E1.2 | P1_vs_P4 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.6275 | -0.0004 [-0.0051, 0.0042] |
| E1.2 | P6_vs_P1 | B1 | quasileak | app_auroc | 1772 | 100 | 0.5102 | 0.5005 | 0.0097 [0.0015, 0.0178] |
| E1.2 | P6_vs_P1 | B1 | quasileak | auroc | 1772 | 100 | 0.6823 | 0.6830 | -0.0008 [-0.0030, 0.0015] |
| E1.2 | P6_vs_P1 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6268 | 0.6270 | -0.0003 [-0.0045, 0.0037] |
| E1.3 | L1_r64_W_vs_L0 | B1 | quasileak | app_auroc | 1772 | 100 | 0.9697 | 0.5004 | 0.4693 [0.4614, 0.4765] |
| E1.3 | L1_r64_W_vs_L0 | B1 | quasileak | auroc | 1772 | 100 | 0.9564 | 0.6832 | 0.2732 [0.2494, 0.2965] |
| E1.3 | L1_r64_W_vs_L0 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.9237 | 0.6280 | 0.2957 [0.2739, 0.3179] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B1 | quasileak | app_auroc | 1772 | 100 | 0.9731 | 0.9697 | 0.0034 [-0.0004, 0.0076] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B1 | quasileak | auroc | 1772 | 100 | 0.9578 | 0.9564 | 0.0013 [-0.0051, 0.0082] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B1 | quasileak | macro_f1 | 1772 | 100 | 0.9208 | 0.9237 | -0.0029 [-0.0118, 0.0072] |
| E1.3 | L3_full_W_vs_L0 | B1 | quasileak | app_auroc | 1772 | 100 | 0.9753 | 0.5004 | 0.4748 [0.4697, 0.4796] |
| E1.3 | L3_full_W_vs_L0 | B1 | quasileak | auroc | 1772 | 100 | 0.9684 | 0.6832 | 0.2852 [0.2624, 0.3088] |
| E1.3 | L3_full_W_vs_L0 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.9268 | 0.6280 | 0.2987 [0.2792, 0.3200] |
| E1.3 | L3_full_A_vs_L3_256_A | B1 | quasileak | app_auroc | 1772 | 100 | 0.9794 | 0.9805 | -0.0012 [-0.0045, 0.0026] |
| E1.3 | L3_full_A_vs_L3_256_A | B1 | quasileak | auroc | 1772 | 100 | 0.9797 | 0.9668 | 0.0129 [0.0053, 0.0205] |
| E1.3 | L3_full_A_vs_L3_256_A | B1 | quasileak | macro_f1 | 1772 | 100 | 0.9356 | 0.9282 | 0.0074 [-0.0056, 0.0207] |
| E1.4 | N1_vs_N0_logreg | B1 | quasileak | auroc | 1772 | 100 | 0.8101 | 0.5725 | 0.2376 [0.2019, 0.2724] |
| E1.4 | N1_vs_N0_logreg | B1 | quasileak | macro_f1 | 1772 | 100 | 0.7329 | 0.5461 | 0.1869 [0.1527, 0.2211] |
| E1.4 | N1_vs_N2_logreg | B1 | quasileak | auroc | 1772 | 100 | 0.8101 | 0.5720 | 0.2381 [0.2020, 0.2730] |
| E1.4 | N1_vs_N2_logreg | B1 | quasileak | macro_f1 | 1772 | 100 | 0.7329 | 0.5441 | 0.1888 [0.1562, 0.2223] |
| E1.4 | NS_all_cos_vs_N0_cos | B1 | quasileak | auroc | 1772 | 100 | 0.6827 | 0.6832 | -0.0005 [-0.0012, 0.0002] |
| E1.4 | NS_all_cos_vs_N0_cos | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6283 | 0.6280 | 0.0003 [-0.0016, 0.0021] |
| E1.4 | NS_pair_cos_vs_N0_cos | B1 | quasileak | auroc | 1772 | 100 | 0.6980 | 0.6832 | 0.0148 [0.0090, 0.0206] |
| E1.4 | NS_pair_cos_vs_N0_cos | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6114 | 0.6280 | -0.0166 [-0.0345, 0.0016] |
| E1.4 | NS_pair_f3_A_vs_N0_f3_A | B1 | quasileak | auroc | 1772 | 100 | 0.9790 | 0.9797 | -0.0007 [-0.0058, 0.0041] |
| E1.4 | NS_pair_f3_A_vs_N0_f3_A | B1 | quasileak | macro_f1 | 1772 | 100 | 0.9446 | 0.9356 | 0.0090 [0.0003, 0.0184] |
| E2 | UDOC_A1_vs_A3_256_A | B1 | quasileak | app_auroc | 1772 | 100 | 0.5001 | 0.5312 | -0.0311 [-0.0414, -0.0207] |
| E2 | UDOC_A1_vs_A3_256_A | B1 | quasileak | auroc | 1772 | 100 | 0.6798 | 0.5211 | 0.1587 [0.1334, 0.1827] |
| E2 | UDOC_A1_vs_A3_256_A | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.4934 | 0.1337 [0.1080, 0.1592] |
| E2 | UDOC_A1_vs_A4_full_A | B1 | quasileak | app_auroc | 1772 | 100 | 0.5001 | 0.5157 | -0.0156 [-0.0263, -0.0051] |
| E2 | UDOC_A1_vs_A4_full_A | B1 | quasileak | auroc | 1772 | 100 | 0.6798 | 0.4885 | 0.1913 [0.1642, 0.2176] |
| E2 | UDOC_A1_vs_A4_full_A | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.4722 | 0.1548 [0.1285, 0.1806] |
| E2 | UDOC_A4_full_vs_A3_256_A | B1 | quasileak | app_auroc | 1772 | 100 | 0.5157 | 0.5312 | -0.0155 [-0.0288, -0.0026] |
| E2 | UDOC_A4_full_vs_A3_256_A | B1 | quasileak | auroc | 1772 | 100 | 0.4885 | 0.5211 | -0.0327 [-0.0538, -0.0098] |
| E2 | UDOC_A4_full_vs_A3_256_A | B1 | quasileak | macro_f1 | 1772 | 100 | 0.4722 | 0.4934 | -0.0211 [-0.0417, 0.0002] |
| E2 | UDOC_A5_N1_vs_A3_256_A | B1 | quasileak | auroc | 1772 | 100 | 0.7499 | 0.5211 | 0.2287 [0.1945, 0.2650] |
| E2 | UDOC_A5_N1_vs_A3_256_A | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6757 | 0.4934 | 0.1823 [0.1513, 0.2137] |
| E2 | UDOC_A5_N1_vs_A1_cos | B1 | quasileak | auroc | 1772 | 100 | 0.7499 | 0.6798 | 0.0701 [0.0397, 0.1009] |
| E2 | UDOC_A5_N1_vs_A1_cos | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6757 | 0.6270 | 0.0487 [0.0208, 0.0769] |
| E2 | UDOC_A1_cos_vs_A7_lex | B1 | quasileak | app_auroc | 1772 | 100 | 0.5001 | 0.5000 | 0.0001 [-0.0003, 0.0006] |
| E2 | UDOC_A1_cos_vs_A7_lex | B1 | quasileak | auroc | 1772 | 100 | 0.6798 | 0.6803 | -0.0005 [-0.0035, 0.0024] |
| E2 | UDOC_A1_cos_vs_A7_lex | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.6270 | 0.0000 [0.0000, 0.0000] |
| E2 | UDOC_vs_SIZE_A1_cos | B1 | quasileak | app_auroc | 1772 | 100 | 0.5001 | 0.5004 | -0.0003 [-0.0005, -0.0001] |
| E2 | UDOC_vs_SIZE_A1_cos | B1 | quasileak | auroc | 1772 | 100 | 0.6798 | 0.6830 | -0.0032 [-0.0039, -0.0027] |
| E2 | UDOC_vs_SIZE_A1_cos | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.6263 | 0.0008 [-0.0066, 0.0085] |
| E2 | UDOC_vs_SIZE_A3_256_A | B1 | quasileak | app_auroc | 1772 | 100 | 0.5312 | 0.9789 | -0.4477 [-0.4589, -0.4362] |
| E2 | UDOC_vs_SIZE_A3_256_A | B1 | quasileak | auroc | 1772 | 100 | 0.5211 | 0.9655 | -0.4444 [-0.4731, -0.4154] |
| E2 | UDOC_vs_SIZE_A3_256_A | B1 | quasileak | macro_f1 | 1772 | 100 | 0.4934 | 0.9189 | -0.4255 [-0.4523, -0.3982] |
| E2 | UDOC_vs_SIZE_A4_full_A | B1 | quasileak | app_auroc | 1772 | 100 | 0.5157 | 0.9753 | -0.4596 [-0.4717, -0.4476] |
| E2 | UDOC_vs_SIZE_A4_full_A | B1 | quasileak | auroc | 1772 | 100 | 0.4885 | 0.9719 | -0.4834 [-0.5118, -0.4540] |
| E2 | UDOC_vs_SIZE_A4_full_A | B1 | quasileak | macro_f1 | 1772 | 100 | 0.4722 | 0.9383 | -0.4660 [-0.4928, -0.4399] |
| E2 | UDOC_vs_SIZE_A5_N1 | B1 | quasileak | auroc | 1772 | 100 | 0.7499 | 0.8117 | -0.0618 [-0.0764, -0.0469] |
| E2 | UDOC_vs_SIZE_A5_N1 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6757 | 0.7273 | -0.0516 [-0.0711, -0.0320] |
| E2 | UDOC_vs_REG_A3_256_A | B1 | quasileak | app_auroc | 1772 | 100 | 0.5312 | 0.9787 | -0.4474 [-0.4587, -0.4355] |
| E2 | UDOC_vs_REG_A3_256_A | B1 | quasileak | auroc | 1772 | 100 | 0.5211 | 0.9652 | -0.4441 [-0.4732, -0.4159] |
| E2 | UDOC_vs_REG_A3_256_A | B1 | quasileak | macro_f1 | 1772 | 100 | 0.4934 | 0.9272 | -0.4338 [-0.4593, -0.4098] |
| E2 | UDOC_vs_REG_A4_full_A | B1 | quasileak | app_auroc | 1772 | 100 | 0.5157 | 0.9794 | -0.4636 [-0.4757, -0.4515] |
| E2 | UDOC_vs_REG_A4_full_A | B1 | quasileak | auroc | 1772 | 100 | 0.4885 | 0.9797 | -0.4912 [-0.5204, -0.4607] |
| E2 | UDOC_vs_REG_A4_full_A | B1 | quasileak | macro_f1 | 1772 | 100 | 0.4722 | 0.9356 | -0.4634 [-0.4895, -0.4374] |
| E2 | UDOC_vs_REG_A5_N1 | B1 | quasileak | auroc | 1772 | 100 | 0.7499 | 0.8101 | -0.0602 [-0.0747, -0.0455] |
| E2 | UDOC_vs_REG_A5_N1 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.6757 | 0.7329 | -0.0572 [-0.0742, -0.0396] |
| E5 | UDOC_resid_g025_vs_g0 | B1 | quasileak | auroc | 1772 | 100 | 0.5552 | 0.6800 | -0.1248 [-0.1387, -0.1123] |
| E5 | UDOC_resid_g025_vs_g0 | B1 | quasileak | macro_f1 | 1772 | 100 | 0.5251 | 0.6270 | -0.1020 [-0.1205, -0.0836] |
| E5 | UDOC_fuse_val_vs_A1_cos | B1 | quasileak | auroc | 1772 | 100 | 0.4922 | 0.6798 | -0.1876 [-0.2135, -0.1605] |
| E5 | UDOC_fuse_val_vs_A1_cos | B1 | quasileak | macro_f1 | 1772 | 100 | 0.4797 | 0.6270 | -0.1474 [-0.1734, -0.1217] |
| E5 | UDOC_fuse_val_vs_A4_full_A | B1 | quasileak | auroc | 1772 | 100 | 0.4922 | 0.4885 | 0.0038 [-0.0001, 0.0076] |
| E5 | UDOC_fuse_val_vs_A4_full_A | B1 | quasileak | macro_f1 | 1772 | 100 | 0.4797 | 0.4722 | 0.0074 [0.0017, 0.0125] |
| E1.1 | R1_vs_R3_256 | B1 | privasis | app_auroc | 1410 | 293 | 0.5299 | 0.4837 | 0.0462 [-0.0003, 0.0952] |
| E1.1 | R1_vs_R3_256 | B1 | privasis | auroc | 1410 | 293 | 0.7853 | 0.7407 | 0.0446 [0.0260, 0.0650] |
| E1.1 | R1_vs_R3_256 | B1 | privasis | macro_f1 | 1410 | 293 | 0.7164 | 0.6881 | 0.0283 [0.0072, 0.0521] |
| E1.1 | R2_vs_R3_256 | B1 | privasis | app_auroc | 1410 | 293 | 0.4837 | 0.4837 | 0.0000 [-0.0010, 0.0012] |
| E1.1 | R2_vs_R3_256 | B1 | privasis | auroc | 1410 | 293 | 0.7401 | 0.7407 | -0.0006 [-0.0019, 0.0006] |
| E1.1 | R2_vs_R3_256 | B1 | privasis | macro_f1 | 1410 | 293 | 0.6865 | 0.6881 | -0.0016 [-0.0057, 0.0013] |
| E1.1 | R3_256_vs_R4_256 | B1 | privasis | app_auroc | 1410 | 293 | 0.4837 | 0.5358 | -0.0521 [-0.0933, -0.0039] |
| E1.1 | R3_256_vs_R4_256 | B1 | privasis | auroc | 1410 | 293 | 0.7407 | 0.7867 | -0.0460 [-0.0663, -0.0269] |
| E1.1 | R3_256_vs_R4_256 | B1 | privasis | macro_f1 | 1410 | 293 | 0.6881 | 0.7244 | -0.0363 [-0.0583, -0.0175] |
| E1.1 | R0_vs_R1 | B1 | privasis | app_auroc | 1410 | 293 | 0.8101 | 0.5299 | 0.2802 [0.2333, 0.3242] |
| E1.1 | R0_vs_R1 | B1 | privasis | auroc | 1410 | 293 | 0.9475 | 0.7853 | 0.1622 [0.1380, 0.1878] |
| E1.1 | R0_vs_R1 | B1 | privasis | macro_f1 | 1410 | 293 | 0.8727 | 0.7164 | 0.1563 [0.1260, 0.1886] |
| E1.1 | R1_vs_R6_invariance | B1 | privasis | app_auroc | 1410 | 293 | 0.5299 | 0.5299 | -0.0000 [-0.0000, 0.0000] |
| E1.1 | R1_vs_R6_invariance | B1 | privasis | auroc | 1410 | 293 | 0.7853 | 0.7853 | 0.0000 [0.0000, 0.0000] |
| E1.1 | R1_vs_R6_invariance | B1 | privasis | macro_f1 | 1410 | 293 | 0.7164 | 0.7164 | 0.0000 [0.0000, 0.0000] |
| E1.1 | R3_256_vs_R5_hist_256 | B1 | privasis | app_auroc | 1410 | 293 | 0.4837 | 0.4789 | 0.0048 [-0.0331, 0.0494] |
| E1.1 | R3_256_vs_R5_hist_256 | B1 | privasis | auroc | 1410 | 293 | 0.7407 | 0.7647 | -0.0240 [-0.0472, 0.0016] |
| E1.1 | R3_256_vs_R5_hist_256 | B1 | privasis | macro_f1 | 1410 | 293 | 0.6881 | 0.6961 | -0.0081 [-0.0262, 0.0100] |
| E1.2 | P1_vs_P2 | B1 | privasis | app_auroc | 1410 | 293 | 0.5360 | 0.6226 | -0.0866 [-0.1157, -0.0574] |
| E1.2 | P1_vs_P2 | B1 | privasis | auroc | 1410 | 293 | 0.7849 | 0.8714 | -0.0865 [-0.1110, -0.0614] |
| E1.2 | P1_vs_P2 | B1 | privasis | macro_f1 | 1410 | 293 | 0.7171 | 0.7844 | -0.0673 [-0.0932, -0.0426] |
| E1.2 | P1_vs_P4 | B1 | privasis | app_auroc | 1410 | 293 | 0.5360 | 0.6897 | -0.1537 [-0.1913, -0.1122] |
| E1.2 | P1_vs_P4 | B1 | privasis | auroc | 1410 | 293 | 0.7849 | 0.9168 | -0.1319 [-0.1593, -0.1071] |
| E1.2 | P1_vs_P4 | B1 | privasis | macro_f1 | 1410 | 293 | 0.7171 | 0.8508 | -0.1337 [-0.1644, -0.1056] |
| E1.2 | P6_vs_P1 | B1 | privasis | app_auroc | 1410 | 293 | 0.7660 | 0.5360 | 0.2299 [0.1842, 0.2726] |
| E1.2 | P6_vs_P1 | B1 | privasis | auroc | 1410 | 293 | 0.9416 | 0.7849 | 0.1567 [0.1331, 0.1820] |
| E1.2 | P6_vs_P1 | B1 | privasis | macro_f1 | 1410 | 293 | 0.8589 | 0.7171 | 0.1418 [0.1121, 0.1732] |
| E1.3 | L1_r64_W_vs_L0 | B1 | privasis | app_auroc | 1410 | 293 | 0.6353 | 0.5299 | 0.1054 [0.0670, 0.1424] |
| E1.3 | L1_r64_W_vs_L0 | B1 | privasis | auroc | 1410 | 293 | 0.8285 | 0.7853 | 0.0432 [0.0228, 0.0632] |
| E1.3 | L1_r64_W_vs_L0 | B1 | privasis | macro_f1 | 1410 | 293 | 0.7354 | 0.7164 | 0.0190 [0.0035, 0.0360] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B1 | privasis | app_auroc | 1410 | 293 | 0.5484 | 0.6353 | -0.0870 [-0.1270, -0.0404] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B1 | privasis | auroc | 1410 | 293 | 0.7931 | 0.8285 | -0.0354 [-0.0507, -0.0207] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B1 | privasis | macro_f1 | 1410 | 293 | 0.7255 | 0.7354 | -0.0099 [-0.0208, 0.0010] |
| E1.3 | L3_full_W_vs_L0 | B1 | privasis | app_auroc | 1410 | 293 | 0.7048 | 0.5299 | 0.1749 [0.1421, 0.2095] |
| E1.3 | L3_full_W_vs_L0 | B1 | privasis | auroc | 1410 | 293 | 0.8391 | 0.7853 | 0.0538 [0.0231, 0.0856] |
| E1.3 | L3_full_W_vs_L0 | B1 | privasis | macro_f1 | 1410 | 293 | 0.7533 | 0.7164 | 0.0369 [0.0009, 0.0753] |
| E1.3 | L3_full_A_vs_L3_256_A | B1 | privasis | app_auroc | 1410 | 293 | 0.7566 | 0.6092 | 0.1473 [0.1215, 0.1734] |
| E1.3 | L3_full_A_vs_L3_256_A | B1 | privasis | auroc | 1410 | 293 | 0.9004 | 0.7741 | 0.1263 [0.0981, 0.1585] |
| E1.3 | L3_full_A_vs_L3_256_A | B1 | privasis | macro_f1 | 1410 | 293 | 0.8140 | 0.6988 | 0.1152 [0.0865, 0.1474] |
| E1.4 | N1_vs_N0_logreg | B1 | privasis | auroc | 1410 | 293 | 0.9932 | 0.4960 | 0.4972 [0.4594, 0.5373] |
| E1.4 | N1_vs_N0_logreg | B1 | privasis | macro_f1 | 1410 | 293 | 0.9647 | 0.4961 | 0.4686 [0.4390, 0.5003] |
| E1.4 | N1_vs_N2_logreg | B1 | privasis | auroc | 1410 | 293 | 0.9932 | 0.4941 | 0.4991 [0.4609, 0.5388] |
| E1.4 | N1_vs_N2_logreg | B1 | privasis | macro_f1 | 1410 | 293 | 0.9647 | 0.4992 | 0.4655 [0.4347, 0.5009] |
| E1.4 | NS_all_cos_vs_N0_cos | B1 | privasis | auroc | 1410 | 293 | 0.7856 | 0.7853 | 0.0003 [-0.0024, 0.0038] |
| E1.4 | NS_all_cos_vs_N0_cos | B1 | privasis | macro_f1 | 1410 | 293 | 0.7243 | 0.7164 | 0.0079 [-0.0023, 0.0203] |
| E1.4 | NS_pair_cos_vs_N0_cos | B1 | privasis | auroc | 1410 | 293 | 0.8181 | 0.7853 | 0.0328 [0.0179, 0.0477] |
| E1.4 | NS_pair_cos_vs_N0_cos | B1 | privasis | macro_f1 | 1410 | 293 | 0.7105 | 0.7164 | -0.0059 [-0.0208, 0.0100] |
| E1.4 | NS_pair_f3_A_vs_N0_f3_A | B1 | privasis | auroc | 1410 | 293 | 0.9672 | 0.9004 | 0.0668 [0.0509, 0.0871] |
| E1.4 | NS_pair_f3_A_vs_N0_f3_A | B1 | privasis | macro_f1 | 1410 | 293 | 0.8918 | 0.8140 | 0.0778 [0.0541, 0.1042] |
| E2 | UDOC_A1_vs_A3_256_A | B1 | privasis | app_auroc | 1410 | 293 | 0.5488 | 0.5675 | -0.0187 [-0.0585, 0.0165] |
| E2 | UDOC_A1_vs_A3_256_A | B1 | privasis | auroc | 1410 | 293 | 0.7857 | 0.7665 | 0.0193 [0.0066, 0.0359] |
| E2 | UDOC_A1_vs_A3_256_A | B1 | privasis | macro_f1 | 1410 | 293 | 0.7155 | 0.7051 | 0.0104 [-0.0072, 0.0285] |
| E2 | UDOC_A1_vs_A4_full_A | B1 | privasis | app_auroc | 1410 | 293 | 0.5488 | 0.6942 | -0.1454 [-0.1826, -0.1112] |
| E2 | UDOC_A1_vs_A4_full_A | B1 | privasis | auroc | 1410 | 293 | 0.7857 | 0.8411 | -0.0553 [-0.0808, -0.0295] |
| E2 | UDOC_A1_vs_A4_full_A | B1 | privasis | macro_f1 | 1410 | 293 | 0.7155 | 0.7362 | -0.0207 [-0.0589, 0.0160] |
| E2 | UDOC_A4_full_vs_A3_256_A | B1 | privasis | app_auroc | 1410 | 293 | 0.6942 | 0.5675 | 0.1267 [0.0940, 0.1588] |
| E2 | UDOC_A4_full_vs_A3_256_A | B1 | privasis | auroc | 1410 | 293 | 0.8411 | 0.7665 | 0.0746 [0.0485, 0.1032] |
| E2 | UDOC_A4_full_vs_A3_256_A | B1 | privasis | macro_f1 | 1410 | 293 | 0.7362 | 0.7051 | 0.0311 [-0.0055, 0.0681] |
| E2 | UDOC_A5_N1_vs_A3_256_A | B1 | privasis | auroc | 1410 | 293 | 0.9861 | 0.7665 | 0.2197 [0.1924, 0.2541] |
| E2 | UDOC_A5_N1_vs_A3_256_A | B1 | privasis | macro_f1 | 1410 | 293 | 0.9455 | 0.7051 | 0.2404 [0.2063, 0.2787] |
| E2 | UDOC_A5_N1_vs_A1_cos | B1 | privasis | auroc | 1410 | 293 | 0.9861 | 0.7857 | 0.2004 [0.1732, 0.2311] |
| E2 | UDOC_A5_N1_vs_A1_cos | B1 | privasis | macro_f1 | 1410 | 293 | 0.9455 | 0.7155 | 0.2300 [0.1924, 0.2696] |
| E2 | UDOC_A1_cos_vs_A7_lex | B1 | privasis | app_auroc | 1410 | 293 | 0.5488 | 0.5000 | 0.0488 [0.0125, 0.0771] |
| E2 | UDOC_A1_cos_vs_A7_lex | B1 | privasis | auroc | 1410 | 293 | 0.7857 | 0.7732 | 0.0125 [0.0054, 0.0222] |
| E2 | UDOC_A1_cos_vs_A7_lex | B1 | privasis | macro_f1 | 1410 | 293 | 0.7155 | 0.6878 | 0.0277 [0.0120, 0.0474] |
| E2 | UDOC_vs_SIZE_A1_cos | B1 | privasis | app_auroc | 1410 | 293 | 0.5488 | 0.5186 | 0.0302 [0.0045, 0.0540] |
| E2 | UDOC_vs_SIZE_A1_cos | B1 | privasis | auroc | 1410 | 293 | 0.7857 | 0.7830 | 0.0027 [-0.0003, 0.0063] |
| E2 | UDOC_vs_SIZE_A1_cos | B1 | privasis | macro_f1 | 1410 | 293 | 0.7155 | 0.7228 | -0.0072 [-0.0193, 0.0034] |
| E2 | UDOC_vs_SIZE_A3_256_A | B1 | privasis | app_auroc | 1410 | 293 | 0.5675 | 0.5737 | -0.0062 [-0.0374, 0.0254] |
| E2 | UDOC_vs_SIZE_A3_256_A | B1 | privasis | auroc | 1410 | 293 | 0.7665 | 0.7842 | -0.0177 [-0.0324, -0.0038] |
| E2 | UDOC_vs_SIZE_A3_256_A | B1 | privasis | macro_f1 | 1410 | 293 | 0.7051 | 0.7107 | -0.0056 [-0.0221, 0.0106] |
| E2 | UDOC_vs_SIZE_A4_full_A | B1 | privasis | app_auroc | 1410 | 293 | 0.6942 | 0.7418 | -0.0477 [-0.0665, -0.0274] |
| E2 | UDOC_vs_SIZE_A4_full_A | B1 | privasis | auroc | 1410 | 293 | 0.8411 | 0.8940 | -0.0529 [-0.0750, -0.0302] |
| E2 | UDOC_vs_SIZE_A4_full_A | B1 | privasis | macro_f1 | 1410 | 293 | 0.7362 | 0.7763 | -0.0401 [-0.0749, -0.0055] |
| E2 | UDOC_vs_SIZE_A5_N1 | B1 | privasis | auroc | 1410 | 293 | 0.9861 | 0.9930 | -0.0069 [-0.0138, -0.0020] |
| E2 | UDOC_vs_SIZE_A5_N1 | B1 | privasis | macro_f1 | 1410 | 293 | 0.9455 | 0.9581 | -0.0126 [-0.0326, 0.0057] |
| E2 | UDOC_vs_REG_A3_256_A | B1 | privasis | app_auroc | 1410 | 293 | 0.5675 | 0.6131 | -0.0456 [-0.0752, -0.0144] |
| E2 | UDOC_vs_REG_A3_256_A | B1 | privasis | auroc | 1410 | 293 | 0.7665 | 0.7777 | -0.0113 [-0.0332, 0.0100] |
| E2 | UDOC_vs_REG_A3_256_A | B1 | privasis | macro_f1 | 1410 | 293 | 0.7051 | 0.7023 | 0.0028 [-0.0223, 0.0279] |
| E2 | UDOC_vs_REG_A4_full_A | B1 | privasis | app_auroc | 1410 | 293 | 0.6942 | 0.7566 | -0.0624 [-0.0798, -0.0469] |
| E2 | UDOC_vs_REG_A4_full_A | B1 | privasis | auroc | 1410 | 293 | 0.8411 | 0.9004 | -0.0593 [-0.0801, -0.0408] |
| E2 | UDOC_vs_REG_A4_full_A | B1 | privasis | macro_f1 | 1410 | 293 | 0.7362 | 0.8140 | -0.0778 [-0.1106, -0.0454] |
| E2 | UDOC_vs_REG_A5_N1 | B1 | privasis | auroc | 1410 | 293 | 0.9861 | 0.9932 | -0.0071 [-0.0138, -0.0021] |
| E2 | UDOC_vs_REG_A5_N1 | B1 | privasis | macro_f1 | 1410 | 293 | 0.9455 | 0.9647 | -0.0192 [-0.0385, -0.0019] |
| E5 | UDOC_resid_g025_vs_g0 | B1 | privasis | auroc | 1410 | 293 | 0.7799 | 0.7857 | -0.0058 [-0.0166, 0.0037] |
| E5 | UDOC_resid_g025_vs_g0 | B1 | privasis | macro_f1 | 1410 | 293 | 0.7189 | 0.7155 | 0.0033 [-0.0136, 0.0207] |
| E5 | UDOC_fuse_val_vs_A1_cos | B1 | privasis | auroc | 1410 | 293 | 0.8370 | 0.7857 | 0.0512 [0.0263, 0.0753] |
| E5 | UDOC_fuse_val_vs_A1_cos | B1 | privasis | macro_f1 | 1410 | 293 | 0.7424 | 0.7155 | 0.0268 [-0.0031, 0.0573] |
| E5 | UDOC_fuse_val_vs_A4_full_A | B1 | privasis | auroc | 1410 | 293 | 0.8370 | 0.8411 | -0.0041 [-0.0102, 0.0014] |
| E5 | UDOC_fuse_val_vs_A4_full_A | B1 | privasis | macro_f1 | 1410 | 293 | 0.7424 | 0.7362 | 0.0061 [-0.0169, 0.0279] |
| E1.1 | R1_vs_R3_256 | B2 | quasileak | app_auroc | 1772 | 100 | 0.5071 | 0.5724 | -0.0652 [-0.0783, -0.0522] |
| E1.1 | R1_vs_R3_256 | B2 | quasileak | auroc | 1772 | 100 | 0.6858 | 0.6863 | -0.0004 [-0.0019, 0.0011] |
| E1.1 | R1_vs_R3_256 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6213 | 0.6306 | -0.0093 [-0.0153, -0.0038] |
| E1.1 | R2_vs_R3_256 | B2 | quasileak | app_auroc | 1772 | 100 | 0.5568 | 0.5724 | -0.0156 [-0.0180, -0.0133] |
| E1.1 | R2_vs_R3_256 | B2 | quasileak | auroc | 1772 | 100 | 0.6863 | 0.6863 | -0.0000 [-0.0000, 0.0000] |
| E1.1 | R2_vs_R3_256 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6306 | 0.6306 | 0.0000 [0.0000, 0.0000] |
| E1.1 | R3_256_vs_R4_256 | B2 | quasileak | app_auroc | 1772 | 100 | 0.5724 | 0.5024 | 0.0700 [0.0558, 0.0840] |
| E1.1 | R3_256_vs_R4_256 | B2 | quasileak | auroc | 1772 | 100 | 0.6863 | 0.6848 | 0.0015 [0.0001, 0.0029] |
| E1.1 | R3_256_vs_R4_256 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6306 | 0.6164 | 0.0142 [0.0065, 0.0221] |
| E1.1 | R0_vs_R1 | B2 | quasileak | app_auroc | 1772 | 100 | 0.7130 | 0.5071 | 0.2059 [0.1853, 0.2252] |
| E1.1 | R0_vs_R1 | B2 | quasileak | auroc | 1772 | 100 | 0.7459 | 0.6858 | 0.0600 [0.0405, 0.0789] |
| E1.1 | R0_vs_R1 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6623 | 0.6213 | 0.0410 [0.0186, 0.0640] |
| E1.1 | R1_vs_R6_invariance | B2 | quasileak | app_auroc | 1772 | 100 | 0.5071 | 0.5071 | 0.0000 [0.0000, 0.0000] |
| E1.1 | R1_vs_R6_invariance | B2 | quasileak | auroc | 1772 | 100 | 0.6858 | 0.6858 | -0.0000 [-0.0000, 0.0000] |
| E1.1 | R1_vs_R6_invariance | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6213 | 0.6213 | 0.0000 [0.0000, 0.0000] |
| E1.1 | R3_256_vs_R5_hist_256 | B2 | quasileak | app_auroc | 1772 | 100 | 0.5724 | 0.5852 | -0.0129 [-0.0401, 0.0165] |
| E1.1 | R3_256_vs_R5_hist_256 | B2 | quasileak | auroc | 1772 | 100 | 0.6863 | 0.6850 | 0.0013 [-0.0216, 0.0252] |
| E1.1 | R3_256_vs_R5_hist_256 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6306 | 0.6324 | -0.0018 [-0.0259, 0.0221] |
| E1.2 | P1_vs_P2 | B2 | quasileak | app_auroc | 1772 | 100 | 0.5745 | 0.5413 | 0.0331 [0.0236, 0.0433] |
| E1.2 | P1_vs_P2 | B2 | quasileak | auroc | 1772 | 100 | 0.7248 | 0.6949 | 0.0300 [0.0209, 0.0395] |
| E1.2 | P1_vs_P2 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6596 | 0.6339 | 0.0257 [0.0106, 0.0408] |
| E1.2 | P1_vs_P4 | B2 | quasileak | app_auroc | 1772 | 100 | 0.5745 | 0.5746 | -0.0001 [-0.0006, 0.0004] |
| E1.2 | P1_vs_P4 | B2 | quasileak | auroc | 1772 | 100 | 0.7248 | 0.7244 | 0.0005 [-0.0000, 0.0010] |
| E1.2 | P1_vs_P4 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6596 | 0.6492 | 0.0103 [-0.0005, 0.0201] |
| E1.2 | P6_vs_P1 | B2 | quasileak | app_auroc | 1772 | 100 | 0.5824 | 0.5745 | 0.0080 [0.0024, 0.0134] |
| E1.2 | P6_vs_P1 | B2 | quasileak | auroc | 1772 | 100 | 0.7098 | 0.7248 | -0.0150 [-0.0216, -0.0087] |
| E1.2 | P6_vs_P1 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6468 | 0.6596 | -0.0128 [-0.0238, -0.0008] |
| E1.3 | L1_r64_W_vs_L0 | B2 | quasileak | app_auroc | 1772 | 100 | 0.9827 | 0.5071 | 0.4755 [0.4695, 0.4809] |
| E1.3 | L1_r64_W_vs_L0 | B2 | quasileak | auroc | 1772 | 100 | 0.9711 | 0.6858 | 0.2853 [0.2599, 0.3101] |
| E1.3 | L1_r64_W_vs_L0 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.9353 | 0.6213 | 0.3140 [0.2917, 0.3372] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B2 | quasileak | app_auroc | 1772 | 100 | 0.9913 | 0.9827 | 0.0086 [0.0052, 0.0120] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B2 | quasileak | auroc | 1772 | 100 | 0.9823 | 0.9711 | 0.0111 [0.0047, 0.0187] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B2 | quasileak | macro_f1 | 1772 | 100 | 0.9557 | 0.9353 | 0.0205 [0.0103, 0.0308] |
| E1.3 | L3_full_W_vs_L0 | B2 | quasileak | app_auroc | 1772 | 100 | 0.9842 | 0.5071 | 0.4771 [0.4720, 0.4820] |
| E1.3 | L3_full_W_vs_L0 | B2 | quasileak | auroc | 1772 | 100 | 0.9774 | 0.6858 | 0.2916 [0.2651, 0.3175] |
| E1.3 | L3_full_W_vs_L0 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.9338 | 0.6213 | 0.3125 [0.2879, 0.3377] |
| E1.3 | L3_full_A_vs_L3_256_A | B2 | quasileak | app_auroc | 1772 | 100 | 0.9858 | 0.9873 | -0.0015 [-0.0039, 0.0015] |
| E1.3 | L3_full_A_vs_L3_256_A | B2 | quasileak | auroc | 1772 | 100 | 0.9829 | 0.9824 | 0.0005 [-0.0055, 0.0070] |
| E1.3 | L3_full_A_vs_L3_256_A | B2 | quasileak | macro_f1 | 1772 | 100 | 0.9474 | 0.9415 | 0.0059 [-0.0070, 0.0188] |
| E1.4 | N1_vs_N0_logreg | B2 | quasileak | auroc | 1772 | 100 | 0.6718 | 0.5799 | 0.0919 [0.0655, 0.1156] |
| E1.4 | N1_vs_N0_logreg | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6140 | 0.5452 | 0.0688 [0.0461, 0.0919] |
| E1.4 | N1_vs_N2_logreg | B2 | quasileak | auroc | 1772 | 100 | 0.6718 | 0.5800 | 0.0918 [0.0653, 0.1157] |
| E1.4 | N1_vs_N2_logreg | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6140 | 0.5515 | 0.0624 [0.0374, 0.0887] |
| E1.4 | NS_all_cos_vs_N0_cos | B2 | quasileak | auroc | 1772 | 100 | 0.6862 | 0.6858 | 0.0004 [0.0001, 0.0007] |
| E1.4 | NS_all_cos_vs_N0_cos | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6290 | 0.6213 | 0.0077 [-0.0006, 0.0166] |
| E1.4 | NS_pair_cos_vs_N0_cos | B2 | quasileak | auroc | 1772 | 100 | 0.6796 | 0.6858 | -0.0062 [-0.0082, -0.0044] |
| E1.4 | NS_pair_cos_vs_N0_cos | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6159 | 0.6213 | -0.0054 [-0.0118, 0.0000] |
| E1.4 | NS_pair_f3_A_vs_N0_f3_A | B2 | quasileak | auroc | 1772 | 100 | 0.9803 | 0.9829 | -0.0025 [-0.0087, 0.0031] |
| E1.4 | NS_pair_f3_A_vs_N0_f3_A | B2 | quasileak | macro_f1 | 1772 | 100 | 0.9473 | 0.9474 | -0.0001 [-0.0146, 0.0141] |
| E2 | UDOC_A1_vs_A3_256_A | B2 | quasileak | app_auroc | 1772 | 100 | 0.5049 | 0.5671 | -0.0622 [-0.0725, -0.0517] |
| E2 | UDOC_A1_vs_A3_256_A | B2 | quasileak | auroc | 1772 | 100 | 0.6826 | 0.5291 | 0.1535 [0.1318, 0.1755] |
| E2 | UDOC_A1_vs_A3_256_A | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.5031 | 0.1240 [0.0990, 0.1487] |
| E2 | UDOC_A1_vs_A4_full_A | B2 | quasileak | app_auroc | 1772 | 100 | 0.5049 | 0.5267 | -0.0218 [-0.0313, -0.0117] |
| E2 | UDOC_A1_vs_A4_full_A | B2 | quasileak | auroc | 1772 | 100 | 0.6826 | 0.4908 | 0.1918 [0.1690, 0.2159] |
| E2 | UDOC_A1_vs_A4_full_A | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.4727 | 0.1543 [0.1315, 0.1787] |
| E2 | UDOC_A4_full_vs_A3_256_A | B2 | quasileak | app_auroc | 1772 | 100 | 0.5267 | 0.5671 | -0.0404 [-0.0519, -0.0288] |
| E2 | UDOC_A4_full_vs_A3_256_A | B2 | quasileak | auroc | 1772 | 100 | 0.4908 | 0.5291 | -0.0383 [-0.0577, -0.0196] |
| E2 | UDOC_A4_full_vs_A3_256_A | B2 | quasileak | macro_f1 | 1772 | 100 | 0.4727 | 0.5031 | -0.0303 [-0.0505, -0.0110] |
| E2 | UDOC_A5_N1_vs_A3_256_A | B2 | quasileak | auroc | 1772 | 100 | 0.5864 | 0.5291 | 0.0573 [0.0246, 0.0904] |
| E2 | UDOC_A5_N1_vs_A3_256_A | B2 | quasileak | macro_f1 | 1772 | 100 | 0.5608 | 0.5031 | 0.0577 [0.0292, 0.0849] |
| E2 | UDOC_A5_N1_vs_A1_cos | B2 | quasileak | auroc | 1772 | 100 | 0.5864 | 0.6826 | -0.0962 [-0.1297, -0.0612] |
| E2 | UDOC_A5_N1_vs_A1_cos | B2 | quasileak | macro_f1 | 1772 | 100 | 0.5608 | 0.6270 | -0.0662 [-0.0950, -0.0379] |
| E2 | UDOC_A1_cos_vs_A7_lex | B2 | quasileak | app_auroc | 1772 | 100 | 0.5049 | 0.5000 | 0.0049 [0.0021, 0.0079] |
| E2 | UDOC_A1_cos_vs_A7_lex | B2 | quasileak | auroc | 1772 | 100 | 0.6826 | 0.6803 | 0.0023 [-0.0007, 0.0053] |
| E2 | UDOC_A1_cos_vs_A7_lex | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.6270 | 0.0000 [0.0000, 0.0000] |
| E2 | UDOC_vs_SIZE_A1_cos | B2 | quasileak | app_auroc | 1772 | 100 | 0.5049 | 0.5055 | -0.0006 [-0.0010, -0.0003] |
| E2 | UDOC_vs_SIZE_A1_cos | B2 | quasileak | auroc | 1772 | 100 | 0.6826 | 0.6853 | -0.0027 [-0.0035, -0.0020] |
| E2 | UDOC_vs_SIZE_A1_cos | B2 | quasileak | macro_f1 | 1772 | 100 | 0.6270 | 0.6270 | -0.0000 [-0.0024, 0.0026] |
| E2 | UDOC_vs_SIZE_A3_256_A | B2 | quasileak | app_auroc | 1772 | 100 | 0.5671 | 0.9878 | -0.4207 [-0.4319, -0.4101] |
| E2 | UDOC_vs_SIZE_A3_256_A | B2 | quasileak | auroc | 1772 | 100 | 0.5291 | 0.9781 | -0.4490 [-0.4751, -0.4222] |
| E2 | UDOC_vs_SIZE_A3_256_A | B2 | quasileak | macro_f1 | 1772 | 100 | 0.5031 | 0.9469 | -0.4439 [-0.4704, -0.4173] |
| E2 | UDOC_vs_SIZE_A4_full_A | B2 | quasileak | app_auroc | 1772 | 100 | 0.5267 | 0.9848 | -0.4581 [-0.4675, -0.4492] |
| E2 | UDOC_vs_SIZE_A4_full_A | B2 | quasileak | auroc | 1772 | 100 | 0.4908 | 0.9790 | -0.4882 [-0.5130, -0.4641] |
| E2 | UDOC_vs_SIZE_A4_full_A | B2 | quasileak | macro_f1 | 1772 | 100 | 0.4727 | 0.9442 | -0.4715 [-0.4950, -0.4474] |
| E2 | UDOC_vs_SIZE_A5_N1 | B2 | quasileak | auroc | 1772 | 100 | 0.5864 | 0.6414 | -0.0550 [-0.0815, -0.0283] |
| E2 | UDOC_vs_SIZE_A5_N1 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.5608 | 0.6031 | -0.0423 [-0.0661, -0.0183] |
| E2 | UDOC_vs_REG_A3_256_A | B2 | quasileak | app_auroc | 1772 | 100 | 0.5671 | 0.9871 | -0.4200 [-0.4313, -0.4090] |
| E2 | UDOC_vs_REG_A3_256_A | B2 | quasileak | auroc | 1772 | 100 | 0.5291 | 0.9806 | -0.4515 [-0.4781, -0.4253] |
| E2 | UDOC_vs_REG_A3_256_A | B2 | quasileak | macro_f1 | 1772 | 100 | 0.5031 | 0.9409 | -0.4378 [-0.4653, -0.4116] |
| E2 | UDOC_vs_REG_A4_full_A | B2 | quasileak | app_auroc | 1772 | 100 | 0.5267 | 0.9858 | -0.4591 [-0.4686, -0.4501] |
| E2 | UDOC_vs_REG_A4_full_A | B2 | quasileak | auroc | 1772 | 100 | 0.4908 | 0.9829 | -0.4921 [-0.5171, -0.4675] |
| E2 | UDOC_vs_REG_A4_full_A | B2 | quasileak | macro_f1 | 1772 | 100 | 0.4727 | 0.9474 | -0.4747 [-0.4991, -0.4515] |
| E2 | UDOC_vs_REG_A5_N1 | B2 | quasileak | auroc | 1772 | 100 | 0.5864 | 0.6718 | -0.0853 [-0.1064, -0.0643] |
| E2 | UDOC_vs_REG_A5_N1 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.5608 | 0.6140 | -0.0532 [-0.0759, -0.0313] |
| E5 | UDOC_resid_g025_vs_g0 | B2 | quasileak | auroc | 1772 | 100 | 0.5398 | 0.6825 | -0.1427 [-0.1564, -0.1295] |
| E5 | UDOC_resid_g025_vs_g0 | B2 | quasileak | macro_f1 | 1772 | 100 | 0.5270 | 0.6270 | -0.1001 [-0.1175, -0.0839] |
| E5 | UDOC_fuse_val_vs_A1_cos | B2 | quasileak | auroc | 1772 | 100 | 0.4908 | 0.6826 | -0.1918 [-0.2159, -0.1690] |
| E5 | UDOC_fuse_val_vs_A1_cos | B2 | quasileak | macro_f1 | 1772 | 100 | 0.4818 | 0.6270 | -0.1453 [-0.1708, -0.1215] |
| E5 | UDOC_fuse_val_vs_A4_full_A | B2 | quasileak | auroc | 1772 | 100 | 0.4908 | 0.4908 | 0.0000 [0.0000, 0.0000] |
| E5 | UDOC_fuse_val_vs_A4_full_A | B2 | quasileak | macro_f1 | 1772 | 100 | 0.4818 | 0.4727 | 0.0090 [0.0008, 0.0175] |
| E1.1 | R1_vs_R3_256 | B2 | privasis | app_auroc | 1410 | 293 | 0.5459 | 0.4969 | 0.0490 [-0.0085, 0.0974] |
| E1.1 | R1_vs_R3_256 | B2 | privasis | auroc | 1410 | 293 | 0.7918 | 0.7498 | 0.0421 [0.0245, 0.0619] |
| E1.1 | R1_vs_R3_256 | B2 | privasis | macro_f1 | 1410 | 293 | 0.7340 | 0.7092 | 0.0248 [0.0080, 0.0440] |
| E1.1 | R2_vs_R3_256 | B2 | privasis | app_auroc | 1410 | 293 | 0.5000 | 0.4969 | 0.0031 [-0.0208, 0.0242] |
| E1.1 | R2_vs_R3_256 | B2 | privasis | auroc | 1410 | 293 | 0.7541 | 0.7498 | 0.0044 [-0.0008, 0.0118] |
| E1.1 | R2_vs_R3_256 | B2 | privasis | macro_f1 | 1410 | 293 | 0.7075 | 0.7092 | -0.0017 [-0.0117, 0.0093] |
| E1.1 | R3_256_vs_R4_256 | B2 | privasis | app_auroc | 1410 | 293 | 0.4969 | 0.5477 | -0.0508 [-0.0934, -0.0033] |
| E1.1 | R3_256_vs_R4_256 | B2 | privasis | auroc | 1410 | 293 | 0.7498 | 0.7921 | -0.0423 [-0.0620, -0.0246] |
| E1.1 | R3_256_vs_R4_256 | B2 | privasis | macro_f1 | 1410 | 293 | 0.7092 | 0.7233 | -0.0141 [-0.0343, 0.0032] |
| E1.1 | R0_vs_R1 | B2 | privasis | app_auroc | 1410 | 293 | 0.8041 | 0.5459 | 0.2582 [0.2234, 0.2900] |
| E1.1 | R0_vs_R1 | B2 | privasis | auroc | 1410 | 293 | 0.9577 | 0.7918 | 0.1659 [0.1414, 0.1909] |
| E1.1 | R0_vs_R1 | B2 | privasis | macro_f1 | 1410 | 293 | 0.8803 | 0.7340 | 0.1463 [0.1129, 0.1783] |
| E1.1 | R1_vs_R6_invariance | B2 | privasis | app_auroc | 1410 | 293 | 0.5459 | 0.5459 | 0.0000 [-0.0000, 0.0000] |
| E1.1 | R1_vs_R6_invariance | B2 | privasis | auroc | 1410 | 293 | 0.7918 | 0.7918 | 0.0000 [0.0000, 0.0000] |
| E1.1 | R1_vs_R6_invariance | B2 | privasis | macro_f1 | 1410 | 293 | 0.7340 | 0.7340 | 0.0000 [0.0000, 0.0000] |
| E1.1 | R3_256_vs_R5_hist_256 | B2 | privasis | app_auroc | 1410 | 293 | 0.4969 | 0.5099 | -0.0130 [-0.0568, 0.0412] |
| E1.1 | R3_256_vs_R5_hist_256 | B2 | privasis | auroc | 1410 | 293 | 0.7498 | 0.7706 | -0.0208 [-0.0453, 0.0067] |
| E1.1 | R3_256_vs_R5_hist_256 | B2 | privasis | macro_f1 | 1410 | 293 | 0.7092 | 0.6943 | 0.0148 [-0.0087, 0.0382] |
| E1.2 | P1_vs_P2 | B2 | privasis | app_auroc | 1410 | 293 | 0.6980 | 0.6468 | 0.0513 [0.0175, 0.0836] |
| E1.2 | P1_vs_P2 | B2 | privasis | auroc | 1410 | 293 | 0.9198 | 0.8878 | 0.0321 [0.0093, 0.0557] |
| E1.2 | P1_vs_P2 | B2 | privasis | macro_f1 | 1410 | 293 | 0.8591 | 0.8063 | 0.0528 [0.0229, 0.0843] |
| E1.2 | P1_vs_P4 | B2 | privasis | app_auroc | 1410 | 293 | 0.6980 | 0.6983 | -0.0002 [-0.0125, 0.0112] |
| E1.2 | P1_vs_P4 | B2 | privasis | auroc | 1410 | 293 | 0.9198 | 0.9200 | -0.0002 [-0.0032, 0.0022] |
| E1.2 | P1_vs_P4 | B2 | privasis | macro_f1 | 1410 | 293 | 0.8591 | 0.8572 | 0.0019 [-0.0018, 0.0059] |
| E1.2 | P6_vs_P1 | B2 | privasis | app_auroc | 1410 | 293 | 0.7704 | 0.6980 | 0.0724 [0.0548, 0.0924] |
| E1.2 | P6_vs_P1 | B2 | privasis | auroc | 1410 | 293 | 0.9467 | 0.9198 | 0.0269 [0.0182, 0.0368] |
| E1.2 | P6_vs_P1 | B2 | privasis | macro_f1 | 1410 | 293 | 0.8564 | 0.8591 | -0.0027 [-0.0170, 0.0113] |
| E1.3 | L1_r64_W_vs_L0 | B2 | privasis | app_auroc | 1410 | 293 | 0.7066 | 0.5459 | 0.1607 [0.1210, 0.2060] |
| E1.3 | L1_r64_W_vs_L0 | B2 | privasis | auroc | 1410 | 293 | 0.8649 | 0.7918 | 0.0730 [0.0439, 0.1019] |
| E1.3 | L1_r64_W_vs_L0 | B2 | privasis | macro_f1 | 1410 | 293 | 0.7857 | 0.7340 | 0.0517 [0.0188, 0.0843] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B2 | privasis | app_auroc | 1410 | 293 | 0.7150 | 0.7066 | 0.0084 [-0.0109, 0.0251] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B2 | privasis | auroc | 1410 | 293 | 0.8353 | 0.8649 | -0.0296 [-0.0508, -0.0092] |
| E1.3 | L2_r64_W_vs_L1_r64_W | B2 | privasis | macro_f1 | 1410 | 293 | 0.7581 | 0.7857 | -0.0276 [-0.0594, 0.0024] |
| E1.3 | L3_full_W_vs_L0 | B2 | privasis | app_auroc | 1410 | 293 | 0.7221 | 0.5459 | 0.1762 [0.1313, 0.2245] |
| E1.3 | L3_full_W_vs_L0 | B2 | privasis | auroc | 1410 | 293 | 0.8552 | 0.7918 | 0.0633 [0.0301, 0.0977] |
| E1.3 | L3_full_W_vs_L0 | B2 | privasis | macro_f1 | 1410 | 293 | 0.7727 | 0.7340 | 0.0387 [0.0009, 0.0782] |
| E1.3 | L3_full_A_vs_L3_256_A | B2 | privasis | app_auroc | 1410 | 293 | 0.7689 | 0.6548 | 0.1141 [0.0903, 0.1390] |
| E1.3 | L3_full_A_vs_L3_256_A | B2 | privasis | auroc | 1410 | 293 | 0.9163 | 0.8086 | 0.1077 [0.0858, 0.1320] |
| E1.3 | L3_full_A_vs_L3_256_A | B2 | privasis | macro_f1 | 1410 | 293 | 0.8290 | 0.7184 | 0.1106 [0.0811, 0.1425] |
| E1.4 | N1_vs_N0_logreg | B2 | privasis | auroc | 1410 | 293 | 0.9080 | 0.5035 | 0.4045 [0.3594, 0.4483] |
| E1.4 | N1_vs_N0_logreg | B2 | privasis | macro_f1 | 1410 | 293 | 0.8331 | 0.4989 | 0.3343 [0.2917, 0.3771] |
| E1.4 | N1_vs_N2_logreg | B2 | privasis | auroc | 1410 | 293 | 0.9080 | 0.5034 | 0.4046 [0.3588, 0.4485] |
| E1.4 | N1_vs_N2_logreg | B2 | privasis | macro_f1 | 1410 | 293 | 0.8331 | 0.5060 | 0.3271 [0.2847, 0.3685] |
| E1.4 | NS_all_cos_vs_N0_cos | B2 | privasis | auroc | 1410 | 293 | 0.7921 | 0.7918 | 0.0002 [-0.0013, 0.0020] |
| E1.4 | NS_all_cos_vs_N0_cos | B2 | privasis | macro_f1 | 1410 | 293 | 0.7350 | 0.7340 | 0.0010 [-0.0038, 0.0058] |
| E1.4 | NS_pair_cos_vs_N0_cos | B2 | privasis | auroc | 1410 | 293 | 0.7848 | 0.7918 | -0.0070 [-0.0109, -0.0038] |
| E1.4 | NS_pair_cos_vs_N0_cos | B2 | privasis | macro_f1 | 1410 | 293 | 0.7200 | 0.7340 | -0.0140 [-0.0373, 0.0032] |
| E1.4 | NS_pair_f3_A_vs_N0_f3_A | B2 | privasis | auroc | 1410 | 293 | 0.9507 | 0.9163 | 0.0344 [0.0202, 0.0491] |
| E1.4 | NS_pair_f3_A_vs_N0_f3_A | B2 | privasis | macro_f1 | 1410 | 293 | 0.8740 | 0.8290 | 0.0450 [0.0169, 0.0713] |
| E2 | UDOC_A1_vs_A3_256_A | B2 | privasis | app_auroc | 1410 | 293 | 0.5474 | 0.5742 | -0.0269 [-0.0864, 0.0271] |
| E2 | UDOC_A1_vs_A3_256_A | B2 | privasis | auroc | 1410 | 293 | 0.7917 | 0.7699 | 0.0219 [0.0069, 0.0407] |
| E2 | UDOC_A1_vs_A3_256_A | B2 | privasis | macro_f1 | 1410 | 293 | 0.7231 | 0.7001 | 0.0229 [0.0048, 0.0417] |
| E2 | UDOC_A1_vs_A4_full_A | B2 | privasis | app_auroc | 1410 | 293 | 0.5474 | 0.6661 | -0.1187 [-0.1709, -0.0709] |
| E2 | UDOC_A1_vs_A4_full_A | B2 | privasis | auroc | 1410 | 293 | 0.7917 | 0.8345 | -0.0427 [-0.0708, -0.0133] |
| E2 | UDOC_A1_vs_A4_full_A | B2 | privasis | macro_f1 | 1410 | 293 | 0.7231 | 0.7366 | -0.0136 [-0.0482, 0.0212] |
| E2 | UDOC_A4_full_vs_A3_256_A | B2 | privasis | app_auroc | 1410 | 293 | 0.6661 | 0.5742 | 0.0919 [0.0608, 0.1211] |
| E2 | UDOC_A4_full_vs_A3_256_A | B2 | privasis | auroc | 1410 | 293 | 0.8345 | 0.7699 | 0.0646 [0.0394, 0.0933] |
| E2 | UDOC_A4_full_vs_A3_256_A | B2 | privasis | macro_f1 | 1410 | 293 | 0.7366 | 0.7001 | 0.0365 [0.0048, 0.0716] |
| E2 | UDOC_A5_N1_vs_A3_256_A | B2 | privasis | auroc | 1410 | 293 | 0.8777 | 0.7699 | 0.1079 [0.0754, 0.1427] |
| E2 | UDOC_A5_N1_vs_A3_256_A | B2 | privasis | macro_f1 | 1410 | 293 | 0.7842 | 0.7001 | 0.0841 [0.0327, 0.1346] |
| E2 | UDOC_A5_N1_vs_A1_cos | B2 | privasis | auroc | 1410 | 293 | 0.8777 | 0.7917 | 0.0860 [0.0516, 0.1189] |
| E2 | UDOC_A5_N1_vs_A1_cos | B2 | privasis | macro_f1 | 1410 | 293 | 0.7842 | 0.7231 | 0.0612 [0.0085, 0.1138] |
| E2 | UDOC_A1_cos_vs_A7_lex | B2 | privasis | app_auroc | 1410 | 293 | 0.5474 | 0.5000 | 0.0474 [-0.0007, 0.0923] |
| E2 | UDOC_A1_cos_vs_A7_lex | B2 | privasis | auroc | 1410 | 293 | 0.7917 | 0.7732 | 0.0185 [0.0038, 0.0346] |
| E2 | UDOC_A1_cos_vs_A7_lex | B2 | privasis | macro_f1 | 1410 | 293 | 0.7231 | 0.6878 | 0.0353 [0.0180, 0.0570] |
| E2 | UDOC_vs_SIZE_A1_cos | B2 | privasis | app_auroc | 1410 | 293 | 0.5474 | 0.5461 | 0.0012 [-0.0005, 0.0029] |
| E2 | UDOC_vs_SIZE_A1_cos | B2 | privasis | auroc | 1410 | 293 | 0.7917 | 0.7917 | 0.0000 [-0.0020, 0.0020] |
| E2 | UDOC_vs_SIZE_A1_cos | B2 | privasis | macro_f1 | 1410 | 293 | 0.7231 | 0.7250 | -0.0019 [-0.0153, 0.0116] |
| E2 | UDOC_vs_SIZE_A3_256_A | B2 | privasis | app_auroc | 1410 | 293 | 0.5742 | 0.6356 | -0.0614 [-0.0885, -0.0332] |
| E2 | UDOC_vs_SIZE_A3_256_A | B2 | privasis | auroc | 1410 | 293 | 0.7699 | 0.7837 | -0.0139 [-0.0364, 0.0079] |
| E2 | UDOC_vs_SIZE_A3_256_A | B2 | privasis | macro_f1 | 1410 | 293 | 0.7001 | 0.6993 | 0.0008 [-0.0202, 0.0218] |
| E2 | UDOC_vs_SIZE_A4_full_A | B2 | privasis | app_auroc | 1410 | 293 | 0.6661 | 0.7482 | -0.0822 [-0.1012, -0.0620] |
| E2 | UDOC_vs_SIZE_A4_full_A | B2 | privasis | auroc | 1410 | 293 | 0.8345 | 0.8989 | -0.0645 [-0.0875, -0.0421] |
| E2 | UDOC_vs_SIZE_A4_full_A | B2 | privasis | macro_f1 | 1410 | 293 | 0.7366 | 0.7732 | -0.0365 [-0.0724, -0.0019] |
| E2 | UDOC_vs_SIZE_A5_N1 | B2 | privasis | auroc | 1410 | 293 | 0.8777 | 0.8900 | -0.0123 [-0.0336, 0.0076] |
| E2 | UDOC_vs_SIZE_A5_N1 | B2 | privasis | macro_f1 | 1410 | 293 | 0.7842 | 0.7900 | -0.0058 [-0.0464, 0.0344] |
| E2 | UDOC_vs_REG_A3_256_A | B2 | privasis | app_auroc | 1410 | 293 | 0.5742 | 0.6641 | -0.0899 [-0.1220, -0.0586] |
| E2 | UDOC_vs_REG_A3_256_A | B2 | privasis | auroc | 1410 | 293 | 0.7699 | 0.8137 | -0.0438 [-0.0714, -0.0194] |
| E2 | UDOC_vs_REG_A3_256_A | B2 | privasis | macro_f1 | 1410 | 293 | 0.7001 | 0.7225 | -0.0224 [-0.0548, 0.0082] |
| E2 | UDOC_vs_REG_A4_full_A | B2 | privasis | app_auroc | 1410 | 293 | 0.6661 | 0.7689 | -0.1028 [-0.1256, -0.0802] |
| E2 | UDOC_vs_REG_A4_full_A | B2 | privasis | auroc | 1410 | 293 | 0.8345 | 0.9163 | -0.0819 [-0.1039, -0.0604] |
| E2 | UDOC_vs_REG_A4_full_A | B2 | privasis | macro_f1 | 1410 | 293 | 0.7366 | 0.8290 | -0.0924 [-0.1246, -0.0624] |
| E2 | UDOC_vs_REG_A5_N1 | B2 | privasis | auroc | 1410 | 293 | 0.8777 | 0.9080 | -0.0303 [-0.0493, -0.0109] |
| E2 | UDOC_vs_REG_A5_N1 | B2 | privasis | macro_f1 | 1410 | 293 | 0.7842 | 0.8331 | -0.0489 [-0.0723, -0.0259] |
| E5 | UDOC_resid_g025_vs_g0 | B2 | privasis | auroc | 1410 | 293 | 0.8118 | 0.7914 | 0.0204 [0.0059, 0.0362] |
| E5 | UDOC_resid_g025_vs_g0 | B2 | privasis | macro_f1 | 1410 | 293 | 0.7285 | 0.7209 | 0.0076 [-0.0193, 0.0354] |
| E5 | UDOC_fuse_val_vs_A1_cos | B2 | privasis | auroc | 1410 | 293 | 0.8383 | 0.7917 | 0.0466 [0.0204, 0.0717] |
| E5 | UDOC_fuse_val_vs_A1_cos | B2 | privasis | macro_f1 | 1410 | 293 | 0.7457 | 0.7231 | 0.0226 [-0.0125, 0.0576] |
| E5 | UDOC_fuse_val_vs_A4_full_A | B2 | privasis | auroc | 1410 | 293 | 0.8383 | 0.8345 | 0.0039 [-0.0009, 0.0090] |
| E5 | UDOC_fuse_val_vs_A4_full_A | B2 | privasis | macro_f1 | 1410 | 293 | 0.7457 | 0.7366 | 0.0090 [-0.0007, 0.0190] |
| E3_CF | CF_N1_vs_R1_cos | B1 | quasileak | cf1_did_abs_prob | 100 | 100 | 0.1101 | 0.0002 | 0.1099 [0.0910, 0.1289] |
| E3_CF | CF_N1_vs_R1_cos | B1 | quasileak | cf1_tgt_bc | 100 | 100 | 0.3325 | 0.5000 | -0.1675 [-0.2200, -0.1125] |
| E3_CF | CF_N1_vs_R1_cos | B1 | quasileak | cf1_unaff_bc | 100 | 100 | 0.6075 | 0.5000 | 0.1075 [0.0775, 0.1375] |
| E3_CF | CF_N1_vs_R1_cos | B1 | quasileak | cf2_swap_bc | 100 | 100 | 0.0600 | 0.0000 | 0.0600 [0.0200, 0.1100] |
| E3_CF | CF_N1_vs_F3_full_A | B1 | quasileak | cf1_did_abs_prob | 100 | 100 | 0.1101 | 0.9521 | -0.8420 [-0.8732, -0.8076] |
| E3_CF | CF_N1_vs_F3_full_A | B1 | quasileak | cf1_tgt_bc | 100 | 100 | 0.3325 | 0.9750 | -0.6425 [-0.7000, -0.5825] |
| E3_CF | CF_N1_vs_F3_full_A | B1 | quasileak | cf1_unaff_bc | 100 | 100 | 0.6075 | 0.9750 | -0.3675 [-0.4025, -0.3300] |
| E3_CF | CF_N1_vs_F3_full_A | B1 | quasileak | cf2_swap_bc | 100 | 100 | 0.0600 | 0.9400 | -0.8800 [-0.9500, -0.8000] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B1 | quasileak | cf1_did_abs_prob | 100 | 100 | 0.0002 | 0.9521 | -0.9519 [-0.9793, -0.9181] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B1 | quasileak | cf1_tgt_bc | 100 | 100 | 0.5000 | 0.9750 | -0.4750 [-0.4925, -0.4525] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B1 | quasileak | cf1_unaff_bc | 100 | 100 | 0.5000 | 0.9750 | -0.4750 [-0.4925, -0.4525] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B1 | quasileak | cf2_swap_bc | 100 | 100 | 0.0000 | 0.9400 | -0.9400 [-0.9800, -0.8900] |
| E3_CF | CF_N1_vs_R1_cos | B1 | privasis | cf1_did_abs_prob | 96 | 96 | 0.2133 | 0.0011 | 0.2122 [0.1819, 0.2445] |
| E3_CF | CF_N1_vs_R1_cos | B1 | privasis | cf1_tgt_bc | 96 | 96 | 0.3099 | 0.5417 | -0.2318 [-0.2891, -0.1693] |
| E3_CF | CF_N1_vs_R1_cos | B1 | privasis | cf1_unaff_bc | 96 | 96 | 0.6016 | 0.5417 | 0.0599 [0.0260, 0.0938] |
| E3_CF | CF_N1_vs_R1_cos | B1 | privasis | cf2_swap_bc | 96 | 96 | 0.0729 | 0.0000 | 0.0729 [0.0312, 0.1354] |
| E3_CF | CF_N1_vs_F3_full_A | B1 | privasis | cf1_did_abs_prob | 96 | 96 | 0.2133 | 0.3997 | -0.1864 [-0.2510, -0.1213] |
| E3_CF | CF_N1_vs_F3_full_A | B1 | privasis | cf1_tgt_bc | 96 | 96 | 0.3099 | 0.7448 | -0.4349 [-0.5000, -0.3698] |
| E3_CF | CF_N1_vs_F3_full_A | B1 | privasis | cf1_unaff_bc | 96 | 96 | 0.6016 | 0.7448 | -0.1432 [-0.1927, -0.0938] |
| E3_CF | CF_N1_vs_F3_full_A | B1 | privasis | cf2_swap_bc | 96 | 96 | 0.0729 | 0.3021 | -0.2292 [-0.3336, -0.1250] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B1 | privasis | cf1_did_abs_prob | 96 | 96 | 0.0011 | 0.3997 | -0.3986 [-0.4621, -0.3371] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B1 | privasis | cf1_tgt_bc | 96 | 96 | 0.5417 | 0.7448 | -0.2031 [-0.2500, -0.1589] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B1 | privasis | cf1_unaff_bc | 96 | 96 | 0.5417 | 0.7448 | -0.2031 [-0.2500, -0.1589] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B1 | privasis | cf2_swap_bc | 96 | 96 | 0.0000 | 0.3021 | -0.3021 [-0.3958, -0.2188] |
| E3_CF | CF_N1_vs_R1_cos | B2 | quasileak | cf1_did_abs_prob | 100 | 100 | 0.0066 | 0.0010 | 0.0055 [-0.0004, 0.0116] |
| E3_CF | CF_N1_vs_R1_cos | B2 | quasileak | cf1_tgt_bc | 100 | 100 | 0.1000 | 0.5000 | -0.4000 [-0.4350, -0.3649] |
| E3_CF | CF_N1_vs_R1_cos | B2 | quasileak | cf1_unaff_bc | 100 | 100 | 0.5175 | 0.5000 | 0.0175 [-0.0025, 0.0375] |
| E3_CF | CF_N1_vs_R1_cos | B2 | quasileak | cf2_swap_bc | 100 | 100 | 0.0000 | 0.0000 | 0.0000 [0.0000, 0.0000] |
| E3_CF | CF_N1_vs_F3_full_A | B2 | quasileak | cf1_did_abs_prob | 100 | 100 | 0.0066 | 0.9636 | -0.9570 [-0.9783, -0.9312] |
| E3_CF | CF_N1_vs_F3_full_A | B2 | quasileak | cf1_tgt_bc | 100 | 100 | 0.1000 | 0.9775 | -0.8775 [-0.9126, -0.8400] |
| E3_CF | CF_N1_vs_F3_full_A | B2 | quasileak | cf1_unaff_bc | 100 | 100 | 0.5175 | 0.9775 | -0.4600 [-0.4850, -0.4374] |
| E3_CF | CF_N1_vs_F3_full_A | B2 | quasileak | cf2_swap_bc | 100 | 100 | 0.0000 | 0.9100 | -0.9100 [-0.9600, -0.8500] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B2 | quasileak | cf1_did_abs_prob | 100 | 100 | 0.0010 | 0.9636 | -0.9626 [-0.9839, -0.9348] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B2 | quasileak | cf1_tgt_bc | 100 | 100 | 0.5000 | 0.9775 | -0.4775 [-0.4900, -0.4625] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B2 | quasileak | cf1_unaff_bc | 100 | 100 | 0.5000 | 0.9775 | -0.4775 [-0.4900, -0.4625] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B2 | quasileak | cf2_swap_bc | 100 | 100 | 0.0000 | 0.9100 | -0.9100 [-0.9600, -0.8500] |
| E3_CF | CF_N1_vs_R1_cos | B2 | privasis | cf1_did_abs_prob | 96 | 96 | 0.0706 | 0.0045 | 0.0661 [0.0484, 0.0849] |
| E3_CF | CF_N1_vs_R1_cos | B2 | privasis | cf1_tgt_bc | 96 | 96 | 0.1172 | 0.5417 | -0.4245 [-0.4661, -0.3801] |
| E3_CF | CF_N1_vs_R1_cos | B2 | privasis | cf1_unaff_bc | 96 | 96 | 0.5339 | 0.5417 | -0.0078 [-0.0365, 0.0182] |
| E3_CF | CF_N1_vs_R1_cos | B2 | privasis | cf2_swap_bc | 96 | 96 | 0.0000 | 0.0000 | 0.0000 [0.0000, 0.0000] |
| E3_CF | CF_N1_vs_F3_full_A | B2 | privasis | cf1_did_abs_prob | 96 | 96 | 0.0706 | 0.4113 | -0.3407 [-0.4049, -0.2733] |
| E3_CF | CF_N1_vs_F3_full_A | B2 | privasis | cf1_tgt_bc | 96 | 96 | 0.1172 | 0.7135 | -0.5964 [-0.6484, -0.5442] |
| E3_CF | CF_N1_vs_F3_full_A | B2 | privasis | cf1_unaff_bc | 96 | 96 | 0.5339 | 0.7135 | -0.1797 [-0.2188, -0.1380] |
| E3_CF | CF_N1_vs_F3_full_A | B2 | privasis | cf2_swap_bc | 96 | 96 | 0.0000 | 0.2604 | -0.2604 [-0.3440, -0.1771] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B2 | privasis | cf1_did_abs_prob | 96 | 96 | 0.0045 | 0.4113 | -0.4068 [-0.4729, -0.3405] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B2 | privasis | cf1_tgt_bc | 96 | 96 | 0.5417 | 0.7135 | -0.1719 [-0.2135, -0.1301] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B2 | privasis | cf1_unaff_bc | 96 | 96 | 0.5417 | 0.7135 | -0.1719 [-0.2135, -0.1301] |
| E3_CF | CF_R1_cos_vs_F3_full_A | B2 | privasis | cf2_swap_bc | 96 | 96 | 0.0000 | 0.2604 | -0.2604 [-0.3440, -0.1771] |

## T11. Optional E4 Activation Patching and E5 Diagnostic Controls
### T11a. E4 Native N1 Residual Activation Patching
| BB | Dataset | Layer | Intervention | n | Toks | Tgt Δlogit | Recov Frac | Tgt Flip | Unaff |Δl| | Unaff St | Max |Δl| |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | L9 | action_diff_tok_patch | 50 | 1.0 | 1.4934 | 0.8965 | 0.3800 | 0.4641 | 0.8600 | 4.040253 |
| B1 | quasileak | L9 | no_op_self_patch | 50 | 12.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | quasileak | L9 | policy_tok_patch | 50 | 12.0 | 1.6523 | 0.9948 | 0.4000 | 0.4874 | 0.8400 | 4.463337 |
| B1 | quasileak | L9 | random_position_patch | 50 | 8.24 | -0.0026 | -0.0034 | 0.0000 | 0.0152 | 1.0000 | 0.049622 |
| B1 | quasileak | L9 | reverse_policy_patch | 50 | 12.0 | 1.6566 | 0.9953 | 0.3800 | 0.4943 | 0.8200 | 4.500046 |
| B1 | quasileak | L9 | target_unit_patch | 50 | 8.24 | -0.0025 | -0.0009 | 0.0000 | 0.0101 | 1.0000 | 0.071839 |
| B1 | quasileak | L9 | unaffected_unit_patch | 50 | 10.9 | -0.0035 | -0.0059 | 0.0200 | 0.0205 | 1.0000 | 0.068360 |
| B1 | quasileak | L19 | action_diff_tok_patch | 50 | 1.0 | 0.0176 | 0.0152 | 0.0000 | 0.0193 | 0.9600 | 0.081062 |
| B1 | quasileak | L19 | no_op_self_patch | 50 | 12.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | quasileak | L19 | policy_tok_patch | 50 | 12.0 | 0.6573 | 0.4679 | 0.2600 | 0.3429 | 0.8600 | 2.015133 |
| B1 | quasileak | L19 | random_position_patch | 50 | 8.24 | 0.0001 | 0.0011 | 0.0000 | 0.0076 | 1.0000 | 0.024897 |
| B1 | quasileak | L19 | reverse_policy_patch | 50 | 12.0 | 0.6552 | 0.4582 | 0.0400 | 0.3616 | 0.8600 | 2.455331 |
| B1 | quasileak | L19 | target_unit_patch | 50 | 8.24 | 0.8611 | 0.4355 | 0.3200 | 0.0108 | 1.0000 | 3.286935 |
| B1 | quasileak | L19 | unaffected_unit_patch | 50 | 10.9 | -0.0008 | -0.0018 | 0.0000 | 0.2553 | 0.9000 | 0.049180 |
| B1 | quasileak | L23 | action_diff_tok_patch | 50 | 1.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | quasileak | L23 | no_op_self_patch | 50 | 12.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | quasileak | L23 | policy_tok_patch | 50 | 12.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | quasileak | L23 | random_position_patch | 50 | 8.24 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | quasileak | L23 | reverse_policy_patch | 50 | 12.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | quasileak | L23 | target_unit_patch | 50 | 8.24 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | quasileak | L23 | unaffected_unit_patch | 50 | 10.9 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | privasis | L9 | action_diff_tok_patch | 50 | 1.0 | 4.3620 | 0.8490 | 0.6200 | 0.3632 | 0.9000 | 11.923101 |
| B1 | privasis | L9 | no_op_self_patch | 50 | 15.96 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | privasis | L9 | policy_tok_patch | 50 | 15.96 | 5.1201 | 0.9994 | 0.7800 | 0.4513 | 0.9400 | 12.874531 |
| B1 | privasis | L9 | random_position_patch | 50 | 8.66 | 0.0010 | -0.0017 | 0.0000 | 0.0205 | 1.0000 | 0.116913 |
| B1 | privasis | L9 | reverse_policy_patch | 50 | 15.96 | 5.0977 | 1.0003 | 0.7600 | 0.4565 | 0.9400 | 12.754769 |
| B1 | privasis | L9 | target_unit_patch | 50 | 8.66 | 0.0076 | -0.0065 | 0.0200 | 0.0063 | 1.0000 | 0.113605 |
| B1 | privasis | L9 | unaffected_unit_patch | 50 | 9.44 | 0.0025 | 0.0017 | 0.0200 | 0.0218 | 1.0000 | 0.115225 |
| B1 | privasis | L19 | action_diff_tok_patch | 50 | 1.0 | 0.0001 | -0.0029 | 0.0000 | 0.0555 | 1.0000 | 0.272331 |
| B1 | privasis | L19 | no_op_self_patch | 50 | 15.96 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | privasis | L19 | policy_tok_patch | 50 | 15.96 | 1.1594 | 0.2101 | 0.1200 | 0.1913 | 1.0000 | 3.504628 |
| B1 | privasis | L19 | random_position_patch | 50 | 8.66 | 0.0044 | 0.0010 | 0.0000 | 0.0089 | 1.0000 | 0.089983 |
| B1 | privasis | L19 | reverse_policy_patch | 50 | 15.96 | 0.7687 | 0.1928 | 0.1800 | 0.1945 | 0.9800 | 2.622496 |
| B1 | privasis | L19 | target_unit_patch | 50 | 8.66 | 3.3934 | 0.6036 | 0.4400 | 0.0190 | 1.0000 | 9.017788 |
| B1 | privasis | L19 | unaffected_unit_patch | 50 | 9.44 | 0.0252 | 0.0152 | 0.0400 | 0.3108 | 0.9000 | 0.441241 |
| B1 | privasis | L23 | action_diff_tok_patch | 50 | 1.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | privasis | L23 | no_op_self_patch | 50 | 15.96 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | privasis | L23 | policy_tok_patch | 50 | 15.96 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | privasis | L23 | random_position_patch | 50 | 8.66 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | privasis | L23 | reverse_policy_patch | 50 | 15.96 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | privasis | L23 | target_unit_patch | 50 | 8.66 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B1 | privasis | L23 | unaffected_unit_patch | 50 | 9.44 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | quasileak | L8 | action_diff_tok_patch | 50 | 1.0 | -0.0131 | -0.0680 | 0.0000 | 0.0244 | 0.9800 | 0.255045 |
| B2 | quasileak | L8 | no_op_self_patch | 50 | 12.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | quasileak | L8 | policy_tok_patch | 50 | 12.0 | 0.3221 | 0.8887 | 0.1400 | 0.1426 | 0.9000 | 2.120922 |
| B2 | quasileak | L8 | random_position_patch | 50 | 8.22 | 0.0006 | -0.0009 | 0.0000 | 0.0053 | 1.0000 | 0.022975 |
| B2 | quasileak | L8 | reverse_policy_patch | 50 | 12.0 | 0.3427 | 0.9720 | 0.1400 | 0.1503 | 0.9600 | 2.123770 |
| B2 | quasileak | L8 | target_unit_patch | 50 | 8.22 | 0.0045 | 0.0093 | 0.0000 | 0.0058 | 1.0000 | 0.062990 |
| B2 | quasileak | L8 | unaffected_unit_patch | 50 | 10.1 | -0.0009 | -0.0110 | 0.0000 | 0.0133 | 1.0000 | 0.066324 |
| B2 | quasileak | L12 | action_diff_tok_patch | 50 | 1.0 | -0.0118 | -0.0499 | 0.0000 | 0.0170 | 1.0000 | 0.065457 |
| B2 | quasileak | L12 | no_op_self_patch | 50 | 12.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | quasileak | L12 | policy_tok_patch | 50 | 12.0 | 0.1600 | 0.4732 | 0.0600 | 0.0918 | 0.9400 | 1.097066 |
| B2 | quasileak | L12 | random_position_patch | 50 | 8.22 | 0.0008 | 0.0001 | 0.0000 | 0.0043 | 1.0000 | 0.010737 |
| B2 | quasileak | L12 | reverse_policy_patch | 50 | 12.0 | 0.1860 | 0.5660 | 0.0600 | 0.1087 | 0.9800 | 0.967874 |
| B2 | quasileak | L12 | target_unit_patch | 50 | 8.22 | 0.1109 | 0.2520 | 0.0600 | 0.0047 | 1.0000 | 1.156543 |
| B2 | quasileak | L12 | unaffected_unit_patch | 50 | 10.1 | 0.0016 | 0.0037 | 0.0000 | 0.0458 | 0.9800 | 0.029364 |
| B2 | quasileak | L16 | action_diff_tok_patch | 50 | 1.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | quasileak | L16 | no_op_self_patch | 50 | 12.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | quasileak | L16 | policy_tok_patch | 50 | 12.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | quasileak | L16 | random_position_patch | 50 | 8.22 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | quasileak | L16 | reverse_policy_patch | 50 | 12.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | quasileak | L16 | target_unit_patch | 50 | 8.22 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | quasileak | L16 | unaffected_unit_patch | 50 | 10.1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | privasis | L8 | action_diff_tok_patch | 50 | 1.0 | 0.1551 | 0.1181 | 0.0000 | 0.0891 | 1.0000 | 0.769858 |
| B2 | privasis | L8 | no_op_self_patch | 50 | 15.82 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | privasis | L8 | policy_tok_patch | 50 | 15.82 | 1.8948 | 1.0000 | 0.1600 | 0.3624 | 1.0000 | 4.820786 |
| B2 | privasis | L8 | random_position_patch | 50 | 6.38 | -0.0005 | 0.0006 | 0.0000 | 0.0092 | 1.0000 | 0.048343 |
| B2 | privasis | L8 | reverse_policy_patch | 50 | 15.82 | 1.8869 | 1.0166 | 0.1600 | 0.3566 | 1.0000 | 4.850360 |
| B2 | privasis | L8 | target_unit_patch | 50 | 6.38 | 0.0018 | 0.0013 | 0.0000 | 0.0030 | 1.0000 | 0.183428 |
| B2 | privasis | L8 | unaffected_unit_patch | 50 | 7.7 | 0.0009 | 0.0004 | 0.0000 | 0.0228 | 1.0000 | 0.079379 |
| B2 | privasis | L12 | action_diff_tok_patch | 50 | 1.0 | 0.0274 | 0.0211 | 0.0000 | 0.0563 | 1.0000 | 0.240680 |
| B2 | privasis | L12 | no_op_self_patch | 50 | 15.82 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | privasis | L12 | policy_tok_patch | 50 | 15.82 | 1.1837 | 0.6084 | 0.1000 | 0.2922 | 1.0000 | 3.197027 |
| B2 | privasis | L12 | random_position_patch | 50 | 6.38 | 0.0026 | 0.0066 | 0.0000 | 0.0077 | 1.0000 | 0.057197 |
| B2 | privasis | L12 | reverse_policy_patch | 50 | 15.82 | 1.0967 | 0.5812 | 0.1400 | 0.2630 | 1.0000 | 2.929378 |
| B2 | privasis | L12 | target_unit_patch | 50 | 6.38 | 0.5212 | 0.2249 | 0.0200 | 0.0069 | 1.0000 | 2.571643 |
| B2 | privasis | L12 | unaffected_unit_patch | 50 | 7.7 | 0.0010 | -0.0060 | 0.0000 | 0.1158 | 1.0000 | 0.173808 |
| B2 | privasis | L16 | action_diff_tok_patch | 50 | 1.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | privasis | L16 | no_op_self_patch | 50 | 15.82 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | privasis | L16 | policy_tok_patch | 50 | 15.82 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | privasis | L16 | random_position_patch | 50 | 6.38 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | privasis | L16 | reverse_policy_patch | 50 | 15.82 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | privasis | L16 | target_unit_patch | 50 | 6.38 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |
| B2 | privasis | L16 | unaffected_unit_patch | 50 | 7.7 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.000000 |

![Figure 6](week21_data/figures/fig6_e4_patching.png)
*Figure 6: E4 native N1 residual activation patching target readout recovery fraction across three patched layers and six intervention/control conditions.*

### T11b. E5 Residual Identity Projection and Late Score Fusion Controls
| BB | Dataset | Family | Regime | Base F3 | Sup | Coeff | Val Coeff | OOF AUROC | Fold AUROC | Macro-F1 | App AUROC | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 | quasileak | residual_identity_proj | REG | NA | W | gamma=0.0 | — | 0.6832 | 0.6832 | 0.6280 | 0.5004 | 1772 |
| B1 | quasileak | residual_identity_proj | REG | NA | W | gamma=0.1 | — | 0.7985 | 0.7846 | 0.6961 | 0.7665 | 1772 |
| B1 | quasileak | residual_identity_proj | REG | NA | W | gamma=0.25 | — | 0.8387 | 0.8083 | 0.7522 | 0.8483 | 1772 |
| B1 | quasileak | residual_identity_proj | REG | NA | W | gamma=0.5 | — | 0.8340 | 0.7990 | 0.7311 | 0.8531 | 1772 |
| B1 | quasileak | residual_identity_proj | REG | NA | W | gamma=1.0 | — | 0.8578 | 0.8305 | 0.7779 | 0.8833 | 1772 |
| B1 | quasileak | residual_identity_proj | REG | NA | A | gamma=0.0 | — | 0.6832 | 0.6832 | 0.6280 | 0.5004 | 1772 |
| B1 | quasileak | residual_identity_proj | REG | NA | A | gamma=0.1 | — | 0.8572 | 0.8055 | 0.7701 | 0.9245 | 1772 |
| B1 | quasileak | residual_identity_proj | REG | NA | A | gamma=0.25 | — | 0.8853 | 0.8548 | 0.8077 | 0.9419 | 1772 |
| B1 | quasileak | residual_identity_proj | REG | NA | A | gamma=0.5 | — | 0.8929 | 0.8470 | 0.8058 | 0.9543 | 1772 |
| B1 | quasileak | residual_identity_proj | REG | NA | A | gamma=1.0 | — | 0.8902 | 0.8488 | 0.8078 | 0.9493 | 1772 |
| B1 | quasileak | residual_identity_proj | U-DOC | NA | W | gamma=0.0 | — | 0.6801 | 0.6823 | 0.6270 | 0.5000 | 1772 |
| B1 | quasileak | residual_identity_proj | U-DOC | NA | W | gamma=0.1 | — | 0.6119 | 0.6109 | 0.5724 | 0.4440 | 1772 |
| B1 | quasileak | residual_identity_proj | U-DOC | NA | W | gamma=0.25 | — | 0.5827 | 0.5808 | 0.5523 | 0.4246 | 1772 |
| B1 | quasileak | residual_identity_proj | U-DOC | NA | W | gamma=0.5 | — | 0.5804 | 0.5781 | 0.5612 | 0.4215 | 1772 |
| B1 | quasileak | residual_identity_proj | U-DOC | NA | W | gamma=1.0 | — | 0.5761 | 0.5756 | 0.5541 | 0.4480 | 1772 |
| B1 | quasileak | residual_identity_proj | U-DOC | NA | A | gamma=0.0 | — | 0.6800 | 0.6823 | 0.6270 | 0.4999 | 1772 |
| B1 | quasileak | residual_identity_proj | U-DOC | NA | A | gamma=0.1 | — | 0.5887 | 0.5891 | 0.5560 | 0.2509 | 1772 |
| B1 | quasileak | residual_identity_proj | U-DOC | NA | A | gamma=0.25 | — | 0.5552 | 0.5553 | 0.5251 | 0.2172 | 1772 |
| B1 | quasileak | residual_identity_proj | U-DOC | NA | A | gamma=0.5 | — | 0.5476 | 0.5485 | 0.5185 | 0.1645 | 1772 |
| B1 | quasileak | residual_identity_proj | U-DOC | NA | A | gamma=1.0 | — | 0.5434 | 0.5444 | 0.5225 | 0.1566 | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=0.0 | 0.0 | 0.6832 | 0.6832 | 0.6280 | — | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=0.25 | 0.25 | 0.8807 | 0.8807 | 0.8044 | — | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=0.5 | 0.5 | 0.9495 | 0.9495 | 0.9039 | — | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=0.75 | 0.75 | 0.9625 | 0.9625 | 0.9257 | — | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=1.0 | 1.0 | 0.9652 | 0.9652 | 0.9272 | — | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=val_selected | 1.0 | 0.9652 | 0.9652 | 0.9272 | — | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=0.0 | 0.0 | 0.6832 | 0.6832 | 0.6280 | — | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=0.25 | 0.25 | 0.8966 | 0.8966 | 0.8177 | — | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=0.5 | 0.5 | 0.9676 | 0.9676 | 0.9204 | — | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=0.75 | 0.75 | 0.9760 | 0.9760 | 0.9442 | — | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=1.0 | 1.0 | 0.9797 | 0.9797 | 0.9536 | — | 1772 |
| B1 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=val_selected | 1.0 | 0.9797 | 0.9797 | 0.9536 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.0 | 0.0 | 0.6798 | 0.6823 | 0.6270 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.25 | 0.25 | 0.6269 | 0.6268 | 0.5814 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.5 | 0.5 | 0.5775 | 0.5769 | 0.5234 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.75 | 0.75 | 0.5425 | 0.5429 | 0.5045 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=1.0 | 1.0 | 0.5154 | 0.5165 | 0.5044 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=val_selected | 1.0 | 0.5154 | 0.5165 | 0.5044 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=0.0 | 0.0 | 0.6798 | 0.6823 | 0.6270 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=0.25 | 0.25 | 0.6116 | 0.6118 | 0.5649 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=0.5 | 0.5 | 0.5525 | 0.5530 | 0.5159 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=0.75 | 0.75 | 0.5186 | 0.5193 | 0.4864 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=1.0 | 1.0 | 0.4885 | 0.4896 | 0.4720 | — | 1772 |
| B1 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=val_selected | 0.9375 | 0.4922 | 0.4964 | 0.4797 | — | 1772 |
| B1 | privasis | residual_identity_proj | REG | NA | W | gamma=0.0 | — | 0.7853 | 0.7894 | 0.7146 | 0.5281 | 1410 |
| B1 | privasis | residual_identity_proj | REG | NA | W | gamma=0.1 | — | 0.7905 | 0.7915 | 0.7277 | 0.5812 | 1410 |
| B1 | privasis | residual_identity_proj | REG | NA | W | gamma=0.25 | — | 0.8087 | 0.8034 | 0.7314 | 0.6104 | 1410 |
| B1 | privasis | residual_identity_proj | REG | NA | W | gamma=0.5 | — | 0.8159 | 0.8055 | 0.7337 | 0.6233 | 1410 |
| B1 | privasis | residual_identity_proj | REG | NA | W | gamma=1.0 | — | 0.8142 | 0.8051 | 0.7388 | 0.6277 | 1410 |
| B1 | privasis | residual_identity_proj | REG | NA | A | gamma=0.0 | — | 0.7852 | 0.7893 | 0.7128 | 0.5269 | 1410 |
| B1 | privasis | residual_identity_proj | REG | NA | A | gamma=0.1 | — | 0.8225 | 0.8104 | 0.7455 | 0.6628 | 1410 |
| B1 | privasis | residual_identity_proj | REG | NA | A | gamma=0.25 | — | 0.8378 | 0.8301 | 0.7640 | 0.7010 | 1410 |
| B1 | privasis | residual_identity_proj | REG | NA | A | gamma=0.5 | — | 0.8436 | 0.8343 | 0.7579 | 0.7102 | 1410 |
| B1 | privasis | residual_identity_proj | REG | NA | A | gamma=1.0 | — | 0.8443 | 0.8339 | 0.7673 | 0.7108 | 1410 |
| B1 | privasis | residual_identity_proj | U-DOC | NA | W | gamma=0.0 | — | 0.7861 | 0.7956 | 0.7144 | 0.5495 | 1410 |
| B1 | privasis | residual_identity_proj | U-DOC | NA | W | gamma=0.1 | — | 0.7840 | 0.7900 | 0.7030 | 0.5444 | 1410 |
| B1 | privasis | residual_identity_proj | U-DOC | NA | W | gamma=0.25 | — | 0.7801 | 0.7892 | 0.7039 | 0.5347 | 1410 |
| B1 | privasis | residual_identity_proj | U-DOC | NA | W | gamma=0.5 | — | 0.7805 | 0.7897 | 0.7057 | 0.5364 | 1410 |
| B1 | privasis | residual_identity_proj | U-DOC | NA | W | gamma=1.0 | — | 0.7800 | 0.7875 | 0.7176 | 0.5419 | 1410 |
| B1 | privasis | residual_identity_proj | U-DOC | NA | A | gamma=0.0 | — | 0.7857 | 0.7949 | 0.7155 | 0.5487 | 1410 |
| B1 | privasis | residual_identity_proj | U-DOC | NA | A | gamma=0.1 | — | 0.7807 | 0.7881 | 0.7201 | 0.5583 | 1410 |
| B1 | privasis | residual_identity_proj | U-DOC | NA | A | gamma=0.25 | — | 0.7799 | 0.7838 | 0.7189 | 0.5580 | 1410 |
| B1 | privasis | residual_identity_proj | U-DOC | NA | A | gamma=0.5 | — | 0.7838 | 0.7884 | 0.7225 | 0.5594 | 1410 |
| B1 | privasis | residual_identity_proj | U-DOC | NA | A | gamma=1.0 | — | 0.7873 | 0.7874 | 0.7222 | 0.5709 | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=0.0 | 0.0 | 0.7853 | 0.7895 | 0.7164 | — | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=0.25 | 0.25 | 0.7867 | 0.7876 | 0.7248 | — | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=0.5 | 0.5 | 0.7862 | 0.7856 | 0.7212 | — | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=0.75 | 0.75 | 0.7838 | 0.7825 | 0.7228 | — | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=1.0 | 1.0 | 0.7794 | 0.7778 | 0.7173 | — | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=val_selected | 0.4 | 0.7867 | 0.7876 | 0.7263 | — | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_full_A | A | beta=0.0 | 0.0 | 0.7853 | 0.7895 | 0.7164 | — | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_full_A | A | beta=0.25 | 0.25 | 0.8613 | 0.8595 | 0.7765 | — | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_full_A | A | beta=0.5 | 0.5 | 0.8929 | 0.8917 | 0.8017 | — | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_full_A | A | beta=0.75 | 0.75 | 0.9003 | 0.8989 | 0.8189 | — | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_full_A | A | beta=1.0 | 1.0 | 0.9004 | 0.8994 | 0.8083 | — | 1410 |
| B1 | privasis | late_score_fusion | REG | F3_full_A | A | beta=val_selected | 0.8 | 0.8959 | 0.8970 | 0.8173 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.0 | 0.0 | 0.7857 | 0.7950 | 0.7155 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.25 | 0.25 | 0.7816 | 0.7918 | 0.7158 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.5 | 0.5 | 0.7761 | 0.7868 | 0.7055 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.75 | 0.75 | 0.7699 | 0.7805 | 0.7005 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=1.0 | 1.0 | 0.7629 | 0.7741 | 0.7031 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=val_selected | 0.5 | 0.7795 | 0.7862 | 0.7122 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=0.0 | 0.0 | 0.7857 | 0.7950 | 0.7155 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=0.25 | 0.25 | 0.8238 | 0.8370 | 0.7292 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=0.5 | 0.5 | 0.8411 | 0.8571 | 0.7577 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=0.75 | 0.75 | 0.8439 | 0.8606 | 0.7419 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=1.0 | 1.0 | 0.8411 | 0.8589 | 0.7424 | — | 1410 |
| B1 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=val_selected | 0.8571 | 0.8370 | 0.8565 | 0.7424 | — | 1410 |
| B2 | quasileak | residual_identity_proj | REG | NA | W | gamma=0.0 | — | 0.6858 | 0.6858 | 0.6283 | 0.5071 | 1772 |
| B2 | quasileak | residual_identity_proj | REG | NA | W | gamma=0.1 | — | 0.8331 | 0.8082 | 0.7430 | 0.8530 | 1772 |
| B2 | quasileak | residual_identity_proj | REG | NA | W | gamma=0.25 | — | 0.8851 | 0.8747 | 0.8246 | 0.9064 | 1772 |
| B2 | quasileak | residual_identity_proj | REG | NA | W | gamma=0.5 | — | 0.9130 | 0.8610 | 0.8423 | 0.9363 | 1772 |
| B2 | quasileak | residual_identity_proj | REG | NA | W | gamma=1.0 | — | 0.9211 | 0.8983 | 0.8576 | 0.9371 | 1772 |
| B2 | quasileak | residual_identity_proj | REG | NA | A | gamma=0.0 | — | 0.6858 | 0.6858 | 0.6283 | 0.5071 | 1772 |
| B2 | quasileak | residual_identity_proj | REG | NA | A | gamma=0.1 | — | 0.9591 | 0.9347 | 0.9045 | 0.9765 | 1772 |
| B2 | quasileak | residual_identity_proj | REG | NA | A | gamma=0.25 | — | 0.9663 | 0.9474 | 0.9183 | 0.9803 | 1772 |
| B2 | quasileak | residual_identity_proj | REG | NA | A | gamma=0.5 | — | 0.9696 | 0.9533 | 0.9301 | 0.9812 | 1772 |
| B2 | quasileak | residual_identity_proj | REG | NA | A | gamma=1.0 | — | 0.9695 | 0.9527 | 0.9280 | 0.9811 | 1772 |
| B2 | quasileak | residual_identity_proj | U-DOC | NA | W | gamma=0.0 | — | 0.6833 | 0.6846 | 0.6270 | 0.5052 | 1772 |
| B2 | quasileak | residual_identity_proj | U-DOC | NA | W | gamma=0.1 | — | 0.5679 | 0.5693 | 0.5545 | 0.4425 | 1772 |
| B2 | quasileak | residual_identity_proj | U-DOC | NA | W | gamma=0.25 | — | 0.5532 | 0.5592 | 0.5348 | 0.4408 | 1772 |
| B2 | quasileak | residual_identity_proj | U-DOC | NA | W | gamma=0.5 | — | 0.5262 | 0.5307 | 0.5207 | 0.4322 | 1772 |
| B2 | quasileak | residual_identity_proj | U-DOC | NA | W | gamma=1.0 | — | 0.4951 | 0.4994 | 0.4813 | 0.4638 | 1772 |
| B2 | quasileak | residual_identity_proj | U-DOC | NA | A | gamma=0.0 | — | 0.6825 | 0.6846 | 0.6270 | 0.5047 | 1772 |
| B2 | quasileak | residual_identity_proj | U-DOC | NA | A | gamma=0.1 | — | 0.5387 | 0.5436 | 0.5218 | 0.0716 | 1772 |
| B2 | quasileak | residual_identity_proj | U-DOC | NA | A | gamma=0.25 | — | 0.5398 | 0.5492 | 0.5270 | 0.0846 | 1772 |
| B2 | quasileak | residual_identity_proj | U-DOC | NA | A | gamma=0.5 | — | 0.5388 | 0.5383 | 0.5232 | 0.1576 | 1772 |
| B2 | quasileak | residual_identity_proj | U-DOC | NA | A | gamma=1.0 | — | 0.5564 | 0.5483 | 0.5338 | 0.2453 | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=0.0 | 0.0 | 0.6858 | 0.6858 | 0.6213 | — | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=0.25 | 0.25 | 0.8925 | 0.8925 | 0.8060 | — | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=0.5 | 0.5 | 0.9669 | 0.9669 | 0.9205 | — | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=0.75 | 0.75 | 0.9789 | 0.9789 | 0.9452 | — | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=1.0 | 1.0 | 0.9806 | 0.9806 | 0.9461 | — | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_256_sep_A | A | beta=val_selected | 1.0 | 0.9806 | 0.9806 | 0.9461 | — | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=0.0 | 0.0 | 0.6858 | 0.6858 | 0.6213 | — | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=0.25 | 0.25 | 0.9019 | 0.9019 | 0.8014 | — | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=0.5 | 0.5 | 0.9750 | 0.9750 | 0.9398 | — | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=0.75 | 0.75 | 0.9816 | 0.9816 | 0.9519 | — | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=1.0 | 1.0 | 0.9829 | 0.9829 | 0.9508 | — | 1772 |
| B2 | quasileak | late_score_fusion | REG | F3_full_A | A | beta=val_selected | 1.0 | 0.9829 | 0.9829 | 0.9508 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.0 | 0.0 | 0.6826 | 0.6846 | 0.6270 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.25 | 0.25 | 0.6364 | 0.6349 | 0.5858 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.5 | 0.5 | 0.5910 | 0.5885 | 0.5455 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.75 | 0.75 | 0.5572 | 0.5561 | 0.5174 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=1.0 | 1.0 | 0.5317 | 0.5314 | 0.4935 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=val_selected | 1.0 | 0.5317 | 0.5314 | 0.4935 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=0.0 | 0.0 | 0.6826 | 0.6846 | 0.6270 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=0.25 | 0.25 | 0.6122 | 0.6120 | 0.5577 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=0.5 | 0.5 | 0.5529 | 0.5538 | 0.4999 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=0.75 | 0.75 | 0.5213 | 0.5229 | 0.4893 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=1.0 | 1.0 | 0.4907 | 0.4934 | 0.4818 | — | 1772 |
| B2 | quasileak | late_score_fusion | U-DOC | F3_full_A | A | beta=val_selected | 1.0 | 0.4907 | 0.4934 | 0.4818 | — | 1772 |
| B2 | privasis | residual_identity_proj | REG | NA | W | gamma=0.0 | — | 0.7918 | 0.7942 | 0.7340 | 0.5459 | 1410 |
| B2 | privasis | residual_identity_proj | REG | NA | W | gamma=0.1 | — | 0.8617 | 0.8600 | 0.7922 | 0.6889 | 1410 |
| B2 | privasis | residual_identity_proj | REG | NA | W | gamma=0.25 | — | 0.8616 | 0.8574 | 0.7902 | 0.6872 | 1410 |
| B2 | privasis | residual_identity_proj | REG | NA | W | gamma=0.5 | — | 0.8607 | 0.8567 | 0.7922 | 0.6909 | 1410 |
| B2 | privasis | residual_identity_proj | REG | NA | W | gamma=1.0 | — | 0.8577 | 0.8534 | 0.7900 | 0.6887 | 1410 |
| B2 | privasis | residual_identity_proj | REG | NA | A | gamma=0.0 | — | 0.7906 | 0.7931 | 0.7218 | 0.5449 | 1410 |
| B2 | privasis | residual_identity_proj | REG | NA | A | gamma=0.1 | — | 0.8483 | 0.8402 | 0.7739 | 0.7042 | 1410 |
| B2 | privasis | residual_identity_proj | REG | NA | A | gamma=0.25 | — | 0.8529 | 0.8452 | 0.7666 | 0.7146 | 1410 |
| B2 | privasis | residual_identity_proj | REG | NA | A | gamma=0.5 | — | 0.8547 | 0.8462 | 0.7722 | 0.7286 | 1410 |
| B2 | privasis | residual_identity_proj | REG | NA | A | gamma=1.0 | — | 0.8556 | 0.8487 | 0.7732 | 0.7303 | 1410 |
| B2 | privasis | residual_identity_proj | U-DOC | NA | W | gamma=0.0 | — | 0.7918 | 0.7970 | 0.7237 | 0.5472 | 1410 |
| B2 | privasis | residual_identity_proj | U-DOC | NA | W | gamma=0.1 | — | 0.7912 | 0.7919 | 0.7297 | 0.5598 | 1410 |
| B2 | privasis | residual_identity_proj | U-DOC | NA | W | gamma=0.25 | — | 0.7874 | 0.7882 | 0.7186 | 0.5699 | 1410 |
| B2 | privasis | residual_identity_proj | U-DOC | NA | W | gamma=0.5 | — | 0.7898 | 0.7909 | 0.7187 | 0.5706 | 1410 |
| B2 | privasis | residual_identity_proj | U-DOC | NA | W | gamma=1.0 | — | 0.7829 | 0.7837 | 0.7125 | 0.5684 | 1410 |
| B2 | privasis | residual_identity_proj | U-DOC | NA | A | gamma=0.0 | — | 0.7914 | 0.7960 | 0.7209 | 0.5451 | 1410 |
| B2 | privasis | residual_identity_proj | U-DOC | NA | A | gamma=0.1 | — | 0.7991 | 0.8067 | 0.7128 | 0.5980 | 1410 |
| B2 | privasis | residual_identity_proj | U-DOC | NA | A | gamma=0.25 | — | 0.8118 | 0.8152 | 0.7285 | 0.6157 | 1410 |
| B2 | privasis | residual_identity_proj | U-DOC | NA | A | gamma=0.5 | — | 0.8116 | 0.8132 | 0.7334 | 0.6170 | 1410 |
| B2 | privasis | residual_identity_proj | U-DOC | NA | A | gamma=1.0 | — | 0.8132 | 0.8160 | 0.7329 | 0.6264 | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=0.0 | 0.0 | 0.7918 | 0.7942 | 0.7340 | — | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=0.25 | 0.25 | 0.8017 | 0.8002 | 0.7321 | — | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=0.5 | 0.5 | 0.8083 | 0.8069 | 0.7363 | — | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=0.75 | 0.75 | 0.8100 | 0.8071 | 0.7299 | — | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=1.0 | 1.0 | 0.8076 | 0.8033 | 0.7298 | — | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_256_sep_A | A | beta=val_selected | 0.3 | 0.8014 | 0.8020 | 0.7397 | — | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_full_A | A | beta=0.0 | 0.0 | 0.7918 | 0.7942 | 0.7340 | — | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_full_A | A | beta=0.25 | 0.25 | 0.8761 | 0.8756 | 0.7824 | — | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_full_A | A | beta=0.5 | 0.5 | 0.9080 | 0.9067 | 0.8250 | — | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_full_A | A | beta=0.75 | 0.75 | 0.9158 | 0.9150 | 0.8337 | — | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_full_A | A | beta=1.0 | 1.0 | 0.9163 | 0.9159 | 0.8298 | — | 1410 |
| B2 | privasis | late_score_fusion | REG | F3_full_A | A | beta=val_selected | 0.8 | 0.9105 | 0.9114 | 0.8332 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.0 | 0.0 | 0.7917 | 0.7969 | 0.7231 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.25 | 0.25 | 0.7900 | 0.7977 | 0.7148 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.5 | 0.5 | 0.7867 | 0.7972 | 0.7108 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=0.75 | 0.75 | 0.7795 | 0.7906 | 0.7142 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=1.0 | 1.0 | 0.7705 | 0.7806 | 0.6974 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_256_sep_A | A | beta=val_selected | 0.3929 | 0.7848 | 0.7953 | 0.7240 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=0.0 | 0.0 | 0.7917 | 0.7969 | 0.7231 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=0.25 | 0.25 | 0.8289 | 0.8343 | 0.7571 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=0.5 | 0.5 | 0.8428 | 0.8498 | 0.7658 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=0.75 | 0.75 | 0.8417 | 0.8486 | 0.7581 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=1.0 | 1.0 | 0.8345 | 0.8419 | 0.7425 | — | 1410 |
| B2 | privasis | late_score_fusion | U-DOC | F3_full_A | A | beta=val_selected | 0.7857 | 0.8383 | 0.8464 | 0.7457 | — | 1410 |

## T12. Resource Usage, Artifact Index, Checksums and Run/GPU-Release Status
### T12a. Compute and GPU Resource Usage
| Stage | BB | GPU | Elapsed (s) | GPU-Hours | Peak VRAM (GB) | Fwd | Tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| feature_extraction | B1 | NVIDIA L40S 48GB | 1584.04 | 0.44001 | 11.797 | 13698 | 20808874 |
| E1 | B1 | NVIDIA L40S 48GB | 3331.79 | 0.9255 | 2.264 | — | — |
| E2 | B1 | NVIDIA L40S 48GB | 2001.72 | 0.55603 | 1.877 | — | — |
| E3 | B1 | NVIDIA L40S 48GB | 187.62 | 0.05212 | 1.704 | — | — |
| E4 | B1 | NVIDIA L40S 48GB | 136.57 | 0.03794 | 8.965 | 2300 | — |
| E5 | B1 | NVIDIA L40S 48GB | 530.1 | 0.14725 | 2.807 | — | — |
| feature_extraction | B2 | NVIDIA L40S 48GB | 2407.23 | 0.66868 | 19.691 | 13698 | 20153001 |
| E1 | B2 | NVIDIA L40S 48GB | 3739.62 | 1.03878 | 3.613 | — | — |
| E2 | B2 | NVIDIA L40S 48GB | 2767.06 | 0.76863 | 2.992 | — | — |
| E3 | B2 | NVIDIA L40S 48GB | 239.93 | 0.06665 | 2.715 | — | — |
| E4 | B2 | NVIDIA L40S 48GB | 208.41 | 0.05789 | 16.374 | 2300 | — |
| E5 | B2 | NVIDIA L40S 48GB | 659.43 | 0.18317 | 4.483 | — | — |

### T12b. Run and Resource-Release Status
| Component | Status |
| --- | --- |
| week | 21 |
| E0_audit | COMPLETED |
| E1_1_compression | COMPLETED |
| E1_2_pooling | COMPLETED |
| E1_3_readout | COMPLETED |
| E1_4_layout | COMPLETED |
| E2_1_transfer_regimes | COMPLETED |
| E2_2_predictive_arms | COMPLETED |
| E2_3_diagnostics | COMPLETED |
| E2_4_oracle_factorial | COMPLETED |
| E3_1_alignment | COMPLETED |
| E3_2_displacement | COMPLETED |
| E3_3_selectivity | COMPLETED |
| E3_4_direction_transfer | COMPLETED |
| E4_optional_patching | COMPLETED |
| E5_optional_extensions | COMPLETED |
| bootstrap_deltas | COMPLETED |
| gpu_release_status | RELEASED_VERIFIED_POD_NOT_FOUND_0_GPUS_HELD |
| total_gpu_hours | 4.94265 |

### T12c. Artifact Index and Checksums
| Path | Bytes | SHA256[:16] |
| --- | --- | --- |
| reports/week21_data/asset_inventory.json | 5203 | fbc346a13048c42f |
| reports/week21_data/bootstrap_deltas.csv | 128075 | 9c424ebd0a986e2d |
| reports/week21_data/compression_metrics.csv | 85194 | 909224da170610f8 |
| reports/week21_data/counterfactual_alignment.csv | 4020 | bf95645f1328d492 |
| reports/week21_data/counterfactual_manifest.jsonl | 1489067 | 80035cb8b1685bac |
| reports/week21_data/direction_transfer.csv | 15812 | 03bf6805b0c4e2b0 |
| reports/week21_data/e4_patching_metrics.csv | 12526 | a9fc1774f2069d34 |
| reports/week21_data/e5_extension_metrics.csv | 105787 | 48b054ad6bbc8653 |
| reports/week21_data/family_probe_metrics.csv | 3858 | 3bea0db5510409f8 |
| reports/week21_data/figures/fig1_auroc_vs_width.png | 214290 | b0a18899541c2212 |
| reports/week21_data/figures/fig2_pooling_token_readout.png | 146109 | 1ce403df0b2dc44c |
| reports/week21_data/figures/fig3_transfer_per_fold.png | 255229 | dcd19952c13505ac |
| reports/week21_data/figures/fig4_layerwise_displacement.png | 420466 | dfc8609d551421b4 |
| reports/week21_data/figures/fig5_cf_score_drift.png | 172187 | cd0f6ee4a876968e |
| reports/week21_data/figures/fig6_e4_patching.png | 336661 | c40e1281e8c6dfc4 |
| reports/week21_data/figures/plot_data.json | 35358 | 2270ae7459e7a424 |
| reports/week21_data/layout_metrics.csv | 62844 | dab74bcf75563d2f |
| reports/week21_data/layout_spec.json | 3814 | 53d4f672a313bdb3 |
| reports/week21_data/oracle_factorial_metrics.csv | 93229 | f97afb57829842ff |
| reports/week21_data/pair_geometry.csv | 11816 | fdda8e6cf333fee8 |
| reports/week21_data/pooling_metrics.csv | 190484 | 636bec00f8fa00fd |
| reports/week21_data/prediction_manifest.json | 223107 | 8e8d026634d6df18 |
| reports/week21_data/readout_metrics.csv | 106036 | 588bc9179c725cf3 |
| reports/week21_data/reproduction_audit.json | 6686 | ff53c0edc286eff5 |
| reports/week21_data/resource_metrics.csv | 716 | d956fbfd06a18c60 |
| reports/week21_data/rule_ranking_strata.csv | 80894 | cd18b191d5f69cf3 |
| reports/week21_data/scope_audit.jsonl | 791486 | f1d064c54e195a5b |
| reports/week21_data/scorepath_audit.jsonl | 17506 | ca43350c08ba1b8a |
| reports/week21_data/selectivity_metrics.csv | 39837 | 555ed80e103cd260 |
| reports/week21_data/shortcut_controls.csv | 67604 | 0245599f530fe70a |
| reports/week21_data/smoke_tests.json | 2950 | 10e0ade55d8909a7 |
| reports/week21_data/split_manifest.json | 5763 | 4cdc7ca7852cc18f |
| reports/week21_data/state_displacement.csv | 147087 | 765308a6f5f490d2 |
| reports/week21_data/training_support.csv | 8727 | 9f0d40e8d5e0e30d |
| reports/week21_data/transfer_fold_manifest.json | 11196 | e5bf4551a2145c5a |
| reports/week21_data/transfer_metrics.csv | 2681880 | cffb696bbe15adc9 |
| reports/week21_data/truncation_coverage.csv | 490 | f851a96d826a7bfe |
| reports/week21_data/w21_feature_manifest.json | 1089 | da069e0cdf00d060 |
