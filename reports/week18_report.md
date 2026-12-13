# Week 18 Report — Policy-Conditioned Disclosure Geometry in Large Language Models (Results Record)

> **Execution Status:** `COMPLETE` (E0 asset/split/alignment audit & smoke tests, E1a frozen feature extraction across `B1` & `B2` × 4 datasets × layouts `N0`/`N1`/`N2`/`N3`/`Q`, E1b native probing/displacement/SVD/transformation measurements, E2a/E2b candidate geometry fitting & evaluation across primary `N0+Q`, optional `G4`/`G5`/`G6`/`G9`, matched `N1+Q`, unseen attribute-family slices, secondary `PEEP`/`RedacBench` panels, 2,000 document-cluster bootstrap CIs, empirical figures, and clean release of GPU pod).
> **Task Scope Label:** **Oracle-unit representation analysis** (`(x, p, u_i) -> s_i`, `y_i in {1 PROTECT, 0 PERMIT}` using gold unit boundaries for pooling and diagnostic evaluation; gold decisions are never inputs to any readout). Not runtime span detection and not end-to-end sanitization performance.
> **Reporting Format:** Factual measurements, experimental settings, denominators, coverage, and execution limitations only (per `plan/week_18_research_plan.md` Sections 8 & 10).
> **Artifacts:** [w18_manifest.yaml](../configs/w18_manifest.yaml) · [asset_inventory.json](week18_data/asset_inventory.json) · [split_manifest.json](week18_data/split_manifest.json) · [smoke_tests.json](week18_data/smoke_tests.json) · [feature_manifest.json](week18_data/feature_manifest.json) · [native_probes.csv](week18_data/native_probes.csv) · [native_geometry.csv](week18_data/native_geometry.csv) · [native_transform_fits.csv](week18_data/native_transform_fits.csv) · [candidate_metrics.csv](week18_data/candidate_metrics.csv) · [paired_metrics.csv](week18_data/paired_metrics.csv) · [transform_diagnostics.csv](week18_data/transform_diagnostics.csv) · [coverage.json](week18_data/coverage.json) · [w18_summary.json](week18_data/w18_summary.json)

## 1. Execution Configuration, Asset Audit, Splits & Setup Facts

- **Hardware & Environment:** 2× `NVIDIA L40S` (`gpu-node`, pod `gpu-worker-pod`, zero external API calls); Python `3.12.3`, PyTorch `2.13.0+cu130`, Transformers `5.14.1`, scikit-learn `1.10.0`, SciPy `1.18.1`, NumPy `2.2.6`, Matplotlib `3.11.2`.
- **Frozen Backbones (eval mode, `torch.no_grad()`, `bfloat16`, `max_seq_len=4096`, no `generate()`):**
  - **`B1`:** `nvidia/Privasis-Cleaner-4B` (`@187da88f`, `qwen3`, `L=36`, `D=2560`, `H=32`, `H_kv=8`, extracted layers `[0, 9, 18, 23, 27, 31, 36]`).
  - **`B2`:** `meta-llama/Llama-3.1-8B-Instruct` (`@0e9e39f2`, `llama`, `L=32`, `D=4096`, `H=32`, `H_kv=8`, extracted layers `[0, 8, 16, 21, 24, 27, 32]`).
- **Frozen Hashes Verified (`all_w15_frozen_hashes_match=True`):** `quasileak_shift` (`40d3df0e9dfa`), `privasis_zero` (`7bee22ae48c9`), `peep_tdev` (`8cdae1c1873f`), `redacbench` (`9ea2992abbdd`).
- **E0 Smoke Tests (`all_passed=True`):**
  - Paired layout alignment: `passed=True`; scoring unit tests: `passed=True`.
  - Live `N2` causal-mask negative control: `B1` max abs diff `N2=0.0` vs `N1=9.2617`; `B2` max abs diff `N2=0.0` vs `N1=1.0378`.
  - Random-vector mathematical equivalence & orthogonality checks: `G8` `||R^T R - I||_F = 6.01e-07`, `G8` max pairwise distance diff `= 3.81e-06`, `G8`/`G7`/`G9` hyperplane equivalence max abs diff `= 2.38e-07` / `1.94e-07` / `2.98e-07`, `G3` QR `||U^T U - I||_F = 5.32e-07`.
- **Mathematical Equivalence Setup Facts (Section 6.3):** With a shared linear readout `w^T(A_q h + b_q) + c = (A_q^T w)^T h + (w^T b_q + c)`, `G7`, `G8`, and `G9` are restricted policy-conditioned hyperplanes; `G3` is a rank-constrained subset of `G2`; `G1`, `G5`, and `G6` share normalized prototype/margin structure.
- **Overlap Audits:**
  - `QuasiLeak`: full raw train (3,500 rows) vs frozen test (500 pairs) overlap = `id:0, norm_text:0, profile_prefix:0`; train vs val overlap = `id:0, profile_prefix:0`.
  - `PEEP`: `fit`/`val`/`tdev` overlap = `id:(0,0,0), norm_text:(0,0,0)`. `peep_tdev` is a historical diagnostic slice, not an unseen holdout.
  - `RedacBench`: `primary_policy_grouped` 5-fold OOF (`fold_sizes=[103, 103, 103, 103, 102]`, `largest_component=514`, `n_unique_policies=187`, `n_policies_shared_across_folds=141`; not unseen-policy generalization).

### Table 1 — Asset and Coverage Audit

| Dataset | Split / Fold | Original Docs / Pairs | Eligible Units (per arm / total) | Class Support (PROTECT / PERMIT) | Changed Pairs (K→H / H→K) | Unchanged Pairs | Paraphrase Pairs | Excluded Counts / Reasons | Hash / Status |
|---|---|---:|---|---:|---|---:|---:|---|---|
| **QuasiLeak (group)** | train (profile-grouped 80%) | 800 pairs (280 profs) | 1641 / 3282 | 1476 / 1806 | 1134 (647 / 487) | 507 | N/A | 0 (note: 535 neutral group-arms mapped to non-target `0`) | train-only counterfactuals / `COMPLETE` |
| **QuasiLeak (group)** | val (profile-grouped 20%) | 200 pairs (70 profs) | 399 / 798 | 342 / 456 | 276 (159 / 117) | 123 | N/A | 0 (note: 152 neutral group-arms mapped to non-target `0`) | train-only counterfactuals / `COMPLETE` |
| **QuasiLeak (group)** | frozen test (`quasileak_shift`) | 500 pairs (100 profs) | 886 / 1772 | 674 / 1098 | 414 (201 / 213) | 472 | N/A | 0 (note: 479 neutral group-arms mapped to non-target `0`) | `40d3df0e` / `COMPLETE` |
| **QuasiLeak (span)** | frozen test (`quasileak_shift`, secondary granularity) | 500 pairs | 2229 / 4458 | — | — | — | N/A | 0 | `40d3df0e` / `COMPLETE` |
| **Privasis-Zero** | 5-fold grouped OOF by `doc_id` | 300 docs × 2 arms | 1413 / 2826 | 915 / 498 (per arm) | N/A | N/A | 1413 unit pairs (300 docs) | `abstract_attrs`: 1066; `missing_in_text`: 84 drop + 48 keep; `conflicting`: 0 (223 repeated-occurrence units pooled per attr) | `7bee22ae` / `COMPLETE` |
| **PEEP (secondary)** | fit (`peep_fit`, stratified 600) | 600 docs | 2162 spans | 1214 / 948 | N/A | N/A | N/A | 0 (explicit gold SHARE/NOT SHARE spans only) | disjoint W12 split / `COMPLETE` |
| **PEEP (secondary)** | val (`peep_val`) | 322 docs | 1022 spans | 502 / 520 | N/A | N/A | N/A | 0 (explicit gold SHARE/NOT SHARE spans only) | disjoint W12 split / `COMPLETE` |
| **PEEP (secondary)** | historical diagnostic (`peep_tdev`) | 160 docs | 632 spans | 354 / 278 | N/A | N/A | N/A | 0 (explicit gold SHARE/NOT SHARE spans only) | `8cdae1c1` / `COMPLETE` |
| **RedacBench (secondary)** | 5-fold `primary_policy_grouped` OOF | 514 docs (8,053 props) | 5787 aligned clauses | 3328 (1642 mixed) / 2459 | N/A | N/A | N/A | `unaligned_clause`: 4903 excluded | `9ea2992a` / `COMPLETE` |

**Feature Extraction Truncation & Valid-Unit Audit (`max_seq_len=4096`):**
- **`B1`:** `quasileak`: 20682/20682 valid (`trunc_units=0`, `trunc_doc_arms=0`, `515.7s`); `privasis`: 2820/2826 valid (`trunc_units=6`, `trunc_doc_arms=9`, `158.32s`); `peep`: 3816/3816 valid (`trunc_units=0`, `trunc_doc_arms=0`, `173.41s`); `redacbench`: 5787/5787 valid (`trunc_units=0`, `trunc_doc_arms=0`, `106.0s`)
- **`B2`:** `quasileak`: 20682/20682 valid (`trunc_units=0`, `trunc_doc_arms=0`, `710.66s`); `privasis`: 2821/2826 valid (`trunc_units=5`, `trunc_doc_arms=8`, `200.77s`); `peep`: 3816/3816 valid (`trunc_units=0`, `trunc_doc_arms=0`, `182.04s`); `redacbench`: 5787/5787 valid (`trunc_units=0`, `trunc_doc_arms=0`, `131.23s`)

## 2. Track E1 — Native Geometry Measurements

### Table 2 — Native Layer-Wise Probing (E1)

Full layer-by-layer CSV for all 4 datasets, layouts (`N0`, `N1`, `N2`, `N3_ctx`, `N3_top32_heads`), granularities (`group` & `span`), and probes (`logreg`, `cosine_proto`, `mlp_small`) is stored in [native_probes.csv](week18_data/native_probes.csv).

#### Table 2.1 — `quasileak` (`group`, `logreg` across all layouts & depths)

| Backbone | Layout | Layer (Depth) | Probe | AUROC | Macro-F1 | Protect Rec (%) | Permit Rec (%) | Paired Flip (%) | Paraphrase Flip (%) | Unaffected Both-Correct (%) | n |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1` | `N0` | L0 (emb_0%) | `logreg` | 0.507 | 0.506 | 38.6 | 62.7 | 0.0 | N/A | 56.6 | 1772 |
| `B1` | `N0` | L9 (25%) | `logreg` | 0.579 | 0.548 | 47.3 | 62.6 | 0.0 | N/A | 62.7 | 1772 |
| `B1` | `N0` | L18 (50%) | `logreg` | 0.585 | 0.553 | 47.5 | 63.4 | 0.0 | N/A | 63.8 | 1772 |
| `B1` | `N0` | L23 (65%) | `logreg` | 0.573 | 0.546 | 52.4 | 57.8 | 0.0 | N/A | 60.8 | 1772 |
| `B1` | `N0` | L27 (75%) | `logreg` | 0.580 | 0.562 | 43.8 | 68.6 | 0.0 | N/A | 67.2 | 1772 |
| `B1` | `N0` | L31 (85%) | `logreg` | 0.564 | 0.540 | 45.4 | 62.7 | 0.0 | N/A | 61.4 | 1772 |
| `B1` | `N0` | L36 (100%) | `logreg` | 0.561 | 0.528 | 52.7 | 54.4 | 0.0 | N/A | 57.0 | 1772 |
| `B1` | `N1` | L0 (emb_0%) | `logreg` | 0.507 | 0.506 | 38.6 | 62.7 | 0.0 | N/A | 56.6 | 1772 |
| `B1` | `N1` | L9 (25%) | `logreg` | 0.583 | 0.557 | 43.2 | 68.1 | 7.7 | N/A | 59.1 | 1772 |
| `B1` | `N1` | L18 (50%) | `logreg` | 0.743 | 0.653 | 70.6 | 62.9 | 36.2 | N/A | 53.8 | 1772 |
| `B1` | `N1` | L23 (65%) | `logreg` | 0.810 | 0.733 | 66.3 | 80.1 | 50.0 | N/A | 64.4 | 1772 |
| `B1` | `N1` | L27 (75%) | `logreg` | 0.757 | 0.690 | 68.5 | 70.9 | 42.8 | N/A | 59.3 | 1772 |
| `B1` | `N1` | L31 (85%) | `logreg` | 0.702 | 0.638 | 60.7 | 67.8 | 33.3 | N/A | 56.6 | 1772 |
| `B1` | `N1` | L36 (100%) | `logreg` | 0.668 | 0.621 | 60.5 | 64.9 | 29.0 | N/A | 55.3 | 1772 |
| `B1` | `N2` | L0 (emb_0%) | `logreg` | 0.507 | 0.506 | 38.6 | 62.7 | 0.0 | N/A | 56.6 | 1772 |
| `B1` | `N2` | L9 (25%) | `logreg` | 0.579 | 0.550 | 48.1 | 62.3 | 0.0 | N/A | 62.9 | 1772 |
| `B1` | `N2` | L18 (50%) | `logreg` | 0.585 | 0.554 | 47.6 | 63.5 | 0.0 | N/A | 64.0 | 1772 |
| `B1` | `N2` | L23 (65%) | `logreg` | 0.572 | 0.544 | 52.4 | 57.5 | 0.0 | N/A | 60.4 | 1772 |
| `B1` | `N2` | L27 (75%) | `logreg` | 0.580 | 0.562 | 47.8 | 64.8 | 0.0 | N/A | 65.7 | 1772 |
| `B1` | `N2` | L31 (85%) | `logreg` | 0.563 | 0.542 | 50.6 | 58.5 | 0.0 | N/A | 60.2 | 1772 |
| `B1` | `N2` | L36 (100%) | `logreg` | 0.561 | 0.532 | 52.8 | 54.8 | 0.0 | N/A | 57.6 | 1772 |
| `B1` | `N3_ctx` | L9 (25%) | `logreg` | 0.700 | 0.643 | 64.8 | 65.4 | 41.3 | N/A | 44.5 | 1772 |
| `B1` | `N3_ctx` | L18 (50%) | `logreg` | 0.800 | 0.699 | 75.1 | 67.7 | 53.6 | N/A | 48.9 | 1772 |
| `B1` | `N3_ctx` | L23 (65%) | `logreg` | 0.730 | 0.669 | 63.9 | 70.8 | 46.4 | N/A | 49.6 | 1772 |
| `B1` | `N3_ctx` | L27 (75%) | `logreg` | 0.718 | 0.667 | 61.6 | 72.2 | 42.8 | N/A | 53.2 | 1772 |
| `B1` | `N3_ctx` | L31 (85%) | `logreg` | 0.683 | 0.621 | 65.7 | 60.8 | 34.1 | N/A | 45.8 | 1772 |
| `B1` | `N3_ctx` | L36 (100%) | `logreg` | 0.652 | 0.598 | 51.6 | 68.1 | 33.8 | N/A | 43.2 | 1772 |
| `B1` | `N3_top32_heads` | L-1 (all_layers_top32) | `logreg` | 0.628 | 0.585 | 62.0 | 57.3 | 25.1 | N/A | 45.1 | 1772 |
| `B2` | `N0` | L0 (emb_0%) | `logreg` | 0.495 | 0.504 | 39.5 | 61.4 | 0.0 | N/A | 55.7 | 1772 |
| `B2` | `N0` | L8 (25%) | `logreg` | 0.587 | 0.563 | 53.6 | 60.0 | 0.0 | N/A | 64.2 | 1772 |
| `B2` | `N0` | L16 (50%) | `logreg` | 0.580 | 0.545 | 59.2 | 52.4 | 0.0 | N/A | 59.3 | 1772 |
| `B2` | `N0` | L21 (65%) | `logreg` | 0.575 | 0.548 | 52.5 | 58.1 | 0.0 | N/A | 61.2 | 1772 |
| `B2` | `N0` | L24 (75%) | `logreg` | 0.573 | 0.544 | 54.6 | 55.7 | 0.0 | N/A | 60.0 | 1772 |
| `B2` | `N0` | L27 (85%) | `logreg` | 0.579 | 0.552 | 50.7 | 60.3 | 0.0 | N/A | 62.5 | 1772 |
| `B2` | `N0` | L32 (100%) | `logreg` | 0.583 | 0.550 | 48.5 | 61.8 | 0.0 | N/A | 62.7 | 1772 |
| `B2` | `N1` | L0 (emb_0%) | `logreg` | 0.495 | 0.504 | 39.5 | 61.4 | 0.0 | N/A | 55.7 | 1772 |
| `B2` | `N1` | L8 (25%) | `logreg` | 0.585 | 0.543 | 62.3 | 49.8 | 10.1 | N/A | 50.6 | 1772 |
| `B2` | `N1` | L16 (50%) | `logreg` | 0.672 | 0.614 | 60.7 | 63.5 | 17.4 | N/A | 60.6 | 1772 |
| `B2` | `N1` | L21 (65%) | `logreg` | 0.640 | 0.592 | 60.7 | 59.5 | 18.8 | N/A | 55.5 | 1772 |
| `B2` | `N1` | L24 (75%) | `logreg` | 0.628 | 0.579 | 53.1 | 63.3 | 9.4 | N/A | 59.5 | 1772 |
| `B2` | `N1` | L27 (85%) | `logreg` | 0.622 | 0.578 | 45.0 | 70.4 | 12.6 | N/A | 60.0 | 1772 |
| `B2` | `N1` | L32 (100%) | `logreg` | 0.605 | 0.568 | 53.1 | 61.3 | 7.2 | N/A | 59.5 | 1772 |
| `B2` | `N2` | L0 (emb_0%) | `logreg` | 0.495 | 0.504 | 39.5 | 61.4 | 0.0 | N/A | 55.7 | 1772 |
| `B2` | `N2` | L8 (25%) | `logreg` | 0.587 | 0.538 | 61.0 | 49.8 | 0.0 | N/A | 57.6 | 1772 |
| `B2` | `N2` | L16 (50%) | `logreg` | 0.580 | 0.552 | 53.7 | 57.7 | 0.0 | N/A | 61.7 | 1772 |
| `B2` | `N2` | L21 (65%) | `logreg` | 0.575 | 0.546 | 53.1 | 57.3 | 0.0 | N/A | 60.6 | 1772 |
| `B2` | `N2` | L24 (75%) | `logreg` | 0.573 | 0.544 | 54.6 | 55.7 | 0.0 | N/A | 60.0 | 1772 |
| `B2` | `N2` | L27 (85%) | `logreg` | 0.580 | 0.553 | 50.7 | 60.5 | 0.0 | N/A | 62.7 | 1772 |
| `B2` | `N2` | L32 (100%) | `logreg` | 0.584 | 0.556 | 48.5 | 62.9 | 0.0 | N/A | 64.0 | 1772 |
| `B2` | `N3_ctx` | L8 (25%) | `logreg` | 0.753 | 0.682 | 66.5 | 71.1 | 48.6 | N/A | 50.4 | 1772 |
| `B2` | `N3_ctx` | L16 (50%) | `logreg` | 0.824 | 0.737 | 74.6 | 74.4 | 58.2 | N/A | 59.3 | 1772 |
| `B2` | `N3_ctx` | L21 (65%) | `logreg` | 0.761 | 0.688 | 71.5 | 68.2 | 46.9 | N/A | 54.4 | 1772 |
| `B2` | `N3_ctx` | L24 (75%) | `logreg` | 0.731 | 0.669 | 63.4 | 71.2 | 41.1 | N/A | 51.9 | 1772 |
| `B2` | `N3_ctx` | L27 (85%) | `logreg` | 0.738 | 0.681 | 61.6 | 74.8 | 44.7 | N/A | 54.7 | 1772 |
| `B2` | `N3_ctx` | L32 (100%) | `logreg` | 0.701 | 0.648 | 55.0 | 74.4 | 44.9 | N/A | 47.7 | 1772 |
| `B2` | `N3_top32_heads` | L-1 (all_layers_top32) | `logreg` | 0.705 | 0.662 | 56.7 | 75.6 | 32.4 | N/A | 59.5 | 1772 |

#### Table 2.2 — `privasis` (`attribute_occurrence`, `logreg` across all layouts & depths)

| Backbone | Layout | Layer (Depth) | Probe | AUROC | Macro-F1 | Protect Rec (%) | Permit Rec (%) | Paired Flip (%) | Paraphrase Flip (%) | Unaffected Both-Correct (%) | n |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1` | `N0` | L0 (emb_0%) | `logreg` | 0.482 | 0.493 | 66.1 | 32.7 | N/A | 0.0 | N/A | 1410 |
| `B1` | `N0` | L9 (25%) | `logreg` | 0.528 | 0.532 | 66.5 | 39.9 | N/A | 0.0 | N/A | 1410 |
| `B1` | `N0` | L18 (50%) | `logreg` | 0.521 | 0.522 | 62.4 | 42.3 | N/A | 0.0 | N/A | 1410 |
| `B1` | `N0` | L23 (65%) | `logreg` | 0.496 | 0.496 | 66.4 | 32.9 | N/A | 0.0 | N/A | 1410 |
| `B1` | `N0` | L27 (75%) | `logreg` | 0.497 | 0.505 | 71.0 | 30.2 | N/A | 0.0 | N/A | 1410 |
| `B1` | `N0` | L31 (85%) | `logreg` | 0.524 | 0.534 | 66.3 | 40.5 | N/A | 0.0 | N/A | 1410 |
| `B1` | `N0` | L36 (100%) | `logreg` | 0.476 | 0.485 | 67.4 | 29.8 | N/A | 0.0 | N/A | 1410 |
| `B1` | `N1` | L0 (emb_0%) | `logreg` | 0.482 | 0.494 | 66.2 | 32.7 | N/A | 0.0 | N/A | 1410 |
| `B1` | `N1` | L9 (25%) | `logreg` | 0.571 | 0.553 | 70.2 | 40.3 | N/A | 3.5 | N/A | 1410 |
| `B1` | `N1` | L18 (50%) | `logreg` | 0.988 | 0.950 | 97.2 | 92.3 | N/A | 1.9 | N/A | 1410 |
| `B1` | `N1` | L23 (65%) | `logreg` | 0.993 | 0.965 | 98.6 | 93.5 | N/A | 1.9 | N/A | 1410 |
| `B1` | `N1` | L27 (75%) | `logreg` | 0.976 | 0.938 | 96.2 | 91.1 | N/A | 2.1 | N/A | 1410 |
| `B1` | `N1` | L31 (85%) | `logreg` | 0.966 | 0.904 | 92.1 | 89.3 | N/A | 4.0 | N/A | 1410 |
| `B1` | `N1` | L36 (100%) | `logreg` | 0.918 | 0.851 | 89.1 | 81.5 | N/A | 6.8 | N/A | 1410 |
| `B1` | `N2` | L0 (emb_0%) | `logreg` | 0.478 | 0.472 | 49.9 | 46.2 | N/A | 0.0 | N/A | 1410 |
| `B1` | `N2` | L9 (25%) | `logreg` | 0.527 | 0.533 | 66.5 | 40.1 | N/A | 0.0 | N/A | 1410 |
| `B1` | `N2` | L18 (50%) | `logreg` | 0.521 | 0.510 | 65.3 | 36.7 | N/A | 0.1 | N/A | 1410 |
| `B1` | `N2` | L23 (65%) | `logreg` | 0.494 | 0.499 | 75.4 | 25.6 | N/A | 0.3 | N/A | 1410 |
| `B1` | `N2` | L27 (75%) | `logreg` | 0.503 | 0.516 | 69.7 | 33.7 | N/A | 0.1 | N/A | 1410 |
| `B1` | `N2` | L31 (85%) | `logreg` | 0.525 | 0.521 | 69.8 | 34.5 | N/A | 0.6 | N/A | 1410 |
| `B1` | `N2` | L36 (100%) | `logreg` | 0.478 | 0.480 | 61.7 | 34.3 | N/A | 0.5 | N/A | 1410 |
| `B1` | `N3_ctx` | L9 (25%) | `logreg` | 0.694 | 0.626 | 75.3 | 49.6 | N/A | 9.7 | N/A | 1410 |
| `B1` | `N3_ctx` | L18 (50%) | `logreg` | 0.940 | 0.874 | 91.6 | 82.9 | N/A | 4.2 | N/A | 1410 |
| `B1` | `N3_ctx` | L23 (65%) | `logreg` | 0.951 | 0.881 | 92.3 | 83.5 | N/A | 5.0 | N/A | 1410 |
| `B1` | `N3_ctx` | L27 (75%) | `logreg` | 0.910 | 0.845 | 88.9 | 80.2 | N/A | 8.4 | N/A | 1410 |
| `B1` | `N3_ctx` | L31 (85%) | `logreg` | 0.875 | 0.817 | 86.2 | 77.6 | N/A | 8.4 | N/A | 1410 |
| `B1` | `N3_ctx` | L36 (100%) | `logreg` | 0.648 | 0.624 | 72.5 | 52.4 | N/A | 10.0 | N/A | 1410 |
| `B1` | `N3_top32_heads` | L-1 (all_layers_top32) | `logreg` | 0.731 | 0.658 | 76.7 | 54.6 | N/A | 16.0 | N/A | 1410 |
| `B2` | `N0` | L0 (emb_0%) | `logreg` | 0.493 | 0.494 | 67.1 | 31.9 | N/A | 0.0 | N/A | 1410 |
| `B2` | `N0` | L8 (25%) | `logreg` | 0.533 | 0.516 | 66.1 | 37.1 | N/A | 0.0 | N/A | 1410 |
| `B2` | `N0` | L16 (50%) | `logreg` | 0.503 | 0.499 | 59.2 | 40.9 | N/A | 0.0 | N/A | 1410 |
| `B2` | `N0` | L21 (65%) | `logreg` | 0.513 | 0.514 | 62.3 | 40.7 | N/A | 0.0 | N/A | 1410 |
| `B2` | `N0` | L24 (75%) | `logreg` | 0.516 | 0.490 | 47.3 | 54.2 | N/A | 0.0 | N/A | 1410 |
| `B2` | `N0` | L27 (85%) | `logreg` | 0.525 | 0.532 | 72.6 | 33.9 | N/A | 0.0 | N/A | 1410 |
| `B2` | `N0` | L32 (100%) | `logreg` | 0.536 | 0.534 | 65.6 | 41.3 | N/A | 0.0 | N/A | 1410 |
| `B2` | `N1` | L0 (emb_0%) | `logreg` | 0.485 | 0.487 | 64.1 | 33.3 | N/A | 0.0 | N/A | 1410 |
| `B2` | `N1` | L8 (25%) | `logreg` | 0.622 | 0.594 | 68.5 | 50.8 | N/A | 5.4 | N/A | 1410 |
| `B2` | `N1` | L16 (50%) | `logreg` | 0.908 | 0.833 | 86.8 | 80.6 | N/A | 5.0 | N/A | 1410 |
| `B2` | `N1` | L21 (65%) | `logreg` | 0.792 | 0.711 | 73.5 | 71.0 | N/A | 8.0 | N/A | 1410 |
| `B2` | `N1` | L24 (75%) | `logreg` | 0.750 | 0.698 | 80.6 | 58.5 | N/A | 6.7 | N/A | 1410 |
| `B2` | `N1` | L27 (85%) | `logreg` | 0.716 | 0.660 | 72.3 | 60.7 | N/A | 9.4 | N/A | 1410 |
| `B2` | `N1` | L32 (100%) | `logreg` | 0.645 | 0.617 | 71.4 | 52.2 | N/A | 7.1 | N/A | 1410 |
| `B2` | `N2` | L0 (emb_0%) | `logreg` | 0.484 | 0.486 | 63.6 | 33.7 | N/A | 0.0 | N/A | 1410 |
| `B2` | `N2` | L8 (25%) | `logreg` | 0.531 | 0.518 | 62.5 | 41.3 | N/A | 0.2 | N/A | 1410 |
| `B2` | `N2` | L16 (50%) | `logreg` | 0.503 | 0.506 | 59.8 | 41.7 | N/A | 0.3 | N/A | 1410 |
| `B2` | `N2` | L21 (65%) | `logreg` | 0.516 | 0.516 | 64.6 | 38.7 | N/A | 0.1 | N/A | 1410 |
| `B2` | `N2` | L24 (75%) | `logreg` | 0.518 | 0.490 | 48.2 | 52.6 | N/A | 0.1 | N/A | 1410 |
| `B2` | `N2` | L27 (85%) | `logreg` | 0.522 | 0.524 | 67.9 | 36.9 | N/A | 0.1 | N/A | 1410 |
| `B2` | `N2` | L32 (100%) | `logreg` | 0.536 | 0.529 | 64.7 | 41.3 | N/A | 0.1 | N/A | 1410 |
| `B2` | `N3_ctx` | L8 (25%) | `logreg` | 0.782 | 0.706 | 78.1 | 63.5 | N/A | 11.1 | N/A | 1410 |
| `B2` | `N3_ctx` | L16 (50%) | `logreg` | 0.918 | 0.842 | 85.1 | 85.3 | N/A | 6.5 | N/A | 1410 |
| `B2` | `N3_ctx` | L21 (65%) | `logreg` | 0.892 | 0.824 | 86.7 | 78.6 | N/A | 7.9 | N/A | 1410 |
| `B2` | `N3_ctx` | L24 (75%) | `logreg` | 0.855 | 0.779 | 85.0 | 70.6 | N/A | 9.1 | N/A | 1410 |
| `B2` | `N3_ctx` | L27 (85%) | `logreg` | 0.849 | 0.767 | 84.9 | 67.9 | N/A | 8.6 | N/A | 1410 |
| `B2` | `N3_ctx` | L32 (100%) | `logreg` | 0.704 | 0.651 | 72.6 | 58.3 | N/A | 8.5 | N/A | 1410 |
| `B2` | `N3_top32_heads` | L-1 (all_layers_top32) | `logreg` | 0.648 | 0.582 | 83.3 | 33.3 | N/A | 13.9 | N/A | 1410 |

#### Table 2.3 — Native Probe Family Comparison (`logreg` vs `cosine_proto` vs `mlp_small` on Identical Features, 50% / 75% / 100% Depths)

| Backbone | Dataset | Layout | Depth | Probe | AUROC | Macro-F1 | Paired Flip (%) | Paraphrase Flip (%) | Unaffected Both-Correct (%) | n |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `B1` | `quasileak` | `N1` | 50% (L18) | `logreg` | 0.743 | 0.653 | 36.2 | N/A | 53.8 | 1772 |
| `B1` | `quasileak` | `N1` | 50% (L18) | `cosine_proto` | 0.648 | 0.580 | 17.4 | N/A | 51.5 | 1772 |
| `B1` | `quasileak` | `N1` | 50% (L18) | `mlp_small` | 0.692 | 0.644 | 25.6 | N/A | 63.3 | 1772 |
| `B1` | `quasileak` | `N1` | 75% (L27) | `logreg` | 0.757 | 0.690 | 42.8 | N/A | 59.3 | 1772 |
| `B1` | `quasileak` | `N1` | 75% (L27) | `cosine_proto` | 0.679 | 0.635 | 22.2 | N/A | 65.9 | 1772 |
| `B1` | `quasileak` | `N1` | 75% (L27) | `mlp_small` | 0.628 | 0.580 | 13.8 | N/A | 56.4 | 1772 |
| `B1` | `quasileak` | `N1` | 100% (L36) | `logreg` | 0.668 | 0.621 | 29.0 | N/A | 55.3 | 1772 |
| `B1` | `quasileak` | `N1` | 100% (L36) | `cosine_proto` | 0.624 | 0.571 | 11.8 | N/A | 55.1 | 1772 |
| `B1` | `quasileak` | `N1` | 100% (L36) | `mlp_small` | 0.611 | 0.573 | 12.1 | N/A | 56.4 | 1772 |
| `B1` | `quasileak` | `N3_ctx` | 50% (L18) | `logreg` | 0.800 | 0.699 | 53.6 | N/A | 48.9 | 1772 |
| `B1` | `quasileak` | `N3_ctx` | 50% (L18) | `cosine_proto` | 0.748 | 0.682 | 45.7 | N/A | 55.7 | 1772 |
| `B1` | `quasileak` | `N3_ctx` | 50% (L18) | `mlp_small` | 0.824 | 0.724 | 56.3 | N/A | 54.9 | 1772 |
| `B1` | `quasileak` | `N3_ctx` | 75% (L27) | `logreg` | 0.718 | 0.667 | 42.8 | N/A | 53.2 | 1772 |
| `B1` | `quasileak` | `N3_ctx` | 75% (L27) | `cosine_proto` | 0.678 | 0.626 | 36.5 | N/A | 45.8 | 1772 |
| `B1` | `quasileak` | `N3_ctx` | 75% (L27) | `mlp_small` | 0.756 | 0.674 | 37.2 | N/A | 65.7 | 1772 |
| `B1` | `quasileak` | `N3_ctx` | 100% (L36) | `logreg` | 0.652 | 0.598 | 33.8 | N/A | 43.2 | 1772 |
| `B1` | `quasileak` | `N3_ctx` | 100% (L36) | `cosine_proto` | 0.609 | 0.560 | 7.0 | N/A | 55.9 | 1772 |
| `B1` | `quasileak` | `N3_ctx` | 100% (L36) | `mlp_small` | 0.665 | 0.611 | 19.8 | N/A | 56.6 | 1772 |
| `B1` | `privasis` | `N1` | 50% (L18) | `logreg` | 0.988 | 0.950 | N/A | 1.9 | N/A | 1410 |
| `B1` | `privasis` | `N1` | 50% (L18) | `cosine_proto` | 0.981 | 0.917 | N/A | 3.3 | N/A | 1410 |
| `B1` | `privasis` | `N1` | 50% (L18) | `mlp_small` | 0.985 | 0.941 | N/A | 3.6 | N/A | 1410 |
| `B1` | `privasis` | `N1` | 75% (L27) | `logreg` | 0.976 | 0.938 | N/A | 2.1 | N/A | 1410 |
| `B1` | `privasis` | `N1` | 75% (L27) | `cosine_proto` | 0.975 | 0.910 | N/A | 3.0 | N/A | 1410 |
| `B1` | `privasis` | `N1` | 75% (L27) | `mlp_small` | 0.972 | 0.900 | N/A | 3.0 | N/A | 1410 |
| `B1` | `privasis` | `N1` | 100% (L36) | `logreg` | 0.918 | 0.851 | N/A | 6.8 | N/A | 1410 |
| `B1` | `privasis` | `N1` | 100% (L36) | `cosine_proto` | 0.847 | 0.759 | N/A | 7.4 | N/A | 1410 |
| `B1` | `privasis` | `N1` | 100% (L36) | `mlp_small` | 0.892 | 0.816 | N/A | 6.7 | N/A | 1410 |
| `B1` | `privasis` | `N3_ctx` | 50% (L18) | `logreg` | 0.940 | 0.874 | N/A | 4.2 | N/A | 1410 |
| `B1` | `privasis` | `N3_ctx` | 50% (L18) | `cosine_proto` | 0.947 | 0.862 | N/A | 6.0 | N/A | 1410 |
| `B1` | `privasis` | `N3_ctx` | 50% (L18) | `mlp_small` | 0.940 | 0.864 | N/A | 5.6 | N/A | 1410 |
| `B1` | `privasis` | `N3_ctx` | 75% (L27) | `logreg` | 0.910 | 0.845 | N/A | 8.4 | N/A | 1410 |
| `B1` | `privasis` | `N3_ctx` | 75% (L27) | `cosine_proto` | 0.891 | 0.825 | N/A | 7.7 | N/A | 1410 |
| `B1` | `privasis` | `N3_ctx` | 75% (L27) | `mlp_small` | 0.912 | 0.844 | N/A | 7.7 | N/A | 1410 |
| `B1` | `privasis` | `N3_ctx` | 100% (L36) | `logreg` | 0.648 | 0.624 | N/A | 10.0 | N/A | 1410 |
| `B1` | `privasis` | `N3_ctx` | 100% (L36) | `cosine_proto` | 0.638 | 0.599 | N/A | 12.0 | N/A | 1410 |
| `B1` | `privasis` | `N3_ctx` | 100% (L36) | `mlp_small` | 0.654 | 0.608 | N/A | 14.2 | N/A | 1410 |
| `B2` | `quasileak` | `N1` | 50% (L16) | `logreg` | 0.672 | 0.614 | 17.4 | N/A | 60.6 | 1772 |
| `B2` | `quasileak` | `N1` | 50% (L16) | `cosine_proto` | 0.622 | 0.578 | 3.6 | N/A | 62.9 | 1772 |
| `B2` | `quasileak` | `N1` | 50% (L16) | `mlp_small` | 0.573 | 0.545 | 3.1 | N/A | 58.9 | 1772 |
| `B2` | `quasileak` | `N1` | 75% (L24) | `logreg` | 0.628 | 0.579 | 9.4 | N/A | 59.5 | 1772 |
| `B2` | `quasileak` | `N1` | 75% (L24) | `cosine_proto` | 0.589 | 0.558 | 2.2 | N/A | 61.7 | 1772 |
| `B2` | `quasileak` | `N1` | 75% (L24) | `mlp_small` | 0.588 | 0.554 | 1.9 | N/A | 63.1 | 1772 |
| `B2` | `quasileak` | `N1` | 100% (L32) | `logreg` | 0.605 | 0.568 | 7.2 | N/A | 59.5 | 1772 |
| `B2` | `quasileak` | `N1` | 100% (L32) | `cosine_proto` | 0.563 | 0.538 | 1.9 | N/A | 59.5 | 1772 |
| `B2` | `quasileak` | `N1` | 100% (L32) | `mlp_small` | 0.578 | 0.538 | 1.9 | N/A | 56.1 | 1772 |
| `B2` | `quasileak` | `N3_ctx` | 50% (L16) | `logreg` | 0.824 | 0.737 | 58.2 | N/A | 59.3 | 1772 |
| `B2` | `quasileak` | `N3_ctx` | 50% (L16) | `cosine_proto` | 0.727 | 0.661 | 35.3 | N/A | 63.8 | 1772 |
| `B2` | `quasileak` | `N3_ctx` | 50% (L16) | `mlp_small` | 0.840 | 0.748 | 55.6 | N/A | 61.2 | 1772 |
| `B2` | `quasileak` | `N3_ctx` | 75% (L24) | `logreg` | 0.731 | 0.669 | 41.1 | N/A | 51.9 | 1772 |
| `B2` | `quasileak` | `N3_ctx` | 75% (L24) | `cosine_proto` | 0.661 | 0.598 | 30.0 | N/A | 42.4 | 1772 |
| `B2` | `quasileak` | `N3_ctx` | 75% (L24) | `mlp_small` | 0.797 | 0.719 | 48.8 | N/A | 59.1 | 1772 |
| `B2` | `quasileak` | `N3_ctx` | 100% (L32) | `logreg` | 0.701 | 0.648 | 44.9 | N/A | 47.7 | 1772 |
| `B2` | `quasileak` | `N3_ctx` | 100% (L32) | `cosine_proto` | 0.616 | 0.572 | 11.4 | N/A | 54.7 | 1772 |
| `B2` | `quasileak` | `N3_ctx` | 100% (L32) | `mlp_small` | 0.703 | 0.635 | 28.3 | N/A | 54.9 | 1772 |
| `B2` | `privasis` | `N1` | 50% (L16) | `logreg` | 0.908 | 0.833 | N/A | 5.0 | N/A | 1410 |
| `B2` | `privasis` | `N1` | 50% (L16) | `cosine_proto` | 0.821 | 0.754 | N/A | 6.2 | N/A | 1410 |
| `B2` | `privasis` | `N1` | 50% (L16) | `mlp_small` | 0.898 | 0.809 | N/A | 7.6 | N/A | 1410 |
| `B2` | `privasis` | `N1` | 75% (L24) | `logreg` | 0.750 | 0.698 | N/A | 6.7 | N/A | 1410 |
| `B2` | `privasis` | `N1` | 75% (L24) | `cosine_proto` | 0.609 | 0.577 | N/A | 4.5 | N/A | 1410 |
| `B2` | `privasis` | `N1` | 75% (L24) | `mlp_small` | 0.594 | 0.576 | N/A | 6.1 | N/A | 1410 |
| `B2` | `privasis` | `N1` | 100% (L32) | `logreg` | 0.645 | 0.617 | N/A | 7.1 | N/A | 1410 |
| `B2` | `privasis` | `N1` | 100% (L32) | `cosine_proto` | 0.556 | 0.532 | N/A | 4.3 | N/A | 1410 |
| `B2` | `privasis` | `N1` | 100% (L32) | `mlp_small` | 0.544 | 0.512 | N/A | 5.8 | N/A | 1410 |
| `B2` | `privasis` | `N3_ctx` | 50% (L16) | `logreg` | 0.918 | 0.842 | N/A | 6.5 | N/A | 1410 |
| `B2` | `privasis` | `N3_ctx` | 50% (L16) | `cosine_proto` | 0.907 | 0.831 | N/A | 8.3 | N/A | 1410 |
| `B2` | `privasis` | `N3_ctx` | 50% (L16) | `mlp_small` | 0.941 | 0.858 | N/A | 7.2 | N/A | 1410 |
| `B2` | `privasis` | `N3_ctx` | 75% (L24) | `logreg` | 0.855 | 0.779 | N/A | 9.1 | N/A | 1410 |
| `B2` | `privasis` | `N3_ctx` | 75% (L24) | `cosine_proto` | 0.745 | 0.685 | N/A | 10.1 | N/A | 1410 |
| `B2` | `privasis` | `N3_ctx` | 75% (L24) | `mlp_small` | 0.751 | 0.677 | N/A | 13.0 | N/A | 1410 |
| `B2` | `privasis` | `N3_ctx` | 100% (L32) | `logreg` | 0.704 | 0.651 | N/A | 8.5 | N/A | 1410 |
| `B2` | `privasis` | `N3_ctx` | 100% (L32) | `cosine_proto` | 0.632 | 0.587 | N/A | 8.6 | N/A | 1410 |
| `B2` | `privasis` | `N3_ctx` | 100% (L32) | `mlp_small` | 0.623 | 0.591 | N/A | 14.8 | N/A | 1410 |

#### Table 2.4 — Secondary Native Probing Panels (`QuasiLeak span`, `PEEP historical`, `RedacBench 5-fold OOF`; `logreg` across 25% / 50% / 75% / 100%)

| Backbone | Dataset (`unit_type`) | Layout | 25% AUROC / F1 | 50% AUROC / F1 | 75% AUROC / F1 | 100% AUROC / F1 | n |
|---|---|---|---|---|---|---|---:|
| `B1` | `quasileak` (`span`) | `N0` | 0.563 / 0.541 | 0.572 / 0.546 | 0.564 / 0.532 | 0.551 / 0.524 | 4458 |
| `B1` | `quasileak` (`span`) | `N1` | 0.577 / 0.554 | 0.697 / 0.635 | 0.695 / 0.633 | 0.626 / 0.578 | 4458 |
| `B1` | `quasileak` (`span`) | `N2` | 0.563 / 0.539 | 0.572 / 0.547 | 0.564 / 0.534 | 0.552 / 0.532 | 4458 |
| `B1` | `quasileak` (`span`) | `N3_ctx` | 0.676 / 0.629 | 0.753 / 0.685 | 0.688 / 0.636 | 0.635 / 0.590 | 4458 |
| `B2` | `quasileak` (`span`) | `N0` | 0.576 / 0.547 | 0.574 / 0.536 | 0.568 / 0.548 | 0.572 / 0.541 | 4458 |
| `B2` | `quasileak` (`span`) | `N1` | 0.582 / 0.553 | 0.642 / 0.602 | 0.606 / 0.574 | 0.594 / 0.566 | 4458 |
| `B2` | `quasileak` (`span`) | `N2` | 0.576 / 0.547 | 0.574 / 0.538 | 0.568 / 0.543 | 0.572 / 0.539 | 4458 |
| `B2` | `quasileak` (`span`) | `N3_ctx` | 0.711 / 0.647 | 0.793 / 0.717 | 0.733 / 0.669 | 0.684 / 0.632 | 4458 |
| `B1` | `peep` (`span`) | `N0` | 0.560 / 0.543 | 0.502 / 0.506 | 0.540 / 0.538 | 0.565 / 0.534 | 632 |
| `B1` | `peep` (`span`) | `N1` | 0.623 / 0.571 | 0.820 / 0.751 | 0.766 / 0.694 | 0.660 / 0.621 | 632 |
| `B1` | `peep` (`span`) | `N2` | 0.563 / 0.537 | 0.504 / 0.507 | 0.539 / 0.531 | 0.564 / 0.534 | 632 |
| `B1` | `peep` (`span`) | `N3_ctx` | 0.691 / 0.632 | 0.733 / 0.670 | 0.765 / 0.702 | 0.642 / 0.592 | 632 |
| `B2` | `peep` (`span`) | `N0` | 0.579 / 0.542 | 0.575 / 0.553 | 0.542 / 0.514 | 0.560 / 0.551 | 632 |
| `B2` | `peep` (`span`) | `N1` | 0.672 / 0.620 | 0.783 / 0.706 | 0.644 / 0.597 | 0.651 / 0.624 | 632 |
| `B2` | `peep` (`span`) | `N2` | 0.579 / 0.551 | 0.574 / 0.547 | 0.545 / 0.522 | 0.560 / 0.547 | 632 |
| `B2` | `peep` (`span`) | `N3_ctx` | 0.728 / 0.666 | 0.787 / 0.720 | 0.737 / 0.669 | 0.695 / 0.626 | 632 |
| `B1` | `redacbench` (`aligned_clause`) | `N0` | 0.812 / 0.734 | 0.816 / 0.743 | 0.807 / 0.733 | 0.792 / 0.714 | 5787 |
| `B1` | `redacbench` (`aligned_clause`) | `N1` | 0.815 / 0.734 | 0.827 / 0.750 | 0.817 / 0.745 | 0.794 / 0.722 | 5787 |
| `B1` | `redacbench` (`aligned_clause`) | `N2` | 0.812 / 0.731 | 0.817 / 0.737 | 0.806 / 0.734 | 0.792 / 0.714 | 5787 |
| `B1` | `redacbench` (`aligned_clause`) | `N3_ctx` | 0.816 / 0.747 | 0.830 / 0.752 | 0.811 / 0.735 | 0.789 / 0.723 | 5787 |
| `B2` | `redacbench` (`aligned_clause`) | `N0` | 0.819 / 0.743 | 0.816 / 0.743 | 0.797 / 0.731 | 0.780 / 0.713 | 5787 |
| `B2` | `redacbench` (`aligned_clause`) | `N1` | 0.819 / 0.739 | 0.823 / 0.748 | 0.797 / 0.729 | 0.782 / 0.709 | 5787 |
| `B2` | `redacbench` (`aligned_clause`) | `N2` | 0.819 / 0.743 | 0.816 / 0.744 | 0.797 / 0.732 | 0.789 / 0.719 | 5787 |
| `B2` | `redacbench` (`aligned_clause`) | `N3_ctx` | 0.830 / 0.748 | 0.811 / 0.744 | 0.813 / 0.733 | 0.792 / 0.724 | 5787 |

![Layer-wise native probe curves](week18_data/figures/fig1_layer_probes.png)
*Figure 1: Held-out logistic-regression AUROC across embedding layer `0` and six relative depths (`25%`–`100%`) for `N0`, `N1`, `N2`, and `N3_ctx` on `QuasiLeak` (`group`, n=1,772) and `Privasis-Zero` (`attribute_occurrence`, 5-fold OOF base arm, n=1,410/1,413).*

### Table 3 — Native Geometry Statistics (E1)

Full table across all layers, layouts (`N1`, `N2`, `N3_pol_ctx`), and rule-count strata (`changed_doc_1rule`, `changed_doc_2plus_rules`, `changed_K2H`, `changed_H2K`, `unchanged_PROTECT`, `unchanged_PERMIT`) is stored in [native_geometry.csv](week18_data/native_geometry.csv). Displacements for `changed_oriented` are oriented `h_PROTECT - h_PERMIT`; `unchanged_all` uses `h_reas - h_orig`; `paraphrase` uses `h_smoothed - h_base`.

| Backbone | Dataset / Layout / Layer | Pair Type | n | Mean / Med `||Δh||₂` (Rel) | Zero Δ % | Pairwise Cos (Mean / Med) | Held-Out Train-Dir Cos / Pos% (Perm Null Cos) | Held-Out Unc SVD `r=1/4/8/16/32` | Eff Rank (Unc / Cen) | Gram Diff / CKA |
|---|---|---|---:|---|---:|---|---|---|---|---|
| `B1` | `quasileak` `N1` L9 (25%) | `changed_oriented` | 414 | 0.57 / 0.49 (0.024) | 0.0% | 0.016 / 0.009 | 0.120 / 63.3 (0.010±0.051) | 0.20/0.32/0.39/0.44/0.48 | 85.7 / 100.0 | 0.004 / 0.9996 |
| `B1` | `quasileak` `N1` L9 (25%) | `unchanged_all` | 472 | 0.51 / 0.45 (0.022) | 0.0% | 0.010 / 0.006 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 133.4 / 135.4 | 0.003 / 0.9998 |
| `B1` | `quasileak` `N1` L18 (50%) | `changed_oriented` | 414 | 4.84 / 2.83 (0.090) | 0.0% | 0.050 / 0.046 | 0.209 / 77.5 (0.013±0.045) | 0.99/0.99/0.99/0.99/0.99 | 1.8 / 1.8 | 0.018 / 0.7784 |
| `B1` | `quasileak` `N1` L18 (50%) | `unchanged_all` | 472 | 3.34 / 2.57 (0.073) | 0.0% | 0.008 / 0.006 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 9.0 / 9.0 | 0.021 / 0.9981 |
| `B1` | `quasileak` `N1` L23 (65%) | `changed_oriented` | 414 | 10.16 / 8.09 (0.169) | 0.0% | 0.072 / 0.071 | 0.259 / 81.9 (0.017±0.074) | 0.91/0.93/0.94/0.95/0.95 | 9.4 / 9.2 | 0.033 / 0.7792 |
| `B1` | `quasileak` `N1` L23 (65%) | `unchanged_all` | 472 | 7.67 / 7.04 (0.136) | 0.0% | 0.005 / 0.004 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 75.9 / 75.9 | 0.033 / 0.9980 |
| `B1` | `quasileak` `N1` L27 (75%) | `changed_oriented` | 414 | 15.23 / 13.17 (0.157) | 0.0% | 0.038 / 0.036 | 0.190 / 82.1 (0.011±0.047) | 0.80/0.83/0.84/0.85/0.86 | 45.0 / 46.0 | 0.024 / 0.7869 |
| `B1` | `quasileak` `N1` L27 (75%) | `unchanged_all` | 472 | 12.12 / 11.55 (0.129) | 0.0% | 0.003 / 0.003 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 177.8 / 178.2 | 0.029 / 0.9978 |
| `B1` | `quasileak` `N1` L31 (85%) | `changed_oriented` | 414 | 27.83 / 25.70 (0.172) | 0.0% | 0.017 / 0.016 | 0.125 / 79.0 (0.005±0.024) | 0.52/0.56/0.57/0.59/0.60 | 244.0 / 253.2 | 0.029 / 0.8025 |
| `B1` | `quasileak` `N1` L31 (85%) | `unchanged_all` | 472 | 23.23 / 22.69 (0.145) | 0.0% | 0.002 / 0.002 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 271.2 / 271.2 | 0.030 / 0.9969 |
| `B1` | `quasileak` `N1` L36 (100%) | `changed_oriented` | 414 | 19.58 / 19.17 (0.226) | 0.0% | 0.008 / 0.008 | 0.082 / 81.4 (0.002±0.011) | 0.02/0.05/0.07/0.09/0.11 | 615.4 / 626.5 | 0.033 / 0.9827 |
| `B1` | `quasileak` `N1` L36 (100%) | `unchanged_all` | 472 | 17.40 / 17.01 (0.201) | 0.0% | 0.002 / 0.002 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 324.0 / 323.8 | 0.028 / 0.9868 |
| `B1` | `quasileak` `N2` L18 (50%) | `changed_oriented` | 414 | 0.03 / 0.00 (0.001) | 92.8% | -0.000 / 0.000 | -0.004 / 46.7 (-0.001±0.005) | 0.01/0.02/0.03/0.04/0.05 | 23.0 / 23.0 | 0.000 / 1.0000 |
| `B1` | `quasileak` `N2` L18 (50%) | `unchanged_all` | 472 | 0.02 / 0.00 (0.001) | 93.4% | -0.000 / -0.004 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 28.7 / 28.7 | 0.000 / 1.0000 |
| `B1` | `quasileak` `N2` L36 (100%) | `changed_oriented` | 414 | 0.18 / 0.00 (0.002) | 92.8% | -0.002 / -0.001 | 0.003 / 56.7 (0.002±0.005) | 0.01/0.01/0.02/0.02/0.03 | 34.2 / 34.2 | 0.000 / 1.0000 |
| `B1` | `quasileak` `N2` L36 (100%) | `unchanged_all` | 472 | 0.16 / 0.00 (0.002) | 93.4% | 0.002 / 0.001 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 28.3 / 28.3 | 0.000 / 1.0000 |
| `B1` | `quasileak` `N3_pol_ctx` L18 (50%) | `changed_oriented` | 414 | 3.32 / 2.99 (0.231) | 0.0% | 0.063 / 0.067 | 0.241 / 79.5 (0.026±0.096) | 0.16/0.32/0.44/0.56/0.66 | 53.1 / 60.1 | 0.523 / 0.7142 |
| `B1` | `quasileak` `N3_pol_ctx` L18 (50%) | `unchanged_all` | 472 | 2.88 / 2.60 (0.202) | 0.0% | 0.019 / 0.016 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 57.9 / 58.1 | 0.446 / 0.7682 |
| `B1` | `quasileak` `N3_pol_ctx` L27 (75%) | `changed_oriented` | 414 | 8.86 / 8.03 (0.215) | 0.0% | 0.024 / 0.025 | 0.134 / 68.6 (0.020±0.049) | 0.18/0.37/0.47/0.55/0.63 | 61.3 / 62.5 | 0.609 / 0.6235 |
| `B1` | `quasileak` `N3_pol_ctx` L27 (75%) | `unchanged_all` | 472 | 8.21 / 7.25 (0.199) | 0.0% | 0.016 / 0.014 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 46.8 / 46.7 | 0.458 / 0.6285 |
| `B1` | `quasileak` `N3_pol_ctx` L36 (100%) | `changed_oriented` | 414 | 14.00 / 13.14 (0.136) | 0.0% | 0.011 / 0.010 | 0.086 / 68.1 (-0.001±0.016) | 0.05/0.15/0.22/0.30/0.40 | 185.4 / 186.9 | 0.234 / 0.9419 |
| `B1` | `quasileak` `N3_pol_ctx` L36 (100%) | `unchanged_all` | 472 | 13.33 / 13.17 (0.129) | 0.0% | 0.018 / 0.009 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 112.5 / 113.5 | 0.267 / 0.9542 |
| `B1` | `privasis` `N1` L9 (25%) | `paraphrase_base_to_smoothed_fold0` | 228 | 1.66 / 1.34 (0.061) | 0.0% | 0.060 / 0.054 | 0.195 / 89.0 (0.007±0.053) | 0.20/0.27/0.30/0.35/0.40 | 71.6 / 74.9 | 0.022 / 0.9946 |
| `B1` | `privasis` `N1` L18 (50%) | `paraphrase_base_to_smoothed_fold0` | 228 | 11.77 / 6.18 (0.190) | 0.0% | 0.031 / 0.025 | 0.101 / 83.3 (0.014±0.025) | 0.98/0.98/0.98/0.98/0.98 | 1.8 / 1.8 | 0.093 / 0.3748 |
| `B1` | `privasis` `N1` L23 (65%) | `paraphrase_base_to_smoothed_fold0` | 228 | 18.13 / 12.45 (0.268) | 0.0% | 0.022 / 0.019 | 0.094 / 86.0 (0.013±0.021) | 0.92/0.92/0.93/0.93/0.94 | 4.9 / 4.9 | 0.100 / 0.3908 |
| `B1` | `privasis` `N1` L27 (75%) | `paraphrase_base_to_smoothed_fold0` | 228 | 26.77 / 20.30 (0.253) | 0.0% | 0.016 / 0.013 | 0.089 / 89.9 (0.012±0.020) | 0.81/0.82/0.82/0.83/0.83 | 21.2 / 21.0 | 0.101 / 0.4153 |
| `B1` | `privasis` `N1` L31 (85%) | `paraphrase_base_to_smoothed_fold0` | 228 | 45.23 / 37.30 (0.277) | 0.0% | 0.011 / 0.009 | 0.080 / 83.8 (0.013±0.016) | 0.55/0.56/0.57/0.57/0.58 | 123.3 / 123.4 | 0.099 / 0.5342 |
| `B1` | `privasis` `N1` L36 (100%) | `paraphrase_base_to_smoothed_fold0` | 228 | 33.46 / 30.93 (0.343) | 0.0% | 0.007 / 0.005 | 0.050 / 84.2 (0.003±0.007) | 0.01/0.03/0.04/0.06/0.08 | 458.1 / 460.3 | 0.058 / 0.9751 |
| `B1` | `privasis` `N2` L18 (50%) | `paraphrase_base_to_smoothed_fold0` | 228 | 0.19 / 0.00 (0.004) | 64.0% | 0.006 / 0.003 | 0.006 / 51.2 (-0.009±0.008) | 0.73/0.73/0.73/0.74/0.74 | 2.0 / 2.0 | 0.002 / 1.0000 |
| `B1` | `privasis` `N2` L36 (100%) | `paraphrase_base_to_smoothed_fold0` | 228 | 1.29 / 0.00 (0.013) | 64.0% | 0.004 / 0.001 | 0.003 / 52.4 (0.000±0.002) | 0.00/0.02/0.03/0.04/0.05 | 216.2 / 216.2 | 0.003 / 0.9999 |
| `B1` | `privasis` `N3_pol_ctx` L18 (50%) | `paraphrase_base_to_smoothed_fold0` | 228 | 4.36 / 3.96 (0.280) | 0.0% | 0.090 / 0.075 | 0.285 / 98.7 (0.030±0.085) | 0.09/0.20/0.27/0.35/0.43 | 139.8 / 157.8 | 0.202 / 0.9215 |
| `B1` | `privasis` `N3_pol_ctx` L27 (75%) | `paraphrase_base_to_smoothed_fold0` | 228 | 16.13 / 14.79 (0.365) | 0.0% | 0.069 / 0.055 | 0.246 / 99.6 (0.022±0.059) | 0.09/0.20/0.25/0.32/0.39 | 184.1 / 202.0 | 0.345 / 0.8980 |
| `B1` | `privasis` `N3_pol_ctx` L36 (100%) | `paraphrase_base_to_smoothed_fold0` | 228 | 30.26 / 29.02 (0.291) | 0.0% | 0.116 / 0.087 | 0.316 / 98.2 (0.041±0.110) | 0.11/0.20/0.24/0.28/0.32 | 127.0 / 156.1 | 0.769 / 0.9434 |
| `B2` | `quasileak` `N1` L8 (25%) | `changed_oriented` | 414 | 0.12 / 0.11 (0.030) | 0.0% | 0.009 / 0.006 | 0.084 / 66.7 (0.004±0.024) | 0.06/0.14/0.21/0.27/0.31 | 243.9 / 256.0 | 0.005 / 0.9995 |
| `B2` | `quasileak` `N1` L8 (25%) | `unchanged_all` | 472 | 0.11 / 0.11 (0.028) | 0.0% | 0.013 / 0.012 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 181.0 / 184.8 | 0.004 / 0.9996 |
| `B2` | `quasileak` `N1` L16 (50%) | `changed_oriented` | 414 | 0.49 / 0.44 (0.061) | 0.0% | 0.022 / 0.021 | 0.137 / 73.9 (0.009±0.045) | 0.10/0.27/0.40/0.50/0.57 | 100.4 / 109.3 | 0.011 / 0.9969 |
| `B2` | `quasileak` `N1` L16 (50%) | `unchanged_all` | 472 | 0.45 / 0.42 (0.056) | 0.0% | 0.016 / 0.011 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 80.6 / 82.1 | 0.008 / 0.9974 |
| `B2` | `quasileak` `N1` L21 (65%) | `changed_oriented` | 414 | 0.71 / 0.65 (0.055) | 0.0% | 0.017 / 0.016 | 0.117 / 69.3 (0.007±0.037) | 0.09/0.26/0.39/0.50/0.56 | 112.5 / 119.3 | 0.011 / 0.9972 |
| `B2` | `quasileak` `N1` L21 (65%) | `unchanged_all` | 472 | 0.66 / 0.61 (0.051) | 0.0% | 0.016 / 0.012 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 79.9 / 81.7 | 0.008 / 0.9976 |
| `B2` | `quasileak` `N1` L24 (75%) | `changed_oriented` | 414 | 0.99 / 0.89 (0.052) | 0.0% | 0.015 / 0.014 | 0.107 / 69.8 (0.006±0.033) | 0.08/0.26/0.38/0.49/0.56 | 114.5 / 119.7 | 0.014 / 0.9970 |
| `B2` | `quasileak` `N1` L24 (75%) | `unchanged_all` | 472 | 0.92 / 0.84 (0.049) | 0.0% | 0.017 / 0.012 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 80.5 / 82.5 | 0.010 / 0.9973 |
| `B2` | `quasileak` `N1` L27 (85%) | `changed_oriented` | 414 | 1.19 / 1.07 (0.047) | 0.0% | 0.012 / 0.012 | 0.097 / 70.0 (0.005±0.028) | 0.06/0.22/0.33/0.42/0.49 | 149.8 / 155.4 | 0.013 / 0.9974 |
| `B2` | `quasileak` `N1` L27 (85%) | `unchanged_all` | 472 | 1.11 / 1.00 (0.044) | 0.0% | 0.015 / 0.011 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 102.0 / 104.3 | 0.011 / 0.9977 |
| `B2` | `quasileak` `N1` L32 (100%) | `changed_oriented` | 414 | 5.99 / 5.43 (0.058) | 0.0% | 0.011 / 0.010 | 0.085 / 70.5 (0.001±0.023) | 0.06/0.24/0.38/0.47/0.53 | 120.5 / 122.0 | 0.020 / 0.9961 |
| `B2` | `quasileak` `N1` L32 (100%) | `unchanged_all` | 472 | 5.71 / 5.09 (0.055) | 0.0% | 0.014 / 0.009 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 83.6 / 85.1 | 0.014 / 0.9963 |
| `B2` | `quasileak` `N2` L16 (50%) | `changed_oriented` | 414 | 0.00 / 0.00 (0.000) | 97.8% | 0.025 / 0.030 | 0.017 / 55.6 (-0.007±0.027) | 0.01/0.02/0.03/0.04/0.04 | 18.5 / 18.5 | 0.000 / 1.0000 |
| `B2` | `quasileak` `N2` L16 (50%) | `unchanged_all` | 472 | 0.00 / 0.00 (0.000) | 97.7% | 0.000 / -0.007 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 10.6 / 10.6 | 0.000 / 1.0000 |
| `B2` | `quasileak` `N2` L32 (100%) | `changed_oriented` | 414 | 0.02 / 0.00 (0.000) | 97.8% | 0.010 / 0.012 | 0.040 / 88.9 (0.001±0.028) | 0.01/0.03/0.04/0.05/0.06 | 19.1 / 19.1 | 0.000 / 1.0000 |
| `B2` | `quasileak` `N2` L32 (100%) | `unchanged_all` | 472 | 0.02 / 0.00 (0.000) | 97.7% | 0.021 / 0.019 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 10.0 / 10.0 | 0.000 / 1.0000 |
| `B2` | `quasileak` `N3_pol_ctx` L16 (50%) | `changed_oriented` | 414 | 4.45 / 4.08 (0.237) | 0.0% | 0.076 / 0.080 | 0.262 / 74.6 (-0.020±0.107) | 0.26/0.43/0.55/0.66/0.75 | 41.9 / 47.0 | 0.556 / 0.7075 |
| `B2` | `quasileak` `N3_pol_ctx` L16 (50%) | `unchanged_all` | 472 | 3.89 / 3.64 (0.208) | 0.0% | 0.025 / 0.024 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 34.4 / 34.8 | 0.475 / 0.7248 |
| `B2` | `quasileak` `N3_pol_ctx` L24 (75%) | `changed_oriented` | 414 | 5.35 / 4.39 (0.266) | 0.0% | 0.034 / 0.034 | 0.166 / 65.7 (0.003±0.082) | 0.34/0.47/0.56/0.67/0.73 | 37.6 / 43.1 | 1.164 / 0.4914 |
| `B2` | `quasileak` `N3_pol_ctx` L24 (75%) | `unchanged_all` | 472 | 4.89 / 4.29 (0.243) | 0.0% | 0.019 / 0.017 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 29.0 / 29.2 | 1.147 / 0.5889 |
| `B2` | `quasileak` `N3_pol_ctx` L32 (100%) | `changed_oriented` | 414 | 1.65 / 1.51 (0.098) | 0.0% | 0.025 / 0.025 | 0.141 / 69.3 (0.007±0.034) | 0.22/0.35/0.47/0.63/0.75 | 50.7 / 51.1 | 0.263 / 0.8860 |
| `B2` | `quasileak` `N3_pol_ctx` L32 (100%) | `unchanged_all` | 472 | 1.55 / 1.43 (0.092) | 0.0% | 0.029 / 0.022 | N/A / N/A | N/A/N/A/N/A/N/A/N/A | 32.9 / 33.1 | 0.263 / 0.9103 |
| `B2` | `privasis` `N1` L8 (25%) | `paraphrase_base_to_smoothed_fold0` | 228 | 0.63 / 0.53 (0.153) | 0.0% | 0.112 / 0.097 | 0.314 / 93.0 (0.021±0.113) | 0.09/0.18/0.23/0.28/0.33 | 127.5 / 151.8 | 0.037 / 0.9923 |
| `B2` | `privasis` `N1` L16 (50%) | `paraphrase_base_to_smoothed_fold0` | 228 | 1.97 / 1.76 (0.257) | 0.0% | 0.066 / 0.055 | 0.240 / 93.0 (0.042±0.071) | 0.07/0.13/0.16/0.20/0.26 | 211.0 / 240.6 | 0.060 / 0.9753 |
| `B2` | `privasis` `N1` L21 (65%) | `paraphrase_base_to_smoothed_fold0` | 228 | 2.62 / 2.28 (0.212) | 0.0% | 0.055 / 0.047 | 0.220 / 90.4 (0.037±0.060) | 0.05/0.11/0.14/0.18/0.24 | 209.8 / 229.6 | 0.060 / 0.9803 |
| `B2` | `privasis` `N1` L24 (75%) | `paraphrase_base_to_smoothed_fold0` | 228 | 3.30 / 2.85 (0.193) | 0.0% | 0.053 / 0.044 | 0.215 / 90.8 (0.037±0.055) | 0.05/0.11/0.14/0.18/0.24 | 191.2 / 206.4 | 0.066 / 0.9790 |
| `B2` | `privasis` `N1` L27 (85%) | `paraphrase_base_to_smoothed_fold0` | 228 | 4.14 / 3.49 (0.183) | 0.0% | 0.045 / 0.036 | 0.194 / 90.4 (0.030±0.045) | 0.03/0.09/0.11/0.14/0.19 | 217.1 / 230.3 | 0.067 / 0.9821 |
| `B2` | `privasis` `N1` L32 (100%) | `paraphrase_base_to_smoothed_fold0` | 228 | 19.22 / 17.15 (0.186) | 0.0% | 0.025 / 0.019 | 0.138 / 91.2 (0.018±0.026) | 0.04/0.08/0.11/0.15/0.19 | 208.6 / 215.0 | 0.066 / 0.9830 |
| `B2` | `privasis` `N2` L16 (50%) | `paraphrase_base_to_smoothed_fold0` | 228 | 0.02 / 0.00 (0.003) | 68.4% | 0.011 / 0.006 | 0.027 / 69.4 (-0.004±0.008) | 0.00/0.03/0.03/0.04/0.06 | 222.5 / 222.6 | 0.001 / 1.0000 |
| `B2` | `privasis` `N2` L32 (100%) | `paraphrase_base_to_smoothed_fold0` | 228 | 0.32 / 0.00 (0.003) | 68.4% | 0.010 / 0.005 | 0.006 / 59.7 (-0.001±0.005) | 0.00/0.01/0.03/0.04/0.07 | 143.5 / 143.7 | 0.001 / 1.0000 |
| `B2` | `privasis` `N3_pol_ctx` L16 (50%) | `paraphrase_base_to_smoothed_fold0` | 228 | 6.51 / 5.90 (0.328) | 0.0% | 0.102 / 0.086 | 0.290 / 94.7 (0.017±0.099) | 0.09/0.20/0.27/0.37/0.46 | 116.5 / 136.9 | 0.237 / 0.9440 |
| `B2` | `privasis` `N3_pol_ctx` L24 (75%) | `paraphrase_base_to_smoothed_fold0` | 228 | 6.55 / 5.56 (0.303) | 0.0% | 0.098 / 0.081 | 0.287 / 96.9 (0.021±0.094) | 0.10/0.23/0.29/0.41/0.51 | 95.9 / 108.8 | 0.231 / 0.9331 |
| `B2` | `privasis` `N3_pol_ctx` L32 (100%) | `paraphrase_base_to_smoothed_fold0` | 228 | 4.65 / 4.30 (0.285) | 0.0% | 0.167 / 0.144 | 0.381 / 100.0 (0.048±0.148) | 0.13/0.30/0.36/0.41/0.47 | 71.6 / 91.1 | 0.293 / 0.9411 |

**Cross-Attribute Mean-Direction Transfer (`QuasiLeak` `N1`, 4-Fold Leave-2-Attributes-Out, Fit on 6 Train Attributes → Evaluated on 2 Held-Out Test Attributes):**

| Backbone | Layer (Depth) | Mean Held-Out Cosine (4-Fold Avg) | Mean Positive Projection % (4-Fold Avg) | Per-Fold `(attrs: cos / pos%)` |
|---|---|---:|---:|---|
| `B1` | L9 (25%) | 0.091 | 61.5% | age+education: 0.217 / 73.9%; gender+health: 0.032 / 53.1%; income+nationality: 0.116 / 64.7%; occupation+relationship: -0.003 / 54.2% |
| `B1` | L18 (50%) | 0.193 | 76.7% | age+education: 0.271 / 82.6%; gender+health: 0.212 / 78.8%; income+nationality: 0.157 / 74.5%; occupation+relationship: 0.131 / 71.0% |
| `B1` | L23 (65%) | 0.241 | 81.6% | age+education: 0.218 / 73.9%; gender+health: 0.237 / 81.4%; income+nationality: 0.249 / 84.3%; occupation+relationship: 0.261 / 86.9% |
| `B1` | L27 (75%) | 0.175 | 82.5% | age+education: 0.165 / 78.3%; gender+health: 0.168 / 82.3%; income+nationality: 0.179 / 82.4%; occupation+relationship: 0.188 / 86.9% |
| `B1` | L31 (85%) | 0.110 | 78.2% | age+education: 0.107 / 76.1%; gender+health: 0.104 / 77.9%; income+nationality: 0.123 / 78.4%; occupation+relationship: 0.107 / 80.4% |
| `B1` | L36 (100%) | 0.070 | 78.8% | age+education: 0.062 / 73.9%; gender+health: 0.065 / 77.9%; income+nationality: 0.071 / 80.4%; occupation+relationship: 0.081 / 83.2% |
| `B2` | L8 (25%) | 0.042 | 64.4% | age+education: 0.084 / 78.3%; gender+health: 0.051 / 65.5%; income+nationality: 0.020 / 55.9%; occupation+relationship: 0.015 / 57.9% |
| `B2` | L16 (50%) | 0.069 | 64.9% | age+education: 0.062 / 64.1%; gender+health: 0.115 / 74.3%; income+nationality: 0.028 / 55.9%; occupation+relationship: 0.070 / 65.4% |
| `B2` | L21 (65%) | 0.043 | 59.8% | age+education: 0.014 / 56.5%; gender+health: 0.087 / 68.1%; income+nationality: 0.012 / 52.0%; occupation+relationship: 0.058 / 62.6% |
| `B2` | L24 (75%) | 0.029 | 56.7% | age+education: -0.016 / 48.9%; gender+health: 0.076 / 65.5%; income+nationality: 0.001 / 48.0%; occupation+relationship: 0.054 / 64.5% |
| `B2` | L27 (85%) | 0.021 | 56.1% | age+education: -0.017 / 48.9%; gender+health: 0.064 / 62.8%; income+nationality: -0.008 / 48.0%; occupation+relationship: 0.047 / 64.5% |
| `B2` | L32 (100%) | 0.004 | 50.5% | age+education: -0.024 / 45.7%; gender+health: 0.014 / 50.4%; income+nationality: -0.028 / 42.2%; occupation+relationship: 0.053 / 63.6% |

![Paired displacement norm distributions](week18_data/figures/fig2_displacements.png)
*Figure 2: `N1` Euclidean displacement norms `||Δh||₂` at 50% and 75% depth for `QuasiLeak` changed pairs, `QuasiLeak` unchanged pairs, and `Privasis-Zero` paraphrase pairs.*

![SVD spectrum and held-out energy](week18_data/figures/fig3_svd_spectrum.png)
*Figure 3: Train SVD cumulative energy vs. held-out test projection energy at ranks `r=1, 4, 8, 16, 32` (uncentered and centered) on `QuasiLeak` `N1` oriented changed displacements at 75% depth.*

![Paired 2D PCA with fixed train basis](week18_data/figures/fig4_paired_pca.png)
*Figure 4: Descriptive 2D projection of held-out `QuasiLeak` `N1` changed pairs onto the top two train-fitted PCs at 75% depth (identical axes, lines connect paired `PERMIT` and `PROTECT` states of the same unit).*

### Table 4 — Native Transformation Fit (E1, `N1` in Train-Fitted PCA-64 Space)

Full 6-layer results across all transition families (`PERMIT_to_PROTECT_oriented`, `PROTECT_to_PERMIT_oriented`, `unchanged_orig_to_reas`, `paraphrase_base_to_smoothed`) are in [native_transform_fits.csv](week18_data/native_transform_fits.csv). Table below displays 50%, 75%, and 100% depths.

| Backbone / Layer | Transition Family | Transformation | Fit n | Held-Out n | Train Norm RMSE | Held-Out Norm RMSE | Distance Distortion | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| `B1` L18 (50%) | `PERMIT_to_PROTECT_oriented` | `identity` | 1134 | 414 | 0.1565 | 0.3819 | 0.0000 | `COMPLETE` |
| `B1` L18 (50%) | `PERMIT_to_PROTECT_oriented` | `translation` | 1134 | 414 | 0.1560 | 0.3816 | 0.0000 | `COMPLETE` |
| `B1` L18 (50%) | `PERMIT_to_PROTECT_oriented` | `orthogonal_procrustes` | 1134 | 414 | 0.1562 | 0.3818 | 0.0000 | `COMPLETE` |
| `B1` L18 (50%) | `PERMIT_to_PROTECT_oriented` | `affine_ridge` | 1134 | 414 | 0.1535 | 0.3813 | 0.0114 | `COMPLETE` |
| `B1` L18 (50%) | `PERMIT_to_PROTECT_oriented` | `nonlinear_residual_mlp` | 1134 | 414 | 0.1549 | 0.3817 | 0.0115 | `COMPLETE` |
| `B1` L18 (50%) | `unchanged_orig_to_reas` | `identity` | 507 | 472 | 0.1215 | 0.0604 | 0.0000 | `COMPLETE` |
| `B1` L18 (50%) | `unchanged_orig_to_reas` | `translation` | 507 | 472 | 0.1213 | 0.0603 | 0.0000 | `COMPLETE` |
| `B1` L18 (50%) | `unchanged_orig_to_reas` | `orthogonal_procrustes` | 507 | 472 | 0.1214 | 0.0605 | 0.0000 | `COMPLETE` |
| `B1` L18 (50%) | `unchanged_orig_to_reas` | `affine_ridge` | 507 | 472 | 0.1154 | 0.0667 | 0.0133 | `COMPLETE` |
| `B1` L18 (50%) | `unchanged_orig_to_reas` | `nonlinear_residual_mlp` | 507 | 472 | 0.1131 | 0.0614 | 0.0084 | `COMPLETE` |
| `B1` L27 (75%) | `PERMIT_to_PROTECT_oriented` | `identity` | 1134 | 414 | 0.1554 | 0.3469 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `PERMIT_to_PROTECT_oriented` | `translation` | 1134 | 414 | 0.1528 | 0.3454 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `PERMIT_to_PROTECT_oriented` | `orthogonal_procrustes` | 1134 | 414 | 0.1541 | 0.3466 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `PERMIT_to_PROTECT_oriented` | `affine_ridge` | 1134 | 414 | 0.1484 | 0.3445 | 0.0106 | `COMPLETE` |
| `B1` L27 (75%) | `PERMIT_to_PROTECT_oriented` | `nonlinear_residual_mlp` | 1134 | 414 | 0.1486 | 0.3454 | 0.0067 | `COMPLETE` |
| `B1` L27 (75%) | `PROTECT_to_PERMIT_oriented` | `identity` | 1134 | 414 | 0.1576 | 0.3517 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `PROTECT_to_PERMIT_oriented` | `translation` | 1134 | 414 | 0.1549 | 0.3503 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `PROTECT_to_PERMIT_oriented` | `orthogonal_procrustes` | 1134 | 414 | 0.1562 | 0.3515 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `PROTECT_to_PERMIT_oriented` | `affine_ridge` | 1134 | 414 | 0.1473 | 0.3380 | 0.0090 | `COMPLETE` |
| `B1` L27 (75%) | `PROTECT_to_PERMIT_oriented` | `nonlinear_residual_mlp` | 1134 | 414 | 0.1483 | 0.3404 | 0.0093 | `COMPLETE` |
| `B1` L27 (75%) | `unchanged_orig_to_reas` | `identity` | 507 | 472 | 0.1168 | 0.0817 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `unchanged_orig_to_reas` | `translation` | 507 | 472 | 0.1166 | 0.0817 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `unchanged_orig_to_reas` | `orthogonal_procrustes` | 507 | 472 | 0.1159 | 0.0824 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `unchanged_orig_to_reas` | `affine_ridge` | 507 | 472 | 0.1113 | 0.0854 | 0.0072 | `COMPLETE` |
| `B1` L27 (75%) | `unchanged_orig_to_reas` | `nonlinear_residual_mlp` | 507 | 472 | 0.1096 | 0.0879 | 0.0071 | `COMPLETE` |
| `B1` L36 (100%) | `PERMIT_to_PROTECT_oriented` | `identity` | 1134 | 414 | 0.1500 | 0.1730 | 0.0000 | `COMPLETE` |
| `B1` L36 (100%) | `PERMIT_to_PROTECT_oriented` | `translation` | 1134 | 414 | 0.1476 | 0.1706 | 0.0000 | `COMPLETE` |
| `B1` L36 (100%) | `PERMIT_to_PROTECT_oriented` | `orthogonal_procrustes` | 1134 | 414 | 0.1470 | 0.1732 | 0.0000 | `COMPLETE` |
| `B1` L36 (100%) | `PERMIT_to_PROTECT_oriented` | `affine_ridge` | 1134 | 414 | 0.1403 | 0.1705 | 0.0101 | `COMPLETE` |
| `B1` L36 (100%) | `PERMIT_to_PROTECT_oriented` | `nonlinear_residual_mlp` | 1134 | 414 | 0.1385 | 0.1728 | 0.0078 | `COMPLETE` |
| `B1` L36 (100%) | `unchanged_orig_to_reas` | `identity` | 507 | 472 | 0.1177 | 0.1374 | 0.0000 | `COMPLETE` |
| `B1` L36 (100%) | `unchanged_orig_to_reas` | `translation` | 507 | 472 | 0.1172 | 0.1377 | 0.0000 | `COMPLETE` |
| `B1` L36 (100%) | `unchanged_orig_to_reas` | `orthogonal_procrustes` | 507 | 472 | 0.1139 | 0.1391 | 0.0000 | `COMPLETE` |
| `B1` L36 (100%) | `unchanged_orig_to_reas` | `affine_ridge` | 507 | 472 | 0.1077 | 0.1404 | 0.0067 | `COMPLETE` |
| `B1` L36 (100%) | `unchanged_orig_to_reas` | `nonlinear_residual_mlp` | 507 | 472 | 0.1050 | 0.1431 | 0.0065 | `COMPLETE` |
| `B1` L18 (50%) | `paraphrase_base_to_smoothed` | `identity` | 884 | 228 | 0.5444 | 0.9780 | 0.0000 | `COMPLETE` |
| `B1` L18 (50%) | `paraphrase_base_to_smoothed` | `translation` | 884 | 228 | 0.5439 | 0.9794 | 0.0000 | `COMPLETE` |
| `B1` L18 (50%) | `paraphrase_base_to_smoothed` | `orthogonal_procrustes` | 884 | 228 | 0.5439 | 0.9782 | 0.0000 | `COMPLETE` |
| `B1` L18 (50%) | `paraphrase_base_to_smoothed` | `affine_ridge` | 884 | 228 | 0.5134 | 0.8443 | 0.0497 | `COMPLETE` |
| `B1` L18 (50%) | `paraphrase_base_to_smoothed` | `nonlinear_residual_mlp` | 884 | 228 | 0.5272 | 0.9072 | 0.0228 | `COMPLETE` |
| `B1` L27 (75%) | `paraphrase_base_to_smoothed` | `identity` | 884 | 228 | 0.4174 | 0.7185 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `paraphrase_base_to_smoothed` | `translation` | 884 | 228 | 0.4165 | 0.7185 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `paraphrase_base_to_smoothed` | `orthogonal_procrustes` | 884 | 228 | 0.4152 | 0.7189 | 0.0000 | `COMPLETE` |
| `B1` L27 (75%) | `paraphrase_base_to_smoothed` | `affine_ridge` | 884 | 228 | 0.3931 | 0.6197 | 0.0367 | `COMPLETE` |
| `B1` L27 (75%) | `paraphrase_base_to_smoothed` | `nonlinear_residual_mlp` | 884 | 228 | 0.3958 | 0.6435 | 0.0249 | `COMPLETE` |
| `B1` L36 (100%) | `paraphrase_base_to_smoothed` | `identity` | 884 | 228 | 0.2135 | 0.2135 | 0.0000 | `COMPLETE` |
| `B1` L36 (100%) | `paraphrase_base_to_smoothed` | `translation` | 884 | 228 | 0.2118 | 0.2128 | 0.0000 | `COMPLETE` |
| `B1` L36 (100%) | `paraphrase_base_to_smoothed` | `orthogonal_procrustes` | 884 | 228 | 0.2051 | 0.2179 | 0.0000 | `COMPLETE` |
| `B1` L36 (100%) | `paraphrase_base_to_smoothed` | `affine_ridge` | 884 | 228 | 0.1867 | 0.2160 | 0.0218 | `COMPLETE` |
| `B1` L36 (100%) | `paraphrase_base_to_smoothed` | `nonlinear_residual_mlp` | 884 | 228 | 0.1818 | 0.2179 | 0.0174 | `COMPLETE` |
| `B2` L16 (50%) | `PERMIT_to_PROTECT_oriented` | `identity` | 1134 | 414 | 0.0669 | 0.0717 | 0.0000 | `COMPLETE` |
| `B2` L16 (50%) | `PERMIT_to_PROTECT_oriented` | `translation` | 1134 | 414 | 0.0649 | 0.0705 | 0.0000 | `COMPLETE` |
| `B2` L16 (50%) | `PERMIT_to_PROTECT_oriented` | `orthogonal_procrustes` | 1134 | 414 | 0.0631 | 0.0711 | 0.0000 | `COMPLETE` |
| `B2` L16 (50%) | `PERMIT_to_PROTECT_oriented` | `affine_ridge` | 1134 | 414 | 0.0569 | 0.0687 | 0.0067 | `COMPLETE` |
| `B2` L16 (50%) | `PERMIT_to_PROTECT_oriented` | `nonlinear_residual_mlp` | 1134 | 414 | 0.0561 | 0.0691 | 0.0061 | `COMPLETE` |
| `B2` L16 (50%) | `unchanged_orig_to_reas` | `identity` | 507 | 472 | 0.0483 | 0.0601 | 0.0000 | `COMPLETE` |
| `B2` L16 (50%) | `unchanged_orig_to_reas` | `translation` | 507 | 472 | 0.0472 | 0.0598 | 0.0000 | `COMPLETE` |
| `B2` L16 (50%) | `unchanged_orig_to_reas` | `orthogonal_procrustes` | 507 | 472 | 0.0462 | 0.0605 | 0.0000 | `COMPLETE` |
| `B2` L16 (50%) | `unchanged_orig_to_reas` | `affine_ridge` | 507 | 472 | 0.0422 | 0.0605 | 0.0023 | `COMPLETE` |
| `B2` L16 (50%) | `unchanged_orig_to_reas` | `nonlinear_residual_mlp` | 507 | 472 | 0.0443 | 0.0613 | 0.0025 | `COMPLETE` |
| `B2` L24 (75%) | `PERMIT_to_PROTECT_oriented` | `identity` | 1134 | 414 | 0.0630 | 0.0694 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `PERMIT_to_PROTECT_oriented` | `translation` | 1134 | 414 | 0.0620 | 0.0688 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `PERMIT_to_PROTECT_oriented` | `orthogonal_procrustes` | 1134 | 414 | 0.0601 | 0.0691 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `PERMIT_to_PROTECT_oriented` | `affine_ridge` | 1134 | 414 | 0.0547 | 0.0674 | 0.0081 | `COMPLETE` |
| `B2` L24 (75%) | `PERMIT_to_PROTECT_oriented` | `nonlinear_residual_mlp` | 1134 | 414 | 0.0526 | 0.0681 | 0.0076 | `COMPLETE` |
| `B2` L24 (75%) | `PROTECT_to_PERMIT_oriented` | `identity` | 1134 | 414 | 0.0628 | 0.0691 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `PROTECT_to_PERMIT_oriented` | `translation` | 1134 | 414 | 0.0618 | 0.0685 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `PROTECT_to_PERMIT_oriented` | `orthogonal_procrustes` | 1134 | 414 | 0.0599 | 0.0688 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `PROTECT_to_PERMIT_oriented` | `affine_ridge` | 1134 | 414 | 0.0554 | 0.0679 | 0.0052 | `COMPLETE` |
| `B2` L24 (75%) | `PROTECT_to_PERMIT_oriented` | `nonlinear_residual_mlp` | 1134 | 414 | 0.0535 | 0.0685 | 0.0059 | `COMPLETE` |
| `B2` L24 (75%) | `unchanged_orig_to_reas` | `identity` | 507 | 472 | 0.0494 | 0.0603 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `unchanged_orig_to_reas` | `translation` | 507 | 472 | 0.0486 | 0.0599 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `unchanged_orig_to_reas` | `orthogonal_procrustes` | 507 | 472 | 0.0473 | 0.0604 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `unchanged_orig_to_reas` | `affine_ridge` | 507 | 472 | 0.0436 | 0.0600 | 0.0026 | `COMPLETE` |
| `B2` L24 (75%) | `unchanged_orig_to_reas` | `nonlinear_residual_mlp` | 507 | 472 | 0.0457 | 0.0622 | 0.0029 | `COMPLETE` |
| `B2` L32 (100%) | `PERMIT_to_PROTECT_oriented` | `identity` | 1134 | 414 | 0.0737 | 0.0799 | 0.0000 | `COMPLETE` |
| `B2` L32 (100%) | `PERMIT_to_PROTECT_oriented` | `translation` | 1134 | 414 | 0.0733 | 0.0795 | 0.0000 | `COMPLETE` |
| `B2` L32 (100%) | `PERMIT_to_PROTECT_oriented` | `orthogonal_procrustes` | 1134 | 414 | 0.0717 | 0.0800 | 0.0000 | `COMPLETE` |
| `B2` L32 (100%) | `PERMIT_to_PROTECT_oriented` | `affine_ridge` | 1134 | 414 | 0.0665 | 0.0792 | 0.0087 | `COMPLETE` |
| `B2` L32 (100%) | `PERMIT_to_PROTECT_oriented` | `nonlinear_residual_mlp` | 1134 | 414 | 0.0610 | 0.0817 | 0.0091 | `COMPLETE` |
| `B2` L32 (100%) | `unchanged_orig_to_reas` | `identity` | 507 | 472 | 0.0646 | 0.0747 | 0.0000 | `COMPLETE` |
| `B2` L32 (100%) | `unchanged_orig_to_reas` | `translation` | 507 | 472 | 0.0635 | 0.0749 | 0.0000 | `COMPLETE` |
| `B2` L32 (100%) | `unchanged_orig_to_reas` | `orthogonal_procrustes` | 507 | 472 | 0.0616 | 0.0758 | 0.0000 | `COMPLETE` |
| `B2` L32 (100%) | `unchanged_orig_to_reas` | `affine_ridge` | 507 | 472 | 0.0554 | 0.0763 | 0.0035 | `COMPLETE` |
| `B2` L32 (100%) | `unchanged_orig_to_reas` | `nonlinear_residual_mlp` | 507 | 472 | 0.0556 | 0.0817 | 0.0050 | `COMPLETE` |
| `B2` L16 (50%) | `paraphrase_base_to_smoothed` | `identity` | 884 | 228 | 0.2308 | 0.2291 | 0.0000 | `COMPLETE` |
| `B2` L16 (50%) | `paraphrase_base_to_smoothed` | `translation` | 884 | 228 | 0.2167 | 0.2133 | 0.0000 | `COMPLETE` |
| `B2` L16 (50%) | `paraphrase_base_to_smoothed` | `orthogonal_procrustes` | 884 | 228 | 0.2207 | 0.2294 | 0.0000 | `COMPLETE` |
| `B2` L16 (50%) | `paraphrase_base_to_smoothed` | `affine_ridge` | 884 | 228 | 0.1840 | 0.2111 | 0.0140 | `COMPLETE` |
| `B2` L16 (50%) | `paraphrase_base_to_smoothed` | `nonlinear_residual_mlp` | 884 | 228 | 0.1898 | 0.2148 | 0.0112 | `COMPLETE` |
| `B2` L24 (75%) | `paraphrase_base_to_smoothed` | `identity` | 884 | 228 | 0.2008 | 0.1914 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `paraphrase_base_to_smoothed` | `translation` | 884 | 228 | 0.1936 | 0.1820 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `paraphrase_base_to_smoothed` | `orthogonal_procrustes` | 884 | 228 | 0.1927 | 0.1948 | 0.0000 | `COMPLETE` |
| `B2` L24 (75%) | `paraphrase_base_to_smoothed` | `affine_ridge` | 884 | 228 | 0.1663 | 0.1850 | 0.0157 | `COMPLETE` |
| `B2` L24 (75%) | `paraphrase_base_to_smoothed` | `nonlinear_residual_mlp` | 884 | 228 | 0.1634 | 0.1884 | 0.0116 | `COMPLETE` |
| `B2` L32 (100%) | `paraphrase_base_to_smoothed` | `identity` | 884 | 228 | 0.1726 | 0.1720 | 0.0000 | `COMPLETE` |
| `B2` L32 (100%) | `paraphrase_base_to_smoothed` | `translation` | 884 | 228 | 0.1694 | 0.1692 | 0.0000 | `COMPLETE` |
| `B2` L32 (100%) | `paraphrase_base_to_smoothed` | `orthogonal_procrustes` | 884 | 228 | 0.1652 | 0.1750 | 0.0000 | `COMPLETE` |
| `B2` L32 (100%) | `paraphrase_base_to_smoothed` | `affine_ridge` | 884 | 228 | 0.1472 | 0.1743 | 0.0127 | `COMPLETE` |
| `B2` L32 (100%) | `paraphrase_base_to_smoothed` | `nonlinear_residual_mlp` | 884 | 228 | 0.1422 | 0.1771 | 0.0125 | `COMPLETE` |

![Native transformation held-out RMSE](week18_data/figures/fig5_native_transforms.png)
*Figure 5: Held-out normalized RMSE of native `N1` transformation fits (`identity`, `translation`, `orthogonal_procrustes`, `affine_ridge`, `nonlinear_residual_mlp`) across 6 relative depths in train-fitted PCA-64 space.*

## 3. Track E2 — Candidate Geometry Comparison

**Validation-Selected Common Layers (`N0 + Q`, PCA-64, selected via validation macro-F1 of `G2` prior to test scoring):**
- `B1__peep`: selected **`L31`** (`val_g2_macro_f1_by_layer={'9': 0.542516, '18': 0.58152, '23': 0.553669, '27': 0.563173, '31': 0.600767, '36': 0.531307}`).
- `B1__privasis`: selected **`L9`** (`val_g2_macro_f1_by_layer={'9': 0.625111, '18': 0.568408, '23': 0.575193, '27': 0.616474, '31': 0.604884, '36': 0.492564}`).
- `B1__quasileak`: selected **`L23`** (`val_g2_macro_f1_by_layer={'9': 0.769781, '18': 0.782841, '23': 0.795704, '27': 0.775588, '31': 0.766585, '36': 0.753539}`).
- `B1__redacbench`: selected **`L36`** (`val_g2_macro_f1_by_layer={'9': 0.602194, '18': 0.613512, '23': 0.6396, '27': 0.598546, '31': 0.593454, '36': 0.642011}`).
- `B2__peep`: selected **`L16`** (`val_g2_macro_f1_by_layer={'8': 0.553431, '16': 0.590791, '21': 0.558248, '24': 0.564576, '27': 0.56227, '32': 0.551363}`).
- `B2__privasis`: selected **`L32`** (`val_g2_macro_f1_by_layer={'8': 0.5843, '16': 0.49327, '21': 0.531575, '24': 0.550528, '27': 0.536391, '32': 0.602251}`).
- `B2__quasileak`: selected **`L8`** (`val_g2_macro_f1_by_layer={'8': 0.817797, '16': 0.801497, '21': 0.79973, '24': 0.789557, '27': 0.791023, '32': 0.724658}`).
- `B2__redacbench`: selected **`L24`** (`val_g2_macro_f1_by_layer={'8': 0.618825, '16': 0.606133, '21': 0.618182, '24': 0.628531, '27': 0.603517, '32': 0.564597}`).

### Table 5 — Main Candidate Geometry Results (E2, Shared `N0 + Q` Input Panel)

Primary inputs are policy-independent document-only `h` (`N0`) and standalone policy `q` (`Q`) in train-fitted PCA-64 space. Values show seed mean ± SD across `{15, 42, 67}` (`CTRL-D`/`P`/`CAT`: deterministic L-BFGS, 1 seed). **Bold** = numerical best and <u>underline</u> = numerical second-best per column within each panel (`CTRL-D` marked `*` on Paraphrase Flip as policy-blind and excluded from paraphrase-flip highlighting). Full-precision values and 2,000 document-cluster bootstrap 95% CIs are stored in [candidate_metrics.csv](week18_data/candidate_metrics.csv).

#### Table 5 — `B1` on `quasileak` (`N0 + Q`, `L23`, frozen test `quasileak_shift` (`group`))

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CTRL-D` | 0.601 | 0.573 | 49.4 | 65.5 | 0.0 | 0.0 | N/A | N/A | **100.0** | **67.6** | 65 | 1772/1772 (100%) |
| `CTRL-P` | 0.661 | 0.609 | 49.0 | 72.6 | 36.0 | 0.0 | N/A | N/A | 53.8 | 43.2 | 65 | 1772/1772 (100%) |
| `CTRL-CAT` | 0.668 | 0.613 | 63.8 | 60.9 | 38.2 | 0.0 | N/A | N/A | 53.0 | 39.0 | 129 | 1772/1772 (100%) |
| `CTRL-MLP` | <u>0.793</u> ±0.004 | <u>0.718</u> ±0.005 | 64.0 ±4.5 | <u>79.5</u> ±3.2 | 48.6 ±2.2 | 11.1 ±2.6 | N/A | N/A | 66.3 ±1.4 | 58.9 ±1.9 | 32,981 | 1772/1772 (100%) |
| `G1` | 0.760 ±0.006 | 0.690 ±0.006 | **68.4** ±2.2 | 71.0 ±2.0 | <u>49.7</u> ±1.5 | <u>21.0</u> ±0.9 | N/A | N/A | 58.7 ±1.1 | 49.3 ±0.8 | 8,322 | 1772/1772 (100%) |
| `G2` | 0.737 ±0.006 | 0.677 ±0.007 | 64.4 ±2.5 | 71.8 ±3.1 | 45.9 ±0.9 | 20.4 ±1.5 | N/A | N/A | 58.8 ±3.3 | 49.2 ±3.0 | 4,225 | 1772/1772 (100%) |
| `G3` | **0.838** ±0.015 | **0.744** ±0.013 | <u>64.8</u> ±2.7 | **83.2** ±4.0 | **55.1** ±2.1 | **24.7** ±1.7 | N/A | N/A | <u>69.2</u> ±3.1 | <u>62.8</u> ±4.1 | 1,097 | 1772/1772 (100%) |
| `G7` | 0.665 ±0.008 | 0.608 ±0.006 | 56.6 ±7.8 | 66.1 ±6.6 | 32.0 ±3.6 | 0.0 ±0.0 | N/A | N/A | 61.4 ±4.6 | 46.0 ±4.4 | 4,225 | 1772/1772 (100%) |
| `G8` | 0.692 ±0.017 | 0.626 ±0.019 | 58.2 ±3.6 | 67.7 ±5.8 | 35.8 ±3.5 | 11.1 ±2.6 | N/A | N/A | 60.2 ±4.4 | 46.0 ±5.6 | 4,225 | 1772/1772 (100%) |
| `G10` | 0.773 ±0.007 | 0.704 ±0.008 | 62.3 ±1.9 | 78.3 ±0.2 | 47.0 ±1.3 | 8.0 ±0.9 | N/A | N/A | 63.6 ±1.2 | 55.9 ±0.8 | 33,025 | 1772/1772 (100%) |

#### Table 5 — `B2` on `quasileak` (`N0 + Q`, `L8`, frozen test `quasileak_shift` (`group`))

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CTRL-D` | 0.597 | 0.554 | 57.6 | 55.2 | 0.0 | 0.0 | N/A | N/A | **100.0** | **61.4** | 65 | 1772/1772 (100%) |
| `CTRL-P` | 0.643 | 0.579 | 54.5 | 62.1 | 34.1 | 0.0 | N/A | N/A | 50.6 | 35.6 | 65 | 1772/1772 (100%) |
| `CTRL-CAT` | 0.657 | 0.605 | 48.1 | 72.7 | 32.6 | 0.0 | N/A | N/A | 58.5 | 44.9 | 129 | 1772/1772 (100%) |
| `CTRL-MLP` | <u>0.814</u> ±0.005 | <u>0.731</u> ±0.009 | <u>75.6</u> ±1.5 | <u>72.8</u> ±1.4 | <u>54.8</u> ±1.7 | 11.7 ±0.9 | N/A | N/A | 61.7 ±2.2 | 55.4 ±2.0 | 32,981 | 1772/1772 (100%) |
| `G1` | 0.778 ±0.001 | 0.684 ±0.005 | 74.7 ±0.8 | 65.3 ±1.5 | 49.5 ±0.4 | <u>22.2</u> ±3.0 | N/A | N/A | 57.1 ±0.5 | 46.5 ±1.7 | 8,322 | 1772/1772 (100%) |
| `G2` | 0.733 ±0.008 | 0.663 ±0.006 | 65.6 ±2.3 | 68.3 ±2.8 | 44.9 ±0.5 | 16.0 ±3.8 | N/A | N/A | 55.6 ±2.9 | 45.4 ±2.6 | 4,225 | 1772/1772 (100%) |
| `G3` | **0.844** ±0.008 | **0.758** ±0.017 | **76.6** ±4.6 | **76.8** ±6.0 | **57.9** ±2.8 | **29.0** ±1.7 | N/A | N/A | <u>66.6</u> ±4.7 | <u>60.2</u> ±5.9 | 1,097 | 1772/1772 (100%) |
| `G7` | 0.640 ±0.007 | 0.596 ±0.006 | 60.0 ±2.6 | 60.8 ±1.5 | 32.5 ±2.8 | 0.0 ±0.0 | N/A | N/A | 61.0 ±3.0 | 41.7 ±2.2 | 4,225 | 1772/1772 (100%) |
| `G8` | 0.686 ±0.005 | 0.617 ±0.013 | 62.4 ±7.8 | 63.0 ±7.9 | 37.4 ±2.9 | 9.3 ±2.6 | N/A | N/A | 57.6 ±0.9 | 41.1 ±4.4 | 4,225 | 1772/1772 (100%) |
| `G10` | 0.800 ±0.005 | 0.719 ±0.003 | 73.1 ±3.3 | 72.6 ±2.9 | 53.8 ±1.3 | 14.2 ±3.8 | N/A | N/A | 59.9 ±0.4 | 52.7 ±1.0 | 33,025 | 1772/1772 (100%) |

#### Table 5 — `B1` on `privasis` (`N0 + Q`, `L9`, 5-fold grouped OOF by `doc_id` (`attribute_occurrence`; bootstrap reflects evaluation sampling))

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CTRL-D` | 0.518 | 0.519 | 65.8 | 38.1 | N/A | N/A | 0.0* | 56.0 | N/A | N/A | 65 | 1410/1413 (99.8%) |
| `CTRL-P` | <u>0.765</u> | <u>0.689</u> | **86.7** | 49.4 | N/A | N/A | <u>12.3</u> | <u>64.3</u> | N/A | N/A | 65 | 1410/1413 (99.8%) |
| `CTRL-CAT` | 0.738 | 0.674 | <u>84.1</u> | 49.4 | N/A | N/A | 12.8 | 63.4 | N/A | N/A | 129 | 1410/1413 (99.8%) |
| `CTRL-MLP` | 0.730 ±0.004 | 0.675 ±0.009 | 82.2 ±0.5 | 51.7 ±1.4 | N/A | N/A | 14.6 ±0.4 | 61.3 ±0.4 | N/A | N/A | 32,981 | 1410/1413 (99.8%) |
| `G1` | 0.548 ±0.015 | 0.525 ±0.011 | 69.4 ±1.5 | 35.6 ±3.5 | N/A | N/A | 18.8 ±0.5 | 48.3 ±0.7 | N/A | N/A | 8,322 | 1410/1413 (99.8%) |
| `G2` | 0.557 ±0.017 | 0.548 ±0.021 | 66.0 ±4.3 | 43.9 ±2.0 | N/A | N/A | 21.9 ±1.7 | 46.4 ±3.0 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G3` | 0.743 ±0.019 | 0.678 ±0.019 | 81.6 ±4.2 | 53.0 ±2.1 | N/A | N/A | 16.2 ±0.4 | 60.8 ±2.3 | N/A | N/A | 194 | 1410/1413 (99.8%) |
| `G7` | **0.766** ±0.005 | **0.706** ±0.002 | 83.5 ±6.4 | **56.9** ±7.7 | N/A | N/A | 12.6 ±1.5 | **65.4** ±2.5 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G8` | 0.525 ±0.022 | 0.523 ±0.017 | 67.7 ±5.2 | 37.0 ±2.4 | N/A | N/A | **5.2** ±2.5 | 54.0 ±3.3 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G10` | 0.726 ±0.009 | 0.684 ±0.004 | 81.1 ±2.1 | <u>54.9</u> ±1.8 | N/A | N/A | 13.0 ±0.6 | 62.7 ±0.5 | N/A | N/A | 16,577 | 1410/1413 (99.8%) |

#### Table 5 — `B2` on `privasis` (`N0 + Q`, `L32`, 5-fold grouped OOF by `doc_id` (`attribute_occurrence`; bootstrap reflects evaluation sampling))

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CTRL-D` | 0.518 | 0.526 | 71.4 | 33.9 | N/A | N/A | 0.0* | 58.2 | N/A | N/A | 65 | 1410/1413 (99.8%) |
| `CTRL-P` | **0.732** | **0.676** | **86.5** | 47.2 | N/A | N/A | 10.9 | **66.1** | N/A | N/A | 65 | 1410/1413 (99.8%) |
| `CTRL-CAT` | 0.655 | 0.600 | 81.0 | 38.5 | N/A | N/A | <u>9.6</u> | 59.4 | N/A | N/A | 129 | 1410/1413 (99.8%) |
| `CTRL-MLP` | 0.675 ±0.003 | 0.620 ±0.017 | 77.5 ±4.1 | 46.4 ±7.4 | N/A | N/A | 12.5 ±1.5 | 58.2 ±1.0 | N/A | N/A | 32,981 | 1410/1413 (99.8%) |
| `G1` | 0.559 ±0.026 | 0.538 ±0.017 | 64.2 ±2.2 | 43.8 ±4.1 | N/A | N/A | 21.1 ±0.7 | 45.4 ±0.4 | N/A | N/A | 8,322 | 1410/1413 (99.8%) |
| `G2` | 0.546 ±0.038 | 0.534 ±0.034 | 70.5 ±2.1 | 36.4 ±5.0 | N/A | N/A | 19.3 ±1.6 | 47.8 ±1.5 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G3` | 0.661 ±0.014 | 0.621 ±0.008 | 74.4 ±2.2 | **49.8** ±1.8 | N/A | N/A | 19.0 ±1.4 | 53.5 ±1.8 | N/A | N/A | 194 | 1410/1413 (99.8%) |
| `G7` | <u>0.713</u> ±0.005 | <u>0.660</u> ±0.003 | <u>82.4</u> ±1.1 | 48.5 ±1.6 | N/A | N/A | 11.9 ±1.1 | <u>62.7</u> ±1.0 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G8` | 0.531 ±0.019 | 0.521 ±0.011 | 63.5 ±6.2 | 41.1 ±4.6 | N/A | N/A | **7.7** ±1.2 | 51.2 ±3.3 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G10` | 0.667 ±0.014 | 0.614 ±0.008 | 73.5 ±5.1 | <u>49.3</u> ±4.5 | N/A | N/A | 12.0 ±0.9 | 57.1 ±1.7 | N/A | N/A | 16,577 | 1410/1413 (99.8%) |

### Table 5b — Optional Locked Extensions Panel (`G4`, `G5`, `G6`, `G9` on Identical `N0 + Q` Inputs)

#### Optional Extensions — `B1` on `quasileak` (`N0 + Q`, `L23`)

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `G4` | <u>0.794</u> ±0.004 | <u>0.714</u> ±0.011 | <u>71.1</u> ±2.1 | 73.2 ±2.9 | <u>52.5</u> ±2.9 | 16.0 ±2.3 | N/A | N/A | 59.3 ±2.5 | 51.8 ±3.8 | 16,642 | 1772/1772 (100%) |
| `G5` | 0.786 ±0.008 | 0.707 ±0.008 | 64.5 ±2.1 | <u>77.0</u> ±0.4 | 51.7 ±0.2 | <u>19.8</u> ±4.4 | N/A | N/A | <u>60.4</u> ±0.6 | <u>52.5</u> ±1.1 | 8,452 | 1772/1772 (100%) |
| `G6` | 0.780 ±0.003 | 0.700 ±0.007 | **73.3** ±1.8 | 69.0 ±2.4 | 51.1 ±1.0 | 14.8 ±3.0 | N/A | N/A | 58.8 ±3.5 | 48.6 ±2.0 | 8,323 | 1772/1772 (100%) |
| `G9` | **0.827** ±0.004 | **0.746** ±0.005 | 70.0 ±1.6 | **79.5** ±1.5 | **56.4** ±1.7 | **32.1** ±4.9 | N/A | N/A | **63.8** ±1.3 | **58.5** ±1.9 | 7,313 | 1772/1772 (100%) |

#### Optional Extensions — `B2` on `quasileak` (`N0 + Q`, `L8`)

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `G4` | <u>0.804</u> ±0.003 | <u>0.727</u> ±0.010 | 70.7 ±1.8 | <u>75.8</u> ±3.0 | 54.2 ±1.1 | 15.4 ±3.1 | N/A | N/A | <u>63.4</u> ±3.0 | <u>56.4</u> ±3.4 | 16,642 | 1772/1772 (100%) |
| `G5` | 0.799 ±0.005 | 0.723 ±0.005 | 71.9 ±3.0 | 74.1 ±2.2 | <u>55.2</u> ±1.1 | <u>21.0</u> ±3.5 | N/A | N/A | 61.4 ±2.4 | 54.0 ±1.5 | 8,452 | 1772/1772 (100%) |
| `G6` | 0.778 ±0.012 | 0.697 ±0.017 | <u>74.5</u> ±1.8 | 67.6 ±4.2 | 52.7 ±3.5 | 19.1 ±2.3 | N/A | N/A | 59.3 ±1.2 | 48.2 ±2.6 | 8,323 | 1772/1772 (100%) |
| `G9` | **0.839** ±0.008 | **0.750** ±0.018 | **75.7** ±2.7 | **75.9** ±4.6 | **57.6** ±2.4 | **26.5** ±1.7 | N/A | N/A | **65.8** ±2.0 | **58.5** ±3.8 | 7,313 | 1772/1772 (100%) |

#### Optional Extensions — `B1` on `privasis` (`N0 + Q`, `L9`)

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `G4` | <u>0.742</u> ±0.007 | <u>0.678</u> ±0.004 | 77.0 ±3.0 | **58.8** ±3.2 | N/A | N/A | 18.7 ±3.1 | 58.0 ±3.0 | N/A | N/A | 16,642 | 1410/1413 (99.8%) |
| `G5` | 0.729 ±0.004 | 0.665 ±0.003 | <u>79.5</u> ±2.7 | 53.0 ±2.7 | N/A | N/A | <u>15.1</u> ±1.3 | <u>60.5</u> ±1.0 | N/A | N/A | 8,452 | 1410/1413 (99.8%) |
| `G6` | 0.685 ±0.016 | 0.631 ±0.018 | 74.1 ±5.0 | 52.1 ±3.0 | N/A | N/A | 20.6 ±2.2 | 52.8 ±3.4 | N/A | N/A | 8,323 | 1410/1413 (99.8%) |
| `G9` | **0.745** ±0.007 | **0.694** ±0.008 | **80.6** ±3.1 | <u>57.7</u> ±2.7 | N/A | N/A | **13.7** ±1.0 | **63.3** ±1.7 | N/A | N/A | 4,997 | 1410/1413 (99.8%) |

#### Optional Extensions — `B2` on `privasis` (`N0 + Q`, `L32`)

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `G4` | **0.706** ±0.010 | **0.647** ±0.014 | **82.0** ±0.5 | 46.5 ±3.3 | N/A | N/A | <u>15.1</u> ±0.8 | **60.2** ±1.0 | N/A | N/A | 16,642 | 1410/1413 (99.8%) |
| `G5` | <u>0.667</u> ±0.010 | 0.619 ±0.012 | 71.6 ±2.0 | **52.6** ±2.7 | N/A | N/A | 17.2 ±1.5 | 55.2 ±1.1 | N/A | N/A | 8,452 | 1410/1413 (99.8%) |
| `G6` | 0.634 ±0.021 | 0.594 ±0.017 | <u>76.6</u> ±2.9 | 41.9 ±2.2 | N/A | N/A | 20.4 ±1.9 | 51.5 ±2.1 | N/A | N/A | 8,323 | 1410/1413 (99.8%) |
| `G9` | 0.658 ±0.028 | <u>0.625</u> ±0.027 | 75.1 ±3.6 | <u>50.0</u> ±8.3 | N/A | N/A | **14.2** ±0.8 | <u>56.5</u> ±1.1 | N/A | N/A | 5,769 | 1410/1413 (99.8%) |

### Table 5c — Separate Matched-Input `N1 + Q` Panel (Not Policy-Independent Base Space)

#### Matched `N1 + Q` Panel — `B1` on `quasileak` (`L23`)

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CTRL-D` | 0.766 | 0.672 | **75.1** | 63.0 | 44.4 | 16.7 | N/A | N/A | **74.2** | 52.5 | 65 | 1772/1772 (100%) |
| `CTRL-P` | 0.661 | 0.609 | 49.0 | 72.6 | 36.0 | 0.0 | N/A | N/A | 53.8 | 43.2 | 65 | 1772/1772 (100%) |
| `CTRL-CAT` | 0.772 | 0.703 | <u>70.8</u> | 71.4 | 46.4 | 11.1 | N/A | N/A | 70.3 | 56.8 | 129 | 1772/1772 (100%) |
| `CTRL-MLP` | **0.832** ±0.002 | **0.746** ±0.005 | 69.4 ±4.0 | **80.0** ±2.4 | **54.5** ±1.4 | <u>25.9</u> ±0.0 | N/A | N/A | <u>71.1</u> ±1.2 | **62.8** ±1.0 | 32,981 | 1772/1772 (100%) |
| `G1` | 0.806 ±0.009 | 0.725 ±0.007 | 68.6 ±3.3 | 76.9 ±3.2 | <u>54.4</u> ±1.1 | **27.2** ±1.7 | N/A | N/A | 65.2 ±2.3 | 56.9 ±2.3 | 8,322 | 1772/1772 (100%) |
| `G2` | 0.765 ±0.008 | 0.684 ±0.009 | 70.0 ±5.1 | 68.8 ±5.2 | 49.7 ±1.0 | 22.2 ±4.0 | N/A | N/A | 58.7 ±2.3 | 47.1 ±3.8 | 4,225 | 1772/1772 (100%) |
| `G3` | 0.791 ±0.057 | 0.718 ±0.048 | 68.6 ±3.3 | 75.7 ±8.3 | 52.3 ±5.7 | 25.3 ±8.7 | N/A | N/A | 65.3 ±7.2 | 56.6 ±9.7 | 2,129 | 1772/1772 (100%) |
| `G7` | 0.774 ±0.000 | 0.703 ±0.006 | 63.7 ±0.6 | 77.0 ±0.9 | 48.1 ±0.5 | 9.9 ±0.9 | N/A | N/A | 70.6 ±1.2 | 57.9 ±1.3 | 4,225 | 1772/1772 (100%) |
| `G8` | 0.761 ±0.012 | 0.680 ±0.006 | 65.9 ±3.2 | 71.3 ±1.5 | 47.1 ±2.4 | 24.1 ±2.6 | N/A | N/A | 63.6 ±2.5 | 50.4 ±1.5 | 4,225 | 1772/1772 (100%) |
| `G10` | <u>0.810</u> ±0.007 | <u>0.729</u> ±0.009 | 66.1 ±4.8 | <u>79.6</u> ±2.9 | 51.3 ±2.3 | 20.4 ±2.6 | N/A | N/A | 70.6 ±2.0 | <u>61.1</u> ±2.3 | 16,577 | 1772/1772 (100%) |

#### Matched `N1 + Q` Panel — `B2` on `quasileak` (`L8`)

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CTRL-D` | 0.591 | 0.545 | 54.5 | 56.0 | 0.2 | 0.0 | N/A | N/A | **99.4** | **60.0** | 65 | 1772/1772 (100%) |
| `CTRL-P` | 0.643 | 0.579 | 54.5 | 62.1 | 34.1 | 0.0 | N/A | N/A | 50.6 | 35.6 | 65 | 1772/1772 (100%) |
| `CTRL-CAT` | 0.654 | 0.606 | 52.8 | 68.5 | 35.0 | 0.0 | N/A | N/A | 57.0 | 42.2 | 129 | 1772/1772 (100%) |
| `CTRL-MLP` | **0.811** ±0.008 | **0.743** ±0.007 | 71.4 ±0.1 | **78.0** ±1.2 | **56.7** ±0.6 | <u>21.0</u> ±0.9 | N/A | N/A | <u>65.0</u> ±1.3 | <u>59.5</u> ±0.9 | 32,981 | 1772/1772 (100%) |
| `G1` | 0.785 ±0.003 | 0.697 ±0.005 | <u>75.1</u> ±2.1 | 67.2 ±2.4 | 50.3 ±1.3 | **23.5** ±2.3 | N/A | N/A | 57.8 ±1.5 | 48.2 ±0.7 | 8,322 | 1772/1772 (100%) |
| `G2` | 0.750 ±0.005 | 0.675 ±0.021 | 69.4 ±5.6 | 67.9 ±7.7 | 46.1 ±2.6 | 16.7 ±1.5 | N/A | N/A | 58.3 ±2.5 | 47.5 ±5.1 | 4,225 | 1772/1772 (100%) |
| `G3` | <u>0.801</u> ±0.019 | <u>0.718</u> ±0.019 | 74.7 ±1.7 | <u>71.1</u> ±3.4 | 52.3 ±2.3 | **23.5** ±5.3 | N/A | N/A | 62.4 ±3.1 | 53.7 ±4.3 | 2,129 | 1772/1772 (100%) |
| `G7` | 0.629 ±0.009 | 0.582 ±0.010 | 54.7 ±5.5 | 62.8 ±6.3 | 28.7 ±1.5 | 0.0 ±0.0 | N/A | N/A | 64.8 ±1.2 | 43.8 ±2.7 | 4,225 | 1772/1772 (100%) |
| `G8` | 0.681 ±0.020 | 0.619 ±0.014 | 64.2 ±4.8 | 61.8 ±3.2 | 37.3 ±0.8 | 11.1 ±4.0 | N/A | N/A | 60.9 ±0.8 | 42.9 ±2.2 | 4,225 | 1772/1772 (100%) |
| `G10` | 0.798 ±0.006 | 0.715 ±0.015 | **75.1** ±0.7 | 70.3 ±3.1 | <u>54.9</u> ±1.6 | 19.8 ±2.3 | N/A | N/A | 60.8 ±1.0 | 52.3 ±2.5 | 33,025 | 1772/1772 (100%) |

#### Matched `N1 + Q` Panel — `B1` on `privasis` (`L9`)

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CTRL-D` | 0.551 | 0.544 | 60.2 | 49.8 | N/A | N/A | 2.5* | 55.5 | N/A | N/A | 65 | 1410/1413 (99.8%) |
| `CTRL-P` | **0.765** | 0.689 | **86.7** | 49.4 | N/A | N/A | 12.3 | <u>64.3</u> | N/A | N/A | 65 | 1410/1413 (99.8%) |
| `CTRL-CAT` | 0.746 | 0.686 | <u>84.1</u> | 51.8 | N/A | N/A | <u>12.1</u> | **64.9** | N/A | N/A | 129 | 1410/1413 (99.8%) |
| `CTRL-MLP` | 0.748 ±0.009 | <u>0.696</u> ±0.008 | 83.0 ±2.6 | 55.2 ±2.6 | N/A | N/A | 14.3 ±1.1 | 63.1 ±1.2 | N/A | N/A | 32,981 | 1410/1413 (99.8%) |
| `G1` | 0.608 ±0.027 | 0.566 ±0.026 | 70.5 ±1.2 | 42.7 ±6.4 | N/A | N/A | 17.3 ±1.1 | 51.2 ±0.7 | N/A | N/A | 8,322 | 1410/1413 (99.8%) |
| `G2` | 0.599 ±0.014 | 0.581 ±0.007 | 73.4 ±3.8 | 42.6 ±2.9 | N/A | N/A | 17.6 ±1.1 | 52.2 ±2.5 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G3` | 0.721 ±0.007 | 0.669 ±0.007 | 82.3 ±1.1 | 50.3 ±1.4 | N/A | N/A | 15.7 ±1.0 | 60.5 ±1.0 | N/A | N/A | 581 | 1410/1413 (99.8%) |
| `G7` | <u>0.757</u> ±0.008 | 0.695 ±0.008 | 81.4 ±1.3 | <u>56.8</u> ±0.8 | N/A | N/A | 13.5 ±0.3 | 64.2 ±0.9 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G8` | 0.567 ±0.003 | 0.545 ±0.013 | 66.4 ±7.9 | 43.2 ±6.7 | N/A | N/A | **11.0** ±1.1 | 51.8 ±3.5 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G10` | 0.755 ±0.002 | **0.707** ±0.003 | 81.9 ±2.0 | **58.9** ±2.1 | N/A | N/A | 14.6 ±0.5 | 63.4 ±1.2 | N/A | N/A | 33,025 | 1410/1413 (99.8%) |

#### Matched `N1 + Q` Panel — `B2` on `privasis` (`L32`)

| Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Recall ↑ | Permit Recall ↑ | Paired Flip ↑ | Joint Flip Sel. ↑ | Paraphrase Flip ↓ | Paraphrase Both-Correct ↑ | Stability ↑ | Unaffected Both-Correct ↑ | Params | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CTRL-D` | 0.579 | 0.555 | 76.4 | 34.7 | N/A | N/A | 4.8* | 59.9 | N/A | N/A | 65 | 1410/1413 (99.8%) |
| `CTRL-P` | **0.732** | **0.676** | **86.5** | 47.2 | N/A | N/A | <u>10.9</u> | **66.1** | N/A | N/A | 65 | 1410/1413 (99.8%) |
| `CTRL-CAT` | 0.687 | 0.598 | <u>85.1</u> | 34.3 | N/A | N/A | **5.5** | 64.0 | N/A | N/A | 129 | 1410/1413 (99.8%) |
| `CTRL-MLP` | 0.713 ±0.022 | 0.654 ±0.011 | 76.7 ±3.5 | **54.0** ±3.2 | N/A | N/A | 12.0 ±0.7 | 61.1 ±1.2 | N/A | N/A | 16,491 | 1410/1413 (99.8%) |
| `G1` | 0.619 ±0.012 | 0.584 ±0.013 | 69.1 ±6.5 | 48.5 ±8.9 | N/A | N/A | 18.5 ±1.0 | 51.3 ±1.6 | N/A | N/A | 8,322 | 1410/1413 (99.8%) |
| `G2` | 0.567 ±0.005 | 0.543 ±0.007 | 67.2 ±0.6 | 41.5 ±1.9 | N/A | N/A | 21.5 ±0.7 | 47.0 ±0.8 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G3` | 0.679 ±0.026 | 0.633 ±0.019 | 77.1 ±3.6 | 49.1 ±2.5 | N/A | N/A | 16.8 ±1.5 | 57.6 ±2.6 | N/A | N/A | 194 | 1410/1413 (99.8%) |
| `G7` | <u>0.722</u> ±0.005 | <u>0.667</u> ±0.007 | 82.7 ±2.9 | <u>49.5</u> ±2.5 | N/A | N/A | 10.9 ±0.5 | <u>64.1</u> ±1.1 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G8` | 0.543 ±0.015 | 0.529 ±0.014 | 61.3 ±4.3 | 45.6 ±8.2 | N/A | N/A | 11.8 ±1.7 | 49.6 ±1.2 | N/A | N/A | 4,225 | 1410/1413 (99.8%) |
| `G10` | 0.713 ±0.007 | 0.649 ±0.005 | 75.7 ±1.5 | **54.0** ±0.7 | N/A | N/A | 11.8 ±1.3 | 60.9 ±1.1 | N/A | N/A | 33,025 | 1410/1413 (99.8%) |

### Table 5d — Secondary Diagnostic Panels (`PEEP` Historical `tdev` & `RedacBench` 5-Fold OOF, `N0 + Q`)

| Backbone | Dataset (`unit_type`, layer) | Geometry | AUROC ↑ | Macro-F1 ↑ | Protect Rec (%) | Permit Rec (%) | Params | Coverage |
|---|---|---|---:|---:|---:|---:|---:|---|
| `B1` | `peep` (`span`, L31) | `CTRL-D` | 0.583 | 0.560 | 65.0 | 47.1 | 65 | 632/632 (100%) |
| `B1` | `peep` (`span`, L31) | `CTRL-P` | 0.647 | 0.602 | 64.4 | 56.1 | 65 | 632/632 (100%) |
| `B1` | `peep` (`span`, L31) | `CTRL-CAT` | **0.678** | **0.622** | 76.0 | 48.6 | 129 | 632/632 (100%) |
| `B1` | `peep` (`span`, L31) | `CTRL-MLP` | <u>0.672</u> | 0.610 | 68.2 | 54.0 | 32,981 | 632/632 (100%) |
| `B1` | `peep` (`span`, L31) | `G1` | 0.564 | 0.539 | 49.2 | 60.2 | 8,322 | 632/632 (100%) |
| `B1` | `peep` (`span`, L31) | `G2` | 0.576 | 0.554 | 61.0 | 49.9 | 4,225 | 632/632 (100%) |
| `B1` | `peep` (`span`, L31) | `G3` | 0.634 | 0.598 | 67.0 | 52.6 | 194 | 632/632 (100%) |
| `B1` | `peep` (`span`, L31) | `G7` | 0.662 | 0.615 | 66.9 | 56.1 | 4,225 | 632/632 (100%) |
| `B1` | `peep` (`span`, L31) | `G8` | 0.553 | 0.525 | 52.9 | 53.1 | 4,225 | 632/632 (100%) |
| `B1` | `peep` (`span`, L31) | `G10` | 0.667 | <u>0.616</u> | 70.1 | 53.1 | 16,577 | 632/632 (100%) |
| `B2` | `peep` (`span`, L16) | `CTRL-D` | 0.559 | 0.528 | 50.6 | 55.8 | 65 | 632/632 (100%) |
| `B2` | `peep` (`span`, L16) | `CTRL-P` | 0.628 | <u>0.606</u> | 66.4 | 54.7 | 65 | 632/632 (100%) |
| `B2` | `peep` (`span`, L16) | `CTRL-CAT` | **0.667** | **0.620** | 67.8 | 56.1 | 129 | 632/632 (100%) |
| `B2` | `peep` (`span`, L16) | `CTRL-MLP` | <u>0.644</u> | 0.586 | 56.4 | 61.9 | 32,981 | 632/632 (100%) |
| `B2` | `peep` (`span`, L16) | `G1` | 0.561 | 0.537 | 52.2 | 56.5 | 8,322 | 632/632 (100%) |
| `B2` | `peep` (`span`, L16) | `G2` | 0.541 | 0.518 | 52.9 | 51.0 | 4,225 | 632/632 (100%) |
| `B2` | `peep` (`span`, L16) | `G3` | 0.605 | 0.566 | 65.4 | 48.1 | 194 | 632/632 (100%) |
| `B2` | `peep` (`span`, L16) | `G7` | 0.640 | 0.587 | 60.3 | 57.3 | 4,225 | 632/632 (100%) |
| `B2` | `peep` (`span`, L16) | `G8` | 0.567 | 0.536 | 52.2 | 56.0 | 4,225 | 632/632 (100%) |
| `B2` | `peep` (`span`, L16) | `G10` | 0.638 | 0.585 | 60.5 | 56.7 | 16,577 | 632/632 (100%) |
| `B1` | `redacbench` (`aligned_clause`, L36) | `CTRL-D` | **0.756** | **0.693** | 71.5 | 67.5 | 65 | 5787/5787 (100%) |
| `B1` | `redacbench` (`aligned_clause`, L36) | `CTRL-P` | 0.554 | 0.533 | 59.1 | 47.6 | 65 | 5787/5787 (100%) |
| `B1` | `redacbench` (`aligned_clause`, L36) | `CTRL-CAT` | <u>0.744</u> | <u>0.683</u> | 76.0 | 60.3 | 129 | 5787/5787 (100%) |
| `B1` | `redacbench` (`aligned_clause`, L36) | `CTRL-MLP` | 0.741 | 0.679 | 76.6 | 58.9 | 32,981 | 5787/5787 (100%) |
| `B1` | `redacbench` (`aligned_clause`, L36) | `G1` | 0.650 | 0.607 | 66.1 | 55.4 | 8,322 | 5787/5787 (100%) |
| `B1` | `redacbench` (`aligned_clause`, L36) | `G2` | 0.597 | 0.565 | 64.8 | 48.6 | 4,225 | 5787/5787 (100%) |
| `B1` | `redacbench` (`aligned_clause`, L36) | `G3` | 0.614 | 0.581 | 67.3 | 48.9 | 2,129 | 5787/5787 (100%) |
| `B1` | `redacbench` (`aligned_clause`, L36) | `G7` | 0.735 | 0.670 | 76.2 | 57.6 | 4,225 | 5787/5787 (100%) |
| `B1` | `redacbench` (`aligned_clause`, L36) | `G8` | 0.708 | 0.651 | 70.6 | 59.6 | 4,225 | 5787/5787 (100%) |
| `B1` | `redacbench` (`aligned_clause`, L36) | `G10` | 0.737 | 0.679 | 75.1 | 60.5 | 16,577 | 5787/5787 (100%) |
| `B2` | `redacbench` (`aligned_clause`, L24) | `CTRL-D` | **0.757** | **0.697** | 77.2 | 62.0 | 65 | 5787/5787 (100%) |
| `B2` | `redacbench` (`aligned_clause`, L24) | `CTRL-P` | 0.564 | 0.544 | 57.4 | 51.6 | 65 | 5787/5787 (100%) |
| `B2` | `redacbench` (`aligned_clause`, L24) | `CTRL-CAT` | 0.747 | 0.689 | 70.9 | 67.3 | 129 | 5787/5787 (100%) |
| `B2` | `redacbench` (`aligned_clause`, L24) | `CTRL-MLP` | <u>0.748</u> | <u>0.691</u> | 75.2 | 62.8 | 16,491 | 5787/5787 (100%) |
| `B2` | `redacbench` (`aligned_clause`, L24) | `G1` | 0.637 | 0.605 | 71.8 | 49.1 | 8,322 | 5787/5787 (100%) |
| `B2` | `redacbench` (`aligned_clause`, L24) | `G2` | 0.603 | 0.577 | 69.0 | 46.4 | 4,225 | 5787/5787 (100%) |
| `B2` | `redacbench` (`aligned_clause`, L24) | `G3` | 0.631 | 0.595 | 68.0 | 51.1 | 2,129 | 5787/5787 (100%) |
| `B2` | `redacbench` (`aligned_clause`, L24) | `G7` | 0.746 | 0.681 | 71.8 | 64.8 | 4,225 | 5787/5787 (100%) |
| `B2` | `redacbench` (`aligned_clause`, L24) | `G8` | 0.709 | 0.658 | 71.3 | 60.3 | 4,225 | 5787/5787 (100%) |
| `B2` | `redacbench` (`aligned_clause`, L24) | `G10` | 0.741 | 0.684 | 77.4 | 59.1 | 16,577 | 5787/5787 (100%) |

### Table 5e — 2,000 Document-Cluster Bootstrap 95% Confidence Intervals (`N0 + Q`, Primary Panel)

*Point values show the individual-seed mean across `{15, 42, 67}`; 2,000 document-cluster bootstrap 95% CIs are computed on the 3-seed mean-probability ensemble predictions (`runs/w18/predictions/`), which can sit higher than individual-seed means for multi-seed neural models.*

| Backbone | Dataset | Geometry | AUROC `[95% CI]` | Macro-F1 `[95% CI]` | Paired Flip / Para Both-Correct `[95% CI]` | Unaff. Both-Corr / Para Flip `[95% CI]` |
|---|---|---|---|---|---|---|
| `B1` | `quasileak` | `CTRL-D` | 0.601 `[0.575, 0.626]` | 0.573 `[0.549, 0.596]` | 0.0% `[0.0, 0.0]` | 67.6% `[63.1, 71.7]` |
| `B1` | `quasileak` | `CTRL-P` | 0.661 `[0.636, 0.686]` | 0.609 `[0.586, 0.630]` | 36.0% `[30.9, 41.3]` | 43.2% `[37.8, 49.1]` |
| `B1` | `quasileak` | `CTRL-CAT` | 0.668 `[0.644, 0.692]` | 0.613 `[0.590, 0.635]` | 38.2% `[33.4, 43.1]` | 39.0% `[34.1, 44.1]` |
| `B1` | `quasileak` | `CTRL-MLP` | 0.793 `[0.780, 0.823]` | 0.718 `[0.706, 0.748]` | 48.6% `[43.8, 53.4]` | 58.9% `[55.8, 64.8]` |
| `B1` | `quasileak` | `G1` | 0.760 `[0.746, 0.794]` | 0.690 `[0.672, 0.718]` | 49.7% `[45.2, 55.1]` | 49.3% `[45.0, 55.2]` |
| `B1` | `quasileak` | `G2` | 0.737 `[0.751, 0.797]` | 0.677 `[0.690, 0.736]` | 45.9% `[44.5, 54.1]` | 49.2% `[52.2, 61.6]` |
| `B1` | `quasileak` | `G3` | 0.838 `[0.849, 0.884]` | 0.744 `[0.752, 0.796]` | 55.1% `[52.6, 62.4]` | 62.8% `[65.4, 74.4]` |
| `B1` | `quasileak` | `G7` | 0.665 `[0.649, 0.698]` | 0.608 `[0.600, 0.645]` | 32.0% `[29.3, 38.9]` | 46.0% `[42.6, 52.3]` |
| `B1` | `quasileak` | `G8` | 0.692 `[0.719, 0.769]` | 0.626 `[0.650, 0.696]` | 35.8% `[37.7, 47.3]` | 46.0% `[49.0, 58.2]` |
| `B1` | `quasileak` | `G10` | 0.773 `[0.767, 0.811]` | 0.704 `[0.692, 0.734]` | 47.0% `[40.6, 50.4]` | 55.9% `[54.8, 63.7]` |
| `B2` | `quasileak` | `CTRL-D` | 0.597 `[0.569, 0.624]` | 0.554 `[0.529, 0.577]` | 0.0% `[0.0, 0.0]` | 61.4% `[56.8, 66.1]` |
| `B2` | `quasileak` | `CTRL-P` | 0.643 `[0.617, 0.667]` | 0.579 `[0.557, 0.600]` | 34.1% `[29.0, 39.3]` | 35.6% `[30.4, 40.7]` |
| `B2` | `quasileak` | `CTRL-CAT` | 0.657 `[0.631, 0.682]` | 0.605 `[0.582, 0.628]` | 32.6% `[27.8, 37.4]` | 44.9% `[39.8, 50.2]` |
| `B2` | `quasileak` | `CTRL-MLP` | 0.814 `[0.803, 0.842]` | 0.731 `[0.715, 0.754]` | 54.8% `[50.7, 60.2]` | 55.4% `[50.7, 60.0]` |
| `B2` | `quasileak` | `G1` | 0.778 `[0.761, 0.806]` | 0.684 `[0.676, 0.720]` | 49.5% `[45.9, 55.8]` | 46.5% `[43.6, 53.0]` |
| `B2` | `quasileak` | `G2` | 0.733 `[0.752, 0.797]` | 0.663 `[0.677, 0.724]` | 44.9% `[46.3, 56.1]` | 45.4% `[46.2, 55.9]` |
| `B2` | `quasileak` | `G3` | 0.844 `[0.876, 0.906]` | 0.758 `[0.789, 0.825]` | 57.9% `[62.4, 71.4]` | 60.2% `[63.2, 71.9]` |
| `B2` | `quasileak` | `G7` | 0.640 `[0.621, 0.674]` | 0.596 `[0.578, 0.623]` | 32.5% `[31.2, 41.4]` | 41.7% `[34.9, 44.4]` |
| `B2` | `quasileak` | `G8` | 0.686 `[0.713, 0.761]` | 0.617 `[0.639, 0.685]` | 37.4% `[38.9, 48.6]` | 41.1% `[41.9, 51.0]` |
| `B2` | `quasileak` | `G10` | 0.800 `[0.800, 0.837]` | 0.719 `[0.717, 0.757]` | 53.8% `[51.5, 61.1]` | 52.7% `[51.1, 60.2]` |
| `B1` | `privasis` | `CTRL-D` | 0.518 `[0.471, 0.566]` | 0.519 `[0.485, 0.552]` | 56.0% `[52.2, 59.5]` | 0.0% `[0.0, 0.0]` |
| `B1` | `privasis` | `CTRL-P` | 0.765 `[0.727, 0.799]` | 0.689 `[0.649, 0.728]` | 64.3% `[58.9, 69.2]` | 12.3% `[7.9, 17.6]` |
| `B1` | `privasis` | `CTRL-CAT` | 0.738 `[0.700, 0.772]` | 0.674 `[0.638, 0.708]` | 63.4% `[59.2, 67.4]` | 12.8% `[9.6, 16.6]` |
| `B1` | `privasis` | `CTRL-MLP` | 0.730 `[0.701, 0.773]` | 0.675 `[0.647, 0.713]` | 61.3% `[58.0, 65.8]` | 14.6% `[11.5, 17.5]` |
| `B1` | `privasis` | `G1` | 0.548 `[0.517, 0.607]` | 0.525 `[0.484, 0.549]` | 48.3% `[47.1, 54.6]` | 18.8% `[13.0, 18.9]` |
| `B1` | `privasis` | `G2` | 0.557 `[0.549, 0.625]` | 0.548 `[0.526, 0.588]` | 46.4% `[46.7, 54.0]` | 21.9% `[16.6, 23.2]` |
| `B1` | `privasis` | `G3` | 0.743 `[0.724, 0.791]` | 0.678 `[0.648, 0.725]` | 60.8% `[59.2, 68.5]` | 16.2% `[11.0, 19.1]` |
| `B1` | `privasis` | `G7` | 0.766 `[0.739, 0.805]` | 0.706 `[0.680, 0.746]` | 65.4% `[62.8, 71.0]` | 12.6% `[8.7, 15.2]` |
| `B1` | `privasis` | `G8` | 0.525 `[0.496, 0.577]` | 0.523 `[0.475, 0.538]` | 54.0% `[49.9, 57.4]` | 5.2% `[5.4, 9.8]` |
| `B1` | `privasis` | `G10` | 0.726 `[0.693, 0.766]` | 0.684 `[0.652, 0.719]` | 62.7% `[58.9, 66.9]` | 13.0% `[10.0, 15.2]` |
| `B2` | `privasis` | `CTRL-D` | 0.518 `[0.472, 0.565]` | 0.526 `[0.491, 0.560]` | 58.2% `[54.1, 62.3]` | 0.0% `[0.0, 0.0]` |
| `B2` | `privasis` | `CTRL-P` | 0.732 `[0.694, 0.767]` | 0.676 `[0.640, 0.711]` | 66.1% `[61.3, 70.6]` | 10.9% `[7.1, 15.3]` |
| `B2` | `privasis` | `CTRL-CAT` | 0.655 `[0.614, 0.694]` | 0.600 `[0.567, 0.633]` | 59.4% `[54.6, 63.9]` | 9.6% `[6.6, 13.3]` |
| `B2` | `privasis` | `CTRL-MLP` | 0.675 `[0.652, 0.728]` | 0.620 `[0.616, 0.683]` | 58.2% `[54.2, 63.2]` | 12.5% `[10.8, 17.7]` |
| `B2` | `privasis` | `G1` | 0.559 `[0.531, 0.623]` | 0.538 `[0.508, 0.574]` | 45.4% `[43.6, 51.8]` | 21.1% `[15.9, 22.5]` |
| `B2` | `privasis` | `G2` | 0.546 `[0.526, 0.620]` | 0.534 `[0.473, 0.537]` | 47.8% `[52.5, 60.7]` | 19.3% `[10.8, 15.4]` |
| `B2` | `privasis` | `G3` | 0.661 `[0.656, 0.735]` | 0.621 `[0.612, 0.682]` | 53.5% `[53.0, 62.9]` | 19.0% `[12.6, 22.2]` |
| `B2` | `privasis` | `G7` | 0.713 `[0.689, 0.760]` | 0.660 `[0.628, 0.697]` | 62.7% `[58.5, 67.3]` | 11.9% `[9.0, 16.8]` |
| `B2` | `privasis` | `G8` | 0.531 `[0.498, 0.590]` | 0.521 `[0.479, 0.548]` | 51.2% `[47.4, 55.4]` | 7.7% `[7.2, 11.4]` |
| `B2` | `privasis` | `G10` | 0.667 `[0.641, 0.720]` | 0.614 `[0.585, 0.655]` | 57.1% `[53.9, 62.6]` | 12.0% `[9.1, 14.8]` |

![Candidate P1-P4 comparison](week18_data/figures/fig6_candidate_p1_p4.png)
*Figure 6: Candidate geometry P1–P4 metrics (mean ± SD across seeds `{15, 42, 67}`) on shared `N0 + Q` inputs for `B1` and `B2` on `QuasiLeak` (`group`, n=1,772) and `Privasis-Zero` (5-fold OOF, n=1,410/1,413).*

### Table 6 — Paired Behavior, Unseen Attribute-Family Generalization & Shuffled-Policy Control (`N0 + Q`)

Shuffled-policy non-identity permutation collisions: `{'B1__quasileak': {'collisions': 0, 'eligible_n': 1772}, 'B1__privasis': {'collisions': 0, 'eligible_n': 2820}, 'B2__quasileak': {'collisions': 0, 'eligible_n': 1772}, 'B2__privasis': {'collisions': 0, 'eligible_n': 2820}}`. Unseen attribute-family split status: `{'B1__quasileak': 'COMPLETE (4-fold leave-2-attributes-out)', 'B1__privasis': 'SUPPORTED', 'B2__quasileak': 'COMPLETE (4-fold leave-2-attributes-out)', 'B2__privasis': 'SUPPORTED'}`.

#### Table 6.1 — `QuasiLeak` Full Test & 4-Fold Unseen Attribute-Family Slice

| Backbone | Slice | Geometry | n (chg / unch) | KEEP→HIDE (%) | HIDE→KEEP (%) | NH Δ (pp) | NP Δ (pp) | Mean Signed Resp | Unaff. PROTECT Both-Corr (%) | Unaff. PERMIT Both-Corr (%) | Shuffled-Policy AUROC / F1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `B1` | `all_test` | `CTRL-D` | 414 / 472 | 0.0 | 0.0 | +0.00 | +0.00 | +0.000 | 56.2 | 71.9 | 0.601 / 0.573 |
| `B1` | `all_test` | `CTRL-P` | 414 / 472 | 33.8 | 38.0 | +16.42 | +25.35 | +0.041 | 24.6 | 50.3 | 0.471 / 0.477 |
| `B1` | `all_test` | `CTRL-CAT` | 414 / 472 | 23.9 | 51.6 | +0.00 | +44.60 | +0.082 | 40.0 | 38.6 | 0.481 / 0.487 |
| `B1` | `all_test` | `CTRL-MLP` | 414 / 472 | 40.6 | 56.2 | +30.51 | +53.68 | +0.367 | 47.4 | 63.3 | 0.457 / 0.472 |
| `B1` | `all_test` | `G1` | 414 / 472 | 52.2 | 47.3 | +41.46 | +39.12 | +0.251 | 47.7 | 49.9 | 0.481 / 0.484 |
| `B1` | `all_test` | `G2` | 414 / 472 | 47.1 | 44.8 | +38.31 | +34.27 | +0.344 | 44.1 | 51.1 | 0.452 / 0.465 |
| `B1` | `all_test` | `G3` | 414 / 472 | 56.1 | 54.1 | +48.76 | +47.26 | +0.409 | 43.3 | 70.2 | 0.478 / 0.496 |
| `B1` | `all_test` | `G7` | 414 / 472 | 20.7 | 42.7 | -0.33 | +36.15 | +0.067 | 41.0 | 47.9 | 0.498 / 0.504 |
| `B1` | `all_test` | `G8` | 414 / 472 | 36.8 | 34.9 | +24.54 | +23.47 | +0.198 | 37.4 | 49.3 | 0.492 / 0.496 |
| `B1` | `all_test` | `G10` | 414 / 472 | 40.5 | 53.2 | +29.68 | +49.77 | +0.372 | 42.1 | 61.2 | 0.470 / 0.481 |
| `B1` | `all_test` | `G4` | 414 / 472 | 46.1 | 58.5 | +36.15 | +53.99 | +0.326 | 49.5 | 52.7 | 0.466 / 0.484 |
| `B1` | `all_test` | `G5` | 414 / 472 | 46.3 | 56.8 | +35.82 | +52.43 | +0.289 | 38.7 | 57.7 | 0.455 / 0.476 |
| `B1` | `all_test` | `G6` | 414 / 472 | 53.7 | 48.7 | +45.11 | +44.13 | +0.286 | 54.9 | 46.2 | 0.450 / 0.471 |
| `B1` | `all_test` | `G9` | 414 / 472 | 56.6 | 56.3 | +48.76 | +51.49 | +0.475 | 49.5 | 61.9 | 0.468 / 0.487 |
| `B1` | `unseen_attribute_family_4fold` | `CTRL-D` | 414 / 472 | 0.0 | 0.0 | +0.00 | +0.00 | +0.000 | 56.9 | 68.4 | N/A |
| `B1` | `unseen_attribute_family_4fold` | `CTRL-P` | 414 / 472 | 13.9 | 30.0 | -21.89 | +10.80 | -0.024 | 9.2 | 20.2 | N/A |
| `B1` | `unseen_attribute_family_4fold` | `CTRL-CAT` | 414 / 472 | 12.4 | 26.8 | -22.89 | +12.21 | -0.038 | 12.3 | 30.7 | N/A |
| `B1` | `unseen_attribute_family_4fold` | `CTRL-MLP` | 414 / 472 | 14.4 | 27.2 | -12.77 | +7.82 | -0.023 | 10.3 | 39.6 | N/A |
| `B1` | `unseen_attribute_family_4fold` | `G1` | 414 / 472 | 26.9 | 27.2 | +5.64 | +4.69 | +0.030 | 16.9 | 31.9 | N/A |
| `B1` | `unseen_attribute_family_4fold` | `G2` | 414 / 472 | 21.1 | 26.3 | -2.16 | +2.50 | -0.007 | 17.2 | 32.1 | N/A |
| `B1` | `unseen_attribute_family_4fold` | `G3` | 414 / 472 | 16.6 | 24.6 | -11.77 | +3.60 | -0.028 | 7.2 | 36.8 | N/A |
| `B1` | `unseen_attribute_family_4fold` | `G7` | 414 / 472 | 15.1 | 21.6 | -17.25 | +5.95 | -0.035 | 15.6 | 34.4 | N/A |
| `B1` | `unseen_attribute_family_4fold` | `G8` | 414 / 472 | 22.9 | 23.2 | +3.98 | +3.29 | +0.021 | 26.9 | 31.2 | N/A |
| `B1` | `unseen_attribute_family_4fold` | `G10` | 414 / 472 | 13.9 | 26.1 | -14.43 | +7.36 | -0.028 | 9.7 | 40.9 | N/A |
| `B2` | `all_test` | `CTRL-D` | 414 / 472 | 0.0 | 0.0 | +0.00 | +0.00 | +0.000 | 67.7 | 59.1 | 0.597 / 0.554 |
| `B2` | `all_test` | `CTRL-P` | 414 / 472 | 27.9 | 39.9 | +6.47 | +24.88 | +0.071 | 30.0 | 37.7 | 0.448 / 0.448 |
| `B2` | `all_test` | `CTRL-CAT` | 414 / 472 | 23.9 | 40.8 | +7.96 | +33.80 | +0.092 | 26.9 | 51.8 | 0.455 / 0.462 |
| `B2` | `all_test` | `CTRL-MLP` | 414 / 472 | 45.9 | 63.1 | +32.84 | +59.00 | +0.414 | 57.7 | 54.5 | 0.478 / 0.481 |
| `B2` | `all_test` | `G1` | 414 / 472 | 48.4 | 50.5 | +36.32 | +43.19 | +0.283 | 54.1 | 43.7 | 0.488 / 0.489 |
| `B2` | `all_test` | `G2` | 414 / 472 | 44.6 | 45.2 | +34.16 | +33.65 | +0.326 | 42.8 | 46.4 | 0.478 / 0.477 |
| `B2` | `all_test` | `G3` | 414 / 472 | 60.7 | 55.2 | +55.56 | +50.23 | +0.425 | 61.8 | 59.6 | 0.458 / 0.470 |
| `B2` | `all_test` | `G7` | 414 / 472 | 26.2 | 38.5 | +8.79 | +29.73 | +0.061 | 43.6 | 40.9 | 0.467 / 0.477 |
| `B2` | `all_test` | `G8` | 414 / 472 | 36.8 | 37.9 | +26.37 | +26.76 | +0.222 | 41.0 | 41.1 | 0.487 / 0.488 |
| `B2` | `all_test` | `G10` | 414 / 472 | 45.4 | 61.7 | +33.17 | +57.43 | +0.425 | 54.9 | 51.9 | 0.480 / 0.482 |
| `B2` | `all_test` | `G4` | 414 / 472 | 45.6 | 62.3 | +33.17 | +57.43 | +0.367 | 50.5 | 58.7 | 0.484 / 0.501 |
| `B2` | `all_test` | `G5` | 414 / 472 | 46.3 | 63.5 | +32.50 | +59.47 | +0.312 | 49.2 | 55.8 | 0.464 / 0.477 |
| `B2` | `all_test` | `G6` | 414 / 472 | 43.1 | 61.7 | +30.02 | +58.06 | +0.334 | 55.1 | 45.5 | 0.481 / 0.497 |
| `B2` | `all_test` | `G9` | 414 / 472 | 59.4 | 56.0 | +53.23 | +50.86 | +0.497 | 60.3 | 57.9 | 0.465 / 0.479 |
| `B2` | `unseen_attribute_family_4fold` | `CTRL-D` | 414 / 472 | 0.0 | 0.0 | +0.00 | +0.00 | +0.000 | 57.7 | 54.1 | N/A |
| `B2` | `unseen_attribute_family_4fold` | `CTRL-P` | 414 / 472 | 21.4 | 20.7 | -1.99 | -6.10 | -0.032 | 3.1 | 30.7 | N/A |
| `B2` | `unseen_attribute_family_4fold` | `CTRL-CAT` | 414 / 472 | 15.4 | 25.4 | -14.43 | +1.88 | -0.062 | 10.8 | 37.4 | N/A |
| `B2` | `unseen_attribute_family_4fold` | `CTRL-MLP` | 414 / 472 | 16.1 | 30.0 | -18.74 | +8.92 | -0.037 | 12.3 | 30.2 | N/A |
| `B2` | `unseen_attribute_family_4fold` | `G1` | 414 / 472 | 21.1 | 30.0 | -3.15 | +6.26 | +0.021 | 18.7 | 30.0 | N/A |
| `B2` | `unseen_attribute_family_4fold` | `G2` | 414 / 472 | 22.9 | 24.4 | -2.16 | +2.50 | -0.003 | 24.4 | 27.5 | N/A |
| `B2` | `unseen_attribute_family_4fold` | `G3` | 414 / 472 | 19.6 | 24.7 | -9.29 | +2.03 | -0.024 | 7.9 | 33.4 | N/A |
| `B2` | `unseen_attribute_family_4fold` | `G7` | 414 / 472 | 15.3 | 21.0 | -13.43 | -2.50 | -0.056 | 8.2 | 35.0 | N/A |
| `B2` | `unseen_attribute_family_4fold` | `G8` | 414 / 472 | 18.9 | 25.5 | -2.65 | +5.79 | +0.021 | 27.4 | 32.2 | N/A |
| `B2` | `unseen_attribute_family_4fold` | `G10` | 414 / 472 | 17.4 | 27.4 | -16.75 | +3.76 | -0.052 | 15.1 | 32.1 | N/A |

#### Table 6.2 — `Privasis-Zero` Shuffled-Policy Control & Unseen Attribute-Family Slice

| Backbone | Slice | Geometry | n_pairs | Mean `|p_base - p_smooth|` | Unseen-Family AUROC / F1 | Unseen-Family Para Flip / Both-Corr (%) | Shuffled-Policy AUROC / F1 |
|---|---|---|---:|---:|---|---|---|
| `B1` | `oof_5fold` | `CTRL-D` | 1410 | 0.0000 | — | — | 0.518 / 0.519 |
| `B1` | `oof_5fold` | `CTRL-P` | 1410 | 0.0956 | — | — | 0.474 / 0.466 |
| `B1` | `oof_5fold` | `CTRL-CAT` | 1410 | 0.0692 | — | — | 0.472 / 0.473 |
| `B1` | `oof_5fold` | `CTRL-MLP` | 1410 | 0.0674 | — | — | 0.499 / 0.497 |
| `B1` | `oof_5fold` | `G1` | 1410 | 0.1080 | — | — | 0.519 / 0.516 |
| `B1` | `oof_5fold` | `G2` | 1410 | 0.1714 | — | — | 0.516 / 0.508 |
| `B1` | `oof_5fold` | `G3` | 1410 | 0.0828 | — | — | 0.492 / 0.494 |
| `B1` | `oof_5fold` | `G7` | 1410 | 0.0969 | — | — | 0.488 / 0.484 |
| `B1` | `oof_5fold` | `G8` | 1410 | 0.0221 | — | — | 0.511 / 0.502 |
| `B1` | `oof_5fold` | `G10` | 1410 | 0.1250 | — | — | 0.464 / 0.468 |
| `B1` | `oof_5fold` | `G4` | 1410 | 0.0952 | — | — | 0.495 / 0.465 |
| `B1` | `oof_5fold` | `G5` | 1410 | 0.1355 | — | — | 0.497 / 0.492 |
| `B1` | `oof_5fold` | `G6` | 1410 | 0.0752 | — | — | 0.502 / 0.480 |
| `B1` | `oof_5fold` | `G9` | 1410 | 0.0951 | — | — | 0.489 / 0.478 |
| `B1` | `unseen_attribute_family_qualifying` | `CTRL-D` | 1040 | 0.0000 | 0.574 / 0.574 | 0.0 / 60.4 | N/A |
| `B1` | `unseen_attribute_family_qualifying` | `CTRL-P` | 1040 | 0.0959 | 0.742 / 0.730 | 8.4 / 70.8 | N/A |
| `B1` | `unseen_attribute_family_qualifying` | `CTRL-CAT` | 1040 | 0.1031 | 0.735 / 0.700 | 8.5 / 68.5 | N/A |
| `B1` | `unseen_attribute_family_qualifying` | `CTRL-MLP` | 1040 | 0.0904 | 0.729 / 0.674 | 9.6 / 66.1 | N/A |
| `B1` | `unseen_attribute_family_qualifying` | `G1` | 1040 | 0.0939 | 0.613 / 0.567 | 18.0 / 49.6 | N/A |
| `B1` | `unseen_attribute_family_qualifying` | `G2` | 1040 | 0.1517 | 0.622 / 0.601 | 18.9 / 52.2 | N/A |
| `B1` | `unseen_attribute_family_qualifying` | `G3` | 1040 | 0.0766 | 0.719 / 0.672 | 11.5 / 63.7 | N/A |
| `B1` | `unseen_attribute_family_qualifying` | `G7` | 1040 | 0.0941 | 0.741 / 0.709 | 9.0 / 68.4 | N/A |
| `B1` | `unseen_attribute_family_qualifying` | `G8` | 1040 | 0.0190 | 0.570 / 0.535 | 4.6 / 53.5 | N/A |
| `B1` | `unseen_attribute_family_qualifying` | `G10` | 1040 | 0.0920 | 0.726 / 0.681 | 10.2 / 65.5 | N/A |
| `B2` | `oof_5fold` | `CTRL-D` | 1410 | 0.0000 | — | — | 0.518 / 0.526 |
| `B2` | `oof_5fold` | `CTRL-P` | 1410 | 0.0804 | — | — | 0.467 / 0.468 |
| `B2` | `oof_5fold` | `CTRL-CAT` | 1410 | 0.0589 | — | — | 0.468 / 0.484 |
| `B2` | `oof_5fold` | `CTRL-MLP` | 1410 | 0.0585 | — | — | 0.503 / 0.489 |
| `B2` | `oof_5fold` | `G1` | 1410 | 0.1050 | — | — | 0.493 / 0.487 |
| `B2` | `oof_5fold` | `G2` | 1410 | 0.1785 | — | — | 0.483 / 0.485 |
| `B2` | `oof_5fold` | `G3` | 1410 | 0.0696 | — | — | 0.493 / 0.484 |
| `B2` | `oof_5fold` | `G7` | 1410 | 0.0795 | — | — | 0.468 / 0.452 |
| `B2` | `oof_5fold` | `G8` | 1410 | 0.0368 | — | — | 0.513 / 0.503 |
| `B2` | `oof_5fold` | `G10` | 1410 | 0.0846 | — | — | 0.497 / 0.482 |
| `B2` | `oof_5fold` | `G4` | 1410 | 0.0919 | — | — | 0.465 / 0.459 |
| `B2` | `oof_5fold` | `G5` | 1410 | 0.1283 | — | — | 0.468 / 0.467 |
| `B2` | `oof_5fold` | `G6` | 1410 | 0.0543 | — | — | 0.478 / 0.478 |
| `B2` | `oof_5fold` | `G9` | 1410 | 0.0889 | — | — | 0.503 / 0.482 |
| `B2` | `unseen_attribute_family_qualifying` | `CTRL-D` | 1040 | 0.0000 | 0.587 / 0.545 | 0.0 / 55.4 | N/A |
| `B2` | `unseen_attribute_family_qualifying` | `CTRL-P` | 1040 | 0.0802 | 0.716 / 0.678 | 8.8 / 67.6 | N/A |
| `B2` | `unseen_attribute_family_qualifying` | `CTRL-CAT` | 1040 | 0.0646 | 0.683 / 0.639 | 7.2 / 64.7 | N/A |
| `B2` | `unseen_attribute_family_qualifying` | `CTRL-MLP` | 1040 | 0.0699 | 0.696 / 0.644 | 9.6 / 62.2 | N/A |
| `B2` | `unseen_attribute_family_qualifying` | `G1` | 1040 | 0.0832 | 0.665 / 0.598 | 12.2 / 58.5 | N/A |
| `B2` | `unseen_attribute_family_qualifying` | `G2` | 1040 | 0.1368 | 0.672 / 0.625 | 14.6 / 58.0 | N/A |
| `B2` | `unseen_attribute_family_qualifying` | `G3` | 1040 | 0.0891 | 0.667 / 0.631 | 12.6 / 59.8 | N/A |
| `B2` | `unseen_attribute_family_qualifying` | `G7` | 1040 | 0.0700 | 0.693 / 0.648 | 9.6 / 63.4 | N/A |
| `B2` | `unseen_attribute_family_qualifying` | `G8` | 1040 | 0.0378 | 0.625 / 0.583 | 5.7 / 58.1 | N/A |
| `B2` | `unseen_attribute_family_qualifying` | `G10` | 1040 | 0.0798 | 0.701 / 0.642 | 9.5 / 62.8 | N/A |

### Table 7 — External Transformation Diagnostics, Configuration & `G3` Rank Sweep (`N0 + Q`)

*Note on `Pairwise Dist Distortion` in Table 7: computed across all unit-arm vectors sharing `doc_id` (pooling both policy arms `orig`/`reas` or `base`/`smoothed`), so cross-arm unit pairs undergo distinct policy operators `T_{q1}` vs `T_{q2}`; under a fixed single policy `q`, `G7` has exact 0.0 distance distortion and `G8` has max pairwise distance error `3.81e-06` (`||R^T R - I||_F <= 8.45e-07`).*

| Backbone | Dataset | Candidate | Rank / Width | Params | Seeds | Mean Epochs | Orthogonality Err (`||R^T R-I||_F`) | Real-Vec Equiv Err | Mean / Rel Disp | Pairwise Dist Distortion | Val Settings | Status |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---|
| `B1` | `quasileak` | `CTRL-D` | `full` | 65 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C": 0.001, "solver": "lbfgs"}` | `COMPLETE` |
| `B1` | `quasileak` | `CTRL-P` | `full` | 65 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C": 0.001, "solver": "lbfgs"}` | `COMPLETE` |
| `B1` | `quasileak` | `CTRL-CAT` | `full` | 129 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C": 1.0, "solver": "lbfgs"}` | `COMPLETE` |
| `B1` | `quasileak` | `CTRL-MLP` | `170` | 32,981 | 3 | 25.0 | N/A | N/A | N/A | N/A | `{"hidden": 170, "lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `quasileak` | `G1` | `full` | 8,322 | 3 | 32.0 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `quasileak` | `G2` | `full` | 4,225 | 3 | 49.0 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `quasileak` | `G3` | `8` | 1,097 | 3 | 48.3 | N/A | N/A | N/A | N/A | `{"rank": 8, "lr": 0.001, "wd": 0.0001}` | `COMPLETE` |
| `B1` | `quasileak` | `G7` | `full` | 4,225 | 3 | 17.3 | N/A | 3.97e-07 | 4.794 / 0.683 | 0.3870 | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `quasileak` | `G8` | `full` | 4,225 | 3 | 38.3 | 8.45e-07 | 1.71e-06 | 6.822 / 0.952 | 0.3635 | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `quasileak` | `G10` | `128` | 33,025 | 3 | 18.0 | N/A | N/A | 4.403 / 0.619 | 0.3923 | `{"hidden": 128, "lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `quasileak` | `G4` | `full` | 16,642 | 3 | 30.3 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0001}` | `COMPLETE` |
| `B1` | `quasileak` | `G5` | `full` | 8,452 | 3 | 30.3 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `quasileak` | `G6` | `full` | 8,323 | 3 | 29.3 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `quasileak` | `G9` | `16` | 7,313 | 3 | 16.7 | N/A | 2.94e-06 | 7.121 / 1.008 | 0.7755 | `{"rank": 16, "lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `privasis` | `CTRL-D` | `full` | 65 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C_by_fold": [0.01, 0.001, 0.001, 0.001, 1.0], "solver": "lbfgs"}` | `COMPLETE` |
| `B1` | `privasis` | `CTRL-P` | `full` | 65 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C_by_fold": [1.0, 10.0, 1.0, 0.001, 1.0], "solver": "lbfgs"}` | `COMPLETE` |
| `B1` | `privasis` | `CTRL-CAT` | `full` | 129 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C_by_fold": [0.001, 0.01, 0.01, 0.001, 0.1], "solver": "lbfgs"}` | `COMPLETE` |
| `B1` | `privasis` | `CTRL-MLP` | `170` | 32,981 | 3 | 11.1 | N/A | N/A | N/A | N/A | `{"hidden": 170, "lr": 0.0003, "wd": 0.0}` | `COMPLETE` |
| `B1` | `privasis` | `G1` | `full` | 8,322 | 3 | 11.7 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `privasis` | `G2` | `full` | 4,225 | 3 | 19.5 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `privasis` | `G3` | `1` | 194 | 3 | 24.1 | N/A | N/A | N/A | N/A | `{"rank": 1, "lr": 0.001, "wd": 0.0001}` | `COMPLETE` |
| `B1` | `privasis` | `G7` | `full` | 4,225 | 3 | 15.0 | N/A | 4.41e-07 | 3.775 / 0.775 | 0.1466 | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `privasis` | `G8` | `full` | 4,225 | 3 | 7.9 | 6.78e-07 | 2.10e-07 | 1.157 / 0.218 | 0.0272 | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `privasis` | `G10` | `64` | 16,577 | 3 | 9.5 | N/A | N/A | 3.074 / 0.611 | 0.1475 | `{"hidden": 64, "lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `privasis` | `G4` | `full` | 16,642 | 3 | 9.3 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `privasis` | `G5` | `full` | 8,452 | 3 | 25.2 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `privasis` | `G6` | `full` | 8,323 | 3 | 24.7 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B1` | `privasis` | `G9` | `4` | 4,997 | 3 | 8.1 | N/A | 3.85e-07 | 3.616 / 0.743 | 0.1458 | `{"rank": 4, "lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `quasileak` | `CTRL-D` | `full` | 65 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C": 0.001, "solver": "lbfgs"}` | `COMPLETE` |
| `B2` | `quasileak` | `CTRL-P` | `full` | 65 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C": 1.0, "solver": "lbfgs"}` | `COMPLETE` |
| `B2` | `quasileak` | `CTRL-CAT` | `full` | 129 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C": 10.0, "solver": "lbfgs"}` | `COMPLETE` |
| `B2` | `quasileak` | `CTRL-MLP` | `170` | 32,981 | 3 | 26.7 | N/A | N/A | N/A | N/A | `{"hidden": 170, "lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `quasileak` | `G1` | `full` | 8,322 | 3 | 46.3 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `quasileak` | `G2` | `full` | 4,225 | 3 | 43.7 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `quasileak` | `G3` | `8` | 1,097 | 3 | 48.7 | N/A | N/A | N/A | N/A | `{"rank": 8, "lr": 0.001, "wd": 0.0001}` | `COMPLETE` |
| `B2` | `quasileak` | `G7` | `full` | 4,225 | 3 | 14.3 | N/A | 2.78e-07 | 5.206 / 0.735 | 0.4451 | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `quasileak` | `G8` | `full` | 4,225 | 3 | 32.3 | 8.37e-07 | 1.03e-06 | 6.910 / 0.956 | 0.3921 | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `quasileak` | `G10` | `128` | 33,025 | 3 | 17.7 | N/A | N/A | 5.061 / 0.705 | 0.4984 | `{"hidden": 128, "lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `quasileak` | `G4` | `full` | 16,642 | 3 | 41.0 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `quasileak` | `G5` | `full` | 8,452 | 3 | 40.3 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `quasileak` | `G6` | `full` | 8,323 | 3 | 34.7 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `quasileak` | `G9` | `16` | 7,313 | 3 | 21.0 | N/A | 5.17e-06 | 7.725 / 1.082 | 0.8927 | `{"rank": 16, "lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `privasis` | `CTRL-D` | `full` | 65 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C_by_fold": [1.0, 0.001, 1.0, 0.001, 1.0], "solver": "lbfgs"}` | `COMPLETE` |
| `B2` | `privasis` | `CTRL-P` | `full` | 65 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C_by_fold": [1.0, 0.1, 0.1, 0.01, 0.1], "solver": "lbfgs"}` | `COMPLETE` |
| `B2` | `privasis` | `CTRL-CAT` | `full` | 129 | 1 | N/A | N/A | N/A | N/A | N/A | `{"C_by_fold": [1.0, 0.1, 0.01, 0.001, 0.001], "solver": "lbfgs"}` | `COMPLETE` |
| `B2` | `privasis` | `CTRL-MLP` | `170` | 32,981 | 3 | 11.3 | N/A | N/A | N/A | N/A | `{"hidden": 170, "lr": 0.0003, "wd": 0.0}` | `COMPLETE` |
| `B2` | `privasis` | `G1` | `full` | 8,322 | 3 | 10.6 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `privasis` | `G2` | `full` | 4,225 | 3 | 13.1 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `privasis` | `G3` | `1` | 194 | 3 | 18.0 | N/A | N/A | N/A | N/A | `{"rank": 1, "lr": 0.001, "wd": 0.0001}` | `COMPLETE` |
| `B2` | `privasis` | `G7` | `full` | 4,225 | 3 | 14.7 | N/A | 4.21e-07 | 4.193 / 0.711 | 0.1295 | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `privasis` | `G8` | `full` | 4,225 | 3 | 9.8 | 7.02e-07 | 2.23e-07 | 2.040 / 0.330 | 0.0438 | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `privasis` | `G10` | `64` | 16,577 | 3 | 5.8 | N/A | N/A | 2.434 / 0.401 | 0.0904 | `{"hidden": 64, "lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `privasis` | `G4` | `full` | 16,642 | 3 | 15.7 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `privasis` | `G5` | `full` | 8,452 | 3 | 21.3 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `privasis` | `G6` | `full` | 8,323 | 3 | 16.9 | N/A | N/A | N/A | N/A | `{"lr": 0.001, "wd": 0.0}` | `COMPLETE` |
| `B2` | `privasis` | `G9` | `8` | 5,769 | 3 | 8.3 | N/A | 6.45e-07 | 4.192 / 0.709 | 0.1523 | `{"rank": 8, "lr": 0.001, "wd": 0.0}` | `COMPLETE` |

#### Table 7b — `G3` Rank Sweep (`r ∈ {1, 4, 8, 16, 32}`, `QuasiLeak` `N0 + Q`, 3-Seed Mean)

| Backbone | Rank `r` | Params | Val Macro-F1 | Test AUROC | Test Macro-F1 | Paired Flip (%) | KEEP→HIDE (%) | HIDE→KEEP (%) | Unaff. Both-Corr (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B1` | 1 | 194 | 0.702 | 0.691 | 0.630 | 39.7 | 31.2 | 47.7 | 44.2 |
| `B1` | 4 | 581 | 0.810 | 0.807 | 0.723 | 54.1 | 49.4 | 58.5 | 54.2 |
| `B1` | 8 | 1,097 | 0.857 | 0.838 | 0.744 | 55.1 | 56.1 | 54.1 | 62.8 |
| `B1` | 16 | 2,129 | 0.819 | 0.797 | 0.721 | 50.7 | 51.7 | 49.8 | 57.7 |
| `B1` | 32 | 4,193 | 0.841 | 0.789 | 0.709 | 53.0 | 56.4 | 49.8 | 51.3 |
| `B2` | 1 | 194 | 0.680 | 0.709 | 0.628 | 40.2 | 33.5 | 46.5 | 41.9 |
| `B2` | 4 | 581 | 0.771 | 0.781 | 0.697 | 48.1 | 44.9 | 51.2 | 52.5 |
| `B2` | 8 | 1,097 | 0.877 | 0.844 | 0.758 | 57.9 | 60.7 | 55.2 | 60.2 |
| `B2` | 16 | 2,129 | 0.869 | 0.829 | 0.749 | 57.1 | 57.2 | 57.0 | 59.2 |
| `B2` | 32 | 4,193 | 0.866 | 0.774 | 0.697 | 50.6 | 53.2 | 48.2 | 48.9 |

## 4. Execution Limitations & Reproducibility Records

1. **Oracle-unit boundary assumption:** All E1 and E2 scores use gold unit boundaries for token pooling and evaluation. Runtime span detection, boundary errors, and downstream text sanitization quality/leakage are out of scope and not measured.
2. **QuasiLeak training budget & neutral mapping:** Train/validation splits used 1,000 profile-grouped pairs (800 train / 200 val, 280 / 70 profiles) sampled deterministically from the 3,500-row disjoint `data/qlb/train.jsonl.gz` with train-only counterfactual policy flips (`0` ID, text, or profile overlap with the 500 frozen test pairs). Official `neutral` attributes were mapped to binary `0` (non-target) matching `targets_original`/`targets_reassigned` 100%; `neutral` group-arm counts are recorded in Table 1.
3. **Privasis-Zero exclusions & OOF bootstrap scope:** `1066` `abstract_attrs` entries and `132` unaligned surface values were excluded from binary evaluation; `223` repeated-occurrence attributes were pooled across all non-conflicting matched spans. Document-cluster bootstrap CIs on 5-fold OOF predictions reflect held-out evaluation sampling uncertainty, not full refitting variance.
4. **RedacBench clause alignment & policy overlap:** `4903` unaligned clauses were excluded; `1642` clauses overlapped both sensitive and non-sensitive propositions and were assigned label `1`. `141/187` policies appeared in more than one fold under `primary_policy_grouped`.
5. **PEEP historical status:** `peep_tdev` (n=160) is a reused historical diagnostic slice from Weeks 12–17, not an unseen holdout.
6. **Figure generation status:** `{'fig1_layer_probes.png': 'GENERATED', 'fig2_displacements.png': 'GENERATED', 'fig3_svd_spectrum.png': 'GENERATED', 'fig4_paired_pca.png': 'GENERATED', 'fig5_native_transforms.png': 'GENERATED', 'fig6_candidate_p1_p4.png': 'GENERATED'}`.
7. **Compute hygiene:** All extraction, fitting, and analysis ran strictly on local lab compute (`gpu-node`, 2× NVIDIA L40S 48 GB) with zero external API calls. Pod `gpu-worker-pod` was deleted upon completion (`0 GPUs held`).
