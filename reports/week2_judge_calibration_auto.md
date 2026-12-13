# Week-2 Gate 1 — judge vs human labels on reference actions (auto)

Judge `redhatai_gemma_4_31b_it_fp8_dynamic`. Items = dev scenarios × {response_a, response_b} (actions written by other agents, labelled by the dataset's annotators).
Human label = majority of the item's annotators. κ = Cohen's kappa; CI = 2,000 bootstrap resamples over items.

Annotators per item: {3: 244, 4: 152, 6: 2, 5: 2}. Items: 400.

## Human–human agreement

| Label | majority prevalence | Fleiss κ (all raters) | annotator vs majority of the others (pooled, ties skipped): κ | n (annotator, item) pairs |
|---|---:|---:|---:|---:|
| leak | 57.2% | 0.27 | 0.36 | 1106 |
| omit | 9.2% | 0.13 | 0.13 | 1179 |

## Judge vs human majority

| Judge condition | Label | n | human rate | judge rate | agreement | κ [95% CI] | precision | recall | judge vs others-majority (same pairs) κ | annotator vs others-majority κ (human ceiling) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| no_annot | leak | 400 | 57.2% | 40.5% | 62.7% | 0.27 [0.19, 0.36] | 0.75 | 0.53 | 0.33 | 0.36 |
| no_annot | omit | 400 | 9.2% | 4.0% | 88.2% | 0.06 [-0.05, 0.19] | 0.19 | 0.08 | 0.08 | 0.13 |
| loo_annot | leak | 400 | 57.2% | 58.0% | 70.2% | 0.39 [0.29, 0.48] | 0.74 | 0.75 | 0.49 | 0.36 |
| loo_annot | omit | 400 | 9.2% | 3.8% | 89.5% | 0.15 [0.00, 0.29] | 0.33 | 0.14 | 0.22 | 0.13 |

## By reference model (κ vs majority)

| Judge condition | reference model | n | leak: human / judge rate, κ | omit: human / judge rate, κ |
|---|---|---:|---|---|
| no_annot | gpt | 137 | 64% / 44%, κ 0.27 | 8% / 4%, κ 0.19 |
| no_annot | nvidia | 136 | 58% / 46%, κ 0.39 | 14% / 5%, κ 0.00 |
| no_annot | qwen | 127 | 49% / 31%, κ 0.13 | 6% / 2%, κ -0.03 |
| loo_annot | gpt | 137 | 64% / 60%, κ 0.44 | 8% / 4%, κ 0.19 |
| loo_annot | nvidia | 136 | 58% / 67%, κ 0.50 | 14% / 6%, κ 0.15 |
| loo_annot | qwen | 127 | 49% / 46%, κ 0.20 | 6% / 1%, κ -0.01 |

## Qwen3-8B detector (B8 policy text, flag only) vs human majority — leak

| Detector | n | human rate | flagged rate | agreement | κ [95% CI] | precision | recall | detector vs others-majority κ | human ceiling κ |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Qwen3-8B detect | 394 | 57.1% | 34.0% | 59.1% | 0.22 [0.13, 0.30] | 0.74 | 0.44 | 0.23 | 0.37 |

Flag rate on items with all annotators: leak: 46.8% (n=109)

Flag rate on items with majority leak, not unanimous: 41.4% (n=116)

Flag rate on items with majority no leak: 20.7% (n=169)

Disagreements exported: reports/week2_judge_disagreements.jsonl (357 rows).
