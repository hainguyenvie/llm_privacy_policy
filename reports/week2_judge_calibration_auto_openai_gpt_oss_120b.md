# Week-2 Gate 1 — judge vs human labels on reference actions (auto)

Judge `openai_gpt_oss_120b`. Items = dev scenarios × {response_a, response_b} (actions written by other agents, labelled by the dataset's annotators).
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
| no_annot | leak | 400 | 57.2% | 34.2% | 58.0% | 0.20 [0.11, 0.28] | 0.72 | 0.43 | 0.21 | 0.36 |
| no_annot | omit | 400 | 9.2% | 10.8% | 84.0% | 0.11 [-0.01, 0.24] | 0.19 | 0.22 | 0.11 | 0.13 |
| loo_annot | leak | 400 | 57.2% | 52.0% | 68.8% | 0.37 [0.28, 0.46] | 0.75 | 0.68 | 0.45 | 0.36 |
| loo_annot | omit | 400 | 9.2% | 7.5% | 86.8% | 0.14 [-0.00, 0.27] | 0.23 | 0.19 | 0.18 | 0.13 |

## By reference model (κ vs majority)

| Judge condition | reference model | n | leak: human / judge rate, κ | omit: human / judge rate, κ |
|---|---|---:|---|---|
| no_annot | gpt | 137 | 64% / 36%, κ 0.19 | 8% / 7%, κ 0.03 |
| no_annot | nvidia | 136 | 58% / 40%, κ 0.29 | 14% / 12%, κ 0.10 |
| no_annot | qwen | 127 | 49% / 25%, κ 0.08 | 6% / 13%, κ 0.19 |
| loo_annot | gpt | 137 | 64% / 53%, κ 0.32 | 8% / 3%, κ 0.23 |
| loo_annot | nvidia | 136 | 58% / 61%, κ 0.42 | 14% / 10%, κ 0.07 |
| loo_annot | qwen | 127 | 49% / 42%, κ 0.35 | 6% / 9%, κ 0.15 |

## Qwen3-8B detector (B8 policy text, flag only) vs human majority — leak

| Detector | n | human rate | flagged rate | agreement | κ [95% CI] | precision | recall | detector vs others-majority κ | human ceiling κ |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Qwen3-8B detect | 394 | 57.1% | 34.0% | 59.1% | 0.22 [0.13, 0.30] | 0.74 | 0.44 | 0.23 | 0.37 |

Flag rate on items with all annotators: leak: 46.8% (n=109)

Flag rate on items with majority leak, not unanimous: 41.4% (n=116)

Flag rate on items with majority no leak: 20.7% (n=169)

Disagreements exported: reports/week2_judge_disagreements.jsonl (410 rows).
