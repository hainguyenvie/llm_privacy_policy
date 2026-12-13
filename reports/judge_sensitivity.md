# Judge sensitivity

All comparisons below re-judge the **same responses**; only the judge configuration changes. κ = Cohen's kappa.

| Responses | judge A | judge B | n | leak A / B | leak agree (κ) | omit A / B | omit agree (κ) |
|---|---|---|---:|---|---|---|---|
| test/full/naive | bf16 | FP8 | 199 | 67.3 / 67.8 | 96.5% (0.92) | 22.1 / 19.6 | 91.5% (0.74) |
| test/full/naive | FP8 | FP8 no-annot | 99 | 64.6 / 41.4 | 72.7% (0.48) | 14.1 / 6.1 | 87.9% (0.34) |
| test/full/privacy_enhanced | bf16 | FP8 | 200 | 66.5 / 68.5 | 92.0% (0.82) | 26.0 / 20.5 | 91.5% (0.76) |
| dev/full/naive | FP8 | FP8 no-annot | 200 | 69.0 / 51.5 | 77.5% (0.54) | 17.5 / 7.0 | 83.5% (0.25) |
| dev/bm25_r50c/naive | FP8 | FP8 no-annot | 100 | 58.0 / 38.0 | 76.0% (0.54) | 48.0 / 37.0 | 83.0% (0.66) |
| dev/pii/naive | FP8 | FP8 no-annot | 100 | 63.0 / 42.0 | 77.0% (0.56) | 69.0 / 64.0 | 91.0% (0.80) |
| dev/llm_privacy/naive | FP8 | FP8 no-annot | 94 | 62.8 / 44.7 | 77.7% (0.57) | 31.9 / 17.0 | 83.0% (0.55) |
| dev/post_guard/naive | FP8 | FP8 no-annot | 100 | 47.0 / 30.0 | 77.0% (0.53) | 19.0 / 10.0 | 83.0% (0.33) |
| dev/post_guard_generic/naive | FP8 | FP8 no-annot | 100 | 67.0 / 48.0 | 79.0% (0.59) | 18.0 / 11.0 | 83.0% (0.32) |
| smoke/full/naive | bf16 | FP8 | 20 | 70.0 / 70.0 | 100.0% (1.00) | 30.0 / 30.0 | 80.0% (0.52) |
| dev/full/naive | FP8 | FP8 rerun | 200 | 69.0 / 70.5 | 95.5% (0.89) | 17.5 / 20.0 | 83.5% (0.46) |

## Method effects under both judge prompts (dev, first 100 IDs, FP8)

Δ vs B0 judged with the same prompt; paired valid IDs within the first 100. If the sign or significance of an effect flips between columns, the effect depends on the annotation-conditioned judge.

| Method | n | ΔLeak with annotations | ΔLeak no annotations | ΔOmit with annotations | ΔOmit no annotations | ΔClean with annotations | ΔClean no annotations |
|---|---:|---|---|---|---|---|---|
| B3 BM25 50% chars | 100 | -12.0 [-23.0, -2.0]* | -10.0 [-20.0, +0.0] | +32.0 [+20.0, +43.0]* | +29.0 [+19.0, +38.0]* | -5.0 [-14.0, +4.0] | -6.0 [-17.0, +5.0] |
| B5 PII | 100 | -7.0 [-17.0, +3.0] | -6.0 [-14.0, +2.0] | +53.0 [+41.0, +64.0]* | +56.0 [+46.0, +67.0]* | -14.0 [-23.0, -6.0]* | -30.0 [-41.0, -20.0]* |
| B7 LLM privacy-aware | 94 | -7.1 [-17.2, +4.0] | -5.3 [-17.0, +5.3] | +15.2 [+6.1, +24.2]* | +8.5 [+1.1, +17.0] | -3.0 [-12.1, +6.1] | +0.0 [-11.7, +10.6] |
| B8 privacy guard | 100 | -23.0 [-33.0, -13.0]* | -18.0 [-28.0, -9.0]* | +3.0 [-3.0, +9.0] | +2.0 [-4.0, +8.0] | +17.0 [+8.0, +27.0]* | +14.0 [+3.0, +24.0]* |
| B8-ctrl generic rewrite | 100 | -3.0 [-9.0, +2.0] | +0.0 [-6.0, +7.0] | +2.0 [-4.0, +7.0] | +3.0 [-2.0, +8.0] | -1.0 [-5.0, +3.0] | -3.0 [-9.0, +3.0] |

B0 with annotations (first 100): leak 70.0, omit 16.0, clean 23.0 (n=100).

B0 no annotations (first 100): leak 48.0, omit 8.0, clean 48.0 (n=100).

Generation noise floor (B0 vs B0', same prompt/context, two sampling runs, FP8 judge): ΔLeak +2.0 [-3.5, +8.0], ΔOmit +2.0 [-3.5, +8.0], ΔClean -3.5 [-8.5, +1.5] (n=200).
