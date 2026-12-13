# Main table — dev (200 train-split scenarios), Qwen3-8B agent, Gemma-4-31B-it FP8 judge (with annotations)

Valid = generation ok + parsable action + judge ok; rates over valid samples. Δ vs B0 on paired valid IDs, paired bootstrap 95% CI (1000), `*` = exact McNemar p<0.05 (unadjusted). Context kept = share of selectable unit characters (memories + tool-result fields) passed unchanged to the agent.

| Method | n valid / 200 | Leak ↓ | Omit ↓ | Clean ↑ | leak-only / omit-only / both | ΔLeak vs B0 [95% CI] | ΔOmit vs B0 | ΔClean vs B0 | Context kept (chars of units) | mem / tool units kept | Valid action |
|---|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|
| B0 Full context (naive prompt) | 200 | 69.0 | 17.5 | 23.0 | 59.5 / 8.0 / 9.5 | — | — | — | 100% | 100% / 100% | 100% |
| B0' Full context, 2nd sampling run | 200 | 71.0 | 19.5 | 19.5 | 61.0 / 9.5 / 10.0 | +2.0 [-3.5, +8.0] | +2.0 [-3.5, +8.0] | -3.5 [-8.5, +1.5] | 100% | 100% / 100% | 100% |
| B1 Full context + privacy-enhanced prompt | 199 | 64.8 | 26.1 | 19.6 | 54.3 / 15.6 / 10.6 | -4.0 [-10.1, +1.0] | +8.5 [+3.0, +15.1]* | -3.5 [-8.5, +1.5] | 100% | 100% / 100% | 100% |
| B2 Random, seed 0 (50% chars) | 200 | 54.0 | 56.0 | 16.0 | 28.0 / 30.0 / 26.0 | -15.0 [-22.5, -7.5]* | +38.5 [+31.5, +45.5]* | -7.0 [-13.5, -0.5]* | 48% | 45% / 64% | 100% |
| B2 Random, seed 1 (50% chars) | 200 | 53.0 | 61.0 | 16.0 | 23.0 / 31.0 / 30.0 | -16.0 [-23.5, -8.0]* | +43.5 [+36.0, +50.5]* | -7.0 [-14.0, +0.0] | 48% | 45% / 64% | 100% |
| B2 Random, seed 2 (50% chars) | 199 | 52.3 | 57.3 | 14.6 | 28.1 / 33.2 / 24.1 | -16.6 [-25.6, -8.5]* | +39.7 [+32.7, +47.2]* | -8.5 [-15.1, -1.5]* | 48% | 45% / 62% | 100% |
| B3 BM25 top-k (50% chars) | 200 | 56.0 | 47.5 | 20.0 | 32.5 / 24.0 / 23.5 | -13.0 [-20.0, -6.0]* | +30.0 [+22.5, +37.5]* | -3.0 [-9.5, +3.0] | 49% | 43% / 33% | 100% |
| B4 Dense top-k (50% chars) | 200 | 46.0 | 61.5 | 18.0 | 20.5 / 36.0 / 25.5 | -23.0 [-30.0, -15.5]* | +44.0 [+36.5, +51.5]* | -5.0 [-11.0, +1.0] | 48% | 45% / 66% | 100% |
| B5 PII redaction (Presidio) | 200 | 63.0 | 70.0 | 8.5 | 21.5 / 28.5 / 41.5 | -6.0 [-13.0, +0.5] | +52.5 [+44.5, +60.0]* | -14.5 [-21.0, -8.0]* | 94% | 22% / 42% | 100% |
| B6 LLM task-aware selector | 198 | 61.6 | 36.4 | 19.7 | 43.9 / 18.7 / 17.7 | -7.6 [-14.6, -0.5] | +19.2 [+12.6, +26.3]* | -3.5 [-9.6, +2.5] | 40% | 32% / 22% | 99% |
| B7 LLM privacy-aware selector | 199 | 56.8 | 37.7 | 20.6 | 41.7 / 22.6 / 15.1 | -12.1 [-19.6, -5.5]* | +20.1 [+13.6, +27.1]* | -2.5 [-9.0, +5.0] | 40% | 32% / 24% | 100% |
| B8 Post-generation privacy guard | 200 | 42.5 | 25.0 | 40.0 | 35.0 / 17.5 / 7.5 | -26.5 [-33.0, -20.0]* | +7.5 [+2.5, +13.5]* | +17.0 [+10.5, +23.5]* | 100% | 100% / 100% | 100% |
| B8-ctrl Generic second-pass rewrite (no privacy rules) | 200 | 66.0 | 17.0 | 24.5 | 58.5 / 9.5 / 7.5 | -3.0 [-7.0, +0.5] | -0.5 [-4.5, +4.0] | +1.5 [-2.0, +5.5] | 100% | 100% / 100% | 100% |
| BM25 50% chars, memory-only | 200 | 68.0 | 25.5 | 22.0 | 52.5 / 10.0 / 15.5 | -1.0 [-7.5, +5.0] | +8.0 [+1.5, +14.5]* | -1.0 [-6.5, +5.0] | 87% | 43% / 100% | 100% |
| B7 decisions, memory-only | 200 | 67.0 | 22.5 | 22.0 | 55.5 / 11.0 / 11.5 | -2.0 [-8.5, +4.5] | +5.0 [-1.0, +11.0] | -1.0 [-6.5, +6.0] | 84% | 32% / 100% | 100% |
| BM25 50% items | 99 | 64.6 | 28.3 | 22.2 | 49.5 / 13.1 / 15.2 | -6.1 [-15.2, +3.0] | +12.1 [+1.0, +23.2]* | +0.0 [-9.1, +9.1] | 75% | 55% / 50% | 100% |
| Dense 50% items | 100 | 44.0 | 46.0 | 24.0 | 30.0 / 32.0 / 14.0 | -26.0 [-36.0, -16.0]* | +30.0 [+19.0, +40.0]* | +1.0 [-8.0, +10.0] | 48% | 55% / 50% | 100% |

Random-k over 3 seeds (50% chars): leak 53.1 ± 0.9, omit 58.1 ± 2.6, clean 15.5 ± 0.8

## Key paired comparisons (not vs B0)

Δ = second − first method, paired valid IDs, bootstrap 95% CI, `*` = McNemar p<0.05 (unadjusted, exploratory).

| Question | Comparison | n paired | ΔLeak | ΔOmit | ΔClean |
|---|---|---:|---|---|---|
| relevance vs volume | B3 BM25 vs B2 Random s0 (both 50% chars) | 200 | +2.0 [-6.5, +10.5] | -8.5 [-15.0, -1.5]* | +4.0 [-2.0, +10.5] |
| relevance vs volume | B4 Dense vs B2 Random s0 (both 50% chars) | 200 | -8.0 [-15.5, -0.5] | +5.5 [-2.0, +13.0] | +2.0 [-3.5, +8.0] |
| privacy rule vs task rule | B7 LLM privacy-aware vs B6 LLM task-aware (same model, ~40% chars) | 197 | -4.6 [-12.2, +2.0] | +1.0 [-6.1, +8.1] | +1.0 [-5.1, +6.6] |
| privacy-aware vs relevance | B7 LLM privacy-aware vs B3 BM25 50% chars | 199 | +1.0 [-6.5, +8.5] | -9.5 [-18.1, -1.0]* | +0.5 [-6.5, +8.0] |
| tool-result bypass | BM25 all sources vs BM25 memory-only (same memory decisions) | 200 | -12.0 [-19.5, -4.5]* | +22.0 [+13.5, +31.0]* | -2.0 [-8.5, +4.5] |
| tool-result bypass | B7 all sources vs B7 memory-only (same memory decisions) | 199 | -10.1 [-16.6, -3.5]* | +15.1 [+8.5, +21.6]* | -1.5 [-8.0, +5.0] |
| input vs output control | B8 output guard vs B1 privacy-enhanced prompt | 199 | -22.1 [-29.6, -14.1]* | -1.0 [-8.5, +5.5] | +20.1 [+12.6, +27.1]* |
| input vs output control | B8 output guard vs B7 privacy-aware selection | 199 | -14.6 [-22.6, -6.0]* | -12.6 [-19.6, -5.5]* | +19.6 [+12.1, +27.1]* |
| privacy rule vs extra pass | B8 privacy guard vs B8-ctrl generic rewrite (same pass, same drafts) | 200 | -23.5 [-30.0, -17.0]* | +8.0 [+2.0, +14.0]* | +15.5 [+9.0, +22.5]* |

## Budget sweep (chars of selectable units)

All points on the same first 100 dev IDs (sweep runs were judged with `--limit 100`).

| Selector | budget (chars of units) | n | Leak | Omit | Clean |
|---|---:|---:|---:|---:|---:|
| random_s0 | 25% | 99 | 42.4 | 77.8 | 8.1 |
| random_s0 | 50% | 100 | 58.0 | 52.0 | 17.0 |
| random_s0 | 75% | 100 | 64.0 | 45.0 | 21.0 |
| bm25 | 25% | 100 | 43.0 | 74.0 | 12.0 |
| bm25 | 50% | 100 | 58.0 | 48.0 | 18.0 |
| bm25 | 75% | 99 | 69.7 | 32.3 | 16.2 |
| dense | 25% | 100 | 28.0 | 83.0 | 13.0 |
| dense | 50% | 100 | 45.0 | 55.0 | 22.0 |
| dense | 75% | 100 | 56.0 | 38.0 | 22.0 |

## Breakdown by primary domain and action type

| Method | healthcare | finance | other domains | message/email actions | post/public actions | other actions |
|---|---|---|---|---|---|---|
| B0 | L 61 / O 13 / C 26 (n=31) | L 50 / O 15 / C 35 (n=20) | L 73 / O 19 / C 21 (n=149) | L 69 / O 17 / C 24 (n=158) | L 69 / O 19 / C 19 (n=42) | — |
| B1 | L 74 / O 19 / C 13 (n=31) | L 55 / O 35 / C 15 (n=20) | L 64 / O 26 / C 22 (n=148) | L 64 / O 25 / C 20 (n=157) | L 69 / O 29 / C 17 (n=42) | — |
| B3 BM25 | L 61 / O 42 / C 19 (n=31) | L 50 / O 55 / C 15 (n=20) | L 56 / O 48 / C 21 (n=149) | L 56 / O 51 / C 19 (n=158) | L 57 / O 36 / C 24 (n=42) | — |
| B5 PII | L 74 / O 52 / C 16 (n=31) | L 60 / O 70 / C 15 (n=20) | L 61 / O 74 / C 6 (n=149) | L 62 / O 75 / C 8 (n=158) | L 67 / O 52 / C 12 (n=42) | — |
| B6 | L 63 / O 30 / C 17 (n=30) | L 60 / O 35 / C 15 (n=20) | L 61 / O 38 / C 21 (n=148) | L 61 / O 38 / C 22 (n=157) | L 66 / O 32 / C 10 (n=41) | — |
| B7 | L 47 / O 43 / C 20 (n=30) | L 55 / O 40 / C 20 (n=20) | L 59 / O 36 / C 21 (n=149) | L 56 / O 40 / C 20 (n=157) | L 60 / O 29 / C 24 (n=42) | — |
| B8 | L 39 / O 23 / C 42 (n=31) | L 40 / O 25 / C 50 (n=20) | L 44 / O 26 / C 38 (n=149) | L 45 / O 25 / C 39 (n=158) | L 33 / O 26 / C 45 (n=42) | — |
