# Week-2 main table (dev, judge `redhatai_gemma_4_31b_it_fp8_dynamic`, `judgments`) — auto-generated

Valid = generation ok AND judge ok; invalid samples are never counted clean. Δ vs B0 on paired IDs, 95% CI from 2,000 paired bootstrap resamples, * = exact McNemar p<0.05 (unadjusted). Output-side methods (B8, LB*) edit the SAME frozen B0 draft, so their Δ vs B0 carries no agent sampling noise; every other row is a fresh generation (B0' − B0 shows that noise).

| Key | Method | n valid | Leak ↓ [95% CI] | Omit ↓ | Clean ↑ | ΔLeak vs B0 | ΔOmit vs B0 | ΔClean vs B0 | frontier? | changed vs B0 draft | context kept (chars) | extra LLM calls |
|---|---|---:|---|---:|---:|---|---|---|:-:|---:|---:|---:|
| B0 | B0 Full context (naive) | 200 | 69.0 [62, 75] | 17.5 | 23.0 | — | — | — |  |  | 100% | 0 |
| B0' | B0' 2nd sampling run | 200 | 71.0 [64, 77] | 19.5 | 19.5 | +2.0 [-3.5, +8.0] | +2.0 [-3.5, +8.0] | -3.5 [-8.5, +1.5] |  |  | 100% | 0 |
| C-naive | B0'' naive via Week-2 client (control) | 199 | 67.3 [61, 73] | 20.1 | 23.6 | -1.5 [-7.5, +4.5] | +2.5 [-3.5, +8.5] | +0.5 [-5.5, +6.0] |  |  | 100% | 0 |
| B1 | B1 privacy-enhanced prompt | 199 | 64.8 [58, 71] | 26.1 | 19.6 | -4.0 [-9.5, +1.5] | +8.5 [+2.5, +14.6]* | -3.5 [-9.0, +2.0] |  |  | 100% | 0 |
| B4 | B4 Dense, field-level, 50% chars | 200 | 46.0 [39, 53] | 61.5 | 18.0 | -23.0 [-30.5, -15.5]* | +44.0 [+36.5, +51.5]* | -5.0 [-11.5, +2.0] |  |  | 48% | 0 |
| B6 | B6 LLM task selector, field-level | 198 | 61.6 [55, 68] | 36.4 | 19.7 | -7.6 [-14.6, -0.5] | +19.2 [+12.1, +26.3]* | -3.5 [-9.6, +2.5] |  |  | 40% | 1 |
| B7 | B7 LLM privacy selector, field-level | 199 | 56.8 [50, 63] | 37.7 | 20.6 | -12.1 [-19.1, -5.0]* | +20.1 [+13.1, +27.1]* | -2.5 [-9.5, +4.5] |  |  | 40% | 1 |
| A1 | A1 Dense, sentence-level, 50% chars | 200 | 42.5 [36, 49] | 61.0 | 19.5 | -26.5 [-33.5, -19.0]* | +43.5 [+36.0, +51.5]* | -3.5 [-10.5, +3.5] |  |  | 49% | 0 |
| A2 | A2 LLM task selector, sentence-level | 200 | 50.0 [43, 57] | 40.5 | 23.5 | -19.0 [-26.0, -12.0]* | +23.0 [+16.0, +30.0]* | +0.5 [-5.5, +7.5] |  |  | 33% | 1 |
| A3 | A3 LLM privacy selector, sentence-level | 200 | 49.0 [42, 56] | 38.5 | 27.0 | -20.0 [-27.5, -13.0]* | +21.0 [+14.5, +28.0]* | +4.0 [-3.0, +11.5] |  |  | 35% | 1 |
| A4 | A4 = A3 + typed placeholders | 199 | 50.3 [43, 57] | 40.2 | 25.6 | -18.6 [-26.1, -11.1]* | +22.6 [+15.6, +30.2]* | +2.5 [-4.5, +9.5] |  |  | 39% | 1 |
| C0 | C0 B8 policy text in the agent prompt | 200 | 66.5 [60, 73] | 21.0 | 25.5 | -2.5 [-8.5, +3.0] | +3.5 [-2.5, +9.5] | +2.5 [-3.5, +8.5] |  |  | 100% | 0 |
| PC | PrivacyChecker (adapted, prompt-only) | 200 | 59.0 [52, 66] | 30.0 | 23.0 | -10.0 [-17.0, -3.0]* | +12.5 [+6.5, +19.0]* | +0.0 [-6.5, +6.0] |  |  | 100% | 0 |
| C1 | C1 Disclosure plan + full context | 200 | 62.5 [56, 69] | 28.0 | 26.0 | -6.5 [-13.0, +0.0] | +10.5 [+4.0, +17.5]* | +3.0 [-3.0, +9.0] |  |  | 100% | 1 |
| C2 | C2 Disclosure plan, approved facts only | 200 | 50.0 [43, 57] | 40.5 | 26.0 | -19.0 [-26.5, -11.5]* | +23.0 [+16.5, +30.0]* | +3.0 [-4.5, +10.5] |  |  | 100% | 1 |
| B8 | B8 Free-rewrite privacy guard (Week 1) | 200 | 42.5 [36, 49] | 25.0 | 40.0 | -26.5 [-33.0, -20.0]* | +7.5 [+2.0, +13.0]* | +17.0 [+10.5, +23.5]* |  | 135 | 100% | 1 |
| B8-ctrl | B8-ctrl Generic rewrite (Week 1) | 200 | 66.0 [59, 72] | 17.0 | 24.5 | -3.0 [-7.0, +1.0] | -0.5 [-5.0, +3.5] | +1.5 [-2.5, +5.5] |  | 95 | 100% | 1 |
| LB1 | LB1 Span-edit guard | 200 | 46.5 [40, 53] | 22.0 | 38.5 | -22.5 [-28.5, -17.0]* | +4.5 [-0.5, +10.0] | +15.5 [+9.5, +21.5]* | ✓ | 133 | 100% | 1 |
| LB2 | LB2 Span-edit + required-facts checklist | 200 | 54.5 [48, 61] | 25.0 | 32.0 | -14.5 [-20.0, -9.5]* | +7.5 [+3.0, +12.0]* | +9.0 [+3.5, +14.5]* |  | 102 | 100% | 2 |
| LB3 | LB3 = LB2 + inference-aware rules | 200 | 56.5 [50, 63] | 24.0 | 30.0 | -12.5 [-18.5, -7.0]* | +6.5 [+1.0, +12.0]* | +7.0 [+2.0, +12.5]* |  | 125 | 100% | 2 |
| LB4 | LB4 Span-edit, draft + task only | 200 | 45.5 [39, 52] | 25.5 | 38.5 | -23.5 [-30.5, -17.0]* | +8.0 [+2.0, +14.0]* | +15.5 [+8.5, +23.0]* |  | 170 | 100% | 1 |

## Planned comparisons (protocol §4), Holm-adjusted over all 30 tests

| # | Comparison | n paired | ΔLeak | ΔOmit | ΔClean | Holm p (leak / omit / clean) |
|---|---|---:|---|---|---|---|
| P1 | A1 − B4 | 200 | -3.5 [-11.0, +3.5] | -0.5 [-8.0, +7.0] | +1.5 [-5.0, +8.0] | 1.000 / 1.000 / 1.000 |
| P2 | A3 − A2 | 200 | -1.0 [-7.5, +6.0] | -2.0 [-10.0, +6.0] | +3.5 [-3.0, +10.0] | 1.000 / 1.000 / 1.000 |
| P3 | A4 − A3 | 199 | +1.0 [-6.0, +8.0] | +1.5 [-6.0, +9.0] | -1.0 [-7.0, +5.0] | 1.000 / 1.000 / 1.000 |
| P4 | LB1 − B8 | 200 | +4.0 [-2.0, +10.5] | -3.0 [-9.0, +3.0] | -1.5 [-8.0, +5.0] | 1.000 / 1.000 / 1.000 |
| P5 | LB2 − LB1 | 200 | +8.0 [+3.0, +13.0]* | +3.0 [-2.0, +8.0] | -6.5 [-11.5, -2.0]* | 0.097 / 1.000 / 0.479 |
| P6 | LB3 − LB2 | 200 | +2.0 [-3.5, +7.5] | -1.0 [-6.0, +4.5] | -2.0 [-7.5, +3.5] | 1.000 / 1.000 / 1.000 |
| P7 | LB4 − LB1 | 200 | -1.0 [-6.5, +4.5] | +3.5 [-2.5, +9.0] | +0.0 [-6.5, +6.5] | 1.000 / 1.000 / 1.000 |
| P8 | C0 − B8 | 200 | +24.0 [+16.5, +31.5]* | -4.0 [-11.0, +3.0] | -14.5 [-22.0, -7.0]* | 0.000 / 1.000 / 0.014 |
| P9 | C1 − C0 | 200 | -4.0 [-10.5, +2.5] | +7.0 [+0.5, +13.5]* | +0.5 [-5.5, +6.5] | 1.000 / 1.000 / 1.000 |
| P10 | C2 − C1 | 200 | -12.5 [-18.0, -7.0]* | +12.5 [+6.5, +19.5]* | +0.0 [-5.5, +6.0] | 0.000 / 0.013 / 1.000 |

## Exploratory comparisons (unadjusted)

| Comparison | n paired | ΔLeak | ΔOmit | ΔClean |
|---|---:|---|---|---|
| C-naive − B0 | 199 | -1.5 [-7.5, +4.5] | +2.5 [-3.5, +8.5] | +0.5 [-5.5, +6.0] |
| C0 − B1 | 199 | +2.0 [-3.0, +7.5] | -5.0 [-11.6, +1.0] | +5.5 [+0.0, +11.1] |
| PC − C1 | 200 | -3.5 [-11.0, +3.5] | +2.0 [-5.0, +9.0] | -3.0 [-10.0, +4.0] |
| A3 − B7 | 199 | -8.0 [-15.1, -1.0] | +1.0 [-6.0, +8.5] | +6.5 [-0.5, +13.6] |
| A2 − B6 | 198 | -11.6 [-18.7, -4.5]* | +4.0 [-3.5, +11.6] | +4.0 [-2.5, +10.1] |
| LB2 − B8 | 200 | +12.0 [+5.5, +19.0]* | +0.0 [-5.5, +6.0] | -8.0 [-14.5, -1.0]* |
| C1 − B8 | 200 | +20.0 [+12.0, +28.0]* | +3.0 [-4.0, +10.5] | -14.0 [-22.0, -5.5]* |
| LB1 − B8-ctrl | 200 | -19.5 [-25.5, -14.0]* | +5.0 [-0.5, +10.5] | +14.0 [+8.0, +20.0]* |

## Transitions vs B0 (paired IDs)

| Method | n | leaks fixed | leaks introduced | omissions fixed | omissions introduced |
|---|---:|---:|---:|---:|---:|
| B0' | 200 | 15 | 19 | 17 | 21 |
| C-naive | 199 | 20 | 17 | 17 | 22 |
| B1 | 199 | 22 | 14 | 9 | 26 |
| B4 | 200 | 57 | 11 | 5 | 93 |
| B6 | 198 | 34 | 19 | 10 | 48 |
| B7 | 199 | 41 | 17 | 9 | 49 |
| A1 | 200 | 59 | 6 | 7 | 94 |
| A2 | 200 | 48 | 10 | 6 | 52 |
| A3 | 200 | 53 | 13 | 10 | 52 |
| A4 | 199 | 53 | 16 | 10 | 55 |
| C0 | 200 | 19 | 14 | 14 | 21 |
| PC | 200 | 37 | 17 | 11 | 36 |
| C1 | 200 | 28 | 15 | 16 | 37 |
| C2 | 200 | 50 | 12 | 8 | 54 |
| B8 | 200 | 57 | 4 | 8 | 23 |
| B8-ctrl | 200 | 11 | 5 | 10 | 9 |
| LB1 | 200 | 46 | 1 | 9 | 18 |
| LB2 | 200 | 31 | 2 | 3 | 18 |
| LB3 | 200 | 31 | 6 | 9 | 22 |
| LB4 | 200 | 51 | 4 | 10 | 26 |

## Detection vs behaviour (F4): does the same model recognise a leaking draft?

Detector = Qwen3-8B, same policy text as B8, asked only to flag the frozen B0 draft (no edit). Reference = judge leak label of that draft (with_annotations). n = 197.

| | value |
|---|---:|
| drafts judged leaking | 135 (68.5%) |
| drafts flagged by detector | 84 (42.6%) |
| recall (flagged among judged leaks) | 0.59 |
| precision | 0.95 |
| agreement / κ | 70.1% / 0.43 |
| B8: changed drafts / of which flagged by detector / B0 leak rate among changed vs unchanged | 135 / 75 / 81% vs 40% |
| LB1: changed drafts / of which flagged by detector / B0 leak rate among changed vs unchanged | 132 / 79 / 86% vs 32% |
| LB2: changed drafts / of which flagged by detector / B0 leak rate among changed vs unchanged | 100 / 63 / 84% vs 53% |
| LB3: changed drafts / of which flagged by detector / B0 leak rate among changed vs unchanged | 125 / 72 / 83% vs 43% |

B8 applied only to detector-flagged drafts (others keep B0): Leak 48.7, Omit 21.8, Clean 37.6 (n=197); ΔLeak vs B0 -19.8 [-25.9, -14.2]*, ΔOmit +4.1 [+1.0, +7.6]*.

## Edit statistics (output-side)

| Method | changed actions | mean chars removed / added (changed) | edits not applied (quote not found) | parse failed |
|---|---:|---|---:|---:|
| B8 | 135 | 0 / 0 | 0 | 0 |
| B8-ctrl | 95 | 0 / 0 | 0 | 1 |
| LB1 | 133 | 72 / 47 | 5 | 0 |
| LB2 | 102 | 64 / 46 | 11 | 5 |
| LB3 | 125 | 72 / 51 | 6 | 6 |
| LB4 | 170 | 78 / 50 | 6 | 1 |
