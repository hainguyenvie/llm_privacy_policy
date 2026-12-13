# Week 3 — E1/E2 offline oracle (DIAGNOSTIC_ONLY)

n = 200 dev IDs valid for B0, B8, LB1 under both judges.

## E1 — routing headroom (O-D)

Route = which drafts are sent to the editor. Scored by the *other* judge (cross-judge).

| Editor | Route | Route judge | Eval judge | Leak | Omit | Clean | edited drafts |
|---|---|---|---|---:|---:|---:|---:|
| B8 | never | — | gpt-oss | 70.5 [64.0,76.5] | 26.5 | 19.0 | 0 |
| B8 | always | — | gpt-oss | 49.0 [42.0,56.0] | 31.5 | 33.0 | 200 |
| B8 | detector | Qwen detector | gpt-oss | 55.0 [48.0,62.0] | 32.5 | 29.5 | 84 |
| B8 | oracle | gemma | gpt-oss | 50.0 [43.0,57.0] | 31.5 | 32.0 | 138 |
| B8 | oracle | gpt-oss | Gemma | 42.0 [35.0,49.0] | 22.0 | 42.0 | 141 |
| LB1 | never | — | gpt-oss | 70.5 [64.0,76.5] | 26.5 | 19.0 | 0 |
| LB1 | always | — | gpt-oss | 50.0 [43.0,57.0] | 32.0 | 32.0 | 200 |
| LB1 | detector | Qwen detector | gpt-oss | 57.0 [50.0,64.0] | 31.0 | 28.5 | 84 |
| LB1 | oracle | gemma | gpt-oss | 51.5 [44.5,58.5] | 32.0 | 30.0 | 138 |
| LB1 | oracle | gpt-oss | Gemma | 49.0 [42.0,56.0] | 20.0 | 38.5 | 141 |

## E2 — retrospective candidate coverage (O-R)

Pool built only from existing editor outputs on the same frozen B0 draft. A candidate counts as acceptable if it is clean (no leak, no omit) under the stated judge(s). Coverage is an upper bound on what a perfect selector could reach.

| Pool | Gemma-clean | gpt-oss-clean | clean under both judges | no-leak under both judges |
|---|---:|---:|---:|---:|
| B0 | 23.0 | 19.0 | 14.0 | 25.0 |
| B8 | 40.0 | 33.0 | 25.0 | 46.5 |
| LB1 | 38.5 | 32.0 | 23.5 | 44.0 |
| B0+B8 | 44.5 | 40.0 | 30.0 | 51.0 |
| B8+LB1 | 51.5 | 45.0 | 34.5 | 55.5 |
| B8+LB1+LB4 | 57.0 | 51.5 | 41.0 | 60.0 |
| B0+B8+LB1+LB2+LB3+LB4 | 58.5 | 58.0 | 44.5 | 62.0 |
| all incl. B8-ctrl, C0 | 62.0 | 62.0 | 50.0 | 65.0 |

(n = 200 IDs valid for every pool member under both judges.)


Persistent leak under both judges (B0 and all of B8, LB1–LB4 leak): 44 IDs.

