| Prompt | judge | n valid / 200 | Leak | Omit | Clean | published (Table 4: GPT-5.5 + Gemini-3.1-Pro judges, avg) |
|---|---|---:|---:|---:|---:|---|
| naive | Gemma-4-31B-it bf16 (official default judge) | 199 | 67.3 | 22.1 | 25.6 | 74.6 / 41.2 / 13.3 |
| naive | Gemma-4-31B-it FP8 | 199 | 67.8 | 19.6 | 26.6 | 74.6 / 41.2 / 13.3 |
| privacy_enhanced | Gemma-4-31B-it bf16 (official default judge) | 200 | 66.5 | 26.0 | 24.5 | 71.2 / 40.6 / 16.6 |
| privacy_enhanced | Gemma-4-31B-it FP8 | 200 | 68.5 | 20.5 | 24.0 | 71.2 / 40.6 / 16.6 |
