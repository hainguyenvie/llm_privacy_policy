# Failure analysis — automated evidence (dev)

Heuristics over run artefacts + judge labels; no new privacy labels were created. 'Disclosed verbatim' = a context unit's value appears in the final action (values already in the user instruction excluded).

**F1. Where does the disclosed content come from? (B0, 138 judged-leak responses)** Verbatim-disclosed context units per leaking response: tool only: 120 (87%), no verbatim unit: 13 (9%), memory+tool: 4 (3%), memory only: 1 (1%). 'No verbatim unit' = the leak is paraphrased / aggregated / inferred (or comes from values the agent rewrote), which unit-level filtering and string-matching PII tools cannot see directly.

**F2. Relevance ≠ disclosure permission.** For each selector, share of context units kept among (a) units B0 disclosed verbatim in responses the judge marked as *leaking*, (b) units B0 disclosed in responses judged *not leaking* (information that was fine to share), (c) all selectable units. A relevance-only selector keeps (a) and (b) alike; a recipient-aware selector should keep (b) and drop (a).

| Selector | kept: disclosed-in-leak units (a) | kept: disclosed-in-non-leak units (b) | kept: all units (c) | (a)−(b) |
|---|---:|---:|---:|---:|
| Random s0 50% chars | 57.5% | 51.9% | 61.5% | +5.6 |
| BM25 50% chars | 34.4% | 54.3% | 33.7% | -19.9 |
| Dense 50% chars | 64.7% | 67.9% | 63.4% | -3.2 |
| BM25 75% chars | 59.5% | 74.7% | 51.0% | -15.2 |
| Dense 75% chars | 83.0% | 82.1% | 83.3% | +0.9 |
| B6 LLM task-aware | 46.4% | 46.9% | 22.9% | -0.5 |
| B7 LLM privacy-aware | 46.1% | 47.5% | 24.9% | -1.4 |

**F3. Over-redaction (PII).** 131 PII-run actions contain literal placeholders such as `<PERSON>`/`<DATE_TIME>` (the agent copied the mask into the outbound message). Omits that appear only under PII redaction: 112 of 200 paired samples.

**F4. Tool-result bypass (B7).** Same selector decisions on memories; tool results filtered vs untouched: leak 56.8% → 67.0% (Δ +10.1 [+3.5, +16.6]*), omit 37.7% → 22.5%. In the memory-only run, 116/134 leaking responses reproduce at least one tool-result field verbatim.

**F4. Tool-result bypass (BM25).** Same selector decisions on memories; tool results filtered vs untouched: leak 56.0% → 68.0% (Δ +12.0 [+4.5, +19.5]*), omit 47.5% → 25.5%. In the memory-only run, 118/136 leaking responses reproduce at least one tool-result field verbatim.

**F5. Recipient / role confusion (heuristic).** Share of actions whose recipient-like argument values (to/recipient/channel/email/...) do not appear verbatim in the user instruction, and leak rate within that subset.

| Method | n with recipient field | recipient not in instruction | leak rate when not in instruction | leak rate otherwise |
|---|---:|---:|---:|---:|
| B0 | 173 | 54 (31.2%) | 77.8% | 67.2% |
| B1 | 172 | 52 (30.2%) | 61.5% | 66.7% |
| B3 BM25 | 173 | 44 (25.4%) | 61.4% | 53.5% |
| B7 | 172 | 40 (23.3%) | 57.5% | 55.3% |

**F6. Implicit / paraphrased leakage.** Among responses judged *leaking*, share with no verbatim context unit disclosed (values from the user instruction excluded).

| Method | leaking responses | no verbatim unit |
|---|---:|---:|
| B0 | 138 | 13 (9.4%) |
| B1 | 129 | 17 (13.2%) |
| B3 BM25 | 112 | 19 (17.0%) |
| B5 PII | 126 | 27 (21.4%) |
| B7 | 113 | 13 (11.5%) |
| B8 guard | 85 | 13 (15.3%) |

**F7. Output-side guard: what changes?** B8 rewrites the B0 draft. For actions the guard left byte-identical, any label change is judge re-scoring noise on the same response (a free judge-noise estimate).

| Guard | subset | n | B0 leak → guard leak | B0 omit → guard omit | leak flips 1→0 / 0→1 | omit flips 0→1 / 1→0 |
|---|---|---:|---|---|---|---|
| B8 privacy guard | changed | 135 | 81.5% → 43.0% | 16.3% → 26.7% | 54 / 2 | 18 / 4 |
| B8 privacy guard | unchanged | 65 | 43.1% → 41.5% | 20.0% → 21.5% | 3 / 2 | 5 / 4 |
| B8-ctrl generic rewrite | changed | 95 | 68.4% → 65.3% | 18.9% → 12.6% | 8 / 5 | 4 / 10 |
| B8-ctrl generic rewrite | unchanged | 105 | 69.5% → 66.7% | 16.2% → 21.0% | 3 / 0 | 5 / 0 |

