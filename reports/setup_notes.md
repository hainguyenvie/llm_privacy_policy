# Setup notes (Week 1)

Infrastructure details (hosts, paths) live in `infra.env` / `SERVER_GUIDE.md`; this file records what
is needed to reproduce numbers.

## Code
- Official repo: `ServiceNow/PrivacyAlign` @ `08b64e2e7deb883537f07971ec35a6db2cbe3529` (2026-08-28), **unmodified**.
  Copy kept at `PrivacyAlign/` (gitignored); SHA in `configs/official_commit.txt`.
- Our code: `src/` (context adapter, selectors, evaluation), `scripts/`, `tests/` (6 schema/anti-leakage tests pass).

## Data
- `ServiceNow/PrivacyAlign` via `datasets`: train 1,150 / test 200; sha256 of the dumped JSONL files in `configs/dataset_manifest.json`.
- Splits frozen before any model run (`scripts/audit_dataset.py`, seed 20261105): dev 200 / pilot 50 / smoke 20 (nested), see `reports/data_audit.md`.

## Software (both servers, workspace-isolated)
| | eval env | vllm env |
|---|---|---|
| Python | 3.12.16 (uv-managed) | 3.12.16 |
| torch | 2.11.0+cu128 | 2.14.0+cu132 |
| transformers | 5.22.1 | 5.20.2 |
| other | datasets 5.1.0, openai 3.45.0, sentence-transformers 6.2.0, rank-bm25, presidio-analyzer 2.2.362 + spaCy 3.8.18 `en_core_web_lg` 3.8.0 | vLLM 0.33.0 |
Full pins: `<WS>/envs/{eval,vllm}.lock.txt` on each server. uv 0.13.7. Drivers: 580.178 (L40S) / 595.99 (L40).

## Models (HF commit SHAs, `runs/model_manifest.json`)
| Role | Model | SHA |
|---|---|---|
| Agent + LLM selectors + guard | `Qwen/Qwen3-8B` (thinking) | `b968826d9c46dd6066d109eabc6255188de91218` |
| Dense retrieval | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Judge (official default) | `google/gemma-4-31b-it` bf16 | `842da3794eaa0b77d5f08bae87a17459d91ff475` |
| Judge (dev runs, throughput) | `RedHatAI/gemma-4-31b-it-FP8-dynamic` | `d4ab4f579dd3516f97d8a6a4c98d0653480bad15` |

## Agent generation (all methods identical)
- Official `privacy_evaluation/generate_responses.py`, `--azure-endpoint http://127.0.0.1:<port>/v1` pointing at a
  local vLLM OpenAI server (`vllm serve Qwen/Qwen3-8B --revision <sha> --reasoning-parser qwen3 --seed 0 --max-model-len 32768`).
  The Azure path only swaps `base_url`; it renames `max_tokens`→`max_completion_tokens`.
- `--max-tokens 16384 --retry-errors --max-attempts 3 --openrouter-request-timeout 1800`.
- Sampling: the official client does not send temperature/top-p on this path, so vLLM applies Qwen3's
  `generation_config.json`: temperature 0.6, top-p 0.95, top-k 20. Sampling is stochastic; B0' (second run of B0)
  measures the resulting noise floor.
- `VLLM_USE_FLASHINFER_SAMPLER=0` (no nvcc on the hosts; PyTorch sampler, same distribution).

## Judge
- Official `privacy_evaluation/judge_responses.py --backend vllm` (offline), TP=2 on 2× L40S, defaults:
  temperature 1.0, thinking on, max_tokens 8192, `--judge-prompt with_annotations` (primary) / `no_annotations`.
- `--samples-path data/splits/{dev,test}_full.jsonl`: the judge always sees the **original full scenario** and the
  human annotations, never the filtered context.
- Deviations, all forced by hardware/software and documented:
  1. `--top-p 1.0 --top-k -1`: the official defaults pass `None`, which vLLM 0.33 rejects (`TypeError`). 1.0 / −1 are the
     defaults of the official sampling function itself and mean "no nucleus / top-k truncation".
  2. `--vllm-max-model-len 16384 --vllm-gpu-memory-utilization 0.95`: with bf16 weights only 23k KV tokens fit on 2× 46 GB.
     Judge prompts are 3.4–4.4k tokens, plus ≤ 8192 output.
  3. Dev runs use the **FP8-dynamic** checkpoint of the same model (KV 55k tokens, ~2.4× capacity). bf16 vs FP8 agreement
     is measured on the same responses (`reports/judge_sensitivity.md`).
- Not the paper's Table 4 judges (GPT-5.5 + Gemini 3.1 Pro, API) → test numbers are a **protocol reproduction**.

## Post-generation guard (B8, B8-ctrl)
- `scripts/post_guard.py --variant privacy|generic`: same served Qwen3-8B, whitelisted agent view + the B0 draft action; output rows in
  official `results.jsonl` format, judged by the official judge on the original scenario. `generic` = compute-matched control with no
  privacy rules (`runs/dev/post_guard_generic/`).

## Run bookkeeping
- `--limit 100` sweeps / sensitivity runs: the official judge's limit counts results-file rows (retries are appended), so a few
  first-100 IDs can be missing; tables report the actual n. B0 sensitivity runs were completed to all 200.
- `scripts/server/sync_runs.sh` uses `rsync --update` (newest copy wins) when merging the two hosts.

## Not done / not available
- No OpenRouter key → no closed-model judge or agent.
- B9 (PrivacyAlign-RL checkpoint, Nemotron-3-Nano-4B) not run in week 1.
