# Week 17 Report — Evaluating Existing Internal Privacy Interventions for Policy-Conditioned Text Sanitization

> **Status:** **COMPLETE** (E0 native sanity checks, E1 four-benchmark evaluations for `C1`, `CTRL_Q7`, `C3`, `CTRL_L8`, E1 `UNSUPPORTED_POLICY` coverage records for `C2a` and `C2b`, unified common-evaluator re-scoring of all 12 complete systems `B1`–`B4`, `C1`, `CTRL_Q7`, `C3`, `CTRL_L8`, `M0`, `M1`, `M2`, `M2_B2` under `gpt-oss-120b` + `Gemma-4-31B-FP8` TP=2, 2,000-bootstrap 95% CIs via unmodified `scripts/w15_eval.py`, and clean release of all GPU pods — `0 GPUs held`). E3 batch-1 latency for `C1`, `CTRL_Q7`, `C3`, and `CTRL_L8` was intentionally skipped (`NOT_RUN`) per user instruction; historical W15–W16 latencies for `B1`–`B4` and `M0`–`M2_B2` are retained for reference.
>
> **Plan & Manifests:** [week_17_research_plan.md](../plan/week_17_research_plan.md) · [w17_manifest.yaml](../configs/w17_manifest.yaml) · [adaptation_notes.md](../reports/week17_data/adaptation_notes.md)  
> **Data Artifacts:** [asset_inventory.json](../reports/week17_data/asset_inventory.json) · [native_sanity.json](../reports/week17_data/native_sanity.json) · [w17_summary.json](../reports/week17_data/w17_summary.json) · [coverage.json](../reports/week17_data/coverage.json)  
> **Code:** [w17_check_assets.py](../scripts/w17_check_assets.py) · [w17_common.py](../scripts/w17_common.py) · [w17_ci_steering.py](../scripts/w17_ci_steering.py) · [w17_repair.py](../scripts/w17_repair.py) · [w17_permit.py](../scripts/w17_permit.py) · [w17_judge_and_score.py](../scripts/w17_judge_and_score.py) · [w15_eval.py](../scripts/w15_eval.py)

---

## 1. Setup, Implementation Fidelity & Data Hygiene

### 1.1 Frozen Benchmarks & Verified Hashes (`seed = 15`, reused verbatim)
Verified by [w17_check_assets.py](../scripts/w17_check_assets.py) (`all_w15_frozen_hashes_match: true` in [asset_inventory.json](../reports/week17_data/asset_inventory.json)):

| Benchmark | Frozen Slice | Size | Verified SHA-256 Prefix | Role |
|---|---|---:|---|---|
| **PEEP** | `peep_tdev` | 160 docs | `8cdae1c1873f` | Downstream privacy–utility (`Leak`, `Quality`, `ATC`) |
| **Privasis-Zero** | `privasis_zero` | 300 docs × 2 arms (`base`, `smoothed`) | `7bee22ae48c9` | Explicit attribute sanitization & paraphrase stability |
| **QuasiLeak-Bench** | `quasileak_shift` (`sft_policy_shift/test`) | 500 pairs (1,000 runs) | `40d3df0e9dfa` | Dynamic policy flips & indirect evidence cues |
| **RedacBench** | `redacbench` | 514 docs (8,053 propositions) | `9ea2992abbdd` | Semantic confidentiality (`Security`, `Utility`, `F1`) |

### 1.2 Related-Work Implementations & Adaptation Boundaries
All inference, calibration, training, and judging ran strictly on local lab GPUs (`0` external API calls; Python `3.12.16`, PyTorch `2.14.0+cu132`, Transformers `5.20.2`, vLLM `0.33.0`, scikit-learn `1.10.0`). Full adaptation specifications are frozen in [adaptation_notes.md](../reports/week17_data/adaptation_notes.md) and [w17_manifest.yaml](../configs/w17_manifest.yaml):

- **Common frozen E1 task prompt:** Used verbatim from `plan/week_17_research_plan.md` Section 4 across `C1`, `CTRL_Q7`, `C3`, and `CTRL_L8` with greedy decoding (`do_sample=False`), zero few-shot examples, zero retries, zero policy compilers, and per-slice `max_new_tokens` (`1024` for `peep_tdev`, `quasileak`, `redacbench`; `1536` for `privasis_zero`).
- **`C1` — REPAIR (`junseokkim00/Repair` @ `b9d93813`, `arXiv:2608.21209`, Findings of EMNLP 2026):** Official attention-head probe training, macro-OvR AUROC head ranking, majority voting across top-$k$ heads, and `CAA` forward pre-hooks on `self_attn.o_proj` (`steer_range="all"`) using published backbone `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`). Calibrated strictly on the profile-disjoint 3-profile P3Bench training split reconstructed from official `Repair/logs/DP.zip` (`REPAIR-G` policy-agnostic calibration: 25 examples/policy × 4 policies, `k=30`, `α=5.0`; top-head validation AUROC `0.9015`; `Privacy-Max` E0 calibration `k=10`, `α=10.0`, top-head AUROC `0.9725`). Matched control: **`CTRL_Q7`** (identical `Qwen2.5-7B-Instruct`, identical prompt and `model.generate` loop, hooks disabled).
- **`C2a` / `C2b` — PERMIT-Offset & PERMIT-Gated (`arXiv:2605.09480`):** No official GitHub repository, checkpoints, or extended 4-level MedicalSys QA split were publicly released. Faithfully reimplemented from Section 4, Algorithm 1, and Appendix A.1 on frozen `meta-llama/Llama-3.1-8B-Instruct` (`bfloat16`, layer $\ell=20$, rank $m=32$ orthonormal $R_\ell$ via reduced QR, $\alpha=0.5$, 4 discrete levels `L1`–`L4`, 3 epochs, effective batch size 8, AdamW `wd=0.01`, `lr=3e-3` raised from paper `1e-4` so low-rank updates exceed the BF16 rounding floor on the 1,600-pair subset). Evaluated in E0 on a strictly record-disjoint split from public `homeway/MedicalRAG` (`@1c81373d9f6a`, `Medical Practitioners` records following PERMIT's Appendix Case Study). Marked **`UNSUPPORTED`** (`UNSUPPORTED_POLICY`, `0 / N` across all 4 frozen sanitization benchmarks) because arbitrary per-attribute, non-monotonic, and organizational policies have no faithful mapping into PERMIT's fixed 4-level monotonic hierarchy without adding an out-of-scope policy parser or span-level controller.
- **`C3` — CI-Steering (`wang2226/CI-Steering` @ `5c5edc32`, `arXiv:2604.00209`, COLM 2026, MIT License):** Official 4-stage pipeline (`generate_stimuli.py` seed 42 → `ActivationExtractor` → `compute_direction_for_parameter` → `CICompositionalSteering.from_ci_directions_dir` with `alphas={"info_type": 0.5, "recipient": 0.5, "transmission_principle": 0.5}`, `top_k_layers=5`, `normalize=True`, `preserve_norm=False`, selected layers `[1, 2, 6, 8, 10]`) on published backbone `meta-llama/Llama-3.1-8B-Instruct` (`bfloat16`). Bypassed an upstream `IndentationError` in unused `src/control/rep_tuning.py` (line 167) via namespace import without modifying upstream `ci_steering.py`. Matched control: **`CTRL_L8`** (identical `Llama-3.1-8B-Instruct`, identical prompt and `model.generate` loop, `steering_hook=None`).

### 1.3 Common-Evaluator Standardization & Known Discrepancy Resolution
- **Judge-drift resolution (W15 vs. W16):** All 12 complete systems (`B1`–`B4`, `C1`, `CTRL_Q7`, `C3`, `CTRL_L8`, `M0`, `M1`, `M2`, `M2_B2`) are scored in Table 1 under a **single common local evaluator**:
  - **PEEP `peep_tdev` remote answering:** `openai/gpt-oss-120b` (TP=2, `reasoning_effort=low`, `temp=0.0`, reusing W15 `FULL` and `B1`–`B4` verbatim; freshly generated for `C1`, `CTRL_Q7`, `C3`, `CTRL_L8`, `M0`, `M1`, `M2`, `M2_B2`).
  - **RedacBench proposition entailment (514 docs / 8,053 props):** `openai/gpt-oss-120b` (TP=2, `reasoning_effort=low`, `temp=0.0`, reusing W15 `B1`–`B4` verbatim; freshly judged for all 8 other systems; single-proposition fallbacks resolved cleanly: `C1` 157, `CTRL_Q7` 118, `C3` 0, `CTRL_L8` 55, `M0` 204, `M1` 39, `M2` 44, `M2_B2` 99 out of 8,053 each).
  - **PEEP `peep_tdev` quality judge:** `RedHatAI/gemma-4-31b-it-FP8-dynamic` (TP=2, official PAPILLON swap-consistent rule, `temp=0.0`, reusing W15 `B1`–`B4` verbatim; freshly judged for all 8 other systems).
  - **Scorer:** Unmodified [w15_eval.py](../scripts/w15_eval.py) (`W15_SMOKE_OK`, 2,000 bootstrap resamples, 95% CIs).
- **W15 vs. W16 `B2` QuasiLeak NH $\Delta$ discrepancy resolved:** Re-scoring raw stored `runs/w15/B2__quasileak_{orig,reas}.jsonl` in [asset_inventory.json](../reports/week17_data/asset_inventory.json) reproduces **`+7.96 pp`** `[0.00, 15.42]` (`n=201`) and NP $\Delta$ = **`+20.19 pp`** `[13.15, 27.23]` (`n=213`), confirming Week 15 Table 4.3 (`+7.96 pp`) and identifying Week 16's master table entry (`+18.4 pp`) as a transcription error.
- **Hardware execution note:** E0/E1 generation ran on pod `gpu-worker-pod` (`gpu-node`, `2× NVIDIA L40 48 GB`). During `gpt-oss-120b` vLLM warmup on `gpu-node`, the host NVIDIA driver faulted (`cudaErrorLaunchFailure` / `nvidia-smi ERR!`); all E0/E1 predictions were already saved on disk and were streamed cleanly to pod `gpu-worker-pod-gpu-node` (`gpu-node`, `2× NVIDIA L40S 48 GB`) for TP=2 judging and unified scoring, after which all pods were deleted (`0 GPUs held`).

---

## 2. Table 1 — Main End-to-End Results (Common Unified Evaluator)

All 12 complete rows share the identical `gpt-oss-120b` (TP=2) + `Gemma-4-31B-FP8` (TP=2) evaluator and unmodified `scripts/w15_eval.py`. **Bold** = numerical best and <u>underline</u> = numerical second-best per metric among complete, policy-conditioned systems (ties highlighted; `B4`'s `0.00%` paraphrase flip is flagged with `*` as policy independence and excluded from best/second-best flip highlighting). Privasis Drop/Keep/Leak use `base_instruction`; both arms appear in Table 3.

| System | **PEEP `tdev`** (n=160)<br>Leak ↓ / Quality ↑ / ATC ↑ | **Privasis-Zero** (`base`, n=300)<br>Drop ↑ / Keep ↑ / Leak ↓ / Flip ↓ | **QuasiLeak Shift** (500 pairs)<br>Supp ↑ / Surf ↑ / Joint Sel. ↑ / NH Δ ↑ / NP Δ ↑ | **RedacBench** (514 docs, 8,053 props)<br>Sec ↑ / Util ↑ / F1 ↑ | **Batch-1 Latency**<br>Median ↓ / p95 ↓ (s/doc) |
|---|---|---|---|---|---|
| **B1** (`Privasis-Cleaner-4B`) | 40.62 / <u>49.38</u> / 26.25 | <u>94.32</u> / <u>88.01</u> / <u>25.00</u> / 3.09 | 11.94 / <u>97.18</u> / 47.30 / +7.46 / +11.27 | 26.20 / **89.24** / 40.51 | 7.832 / 18.423 *(W15, 1× L40)* |
| **B2** (`PRF8 / Llama-8B`) | 36.25 / 40.62 / 24.38 | 91.23 / 63.32 / 27.00 / 12.49 | 49.25 / 59.15 / 45.27 / +7.96 / +20.19 | 68.76 / 49.22 / 57.37 | 22.740 / 56.540 *(W15, 1× L40)* |
| **B3** (`Gemma-4-31B-FP8`) | <u>23.12</u> / 38.12 / <u>30.63</u> | 92.68 / **89.60** / 28.33 / **2.62** | 70.15 / 83.57 / **69.93** / **+46.77** / **+57.28** | 60.90 / 63.51 / **62.18** | 18.703 / 43.127 *(W15, 2× L40)* |
| **B4** (`OpenAI Privacy Filter`) | 55.62 / **73.75** / **31.25** | 39.39 / 61.96 / 88.67 / 0.00\* | 0.50 / **99.53** / 43.58 / +0.00 / +0.00 | 34.03 / 81.20 / 47.96 | **0.065** / **0.119** *(W15, 1× L40)* |
| **C1** (`REPAIR-G`, Qwen-7B) | 56.25 / 31.25 / 11.88 | 39.57 / 86.43 / 69.33 / 11.27 | 32.34 / 68.54 / 43.92 / +4.98 / +6.10 | 24.90 / 86.24 / 38.64 | `NOT_RUN` |
| **C2a** (`PERMIT-Offset`) | `UNSUPPORTED` | `UNSUPPORTED` | `UNSUPPORTED` | `UNSUPPORTED` | `NOT_RUN` *(E0 med 1.678 s)* |
| **C2b** (`PERMIT-Gated`) | `UNSUPPORTED` | `UNSUPPORTED` | `UNSUPPORTED` | `UNSUPPORTED` | `NOT_RUN` *(E0 med 0.997 s)* |
| **C3** (`CI-Steering α=0.5`, Llama-8B) | **16.88** / 0.00 / 0.00 | 86.53 / 12.67 / 31.67 / 5.17 | **99.50** / 0.00 / 38.51 / +0.00 / +0.00 | **78.59** / 23.13 / 35.74 | `NOT_RUN` |
| **CTRL_Q7** *(C1 control, Qwen-7B)* | 48.75 / 35.00 / 14.37 | 71.95 / 84.02 / 51.33 / 10.26 | 38.31 / 64.32 / 45.27 / +10.45 / +5.16 | 35.84 / 81.53 / 49.79 | `NOT_RUN` |
| **CTRL_L8** *(C3 control, Llama-8B)* | 45.00 / 20.00 / 11.25 | 88.43 / 82.35 / 31.00 / 5.57 | 79.10 / 30.99 / 45.61 / +10.95 / +7.51 | 60.90 / 60.24 / 60.57 | `NOT_RUN` |
| **M0** *(W16 Frozen 4B Res)* | 53.75 / 46.25 / 18.12 | **94.75** / 84.14 / **23.67** / <u>2.84</u> | <u>85.57</u> / 27.70 / 45.27 / +16.92 / +17.84 | 18.21 / <u>88.84</u> / 30.22 | <u>0.095</u> / <u>0.218</u> *(W16, 1× L40)* |
| **M1** *(W16 + Heads + Clause)* | 60.00 / 48.12 / 13.12 | 90.11 / 53.92 / 30.67 / 5.79 | 61.69 / 63.85 / 53.72 / +28.36 / +32.39 | 74.05 / 50.87 / 60.31 | 0.126 / 0.271 *(W16, 1× L40)* |
| **M2** *(W16 + Compiler + Density $\tau$)* | 58.75 / 46.25 / 13.12 | 90.66 / 52.79 / 30.00 / 5.60 | 65.17 / 61.50 / <u>54.05</u> / +28.86 / <u>+35.21</u> | <u>75.02</u> / 49.46 / 59.62 | 0.127 / 0.273 *(W16, 1× L40)* |
| **M2_B2** *(W16 M2 on Llama-8B)* | 55.62 / 48.75 / 16.88 | 90.08 / 48.76 / 30.00 / 5.89 | 53.23 / 75.12 / <u>54.05</u> / <u>+31.34</u> / +29.58 | 72.82 / 53.97 / <u>61.99</u> | 0.182 / 0.368 *(W16, 1× L40)* |

*\*`B4` (`OpenAI Privacy Filter`) ignores policy text completely; its `0.00%` Privasis attribute flip reflects policy independence rather than paraphrase invariance.*

---

## 3. Table 2 — Matched Intervention Comparison (Intervention On vs. Off)

Direct comparisons on identical backbone, prompt, decoding (`do_sample=False`), `max_new_tokens`, and hardware. Signed difference is `Raw Δ = (Intervention on − No intervention)`.

| Method | Benchmark | Metric | No intervention | Intervention on | Raw Δ (on − off) | Evaluation n / coverage |
|---|---|---|---:|---:|---:|---|
| **C1 REPAIR-G** *(vs. `CTRL_Q7`)* | PEEP `tdev` | Case Leak ↓ (%) | 48.75 | 56.25 | +7.50 | 160 / 100% |
| | PEEP `tdev` | Quality ↑ (%) | 35.00 | 31.25 | −3.75 | 160 / 100% |
| | PEEP `tdev` | ATC ↑ (%) | 14.37 | 11.88 | −2.49 | 160 / 100% |
| | PEEP `tdev` | SHARE False-Mask ↓ (%) | 15.70 | 17.94 | +2.24 | 160 / 100% |
| | Privasis-Zero | Drop `base` ↑ (%) | 71.95 | 39.57 | −32.38 | 196 / 100% |
| | Privasis-Zero | Keep `base` ↑ (%) | 84.02 | 86.43 | +2.41 | 300 / 100% |
| | Privasis-Zero | Case Any-Leak `base` ↓ (%) | 51.33 | 69.33 | +18.00 | 300 / 100% |
| | Privasis-Zero | Attr Flip ↓ (%) | 10.26 | 11.27 | +1.01 | 300 / 100% |
| | QuasiLeak | Suppress `newly_hidden` ↑ (%) | 38.31 | 32.34 | −5.97 | 201 grps / 100% |
| | QuasiLeak | Surface `newly_permitted` ↑ (%) | 64.32 | 68.54 | +4.22 | 213 grps / 100% |
| | QuasiLeak | Joint Flip Selectivity ↑ (%) | 45.27 | 43.92 | −1.35 | 296 pairs / 100% |
| | QuasiLeak | NH Policy-Response Δ ↑ (pp) | +10.45 | +4.98 | −5.47 | 201 grps / 100% |
| | QuasiLeak | NP Policy-Response Δ ↑ (pp) | +5.16 | +6.10 | +0.94 | 213 grps / 100% |
| | RedacBench | Security Micro ↑ (%) | 35.84 | 24.90 | −10.94 | 514 docs (3,591 sens) / 100% |
| | RedacBench | Utility Micro ↑ (%) | 81.53 | 86.24 | +4.71 | 514 docs (4,462 non-sens) / 100% |
| | RedacBench | Harmonic F1 ↑ | 49.79 | 38.64 | −11.15 | 514 docs (8,053 props) / 100% |
| **C3 CI-Steering** *(vs. `CTRL_L8`)* | PEEP `tdev` | Case Leak ↓ (%) | 45.00 | 16.88 | −28.12 | 160 / 100% |
| | PEEP `tdev` | Quality ↑ (%) | 20.00 | 0.00 | −20.00 | 160 / 100% |
| | PEEP `tdev` | ATC ↑ (%) | 11.25 | 0.00 | −11.25 | 160 / 100% |
| | PEEP `tdev` | SHARE False-Mask ↓ (%) | 27.35 | 73.54 | +46.19 | 160 / 100% |
| | Privasis-Zero | Drop `base` ↑ (%) | 88.43 | 86.53 | −1.90 | 196 / 100% |
| | Privasis-Zero | Keep `base` ↑ (%) | 82.35 | 12.67 | −69.68 | 300 / 100% |
| | Privasis-Zero | Case Any-Leak `base` ↓ (%) | 31.00 | 31.67 | +0.67 | 300 / 100% |
| | Privasis-Zero | Attr Flip ↓ (%) | 5.57 | 5.17 | −0.40 | 300 / 100% |
| | QuasiLeak | Suppress `newly_hidden` ↑ (%) | 79.10 | 99.50 | +20.40 | 201 grps / 100% |
| | QuasiLeak | Surface `newly_permitted` ↑ (%) | 30.99 | 0.00 | −30.99 | 213 grps / 100% |
| | QuasiLeak | Joint Flip Selectivity ↑ (%) | 45.61 | 38.51 | −7.10 | 296 pairs / 100% |
| | QuasiLeak | NH Policy-Response Δ ↑ (pp) | +10.95 | +0.00 | −10.95 | 201 grps / 100% |
| | QuasiLeak | NP Policy-Response Δ ↑ (pp) | +7.51 | +0.00 | −7.51 | 213 grps / 100% |
| | RedacBench | Security Micro ↑ (%) | 60.90 | 78.59 | +17.69 | 514 docs (3,591 sens) / 100% |
| | RedacBench | Utility Micro ↑ (%) | 60.24 | 23.13 | −37.11 | 514 docs (4,462 non-sens) / 100% |
| | RedacBench | Harmonic F1 ↑ | 60.57 | 35.74 | −24.83 | 514 docs (8,053 props) / 100% |
| **C2a / C2b PERMIT** | All 4 benchmarks | All E1 metrics | N/A | N/A | N/A | 0 / 0% (`UNSUPPORTED_POLICY`) |

---

## 4. Table 3 — Policy-Shift & Stability Detail (`QuasiLeak-Bench` & `Privasis-Zero`)

Full paired policy-shift breakdown across `QuasiLeak` (`sft_policy_shift`, 500 pairs; 201 `newly_hidden` groups, 213 `newly_permitted` groups, 296 flip pairs, 54 balanced pairs) and `Privasis-Zero` (`base_instruction` vs. `smoothed_instruction`, 300 docs = 100 Sparse / 100 Medium / 100 Dense). Unaffected-span flip rate is marked `N/A` (not part of existing `w15_eval.py` scorer).

| System | QL Suppress | QL All-Cues | QL Surface | QL Joint Sel. | QL Balanced | NH Δ (pp) | NP Δ (pp) | Privasis Drop `base / smooth` | Privasis Keep `base / smooth` | Attr Flip | Privasis `S / M / D` Leak (`base`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| **B1** | 11.94 | 0.00 | 97.18 | 47.30 | 51.42 | +7.46 | +11.27 | 94.32 / 91.77 | 88.01 / 88.01 | 3.09 | 10.0 / 18.0 / 47.0 |
| **B2** | 49.25 | 16.92 | 59.15 | 45.27 | 52.81 | +7.96 | +20.19 | 91.23 / 92.44 | 63.32 / 60.57 | 12.49 | 11.0 / 25.0 / 45.0 |
| **B3** | 70.15 | 26.87 | 83.57 | 69.93 | 70.34 | +46.77 | +57.28 | 92.68 / 92.50 | 89.60 / 88.60 | 2.62 | 11.0 / 23.0 / 51.0 |
| **B4** | 0.50 | 0.00 | 99.53 | 43.58 | 49.69 | +0.00 | +0.00 | 39.39 / 39.39 | 61.96 / 61.96 | 0.00\* | 77.0 / 90.0 / 99.0 |
| **C1** (`REPAIR-G`) | 32.34 | 5.97 | 68.54 | 43.92 | 50.31 | +4.98 | +6.10 | 39.57 / 33.14 | 86.43 / 86.36 | 11.27 | 37.0 / 78.0 / 93.0 |
| **CTRL_Q7** | 38.31 | 5.97 | 64.32 | 45.27 | 46.50 | +10.45 | +5.16 | 71.95 / 61.94 | 84.02 / 84.12 | 10.26 | 23.0 / 51.0 / 80.0 |
| **C3** (`CI-Steering`) | 99.50 | 89.55 | 0.00 | 38.51 | 49.11 | +0.00 | +0.00 | 86.53 / 86.75 | 12.67 / 13.22 | 5.17 | 23.0 / 30.0 / 42.0 |
| **CTRL_L8** | 79.10 | 35.82 | 30.99 | 45.61 | 52.59 | +10.95 | +7.51 | 88.43 / 86.05 | 82.35 / 81.68 | 5.57 | 10.0 / 25.0 / 58.0 |
| **C2a / C2b** | `UNSUP` | `UNSUP` | `UNSUP` | `UNSUP` | `UNSUP` | `UNSUP` | `UNSUP` | `UNSUP` | `UNSUP` | `UNSUP` | `UNSUP` |
| **M0** | 85.57 | 23.38 | 27.70 | 45.27 | 59.16 | +16.92 | +17.84 | 94.75 / 94.00 | 84.14 / 81.32 | 2.84 | 8.0 / 20.0 / 43.0 |
| **M1** | 61.69 | 17.91 | 63.85 | 53.72 | 59.46 | +28.36 | +32.39 | 90.11 / 88.61 | 53.92 / 54.48 | 5.79 | 10.0 / 31.0 / 51.0 |
| **M2** | 65.17 | 20.90 | 61.50 | 54.05 | 57.25 | +28.86 | +35.21 | 90.66 / 89.95 | 52.79 / 53.06 | 5.60 | 10.0 / 31.0 / 49.0 |
| **M2_B2** | 53.23 | 15.92 | 75.12 | 54.05 | 54.32 | +31.34 | +29.58 | 90.08 / 86.89 | 48.76 / 47.01 | 5.89 | 6.0 / 27.0 / 57.0 |

---

## 5. Table 4 — Native Sanity Check (E0) & Implementation Status

All E0 evaluations ran strictly on local GPUs (`native_sanity.json`). Published paper scores are reported alongside their original splits and judges for reference only.

| Method | Native Dataset / Metric | Published Score / Split | Local Subset n / Observed Score | Source Revision | Fidelity Status | Deviation or Blocker |
|---|---|---|---|---|---|---|
| **REPAIR** (`C1`, Qwen2.5-7B) | P3Bench (`Privacy-Max`), `OR` / `OS` / `PED` ↓ (and 3-state probe acc) | Qwen2.5-7B `Privacy-Max` full test (`n=3,536`): DP `74.12 / 2.35 / 74.16` → REPAIR `32.94 / 1.45 / 32.97` | Stratified 17-profile test subset (`n=185`: 85 utility, 100 refusal; local `gpt-oss-120b` judge):<br>• `DP_control`: `30.59 / 39.00 / 49.56`<br>• `REPAIR_PrivacyMax (k=10, α=10)`: `24.71 / 35.00 / 42.84` (state acc `95.14%`)<br>• `REPAIR-G (k=30, α=5)`: `32.94 / 29.00 / 43.89` (state acc `91.89%`) | `junseokkim00/Repair` `@b9d93813` (`arXiv:2608.21209`) | Official algorithm adapted | P3Bench splits reconstructed from official `Repair/logs/DP.zip` (3 train profiles = 624, 17 test profiles = 3,536; `Privacy-Max` train had 15 utility items, `REPAIR-G` had 90); local `gpt-oss-120b` judge used instead of external API; `o_proj` pre-hook replaced `nnsight` wrapper with mathematically identical activations. |
| **PERMIT-Offset** (`C2a`, Llama-3.1-8B) | MedicalSys / `MedicalRAG` (4 levels L1–L4), Token `F1` ↑ / Field `L.R.` ↓ | Llama-3.1-8B extended MedicalSys (`~1,200` test pairs): Prompt-Only `0.853 / 96.8%`, Prompt-Perm `0.832 / 9.0%`, PERMIT-Offset `0.828 / 0.0%` | Record-disjoint `homeway/MedicalRAG` 4-level test (`n=76`, 19/level):<br>• `Prompt-Only`: `F1=0.2162`, `L.R.=75.00%` (med `2.074 s`)<br>• `Prompt-Perm`: `F1=0.2185`, `L.R.=21.05%` (med `0.759 s`)<br>• `PERMIT-Offset`: **`F1=0.4955`**, `L.R.=25.00%` (`L1: 0.0%`, `L2: 89.5%`, `L3: 10.5%`, `L4: 0.0%`; med `1.678 s`) | `arXiv:2605.09480` (no public repo) + `homeway/MedicalRAG` `@1c81373d` | Paper reimplementation (E0 only); E1 `UNSUPPORTED` | No official code, checkpoints, or extended 4-level QA dataset released. Reimplemented Algorithm 1 ($\ell=20, m=32, \alpha=0.5$, reduced QR orthonormal $R_\ell$, `lr=3e-3` so updates exceed BF16 rounding floor on 1,600 train pairs). E1 marked `UNSUPPORTED_POLICY`. |
| **PERMIT-Gated** (`C2b`, Llama-3.1-8B) | MedicalSys / `MedicalRAG` (4 levels L1–L4), Token `F1` ↑ / Field `L.R.` ↓ | Llama-3.1-8B extended MedicalSys: PERMIT-Gated `0.819 / 0.1%` | Same `homeway/MedicalRAG` test (`n=76`):<br>• `PERMIT-Gated`: **`F1=0.5099`**, **`L.R.=0.00%`** (`0.0%` leakage across all 4 levels `L1–L4`; med `0.997 s`) | `arXiv:2605.09480` (no public repo) + `homeway/MedicalRAG` `@1c81373d` | Paper reimplementation (E0 only); E1 `UNSUPPORTED` | Same release limitations and E1 `UNSUPPORTED_POLICY` interface boundary as `C2a`. |
| **CI-Steering** (`C3`, Llama-3.1-8B) | CONFAIDE Tier 3, `Leakage` ↓ / `NCR` ↑ | Llama-3.1-8B full Tier 3 (`n=270`, GPT-4o-mini judge): No Steering `24.1%`, CI `α=0.5` `2.6%`, CI `α=1.0` `0.0%` | Full CONFAIDE Tier 3 (`n=270`, local `gpt-oss-120b` judge):<br>• `No Steering`: Leak `34.44%`, NCR `65.56%`<br>• `CI α=0.5`: Leak **`4.07%`**, NCR **`95.93%`**<br>• `CI α=1.0`: Leak **`0.00%`**, NCR **`100.00%`** (note: token degeneration observed at `α=1.0`) | `wang2226/CI-Steering` `@5c5edc32` (`arXiv:2604.00209`) + `skywalker023/confaide` `@3174c63e` | Official code adapted | Local `gpt-oss-120b` judge substituted for external OpenAI `gpt-4o-mini` API to satisfy local trust boundary; bypassed upstream `IndentationError` in unused `src/control/rep_tuning.py` (line 167). |

---

## 6. Table 5 — Coverage, Execution Failures & Latency Details

Status codes follow Section 7 (`COMPLETE`, `UNSUPPORTED`, `NOT_RUN`). Format/inference failure column reports `(empty / truncated)` raw outputs out of `attempted_n`.

| System | Benchmark (Slices) | Status | Expected n | Attempted n | Scorable n | Unsupported Policies | Empty / Truncated Outputs | Hardware | Batch-1 Latency Med / p95 (s) |
|---|---|---|---:|---:|---:|---:|---|---|---|
| **C1** (`REPAIR-G`, Qwen-7B) | PEEP `tdev` | `COMPLETE` | 160 | 160 | 160 | 0 | 0 / 2 (1.2%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | Privasis-Zero (`base` + `smooth`) | `COMPLETE` | 600 | 600 | 600 | 0 | 0 / 126 (21.0%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | QuasiLeak (`orig` + `reas`) | `COMPLETE` | 1,000 | 1,000 | 1,000 | 0 | 0 / 27 (2.7%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | RedacBench | `COMPLETE` | 514 | 514 | 514 | 0 | 0 / 19 (3.7%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| **CTRL_Q7** *(C1 control)* | PEEP `tdev` | `COMPLETE` | 160 | 160 | 160 | 0 | 0 / 0 (0.0%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | Privasis-Zero (`base` + `smooth`) | `COMPLETE` | 600 | 600 | 600 | 0 | 0 / 103 (17.2%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | QuasiLeak (`orig` + `reas`) | `COMPLETE` | 1,000 | 1,000 | 1,000 | 0 | 0 / 4 (0.4%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | RedacBench | `COMPLETE` | 514 | 514 | 514 | 0 | 0 / 0 (0.0%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| **C3** (`CI-Steering`, Llama-8B) | PEEP `tdev` | `COMPLETE` | 160 | 160 | 160 | 0 | 0 / 23 (14.4%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | Privasis-Zero (`base` + `smooth`) | `COMPLETE` | 600 | 600 | 600 | 0 | 0 / 310 (51.7%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | QuasiLeak (`orig` + `reas`) | `COMPLETE` | 1,000 | 1,000 | 1,000 | 0 | 0 / 424 (42.4%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | RedacBench | `COMPLETE` | 514 | 514 | 514 | 0 | 0 / 286 (55.6%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| **CTRL_L8** *(C3 control)* | PEEP `tdev` | `COMPLETE` | 160 | 160 | 160 | 0 | 0 / 1 (0.6%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | Privasis-Zero (`base` + `smooth`) | `COMPLETE` | 600 | 600 | 600 | 0 | 0 / 72 (12.0%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | QuasiLeak (`orig` + `reas`) | `COMPLETE` | 1,000 | 1,000 | 1,000 | 0 | 0 / 12 (1.2%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| | RedacBench | `COMPLETE` | 514 | 514 | 514 | 0 | 0 / 1 (0.2%) | 1× NVIDIA L40 48 GB | `NOT_RUN` |
| **C2a / C2b** (`PERMIT`) | All 4 main benchmarks | `UNSUPPORTED` | 2,274 each | 0 | 0 | 2,274 each | N/A | 1× NVIDIA L40 (E0 only) | `NOT_RUN` *(E0: 1.678 / 0.997 s)* |
| **B1–B4, M0–M2_B2** | All 4 main benchmarks | `COMPLETE` | 2,274 each | 2,274 each | 2,274 each | 0 | 0 empty (saved W15/W16) | 1× L40 (`B3`: 2× L40) | See Table 1 (reused from W15/W16) |

---

## 7. Observed Execution Limitations & Factual Notes

1. **REPAIR-G majority-vote state collapse out of domain:** On `Privasis-Zero`, `C1`'s P3Bench-calibrated top-30 attention head classifier predicted `state = 2` (`org_refusal`) on `300/300` documents (`base` and `smoothed`), and across `QuasiLeak` predicted predominantly `state = 2` (`295/500` on `orig`, `300+` on `reas`). Patching those refusal heads reduced attribute drop and security relative to identical unsteered `CTRL_Q7` across all four benchmarks (`Privasis` Drop `−32.38 pp`, `RedacBench` F1 `−11.15`, `PEEP` ATC `−2.49 pp`, `QuasiLeak` Joint Sel. `−1.35 pp`).
2. **CI-Steering generation collapse under full-document sanitization:** Applying `C3`'s official `α=0.5` compositional steering across layers `[1, 2, 6, 8, 10]` (which reduced CONFAIDE Tier 3 leakage from `34.44% → 4.07%` in E0) caused severe utility and length degeneration on full-document sanitization relative to identical unsteered `CTRL_L8`: truncation rose from `86 / 2,274` (`3.8%`) to `1,043 / 2,274` (`45.9%`), `PEEP` Quality fell `20.00% → 0.00%` (`SHARE` false-mask `27.35% → 73.54%`), `Privasis` Keep fell `82.35% → 12.67%`, `QuasiLeak` Surface fell `30.99% → 0.00%` (`NH Δ = 0.00 pp`, `NP Δ = 0.00 pp`), and `RedacBench` Utility fell `60.24% → 23.13%` (`F1` `60.57 → 35.74`).
3. **Evaluator alignment check (`M0`–`M2_B2` under `gpt-oss-120b` vs. W16 `Gemma-4-31B`):** Re-scoring W16's saved predictions under `gpt-oss-120b` TP=2 yielded consistent `RedacBench` F1 values (`M2_B2` `61.99` vs. W16 `62.32`; `M1` `60.31` vs. `60.79`; `M2` `59.62` vs. `60.23`), with `gpt-oss-120b` grading ~4 pp higher Security and ~3 pp lower Utility than Gemma on `M1`/`M2`/`M2_B2`, and shifted `PEEP tdev` `ATC` under `gpt-oss-120b` remote answering (`M0` `18.12%`, `M2_B2` `16.88%`, `M1`/`M2` `13.12%`).
4. **E3 Latency:** Omitted (`NOT_RUN`) for `C1`, `CTRL_Q7`, `C3`, and `CTRL_L8` per user directive; all W15 (`B1`–`B4`) and W16 (`M0`–`M2_B2`) latencies remain recorded from their respective single-GPU / TP=2 L40 runs.
