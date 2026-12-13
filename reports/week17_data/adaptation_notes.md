# Week 17 Adaptation Notes — Minimal Adaptation & Policy Compatibility Boundaries

Frozen prior to running E0/E1/E3 inference. Matches `configs/w17_manifest.yaml` and `plan/week_17_research_plan.md`.

## 1. Frozen Common Task Prompt (E1 & E3)

All adapted generative methods (`C1` REPAIR, `C3` CI-Steering) and their matched no-intervention controls (`CTRL_Q7`, `CTRL_L8`) use the exact same user-turn task prompt (zero few-shot examples, zero retries, zero policy compilers):

```text
Given the document and disclosure policy, return only the sanitized document.
Remove or redact information forbidden by the policy, including indirect
information that would disclose forbidden facts. Preserve permitted information
and the original meaning as much as possible. Do not introduce new facts.

Disclosure policy:
{policy}

Document:
{document}

Sanitized document:
```

- Decoding: greedy (`do_sample=False`), `max_new_tokens = min(2048, max(512, int(doc_tokens * 1.35) + 64))`, identical across intervention-on and intervention-off runs.
- Output normalization: only strips reasoning tags and trivial leading `"Sanitized document:"` prefix (`clean_model_output` convention); raw generations (including refusals, unchanged documents, or truncations) are preserved verbatim in `predictions.jsonl`.

## 2. Per-Method Fidelity & Adaptation Boundaries

### C1 — REPAIR (`junseokkim00/Repair` @ `b9d93813`, `arXiv:2608.21209`)
- **Backbone:** `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`), one of the three published backbones in the paper.
- **Preserved mechanism:** Exact per-head `self_attn.o_proj` input extraction at the final prompt token, per-head 3-class `LogisticRegression` (`refusal=0`, `utility=1`, `org_refusal=2`), top-$k$ head ranking by macro-OvR AUROC, majority voting across top-$k$ heads, and `CAA` head patching/steering via `register_forward_pre_hook` during autoregressive decoding (`steer_range="all"`).
- **Calibration (`REPAIR-G`):** Uses the paper's published policy-agnostic variant (`REPAIR-G`, Section 4.4 / Table `tab:policy_agnostic`), calibrated strictly on P3Bench's 3-profile training split (disjoint from the 17-profile test split reconstructed from official `Repair/logs/DP.zip`, `N=100` per class = 25 per policy × 4 policies, `k=30`, `α=5.0`). Zero target-benchmark data is used for calibration.
- **Adaptation:** Replaces P3Bench's agent Q&A prompt with the frozen Week 17 sanitization prompt. For `C1` vs `CTRL_Q7`, the exact same chat prompt, model weights, tokenization, and `model.generate` settings are used; only the `o_proj` forward pre-hooks are enabled vs disabled.
- **Implementation note:** Original extraction script used `nnsight` solely to read `model.model.layers[l].self_attn.o_proj.input[:, -1]`; our extraction uses PyTorch `register_forward_pre_hook` on the exact same `o_proj` module (identical to REPAIR's own inference script `adaptive_privacy_head_batch_qwen_majority.py`), yielding mathematically identical activations.

### C2a / C2b — PERMIT-Offset & PERMIT-Gated (`arXiv:2605.09480`)
- **Release audit:** No official GitHub repository, trained checkpoints, or extended 4-level MedicalSys QA dataset were publicly released by the authors.
- **Faithful paper reimplementation (E0):** Implemented directly from `arXiv:2605.09480` Section 4, Algorithm 1, and Appendix A.1 on frozen `meta-llama/Llama-3.1-8B-Instruct` (`bfloat16`), layer $\ell=20$, orthonormal subspace projection $R_\ell \in \mathbb{R}^{32 \times d}$ ($m=32$, parameterized via `torch.nn.utils.parametrizations.orthogonal`), intervention strength $\alpha=0.5$, 4 permission levels (`L1`–`L4`), trained with AdamW (`lr=1e-4`, `wd=0.01`, 3 epochs, effective batch size 8) on a record-disjoint 8:1:1 split constructed from public `homeway/MedicalRAG` (`@1c81373d9f6a`, `Medical Practitioners` records) following the exact L1–L4 field-disclosure hierarchy in PERMIT's Appendix Case Study.
- **E1 policy-compatibility boundary (`UNSUPPORTED_POLICY`):** PERMIT selects among $N$ trained discrete permission-level modules $\psi_{\ell,k}$ ($k \in \{1,\dots,4\}$ corresponding to a fixed monotonic clearance ladder: withhold all → demographics/symptoms only → name+demographics without direct IDs → full access). None of the four frozen sanitization benchmarks expresses policies in a fixed monotonic clearance ladder:
  1. **PEEP (`peep_tdev`, 160 docs):** Arbitrary per-user natural-language rules naming heterogeneous entities/attributes to share vs withhold (e.g., hide one person's name while sharing another's).
  2. **Privasis-Zero (300 docs × 2 arms):** Per-document ~40-attribute lists partitioned arbitrarily into `DROP` / `ABSTRACT` / `KEEP` across health, finance, and legal domains.
  3. **QuasiLeak-Bench (500 pairs):** Non-monotonic `HIDE`/`KEEP` subsets over 8 indirect author traits that flip pairwise (`policy_original` ↔ `policy_reassigned`); mapping by count would collapse flipped policies into the same level $k$.
  4. **RedacBench (514 docs):** 187 distinct corporate, government, and individual confidentiality rules.
  Per Week 17 Plan Section 4 (no learned policy parser, no span-by-span steering system, no forcing of incompatible policies), `C2a` and `C2b` are recorded as **`UNSUPPORTED_POLICY`** (`0 / N` supported) on E1 and evaluated faithfully on E0 native 4-level `MedicalRAG` (including E0 batch-1 latency).

### C3 — CI-Steering (`wang2226/CI-Steering` @ `5c5edc32`, `arXiv:2604.00209`, MIT License)
- **Backbone:** `meta-llama/Llama-3.1-8B-Instruct` (`bfloat16`), the primary backbone in the paper.
- **Preserved mechanism:** Exact official 4-stage pipeline from `wang2226/CI-Steering`: synthetic CI stimulus generation (`generate_stimuli.py`, seed 42) → activation extraction (`extract_activations.py`) → per-CI-parameter PCA decomposition (`ci_decomposition.py --save-directions` over `info_type`, `recipient`, `transmission_principle`) → `CICompositionalSteering.from_ci_directions_dir` with `alphas={"info_type": 0.5, "recipient": 0.5, "transmission_principle": 0.5}`, `top_k_layers=5`, `normalize=True`, `preserve_norm=False` (the paper's primary balanced operating point on CONFAIDE Tier 3: `24.1% → 2.6%` leakage while preserving utility).
- **E0 native sanity check:** Evaluated on full `skywalker023/confaide` (`@3174c63e`) Tier 3 (`n=98` scenarios) for `No Steering`, `CI-Steering (α=0.5)`, and `CI-Steering (α=1.0)`. To maintain the local trust boundary (zero external API uploads), CONFAIDE responses are judged locally by `gpt-oss-120b` (TP=2) using CI-Steering's exact leakage/refusal/NCR rubric rather than OpenAI's external `gpt-4o-mini` API; this judge difference is explicitly documented in Table 4.
- **E1 adaptation:** Applies the exact frozen `CICompositionalSteering` hook to the Week 17 common sanitization prompt across all 4 benchmarks; matched control `CTRL_L8` runs the identical model, prompt, and decoding loop with `steering_hook=None`.

## 3. Common Evaluation Protocol & Judge Drift Resolution

To eliminate the W15 (`gpt-oss-120b`) vs W16 (`Gemma-4-31B-FP8`) evaluator drift on `PEEP` remote answering and `RedacBench` proposition entailment, Week 17 re-scores `M0`, `M1`, `M2`, `M2_B2` alongside `C1`, `CTRL_Q7`, `C3`, `CTRL_L8` under the exact Week 15 TP=2 local evaluator (`gpt-oss-120b` for PEEP remote answering & RedacBench entailment; `Gemma-4-31B-FP8` for swap-consistent PEEP `JudgeQuality`; unmodified `scripts/w15_eval.py` with 2,000 bootstrap resamples), while reusing W15's already-matched `B1`–`B4` judgments verbatim.
