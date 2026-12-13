#!/usr/bin/env bash
# Week 17 Final Phase: Fixed Fast PERMIT E0 -> TP=2 Unified Judging -> Unified Scoring
set -euo pipefail

export WS=/workspace/priv_aware_llm
export CODE=$WS/code
export PY=$WS/envs/vllm/bin/python
export PYTHONPATH="$WS/pydeps:$CODE/scripts:${PYTHONPATH:-}"
export HF_HOME=$WS/cache/hf
export TORCH_HOME=$WS/cache/torch
export TMPDIR=$WS/tmp
export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false
export LC_ALL=C

LOGDIR=$WS/logs/w17
mkdir -p "$LOGDIR" "$WS/runs/w17" "$WS/runs/w17_unified" "$CODE/reports/week17_data"
cd "$CODE"

ts() { date "+%Y-%m-%d %H:%M:%S"; }

echo "[$(ts)] === STEP 3 (FIXED FAST QR): PERMIT E0 (C2a Offset & C2b Gated, GPU0) ==="
CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w17_permit.py --train-records 400 --test-records 50 --epochs 3 --force \
  2>&1 | tee "$LOGDIR/step3_permit_e0_v2.log"

echo "[$(ts)] === STEP 5: UNIFIED COMMON-EVALUATOR JUDGING (2x L40 TP=2) ==="
$PY -u scripts/w17_judge_and_score.py stage 2>&1 | tee "$LOGDIR/step5a_stage.log"

echo "[$(ts)] [TP=2] gpt-oss-120b: PEEP remote + RedacBench entailment + E0 judging ..."
$PY -u scripts/w17_judge_and_score.py oss_judge \
  --systems C1,CTRL_Q7,C3,CTRL_L8,M0,M1,M2,M2_B2 \
  2>&1 | tee "$LOGDIR/step5b_oss_judge.log"

echo "[$(ts)] [TP=2] Gemma-4-31B-FP8: PEEP peep_tdev swap-consistent JudgeQuality ..."
$PY -u scripts/w17_judge_and_score.py peep_judge \
  --systems C1,CTRL_Q7,C3,CTRL_L8,M0,M1,M2,M2_B2 \
  2>&1 | tee "$LOGDIR/step5c_peep_judge.log"

echo "[$(ts)] === STEP 6: UNIFIED SCORING (unmodified w15_eval.py, 2000-bootstrap 95% CIs) ==="
$PY -u scripts/w17_judge_and_score.py score --n-boot 2000 2>&1 | tee "$LOGDIR/step6_score.log"

mkdir -p "$WS/reports/week17_data"
cp -r "$CODE/reports/week17_data/"* "$WS/reports/week17_data/"

echo "[$(ts)] === W17_FINAL_PHASE_COMPLETE ==="
