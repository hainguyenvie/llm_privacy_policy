#!/usr/bin/env bash
# Week 17 Fast Resumed Pipeline (2x L40 balanced split, E3 latency skipped per user request)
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

echo "[$(ts)] === FAST 2-GPU SPLIT: GPU0 (CTRL_L8 privasis_smoothed+quasileak_orig -> PERMIT E0) | GPU1 (CTRL_L8 quasileak_reas+redacbench) ==="

(
  export CUDA_VISIBLE_DEVICES=0
  echo "[$(ts)] [GPU0] CTRL_L8 privasis_smoothed,quasileak_orig ..."
  $PY -u scripts/w17_ci_steering.py e1 --systems CTRL_L8 --slices privasis_smoothed,quasileak_orig --alpha 0.5 --top-k 5 --batch-size 8
  echo "[$(ts)] [GPU0] PERMIT E0 (C2a Offset & C2b Gated on MedicalRAG) ..."
  $PY -u scripts/w17_permit.py --train-records 400 --test-records 50 --epochs 3
  echo "[$(ts)] [GPU0] DONE!"
) > "$LOGDIR/fast_gpu0.log" 2>&1 &
PID_G0=$!

(
  export CUDA_VISIBLE_DEVICES=1
  echo "[$(ts)] [GPU1] CTRL_L8 quasileak_reas,redacbench ..."
  $PY -u scripts/w17_ci_steering.py e1 --systems CTRL_L8 --slices quasileak_reas,redacbench --alpha 0.5 --top-k 5 --batch-size 8
  echo "[$(ts)] [GPU1] DONE!"
) > "$LOGDIR/fast_gpu1.log" 2>&1 &
PID_G1=$!

echo "[$(ts)] Waiting for GPU0 (PID=$PID_G0) and GPU1 (PID=$PID_G1) ..."
FAIL=0
wait $PID_G0 || { echo "[$(ts)] ERROR: GPU0 failed!"; FAIL=1; }
wait $PID_G1 || { echo "[$(ts)] ERROR: GPU1 failed!"; FAIL=1; }
if [ "$FAIL" -ne 0 ]; then
  echo "[$(ts)] ABORTING due to GPU0/GPU1 failure."
  exit 1
fi
echo "[$(ts)] === ALL E0 & E1 COMPLETE (E3 LATENCY SKIPPED) ==="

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

echo "[$(ts)] === W17_FAST_PIPELINE_COMPLETE ==="
