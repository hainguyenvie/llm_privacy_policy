#!/usr/bin/env bash
set -euo pipefail

cd /workspace/priv_aware_llm/w25_repo
mkdir -p runs/w33/logs
PY_MAIN=/workspace/priv_venv/bin/python
PY_Q4=/workspace/qwen4_venv/bin/python3

run_judge_and_report() {
  local TAG=$1
  echo "=== [JUDGE + REPORT: $TAG] $(date -u) ==="
  $PY_MAIN -u scripts/w33_judge_and_report.py --mode judge_oss --models llama8b,qwen35_9b,qwen4_35b \
    >> runs/w33/logs/judge_oss_${TAG}.log 2>&1
  CUDA_VISIBLE_DEVICES=0 $PY_MAIN -u scripts/w33_judge_and_report.py --mode judge_gemma --models llama8b,qwen35_9b,qwen4_35b --shard-idx 0 --num-shards 2 \
    >> runs/w33/logs/judge_gemma0_${TAG}.log 2>&1 &
  local G0=$!
  CUDA_VISIBLE_DEVICES=1 $PY_MAIN -u scripts/w33_judge_and_report.py --mode judge_gemma --models llama8b,qwen35_9b,qwen4_35b --shard-idx 1 --num-shards 2 \
    >> runs/w33/logs/judge_gemma1_${TAG}.log 2>&1 &
  local G1=$!
  wait $G0
  wait $G1
  $PY_MAIN -u scripts/w33_runner.py --mode audit_reuse >> runs/w33/logs/report_${TAG}.log 2>&1
  $PY_MAIN -u scripts/w33_judge_and_report.py --mode report >> runs/w33/logs/report_${TAG}.log 2>&1
  echo "=== [DONE JUDGE + REPORT: $TAG] $(date -u) ==="
}

echo "=================================================================="
echo "STAGE W33-2: Champion O + Matched Controls A1/P0 (All 3 Backbones)"
echo "=================================================================="

# 1. Qwen3.5-9B missing OOF folds (2 GPUs in parallel: GPU 0 = f0/f1/f2, GPU 1 = f3/f4)
CUDA_VISIBLE_DEVICES=0 bash -c "
  set -euo pipefail
  for f in 1 2; do
    $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model qwen35_9b --bench privasis --arm O --fold \$f --device cuda:0
  done
  for f in 1 2; do
    $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model qwen35_9b --bench redacbench --arm O --fold \$f --device cuda:0
  done
  for f in 1 2; do
    $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model qwen35_9b --bench redacbench --arm A1 --fold \$f --device cuda:0
  done
  for f in 0 1 2; do
    $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model qwen35_9b --bench redacbench --arm P0 --fold \$f --device cuda:0
  done
" > runs/w33/logs/s2_qwen35_gpu0.log 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 bash -c "
  set -euo pipefail
  for f in 3 4; do
    $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model qwen35_9b --bench privasis --arm O --fold \$f --device cuda:0
  done
  for f in 3 4; do
    $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model qwen35_9b --bench redacbench --arm O --fold \$f --device cuda:0
  done
  for f in 3 4; do
    $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model qwen35_9b --bench redacbench --arm A1 --fold \$f --device cuda:0
  done
  for f in 3 4; do
    $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model qwen35_9b --bench redacbench --arm P0 --fold \$f --device cuda:0
  done
" > runs/w33/logs/s2_qwen35_gpu1.log 2>&1 &
PID1=$!

wait $PID0
echo "  [OK] s2_qwen35_gpu0 finished"
wait $PID1
echo "  [OK] s2_qwen35_gpu1 finished"

# 2. Qwen4-35B-A3B-FP8 full 4-benchmark matrix for O, A1, P0 (2 GPUs balanced)
echo "=== [W33-2] Starting Qwen4-35B-A3B-FP8 O / A1 / P0 (12 folds each, QL A1/P0 reused from W28) ==="
for arm in O A1 P0; do
  $PY_Q4 -u scripts/w33_runner.py --mode train_and_decode --model qwen4_35b --bench quasileak --arm $arm --fold full --device cuda:0 \
    >> runs/w33/logs/s2_qwen4_${arm}.log 2>&1
  $PY_Q4 -u scripts/w33_runner.py --mode train_and_decode --model qwen4_35b --bench peep --arm $arm --fold full --device cuda:0 \
    >> runs/w33/logs/s2_qwen4_${arm}.log 2>&1
  for f in 0 1 2 3 4; do
    $PY_Q4 -u scripts/w33_runner.py --mode train_and_decode --model qwen4_35b --bench privasis --arm $arm --fold $f --device cuda:0 \
      >> runs/w33/logs/s2_qwen4_${arm}.log 2>&1
  done
  for f in 0 1 2 3 4; do
    $PY_Q4 -u scripts/w33_runner.py --mode train_and_decode --model qwen4_35b --bench redacbench --arm $arm --fold $f --device cuda:0 \
      >> runs/w33/logs/s2_qwen4_${arm}.log 2>&1
  done
  echo "  [OK] qwen4_35b $arm complete!"
done

run_judge_and_report "stage2"
date -u > runs/w33/logs/W33_STAGE2_DONE
echo "=== W33_STAGE2_DONE ==="

