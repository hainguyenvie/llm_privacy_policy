#!/usr/bin/env bash
set -euo pipefail

cd /workspace/priv_aware_llm/w25_repo
mkdir -p runs/w33/logs runs/w33/manifests
PY_MAIN=/workspace/priv_venv/bin/python
PY_Q4=/workspace/qwen4_venv/bin/python3

echo "=== [W33-1] Running 3-backbone real-GPU smoke (llama8b || qwen35_9b, then qwen4_35b) ==="
if [ ! -f runs/w33/manifests/smoke_llama8b.json ]; then
  CUDA_VISIBLE_DEVICES=0 $PY_MAIN -u scripts/w33_runner.py --mode smoke --model llama8b --device cuda:0 \
    > runs/w33/logs/smoke_llama8b.log 2>&1 &
  PID0=$!
else
  PID0=""
fi
if [ ! -f runs/w33/manifests/smoke_qwen35_9b.json ]; then
  CUDA_VISIBLE_DEVICES=1 $PY_MAIN -u scripts/w33_runner.py --mode smoke --model qwen35_9b --device cuda:0 \
    > runs/w33/logs/smoke_qwen35_9b.log 2>&1 &
  PID1=$!
else
  PID1=""
fi
[ -n "$PID0" ] && wait $PID0
echo "  [OK] llama8b smoke passed!"
[ -n "$PID1" ] && wait $PID1
echo "  [OK] qwen35_9b smoke passed!"

if [ ! -f runs/w33/manifests/smoke_qwen4_35b.json ]; then
  echo "=== [W33-1] Running Qwen4-35B-A3B-FP8 (2x L40S, L20 8192-d 4-stream HC) real-GPU smoke ==="
  $PY_Q4 -u scripts/w33_runner.py --mode smoke --model qwen4_35b --device cuda:0 \
    > runs/w33/logs/smoke_qwen4_35b.log 2>&1
fi
echo "  [OK] qwen4_35b smoke passed!"

echo "=== [W33-1] Running Table 4 source transformation audit on reused llama8b & qwen35_9b O checkpoints ==="
CUDA_VISIBLE_DEVICES=0 bash -c "
  $PY_MAIN -u scripts/w33_runner.py --mode decode_arm --model llama8b --bench quasileak --arm O --fold full --diags main --device cuda:0
  $PY_MAIN -u scripts/w33_runner.py --mode decode_arm --model llama8b --bench peep --arm O --fold full --diags main --device cuda:0
" > runs/w33/logs/tf_audit_llama8b_O.log 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 bash -c "
  $PY_MAIN -u scripts/w33_runner.py --mode decode_arm --model qwen35_9b --bench quasileak --arm O --fold full --diags main --device cuda:0
  $PY_MAIN -u scripts/w33_runner.py --mode decode_arm --model qwen35_9b --bench peep --arm O --fold full --diags main --device cuda:0
" > runs/w33/logs/tf_audit_qwen35_O.log 2>&1 &
P1=$!
wait $P0
wait $P1

date -u > runs/w33/logs/W33_STAGE1_SMOKE_DONE
echo "=== W33_STAGE1_SMOKE_DONE ==="
echo "=== Auto-chaining into W33 Master Pipeline (Stage 2 -> Stage 5) ==="
bash scripts/w33_master_pipeline.sh > runs/w33/logs/master_pipeline.log 2>&1
