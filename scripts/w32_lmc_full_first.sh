#!/usr/bin/env bash
# Week 32 — LMC-Full FIRST 2-GPU Runner (Focus both GPUs on LMC-Full across all 4 benchmarks!)
#   GPU 0: QuasiLeak LMC-Full (400 steps train + ql_val 200 + ql_test 500 + bypass/shuffle + TF audit)
#   GPU 1: PEEP LMC-Full (waits if train PID still active -> decode val+tdev+bypass+shuffle)
#          -> Privasis-Zero f0 LMC-Full (train + decode)
#          -> RedacBench f0 LMC-Full (train + decode)
#          -> (bonus: decode PEEP LMC-Mask if its checkpoint finished, takes ~4 min while GPU 0 finishes QL!)
#   Then 2-GPU OSS TP=2 + 2-GPU Sharded Gemma-4-31B-FP8 Judging + Unified 4-Benchmark Report!
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_master.log"
GPU0_LOG="$LOGDIR/lmc_gpu0_full.log"
GPU1_LOG="$LOGDIR/lmc_gpu1_full.log"
TERM_FLAG="$LOGDIR/W32_LMC_TERMINATED"

WAIT_PID_GPU0="${1:-0}"
WAIT_PID_GPU1="${2:-0}"

cd "$REPO"

log() {
  echo "[LMC-FULL-FIRST $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

wait_pid_if_alive() {
  local pid="$1"
  local label="$2"
  if [[ "$pid" -gt 0 ]] && kill -0 "$pid" 2>/dev/null; then
    log "Waiting for existing $label process PID=$pid to finish cleanly..."
    while kill -0 "$pid" 2>/dev/null; do
      sleep 5
    done
    log "Existing $label process PID=$pid finished."
  fi
}

log "===================================================================="
log "LMC-FULL-FIRST 2-GPU RUNNER START"
log "  GPU 0 -> QuasiLeak LMC-Full"
log "  GPU 1 -> PEEP LMC-Full -> Privasis f0 LMC-Full -> RedacBench f0 LMC-Full"
log "===================================================================="

# Lane GPU 0: QuasiLeak LMC-Full
(
  wait_pid_if_alive "$WAIT_PID_GPU0" "GPU0-PEEP-LMC-Mask"
  echo "[GPU0 $(date -u +%FT%TZ)] Starting QuasiLeak LMC-Full train + decode..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench quasileak --arm LMC-Full --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench quasileak --arm LMC-Full --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8
  echo "[GPU0 $(date -u +%FT%TZ)] QuasiLeak LMC-Full DONE!"
) >> "$GPU0_LOG" 2>&1 &
P0=$!

# Lane GPU 1: PEEP LMC-Full -> Privasis f0 LMC-Full -> RedacBench f0 LMC-Full -> Bonus PEEP LMC-Mask decode
(
  wait_pid_if_alive "$WAIT_PID_GPU1" "GPU1-PEEP-LMC-Full-Train"
  echo "[GPU1 $(date -u +%FT%TZ)] Ensuring PEEP LMC-Full train & decoding PEEP (val+tdev+bypass+shuffle)..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm LMC-Full --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Full --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms LMC-Full,LMC-Mask >> "$MASTER_LOG" 2>&1 || true

  echo "[GPU1 $(date -u +%FT%TZ)] Starting Privasis-Zero f0 LMC-Full train + decode..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Full --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Full --fold 0 --diags main --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms LMC-Full,LMC-Mask >> "$MASTER_LOG" 2>&1 || true

  echo "[GPU1 $(date -u +%FT%TZ)] Starting RedacBench f0 LMC-Full train + decode..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Full --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Full --fold 0 --diags main --device cuda:0 --batch-size 8

  # If PEEP LMC-Mask checkpoint already finished saving, decode it for free (~4 min while GPU0 still runs QL!)
  if [[ -f "$REPO/runs/w32_lmc/llama8b/peep/LMC-Mask/full/42/lmc_head.pt" ]]; then
    echo "[GPU1 $(date -u +%FT%TZ)] Bonus: decoding already-trained PEEP LMC-Mask for head-to-head PEEP ablation..."
    CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Mask --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8
  fi
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms LMC-Full,LMC-Mask >> "$MASTER_LOG" 2>&1 || true
  echo "[GPU1 $(date -u +%FT%TZ)] GPU1 lane ALL DONE!"
) >> "$GPU1_LOG" 2>&1 &
P1=$!

RC0=0; RC1=0
wait "$P0" || RC0=$?
wait "$P1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  log "ERROR in LMC-Full parallel lanes: RC0=$RC0 RC1=$RC1"
  exit 1
fi

log "=== ALL 4 BENCHMARKS FOR LMC-Full TRAINED & DECODED! Snapshot deterministic report ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms LMC-Full,LMC-Mask >> "$MASTER_LOG" 2>&1 || true

log "=== START WAVE JUDGE-A: gpt-oss-120b TP=2 (peep_val + peep_tdev + redacbench_f0) ==="
CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --mode judge_oss --arms LMC-Full,LMC-Mask >> "$MASTER_LOG" 2>&1

log "=== START WAVE JUDGE-B: Gemma-4-31B-FP8 2-GPU Sharded (peep_val + peep_tdev) ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms LMC-Full,LMC-Mask --shard-idx 0 --num-shards 2 >> "$GPU0_LOG" 2>&1 &
GP0=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms LMC-Full,LMC-Mask --shard-idx 1 --num-shards 2 >> "$GPU1_LOG" 2>&1 &
GP1=$!
GRC0=0; GRC1=0
wait "$GP0" || GRC0=$?
wait "$GP1" || GRC1=$?
if [[ "$GRC0" -ne 0 || "$GRC1" -ne 0 ]]; then
  log "ERROR in Gemma judge: GRC0=$GRC0 GRC1=$GRC1"
  exit 1
fi

log "=== FINAL 4-BENCHMARK REPORT (LMC-Full) ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms LMC-Full,LMC-Mask >> "$MASTER_LOG" 2>&1

date -u +%Y-%m-%dT%H:%M:%SZ > "$TERM_FLAG"
log "=== LMC-FULL-FIRST RUNNER COMPLETE ($TERM_FLAG) ==="
