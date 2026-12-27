#!/usr/bin/env bash
# Week 32 — Wave 8: Cross-Backbone Verification on Qwen3.5-9B (32L Hybrid Gated DeltaNet + Full Attention, L16)
#   GPU 0: Locked Champion on Qwen3.5-9B QuasiLeak (train + decode val/test main)
#   GPU 1: Locked Champion on Qwen3.5-9B PEEP (train + decode val/tdev main,bypass_mask,shuffle_mask)
#          + Privasis f0 + RedacBench f0
#   Then OSS TP=2 + Gemma 2-GPU judging + Qwen3.5-9B report & 2,000-bootstrap CIs!
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_wave8_qwen35_master.log"
GPU0_LOG="$LOGDIR/lmc_wave8_gpu0.log"
GPU1_LOG="$LOGDIR/lmc_wave8_gpu1.log"
CHAMPION="${CHAMPION:-LMC-Signed-noDeltaK}"

cd "$REPO"

log() {
  echo "[LMC-W8-QWEN $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

log "======================================================================"
log "WAVE 8 CROSS-BACKBONE (Qwen3.5-9B): $CHAMPION across QL + PEEP + PZ f0 + RB f0"
log "======================================================================"

(
  echo "[GPU0 $(date -u +%FT%TZ)] Starting Qwen3.5-9B $CHAMPION QuasiLeak..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode train --bench quasileak --arm "$CHAMPION" --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode decode --bench quasileak --arm "$CHAMPION" --fold full --diags main --device cuda:0 --batch-size 8
  echo "[GPU0 $(date -u +%FT%TZ)] GPU0 WAVE 8 QWEN QL DONE!"
) >> "$GPU0_LOG" 2>&1 &
P0=$!

(
  echo "[GPU1 $(date -u +%FT%TZ)] Starting Qwen3.5-9B $CHAMPION PEEP + RB f0 + PZ f0..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode train --bench peep --arm "$CHAMPION" --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode decode --bench peep --arm "$CHAMPION" --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode train --bench redacbench --arm "$CHAMPION" --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode decode --bench redacbench --arm "$CHAMPION" --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode train --bench privasis --arm "$CHAMPION" --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode decode --bench privasis --arm "$CHAMPION" --fold 0 --diags main --device cuda:0 --batch-size 8
  echo "[GPU1 $(date -u +%FT%TZ)] GPU1 WAVE 8 QWEN PEEP+RB+PZ DONE!"
) >> "$GPU1_LOG" 2>&1 &
P1=$!

RC0=0; RC1=0
wait "$P0" || RC0=$?
wait "$P1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  log "ERROR in Wave 8 Qwen lanes: RC0=$RC0 RC1=$RC1"
  exit 1
fi

log "=== START JUDGE-A: gpt-oss-120b TP=2 (Qwen3.5-9B PEEP & RB f0) ==="
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode judge_oss --arms "$CHAMPION" >> "$MASTER_LOG" 2>&1

log "=== START JUDGE-B: Gemma-4-31B-FP8 2-GPU Live-Cache (Qwen3.5-9B PEEP) ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode judge_gemma --arms "$CHAMPION" --shard-idx 0 --num-shards 2 >> "$LOGDIR/lmc_w8_gemma_s0.log" 2>&1 &
GP0=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode judge_gemma --arms "$CHAMPION" --shard-idx 1 --num-shards 2 >> "$LOGDIR/lmc_w8_gemma_s1.log" 2>&1 &
GP1=$!
wait "$GP0"
wait "$GP1"

log "=== WAVE 8 QWEN3.5-9B SCORE + 2000-BOOTSTRAP REPORT ==="
$PY scripts/w32_lmc_pilot.py --model qwen35_9b --mode score_and_report --arms "$CHAMPION" >> "$MASTER_LOG" 2>&1
$PY scripts/w32_lmc_r1.py --model qwen35_9b --mode bootstrap_report --champion "$CHAMPION" --baselines "A1,A1-J,B2" >> "$MASTER_LOG" 2>&1 || true
date -u +%FT%TZ > "$LOGDIR/W32_LMC_WAVE8_QWEN_DONE"
log "=== WAVE 8 QWEN3.5-9B ALL DONE ($LOGDIR/W32_LMC_WAVE8_QWEN_DONE) ==="
