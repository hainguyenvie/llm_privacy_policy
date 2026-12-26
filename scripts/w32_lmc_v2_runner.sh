#!/usr/bin/env bash
# Week 32 — Compact LMC-Mask vs LMC-Mask-v2 Full 4-Benchmark 2-GPU Runner
#   GPU 0: LMC-Mask    (PEEP ALREADY DONE @ 51.88% ATC! -> Privasis f0 -> RedacBench f0 -> QuasiLeak)
#   GPU 1: LMC-Mask-v2 (PEEP -> Privasis f0 -> RedacBench f0 -> QuasiLeak)
#   Then 2-GPU OSS TP=2 + 2-GPU Live-Cache Gemma-4-31B-FP8 -> Complete 4-Benchmark Leaderboard!
# Notice: NO oracle pass -> ~2x faster training! Both arms finish ALL 4 benchmarks in ~1.8h!
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_v2_master.log"
GPU0_LOG="$LOGDIR/lmc_v2_gpu0.log"
GPU1_LOG="$LOGDIR/lmc_v2_gpu1.log"
ARMS="LMC-Full,LMC-Mask,LMC-Mask-v2"

cd "$REPO"

log() {
  echo "[LMC-V2 $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

log "===================================================================="
log "COMPACT LMC-MASK (GPU 0) vs LMC-MASK-V2 (GPU 1) — ALL 4 BENCHMARKS"
log "===================================================================="

# Lane GPU 0: LMC-Mask (PEEP already done @ 51.88% ATC -> PZ f0 -> RB f0 -> QL)
(
  echo "[GPU0 $(date -u +%FT%TZ)] Starting LMC-Mask on Privasis f0 -> RedacBench f0 -> QuasiLeak..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Mask --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Mask --fold 0 --diags main --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ARMS" >> "$MASTER_LOG" 2>&1 || true

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Mask --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Mask --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench quasileak --arm LMC-Mask --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench quasileak --arm LMC-Mask --fold full --diags main --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ARMS" >> "$MASTER_LOG" 2>&1 || true
  echo "[GPU0 $(date -u +%FT%TZ)] GPU0 LMC-Mask ALL DONE!"
) >> "$GPU0_LOG" 2>&1 &
P0=$!

# Lane GPU 1: LMC-Mask-v2 (PEEP -> PZ f0 -> RB f0 -> QL)
(
  echo "[GPU1 $(date -u +%FT%TZ)] Starting LMC-Mask-v2 on PEEP -> Privasis f0 -> RedacBench f0 -> QuasiLeak..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm LMC-Mask-v2 --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Mask-v2 --fold full --diags main,bypass_mask --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ARMS" >> "$MASTER_LOG" 2>&1 || true

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Mask-v2 --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Mask-v2 --fold 0 --diags main --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ARMS" >> "$MASTER_LOG" 2>&1 || true

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Mask-v2 --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Mask-v2 --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench quasileak --arm LMC-Mask-v2 --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench quasileak --arm LMC-Mask-v2 --fold full --diags main --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ARMS" >> "$MASTER_LOG" 2>&1 || true
  echo "[GPU1 $(date -u +%FT%TZ)] GPU1 LMC-Mask-v2 ALL DONE!"
) >> "$GPU1_LOG" 2>&1 &
P1=$!

RC0=0; RC1=0
wait "$P0" || RC0=$?
wait "$P1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  log "ERROR in LMC-Mask vs LMC-Mask-v2 lanes: RC0=$RC0 RC1=$RC1"
  exit 1
fi

log "=== START JUDGE-A: gpt-oss-120b TP=2 (PEEP LMC-Mask-v2 + RB f0 LMC-Mask & LMC-Mask-v2) ==="
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --mode judge_oss --arms "$ARMS" >> "$MASTER_LOG" 2>&1

log "=== START JUDGE-B: Gemma-4-31B-FP8 2-GPU Live-Cache ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ARMS" --shard-idx 0 --num-shards 2 >> "$LOGDIR/lmc_v2_gemma_s0.log" 2>&1 &
GP0=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ARMS" --shard-idx 1 --num-shards 2 >> "$LOGDIR/lmc_v2_gemma_s1.log" 2>&1 &
GP1=$!
wait "$GP0"
wait "$GP1"

log "=== FINAL 4-BENCHMARK COMPARISON REPORT (LMC-Full vs LMC-Mask vs LMC-Mask-v2) ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ARMS" >> "$MASTER_LOG" 2>&1
date -u +%FT%TZ > "$LOGDIR/W32_LMC_V2_DONE"
log "=== ALL DONE ($LOGDIR/W32_LMC_V2_DONE) ==="
