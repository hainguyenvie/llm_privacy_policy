#!/usr/bin/env bash
# Week 32 — Wave 4: Lock Champion LMC-Margin on QuasiLeak (+ bypass/shuffle causal controls)
#   AND Related Work R1-CB (Circuit Breakers, Zou et al. 2024) + R1-HardMask (Explicit Token Redactor)
#   across ALL 4 benchmarks on Llama-3.1-8B-Instruct, followed by OSS TP=2 + Gemma 2-GPU + Bootstrap!
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_wave4_master.log"
GPU0_LOG="$LOGDIR/lmc_wave4_gpu0.log"
GPU1_LOG="$LOGDIR/lmc_wave4_gpu1.log"
CHAMPION="LMC-Margin"
ALL_ARMS="LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Bayes,R1-CB,R1-HardMask"

cd "$REPO"

log() {
  echo "[LMC-W4 $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

log "======================================================================"
log "WAVE 4: Champion $CHAMPION (QL + R1-HardMask) || R1-CB (4 Benchmarks)"
log "======================================================================"

# Lane GPU 0: Champion LMC-Margin QuasiLeak (train + decode main,bypass_mask,shuffle_mask) -> R1-HardMask (all 4 bench!)
(
  echo "[GPU0 $(date -u +%FT%TZ)] Starting $CHAMPION on QuasiLeak..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench quasileak --arm "$CHAMPION" --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench quasileak --arm "$CHAMPION" --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1 || true

  echo "[GPU0 $(date -u +%FT%TZ)] Running R1-HardMask (Explicit L16 Token-Classifier Redactor from $CHAMPION) on all 4 benchmarks..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode decode_hardmask --bench peep --fold full --source-arm "$CHAMPION" --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode decode_hardmask --bench redacbench --fold 0 --source-arm "$CHAMPION" --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode decode_hardmask --bench privasis --fold 0 --source-arm "$CHAMPION" --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode decode_hardmask --bench quasileak --fold full --source-arm "$CHAMPION" --device cuda:0
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1 || true
  echo "[GPU0 $(date -u +%FT%TZ)] GPU0 WAVE 4 DONE!"
) >> "$GPU0_LOG" 2>&1 &
P0=$!

# Lane GPU 1: Related Work R1-CB (Circuit Breakers / Representation Rerouting, Zou et al. 2024) on all 4 benchmarks
(
  echo "[GPU1 $(date -u +%FT%TZ)] Starting R1-CB (Circuit Breakers) across all 4 benchmarks..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode train_cb --bench peep --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench peep --fold full --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode train_cb --bench redacbench --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench redacbench --fold 0 --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode train_cb --bench privasis --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench privasis --fold 0 --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode train_cb --bench quasileak --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench quasileak --fold full --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1 || true
  echo "[GPU1 $(date -u +%FT%TZ)] GPU1 WAVE 4 DONE!"
) >> "$GPU1_LOG" 2>&1 &
P1=$!

RC0=0; RC1=0
wait "$P0" || RC0=$?
wait "$P1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  log "ERROR in Wave 4 lanes: RC0=$RC0 RC1=$RC1"
  exit 1
fi

log "=== START JUDGE-A: gpt-oss-120b TP=2 (R1-CB + R1-HardMask PEEP & RB f0) ==="
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --mode judge_oss --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1

log "=== START JUDGE-B: Gemma-4-31B-FP8 2-GPU Live-Cache (R1-CB + R1-HardMask PEEP) ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ALL_ARMS" --shard-idx 0 --num-shards 2 >> "$LOGDIR/lmc_w4_gemma_s0.log" 2>&1 &
GP0=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ALL_ARMS" --shard-idx 1 --num-shards 2 >> "$LOGDIR/lmc_w4_gemma_s1.log" 2>&1 &
GP1=$!
wait "$GP0"
wait "$GP1"

log "=== WAVE 4 SCORE + 2000-BOOTSTRAP REPORT ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1
$PY scripts/w32_lmc_r1.py --mode bootstrap_report --champion "$CHAMPION" --baselines "A1,A1-J,CNI-Idem,B3,B2,LMC-Full,LMC-Mask,LMC-Mask-v2,R1-CB,R1-HardMask" >> "$MASTER_LOG" 2>&1 || true
date -u +%FT%TZ > "$LOGDIR/W32_LMC_WAVE4_DONE"
log "=== WAVE 4 ALL DONE ($LOGDIR/W32_LMC_WAVE4_DONE) ==="
