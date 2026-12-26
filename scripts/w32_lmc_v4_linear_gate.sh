#!/usr/bin/env bash
# Week 32 — Fast 50-min Pure-Linear Gate: LMC-Linear-Sym (w=(2,2,1)) vs LMC-Linear-Bal (w=(2.5,1.8,1.0))
#   Tests the simplest 1-line linear mask h_tilde = (1-a_H)h + a_H e_hide + a_K delta_keep
#   WITH empirical log-prior init & separate LoRA/Head grad clip (0 tau, 0 ReLU, 0 oracle pass).
#   Order: RB f0 (11m) -> PEEP (main+bypass+shuffle, 18m) -> PZ f0 (22m) -> OSS + Gemma (8m)
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_v4_linear_master.log"
GPU0_LOG="$LOGDIR/lmc_v4_gpu0.log"
GPU1_LOG="$LOGDIR/lmc_v4_gpu1.log"
ARMS="LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Bayes,LMC-Linear-Sym,LMC-Linear-Bal,R1-CB,R1-HardMask"

cd "$REPO"

log() {
  echo "[LMC-V4 $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

log "======================================================================"
log "WAVE V4 LINEAR GATE: LMC-Linear-Sym (GPU 0) vs LMC-Linear-Bal (GPU 1)"
log "======================================================================"

(
  echo "[GPU0 $(date -u +%FT%TZ)] Starting LMC-Linear-Sym: RB f0 -> PEEP -> PZ f0..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Linear-Sym --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Linear-Sym --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm LMC-Linear-Sym --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Linear-Sym --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Linear-Sym --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Linear-Sym --fold 0 --diags main --device cuda:0 --batch-size 8
  echo "[GPU0 $(date -u +%FT%TZ)] GPU0 LMC-Linear-Sym RB/PEEP/PZ DONE!"
) >> "$GPU0_LOG" 2>&1 &
P0=$!

(
  echo "[GPU1 $(date -u +%FT%TZ)] Starting LMC-Linear-Bal: RB f0 -> PEEP -> PZ f0..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Linear-Bal --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Linear-Bal --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm LMC-Linear-Bal --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Linear-Bal --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Linear-Bal --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Linear-Bal --fold 0 --diags main --device cuda:0 --batch-size 8
  echo "[GPU1 $(date -u +%FT%TZ)] GPU1 LMC-Linear-Bal RB/PEEP/PZ DONE!"
) >> "$GPU1_LOG" 2>&1 &
P1=$!

RC0=0; RC1=0
wait "$P0" || RC0=$?
wait "$P1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  log "ERROR in V4 Linear Gate: RC0=$RC0 RC1=$RC1"
  exit 1
fi

log "=== START JUDGE-A: gpt-oss-120b TP=2 (Linear-Sym + Linear-Bal RB f0 & PEEP) ==="
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --mode judge_oss --arms "$ARMS" >> "$MASTER_LOG" 2>&1

log "=== START JUDGE-B: Gemma-4-31B-FP8 2-GPU Live-Cache ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ARMS" --shard-idx 0 --num-shards 2 >> "$LOGDIR/lmc_v4_gemma_s0.log" 2>&1 &
GP0=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ARMS" --shard-idx 1 --num-shards 2 >> "$LOGDIR/lmc_v4_gemma_s1.log" 2>&1 &
GP1=$!
wait "$GP0"
wait "$GP1"

log "=== V4 LINEAR GATE REPORT ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ARMS" >> "$MASTER_LOG" 2>&1
date -u +%FT%TZ > "$LOGDIR/W32_LMC_V4_LINEAR_DONE"
log "=== V4 LINEAR GATE DONE ($LOGDIR/W32_LMC_V4_LINEAR_DONE) ==="
