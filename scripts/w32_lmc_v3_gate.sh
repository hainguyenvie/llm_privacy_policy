#!/usr/bin/env bash
# Week 32 — Fast 55-min 2-GPU Gate: LMC-Margin (w=(2,2,1)) vs LMC-Bayes (w=(1,1,1))
#   Both use parameter-free Margin Masking m_i = a_H * ReLU(a_H - a_K), empirical log-prior init,
#   and separate LoRA/Head grad clipping (0 threshold hyperparams, 1-pass training).
#   Order: RedacBench f0 (11m!) -> PEEP (13m!) -> Privasis f0 (23m!) -> OSS TP=2 + Gemma 2-GPU (~8m)
#   Total: ~55 minutes to lock our single final champion before QL + Ablations + Related Work + 5-fold!
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_v3_master.log"
GPU0_LOG="$LOGDIR/lmc_v3_gpu0.log"
GPU1_LOG="$LOGDIR/lmc_v3_gpu1.log"
ARMS="LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Bayes"

cd "$REPO"

log() {
  echo "[LMC-V3 $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

log "======================================================================"
log "WAVE V3 GATE: LMC-Margin (GPU 0) vs LMC-Bayes (GPU 1) on RB/PEEP/PZ"
log "======================================================================"

# GPU 0: LMC-Margin (symmetric w=(2,2,1), margin mask, prior init, separate grad clip)
(
  echo "[GPU0 $(date -u +%FT%TZ)] Starting LMC-Margin: RB f0 -> PEEP -> PZ f0..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Margin --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Margin --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm LMC-Margin --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Margin --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Margin --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Margin --fold 0 --diags main --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ARMS" >> "$MASTER_LOG" 2>&1 || true
  echo "[GPU0 $(date -u +%FT%TZ)] GPU0 LMC-Margin RB/PEEP/PZ DONE!"
) >> "$GPU0_LOG" 2>&1 &
P0=$!

# GPU 1: LMC-Bayes (unweighted w=(1,1,1), margin mask, prior init, separate grad clip — ZERO weight/tau hyperparams!)
(
  echo "[GPU1 $(date -u +%FT%TZ)] Starting LMC-Bayes: RB f0 -> PEEP -> PZ f0..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Bayes --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Bayes --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm LMC-Bayes --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Bayes --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Bayes --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Bayes --fold 0 --diags main --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ARMS" >> "$MASTER_LOG" 2>&1 || true
  echo "[GPU1 $(date -u +%FT%TZ)] GPU1 LMC-Bayes RB/PEEP/PZ DONE!"
) >> "$GPU1_LOG" 2>&1 &
P1=$!

RC0=0; RC1=0
wait "$P0" || RC0=$?
wait "$P1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  log "ERROR in V3 lanes: RC0=$RC0 RC1=$RC1"
  exit 1
fi

log "=== START JUDGE-A: gpt-oss-120b TP=2 (RB f0 + PEEP for LMC-Margin & LMC-Bayes) ==="
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --mode judge_oss --arms "$ARMS" >> "$MASTER_LOG" 2>&1

log "=== START JUDGE-B: Gemma-4-31B-FP8 2-GPU Live-Cache ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ARMS" --shard-idx 0 --num-shards 2 >> "$LOGDIR/lmc_v3_gemma_s0.log" 2>&1 &
GP0=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ARMS" --shard-idx 1 --num-shards 2 >> "$LOGDIR/lmc_v3_gemma_s1.log" 2>&1 &
GP1=$!
wait "$GP0"
wait "$GP1"

log "=== GATE REPORT (RB f0 + PEEP + PZ f0) ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ARMS" >> "$MASTER_LOG" 2>&1
date -u +%FT%TZ > "$LOGDIR/W32_LMC_V3_GATE_DONE"
log "=== V3 GATE DONE ($LOGDIR/W32_LMC_V3_GATE_DONE) ==="
