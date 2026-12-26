#!/usr/bin/env bash
# Week 32 — Wave 5: Complete Component Ablations for Locked Champion (LMC-Margin)
#   GPU 0: LMC-Margin-noTrans  (lam_trans = 0.0 -> isolates paired transformation loss L_trans)
#   GPU 1: LMC-Margin-noDeltaK (delta_keep frozen at 0 -> isolates KEEP permission tag delta_keep)
#   Plus: already-complete LMC-Bayes (w=(1,1,1) vs (2,2,1)), LMC-Mask (linear vs margin),
#         LMC-Mask-v2 (sigmoid tau=0.6 vs parameter-free margin), LMC-Full (2-pass CNI vs 1-pass),
#         A1 (no L16 mask), bypass_mask & shuffle_mask (causal inference controls)!
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_wave5_master.log"
GPU0_LOG="$LOGDIR/lmc_wave5_gpu0.log"
GPU1_LOG="$LOGDIR/lmc_wave5_gpu1.log"
ALL_ARMS="LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Bayes,LMC-Margin-noTrans,LMC-Margin-noDeltaK,R1-CB,R1-HardMask"

cd "$REPO"

log() {
  echo "[LMC-W5 $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

log "======================================================================"
log "WAVE 5 ABLATIONS: LMC-Margin-noTrans (GPU 0) || LMC-Margin-noDeltaK (GPU 1)"
log "======================================================================"

(
  echo "[GPU0 $(date -u +%FT%TZ)] Starting LMC-Margin-noTrans across all 4 benchmarks..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm LMC-Margin-noTrans --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Margin-noTrans --fold full --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Margin-noTrans --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Margin-noTrans --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Margin-noTrans --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Margin-noTrans --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench quasileak --arm LMC-Margin-noTrans --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench quasileak --arm LMC-Margin-noTrans --fold full --diags main --device cuda:0 --batch-size 8
  echo "[GPU0 $(date -u +%FT%TZ)] GPU0 LMC-Margin-noTrans DONE!"
) >> "$GPU0_LOG" 2>&1 &
P0=$!

(
  echo "[GPU1 $(date -u +%FT%TZ)] Starting LMC-Margin-noDeltaK across all 4 benchmarks..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm LMC-Margin-noDeltaK --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Margin-noDeltaK --fold full --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Margin-noDeltaK --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Margin-noDeltaK --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Margin-noDeltaK --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Margin-noDeltaK --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench quasileak --arm LMC-Margin-noDeltaK --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench quasileak --arm LMC-Margin-noDeltaK --fold full --diags main --device cuda:0 --batch-size 8
  echo "[GPU1 $(date -u +%FT%TZ)] GPU1 LMC-Margin-noDeltaK DONE!"
) >> "$GPU1_LOG" 2>&1 &
P1=$!

RC0=0; RC1=0
wait "$P0" || RC0=$?
wait "$P1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  log "ERROR in Wave 5 lanes: RC0=$RC0 RC1=$RC1"
  exit 1
fi

log "=== START JUDGE-A: gpt-oss-120b TP=2 (Ablations PEEP + RB f0) ==="
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --mode judge_oss --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1

log "=== START JUDGE-B: Gemma-4-31B-FP8 2-GPU Live-Cache (Ablations PEEP) ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ALL_ARMS" --shard-idx 0 --num-shards 2 >> "$LOGDIR/lmc_w5_gemma_s0.log" 2>&1 &
GP0=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ALL_ARMS" --shard-idx 1 --num-shards 2 >> "$LOGDIR/lmc_w5_gemma_s1.log" 2>&1 &
GP1=$!
wait "$GP0"
wait "$GP1"

log "=== WAVE 5 SCORE + 2000-BOOTSTRAP REPORT ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1
$PY scripts/w32_lmc_r1.py --mode bootstrap_report --champion "LMC-Margin" --baselines "A1,A1-J,CNI-Idem,B3,B2,LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Bayes,LMC-Margin-noTrans,LMC-Margin-noDeltaK,R1-CB,R1-HardMask" >> "$MASTER_LOG" 2>&1 || true
date -u +%FT%TZ > "$LOGDIR/W32_LMC_WAVE5_DONE"
log "=== WAVE 5 ALL DONE ($LOGDIR/W32_LMC_WAVE5_DONE) ==="
