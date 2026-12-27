#!/usr/bin/env bash
# Week 32 — Wave 6B: Full 5-Fold OOF Completion (PZ f1..f4 -> n=300, RB f1..f4 -> n=514) for Locked Champion
#   GPU 0: PZ f1, f2 + RB f1, f2 (~100 min)
#   GPU 1: PZ f3, f4 + RB f3, f4 (~100 min)
#   Then 2-GPU OSS TP=2 judging on RB f1..f4 (~6 min) + Final Full-Dataset 2,000-Bootstrap Report!
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_wave6b_master.log"
GPU0_LOG="$LOGDIR/lmc_wave6b_gpu0.log"
GPU1_LOG="$LOGDIR/lmc_wave6b_gpu1.log"
CHAMPION="${CHAMPION:-LMC-Signed-noDeltaK}"
ALL_ARMS="LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Bayes,LMC-Linear-Sym,LMC-Linear-Bal,LMC-Signed,LMC-Signed-noTrans,LMC-Signed-noDeltaK,R1-CB,R1-HardMask"

cd "$REPO"

log() {
  echo "[LMC-W6B $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

log "======================================================================"
log "WAVE 6B FULL 5-FOLD OOF: $CHAMPION (PZ f1..f4 -> n=300, RB f1..f4 -> n=514)"
log "======================================================================"

(
  echo "[GPU0 $(date -u +%FT%TZ)] Starting $CHAMPION OOF folds 1 & 2 (PZ + RB)..."
  for f in 1 2; do
    CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm "$CHAMPION" --fold "$f" --device cuda:0
    CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm "$CHAMPION" --fold "$f" --diags main --device cuda:0 --batch-size 8
    CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm "$CHAMPION" --fold "$f" --device cuda:0
    CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm "$CHAMPION" --fold "$f" --diags main --device cuda:0 --batch-size 8
  done
  echo "[GPU0 $(date -u +%FT%TZ)] GPU0 WAVE 6B (f1, f2) DONE!"
) >> "$GPU0_LOG" 2>&1 &
P0=$!

(
  echo "[GPU1 $(date -u +%FT%TZ)] Starting $CHAMPION OOF folds 3 & 4 (PZ + RB)..."
  for f in 3 4; do
    CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm "$CHAMPION" --fold "$f" --device cuda:0
    CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm "$CHAMPION" --fold "$f" --diags main --device cuda:0 --batch-size 8
    CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm "$CHAMPION" --fold "$f" --device cuda:0
    CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm "$CHAMPION" --fold "$f" --diags main --device cuda:0 --batch-size 8
  done
  echo "[GPU1 $(date -u +%FT%TZ)] GPU1 WAVE 6B (f3, f4) DONE!"
) >> "$GPU1_LOG" 2>&1 &
P1=$!

RC0=0; RC1=0
wait "$P0" || RC0=$?
wait "$P1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  log "ERROR in Wave 6B lanes: RC0=$RC0 RC1=$RC1"
  exit 1
fi

log "=== START JUDGE-A: gpt-oss-120b TP=2 (RB f1..f4 for $CHAMPION) ==="
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --mode judge_oss --arms "$CHAMPION" >> "$MASTER_LOG" 2>&1

log "=== FULL 5-FOLD OOF + 2000-BOOTSTRAP REPORT ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1
$PY scripts/w32_lmc_r1.py --mode bootstrap_report --champion "$CHAMPION" --baselines "A1,A1-J,CNI-Idem,B3,B2,P0,B0,LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Bayes,LMC-Linear-Sym,LMC-Linear-Bal,LMC-Signed,LMC-Signed-noTrans,LMC-Signed-noDeltaK,R1-CB,R1-HardMask" >> "$MASTER_LOG" 2>&1 || true
date -u +%FT%TZ > "$LOGDIR/W32_LMC_WAVE6B_DONE"
log "=== WAVE 6B ALL DONE ($LOGDIR/W32_LMC_WAVE6B_DONE) ==="
