#!/usr/bin/env bash
# Week 32 — Wave V5: Parameter-Free Signed-Margin LMC (`LMC-Signed`: delta = a_H - a_K, m_h = [delta]_+, m_k = [-delta]_+)
#   Perfectly load-balanced (~160 min each GPU -> 98% dual-GPU efficiency!):
#   GPU 0 (~163m): LMC-Signed QuasiLeak (train + decode val/test)
#   GPU 1 (~159m): LMC-Signed (RB f0 + PEEP main/bypass/shuffle + PZ f0)
#                  -> LMC-Signed-noTrans (RB f0 + PEEP + PZ f0)
#                  -> LMC-Signed-noDeltaK (RB f0 + PEEP + PZ f0)
#   Then OSS TP=2 + Gemma 2-GPU Live-Cache + Score + 2,000-Bootstrap CIs!
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_v5_signed_master.log"
GPU0_LOG="$LOGDIR/lmc_v5_gpu0.log"
GPU1_LOG="$LOGDIR/lmc_v5_gpu1.log"
ALL_ARMS="LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Bayes,LMC-Linear-Sym,LMC-Linear-Bal,LMC-Signed,LMC-Signed-noTrans,LMC-Signed-noDeltaK,R1-CB,R1-HardMask"

cd "$REPO"

log() {
  echo "[LMC-V5 $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

log "======================================================================"
log "WAVE V5: LMC-Signed (Full 4-Bench) + noTrans & noDeltaK Ablations"
log "======================================================================"

(
  echo "[GPU0 $(date -u +%FT%TZ)] Starting LMC-Signed QuasiLeak (train + decode main)..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench quasileak --arm LMC-Signed --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench quasileak --arm LMC-Signed --fold full --diags main --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1 || true
  echo "[GPU0 $(date -u +%FT%TZ)] GPU0 WAVE V5 DONE!"
) >> "$GPU0_LOG" 2>&1 &
P0=$!

(
  echo "[GPU1 $(date -u +%FT%TZ)] Starting LMC-Signed (RB f0 -> PEEP main/bypass/shuffle -> PZ f0)..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Signed --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Signed --fold 0 --diags main --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm LMC-Signed --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Signed --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Signed --fold 0 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Signed --fold 0 --diags main --device cuda:0 --batch-size 8
  $PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1 || true

  for ABL in LMC-Signed-noTrans LMC-Signed-noDeltaK; do
    echo "[GPU1 $(date -u +%FT%TZ)] Starting Ablation $ABL (RB f0 -> PEEP -> PZ f0)..."
    CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm "$ABL" --fold 0 --device cuda:0
    CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm "$ABL" --fold 0 --diags main --device cuda:0 --batch-size 8

    CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm "$ABL" --fold full --device cuda:0
    CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm "$ABL" --fold full --diags main --device cuda:0 --batch-size 8

    CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm "$ABL" --fold 0 --device cuda:0
    CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm "$ABL" --fold 0 --diags main --device cuda:0 --batch-size 8
  done
  echo "[GPU1 $(date -u +%FT%TZ)] GPU1 WAVE V5 DONE!"
) >> "$GPU1_LOG" 2>&1 &
P1=$!

RC0=0; RC1=0
wait "$P0" || RC0=$?
wait "$P1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  log "ERROR in Wave V5 lanes: RC0=$RC0 RC1=$RC1"
  exit 1
fi

log "=== START JUDGE-A: gpt-oss-120b TP=2 (LMC-Signed + noTrans + noDeltaK) ==="
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --mode judge_oss --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1

log "=== START JUDGE-B: Gemma-4-31B-FP8 2-GPU Live-Cache ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ALL_ARMS" --shard-idx 0 --num-shards 2 >> "$LOGDIR/lmc_v5_gemma_s0.log" 2>&1 &
GP0=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ALL_ARMS" --shard-idx 1 --num-shards 2 >> "$LOGDIR/lmc_v5_gemma_s1.log" 2>&1 &
GP1=$!
wait "$GP0"
wait "$GP1"

log "=== WAVE V5 SCORE + 2000-BOOTSTRAP REPORT ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1
$PY scripts/w32_lmc_r1.py --mode bootstrap_report --champion "LMC-Signed" --baselines "A1,A1-J,CNI-Idem,B3,B2,LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Linear-Sym,LMC-Linear-Bal,LMC-Signed-noTrans,LMC-Signed-noDeltaK,R1-CB,R1-HardMask" >> "$MASTER_LOG" 2>&1 || true
date -u +%FT%TZ > "$LOGDIR/W32_LMC_V5_SIGNED_DONE"
log "=== WAVE V5 ALL DONE ($LOGDIR/W32_LMC_V5_SIGNED_DONE) ==="
