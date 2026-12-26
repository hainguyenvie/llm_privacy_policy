#!/usr/bin/env bash
# Week 32 — Wave 6A: Complete 4-Benchmark Ablations + Causal Controls
#   100% dual-GPU load-balanced (~178 min per GPU):
#   GPU 0 (~178m): LMC-Signed-noDeltaK (1-vector e_hide ONLY, delta_K=0)
#                  -> QuasiLeak (train + decode main) + PEEP (decode bypass_mask,shuffle_mask)
#   GPU 1 (~178m): LMC-Signed-noTrans (lam_trans=0 ablation)
#                  -> QuasiLeak (train + decode main) + PEEP (decode bypass_mask,shuffle_mask)
#   Then fast OSS TP=2 + Gemma 2-GPU judging (~5 min) + Score + 2,000-Bootstrap CIs!
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_wave6a_master.log"
GPU0_LOG="$LOGDIR/lmc_wave6a_gpu0.log"
GPU1_LOG="$LOGDIR/lmc_wave6a_gpu1.log"
ALL_ARMS="LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Bayes,LMC-Linear-Sym,LMC-Linear-Bal,LMC-Signed,LMC-Signed-noTrans,LMC-Signed-noDeltaK,R1-CB,R1-HardMask"

cd "$REPO"

log() {
  echo "[LMC-W6A $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

log "======================================================================"
log "WAVE 6A: 4-Bench Ablation Completion (LMC-Signed-noDeltaK || LMC-Signed-noTrans)"
log "======================================================================"

(
  echo "[GPU0 $(date -u +%FT%TZ)] Starting LMC-Signed-noDeltaK QuasiLeak (train + decode main)..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode train --bench quasileak --arm LMC-Signed-noDeltaK --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench quasileak --arm LMC-Signed-noDeltaK --fold full --diags main --device cuda:0 --batch-size 8
  echo "[GPU0 $(date -u +%FT%TZ)] Starting LMC-Signed-noDeltaK PEEP causal controls (bypass_mask,shuffle_mask)..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Signed-noDeltaK --fold full --diags bypass_mask,shuffle_mask --device cuda:0 --batch-size 8
  echo "[GPU0 $(date -u +%FT%TZ)] GPU0 WAVE 6A DONE!"
) >> "$GPU0_LOG" 2>&1 &
P0=$!

(
  echo "[GPU1 $(date -u +%FT%TZ)] Starting LMC-Signed-noTrans QuasiLeak (train + decode main)..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode train --bench quasileak --arm LMC-Signed-noTrans --fold full --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench quasileak --arm LMC-Signed-noTrans --fold full --diags main --device cuda:0 --batch-size 8
  echo "[GPU1 $(date -u +%FT%TZ)] Starting LMC-Signed-noTrans PEEP causal controls (bypass_mask,shuffle_mask)..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Signed-noTrans --fold full --diags bypass_mask,shuffle_mask --device cuda:0 --batch-size 8
  echo "[GPU1 $(date -u +%FT%TZ)] GPU1 WAVE 6A DONE!"
) >> "$GPU1_LOG" 2>&1 &
P1=$!

RC0=0; RC1=0
wait "$P0" || RC0=$?
wait "$P1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  log "ERROR in Wave 6A lanes: RC0=$RC0 RC1=$RC1"
  exit 1
fi

log "=== START JUDGE-A: gpt-oss-120b TP=2 (new PEEP causal controls) ==="
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --mode judge_oss --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1

log "=== START JUDGE-B: Gemma-4-31B-FP8 2-GPU Live-Cache ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ALL_ARMS" --shard-idx 0 --num-shards 2 >> "$LOGDIR/lmc_w6a_gemma_s0.log" 2>&1 &
GP0=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ALL_ARMS" --shard-idx 1 --num-shards 2 >> "$LOGDIR/lmc_w6a_gemma_s1.log" 2>&1 &
GP1=$!
wait "$GP0"
wait "$GP1"

log "=== WAVE 6A SCORE + 2000-BOOTSTRAP REPORT ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1
$PY scripts/w32_lmc_r1.py --mode bootstrap_report --champion "LMC-Signed-noDeltaK" --baselines "A1,A1-J,CNI-Idem,B3,B2,LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Linear-Sym,LMC-Linear-Bal,LMC-Signed,LMC-Signed-noTrans,R1-CB,R1-HardMask" >> "$MASTER_LOG" 2>&1 || true
date -u +%FT%TZ > "$LOGDIR/W32_LMC_WAVE6A_DONE"
log "=== WAVE 6A ALL DONE ($LOGDIR/W32_LMC_WAVE6A_DONE) ==="
