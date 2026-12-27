#!/usr/bin/env bash
# Week 32 — Wave 7: Extended Published Related-Work Suite on Matched Llama-3.1-8B 4 Benchmarks
#   GPU 0: R1-RMU    (Representation Misdirection for Unlearning, Li et al. ICML 2024 / WMDP)
#   GPU 1: R1-SimNPO (Reference-Free Negative Preference Optimization, Fan et al. NeurIPS 2025)
#   Both share exact seed=42, LoRA r=16/alpha=32, paired units, and OSS TP=2 + Gemma 2-GPU judging!
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_wave7_master.log"
GPU0_LOG="$LOGDIR/lmc_wave7_gpu0.log"
GPU1_LOG="$LOGDIR/lmc_wave7_gpu1.log"
CHAMPION="${CHAMPION:-LMC-Signed-noDeltaK}"
ALL_ARMS="LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Bayes,LMC-Linear-Sym,LMC-Linear-Bal,LMC-Signed,LMC-Signed-noTrans,LMC-Signed-noDeltaK,R1-CB,R1-RMU,R1-SimNPO,R1-HardMask"

cd "$REPO"

log() {
  echo "[LMC-W7 $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

log "======================================================================"
log "WAVE 7 RELATED WORK: R1-RMU (ICML'24, GPU 0) || R1-SimNPO (NeurIPS'25, GPU 1)"
log "======================================================================"

(
  echo "[GPU0 $(date -u +%FT%TZ)] Starting R1-RMU (Li et al. ICML 2024) across 4 benchmarks..."
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode train_rmu --bench peep --fold full --arm R1-RMU --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench peep --fold full --arm R1-RMU --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode train_rmu --bench redacbench --fold 0 --arm R1-RMU --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench redacbench --fold 0 --arm R1-RMU --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode train_rmu --bench privasis --fold 0 --arm R1-RMU --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench privasis --fold 0 --arm R1-RMU --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode train_rmu --bench quasileak --fold full --arm R1-RMU --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench quasileak --fold full --arm R1-RMU --device cuda:0 --batch-size 8
  echo "[GPU0 $(date -u +%FT%TZ)] GPU0 R1-RMU DONE!"
) >> "$GPU0_LOG" 2>&1 &
P0=$!

(
  echo "[GPU1 $(date -u +%FT%TZ)] Starting R1-SimNPO (Fan et al. NeurIPS 2025) across 4 benchmarks..."
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode train_simnpo --bench peep --fold full --arm R1-SimNPO --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench peep --fold full --arm R1-SimNPO --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode train_simnpo --bench redacbench --fold 0 --arm R1-SimNPO --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench redacbench --fold 0 --arm R1-SimNPO --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode train_simnpo --bench privasis --fold 0 --arm R1-SimNPO --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench privasis --fold 0 --arm R1-SimNPO --device cuda:0 --batch-size 8

  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode train_simnpo --bench quasileak --fold full --arm R1-SimNPO --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_r1.py --mode decode_cb --bench quasileak --fold full --arm R1-SimNPO --device cuda:0 --batch-size 8
  echo "[GPU1 $(date -u +%FT%TZ)] GPU1 R1-SimNPO DONE!"
) >> "$GPU1_LOG" 2>&1 &
P1=$!

RC0=0; RC1=0
wait "$P0" || RC0=$?
wait "$P1" || RC1=$?
if [[ "$RC0" -ne 0 || "$RC1" -ne 0 ]]; then
  log "ERROR in Wave 7 lanes: RC0=$RC0 RC1=$RC1"
  exit 1
fi

log "=== START JUDGE-A: gpt-oss-120b TP=2 (R1-RMU + R1-SimNPO PEEP & RB f0) ==="
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --mode judge_oss --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1

log "=== START JUDGE-B: Gemma-4-31B-FP8 2-GPU Live-Cache ==="
CUDA_VISIBLE_DEVICES=0 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ALL_ARMS" --shard-idx 0 --num-shards 2 >> "$LOGDIR/lmc_w7_gemma_s0.log" 2>&1 &
GP0=$!
CUDA_VISIBLE_DEVICES=1 $PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms "$ALL_ARMS" --shard-idx 1 --num-shards 2 >> "$LOGDIR/lmc_w7_gemma_s1.log" 2>&1 &
GP1=$!
wait "$GP0"
wait "$GP1"

log "=== WAVE 7 SCORE + 2000-BOOTSTRAP REPORT ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms "$ALL_ARMS" >> "$MASTER_LOG" 2>&1
$PY scripts/w32_lmc_r1.py --mode bootstrap_report --champion "$CHAMPION" --baselines "A1,A1-J,CNI-Idem,B3,B2,LMC-Full,LMC-Mask,LMC-Mask-v2,LMC-Margin,LMC-Linear-Sym,LMC-Linear-Bal,LMC-Signed-noTrans,LMC-Signed-noDeltaK,R1-CB,R1-RMU,R1-SimNPO,R1-HardMask" >> "$MASTER_LOG" 2>&1 || true
date -u +%FT%TZ > "$LOGDIR/W32_LMC_WAVE7_DONE"
log "=== WAVE 7 ALL DONE ($LOGDIR/W32_LMC_WAVE7_DONE) ==="
