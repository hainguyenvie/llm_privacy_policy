#!/usr/bin/env bash
# Week 32 — Latent-Mask Causal Non-Interference (LMC) Full 4-Benchmark 2-GPU Runner
# GPU 0: LMC-Mask (peep -> privasis f0 -> redacbench f0 -> quasileak)
# GPU 1: LMC-Full (peep -> privasis f0 -> redacbench f0 -> quasileak)
# Then 2-GPU OSS TP=2 + 2-GPU Sharded Gemma-4-31B-FP8 Judging + Unified 4-Benchmark Report.
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
PY="${PY:-/opt/dynamo/venv/bin/python3}"
export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
MASTER_LOG="$LOGDIR/w32_lmc_master.log"
GPU0_LOG="$LOGDIR/lmc_gpu0.log"
GPU1_LOG="$LOGDIR/lmc_gpu1.log"
TERM_FLAG="$LOGDIR/W32_LMC_TERMINATED"

cd "$REPO"

log() {
  echo "[LMC $(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$MASTER_LOG"
}

run_pair_wave() {
  local wave_name="$1"
  local cmd0="$2"
  local cmd1="$3"
  log "=== START $wave_name ==="
  (CUDA_VISIBLE_DEVICES=0 eval "$cmd0") >> "$GPU0_LOG" 2>&1 &
  local p0=$!
  (CUDA_VISIBLE_DEVICES=1 eval "$cmd1") >> "$GPU1_LOG" 2>&1 &
  local p1=$!
  local rc0=0 rc1=0
  wait "$p0" || rc0=$?
  wait "$p1" || rc1=$?
  if [[ "$rc0" -ne 0 || "$rc1" -ne 0 ]]; then
    log "ERROR in $wave_name: rc0=$rc0 rc1=$rc1"
    exit 1
  fi
  log "=== DONE $wave_name ==="
}

log "===================================================================="
log "WEEK 32 LMC 2-GPU RUNNER START (LMC-Mask on GPU0 || LMC-Full on GPU1)"
log "===================================================================="

# Wave 1: PEEP (Fast 13-min signal: train + val/tdev + bypass_mask + shuffle_mask + TF source audit)
run_pair_wave "WAVE 1: PEEP" \
  "$PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm LMC-Mask --fold full --device cuda:0 && $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Mask --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8" \
  "$PY scripts/w32_lmc_pilot.py --mode train --bench peep --arm LMC-Full --fold full --device cuda:0 && $PY scripts/w32_lmc_pilot.py --mode decode --bench peep --arm LMC-Full --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8"

log "Snapshot report after Wave 1 (PEEP deterministic + causal diagnostics)..."
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms LMC-Mask,LMC-Full >> "$MASTER_LOG" 2>&1 || true

# Wave 2: Privasis-Zero f0 + RedacBench f0 (~13 min)
run_pair_wave "WAVE 2: PRIVASIS f0 + REDACBENCH f0" \
  "$PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Mask --fold 0 --device cuda:0 && $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Mask --fold 0 --diags main --device cuda:0 --batch-size 8 && $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Mask --fold 0 --device cuda:0 && $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Mask --fold 0 --diags main --device cuda:0 --batch-size 8" \
  "$PY scripts/w32_lmc_pilot.py --mode train --bench privasis --arm LMC-Full --fold 0 --device cuda:0 && $PY scripts/w32_lmc_pilot.py --mode decode --bench privasis --arm LMC-Full --fold 0 --diags main --device cuda:0 --batch-size 8 && $PY scripts/w32_lmc_pilot.py --mode train --bench redacbench --arm LMC-Full --fold 0 --device cuda:0 && $PY scripts/w32_lmc_pilot.py --mode decode --bench redacbench --arm LMC-Full --fold 0 --diags main --device cuda:0 --batch-size 8"

log "Snapshot report after Wave 2 (PEEP + PZ f0)..."
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms LMC-Mask,LMC-Full >> "$MASTER_LOG" 2>&1 || true

# Wave 3: QuasiLeak full (400 steps + val 200 + test 500 + bypass/shuffle on val + TF source audit)
run_pair_wave "WAVE 3: QUASILEAK" \
  "$PY scripts/w32_lmc_pilot.py --mode train --bench quasileak --arm LMC-Mask --fold full --device cuda:0 && $PY scripts/w32_lmc_pilot.py --mode decode --bench quasileak --arm LMC-Mask --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8" \
  "$PY scripts/w32_lmc_pilot.py --mode train --bench quasileak --arm LMC-Full --fold full --device cuda:0 && $PY scripts/w32_lmc_pilot.py --mode decode --bench quasileak --arm LMC-Full --fold full --diags main,bypass_mask,shuffle_mask --device cuda:0 --batch-size 8"

log "Snapshot report after Wave 3 (PEEP + PZ f0 + QL val/test deterministic)..."
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms LMC-Mask,LMC-Full >> "$MASTER_LOG" 2>&1 || true

# Wave 4: Judging (OSS TP=2 + 2-GPU Sharded Gemma-4-31B-FP8)
log "=== START WAVE 4A: gpt-oss-120b TP=2 JUDGING (peep_val + peep_tdev + redacbench_f0) ==="
CUDA_VISIBLE_DEVICES=0,1 $PY scripts/w32_lmc_pilot.py --mode judge_oss --arms LMC-Mask,LMC-Full >> "$MASTER_LOG" 2>&1
log "=== DONE WAVE 4A: OSS JUDGING ==="

run_pair_wave "WAVE 4B: GEMMA-4-31B-FP8 2-GPU SHARDED JUDGING" \
  "$PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms LMC-Mask,LMC-Full --shard-idx 0 --num-shards 2" \
  "$PY scripts/w32_lmc_pilot.py --mode judge_gemma --arms LMC-Mask,LMC-Full --shard-idx 1 --num-shards 2"

log "=== FINAL 4-BENCHMARK REPORT ==="
$PY scripts/w32_lmc_pilot.py --mode score_and_report --arms LMC-Mask,LMC-Full >> "$MASTER_LOG" 2>&1

date -u +%Y-%m-%dT%H:%M:%SZ > "$TERM_FLAG"
log "=== WEEK 32 LMC RUNNER COMPLETE ($TERM_FLAG) ==="
