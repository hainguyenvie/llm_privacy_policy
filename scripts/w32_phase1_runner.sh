#!/usr/bin/env bash
# Week 32 Phase 1 Fast & Exact Detached Orchestrator (2x NVIDIA L40)
#
# Key optimizations (100% fair, same Transformers backend, merged LoRA uniformly across all arms):
#   - Stage A (~25-30 min EARLY SIGNAL): Finish M2 on QL + PEEP, decode QL M2 (2-GPU sharded bs=1),
#     decode QL & PEEP native-LM controls (M2_bypass, A1, A1-J) with length-sorted batched HF (bs=8),
#     and immediately generate an early-signal validation table (`reports/week_32_report.md` +
#     `W32_EARLY_SIGNAL_DONE`) so we see M2 vs bypass vs A1 vs A1-J right away!
#   - Stage B (~2 hours): Complete QL M2 shuffle, train & decode M1 & M0 on QL and PEEP (2-GPU sharded
#     CPG decode + batched native decode), run full 322-ID PEEP val judging (`gpt-oss-120b` TP=2 +
#     `Gemma-4-31B-FP8` 2-GPU sharded), write final `reports/week_32_report.md`, and write
#     `W32_PHASE1_TERMINATED` so the external watchdog backs up & releases both GPUs cleanly.
set -euo pipefail

REPO="/workspace/priv_aware_llm/w25_repo"
cd "$REPO"

export PYTHONPATH="/workspace/priv_extra_pkgs:${PYTHONPATH:-}"
export LC_ALL=C
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="/opt/dynamo/venv/bin/python3"
if [ -x "/workspace/priv_venv/bin/python" ]; then
  PY="/workspace/priv_venv/bin/python"
fi

LOG_DIR="$REPO/runs/w32/logs"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/w32_phase1_master.log"
TERM_MARKER="$LOG_DIR/W32_PHASE1_TERMINATED"
EARLY_MARKER="$LOG_DIR/W32_EARLY_SIGNAL_DONE"
rm -f "$TERM_MARKER"

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { echo "[W32 FAST $(ts)] $*" | tee -a "$MASTER_LOG"; }

on_err() {
  local rc=$?
  log "FAILED with exit code $rc!"
  echo "FAILED rc=$rc at $(ts)" > "$TERM_MARKER"
  exit "$rc"
}
trap on_err ERR

# Helper: run 2-GPU sharded CPG bs=1 decode (exact bs=1 per doc, 2x wall-clock speedup!)
decode_cpg_2gpu() {
  local bench="$1" arm="$2" diag="$3"
  log "  [2-GPU CPG DECODE] bench=$bench arm=$arm diag=$diag (merged bs=1, 2 shards)..."
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench "$bench" --arm "$arm" --diag "$diag" --device cuda:0 --shard-idx 0 --num-shards 2 >> "$LOG_DIR/lane_gpu0.log" 2>&1 &
  local p0=$!
  CUDA_VISIBLE_DEVICES=1 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench "$bench" --arm "$arm" --diag "$diag" --device cuda:0 --shard-idx 1 --num-shards 2 >> "$LOG_DIR/lane_gpu1.log" 2>&1 &
  local p1=$!
  local r0=0 r1=0
  wait "$p0" || r0=$?
  wait "$p1" || r1=$?
  if [ "$r0" -ne 0 ] || [ "$r1" -ne 0 ]; then
    log "ERROR in decode_cpg_2gpu $bench $arm $diag (r0=$r0, r1=$r1)"
    exit 1
  fi
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/w32_train_and_decode.py --mode merge_shards --model llama8b --bench "$bench" --arm "$arm" --diag "$diag" --num-shards 2 --device cuda:0 >> "$LOG_DIR/lane_gpu0.log" 2>&1
}

log "=== WEEK 32 PHASE 1 FAST ORCHESTRATOR STARTED ==="

# ------------------------------------------------------------------
# STAGE A: EARLY SIGNAL CHECK (~25-30 min) — M2 vs bypass vs A1 vs A1-J on QL + PEEP!
# ------------------------------------------------------------------
log "STAGE A: Ensuring M2 checkpoints exist (skips automatically if already saved)..."
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/w32_train_and_decode.py --mode train --model llama8b --bench quasileak --arm M2 --device cuda:0 >> "$LOG_DIR/lane_gpu0.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" scripts/w32_train_and_decode.py --mode train --model llama8b --bench peep --arm M2 --device cuda:0 >> "$LOG_DIR/lane_gpu1.log" 2>&1 &
P1=$!
wait "$P0"
wait "$P1"

log "STAGE A.1: Decoding QL M2 (2-GPU sharded) + PEEP M2 (skipped if done)..."
decode_cpg_2gpu quasileak M2 main
decode_cpg_2gpu peep M2 main

log "STAGE A.2: Decoding native-LM controls (M2 bypass, A1, A1-J) in parallel across 2 GPUs (merged bs=8)..."
(
  set -euo pipefail
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench quasileak --arm M2   --diag bypass_gate --native-batch-size 8 --device cuda:0 >> "$LOG_DIR/lane_gpu0.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench quasileak --arm A1   --diag main        --native-batch-size 8 --device cuda:0 >> "$LOG_DIR/lane_gpu0.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench quasileak --arm A1-J --diag main        --native-batch-size 8 --device cuda:0 >> "$LOG_DIR/lane_gpu0.log" 2>&1
) &
P0=$!
(
  set -euo pipefail
  CUDA_VISIBLE_DEVICES=1 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench peep --arm M2   --diag bypass_gate --native-batch-size 8 --device cuda:0 >> "$LOG_DIR/lane_gpu1.log" 2>&1
  CUDA_VISIBLE_DEVICES=1 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench peep --arm A1   --diag main        --native-batch-size 8 --device cuda:0 >> "$LOG_DIR/lane_gpu1.log" 2>&1
  CUDA_VISIBLE_DEVICES=1 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench peep --arm A1-J --diag main        --native-batch-size 8 --device cuda:0 >> "$LOG_DIR/lane_gpu1.log" 2>&1
) &
P1=$!
wait "$P0"
wait "$P1"

log "STAGE A COMPLETE! Generating Early-Signal Validation Report (M2 vs bypass vs A1 vs A1-J)..."
"$PY" scripts/w32_judge_and_score.py --mode score_and_report --model llama8b 2>&1 | tee -a "$MASTER_LOG"
echo "EARLY_SIGNAL_READY at $(ts)" > "$EARLY_MARKER"
log "=== EARLY SIGNAL READY ($EARLY_MARKER) ==="

# ------------------------------------------------------------------
# STAGE B: Complete Remaining Phase 1 Fits (M1, M0), Diagnostics & Full Judging
# ------------------------------------------------------------------
log "STAGE B.1: Training remaining 4 fits balanced across 2 GPUs (GPU0: QL M1; GPU1: PEEP M1 -> PEEP M0 -> QL M0)..."
(
  set -euo pipefail
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/w32_train_and_decode.py --mode train --model llama8b --bench quasileak --arm M1 --device cuda:0 >> "$LOG_DIR/lane_gpu0.log" 2>&1
) &
P0=$!
(
  set -euo pipefail
  CUDA_VISIBLE_DEVICES=1 "$PY" scripts/w32_train_and_decode.py --mode train --model llama8b --bench peep --arm M1 --device cuda:0 >> "$LOG_DIR/lane_gpu1.log" 2>&1
  CUDA_VISIBLE_DEVICES=1 "$PY" scripts/w32_train_and_decode.py --mode train --model llama8b --bench peep --arm M0 --device cuda:0 >> "$LOG_DIR/lane_gpu1.log" 2>&1
  CUDA_VISIBLE_DEVICES=1 "$PY" scripts/w32_train_and_decode.py --mode train --model llama8b --bench quasileak --arm M0 --device cuda:0 >> "$LOG_DIR/lane_gpu1.log" 2>&1
) &
P1=$!
wait "$P0"
wait "$P1"

log "STAGE B.2: Decoding M1 & diagnostics (2-GPU sharded CPG bs=1 + parallel batched native controls)..."
decode_cpg_2gpu quasileak M1 main
decode_cpg_2gpu peep      M1 main
decode_cpg_2gpu quasileak M2 shuffle_actions
decode_cpg_2gpu quasileak M1 shuffle_actions

(
  set -euo pipefail
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench quasileak --arm M1 --diag bypass_gate --native-batch-size 8 --device cuda:0 >> "$LOG_DIR/lane_gpu0.log" 2>&1
  CUDA_VISIBLE_DEVICES=0 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench quasileak --arm M0 --diag main        --native-batch-size 8 --device cuda:0 >> "$LOG_DIR/lane_gpu0.log" 2>&1
) &
P0=$!
(
  set -euo pipefail
  CUDA_VISIBLE_DEVICES=1 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench peep --arm M1 --diag bypass_gate --native-batch-size 8 --device cuda:0 >> "$LOG_DIR/lane_gpu1.log" 2>&1
  CUDA_VISIBLE_DEVICES=1 "$PY" scripts/w32_train_and_decode.py --mode decode --model llama8b --bench peep --arm M0 --diag main        --native-batch-size 8 --device cuda:0 >> "$LOG_DIR/lane_gpu1.log" 2>&1
) &
P1=$!
wait "$P0"
wait "$P1"

log "STAGE B.3: Pre-judge full validation score_and_report..."
"$PY" scripts/w32_judge_and_score.py --mode score_and_report --model llama8b 2>&1 | tee -a "$MASTER_LOG"

# ------------------------------------------------------------------
# STAGE C: Full PEEP Val 322 Judging (gpt-oss-120b TP=2 + Gemma-4-31B-FP8 2-GPU)
# ------------------------------------------------------------------
JUDGES_READY="/workspace/priv_aware_llm/models/.w32_judges_ready"
WAIT_SECS=0
while [ ! -f "$JUDGES_READY" ]; do
  if [ "$WAIT_SECS" -ge 3600 ]; then
    log "ERROR: Timed out waiting for $JUDGES_READY!"
    exit 1
  fi
  sleep 15
  WAIT_SECS=$((WAIT_SECS + 15))
done

log "STAGE C.1: Running gpt-oss-120b TP=2 on PEEP val 322 (FULL refs + all 7 PEEP val arms)..."
NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0,1 "$PY" scripts/w32_judge_and_score.py --mode judge_oss_val --model llama8b 2>&1 | tee -a "$MASTER_LOG"

log "STAGE C.2: Running Gemma-4-31B-FP8 swap-consistent quality judge (2-GPU parallel)..."
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/w32_judge_and_score.py --mode judge_gemma_val --model llama8b --shard-idx 0 --num-shards 2 >> "$LOG_DIR/gemma_s0.log" 2>&1 &
GP0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" scripts/w32_judge_and_score.py --mode judge_gemma_val --model llama8b --shard-idx 1 --num-shards 2 >> "$LOG_DIR/gemma_s1.log" 2>&1 &
GP1=$!
GRC0=0; GRC1=0
wait "$GP0" || GRC0=$?
wait "$GP1" || GRC1=$?
if [ "$GRC0" -ne 0 ] || [ "$GRC1" -ne 0 ]; then
  log "ERROR: Gemma judge failed (GRC0=$GRC0, GRC1=$GRC1)!"
  exit 1
fi

log "STAGE C.3: Final score_and_report + Phase 1 expansion decision..."
"$PY" scripts/w32_judge_and_score.py --mode score_and_report --model llama8b 2>&1 | tee -a "$MASTER_LOG"

echo "SUCCESS at $(ts)" > "$TERM_MARKER"
log "=== WEEK 32 PHASE 1 COMPLETED SUCCESSFULLY! Stopping at Phase 1 validation gate. ==="
