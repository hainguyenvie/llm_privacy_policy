#!/usr/bin/env bash
set -euo pipefail

cd /workspace/priv_aware_llm/w25_repo
PY=/workspace/qwen4_venv/bin/python3
PY_JUDGE=/workspace/priv_venv/bin/python
LOGDIR=runs/w31/logs
mkdir -p "$LOGDIR"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export NCCL_P2P_DISABLE=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { echo "[W31 WAVE3-Q4 $(ts)] $*" | tee -a "$LOGDIR/wave3_q4_master.log"; }

log "START Wave 3 (Qwen4-35B-A3B-FP8, 2-GPU balanced train / vLLM TP=2 decode)"

# ==============================================================================
# PHASE 3.0: Data Audit & Fold-Strict L20 (8192-dim 4-stream HC) Target Caching
# ==============================================================================
log "=== PHASE 3.0: Qwen4 Data Audit & L20 Target Caching ==="
$PY -u scripts/w31_data_and_targets.py --mode audit_data --model qwen4_35b --benches quasileak,privasis,redacbench,peep > "$LOGDIR/q4_audit_data.log" 2>&1
$PY -u scripts/w31_data_and_targets.py --mode cache_targets --model qwen4_35b --benches quasileak,peep,privasis,redacbench > "$LOGDIR/q4_cache_targets.log" 2>&1
log "PHASE 3.0 DONE (Qwen4 4/4 target caches ready)"

# ==============================================================================
# PHASE 3A: QuasiLeak Completion (U-J + H1 -> 100% 3-Backbone QuasiLeak Table!)
# ==============================================================================
log "=== PHASE 3A: Qwen4 QuasiLeak U-J & H1 ==="
$PY -u scripts/w31_train_and_decode.py --mode train  --model qwen4_35b --bench quasileak --arms U-J,H1 > "$LOGDIR/q4_ql_train.log" 2>&1
$PY -u scripts/w31_train_and_decode.py --mode decode --model qwen4_35b --bench quasileak --arms U-J,H1 > "$LOGDIR/q4_ql_decode.log" 2>&1
$PY_JUDGE -u scripts/w31_judge_and_score.py --mode score_and_report > "$LOGDIR/score_after_q4_ql.log" 2>&1
log "PHASE 3A DONE (3-backbone QuasiLeak matrix 100% complete!)"

# ==============================================================================
# PHASE 3B: Zero-Shot B0 across PEEP, Privasis-Zero, RedacBench
# ==============================================================================
log "=== PHASE 3B: Qwen4 B0 Zero-Shot (PEEP, PZ, RB) ==="
$PY -u scripts/w31_train_and_decode.py --mode decode --model qwen4_35b --bench peep       --arms B0 > "$LOGDIR/q4_B0_peep.log" 2>&1
$PY -u scripts/w31_train_and_decode.py --mode decode --model qwen4_35b --bench privasis   --arms B0 > "$LOGDIR/q4_B0_pz.log" 2>&1
$PY -u scripts/w31_train_and_decode.py --mode decode --model qwen4_35b --bench redacbench --arms B0 > "$LOGDIR/q4_B0_rb.log" 2>&1
log "PHASE 3B DONE (Qwen4 B0 decoded on PEEP, PZ, RB)"

# ==============================================================================
# PHASE 3C: Qwen4 PEEP (A1/A1-J -> P0/U-J -> B2/H1/B3 -> Decode -> Judge)
# ==============================================================================
log "=== PHASE 3C: Qwen4 PEEP (7 arms) ==="
$PY -u scripts/w31_train_and_decode.py --mode train  --model qwen4_35b --bench peep --arms A1,A1-J    > "$LOGDIR/q4_peep_A1_A1J.log" 2>&1
$PY -u scripts/w31_train_and_decode.py --mode decode --model qwen4_35b --bench peep --arms A1,A1-J    > "$LOGDIR/q4_peep_dec_1.log" 2>&1
$PY -u scripts/w31_train_and_decode.py --mode train  --model qwen4_35b --bench peep --arms P0,U-J     > "$LOGDIR/q4_peep_P0_UJ.log" 2>&1
$PY -u scripts/w31_train_and_decode.py --mode decode --model qwen4_35b --bench peep --arms P0,U-J     > "$LOGDIR/q4_peep_dec_2.log" 2>&1
$PY -u scripts/w31_train_and_decode.py --mode train  --model qwen4_35b --bench peep --arms B2,H1,B3   > "$LOGDIR/q4_peep_B2_H1_B3.log" 2>&1
$PY -u scripts/w31_train_and_decode.py --mode decode --model qwen4_35b --bench peep --arms B2,H1,B3   > "$LOGDIR/q4_peep_dec_3.log" 2>&1
$PY_JUDGE -u scripts/w31_judge_and_score.py --mode judge_oss --models qwen4_35b > "$LOGDIR/judge_oss_q4_peep.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY_JUDGE -u scripts/w31_judge_and_score.py --mode judge_gemma --models qwen4_35b --shard-idx 0 --num-shards 2 > "$LOGDIR/judge_gemma_q4_peep_s0.log" 2>&1 &
G0=$!
CUDA_VISIBLE_DEVICES=1 $PY_JUDGE -u scripts/w31_judge_and_score.py --mode judge_gemma --models qwen4_35b --shard-idx 1 --num-shards 2 > "$LOGDIR/judge_gemma_q4_peep_s1.log" 2>&1 &
G1=$!
wait "$G0" "$G1"
$PY_JUDGE -u scripts/w31_judge_and_score.py --mode score_and_report > "$LOGDIR/score_after_q4_peep.log" 2>&1
log "PHASE 3C DONE (Qwen4 PEEP 100% trained, decoded, judged & scored!)"

# ==============================================================================
# PHASE 3D: Qwen4 Privasis-Zero 5-Fold (A1/A1-J -> P0/U-J -> B2/H1/B3)
# ==============================================================================
log "=== PHASE 3D: Qwen4 Privasis-Zero 5-Fold (A1, A1-J -> P0, U-J -> B2, H1, B3) ==="
for PAIR in "A1,A1-J" "P0,U-J" "B2,H1" "B3"; do
  TAG="${PAIR//,/_}"
  log "  [PZ] Training & decoding $PAIR..."
  $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen4_35b --bench privasis --arms "$PAIR" > "$LOGDIR/q4_pz_tr_${TAG}.log" 2>&1
  $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen4_35b --bench privasis --arms "$PAIR" > "$LOGDIR/q4_pz_dec_${TAG}.log" 2>&1
  $PY_JUDGE -u scripts/w31_judge_and_score.py --mode score_and_report > "$LOGDIR/score_after_q4_pz_${TAG}.log" 2>&1
done
log "PHASE 3D DONE (Qwen4 Privasis-Zero 100% trained, decoded & scored!)"

# ==============================================================================
# PHASE 3E: Qwen4 RedacBench 5-Fold (A1/A1-J -> P0/U-J -> B2/H1/B3 -> Judge)
# ==============================================================================
log "=== PHASE 3E: Qwen4 RedacBench 5-Fold (A1, A1-J -> P0, U-J -> B2, H1, B3) ==="
for PAIR in "A1,A1-J" "P0,U-J" "B2,H1" "B3"; do
  TAG="${PAIR//,/_}"
  log "  [RB] Training & decoding $PAIR..."
  $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen4_35b --bench redacbench --arms "$PAIR" > "$LOGDIR/q4_rb_tr_${TAG}.log" 2>&1
  $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen4_35b --bench redacbench --arms "$PAIR" > "$LOGDIR/q4_rb_dec_${TAG}.log" 2>&1
  $PY_JUDGE -u scripts/w31_judge_and_score.py --mode judge_oss --models qwen4_35b > "$LOGDIR/judge_oss_q4_rb_${TAG}.log" 2>&1
  $PY_JUDGE -u scripts/w31_judge_and_score.py --mode score_and_report > "$LOGDIR/score_after_q4_rb_${TAG}.log" 2>&1
done

# Final sweep of any remaining judge tasks + final report
log "=== PHASE 3F: Final Qwen4 Judge Sweep & Full Week 31 Score/Report ==="
$PY_JUDGE -u scripts/w31_judge_and_score.py --mode judge_oss --models llama8b,qwen35_9b,qwen4_35b > "$LOGDIR/judge_oss_final.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY_JUDGE -u scripts/w31_judge_and_score.py --mode judge_gemma --models llama8b,qwen35_9b,qwen4_35b --shard-idx 0 --num-shards 2 > "$LOGDIR/judge_gemma_final_s0.log" 2>&1 &
G0=$!
CUDA_VISIBLE_DEVICES=1 $PY_JUDGE -u scripts/w31_judge_and_score.py --mode judge_gemma --models llama8b,qwen35_9b,qwen4_35b --shard-idx 1 --num-shards 2 > "$LOGDIR/judge_gemma_final_s1.log" 2>&1 &
G1=$!
wait "$G0" "$G1"
$PY_JUDGE -u scripts/w31_judge_and_score.py --mode score_and_report > "$LOGDIR/score_final.log" 2>&1
touch "$LOGDIR/WAVE3_QWEN4_DONE_OK"
log "WAVE 3 (QWEN4-35B-A3B) 100% COMPLETE!"
