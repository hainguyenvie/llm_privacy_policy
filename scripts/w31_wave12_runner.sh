#!/usr/bin/env bash
set -euo pipefail

cd /workspace/priv_aware_llm/w25_repo
PY=/workspace/priv_venv/bin/python
LOGDIR=runs/w31/logs
mkdir -p "$LOGDIR"
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { echo "[W31 WAVE12 $(ts)] $*" | tee -a "$LOGDIR/wave12_master.log"; }

run_gpu() {
  local gpu="$1"; shift
  local tag="$1"; shift
  CUDA_VISIBLE_DEVICES="$gpu" "$@" > "$LOGDIR/${tag}.log" 2>&1
}

log "START Wave 1 (Llama-3.1-8B) + Wave 2 (Qwen3.5-9B)"

# ==============================================================================
# WAVE 1: Llama-3.1-8B-Instruct (ALL 4 benchmarks, ALL uncovered arms)
# ==============================================================================
log "=== PHASE 1A: Llama-8B PEEP (Order 2 E2E validation + full PEEP) ==="
run_gpu 0 "l8_peep_A1_P0_H1"   $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench peep --arms A1,P0,H1 --device cuda:0 &
P0=$!
run_gpu 1 "l8_peep_A1J_UJ_B3"  $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench peep --arms A1-J,U-J,B3 --device cuda:0 &
P1=$!
wait "$P0" "$P1"
run_gpu 0 "l8_peep_decode"     $PY -u scripts/w31_train_and_decode.py --mode decode --model llama8b --bench peep --arms A1,A1-J,P0,U-J,H1,B3
log "PHASE 1A DONE (Llama-8B PEEP 6/6 trained & decoded)"

log "=== PHASE 1B: Llama-8B Privasis-Zero 5-Fold (A1/A1-J first -> P0/U-J -> H1/B3) ==="
run_gpu 0 "l8_pz_A1"   $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench privasis --arms A1   --device cuda:0 &
P0=$!
run_gpu 1 "l8_pz_A1J"  $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench privasis --arms A1-J --device cuda:0 &
P1=$!
wait "$P0" "$P1"
run_gpu 0 "l8_pz_dec_A1_A1J" $PY -u scripts/w31_train_and_decode.py --mode decode --model llama8b --bench privasis --arms A1,A1-J

run_gpu 0 "l8_pz_P0"   $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench privasis --arms P0   --device cuda:0 &
P0=$!
run_gpu 1 "l8_pz_UJ"   $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench privasis --arms U-J  --device cuda:0 &
P1=$!
wait "$P0" "$P1"
run_gpu 0 "l8_pz_dec_P0_UJ" $PY -u scripts/w31_train_and_decode.py --mode decode --model llama8b --bench privasis --arms P0,U-J

run_gpu 0 "l8_pz_H1"   $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench privasis --arms H1   --device cuda:0 &
P0=$!
run_gpu 1 "l8_pz_B3"   $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench privasis --arms B3   --device cuda:0 &
P1=$!
wait "$P0" "$P1"
run_gpu 0 "l8_pz_dec_H1_B3" $PY -u scripts/w31_train_and_decode.py --mode decode --model llama8b --bench privasis --arms H1,B3
log "PHASE 1B DONE (Llama-8B Privasis-Zero 6/6 trained & decoded)"

log "=== PHASE 1C: Llama-8B RedacBench 5-Fold (A1/A1-J first -> P0/U-J -> H1/B3) ==="
run_gpu 0 "l8_rb_A1"   $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench redacbench --arms A1   --device cuda:0 &
P0=$!
run_gpu 1 "l8_rb_A1J"  $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench redacbench --arms A1-J --device cuda:0 &
P1=$!
wait "$P0" "$P1"
run_gpu 0 "l8_rb_dec_A1_A1J" $PY -u scripts/w31_train_and_decode.py --mode decode --model llama8b --bench redacbench --arms A1,A1-J

run_gpu 0 "l8_rb_P0"   $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench redacbench --arms P0   --device cuda:0 &
P0=$!
run_gpu 1 "l8_rb_UJ"   $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench redacbench --arms U-J  --device cuda:0 &
P1=$!
wait "$P0" "$P1"
run_gpu 0 "l8_rb_dec_P0_UJ" $PY -u scripts/w31_train_and_decode.py --mode decode --model llama8b --bench redacbench --arms P0,U-J

run_gpu 0 "l8_rb_H1"   $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench redacbench --arms H1   --device cuda:0 &
P0=$!
run_gpu 1 "l8_rb_B3"   $PY -u scripts/w31_train_and_decode.py --mode train --model llama8b --bench redacbench --arms B3   --device cuda:0 &
P1=$!
wait "$P0" "$P1"
run_gpu 0 "l8_rb_dec_H1_B3" $PY -u scripts/w31_train_and_decode.py --mode decode --model llama8b --bench redacbench --arms H1,B3
log "PHASE 1C DONE (Llama-8B RedacBench 6/6 trained & decoded)"

log "=== PHASE 1D: QuasiLeak H1 (Llama-8B on GPU 0 || Qwen3.5-9B on GPU 1) ==="
(
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode train  --model llama8b   --bench quasileak --arms H1 --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode decode --model llama8b   --bench quasileak --arms H1
) > "$LOGDIR/ql_H1_llama8b.log" 2>&1 &
P0=$!
(
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench quasileak --arms H1 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench quasileak --arms H1
) > "$LOGDIR/ql_H1_qwen35.log" 2>&1 &
P1=$!
wait "$P0" "$P1"
log "PHASE 1D DONE (QL H1 Llama-8B & Qwen3.5-9B trained & decoded)"

log "=== PHASE 1E: Judge ALL Llama-8B (OSS TP=2 + Gemma TP=1x2) & Update Report ==="
NCCL_P2P_DISABLE=1 $PY -u scripts/w31_judge_and_score.py --mode judge_oss --models llama8b > "$LOGDIR/judge_oss_llama8b.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_judge_and_score.py --mode judge_gemma --models llama8b --shard-idx 0 --num-shards 2 > "$LOGDIR/judge_gemma_l8_s0.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_judge_and_score.py --mode judge_gemma --models llama8b --shard-idx 1 --num-shards 2 > "$LOGDIR/judge_gemma_l8_s1.log" 2>&1 &
P1=$!
wait "$P0" "$P1"
$PY -u scripts/w31_judge_and_score.py --mode score_and_report > "$LOGDIR/score_after_wave1.log" 2>&1
touch "$LOGDIR/WAVE1_LLAMA_DONE_OK"
log "WAVE 1 COMPLETE (100% Llama-3.1-8B 4-benchmark matrix judged & scored!)"

# ==============================================================================
# WAVE 2: Qwen3.5-9B (ALL 4 benchmarks, ALL uncovered arms)
# ==============================================================================
log "=== PHASE 2A: Qwen3.5-9B B0 Zero-Shot (PZ, RB, PEEP) ==="
(
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench privasis   --arms B0
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench redacbench --arms B0
) > "$LOGDIR/q35_B0_pz_rb.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench peep --arms B0 > "$LOGDIR/q35_B0_peep.log" 2>&1 &
P1=$!
wait "$P0" "$P1"
log "PHASE 2A DONE (Qwen3.5-9B B0 decoded on PZ, RB, PEEP)"

log "=== PHASE 2B: Qwen3.5-9B PEEP (A1/A1-J -> P0/U-J -> B2/H1 -> B3) ==="
run_gpu 0 "q35_peep_A1_P0_B2"  $PY -u scripts/w31_train_and_decode.py --mode train --model qwen35_9b --bench peep --arms A1,P0,B2   --device cuda:0 &
P0=$!
run_gpu 1 "q35_peep_A1J_UJ_H1" $PY -u scripts/w31_train_and_decode.py --mode train --model qwen35_9b --bench peep --arms A1-J,U-J,H1 --device cuda:0 &
P1=$!
wait "$P0" "$P1"
run_gpu 0 "q35_peep_B3_and_dec0" bash -c "
  $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench peep --arms B3 --device cuda:0
  $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench peep --arms A1,P0,B2,B3
" &
P0=$!
run_gpu 1 "q35_peep_dec1" $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench peep --arms A1-J,U-J,H1 &
P1=$!
wait "$P0" "$P1"
log "PHASE 2B DONE (Qwen3.5-9B PEEP 7/7 trained & decoded)"

log "=== PHASE 2C: Qwen3.5-9B Privasis-Zero 5-Fold (A1/A1-J -> P0/U-J -> B2/H1 -> B3) ==="
(
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench privasis --arms A1   --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench privasis --arms A1
) > "$LOGDIR/q35_pz_A1.log" 2>&1 &
P0=$!
(
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench privasis --arms A1-J --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench privasis --arms A1-J
) > "$LOGDIR/q35_pz_A1J.log" 2>&1 &
P1=$!
wait "$P0" "$P1"

(
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench privasis --arms P0   --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench privasis --arms P0
) > "$LOGDIR/q35_pz_P0.log" 2>&1 &
P0=$!
(
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench privasis --arms U-J  --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench privasis --arms U-J
) > "$LOGDIR/q35_pz_UJ.log" 2>&1 &
P1=$!
wait "$P0" "$P1"

(
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench privasis --arms B2   --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench privasis --arms B2
) > "$LOGDIR/q35_pz_B2.log" 2>&1 &
P0=$!
(
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench privasis --arms H1   --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench privasis --arms H1
) > "$LOGDIR/q35_pz_H1.log" 2>&1 &
P1=$!
wait "$P0" "$P1"

run_gpu 0 "q35_pz_B3_f012" $PY -u scripts/w31_train_and_decode.py --mode train --model qwen35_9b --bench privasis --arms B3 --folds 0,1,2 --device cuda:0 &
P0=$!
run_gpu 1 "q35_pz_B3_f34"  $PY -u scripts/w31_train_and_decode.py --mode train --model qwen35_9b --bench privasis --arms B3 --folds 3,4   --device cuda:0 &
P1=$!
wait "$P0" "$P1"
run_gpu 0 "q35_pz_dec_B3"  $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench privasis --arms B3
log "PHASE 2C DONE (Qwen3.5-9B Privasis-Zero 7/7 trained & decoded)"

log "=== PHASE 2D: Qwen3.5-9B RedacBench 5-Fold (A1/A1-J -> P0/U-J -> B2/H1 -> B3) ==="
(
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench redacbench --arms A1   --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench redacbench --arms A1
) > "$LOGDIR/q35_rb_A1.log" 2>&1 &
P0=$!
(
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench redacbench --arms A1-J --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench redacbench --arms A1-J
) > "$LOGDIR/q35_rb_A1J.log" 2>&1 &
P1=$!
wait "$P0" "$P1"

(
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench redacbench --arms P0   --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench redacbench --arms P0
) > "$LOGDIR/q35_rb_P0.log" 2>&1 &
P0=$!
(
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench redacbench --arms U-J  --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench redacbench --arms U-J
) > "$LOGDIR/q35_rb_UJ.log" 2>&1 &
P1=$!
wait "$P0" "$P1"

(
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench redacbench --arms B2   --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench redacbench --arms B2
) > "$LOGDIR/q35_rb_B2.log" 2>&1 &
P0=$!
(
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode train  --model qwen35_9b --bench redacbench --arms H1   --device cuda:0
  CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench redacbench --arms H1
) > "$LOGDIR/q35_rb_H1.log" 2>&1 &
P1=$!
wait "$P0" "$P1"

run_gpu 0 "q35_rb_B3_f012" $PY -u scripts/w31_train_and_decode.py --mode train --model qwen35_9b --bench redacbench --arms B3 --folds 0,1,2 --device cuda:0 &
P0=$!
run_gpu 1 "q35_rb_B3_f34"  $PY -u scripts/w31_train_and_decode.py --mode train --model qwen35_9b --bench redacbench --arms B3 --folds 3,4   --device cuda:0 &
P1=$!
wait "$P0" "$P1"
run_gpu 0 "q35_rb_dec_B3"  $PY -u scripts/w31_train_and_decode.py --mode decode --model qwen35_9b --bench redacbench --arms B3
log "PHASE 2D DONE (Qwen3.5-9B RedacBench 7/7 trained & decoded)"

log "=== PHASE 2E: Judge ALL Qwen3.5-9B (OSS TP=2 + Gemma TP=1x2) & Update Report ==="
NCCL_P2P_DISABLE=1 $PY -u scripts/w31_judge_and_score.py --mode judge_oss --models qwen35_9b > "$LOGDIR/judge_oss_qwen35.log" 2>&1
CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_judge_and_score.py --mode judge_gemma --models qwen35_9b --shard-idx 0 --num-shards 2 > "$LOGDIR/judge_gemma_q35_s0.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_judge_and_score.py --mode judge_gemma --models qwen35_9b --shard-idx 1 --num-shards 2 > "$LOGDIR/judge_gemma_q35_s1.log" 2>&1 &
P1=$!
wait "$P0" "$P1"
$PY -u scripts/w31_judge_and_score.py --mode score_and_report > "$LOGDIR/score_after_wave2.log" 2>&1
touch "$LOGDIR/WAVE12_DONE_OK"
log "WAVE 1 + WAVE 2 100% COMPLETE!"
