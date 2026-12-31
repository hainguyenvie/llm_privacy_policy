#!/usr/bin/env bash
set -uo pipefail

cd /workspace/priv_aware_llm/w25_repo
mkdir -p runs/w33/logs
PY_MAIN=/workspace/priv_venv/bin/python
PY_Q4=/workspace/qwen4_venv/bin/python3
FAIL_LOG=runs/w33/logs/FAILURES.log

run_safe() {
  if ! "$@"; then
    local rc=$?
    echo "[FAIL $(date -u)] rc=$rc cmd=$*" | tee -a "$FAIL_LOG"
    return 0
  fi
}

run_judge_and_report() {
  local TAG=$1
  echo "=== [JUDGE + REPORT: $TAG] $(date -u) ==="
  run_safe $PY_MAIN -u scripts/w33_judge_and_report.py --mode judge_oss --models llama8b,qwen35_9b,qwen4_35b \
    >> runs/w33/logs/judge_oss_${TAG}.log 2>&1
  CUDA_VISIBLE_DEVICES=0 $PY_MAIN -u scripts/w33_judge_and_report.py --mode judge_gemma --models llama8b,qwen35_9b,qwen4_35b --shard-idx 0 --num-shards 2 \
    >> runs/w33/logs/judge_gemma0_${TAG}.log 2>&1 &
  local G0=$!
  CUDA_VISIBLE_DEVICES=1 $PY_MAIN -u scripts/w33_judge_and_report.py --mode judge_gemma --models llama8b,qwen35_9b,qwen4_35b --shard-idx 1 --num-shards 2 \
    >> runs/w33/logs/judge_gemma1_${TAG}.log 2>&1 &
  local G1=$!
  wait $G0 || echo "[FAIL $(date -u)] judge_gemma0_${TAG}" >> "$FAIL_LOG"
  wait $G1 || echo "[FAIL $(date -u)] judge_gemma1_${TAG}" >> "$FAIL_LOG"
  run_safe $PY_MAIN -u scripts/w33_runner.py --mode audit_reuse >> runs/w33/logs/report_${TAG}.log 2>&1
  run_safe $PY_MAIN -u scripts/w33_judge_and_report.py --mode report >> runs/w33/logs/report_${TAG}.log 2>&1
  echo "=== [DONE JUDGE + REPORT: $TAG] $(date -u) ==="
}

# Helper to complete 1 single-GPU backbone (`llama8b` or `qwen35_9b`) using BOTH L40S GPUs in parallel!
run_full_1gpu_backbone() {
  local BK=$1
  local TAG_UPPER=$2

  # 1. All 7 Related Works on QL + PEEP (2 GPUs parallel)
  if [ ! -f runs/w33/logs/W33_${TAG_UPPER}_RW_QLPEEP_DONE ]; then
    echo "=== [$BK Phase 1] 7 Related Works on QL + PEEP (GPU0 || GPU1) $(date -u) ==="
    CUDA_VISIBLE_DEVICES=0 bash -c "
      for m in GRUN LoReFT REPAIR PROFIT; do
        for b in quasileak peep; do
          $PY_MAIN -u scripts/w33_baselines.py --method \$m --model $BK --bench \$b --fold full --device cuda:0 || echo \"[FAIL \$(date -u)] $BK \$m \$b\" >> $FAIL_LOG
        done
      done
    " >> runs/w33/logs/${BK}_rw_qlpeep_gpu0.log 2>&1 &
    local P0=$!
    CUDA_VISIBLE_DEVICES=1 bash -c "
      for m in CI-Steering PrivGate LUNAR; do
        for b in quasileak peep; do
          $PY_MAIN -u scripts/w33_baselines.py --method \$m --model $BK --bench \$b --fold full --device cuda:0 || echo \"[FAIL \$(date -u)] $BK \$m \$b\" >> $FAIL_LOG
        done
      done
    " >> runs/w33/logs/${BK}_rw_qlpeep_gpu1.log 2>&1 &
    local P1=$!
    wait $P0 || true
    wait $P1 || true
    run_judge_and_report "${BK}_rw_qlpeep"
    date -u > runs/w33/logs/W33_${TAG_UPPER}_RW_QLPEEP_DONE
    echo "=== W33_${TAG_UPPER}_RW_QLPEEP_DONE $(date -u) ==="
  fi

  # 1B. 5 Frozen-P0 Representation/Inference Related Works on QL + PEEP (2 GPUs parallel, ~1.5h)
  if [ ! -f runs/w33/logs/W33_${TAG_UPPER}_RW_P0_QLPEEP_DONE ]; then
    echo "=== [$BK Phase 1B] 5 Frozen-P0 Related Works on QL + PEEP (GPU0 || GPU1) $(date -u) ==="
    CUDA_VISIBLE_DEVICES=0 bash -c "
      for m in GRUN LoReFT; do
        for b in quasileak peep; do
          $PY_MAIN -u scripts/w33_baselines.py --method \$m --base-ckpt P0 --model $BK --bench \$b --fold full --device cuda:0 || echo \"[FAIL \$(date -u)] $BK \${m}+P0 \$b\" >> $FAIL_LOG
        done
      done
    " >> runs/w33/logs/${BK}_rw_p0_qlpeep_gpu0.log 2>&1 &
    local P0=$!
    CUDA_VISIBLE_DEVICES=1 bash -c "
      for m in REPAIR CI-Steering PrivGate; do
        for b in quasileak peep; do
          $PY_MAIN -u scripts/w33_baselines.py --method \$m --base-ckpt P0 --model $BK --bench \$b --fold full --device cuda:0 || echo \"[FAIL \$(date -u)] $BK \${m}+P0 \$b\" >> $FAIL_LOG
        done
      done
    " >> runs/w33/logs/${BK}_rw_p0_qlpeep_gpu1.log 2>&1 &
    local P1=$!
    wait $P0 || true
    wait $P1 || true
    run_judge_and_report "${BK}_rw_p0_qlpeep"
    date -u > runs/w33/logs/W33_${TAG_UPPER}_RW_P0_QLPEEP_DONE
    echo "=== W33_${TAG_UPPER}_RW_P0_QLPEEP_DONE $(date -u) ==="
  fi

  # 2. All Clean Component Ablations (A2..A6) + Table 2B (M-Linear) + Table 3 Causal + Table 4 on QL + PEEP
  if [ ! -f runs/w33/logs/W33_${TAG_UPPER}_ABL_QLPEEP_DONE ]; then
    echo "=== [$BK Phase 2] Component Ablations + Table 2B + Table 3 + Table 4 on QL + PEEP $(date -u) ==="
    CUDA_VISIBLE_DEVICES=0 bash -c "
      for arm in A4 A2 A3; do
        for b in quasileak peep; do
          $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model $BK --bench \$b --arm \$arm --fold full --device cuda:0 || echo \"[FAIL \$(date -u)] $BK \$arm \$b\" >> $FAIL_LOG
        done
      done
      for b in quasileak peep; do
        $PY_MAIN -u scripts/w33_runner.py --mode decode_arm --model $BK --bench \$b --arm O --fold full \
          --diags bypass_mask,shuffle_mask_s31,shuffle_mask_s32,shuffle_mask_s33,explicit_hardmask,hard_latent --device cuda:0 || echo \"[FAIL \$(date -u)] $BK O_diag \$b\" >> $FAIL_LOG
      done
    " >> runs/w33/logs/${BK}_abl_qlpeep_gpu0.log 2>&1 &
    local P0=$!
    CUDA_VISIBLE_DEVICES=1 bash -c "
      for arm in A5 A6 M-Linear M-SignedKeep; do
        for b in quasileak peep; do
          $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model $BK --bench \$b --arm \$arm --fold full --device cuda:0 || echo \"[FAIL \$(date -u)] $BK \$arm \$b\" >> $FAIL_LOG
        done
      done
    " >> runs/w33/logs/${BK}_abl_qlpeep_gpu1.log 2>&1 &
    local P1=$!
    wait $P0 || true
    wait $P1 || true
    # A4 Table 3 causal diagnostics (now guaranteed A4 ckpt exists!)
    CUDA_VISIBLE_DEVICES=0 $PY_MAIN -u scripts/w33_runner.py --mode decode_arm --model $BK --bench quasileak --arm A4 --fold full --diags bypass_mask,shuffle_mask_s31 --device cuda:0 >> runs/w33/logs/${BK}_abl_qlpeep_gpu0.log 2>&1 &
    local D0=$!
    CUDA_VISIBLE_DEVICES=1 $PY_MAIN -u scripts/w33_runner.py --mode decode_arm --model $BK --bench peep --arm A4 --fold full --diags bypass_mask,shuffle_mask_s31 --device cuda:0 >> runs/w33/logs/${BK}_abl_qlpeep_gpu1.log 2>&1 &
    local D1=$!
    wait $D0 || true
    wait $D1 || true
    run_judge_and_report "${BK}_abl_qlpeep"
    date -u > runs/w33/logs/W33_${TAG_UPPER}_ABL_QLPEEP_DONE
    echo "=== W33_${TAG_UPPER}_ABL_QLPEEP_DONE $(date -u) ==="
  fi

  # 3. Expand ALL 7 Related Works to FULL 5-Fold OOF (Privasis-Zero + RedacBench, 2 GPUs parallel)
  if [ ! -f runs/w33/logs/W33_${TAG_UPPER}_RW_OOF_DONE ]; then
    echo "=== [$BK Phase 3] 7 Related Works Full 5-Fold OOF (PZ + RB) $(date -u) ==="
    for m in GRUN LoReFT LUNAR CI-Steering REPAIR PrivGate PROFIT; do
      echo "--- [$BK OOF RW] $m $(date -u) ---"
      CUDA_VISIBLE_DEVICES=0 bash -c "
        for b in privasis redacbench; do
          for f in 0 1 2; do
            $PY_MAIN -u scripts/w33_baselines.py --method $m --model $BK --bench \$b --fold \$f --device cuda:0 || echo \"[FAIL \$(date -u)] $BK $m \$b f\$f\" >> $FAIL_LOG
          done
        done
      " >> runs/w33/logs/${BK}_rwoof_${m}_gpu0.log 2>&1 &
      local P0=$!
      CUDA_VISIBLE_DEVICES=1 bash -c "
        for b in privasis redacbench; do
          for f in 3 4; do
            $PY_MAIN -u scripts/w33_baselines.py --method $m --model $BK --bench \$b --fold \$f --device cuda:0 || echo \"[FAIL \$(date -u)] $BK $m \$b f\$f\" >> $FAIL_LOG
          done
        done
      " >> runs/w33/logs/${BK}_rwoof_${m}_gpu1.log 2>&1 &
      local P1=$!
      wait $P0 || true
      wait $P1 || true
      run_judge_and_report "${BK}_rwoof_${m}"
    done
    date -u > runs/w33/logs/W33_${TAG_UPPER}_RW_OOF_DONE
    echo "=== W33_${TAG_UPPER}_RW_OOF_DONE $(date -u) ==="
  fi

  run_abl_oof_1gpu_backbone "$BK" "$TAG_UPPER"
}

# Helper: Expand ALL Component Ablations (A4, A2, A3, A5, A6) + Table 2B (M-Linear, M-SignedKeep) + O OOF diags + Seeds 43/44
run_abl_oof_1gpu_backbone() {
  local BK=$1
  local TAG_UPPER=$2
  if [ ! -f runs/w33/logs/W33_${TAG_UPPER}_ABL_OOF_DONE ]; then
    echo "=== [$BK Phase 4] Ablations + Table 2B Full 5-Fold OOF (PZ + RB) + O OOF diags + Seeds 43/44 $(date -u) ==="
    for arm in A4 A2 A3 A5 A6 M-Linear M-SignedKeep; do
      echo "--- [$BK OOF ABL] $arm $(date -u) ---"
      CUDA_VISIBLE_DEVICES=0 bash -c "
        for f in 0 1 2; do
          $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model $BK --bench privasis --arm $arm --fold \$f --device cuda:0 || echo \"[FAIL \$(date -u)] $BK $arm privasis f\$f\" >> $FAIL_LOG
        done
        for f in 0 1; do
          $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model $BK --bench redacbench --arm $arm --fold \$f --device cuda:0 || echo \"[FAIL \$(date -u)] $BK $arm redacbench f\$f\" >> $FAIL_LOG
        done
      " >> runs/w33/logs/${BK}_abloof_${arm}_gpu0.log 2>&1 &
      local P0=$!
      CUDA_VISIBLE_DEVICES=1 bash -c "
        for f in 3 4; do
          $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model $BK --bench privasis --arm $arm --fold \$f --device cuda:0 || echo \"[FAIL \$(date -u)] $BK $arm privasis f\$f\" >> $FAIL_LOG
        done
        for f in 2 3 4; do
          $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model $BK --bench redacbench --arm $arm --fold \$f --device cuda:0 || echo \"[FAIL \$(date -u)] $BK $arm redacbench f\$f\" >> $FAIL_LOG
        done
      " >> runs/w33/logs/${BK}_abloof_${arm}_gpu1.log 2>&1 &
      local P1=$!
      wait $P0 || true
      wait $P1 || true
      run_judge_and_report "${BK}_abloof_${arm}"
    done

    # O hard_latent + bypass + shuffle s31 on PZ/RB OOF + Robustness Seeds 43/44 (O, A4, GRUN on QL+PEEP)
    CUDA_VISIBLE_DEVICES=0 bash -c "
      for b in privasis redacbench; do
        for f in 0 1 2; do
          $PY_MAIN -u scripts/w33_runner.py --mode decode_arm --model $BK --bench \$b --arm O --fold \$f --diags hard_latent,bypass_mask,shuffle_mask_s31 --device cuda:0 || echo \"[FAIL \$(date -u)] $BK O_oofdiag \$b f\$f\" >> $FAIL_LOG
        done
      done
      for b in quasileak peep; do
        for arm in O A4; do
          $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model $BK --bench \$b --arm \$arm --fold full --seed 43 --device cuda:0 || echo \"[FAIL \$(date -u)] $BK \$arm \$b s43\" >> $FAIL_LOG
        done
        $PY_MAIN -u scripts/w33_baselines.py --method GRUN --model $BK --bench \$b --fold full --seed 43 --device cuda:0 || echo \"[FAIL \$(date -u)] $BK GRUN \$b s43\" >> $FAIL_LOG
      done
    " >> runs/w33/logs/${BK}_seeds_diag_gpu0.log 2>&1 &
    local S0=$!
    CUDA_VISIBLE_DEVICES=1 bash -c "
      for b in privasis redacbench; do
        for f in 3 4; do
          $PY_MAIN -u scripts/w33_runner.py --mode decode_arm --model $BK --bench \$b --arm O --fold \$f --diags hard_latent,bypass_mask,shuffle_mask_s31 --device cuda:0 || echo \"[FAIL \$(date -u)] $BK O_oofdiag \$b f\$f\" >> $FAIL_LOG
        done
      done
      for b in quasileak peep; do
        for arm in O A4; do
          $PY_MAIN -u scripts/w33_runner.py --mode train_and_decode --model $BK --bench \$b --arm \$arm --fold full --seed 44 --device cuda:0 || echo \"[FAIL \$(date -u)] $BK \$arm \$b s44\" >> $FAIL_LOG
        done
        $PY_MAIN -u scripts/w33_baselines.py --method GRUN --model $BK --bench \$b --fold full --seed 44 --device cuda:0 || echo \"[FAIL \$(date -u)] $BK GRUN \$b s44\" >> $FAIL_LOG
      done
    " >> runs/w33/logs/${BK}_seeds_diag_gpu1.log 2>&1 &
    local S1=$!
    wait $S0 || true
    wait $S1 || true
    run_judge_and_report "${BK}_abl_oof_complete"
    date -u > runs/w33/logs/W33_${TAG_UPPER}_ABL_OOF_DONE
    echo "=== W33_${TAG_UPPER}_ABL_OOF_DONE $(date -u) ==="
  fi
}

# ==============================================================================
# BLOCK 0A: Finish Qwen4-35B A1/P0 PEEP Controls (~already finishing judge!)
# ==============================================================================
if [ ! -f runs/w33/logs/W33_QWEN4_CTRL_PEEP_DONE ]; then
  echo "=== [Qwen4 Phase 0] Matched Controls A1 + P0 on PEEP (QL already reused from W28) $(date -u) ==="
  for arm in A1 P0; do
    run_safe $PY_Q4 -u scripts/w33_runner.py --mode train_and_decode --model qwen4_35b --bench peep --arm $arm --fold full --device cuda:0 \
      >> runs/w33/logs/qwen4_ctrl_peep.log 2>&1
  done
  run_judge_and_report "qwen4_ctrl_peep"
  date -u > runs/w33/logs/W33_QWEN4_CTRL_PEEP_DONE
  echo "=== W33_QWEN4_CTRL_PEEP_DONE $(date -u) ==="
fi

# ==============================================================================
# BLOCK 0B (USER TOP PRIORITY!): COMPLETE 100% 4/4 BENCHMARKS OF Llama-3.1-8B ABLATIONS (5-Fold OOF PZ + RB)
# ==============================================================================
run_abl_oof_1gpu_backbone "llama8b" "LLAMA8B"

# ==============================================================================
# BLOCK 0C (NEXT PRIORITY!): Qwen4-35B-A3B ON QL + PEEP (LUNAR/PROFIT + 5 Frozen-P0 RW -> Full Ablations)
# ==============================================================================

if [ ! -f runs/w33/logs/W33_QWEN4_RW_QLPEEP_DONE ]; then
  echo "=== [Qwen4 Phase 1] 7 Related Works on QL + PEEP (LUNAR, PROFIT + 5 Frozen-P0: GRUN+P0, LoReFT+P0, REPAIR+P0, CI-Steering+P0, PrivGate+P0) $(date -u) ==="
  for m in LUNAR PROFIT; do
    for b in quasileak peep; do
      run_safe $PY_Q4 -u scripts/w33_baselines.py --method $m --model qwen4_35b --bench $b --fold full --device cuda:0 \
        >> runs/w33/logs/qwen4_rw_qlpeep.log 2>&1
    done
  done
  for m in GRUN LoReFT; do
    for b in quasileak peep; do
      run_safe $PY_Q4 -u scripts/w33_baselines.py --method $m --base-ckpt P0 --model qwen4_35b --bench $b --fold full --device cuda:0 \
        >> runs/w33/logs/qwen4_rw_qlpeep.log 2>&1
    done
  done
  run_judge_and_report "qwen4_rw_part1"
  for m in REPAIR CI-Steering PrivGate; do
    for b in quasileak peep; do
      run_safe $PY_Q4 -u scripts/w33_baselines.py --method $m --base-ckpt P0 --model qwen4_35b --bench $b --fold full --device cuda:0 \
        >> runs/w33/logs/qwen4_rw_qlpeep.log 2>&1
    done
  done
  run_judge_and_report "qwen4_rw_qlpeep"
  date -u > runs/w33/logs/W33_QWEN4_RW_QLPEEP_DONE
  date -u > runs/w33/logs/W33_QWEN4_RW_P0_QLPEEP_DONE
  echo "=== W33_QWEN4_RW_QLPEEP_DONE $(date -u) ==="
fi

if [ ! -f runs/w33/logs/W33_QWEN4_ABL_QLPEEP_DONE ]; then
  echo "=== [Qwen4 Phase 2] Full Component Ablations (Table 2A/2B/3/4) on QL + PEEP $(date -u) ==="
  for arm in A4 A2 A3 A5 A6; do
    for b in quasileak peep; do
      run_safe $PY_Q4 -u scripts/w33_runner.py --mode train_and_decode --model qwen4_35b --bench $b --arm $arm --fold full --device cuda:0 \
        >> runs/w33/logs/qwen4_abl_qlpeep.log 2>&1
    done
  done
  run_judge_and_report "qwen4_abl_t2a"
  for arm in M-Linear M-SignedKeep; do
    for b in quasileak peep; do
      run_safe $PY_Q4 -u scripts/w33_runner.py --mode train_and_decode --model qwen4_35b --bench $b --arm $arm --fold full --device cuda:0 \
        >> runs/w33/logs/qwen4_abl_qlpeep.log 2>&1
    done
  done
  for b in quasileak peep; do
    run_safe $PY_Q4 -u scripts/w33_runner.py --mode decode_arm --model qwen4_35b --bench $b --arm O --fold full \
      --diags bypass_mask,shuffle_mask_s31,shuffle_mask_s32,shuffle_mask_s33,explicit_hardmask,hard_latent --device cuda:0 \
      >> runs/w33/logs/qwen4_abl_qlpeep.log 2>&1
    run_safe $PY_Q4 -u scripts/w33_runner.py --mode decode_arm --model qwen4_35b --bench $b --arm A4 --fold full \
      --diags bypass_mask,shuffle_mask_s31 --device cuda:0 \
      >> runs/w33/logs/qwen4_abl_qlpeep.log 2>&1
  done
  run_judge_and_report "qwen4_abl_qlpeep"
  date -u > runs/w33/logs/W33_QWEN4_ABL_QLPEEP_DONE
  date -u > runs/w33/logs/W33_QWEN4_QLPEEP_DONE
  echo "=== W33_QWEN4_ABL_QLPEEP_DONE $(date -u) ==="
fi

# ==============================================================================
# BLOCK 1: REMAINING Llama-3.1-8B (Phase 3/4 5-Fold OOF — Phase 1/1B/2 already DONE!)
# ==============================================================================
run_full_1gpu_backbone "llama8b" "LLAMA8B"

# ==============================================================================
# BLOCK 2: COMPLETE 100% OF Qwen3.5-9B (7 Related Works + Frozen-P0 + All Ablations + 4 Benchmarks)
# ==============================================================================
run_full_1gpu_backbone "qwen35_9b" "QWEN35"

# ==============================================================================
# BLOCK 3: REMAINING Qwen4-35B-A3B Full 5-Fold OOF (PZ + RB)
# ==============================================================================

if [ ! -f runs/w33/logs/W33_QWEN4_OOF_DONE ]; then
  echo "=== [Qwen4 Phase 2] Full 5-Fold OOF (O/A1/P0 -> 7 RW -> Ablations) $(date -u) ==="
  for arm in O A1 P0; do
    for b in privasis redacbench; do
      for f in 0 1 2 3 4; do
        run_safe $PY_Q4 -u scripts/w33_runner.py --mode train_and_decode --model qwen4_35b --bench $b --arm $arm --fold $f --device cuda:0 \
          >> runs/w33/logs/qwen4_oof_${arm}.log 2>&1
      done
    done
    run_judge_and_report "qwen4_oof_${arm}"
  done
  for m in GRUN LoReFT LUNAR CI-Steering REPAIR PrivGate PROFIT; do
    for b in privasis redacbench; do
      for f in 0 1 2 3 4; do
        run_safe $PY_Q4 -u scripts/w33_baselines.py --method $m --model qwen4_35b --bench $b --fold $f --device cuda:0 \
          >> runs/w33/logs/qwen4_oof_${m}.log 2>&1
      done
    done
    run_judge_and_report "qwen4_oof_${m}"
  done
  for arm in A4 A2 A3 A5 A6 M-Linear M-SignedKeep; do
    for b in privasis redacbench; do
      for f in 0 1 2 3 4; do
        run_safe $PY_Q4 -u scripts/w33_runner.py --mode train_and_decode --model qwen4_35b --bench $b --arm $arm --fold $f --device cuda:0 \
          >> runs/w33/logs/qwen4_oof_${arm}.log 2>&1
      done
    done
    run_judge_and_report "qwen4_oof_${arm}"
  done
  date -u > runs/w33/logs/W33_QWEN4_OOF_DONE
fi

date -u > runs/w33/logs/W33_ALL_COMPLETE
echo "=== W33_ALL_COMPLETE $(date -u) ==="
