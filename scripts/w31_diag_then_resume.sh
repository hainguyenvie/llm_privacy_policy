#!/usr/bin/env bash
set -uo pipefail

cd /workspace/priv_aware_llm/w25_repo
PY=/workspace/priv_venv/bin/python
LOGDIR=runs/w31/logs
mkdir -p "$LOGDIR" runs/w31_diag
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
log() { echo "[W31 DIAG+RESUME $(ts)] $*" | tee -a "$LOGDIR/diag_resume_master.log"; }

log "START Phase 0: Mechanistic JEPA Diagnostic Pilot (D6 + A1-J_v2 on PEEP/RB/PZ + Policy-Switch Probe)"

# Wait briefly if any prior ad-hoc python probe is still releasing GPU 0
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q '[0-9]'; do
  log "Waiting 15s for GPU to clear..."
  sleep 15
done

# 1. D6 Held-out learnability probe (GPU 0, ~2.5 min)
log "Step 1: Running D6 held-out learnability probe..."
CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_jepa_diag_pilot.py --mode d6_probe --device cuda:0 > "$LOGDIR/diag_d6_probe.log" 2>&1 || log "WARN: d6_probe exited non-zero"

# 2. Train A1-J_v2 in parallel: GPU 0 = PEEP + RedacBench 5-fold (~30 min) || GPU 1 = Privasis-Zero 5-fold (~65 min)
log "Step 2: Training A1-J_v2 (GPU 0: PEEP + RedacBench 5-fold || GPU 1: Privasis-Zero 5-fold)..."
(
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_jepa_diag_pilot.py --mode train_v2 --bench peep --device cuda:0
  CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_jepa_diag_pilot.py --mode train_v2 --bench redacbench --device cuda:0
) > "$LOGDIR/diag_v2_peep_rb.log" 2>&1 &
P0=$!
CUDA_VISIBLE_DEVICES=1 $PY -u scripts/w31_jepa_diag_pilot.py --mode train_v2 --bench privasis --device cuda:0 > "$LOGDIR/diag_v2_pz.log" 2>&1 &
P1=$!
wait "$P0" || log "WARN: diag_v2_peep_rb exited non-zero"
wait "$P1" || log "WARN: diag_v2_pz exited non-zero"

# 3. Decode A1-J_v2 + Held-Out Policy-Switch Probe (GPU 0, ~20 min)
log "Step 3: Decoding A1-J_v2 & Held-Out Policy-Switch Probe..."
CUDA_VISIBLE_DEVICES=0 $PY -u scripts/w31_jepa_diag_pilot.py --mode decode_v2 > "$LOGDIR/diag_v2_decode.log" 2>&1 || log "WARN: decode_v2 exited non-zero"

# 4. Judge A1-J_v2 (OSS TP=2 + Gemma TP=1) & Write Diagnostic Report (~8 min)
log "Step 4: Judging A1-J_v2 & Writing jepa_diag_summary.md..."
NCCL_P2P_DISABLE=1 $PY -u scripts/w31_jepa_diag_pilot.py --mode judge_and_report > "$LOGDIR/diag_v2_judge.log" 2>&1 || log "WARN: judge_and_report exited non-zero"
touch "$LOGDIR/DIAG_PILOT_DONE_OK"
log "DIAGNOSTIC PILOT COMPLETE! Summary -> reports/week31_data/jepa_diag_summary.md"

# 5. Automatically resume Wave 2 (Qwen3.5-9B) -> Wave 3 (Qwen4-35B-A3B) so 2x L40S stay 100% productive!
log "RESUMING Wave 2 (Qwen3.5-9B) via scripts/w31_wave12_runner.sh (auto-skips all completed checkpoints)..."
if bash scripts/w31_wave12_runner.sh >> "$LOGDIR/wave12_stdout.log" 2>&1 && [ -f "$LOGDIR/WAVE12_DONE_OK" ]; then
  log "WAVE 1+2 COMPLETE (WAVE12_DONE_OK)! Launching Wave 3 (Qwen4-35B-A3B)..."
  if bash scripts/w31_wave3_qwen4_runner.sh >> "$LOGDIR/wave3_q4_stdout.log" 2>&1 && [ -f "$LOGDIR/WAVE3_QWEN4_DONE_OK" ]; then
    log "ALL 3 WAVES + DIAGNOSTIC PILOT 100% COMPLETE!"
    echo "DONE_OK $(ts)" > "$LOGDIR/W31_PIPELINE_TERMINATED"
    exit 0
  else
    log "ERROR: Wave 3 exited abnormally!"
    echo "DONE_FAIL_WAVE3 $(ts)" > "$LOGDIR/W31_PIPELINE_TERMINATED"
    exit 1
  fi
else
  log "ERROR: Wave 1+2 exited abnormally!"
  echo "DONE_FAIL_WAVE12 $(ts)" > "$LOGDIR/W31_PIPELINE_TERMINATED"
  exit 1
fi
