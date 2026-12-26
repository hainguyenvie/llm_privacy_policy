#!/usr/bin/env bash
# Week 32 — Resumable Autonomous Master Pipeline for Locked Champion (LMC-Margin)
#   Runs Wave 4 (Champion QL + R1-CB + R1-HardMask)
#     -> Wave 5 (Full Ablations: noTrans + noDeltaK across all 4 benchmarks)
#     -> Wave 6 (Full 5-Fold OOF: PZ f1..f4 -> n=300, RB f1..f4 -> n=514 + 2,000-Bootstrap CIs)
#   Every stage skips completed artifacts automatically!
set -euo pipefail

REPO="${REPO:-/workspace/priv_aware_llm/w25_repo}"
LOGDIR="$REPO/runs/w32_lmc/logs"
mkdir -p "$LOGDIR"
cd "$REPO"

echo "[AUTONOMOUS $(date -u +%FT%TZ)] Waiting for W32_LMC_V3_GATE_DONE before starting Wave 4 -> 5 -> 6..."
while [[ ! -f "$LOGDIR/W32_LMC_V3_GATE_DONE" ]]; do
  sleep 10
done
echo "[AUTONOMOUS $(date -u +%FT%TZ)] V3 Gate complete! Launching Wave 4 -> Wave 5 -> Wave 6..."

if [[ ! -f "$LOGDIR/W32_LMC_WAVE4_DONE" ]]; then
  bash scripts/w32_lmc_wave4_runner.sh
fi

if [[ ! -f "$LOGDIR/W32_LMC_WAVE5_DONE" ]]; then
  bash scripts/w32_lmc_wave5_ablations.sh
fi

if [[ ! -f "$LOGDIR/W32_LMC_WAVE6_DONE" ]]; then
  bash scripts/w32_lmc_wave6_oof.sh
fi

date -u +%FT%TZ > "$LOGDIR/W32_LMC_ALL_WAVES_DONE"
echo "[AUTONOMOUS $(date -u +%FT%TZ)] ALL WAVES (4, 5, 6) COMPLETE!"
