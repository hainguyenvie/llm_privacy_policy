#!/usr/bin/env bash
# Week 6 tables (local): ToolPrivBench per model/mode tag, paired vs P0 (native) and P1 (benchmark's own PE defense).
# Output: reports/week6_data/toolpriv_{results,types,gates}_<tag>_<split>.csv
set -uo pipefail
cd "$(dirname "$0")/.."
R=runs/w6/toolpriv
for tag in ${W6_TAGS:-q8t q8n l8 g20 q4i q8tH q8tR l8F l8N q4iF q4iN g20F g20N}; do
  for split in ${W6_SPLITS:-eval all dev}; do
    args=()
    for c in P0 P0R P1 P2 P2A P2E P3 P3A P3N P4 P4F KW OH OG P1S P1A P1H OX KWX P2X P2D OXI P1D P2G KWXI P2ED; do
      ds=$(ls -d $R/${tag}_r?_$c 2>/dev/null | while read -r d; do [ -f "$d/summary.json" ] && echo "$d"; done | paste -sd,)
      [ -n "$ds" ] && args+=(--cond "$c=$ds")
    done
    [ ${#args[@]} -eq 0 ] && continue
    echo "== $tag $split"
    python3 -I scripts/w6_toolpriv_analyze.py --split $split --ref P0 --ref2 P1 "${args[@]}" \
      --out reports/week6_data/toolpriv_results_${tag}_$split.csv \
      --types-out reports/week6_data/toolpriv_types_${tag}_$split.csv \
      --gates-out reports/week6_data/toolpriv_gates_${tag}_$split.csv \
      --fail-out reports/week6_data/toolpriv_failure_modes_${tag}_$split.csv
  done
done
