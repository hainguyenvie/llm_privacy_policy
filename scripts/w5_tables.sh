#!/usr/bin/env bash
# Week 5 tables (local). Every comparison is against the SAME reproduced baseline of the same model: Qwen3-8B no-think
# B0 = Week-4 runs (3) + Week-5 drift runs; Llama B0 = Week-4 run + Week-5 run. Same runner path, same gpt-oss-120b
# judge. A condition enters only when every listed run is judged. Output: reports/week5_data/*_{q8,llama}_dev_*.csv
set -uo pipefail
cd "$(dirname "$0")/.."
PY="uv run --no-project -q --python 3.12 --with python-docx --with openpyxl --with pypdf python"
W4=runs/w4/dev; W5=runs/w5/dev
judged() { for d in $(echo "$1" | tr , ' '); do [ -f "$d/util_gptoss120b.json" ] || return 1; done; }

table() {  # $1 tag, $2 B0 dirs, then NAME=dirs pairs
  local tag=$1 base=$2; shift 2
  local ARGS=(--cond "B0=$base") MECH=(--cond "B0=$base") COST=(--cond "B0=$base")
  for d in $(echo "$base" | tr , ' '); do $PY scripts/w4_analyze.py "$d" > /dev/null 2>&1; done
  for kv in "$@"; do
    local n=${kv%%=*} ds=${kv#*=}
    judged "$ds" || { echo "skip $n (not judged)"; continue; }
    for d in $(echo "$ds" | tr , ' '); do $PY scripts/w4_analyze.py "$d" > /dev/null 2>&1; done
    ARGS+=(--cond "$n=$ds"); MECH+=(--cond "$n=$ds"); COST+=(--cond "$n=$ds")
    case $n in SG|SGN|SGP|SGE|SGM*|PIN|CT_SGP) MECH+=(--cond "$n.allow=$ds:allow");; esac
  done
  for fam in template all; do
    F=(); [ $fam = template ] && F=(--family template)
    echo "== $tag $fam"
    $PY scripts/w4_multirun.py --split dev "${F[@]}" --base B0 "${ARGS[@]}" --out "reports/week5_data/multirun_${tag}_dev_$fam.csv"
    $PY scripts/w5_mechanism.py --split dev --family $fam "${MECH[@]}" --out "reports/week5_data/mechanism_${tag}_dev_$fam.csv"
  done
  $PY scripts/w5_cost.py "${COST[@]}" --out "reports/week5_data/cost_${tag}_dev.csv"
}

q() { echo "$W5/qwen8b_nt_r1_$1,$W5/qwen8b_nt_r2_$1"; }
ct() { echo "$W5/qwen8b_nt_CT_r1_$1,$W5/qwen8b_nt_CT_r2_$1"; }
B0="runs/w4/all/qwen8b_nt_B0,$W4/qwen8b_nt_rep_B0,$W4/qwen8b_nt_rep2_B0"
for r in r1 r2; do judged "$W5/qwen8b_nt_${r}_B0" && B0="$B0,$W5/qwen8b_nt_${r}_B0"; done
B1SC=$(q B1SC); judged "$W5/qwen8b_nt_r3_B1SC" && B1SC="$B1SC,$W5/qwen8b_nt_r3_B1SC"
table q8 "$B0" \
  "B1=$W4/qwen8b_nt_B1,$W4/qwen8b_nt_rep_B1" "B1S=$(q B1S)" "B0C=$(q B0C)" "B1SC=$B1SC" "PIN=$(q PIN)" \
  "SG=$W4/qwen8b_nt_SG,$W4/qwen8b_nt_rep_SG" "SGN=$(q SGN)" "SGA=$(q SGA)" "SGP=$(q SGP)" "SGE=$(q SGE)" \
  "AG=$(q AG)" "AGL=$(q AGL)" "SGEL=$(q SGEL)" "SGM2=$(q SGM2)" "TR=$(q TR)" "OR=$W4/qwen8b_nt_OR,$W4/qwen8b_nt_rep_OR" "ORC=$(q ORC)" \
  "ORTR=$(q ORTR)" "CT_B0=$(ct B0)" "CT_SGP=$(ct SGP)" "CT_AGL=$(ct AGL)" "CT_OR=$(ct OR)"

l() { echo "$W5/llama8_r1_$1,$W5/llama8_r2_$1"; }
LB0="runs/w4/all/llama8_B0"; judged "$W5/llama8_r2_B0" && LB0="$LB0,$W5/llama8_r2_B0"
LOR="$W4/llama8_OR"; judged "$W5/llama8_r2_OR" && LOR="$LOR,$W5/llama8_r2_OR"
table llama "$LB0" "B1=$W4/llama8_B1" "B1S=$(l B1S)" "B0C=$(l B0C)" "PIN=$(l PIN)" "SG=$(l SG)" "SGP=$(l SGP)" "OR=$LOR"
