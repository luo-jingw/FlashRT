#!/bin/bash
# Residency-matched co-runner cells (A: planner prefill and executor tick beside none / sleep / l2 / dram, none
# repeated last) and the ncu cells (B: planner prefill DRAM fill alone and time-sliced beside the executor). Each cell
# takes the GPU lock on its own; a finished cell is skipped.
# usage: bash run_thor.sh OUT_DIR
set -u
OUT=${1:?OUT}; mkdir -p "$OUT"; source ~/thor_val/rcr/env.sh
HERE=$(cd "$(dirname "$0")" && pwd)
{ echo "clocks: cpu0 $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) gpc $(cat /sys/class/devfreq/gpu-gpc-0/min_freq)"; date -Is; md5sum "$HERE"/*.sh "$HERE"/corunner.cu; } > "$OUT/state.log"
others() { echo "others: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"; }
for cm in none:none sleep:sleep l2:l2 dram:dram none2:none; do c=${cm%%:*}
  [ -s "$OUT/P_$c/Memory_Exploration_case1/planner_alone/planner.sqlite" ] && continue
  echo "cell P_$c $(date -Is) $(others)" >> "$OUT/state.log"
  bash "$RCR_LOCK" bash "$HERE/cell_planner.sh" "$OUT/P_$c" "${cm#*:}" >> "$OUT/state.log" 2>&1
done
for cm in none:none sleep:sleep l2:l2 dram:dram none2:none; do c=${cm%%:*}
  [ -s "$OUT/E_$c/exec.sqlite" ] && continue
  echo "cell E_$c $(date -Is) $(others)" >> "$OUT/state.log"
  bash "$RCR_LOCK" bash "$HERE/cell_exec.sh" "$OUT/E_$c" "${cm#*:}" >> "$OUT/state.log" 2>&1
done
for a in planner_alone coloc_process; do
  [ -s "$OUT/B_$a/ncu.csv" ] && continue
  echo "cell B_$a $(date -Is) $(others)" >> "$OUT/state.log"
  bash "$RCR_LOCK" bash "$HERE/cell_ncu.sh" "$OUT/B_$a" "$a" >> "$OUT/state.log" 2>&1
done
date -Is >> "$OUT/state.log"; echo DONE >> "$OUT/state.log"
