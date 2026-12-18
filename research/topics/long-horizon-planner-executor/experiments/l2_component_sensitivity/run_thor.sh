#!/bin/bash
# Planner prefill per-component time alone and beside an L2-resident (4 MB) or a DRAM-streaming (4 GB) copy
# co-runner, and beside a sleep kernel holding the same blocks (SM residency without memory traffic); the alone
# cell is repeated to bracket drift. Each cell takes the GPU lock on its own.
# usage: bash run_thor.sh OUT_DIR
set -u
OUT=${1:?OUT}; mkdir -p "$OUT"; source ~/thor_val/rcr/env.sh
HERE=$(cd "$(dirname "$0")" && pwd)
{ echo "clocks: cpu0 $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) gpc $(cat /sys/class/devfreq/gpu-gpc-0/min_freq)"; date -Is; } > "$OUT/state.log"
for c in alone:none l2res:l2res dram:dram alone2:none smhold:smhold alone3:none; do
  n=${c%%:*}; co=${c#*:}
  [ -s "$OUT/$n/Memory_Exploration_case1/planner_alone/planner.sqlite" ] && continue
  echo "cell $n $(date -Is) others: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')" >> "$OUT/state.log"
  bash "$RCR_LOCK" bash "$HERE/cell.sh" "$OUT/$n" "$co" >> "$OUT/state.log" 2>&1
done
date -Is >> "$OUT/state.log"; echo DONE >> "$OUT/state.log"
