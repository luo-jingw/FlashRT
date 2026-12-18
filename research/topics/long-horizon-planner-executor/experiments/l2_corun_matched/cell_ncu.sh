#!/bin/bash
# One ncu cell: planner call 10 prefill, single-pass metric set, warm (--cache-control none), either the planner
# alone or beside the executor with the two CUDA contexts time-sliced (coloc_process, no MPS). Run under the GPU lock.
# usage: bash cell_ncu.sh OUT_DIR planner_alone|coloc_process
set -u
OUT=${1:?OUT}; ARM=${2:?ARM}; HERE=$(cd "$(dirname "$0")" && pwd)
source ~/thor_val/rcr/env.sh; mkdir -p "$OUT"
M1=$(paste -sd, "$HERE/../l2_hit_profile/metrics_1pass.txt")
export RCR_ENFORCE_FORMAT=1 RCR_PREFIX_REUSE=1 RCR_STREAM_DECISION=0 RCR_N_RECENT=8 RCR_PROFILE_CALLS=10:1 RCR_EXECUTOR=pi05
export RCR_PLANNER_WRAP="ncu --profile-from-start off --nvtx --nvtx-include prefill/ -c 4000 --cache-control none --clock-control none --graph-profiling node --metrics $M1 -f -o $OUT/planner"
bash "$RCR_CODE/run_replay.sh" "$OUT" "$ARM" "$RCR_FRAMES/Memory_Exploration_case1.npz" "$RCR_FRAMES/Memory_Exploration_case1.json" > "$OUT/replay.log" 2>&1
echo "replay rc=$?" >> "$OUT/replay.log"
ncu --import "$OUT/planner.ncu-rep" --csv --page raw > "$OUT/ncu.csv" 2> "$OUT/export.err"; echo "$ARM rows $(wc -l < "$OUT/ncu.csv")"
