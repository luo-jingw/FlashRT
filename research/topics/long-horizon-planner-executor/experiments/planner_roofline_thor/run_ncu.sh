#!/bin/bash
# Phase 2: ncu counters for one planner call in the RoboCerebra replay (planner alone, deployment configuration).
# usage: bash run_ncu.sh OUT_DIR N_RECENT STAGE [COUNT] [CALL] [SKIP]
#   one cell per invocation, under the GPU lock (run_grid.sh). Within call CALL (default 10; planner_process.py's
#   cudaProfilerStart/Stop window) only kernels inside the NVTX range STAGE (prefill | decode) are profiled, the first
#   COUNT of them (default 420: about 16 of the 64 layers, every kernel name of a layer type included) after skipping
#   SKIP of them (default 0; a prompt prefilled in several chunks needs one capture per chunk, since each chunk has
#   its own row count and KV length, hence its own grids and bytes). kernel_table.py
#   scales the per-launch counters by the launch count nsys records for the whole call. ncu replays each kernel (graph
#   nodes individually), so its durations are not used for timing (nsys is). Output: OUT_DIR/ncu.csv (raw page).
set -euo pipefail
source ~/thor_val/rcr/env.sh
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$1; N=$2; STAGE=$3; COUNT=${4:-420}; CALL=${5:-10}; SKIP=${6:-0}
mkdir -p "$OUT"
export RCR_ENFORCE_FORMAT=1 RCR_PREFIX_REUSE=1 RCR_STREAM_DECISION=0 RCR_N_RECENT=$N RCR_PROFILE_CALLS=$CALL:1
export RCR_PLANNER_WRAP="ncu --profile-from-start off --nvtx --nvtx-include $STAGE/ -s $SKIP -c $COUNT --graph-profiling node --metrics $(paste -sd, "$HERE/ncu_metrics.txt") -f -o $OUT/planner"
bash "$RCR_CODE/run_grid.sh" "$OUT" planner_alone Memory_Exploration_case1
ncu --import "$OUT/planner.ncu-rep" --csv --page raw --print-nvtx-rename none > "$OUT/ncu.csv" 2> "$OUT/ncu_export.err" || \
  ncu --import "$OUT/planner.ncu-rep" --csv --page raw > "$OUT/ncu.csv"
echo "rows $(wc -l < "$OUT/ncu.csv")"
