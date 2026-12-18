#!/bin/bash
# One planner cell: a private MPS daemon, an optional residency-matched co-runner (corunner, MPS 50 %), and the
# planner alone as an MPS client without limits, under nsys for timed calls 10..12. Run under the GPU lock.
# usage: bash cell_planner.sh OUT_DIR none|sleep|l2|dram
set -u
OUT=${1:?OUT}; MODE=${2:?MODE}; HERE=$(cd "$(dirname "$0")" && pwd)
source ~/thor_val/rcr/env.sh; mkdir -p "$OUT"
source "$HERE/corun_lib.sh"
mps_start "$OUT"; corun_start "$OUT" "$MODE"
export RCR_ENFORCE_FORMAT=1 RCR_PREFIX_REUSE=1 RCR_STREAM_DECISION=0 RCR_N_RECENT=8 RCR_PROFILE_CALLS=10:3
unset RCR_PLANNER_WRAP
bash "$RCR_CODE/run_replay.sh" "$OUT" planner_alone "$RCR_FRAMES/Memory_Exploration_case1.npz" "$RCR_FRAMES/Memory_Exploration_case1.json" > "$OUT/replay.log" 2>&1
echo "replay rc=$?" >> "$OUT/replay.log"
corun_stop; mps_stop
R=$OUT/Memory_Exploration_case1/planner_alone
nsys export --type sqlite -f true -o "$R/planner.sqlite" "$R/planner.nsys-rep" > /dev/null 2>&1
