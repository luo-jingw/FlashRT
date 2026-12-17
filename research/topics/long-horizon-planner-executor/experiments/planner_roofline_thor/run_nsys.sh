#!/bin/bash
# Phase 2: nsys times for the same planner call that run_ncu.sh counts (planner alone, deployment configuration).
# usage: bash run_nsys.sh OUT_DIR N_RECENT [CALL] [FR_DIR]
# FR_DIR: a flash_rt tree placed first on PYTHONPATH (rebuilt kernels); default: env.sh order.
# Output: OUT_DIR/Memory_Exploration_case1/planner_alone/planner.sqlite
set -euo pipefail
source ~/thor_val/rcr/env.sh
OUT=$1; N=$2; CALL=${3:-10}; FR_DIR=${4:-}
if [ -n "$FR_DIR" ]; then export PYTHONPATH=$FR_DIR:$PYTHONPATH; fi
mkdir -p "$OUT"
export RCR_ENFORCE_FORMAT=1 RCR_PREFIX_REUSE=1 RCR_STREAM_DECISION=0 RCR_N_RECENT=$N RCR_PROFILE_CALLS=$CALL:1
unset RCR_PLANNER_WRAP
bash "$RCR_CODE/run_grid.sh" "$OUT" planner_alone Memory_Exploration_case1
R=$OUT/Memory_Exploration_case1/planner_alone
nsys export --type sqlite --force-overwrite true -o "$R/planner.sqlite" "$R/planner.nsys-rep" > /dev/null
echo "sqlite $R/planner.sqlite"
