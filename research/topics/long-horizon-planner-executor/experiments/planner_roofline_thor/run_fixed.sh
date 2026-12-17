#!/bin/bash
# Fixed-time planner calls (fixed_calls.py) with the replay's deployment settings, for one kernel build.
# usage: bash run_fixed.sh OUT_JSONL N_RECENT FR_DIR [DT_S]
# FR_DIR: flash_rt tree placed first on PYTHONPATH (the build under test).
set -euo pipefail
source ~/thor_val/rcr/env.sh
OUT=$1; N=$2; FR_DIR=$3; DT=${4:-10}
HERE="$(cd "$(dirname "$0")" && pwd)"
export FLASHRT_PI05_STATE_PROMPT_MODE=fixed FLASHRT_QWEN36_THOR_LIN_PREFILL=parent \
  FLASHRT_QWEN36_TQ_PREFILL_GDN_BACKEND=wy_lt
export RCR_ENFORCE_FORMAT=1 RCR_PREFIX_REUSE=1 RCR_N_RECENT=$N
export PYTHONPATH=$PLANNER_PYDEPS:$FR_DIR:$PYTHONPATH
bash "$RCR_LOCK" python "$HERE/fixed_calls.py" "$RCR_FRAMES/Memory_Exploration_case1.npz" \
  "$RCR_FRAMES/Memory_Exploration_case1.json" "$DT" "$OUT"
