#!/usr/bin/env bash
# The replay grid on the Thor: for each case, the four arms in order (exec_alone, planner_alone, coloc_process,
# coloc_mps), each cell under the shared GPU lock on its own, so other users can take the GPU between cells.
# A cell is skipped and logged when another user's compute process is on the GPU at its start.
#
# env: as run_replay.sh (source ~/thor_val/rcr/env.sh); RCR_LOCK, RCR_FRAMES
# usage: bash run_grid.sh OUT_DIR "ARM ..." CASE...
set -u
OUT=${1:?OUT}; ARMS=${2:?ARMS}; shift 2
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
for CASE in "$@"; do
  for ARM in $ARMS; do
    OTHERS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r p; do
      [ -n "$p" ] && [ "$(ps -o user= -p "$p" 2>/dev/null)" != "$USER" ] && echo "$p"; done)
    if [ -n "$OTHERS" ]; then
      echo "skip $CASE $ARM: other users' GPU processes $OTHERS $(date -Is)" | tee -a "$OUT/grid.log"
      continue
    fi
    echo "cell $CASE $ARM $(date -Is)" | tee -a "$OUT/grid.log"
    bash "$RCR_LOCK" bash "$HERE/run_replay.sh" "$OUT" "$ARM" "$RCR_FRAMES/$CASE.npz" "$RCR_FRAMES/$CASE.json" \
      >> "$OUT/grid.log" 2>&1
    echo "cell $CASE $ARM rc=$? $(date -Is)" | tee -a "$OUT/grid.log"
  done
done
