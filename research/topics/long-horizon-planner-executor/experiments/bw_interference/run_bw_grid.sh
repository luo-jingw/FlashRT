#!/usr/bin/env bash
# The grid: no hog, then SM share {10, 100} x duty {0.25, 0.5, 1.0}, the no-hog cell repeated last to bracket drift; each cell under the GPU lock on its own; a cell
# is skipped and logged when another user's compute process is on the GPU at its start.
# CELLS (optional) replaces the cell list: "PCT DUTY MODE [GREEN_SMS];..."
# usage: bash run_bw_grid.sh OUT_DIR CASE
set -u
OUT=${1:?OUT}; CASE=${2:?CASE}
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"; N=0
CELLS=${CELLS:-"100 0 copy;10 0.25 copy;10 0.5 copy;10 1.0 copy;100 0.25 copy;100 0.5 copy;100 1.0 copy;100 0 copy"}
IFS=";" read -ra LIST <<< "$CELLS"
for CELL in "${LIST[@]}"; do
  set -- $CELL
  OTHERS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r p; do
    [ -n "$p" ] && [ "$(ps -o user= -p "$p" 2>/dev/null)" != "$USER" ] && echo "$p"; done)
  if [ -n "$OTHERS" ]; then echo "skip pct=$1 duty=$2: others $OTHERS $(date -Is)" | tee -a "$OUT/grid.log"; continue; fi
  echo "cell pct=$1 duty=$2 mode=$3 $(date -Is)" | tee -a "$OUT/grid.log"
  HOG_MODE=$3 GREEN_SMS=${4:-0} bash "$RCR_LOCK" bash "$HERE/run_bw_cell.sh" "$OUT/r$((++N))" "$1" "$2" "$RCR_FRAMES/$CASE.npz" "$RCR_FRAMES/$CASE.json" \
    >> "$OUT/grid.log" 2>&1
  echo "cell pct=$1 duty=$2 rc=$? $(date -Is)" | tee -a "$OUT/grid.log"
done
