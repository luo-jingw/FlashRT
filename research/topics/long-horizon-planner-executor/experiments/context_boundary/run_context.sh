#!/bin/bash
# Context-length sweep beside the executor: for each "N_RECENT MAX_IMAGE_TOKENS MAX_SEQ", one coloc_mps_prio_green8
# cell (robocerebra_replay/run_grid.sh) in OUT/nNN, grid1209dec environment.
# usage: bash run_context.sh OUT "N MIT SEQ;..."
set -u
source ~/thor_val/rcr/env.sh
OUT=${1:?OUT}; LIST=${2:?LIST}
export RCR_ENFORCE_FORMAT=1 RCR_PREFIX_REUSE=1 RCR_STREAM_DECISION=1
IFS=";" read -ra CELLS <<< "$LIST"
for C in "${CELLS[@]}"; do
  set -- $C
  echo "length n=$1 max_image_tokens=$2 max_seq=$3 $(date -Is)" >> "$OUT.log"
  RCR_N_RECENT=$1 RCR_MAX_IMAGE_TOKENS=$2 RCR_MAX_SEQ=$3 \
    bash "$RCR_CODE/run_grid.sh" "$OUT/n$1" coloc_mps_prio_green8 Memory_Exploration_case1 >> "$OUT.log" 2>&1
done
echo ALLDONE >> "$OUT.log"
