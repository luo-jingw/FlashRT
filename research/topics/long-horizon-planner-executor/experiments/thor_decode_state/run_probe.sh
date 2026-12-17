#!/bin/bash
# State probe under the GPU lock with tegrastats beside it.
# usage: bash run_probe.sh OUT_DIR DURATION_S
set -euo pipefail
source ~/thor_val/rcr/env.sh
OUT=$1; DUR=$2
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
LIB=$HOME/thor_val/rcr/opt/gemm_sweep/libfp4_sweep.so
bash "$RCR_LOCK" bash -c "tegrastats --interval 500 --logfile '$OUT/tegrastats.log' & TS=\$!; \
  python '$HERE/state_probe.py' '$LIB' $DUR '$OUT/probe.jsonl'; kill \$TS"
