#!/bin/bash
# Thor ceilings (phase 1): DRAM bandwidth and tensor-core throughput, under the GPU lock.
# usage: bash run_ceilings.sh OUT_DIR
set -euo pipefail
source ~/thor_val/rcr/env.sh
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$1; mkdir -p "$OUT"
bash "$RCR_LOCK" bash -c "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > '$OUT/gpu_apps_before.csv' 2>&1; \
  cd '$HERE' && python ceilings.py '$OUT/ceilings.json' --repeats 5" > "$OUT/ceilings.log" 2>&1
