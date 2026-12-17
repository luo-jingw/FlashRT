#!/bin/bash
# clock_probe.py under ncu (clocks not controlled), profiling only the NVTX "sample" launches, with tegrastats.
# usage: bash run_clock_probe.sh OUT_DIR DURATION_S SAMPLE_S
set -euo pipefail
source ~/thor_val/rcr/env.sh
OUT=$1; DUR=$2; SAMPLE=$3
HERE="$(cd "$(dirname "$0")" && pwd)"
NCU=/opt/nvidia/nsight-compute/2025.3.0/ncu
LIB=$HOME/thor_val/rcr/opt/gemm_sweep/libfp4_sweep.so
METRICS=gpu__time_duration.sum,gpc__cycles_elapsed.avg.per_second,sm__cycles_elapsed.avg.per_second,lts__cycles_elapsed.avg.per_second,mcc__cycles_elapsed.avg.per_second,sys__cycles_elapsed.avg.per_second,fe__cycles_elapsed.avg.per_second,gpu__cycles_elapsed.avg.per_second,lts__d_sectors_fill_sysmem.sum
mkdir -p "$OUT"
bash "$RCR_LOCK" bash -c "tegrastats --interval 1000 --logfile '$OUT/tegrastats.log' & TS=\$!; \
  $NCU --clock-control none --nvtx --nvtx-include 'sample/' --metrics $METRICS --csv --log-file '$OUT/ncu.csv' \
    python '$HERE/clock_probe.py' '$LIB' $DUR $SAMPLE '$OUT/probe.jsonl'; kill \$TS"
