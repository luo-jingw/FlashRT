#!/bin/bash
# One executor cell: a private MPS daemon, an optional residency-matched co-runner, and pi0.5 (exec_ticks.py, 32
# ticks, nsys captures 20) as an MPS client without limits. Run under the GPU lock.
# usage: bash cell_exec.sh OUT_DIR none|sleep|l2|dram
set -u
OUT=${1:?OUT}; MODE=${2:?MODE}; HERE=$(cd "$(dirname "$0")" && pwd)
source ~/thor_val/rcr/env.sh; mkdir -p "$OUT"
source "$HERE/corun_lib.sh"
mps_start "$OUT"; corun_start "$OUT" "$MODE"
F=$RCR_FRAMES/Memory_Exploration_case1
( cd "$RCR_CODE" && export RCR_EXECUTOR=pi05 PYTHONPATH="$PYTHONPATH:$RCR_CODE" FLASHRT_PI05_STATE_PROMPT_MODE=fixed
  nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -f true \
    -o "$OUT/exec" python "$HERE/../l2_interference_repro/exec_ticks.py" $F.npz $F.json 32 20 ) > "$OUT/exec.log" 2>&1
echo "exec rc=$?" >> "$OUT/exec.log"
corun_stop; mps_stop
nsys export --type sqlite -f true -o "$OUT/exec.sqlite" "$OUT/exec.nsys-rep" > /dev/null 2>&1
