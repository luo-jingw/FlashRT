#!/bin/bash
# Executor L2 exposure on Thor: (1) ncu of one steady-state tick alone (L2 hit rate, sysmem sectors, duration per
# kernel); (2) nsys of 20 ticks alone, beside an L2-resident copy co-runner (4 MB) and beside a DRAM-streaming copy
# co-runner (4 GB). The executor runs as an MPS client without an SM limit, as in the replay (an active-thread limit
# makes pi0.5 fault, ISSUE-130); the copy co-runners use 10 blocks, so at most 10 SMs. The ncu step is skipped when
# its CSV exists.
# usage: BUILD_DIR=<gpu-util-interference/build> bash run_exec_l2.sh OUT_DIR
set -u
OUT=${1:?OUT}; B=${BUILD_DIR:?}; mkdir -p "$OUT"
source ~/thor_val/rcr/env.sh
others() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read -r p; do [ -n "$p" ] && [ "$(ps -o user= -p "$p")" != "$USER" ] && echo "$p"; done; }
until [ -z "$(others)" ]; do sleep 60; done
HERE="$(cd "$(dirname "$0")" && pwd)"; RR=$RCR_CODE; F=$RCR_FRAMES/Memory_Exploration_case1
cd "$RR"
export RCR_EXECUTOR=pi05 PYTHONPATH="$PYTHONPATH:$RR" FLASHRT_PI05_STATE_PROMPT_MODE=fixed
{ echo "clocks: cpu0 $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) gpc $(cat /sys/class/devfreq/gpu-gpc-0/min_freq)"; date -Is; } > "$OUT/state.log"
M="gpu__time_duration.sum,lts__t_sector_hit_rate.pct,lts__t_sectors_srcunit_tex_op_read.sum,lts__d_sectors_fill_sysmem.sum,lts__t_sectors_op_write.sum"
[ -s "$OUT/ncu_alone.csv" ] || ncu --profile-from-start off --cache-control none --clock-control none --graph-profiling node --metrics $M \
    --csv --page raw python "$HERE/exec_ticks.py" $F.npz $F.json 12 1 > "$OUT/ncu_alone.csv" 2> "$OUT/ncu_alone.err"
export CUDA_MPS_PIPE_DIRECTORY=$(mktemp -d /tmp/exl2.XXXX) CUDA_MPS_LOG_DIRECTORY=$OUT/mpslog; mkdir -p "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d; sleep 1
run_nsys() { nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=stop -f true -o "$OUT/$1" python "$HERE/exec_ticks.py" $F.npz $F.json 32 20 > "$OUT/$1.log" 2>&1; }
run_nsys exec_alone
CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 "$B/l2_cache" 1 10 768 200000 4194304 > "$OUT/corun_l2.log" 2>&1 & CP=$!
sleep 3; run_nsys exec_corun_l2res; kill $CP 2>/dev/null; wait $CP 2>/dev/null
# a fresh MPS daemon: a client started right after killing a running one on the same daemon hits a fatal GPU error
echo quit | nvidia-cuda-mps-control; sleep 2
export CUDA_MPS_PIPE_DIRECTORY=$(mktemp -d /tmp/exl2.XXXX); nvidia-cuda-mps-control -d; sleep 1
CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 "$B/mem_bw" 1 10 768 2000 4294967296 > "$OUT/corun_dram.log" 2>&1 & CP=$!
sleep 10; run_nsys exec_corun_dram; kill $CP 2>/dev/null; wait $CP 2>/dev/null
echo quit | nvidia-cuda-mps-control
for r in exec_alone exec_corun_l2res exec_corun_dram; do nsys export --type sqlite -f true -o "$OUT/$r.sqlite" "$OUT/$r.nsys-rep" > /dev/null 2>&1; done
echo DONE >> "$OUT/state.log"
