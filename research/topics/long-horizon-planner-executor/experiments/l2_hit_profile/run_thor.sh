#!/bin/bash
# L2 read hit/miss per kernel on Thor: planner prefill and decode (RoboCerebra replay, call 10, planner alone) and one
# executor tick (pi0.5, alone). Each cell is one ncu capture under the GPU lock (run_grid.sh takes it for the planner
# cells); a cell whose CSV exists is skipped.
#   P8w   prefill, 8 recent frames, warm L2 (--cache-control none), all prefill kernels
#   P8c   same, cold L2 (--cache-control all: L2 flushed before every kernel)
#   D8w   decode, 8 recent frames, warm, first 420 kernels
#   P32w  prefill, 32 recent frames, warm, first 420 kernels (about 16 layers)
#   E1w   executor, one steady-state tick, warm
# usage: bash run_thor.sh OUT_DIR
set -u
OUT=${1:?OUT}; mkdir -p "$OUT"
source ~/thor_val/rcr/env.sh
HERE=$(cd "$(dirname "$0")" && pwd); M=$(paste -sd, "$HERE/metrics.txt"); M1=$(paste -sd, "$HERE/metrics_1pass.txt")
{ echo "clocks: cpu0 $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) gpc $(cat /sys/class/devfreq/gpu-gpc-0/min_freq)"; date -Is
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader; } > "$OUT/state.log"
planner_cell() {  # name n_recent stage count cache_control [metric_set]
  local C=$OUT/$1; [ -s "$C/ncu.csv" ] && return; mkdir -p "$C"; local MS=${6:-$M}
  ( export RCR_ENFORCE_FORMAT=1 RCR_PREFIX_REUSE=1 RCR_STREAM_DECISION=0 RCR_N_RECENT=$2 RCR_PROFILE_CALLS=10:1
    export RCR_PLANNER_WRAP="ncu --profile-from-start off --nvtx --nvtx-include $3/ -c $4 --cache-control $5 --clock-control none --graph-profiling node --metrics $MS -f -o $C/planner"
    bash "$RCR_CODE/run_grid.sh" "$C" planner_alone Memory_Exploration_case1 > "$C/run.log" 2>&1 )
  ncu --import "$C/planner.ncu-rep" --csv --page raw > "$C/ncu.csv" 2> "$C/export.err"; echo "$1 rows $(wc -l < "$C/ncu.csv")"
}
planner_cell P8w 8 prefill 4000 none
planner_cell P8c 8 prefill 4000 all
planner_cell D8w 8 decode 420 none
planner_cell P32w 32 prefill 420 none
C=$OUT/E1w; mkdir -p "$C"; F=$RCR_FRAMES/Memory_Exploration_case1
[ -s "$C/ncu.csv" ] || ( cd "$RCR_CODE" && export RCR_EXECUTOR=pi05 PYTHONPATH="$PYTHONPATH:$RCR_CODE" FLASHRT_PI05_STATE_PROMPT_MODE=fixed
  bash "$RCR_LOCK" ncu --profile-from-start off --cache-control none --clock-control none --graph-profiling node --metrics $M \
    --csv --page raw python "$HERE/../l2_interference_repro/exec_ticks.py" $F.npz $F.json 12 1 > "$C/ncu.csv" 2> "$C/ncu.err" )
echo "E1w rows $(wc -l < "$C/ncu.csv")"; date -Is >> "$OUT/state.log"
C=$OUT/E1a; mkdir -p "$C"  # same tick under application replay: every pass sees the natural L2 state
[ -s "$C/ncu.csv" ] || ( cd "$RCR_CODE" && export RCR_EXECUTOR=pi05 PYTHONPATH="$PYTHONPATH:$RCR_CODE" FLASHRT_PI05_STATE_PROMPT_MODE=fixed
  bash "$RCR_LOCK" ncu --replay-mode application --profile-from-start off --cache-control none --clock-control none --graph-profiling node --metrics $M \
    --csv --page raw python "$HERE/../l2_interference_repro/exec_ticks.py" $F.npz $F.json 12 1 > "$C/ncu.csv" 2> "$C/ncu.err" )
echo "E1a rows $(wc -l < "$C/ncu.csv")"; date -Is >> "$OUT/state.log"

C=$OUT/E1s; mkdir -p "$C"  # same tick with the single-pass metric set
[ -s "$C/ncu.csv" ] || ( cd "$RCR_CODE" && export RCR_EXECUTOR=pi05 PYTHONPATH="$PYTHONPATH:$RCR_CODE" FLASHRT_PI05_STATE_PROMPT_MODE=fixed
  bash "$RCR_LOCK" ncu --profile-from-start off --cache-control none --clock-control none --graph-profiling node --metrics $M1 \
    --csv --page raw python "$HERE/../l2_interference_repro/exec_ticks.py" $F.npz $F.json 12 1 > "$C/ncu.csv" 2> "$C/ncu.err" )
echo "E1s rows $(wc -l < "$C/ncu.csv")"; date -Is >> "$OUT/state.log"
# single-pass metric set: one pass, no replay, so each kernel sees the L2 state its predecessors left
planner_cell P8s 8 prefill 4000 none $M1
planner_cell D8s 8 decode 420 none $M1
planner_cell P32s 32 prefill 4000 none $M1
