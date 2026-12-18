#!/bin/bash
# One cell: a private MPS daemon, an optional copy co-runner (10 blocks, MPS 50 %), and the planner alone as an MPS
# client without limits, under nsys for timed calls RCR_PROFILE_CALLS. Run under the GPU lock (run_thor.sh does).
# usage: bash cell.sh OUT_DIR none|l2res|dram|smhold
set -u
OUT=${1:?OUT}; CO=${2:?CO}; B=$HOME/thor_val/repro/gpu-util-interference/build
source ~/thor_val/rcr/env.sh
mkdir -p "$OUT"
export CUDA_MPS_PIPE_DIRECTORY=$(mktemp -d /tmp/l2cs.XXXX) CUDA_MPS_LOG_DIRECTORY=$OUT/mpslog; mkdir -p "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d; sleep 1
[ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ] || { echo "MPS control socket missing"; exit 3; }
CP=""
corun() {  # restart the co-runner whenever it finishes, for the whole planner run; each start is logged
  while true; do date +%s.%N >> "$OUT/corun_starts.log"; CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 "$@" >> "$OUT/corun.log" 2>&1; done; }
case "$CO" in
  l2res) corun "$B/l2_cache" 1 10 768 200000 4194304 & CP=$!; sleep 5 ;;
  dram)  corun "$B/mem_bw" 1 10 768 2000 4294967296 & CP=$!; sleep 10 ;;
  smhold) corun "$B/tb_scheduler" 1 10 768 1000000 & CP=$!; sleep 5 ;;  # sleep kernel: holds the same blocks, no memory traffic
esac
export RCR_ENFORCE_FORMAT=1 RCR_PREFIX_REUSE=1 RCR_STREAM_DECISION=0 RCR_N_RECENT=8 RCR_PROFILE_CALLS=10:3
unset RCR_PLANNER_WRAP
bash "$RCR_CODE/run_replay.sh" "$OUT" planner_alone "$RCR_FRAMES/Memory_Exploration_case1.npz" "$RCR_FRAMES/Memory_Exploration_case1.json" > "$OUT/replay.log" 2>&1
echo "replay rc=$?" >> "$OUT/replay.log"
if [ -n "$CP" ]; then kill $CP 2>/dev/null; wait $CP 2>/dev/null; pkill -u "$USER" -x l2_cache; pkill -u "$USER" -x mem_bw; pkill -u "$USER" -x tb_scheduler; echo "corunner starts: $(wc -l < "$OUT/corun_starts.log")" >> "$OUT/replay.log"; fi
echo quit | nvidia-cuda-mps-control; sleep 2
R=$OUT/Memory_Exploration_case1/planner_alone
nsys export --type sqlite -f true -o "$R/planner.sqlite" "$R/planner.nsys-rep" > /dev/null 2>&1
