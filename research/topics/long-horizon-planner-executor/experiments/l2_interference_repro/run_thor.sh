#!/bin/bash
# Runs the SoCC'25 L2 and memory-bandwidth interference benchmarks on Thor with Thor-sized parameters.
# usage: BUILD_DIR=<gpu-util-interference/build> bash run_thor.sh OUT_DIR
set -u
OUT=${1:?OUT}; B=${BUILD_DIR:?BUILD_DIR}; mkdir -p "$OUT"
others() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read -r p; do [ -n "$p" ] && [ "$(ps -o user= -p "$p")" != "$USER" ] && echo "$p"; done; }
until [ -z "$(others)" ]; do echo "waiting: other users on GPU $(date -Is)" >> "$OUT/wait.log"; sleep 60; done
{ echo "clocks: cpu0 $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) gpc $(cat /sys/class/devfreq/gpu-gpc-0/min_freq 2>/dev/null)"; date -Is; } > "$OUT/state.log"
# L2: 10 blocks x 1024 threads per kernel (one block per SM, disjoint SMs), working set per kernel 2..48 MB
for MB in 2 4 8 12 16 20 24 32 48; do
  NB=$((MB*1024*1024))
  "$B/l2_cache" 1 10 1024 2000 $NB >> "$OUT/l2_alone.txt" 2>&1
  "$B/l2_cache" 3 10 1024 2000 $NB >> "$OUT/l2_coloc.txt" 2>&1
done
# Memory bandwidth: two MPS clients at 50% SMs each, 768 threads per block, 4 GB copy
export CUDA_MPS_PIPE_DIRECTORY=$(mktemp -d /tmp/guimps.XXXX) CUDA_MPS_LOG_DIRECTORY=$OUT/mpslog; mkdir -p "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d; sleep 1
for TB in 5 10 15 20; do
  CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 "$B/mem_bw" 1 $TB 768 50 4294967296 >> "$OUT/bw_alone.txt" 2>&1
  CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 "$B/mem_bw" 1 $TB 768 50 4294967296 >> "$OUT/bw_coloc_a.txt" 2>&1 &
  CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 "$B/mem_bw" 1 $TB 768 50 4294967296 >> "$OUT/bw_coloc_b.txt" 2>&1
  wait
done
echo quit | nvidia-cuda-mps-control
echo DONE >> "$OUT/state.log"
