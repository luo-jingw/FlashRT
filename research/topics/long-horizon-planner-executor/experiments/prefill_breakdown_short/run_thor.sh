#!/usr/bin/env bash
# Jetson Thor: planner prefill kernel breakdown at short contexts, one process per length under the shared GPU lock.
# usage (on Thor, FlashRT venv active): bash run_thor.sh OUT_DIR REPO_ROOT
# The scripts may sit outside the repository (copied next to OUT); REPO_ROOT locates context_sweep.py and the lock script.
set -u
OUT=$1
ROOT=$2
mkdir -p "$OUT"
HERE=$(cd "$(dirname "$0")" && pwd)
EXP="$ROOT/research/topics/long-horizon-planner-executor/experiments"
LOCK="$EXP/colocation_thor/with_gpu_lock.sh"
PLANNER_CKPT=${PLANNER_CKPT:-$HOME/thor_val/ckpt/qwen38-27b-nvfp4-official-5090}
PLANNER_MTP_DIR=${PLANNER_MTP_DIR:-$HOME/thor_val/ckpt/qwen38-27b-fp8-official}
PLANNER_PYDEPS=${PLANNER_PYDEPS:-$HOME/thor_val/pydeps_tf5}
{ git -C "$ROOT" log --oneline -1; head -1 /etc/nv_tegra_release; nvidia-smi; nsys --version; date -Is; } > "$OUT/00_state.log" 2>&1
for L in ${LENGTHS:-1024 2048}; do
  ( cd "$ROOT" && \
    FLASHRT_QWEN36_THOR_LIN_PREFILL=parent FLASHRT_QWEN36_TQ_PREFILL_GDN_BACKEND=wy_lt \
    PYTHONPATH="$PLANNER_PYDEPS:$ROOT${PYTHONPATH:+:$PYTHONPATH}" PLANNER_CKPT="$PLANNER_CKPT" PLANNER_MTP_DIR="$PLANNER_MTP_DIR" \
    CONTEXT_SWEEP_DIR="$EXP/context_sweep" \
    bash "$LOCK" nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi \
      --capture-range-end=stop --force-overwrite=true -o "$OUT/prefill_$L" \
      python "$HERE/prefill_kernel_breakdown.py" thor "$OUT/prefill_$L.json" "$L" ) >> "$OUT/01_run.log" 2>&1
  nsys stats --force-export=true --report cuda_gpu_kern_sum --format csv -o "$OUT/prefill_$L" "$OUT/prefill_$L.nsys-rep" \
    >> "$OUT/01_run.log" 2>&1
  nsys stats --report cuda_gpu_trace --format csv -o "$OUT/prefill_$L" "$OUT/prefill_$L.nsys-rep" >> "$OUT/01_run.log" 2>&1
done
date -Is >> "$OUT/00_state.log"
tail -20 "$OUT/01_run.log"
