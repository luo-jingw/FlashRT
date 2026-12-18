# Shared by the cell scripts: a private MPS daemon per cell, and the residency-matched co-runner started once for the
# whole cell (no restarts). Sourced, not executed. The co-runner log has one line per second with wall-clock ns and GB/s.
CORUN_BIN=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/corunner
CORUN_PID=""
mps_start() {  # OUT
  export CUDA_MPS_PIPE_DIRECTORY=$(mktemp -d /tmp/l2cm.XXXX) CUDA_MPS_LOG_DIRECTORY=$1/mpslog; mkdir -p "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d; sleep 1
  [ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ] || { echo "MPS control socket missing"; exit 3; }
}
mps_stop() { echo quit | nvidia-cuda-mps-control; sleep 2; rm -rf "$CUDA_MPS_PIPE_DIRECTORY"; }
corun_start() {  # OUT MODE
  local fp
  case "$2" in none) return ;; sleep) fp=0 ;; l2) fp=8388608 ;; dram) fp=4294967296 ;; *) echo "bad mode $2"; exit 2 ;; esac
  CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50 "$CORUN_BIN" "$2" "$fp" 20 0 > "$1/corun.log" 2>&1 & CORUN_PID=$!
  sleep 5
}
corun_stop() {
  [ -n "$CORUN_PID" ] || return 0
  kill -TERM "$CORUN_PID"; wait "$CORUN_PID" 2>/dev/null; echo "corunner exit $? $(tail -1 "$OUT/corun.log")"
}
