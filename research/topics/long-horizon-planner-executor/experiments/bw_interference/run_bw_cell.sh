#!/usr/bin/env bash
# One cell: the π0.5 executor (robocerebra_replay/executor_process.py, oracle instructions) and, unless DUTY=0, the
# hog (bw_hog.py, HOG_MODE copy | gemm, default copy; GREEN_SMS > 0 confines it to a green-context partition) as a second client of a private MPS daemon at below-normal priority, limited to PCT % of the
# SMs. Never changes machine state. Run under the GPU lock.
# env: as robocerebra_replay/run_replay.sh (source ~/thor_val/rcr/env.sh)
# usage: bash run_bw_cell.sh OUT_DIR PCT DUTY CASE_NPZ CASE_JSON
set -u
OUT=${1:?OUT}; PCT=${2:?PCT}; DUTY=${3:?DUTY}; NPZ=${4:?NPZ}; JS=${5:?JSON}
HERE="$(cd "$(dirname "$0")" && pwd)"
RCR="$(cd "$HERE/../robocerebra_replay" && pwd)"
HOG_MODE=${HOG_MODE:-copy}; GREEN_SMS=${GREEN_SMS:-0}
RUN="$OUT/pct${PCT}_duty${DUTY}_${HOG_MODE}"; [ "$GREEN_SMS" != 0 ] && RUN="${RUN}_green${GREEN_SMS}"
rm -rf "$RUN"; mkdir -p "$RUN"
export FLASHRT_PI05_STATE_PROMPT_MODE=${FLASHRT_PI05_STATE_PROMPT_MODE:-fixed}
export RCR_EXECUTOR=pi05
export CUDA_MPS_PIPE_DIRECTORY=$(mktemp -d /tmp/rcrmps.XXXXXX) CUDA_MPS_LOG_DIRECTORY=$RUN/.mps/log
mkdir -p "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d; sleep 1
[ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ] || { echo "MPS control socket missing"; exit 3; }
ROLES="executor"; [ "$DUTY" != 0 ] && ROLES="executor hog"
{ echo "cell pct=$PCT duty=$DUTY mode=$HOG_MODE green=$GREEN_SMS $(date -Is) tj_mC=$(cat /sys/class/thermal/thermal_zone0/temp)"; git -C "$HERE" log --oneline -1 2>/dev/null; } > "$RUN/state.log"
tegrastats --interval 200 --logfile "$RUN/tegrastats.log" & TS=$!
( cd "$RCR" && python executor_process.py "$NPZ" "$JS" "$RUN/executor.jsonl" "$RUN" oracle ) > "$RUN/executor.log" 2>&1 &
PIDS="$!"
if [ "$DUTY" != 0 ]; then
  DUR=$(python -c "import json,sys; from pathlib import Path; sys.path.insert(0,'$RCR'); from replay_case import ReplayCase; print(ReplayCase('$NPZ','$JS').duration_s + 5)")
  ( cd "$RCR" && env CUDA_MPS_CLIENT_PRIORITY=1 CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$PCT PYTHONPATH="$RCR:${PYTHONPATH:-}" \
      python "$HERE/bw_hog.py" "$RUN" "$HOG_MODE" "$DUTY" "$DUR" "$RUN/hog.jsonl" \
      "$HOME/thor_val/rcr/opt/gemm_sweep/libfp4_sweep.so" "$GREEN_SMS" "$HERE/../green_ctx/libgreen_stream.so" ) > "$RUN/hog.log" 2>&1 &
  PIDS="$PIDS $!"
fi
for r in $ROLES; do
  while [ ! -e "$RUN/$r.ready" ]; do
    for p in $PIDS; do kill -0 "$p" 2>/dev/null || { echo "a process exited before ready ($r)"; break 3; }; done
    sleep 2
  done
done
python -c "import time; print(f'{time.time() + 3:.6f}')" > "$RUN/start"
RC=0
for p in $PIDS; do wait "$p" || RC=$?; done
kill $TS 2>/dev/null
echo quit | nvidia-cuda-mps-control; sleep 3; rm -rf "$CUDA_MPS_PIPE_DIRECTORY"
echo "cell done rc=$RC $(date -Is)" | tee -a "$RUN/state.log"
exit $RC
