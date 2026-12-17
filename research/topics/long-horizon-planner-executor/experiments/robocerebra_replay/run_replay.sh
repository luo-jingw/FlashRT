#!/usr/bin/env bash
# One replay cell on the Thor: a rendered RoboCerebra demonstration played against the wall clock, with the Pi0.5
# executor process (RCR_EXECUTOR = pi05 | imagewam, executor_models.py), the Qwen3.8-27B MemER planner process, or both on the same GPU.
#
# ARM:
#   exec_alone       executor only, instructions from the demonstration's sub-task schedule
#   planner_alone    planner only
#   coloc_process    both; two processes, no MPS (the driver time-slices the two CUDA contexts); the executor follows
#                    the planner's decisions
#   coloc_mps        both, under an MPS daemon private to this cell (no thread-percentage limits)
#   coloc_mps_pctNN  as coloc_mps, the planner client limited to NN % of the SMs (CUDA_MPS_ACTIVE_THREAD_PERCENTAGE)
#   coloc_mps_prio   as coloc_mps, the planner client at below-normal priority (CUDA_MPS_CLIENT_PRIORITY=1)
#   coloc_mps_prio_greenNN  as coloc_mps_prio, the planner's decode on a green-context partition of NN SMs
#                    (RCR_DECODE_GREEN_SMS, library ../green_ctx/libgreen_stream.so); prefill and ViT on all SMs
#   coloc_mps_prio_green8_edgepaceWW  as the gate arm, with the EdgePace-style FreshnessGate (harness/freshness_gate.py)
#   coloc_mps_prio_green8_gateWW  as coloc_mps_prio_green8, and each planner decode step that would overlap the
#                    first WW ms after an executor release waits for that window to end (RCR_DECODE_GATE_BUSY_MS;
#                    period RCR_EXECUTOR_PERIOD_S: pi05 0.25 s, imagewam 0.5 s)
#   coloc_mps_prio_pfPP_greenNN  as coloc_mps_prio_greenNN, and the planner's prefill on a partition of PP SMs
#                    (RCR_PREFILL_GREEN_SMS)
#
# Each process loads and warms up, then writes RUN/<role>.ready; when every role of the arm is ready this script
# writes RUN/start = now + 3 s and both play the same case from that moment. tegrastats runs during the cell.
# Never changes machine state (no sudo, nvpmodel, jetson_clocks). Run it under colocation_thor/with_gpu_lock.sh.
#
# env: RCR_EXECUTOR; PI05_CKPT or the ImageWAM paths (executor_models.py); RCR_EXECUTOR_PYTHONPATH (executor only,
#      replaces PYTHONPATH when set); PLANNER_CKPT, PLANNER_MTP_DIR, PLANNER_PYDEPS (transformers 5.x overlay, planner only)
#      RCR_PROFILE_CALLS=FIRST:COUNT runs the planner under nsys and captures timed calls FIRST..FIRST+COUNT-1
#      (planner_process.py opens the CUDA profiler range; RUN/planner.nsys-rep)
#      RCR_PLANNER_WRAP replaces that nsys command (e.g. an ncu command with --profile-from-start off)
#      RCR_PROFILE_WINDOW=A:B runs every role under nsys and captures replay seconds A..B in each
#      (profile_window.py; RUN/<role>.nsys-rep, same window, aligned by wall-clock time)
# usage: bash run_replay.sh OUT_DIR ARM CASE_NPZ CASE_JSON
set -u
OUT=${1:?OUT}; ARM=${2:?ARM}; NPZ=${3:?NPZ}; JS=${4:?JSON}
HERE="$(cd "$(dirname "$0")" && pwd)"
CASE=$(basename "$NPZ" .npz)
RUN="$OUT/$CASE/$ARM"
rm -rf "$RUN"; mkdir -p "$RUN"
export FLASHRT_PI05_STATE_PROMPT_MODE=${FLASHRT_PI05_STATE_PROMPT_MODE:-fixed}
export FLASHRT_QWEN36_THOR_LIN_PREFILL=${FLASHRT_QWEN36_THOR_LIN_PREFILL:-parent}
export FLASHRT_QWEN36_TQ_PREFILL_GDN_BACKEND=${FLASHRT_QWEN36_TQ_PREFILL_GDN_BACKEND:-wy_lt}
export RCR_WARM_DT_S=${RCR_WARM_DT_S:-10.0}
export RCR_ENFORCE_FORMAT=${RCR_ENFORCE_FORMAT:-0}
export RCR_PREFIX_REUSE=${RCR_PREFIX_REUSE:-0}
export RCR_STREAM_DECISION=${RCR_STREAM_DECISION:-0}
export RCR_N_RECENT=${RCR_N_RECENT:-8}
export RCR_EXECUTOR=${RCR_EXECUTOR:-pi05}
case "$RCR_EXECUTOR" in pi05) export RCR_EXECUTOR_PERIOD_S=0.25 ;; imagewam) export RCR_EXECUTOR_PERIOD_S=0.5 ;; esac
export RCR_PROFILE_CALLS=${RCR_PROFILE_CALLS:-}
export RCR_PROFILE_WINDOW=${RCR_PROFILE_WINDOW:-}
PLANNER_WRAP="${RCR_PLANNER_WRAP:-}"
EXECUTOR_WRAP=""
NSYS_WINDOW="nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop"
if [ -n "$RCR_PROFILE_WINDOW" ]; then
  PLANNER_WRAP="$NSYS_WINDOW -o $RUN/planner"; EXECUTOR_WRAP="$NSYS_WINDOW -o $RUN/executor"
fi
[ -z "$PLANNER_WRAP" ] && [ -n "$RCR_PROFILE_CALLS" ] && PLANNER_WRAP="nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $RUN/planner"
case "$ARM" in
  exec_alone) ROLES="executor" ;;
  planner_alone) ROLES="planner" ;;
  coloc_process|coloc_mps|coloc_mps_pct*|coloc_mps_prio|coloc_mps_prio_green*|coloc_mps_prio_pf*) ROLES="executor planner" ;;
  *) echo "unknown ARM $ARM"; exit 2 ;;
esac
PLANNER_ENV=""
case "$ARM" in
  coloc_mps_pct*) PLANNER_ENV="CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=${ARM#coloc_mps_pct}" ;;
  coloc_mps_prio) PLANNER_ENV="CUDA_MPS_CLIENT_PRIORITY=1" ;;
  coloc_mps_prio_green8_edgepace*) PLANNER_ENV="CUDA_MPS_CLIENT_PRIORITY=1 RCR_DECODE_GREEN_SMS=8 RCR_GREEN_LIB=$HERE/../green_ctx/libgreen_stream.so RCR_FRESHNESS_GATE_BUSY_MS=${ARM##*_edgepace}" ;;
  coloc_mps_prio_green8_gate*) PLANNER_ENV="CUDA_MPS_CLIENT_PRIORITY=1 RCR_DECODE_GREEN_SMS=8 RCR_GREEN_LIB=$HERE/../green_ctx/libgreen_stream.so RCR_DECODE_GATE_BUSY_MS=${ARM##*_gate}" ;;
  coloc_mps_prio_pf*_green*) PF=${ARM#coloc_mps_prio_pf}
    PLANNER_ENV="CUDA_MPS_CLIENT_PRIORITY=1 RCR_PREFILL_GREEN_SMS=${PF%%_green*} RCR_DECODE_GREEN_SMS=${ARM##*_green} RCR_GREEN_LIB=$HERE/../green_ctx/libgreen_stream.so" ;;
  coloc_mps_prio_green*) PLANNER_ENV="CUDA_MPS_CLIENT_PRIORITY=1 RCR_DECODE_GREEN_SMS=${ARM#coloc_mps_prio_green} RCR_GREEN_LIB=$HERE/../green_ctx/libgreen_stream.so" ;;
esac
MPS=0; [[ "$ARM" == coloc_mps* ]] && MPS=1
if [ "$MPS" = 1 ]; then
  # The pipe directory lives under a short /tmp path: the daemon's socket paths
  # (pipe dir + "/control_privileged") must fit the 108-byte Unix socket limit,
  # otherwise no socket is created and CUDA clients run without MPS, silently.
  export CUDA_MPS_PIPE_DIRECTORY=$(mktemp -d /tmp/rcrmps.XXXXXX) CUDA_MPS_LOG_DIRECTORY=$RUN/.mps/log
  mkdir -p "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d; sleep 1
  [ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ] || { echo "MPS control socket missing in $CUDA_MPS_PIPE_DIRECTORY"; exit 3; }
fi
{ echo "cell case=$CASE arm=$ARM $(date -Is)"; git -C "$HERE" log --oneline -1 2>/dev/null; head -1 /etc/nv_tegra_release;
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; env | grep -E '^(FLASHRT_|CUDA_MPS|RCR_)' | sort; echo "planner env: $PLANNER_ENV";
  echo "clocks: cpu0 min/cur kHz $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq); gpc min/cur Hz $(cat /sys/class/devfreq/gpu-gpc-0/min_freq 2>/dev/null) $(cat /sys/class/devfreq/gpu-gpc-0/cur_freq 2>/dev/null)"; } \
  > "$RUN/state.log" 2>&1
tegrastats --interval 200 --logfile "$RUN/tegrastats.log" & TS=$!
PIDS=""
if [[ " $ROLES " == *" executor "* ]]; then
  SRC=oracle; [ "$ROLES" != executor ] && SRC="planner:$RUN/planner.jsonl"
  ( cd "$HERE" && PYTHONPATH="${RCR_EXECUTOR_PYTHONPATH:-${PYTHONPATH:-}}" $EXECUTOR_WRAP python executor_process.py "$NPZ" "$JS" "$RUN/executor.jsonl" "$RUN" "$SRC" ) \
    > "$RUN/executor.log" 2>&1 & PIDS="$PIDS $!"
fi
if [[ " $ROLES " == *" planner "* ]]; then
  ( cd "$HERE" && env $PLANNER_ENV PYTHONPATH="$PLANNER_PYDEPS${PYTHONPATH:+:$PYTHONPATH}" \
      $PLANNER_WRAP python planner_process.py thor "$NPZ" "$JS" "$RUN/planner.jsonl" "$RUN" ) > "$RUN/planner.log" 2>&1 & PIDS="$PIDS $!"
fi
for r in $ROLES; do
  while [ ! -e "$RUN/$r.ready" ]; do
    for p in $PIDS; do kill -0 "$p" 2>/dev/null || { echo "a process exited before ready ($r)"; break 3; }; done
    sleep 2
  done
done
python -c "import time; print(f'{time.time() + 3:.6f}')" > "$RUN/start"
echo "start written $(date -Is) roles=$ROLES"
RC=0
for p in $PIDS; do wait "$p" || RC=$?; done
kill $TS 2>/dev/null
if [ "$MPS" = 1 ]; then echo quit | nvidia-cuda-mps-control; sleep 3; rm -rf "$CUDA_MPS_PIPE_DIRECTORY"; fi
echo "cell done rc=$RC $(date -Is)"
tail -n 1 "$RUN"/*.log
exit $RC
