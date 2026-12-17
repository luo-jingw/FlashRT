"""Planner process: HF official Qwen3.8-27B (FlashRT NVFP4) under the MemER harness on a replayed RoboCerebra
demonstration, paced by the wall clock.

MemER's trigger: the next call starts as soon as the previous one returns. Each call takes a snapshot of every
replayed frame up to that moment (agent view + wrist; the harness picks the 8 RECENT frames 0.5 s apart and the
keyframe MEMORY), runs one chat request with thinking off, and appends one JSON line the executor process tails.

The frontend records decode graphs once per 256-row length bucket (verify and MTP chain); prefill-chunk graphs are
keyed by (position, chunk) and recorded only with FLASHRT_QWEN36_TQ_PREFILL_GRAPH=1. Before the timed pass the
planner runs the same case unpaced, a call every RCR_WARM_DT_S seconds of replay time, which records the decode
buckets the episode reaches; the memory is reset afterwards. Calls whose input length did not occur in the warm-up
are flagged (`new_length`). Every call records `graph_captures`: the number of
graphs recorded during it (the growth of the frontend's graph caches; exact while no cache reaches
FLASHRT_QWEN36_GRAPH_CACHE_MAX, default 256; a 2k-token episode needs about 100 bucket graphs).

Output lines (kind "call"): call index, replay time of the snapshot, time.time() at call start and end, L_s (end -
start; the reply is a JSON object, so the decision is available at the end of the reply), snapshot_ms (building the
history), preprocess / vit / prefill / decode ms, input / output / image tokens, MEMORY and RECENT image counts, the
sub-task named (or null), parse status. The last line is a summary.

RCR_ENFORCE_FORMAT=1 starts the assistant turn with the opening of the reply JSON (memer_prompt.ANSWER_PREFIX), so
the reply cannot begin with prose; 0 leaves the turn empty. RCR_PREFIX_REUSE=1 keeps the model state after the
prompt prefix that ends with the last MEMORY image and restores it while the memory is unchanged; 0 prefills the
whole prompt every call. RCR_N_RECENT sets the number of RECENT frames per call (MemER's setting is 8). RCR_STREAM_DECISION=1 writes a line of kind "decision" (call index, time.time(), sub-task)
as soon as the reply's sub-task string closes during decoding, which the executor reads like a call line; each call
line records decision_time (that moment, or the call's end when no decision line was written).

RCR_DECODE_GREEN_SMS=N / RCR_PREFILL_GREEN_SMS=N (unset or 0: off) run decode / prefill on a green-context partition
of N SMs (harness/sm_partition.py, library RCR_GREEN_LIB); ViT and the other phase stay on all SMs.
RCR_MAX_SEQ / RCR_MAX_IMAGE_TOKENS (defaults 16384 / 8192) size the planner's sequence and image-embedding
capacity.
RCR_FRESHNESS_GATE_BUSY_MS=W (unset: off) uses the EdgePace-style FreshnessGate instead: hold for the same window
unless the call's freshness budget (RCR_FRESHNESS_WINDOW_S, default 3.2 s, from the call's snapshot) is exhausted.
RCR_DECODE_GATE_BUSY_MS=W (unset: off) holds each decode step that would overlap the window [release, release + W ms)
of an executor tick (harness/decode_gate.py); releases are t0 + k · RCR_EXECUTOR_PERIOD_S.
RCR_PROFILE_WINDOW=A:B opens the CUDA profiler range over replay seconds A..B instead (profile_window.py).
RCR_PROFILE_CALLS=FIRST:COUNT (empty: off) opens the CUDA profiler range (cudaProfilerStart / Stop) around timed
calls FIRST..FIRST+COUNT-1, for nsys --capture-range=cudaProfilerApi (run_replay.sh).

usage: PLANNER_CKPT=DIR PLANNER_MTP_DIR=DIR python planner_process.py {thor|rtx} CASE_NPZ CASE_JSON OUT_JSONL RUN_DIR
"""
from __future__ import annotations

import json
import os
import sys
import time

HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "harness")
sys.path.insert(0, HARNESS)

from sm_partition import SmPartition  # noqa: E402
from decode_gate import DecodeGate  # noqa: E402
from freshness_gate import FreshnessGate  # noqa: E402
from executor_schedule import ExecutorSchedule  # noqa: E402
from memer_planner import MemerPlanner  # noqa: E402
from profile_window import ProfileWindow  # noqa: E402
from qwen_backend import QwenVlBackend  # noqa: E402
from records import Observation, PlannerSnapshot  # noqa: E402
from replay_case import ReplayCase, StartBarrier  # noqa: E402

CAMERAS = ["agent", "wrist"]
RECENT_STRIDE_S = 0.5
LEAD_S = 0.5
MAX_NEW_TOKENS = 256


def snapshot(case: ReplayCase, t_s: float) -> PlannerSnapshot:
    last = case.frame_at(t_s)
    hist = tuple(Observation(case.frame_time(i), {"agent": case.agent[i], "wrist": case.wrist[i]},
                             case.state[i].tolist()) for i in range(last + 1))
    return PlannerSnapshot(t_s, case.meta.task, hist)


def graph_entries(llm: object) -> int:
    """Recorded CUDA graphs held by the frontend: the sizes of its `_captured_*` caches."""
    return sum(len(v) for k, v in vars(llm).items() if k.startswith("_captured") and isinstance(v, dict))


def main() -> None:
    frontend, npz, js, out_path, run_dir = sys.argv[1:6]
    import torch  # noqa: E402

    case = ReplayCase(npz, js)
    enforce_format = {"0": False, "1": True}[os.environ["RCR_ENFORCE_FORMAT"]]
    reuse_prefix = {"0": False, "1": True}[os.environ["RCR_PREFIX_REUSE"]]
    n_recent = int(os.environ["RCR_N_RECENT"])   # RECENT frames per call (MemER: 8)
    stream_decision = {"0": False, "1": True}[os.environ["RCR_STREAM_DECISION"]]
    prof = os.environ["RCR_PROFILE_CALLS"]
    prof_first, prof_count = (int(v) for v in prof.split(":")) if prof else (-1, 0)
    t_load = time.perf_counter()
    backend = QwenVlBackend(frontend, max_seq=int(os.environ.get("RCR_MAX_SEQ", "16384")),
                            max_image_tokens=int(os.environ.get("RCR_MAX_IMAGE_TOKENS", "8192")))
    decode_sms = int(os.environ.get("RCR_DECODE_GREEN_SMS", "0"))
    prefill_sms = int(os.environ.get("RCR_PREFILL_GREEN_SMS", "0"))
    if decode_sms > 0:
        backend.decode_partition = SmPartition(backend.llm, decode_sms, os.environ["RCR_GREEN_LIB"])
        print(f"[planner] decode on a green partition of {backend.decode_partition.sms} SMs", flush=True)
    if prefill_sms > 0:
        backend.prefill_partition = SmPartition(backend.llm, prefill_sms, os.environ["RCR_GREEN_LIB"])
        print(f"[planner] prefill on a green partition of {backend.prefill_partition.sms} SMs", flush=True)
    planner = MemerPlanner(backend, lambda _task: list(case.meta.vocab), CAMERAS, n_recent=n_recent,
                           recent_stride_s=RECENT_STRIDE_S, lead_s=LEAD_S, thinking=False,
                           max_new_tokens=MAX_NEW_TOKENS, enforce_format=enforce_format,
                           reuse_prefix=reuse_prefix)
    load_s = time.perf_counter() - t_load

    t_w = time.perf_counter()
    planner.reset(case.meta.task)
    warm_lengths: set[int] = set()
    warm_dt = float(os.environ["RCR_WARM_DT_S"])
    t = warm_dt
    n_warm = 0
    while t <= case.duration_s:
        planner.decide(snapshot(case, t))
        assert planner.last_generation is not None
        warm_lengths.add(planner.last_generation.input_tokens)
        t += warm_dt
        n_warm += 1
    warm_s = time.perf_counter() - t_w
    planner.reset(case.meta.task)
    torch.cuda.reset_peak_memory_stats()
    print(f"[planner] load {load_s:.1f}s warmup {n_warm} calls {warm_s:.1f}s, {len(warm_lengths)} lengths; "
          f"cached graphs {graph_entries(backend.llm)}; "
          f"waiting for start", flush=True)

    window = ProfileWindow(os.environ.get("RCR_PROFILE_WINDOW", ""))
    t0 = StartBarrier(run_dir, "planner").ready_and_wait()
    gate_busy_ms = float(os.environ.get("RCR_DECODE_GATE_BUSY_MS", "0"))
    if gate_busy_ms > 0:
        schedule = ExecutorSchedule(t0, float(os.environ["RCR_EXECUTOR_PERIOD_S"]), gate_busy_ms / 1e3)
        backend.decode_gate = DecodeGate(schedule)
        print(f"[planner] decode gate: period {schedule.period_s} s, busy window {gate_busy_ms} ms", flush=True)
    fresh_busy_ms = float(os.environ.get("RCR_FRESHNESS_GATE_BUSY_MS", "0"))
    if fresh_busy_ms > 0:
        schedule = ExecutorSchedule(t0, float(os.environ["RCR_EXECUTOR_PERIOD_S"]), fresh_busy_ms / 1e3)
        backend.decode_gate = FreshnessGate(schedule, float(os.environ.get("RCR_FRESHNESS_WINDOW_S", "3.2")))
        print(f"[planner] freshness gate (EdgePace-style): busy window {fresh_busy_ms} ms, "
              f"window {backend.decode_gate.window_s} s", flush=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as out:
        while True:
            start = time.time()
            t_rel = start - t0
            if t_rel > case.duration_s:
                break
            g_before = graph_entries(backend.llm)
            a = time.perf_counter()
            snap = snapshot(case, t_rel)
            snap_ms = (time.perf_counter() - a) * 1e3
            decided: list[float] = []

            def on_subtask(sub: str) -> None:
                decided.append(time.time())
                out.write(json.dumps({"kind": "decision", "i": n, "time": decided[0], "subtask": sub}) + "\n")
                out.flush()
            window.at(t_rel)
            if backend.decode_gate is not None:
                backend.decode_gate.start_call(start)
            if n == prof_first:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
            res = planner.decide(snap, on_subtask if stream_decision else None)
            if n == prof_first + prof_count - 1:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
            end = time.time()
            g = planner.last_generation
            assert g is not None
            rec = {"kind": "call", "i": n, "t_snapshot_rel": t_rel, "frame": case.frame_at(t_rel), "start": start,
                   "end": end, "L_s": end - start,
                   "decision_time": decided[0] if decided else end, "snapshot_ms": snap_ms, "preprocess_ms": g.preprocess_ms,
                   "vit_ms": g.vit_ms, "vit_images": g.vit_images, "prefill_ms": g.prefill_ms, "decode_ms": g.decode_ms,
                   "decode_chunks": g.decode_chunks,
                   "gate_waits": g.gate_waits, "gate_wait_ms": g.gate_wait_ms,
                   "gate_forced": backend.decode_gate.counters().forced if backend.decode_gate is not None else 0, "prefix_tokens": g.prefix_tokens,
                   "prefix_hit": g.prefix_hit, "capsule_ms": g.capsule_ms,
                   "input_tokens": g.input_tokens, "output_tokens": g.output_tokens, "image_tokens": g.image_tokens,
                   "memory_images": planner.last_memory_frames, "recent_images": n_recent,
                   "new_length": g.input_tokens not in warm_lengths, "hit_budget": g.hit_budget,
                   "graph_captures": graph_entries(backend.llm) - g_before,
                   "subtask": res.instruction, "parse_ok": res.parse_ok,
                   "oracle_subtask": case.meta.vocab[case.oracle_subtask(t_rel)], "answer": g.answer}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            n += 1
        window.close()
        summary = {"kind": "summary", "load_s": load_s, "warmup_calls": n_warm, "warmup_s": warm_s,
                   "warm_dt_s": warm_dt, "enforce_format": enforce_format,
                   "reuse_prefix": reuse_prefix, "stream_decision": stream_decision,
                   "n_recent": n_recent,
                   "graph_cache_max": os.environ.get("FLASHRT_QWEN36_GRAPH_CACHE_MAX", ""),
                   "tq_prefill_graph": os.environ.get("FLASHRT_QWEN36_TQ_PREFILL_GRAPH", ""),
                   "warmup_lengths": sorted(warm_lengths), "calls": n, "t0": t0,
                   "cuda_max_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                   "cuda_max_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}
        out.write(json.dumps(summary) + "\n")
    print(f"[planner] done {n} calls", flush=True)


if __name__ == "__main__":
    main()
