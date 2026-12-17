"""Summarize replay cells (run_replay.sh output): executor tick latency, planner call latency and its phases,
executor ticks grouped by the planner phase they overlap, instruction staleness, sub-task switch delay, memory,
tegrastats.

Layout read: OUT_DIR/<case>/<arm>/{executor.jsonl, planner.jsonl, tegrastats.log}; case files from FRAMES_DIR.

Definitions:
  executor latency   total_ms of a tick: frame resize + predict (state-in-prompt set_prompt + inference)
  late_ms            tick start - its release time (the previous tick overran, or the process was not scheduled)
  L                  planner call end - start (snapshot build, chat preprocessing, ViT, prefill, decode)
  planner phase      each call is cut into cpu (snapshot + preprocessing), vit, prefill, decode by its measured
                     times, laid end to end from its start; a tick belongs to the phase it overlaps longest, or to
                     "gap" when it overlaps none
  D                  decision latency: call start to the moment its sub-task reached the executor's input file (the
                     streamed decision line, or the call line at the call's end)
  freshness          fraction of ticks whose instruction staleness is within FRESHNESS_WINDOW_S (3.2 s, the
                     shortest sub-task; EdgePace's fraction of outputs delivered within their freshness window)
  staleness          per executor tick (planner-driven cells): tick start minus the snapshot time (call start) of the
                     call whose decision the tick uses, i.e. the latest parsable decision written before the tick
                     started (the age of information of the executor's instruction); ticks before the first
                     decision are left out
  switch delay       for sub-task k whose goal predicate held at time d_k in the demonstration (k not last): the end
                     of the first planner call started at or after d_k that names a sub-task later than k, minus
                     d_k; plus the executor's first tick at or after that end ("to executor"). Sub-tasks whose
                     predicate never held in the demonstration are skipped.

usage: python analyze_replay.py OUT_DIR FRAMES_DIR [OUT_JSON]
"""
from __future__ import annotations

import bisect
import json
import os
import re
import sys
from dataclasses import asdict, dataclass

import numpy as np

PHASES = ("cpu", "vit", "prefill", "decode")


@dataclass
class Dist:
    n: int
    p50: float
    p90: float
    p99: float
    max: float

    @staticmethod
    def of(xs: list[float]) -> "Dist":
        if not xs:
            return Dist(0, float("nan"), float("nan"), float("nan"), float("nan"))
        a = np.asarray(xs, dtype=float)
        return Dist(len(xs), float(np.percentile(a, 50)), float(np.percentile(a, 90)), float(np.percentile(a, 99)),
                    float(a.max()))


def read_jsonl(path: str) -> tuple[list[dict], dict]:
    rows, summary = [], {}
    if not os.path.exists(path):
        return rows, summary
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind") == "summary":
                summary = r
            else:
                rows.append(r)
    return rows, summary


def phase_spans(call: dict) -> list[tuple[str, float, float]]:
    t = call["start"]
    out = []
    for name, ms in (("cpu", call["snapshot_ms"] + call["preprocess_ms"]), ("vit", call["vit_ms"]),
                     ("prefill", call["prefill_ms"]), ("decode", call["decode_ms"])):
        out.append((name, t, t + ms / 1e3))
        t += ms / 1e3
    return out


def tick_phase(tick: dict, spans: list[tuple[str, float, float]]) -> str:
    best, best_ov = "gap", 0.0
    for name, a, b in spans:
        ov = min(b, tick["end"]) - max(a, tick["start"])
        if ov > best_ov:
            best, best_ov = name, ov
    return best


def tegrastats(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    ram, gr3d = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"RAM (\d+)/(\d+)MB", line)
            if m:
                ram.append(int(m.group(1)))
            m = re.search(r"GR3D_FREQ (\d+)%", line)
            if m:
                gr3d.append(int(m.group(1)))
    return {"ram_mb_max": max(ram) if ram else None, "ram_mb_min": min(ram) if ram else None,
            "gr3d_util_p50": float(np.median(gr3d)) if gr3d else None, "samples": len(ram)}


FRESHNESS_WINDOW_S = 3.2   # shortest sub-task of the cases; an instruction older than this may name a finished sub-task


def staleness_s(calls: list[dict], ticks: list[dict]) -> list[float]:
    """Instruction staleness of every tick that has a planner decision (see the module docstring)."""
    events = sorted((c.get("decision_time", c["end"]), c["start"]) for c in calls if c["parse_ok"])
    times = [e[0] for e in events]
    out = []
    for t in ticks:
        i = bisect.bisect_right(times, t["start"]) - 1
        if i >= 0:
            out.append(t["start"] - events[i][1])
    return out


def switch_delays(case_meta: dict, calls: list[dict], ticks: list[dict], t0: float) -> list[dict]:
    vocab = case_meta["vocab"]
    hz = case_meta["control_hz"]
    out = []
    for k, d in enumerate(case_meta["subtask_done_step"][:-1]):
        if d is None:
            continue
        dk = d / hz
        hit = next((c for c in calls if c["start"] - t0 >= dk and c["subtask"] in vocab
                    and vocab.index(c["subtask"]) > k), None)
        rec = {"subtask": k, "done_s": dk, "decision_s": None, "to_executor_s": None}
        if hit is not None:
            dt = hit.get("decision_time", hit["end"])
            rec["decision_s"] = dt - t0 - dk
            tk = next((t for t in ticks if t["start"] >= dt), None)
            if tk is not None:
                rec["to_executor_s"] = tk["start"] - t0 - dk
        out.append(rec)
    return out


def main() -> None:
    out_dir, frames = sys.argv[1], sys.argv[2]
    result: dict = {}
    for case in sorted(os.listdir(out_dir)):
        cdir = os.path.join(out_dir, case)
        if not os.path.isdir(cdir):
            continue
        meta_path = os.path.join(frames, f"{case}.json")
        meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else None
        for arm in sorted(os.listdir(cdir)):
            run = os.path.join(cdir, arm)
            ticks, es = read_jsonl(os.path.join(run, "executor.jsonl"))
            rows, ps = read_jsonl(os.path.join(run, "planner.jsonl"))
            calls = [r for r in rows if r.get("kind") == "call"]   # "decision" lines are read by the executor only
            cell: dict = {"executor_summary": es, "planner_summary": {k: v for k, v in ps.items()
                                                                      if k != "warmup_lengths"},
                          "tegrastats": tegrastats(os.path.join(run, "tegrastats.log"))}
            if ticks:
                cell["exec_total_ms"] = asdict(Dist.of([t["total_ms"] for t in ticks]))
                cell["exec_infer_ms"] = asdict(Dist.of([t["infer_ms"] for t in ticks]))
                cell["exec_late_ms"] = asdict(Dist.of([t["late_ms"] for t in ticks]))
                cell["exec_over_200ms"] = sum(t["total_ms"] > 200 for t in ticks)
                cell["exec_over_period"] = sum(t["total_ms"] > es.get("period_s", 0.25) * 1e3 for t in ticks)
                cell["exec_instruction_changes"] = sum(t["changed"] for t in ticks) - 1
            if calls:
                cell["planner_L_s"] = asdict(Dist.of([c["L_s"] for c in calls]))
                # decision latency D: call start to the moment the sub-task reached the executor's input file (the
                # streamed decision line, or the call line at the end of the call)
                cell["planner_D_s"] = asdict(Dist.of([c.get("decision_time", c["end"]) - c["start"] for c in calls]))
                for ph, keys in (("cpu", ("snapshot_ms", "preprocess_ms")), ("vit", ("vit_ms",)),
                                 ("prefill", ("prefill_ms",)), ("decode", ("decode_ms",))):
                    cell[f"planner_{ph}_ms"] = asdict(Dist.of([sum(c[k] for k in keys) for c in calls]))
                cell["planner_input_tokens"] = asdict(Dist.of([c["input_tokens"] for c in calls]))
                cell["planner_output_tokens"] = asdict(Dist.of([c["output_tokens"] for c in calls]))
                cell["planner_memory_images"] = asdict(Dist.of([c["memory_images"] for c in calls]))
                cell["planner_new_length_calls"] = sum(c["new_length"] for c in calls)
                if "graph_captures" in calls[0]:
                    cell["planner_calls_with_captures"] = sum(c["graph_captures"] > 0 for c in calls)
                    cell["planner_L_s_no_capture"] = asdict(Dist.of([c["L_s"] for c in calls
                                                                     if c["graph_captures"] == 0]))
                    cell["planner_L_s_with_capture"] = asdict(Dist.of([c["L_s"] for c in calls
                                                                       if c["graph_captures"] > 0]))
                cell["planner_parse_ok"] = sum(c["parse_ok"] for c in calls)
                cell["planner_matches_oracle"] = sum(c["subtask"] == c["oracle_subtask"] for c in calls)
            if ticks and calls:
                stale = staleness_s(calls, ticks)
                cell["instruction_staleness_s"] = asdict(Dist.of(stale))
                cell["freshness_within_window"] = {"window_s": FRESHNESS_WINDOW_S,
                                                   "fraction": sum(x <= FRESHNESS_WINDOW_S for x in stale) / max(len(stale), 1)}
                spans = [s for c in calls for s in phase_spans(c)]
                groups: dict[str, list[float]] = {p: [] for p in (*PHASES, "gap")}
                for t in ticks:
                    groups[tick_phase(t, spans)].append(t["total_ms"])
                cell["exec_total_ms_by_planner_phase"] = {p: asdict(Dist.of(v)) for p, v in groups.items()}
            t0 = es.get("t0") or ps.get("t0")
            if calls and meta is not None and t0:
                cell["switch_delay"] = switch_delays(meta, calls, ticks, t0)
            result[f"{case}/{arm}"] = cell
            print(f"== {case}/{arm}")
            for k in ("exec_total_ms", "exec_late_ms", "planner_L_s", "planner_D_s", "instruction_staleness_s", "planner_L_s_no_capture", "planner_L_s_with_capture",
                      "planner_prefill_ms", "planner_decode_ms", "planner_input_tokens"):
                if k in cell:
                    d = cell[k]
                    print(f"  {k:24s} n={d['n']:4d} p50={d['p50']:9.2f} p90={d['p90']:9.2f} p99={d['p99']:9.2f} "
                          f"max={d['max']:9.2f}")
            for k in ("exec_over_200ms", "exec_over_period", "planner_new_length_calls", "planner_calls_with_captures",
                      "planner_parse_ok",
                      "planner_matches_oracle"):
                if k in cell:
                    print(f"  {k:24s} {cell[k]}")
            if "freshness_within_window" in cell:
                print(f"  freshness within {FRESHNESS_WINDOW_S} s: {cell['freshness_within_window']['fraction']:.3f}")
            if "exec_total_ms_by_planner_phase" in cell:
                for p, d in cell["exec_total_ms_by_planner_phase"].items():
                    print(f"  exec during {p:8s} n={d['n']:4d} p50={d['p50']:8.2f} p99={d['p99']:8.2f} "
                          f"max={d['max']:8.2f}")
            if "switch_delay" in cell:
                print("  switch delay:", [(s["subtask"], None if s["decision_s"] is None else round(s["decision_s"], 2))
                                          for s in cell["switch_delay"]])
            print("  memory:", {k: cell["executor_summary"].get(k) for k in ("cuda_max_reserved_gb",)},
                  {k: cell["planner_summary"].get(k) for k in ("cuda_max_reserved_gb",)}, cell["tegrastats"])
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
