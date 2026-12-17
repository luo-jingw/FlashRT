"""Planner graph check on one replayed case: per-call graph recordings, phase times and replies.

Pass A: a call every DT seconds of replay time (t = DT, 2 DT, ...), prompts growing with the episode.
Pass B: the same case at the midpoints (t = 1.5 DT, 2.5 DT, ...): prompt lengths and decode positions that pass A
did not meet, so every graph pass B needs beyond pass A's is a recording.
Pass C: the first call of pass A again, after the prompts have grown (the call that read freed memory before the
prefill-scratch fix).

Each line: pass, t, input / output tokens, preprocess / vit / prefill / decode ms, L ms, graphs recorded during the
call per cache, reply text. The frontend code under test is whatever `flash_rt` resolves to on PYTHONPATH.

usage: python check_graph_fix.py thor CASE_NPZ CASE_JSON DT_S OUT_JSONL
"""
from __future__ import annotations

import json
import os
import sys
import time

HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "harness")
sys.path.insert(0, HARNESS)

from memer_planner import MemerPlanner  # noqa: E402
from qwen_backend import QwenVlBackend  # noqa: E402
from planner_process import CAMERAS, LEAD_S, MAX_NEW_TOKENS, N_RECENT, RECENT_STRIDE_S, snapshot  # noqa: E402
from replay_case import ReplayCase  # noqa: E402


def graph_counts(llm: object) -> dict[str, int]:
    return {k: len(v) for k, v in vars(llm).items() if k.startswith("_captured") and isinstance(v, dict)}


def main() -> None:
    frontend, npz, js, dt_s, out_path = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
    import flash_rt

    case = ReplayCase(npz, js)
    backend = QwenVlBackend(frontend)
    planner = MemerPlanner(backend, lambda _task: list(case.meta.vocab), CAMERAS, n_recent=N_RECENT,
                           recent_stride_s=RECENT_STRIDE_S, lead_s=LEAD_S, thinking=False,
                           max_new_tokens=MAX_NEW_TOKENS)
    llm = backend.llm
    n_a = int(case.duration_s // dt_s)
    passes = [("A", [dt_s * (i + 1) for i in range(n_a)]),
              ("B", [dt_s * (i + 1.5) for i in range(n_a - 1)]),
              ("C", [dt_s])]
    with open(out_path, "w", encoding="utf-8") as out:
        out.write(json.dumps({"kind": "meta", "flash_rt": flash_rt.__file__,
                              "prefill_graph": os.environ.get("FLASHRT_QWEN36_TQ_PREFILL_GRAPH", "")}) + "\n")
        for name, times in passes:
            planner.reset(case.meta.task)
            for t in times:
                before = graph_counts(llm)
                a = time.perf_counter()
                planner.decide(snapshot(case, t))
                L_ms = (time.perf_counter() - a) * 1e3
                g = planner.last_generation
                assert g is not None
                after = graph_counts(llm)
                rec = {"kind": "call", "pass": name, "t": t, "input_tokens": g.input_tokens,
                       "output_tokens": g.output_tokens, "preprocess_ms": g.preprocess_ms, "vit_ms": g.vit_ms,
                       "vit_images": g.vit_images, "prefill_ms": g.prefill_ms, "decode_ms": g.decode_ms, "L_ms": L_ms,
                       "graphs": {k: after[k] - before.get(k, 0) for k in after if after[k] != before.get(k, 0)},
                       "answer": g.answer}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(f"[check] {name} t={t:.1f} in={g.input_tokens} out={g.output_tokens} "
                      f"prefill={g.prefill_ms:.0f} decode={g.decode_ms:.0f} graphs={rec['graphs']}", flush=True)


if __name__ == "__main__":
    main()
