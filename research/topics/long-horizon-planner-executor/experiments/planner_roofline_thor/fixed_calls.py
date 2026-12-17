"""Planner calls at fixed replay times, for output identity between two kernel builds.

The wall-clock replay picks frames by elapsed time, so a faster planner sees different inputs. Here call k takes the
snapshot at t = DT * (k + 1) regardless of latency, with the deployment settings (RCR_N_RECENT, RCR_ENFORCE_FORMAT,
RCR_PREFIX_REUSE from the environment). One JSON line per call: t, input / output tokens, prefill / decode / L ms,
reply text. The kernel build under test is whatever `flash_rt` resolves to on PYTHONPATH. RCR_DECODE_GREEN_SMS /
RCR_PREFILL_GREEN_SMS (with RCR_GREEN_LIB) put decode / prefill on a green-context SM partition, as in
planner_process.py.

usage: python fixed_calls.py CASE_NPZ CASE_JSON DT_S OUT_JSONL (run_fixed.sh sets the deployment environment)
"""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPLAY = os.path.join(HERE, "..", "robocerebra_replay")
HARNESS = os.path.join(HERE, "..", "..", "harness")
sys.path.insert(0, HARNESS)
sys.path.insert(0, REPLAY)

from memer_planner import MemerPlanner  # noqa: E402
from qwen_backend import QwenVlBackend  # noqa: E402
from planner_process import CAMERAS, LEAD_S, MAX_NEW_TOKENS, RECENT_STRIDE_S, snapshot  # noqa: E402
from replay_case import ReplayCase  # noqa: E402
from sm_partition import SmPartition  # noqa: E402


def main() -> None:
    npz, js, dt_s, out_path = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    import flash_rt

    case = ReplayCase(npz, js)
    backend = QwenVlBackend("thor")
    decode_sms = int(os.environ.get("RCR_DECODE_GREEN_SMS", "0"))
    prefill_sms = int(os.environ.get("RCR_PREFILL_GREEN_SMS", "0"))
    if decode_sms > 0:
        backend.decode_partition = SmPartition(backend.llm, decode_sms, os.environ["RCR_GREEN_LIB"])
    if prefill_sms > 0:
        backend.prefill_partition = SmPartition(backend.llm, prefill_sms, os.environ["RCR_GREEN_LIB"])
    planner = MemerPlanner(backend, lambda _task: list(case.meta.vocab), CAMERAS,
                           n_recent=int(os.environ["RCR_N_RECENT"]), recent_stride_s=RECENT_STRIDE_S, lead_s=LEAD_S,
                           thinking=False, max_new_tokens=MAX_NEW_TOKENS,
                           enforce_format={"0": False, "1": True}[os.environ["RCR_ENFORCE_FORMAT"]],
                           reuse_prefix={"0": False, "1": True}[os.environ["RCR_PREFIX_REUSE"]])
    times = [dt_s * (i + 1) for i in range(int(case.duration_s // dt_s))]
    with open(out_path, "w", encoding="utf-8") as out:
        out.write(json.dumps({"kind": "meta", "flash_rt": flash_rt.__file__, "decode_green_sms": decode_sms,
                              "prefill_green_sms": prefill_sms}) + "\n")
        for pass_name in ("warm", "timed"):
            planner.reset(case.meta.task)
            for t in times:
                a = time.perf_counter()
                planner.decide(snapshot(case, t))
                L_ms = (time.perf_counter() - a) * 1e3
                g = planner.last_generation
                assert g is not None
                rec = {"kind": "call", "pass": pass_name, "t": t, "input_tokens": g.input_tokens,
                       "output_tokens": g.output_tokens, "prefill_ms": g.prefill_ms, "decode_ms": g.decode_ms,
                       "L_ms": L_ms, "answer": g.answer}
                out.write(json.dumps(rec) + "\n")
                out.flush()
                print(f"[fixed] {pass_name} t={t:.1f} in={g.input_tokens} out={g.output_tokens} "
                      f"prefill={g.prefill_ms:.0f} decode={g.decode_ms:.0f}", flush=True)


if __name__ == "__main__":
    main()
