"""One context length: planner prefill timed without a profiler, then the same prefill inside a cudaProfilerStart/Stop
window for nsys (capture range = cudaProfilerApi).

Configuration is the 2026-11-19 short-context run's (`../context_sweep/context_sweep.py` and its run_thor.sh): the
`Sweep` class of that script builds the prompt and the frontend; the caller sets the linear-attention prefill
environment variables. A warm-up prefill plus a short decode records the CUDA graphs for this length first.

usage: PLANNER_CKPT=DIR PLANNER_MTP_DIR=DIR CONTEXT_SWEEP_DIR=DIR python prefill_kernel_breakdown.py {rtx|thor} OUT_JSON LENGTH
"""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.environ["CONTEXT_SWEEP_DIR"])
from context_sweep import SPEC_K, Sweep  # noqa: E402  (sets the frontend environment before torch is imported)

import torch  # noqa: E402

REPS = 3
WARM_DECODE = 16


def prefill_ms(sw: Sweep, ids: torch.Tensor) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    sw.llm.prefill_long_ctx_nvfp4_agent(ids, max_new_tokens=WARM_DECODE, K=SPEC_K)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


@torch.inference_mode()
def main() -> None:
    frontend, out, length = sys.argv[1], sys.argv[2], int(sys.argv[3])
    sw = Sweep(frontend, length)
    ids = sw.prompt_ids(length)
    sw.run(ids, WARM_DECODE)
    plain = [prefill_ms(sw, ids) for _ in range(REPS)]
    torch.cuda.cudart().cudaProfilerStart()
    profiled = [prefill_ms(sw, ids) for _ in range(REPS)]
    torch.cuda.cudart().cudaProfilerStop()
    res = {"frontend": frontend, "context_tokens": int(ids.shape[1]), "reps": REPS,
           "prefill_ms_plain": plain, "prefill_ms_profiled": profiled,
           "median_plain_ms": statistics.median(plain), "median_profiled_ms": statistics.median(profiled),
           "env": {k: os.environ.get(k) for k in ("FLASHRT_QWEN36_THOR_LIN_PREFILL", "FLASHRT_QWEN36_TQ_PREFILL_GDN_BACKEND",
                                                  "FLASHRT_QWEN36_TQ_PREFILL_GRAPH")},
           "device": torch.cuda.get_device_name(), "torch": torch.__version__}
    json.dump(res, open(out, "w"), indent=1)
    print(f"S={res['context_tokens']} prefill plain {' '.join(f'{x:.1f}' for x in plain)} ms; "
          f"profiled {' '.join(f'{x:.1f}' for x in profiled)} ms", flush=True)


if __name__ == "__main__":
    main()
