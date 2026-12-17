"""Run the executor alone for profiling: warm up, then N ticks at its period, each wrapped in an NVTX "tick" range.
The CUDA profiler range covers ticks [10, 10 + PROFILE_TICKS) so ncu / nsys capture only steady-state ticks.

usage: python exec_ticks.py CASE.npz CASE.json N_TICKS [PROFILE_TICKS]
env: RCR_EXECUTOR (pi05), PI05_CKPT; run from ../robocerebra_replay (imports executor_models, replay_case).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
from PIL import Image

from executor_models import load_executor
from replay_case import ReplayCase

IMG = 224


def to_input(img: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(img).resize((IMG, IMG), Image.BILINEAR))


def main() -> None:
    npz, js, n_ticks = sys.argv[1], sys.argv[2], int(sys.argv[3])
    prof_ticks = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    import torch
    case = ReplayCase(npz, js)
    vocab = case.meta.vocab
    model = load_executor(os.environ.get("RCR_EXECUTOR", "pi05"))
    for i in range(50):
        f = (i * 37) % case.meta.n_frames
        model.predict([to_input(case.agent[f]), to_input(case.wrist[f])], vocab[i % len(vocab)], case.state[f])
    period = model.tick_steps / case.meta.control_hz
    t0 = time.time()
    for k in range(n_ticks):
        delay = t0 + k * period - time.time()
        if delay > 0:
            time.sleep(delay)
        f = (k * 5) % case.meta.n_frames
        imgs = [to_input(case.agent[f]), to_input(case.wrist[f])]
        if k == 10:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
        torch.cuda.nvtx.range_push("tick")
        a = time.perf_counter()
        model.predict(imgs, vocab[k % len(vocab)], case.state[f])
        ms = (time.perf_counter() - a) * 1e3
        torch.cuda.nvtx.range_pop()
        if k == 10 + prof_ticks - 1:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        print(f"tick {k} {ms:.2f} ms", flush=True)


if __name__ == "__main__":
    main()
