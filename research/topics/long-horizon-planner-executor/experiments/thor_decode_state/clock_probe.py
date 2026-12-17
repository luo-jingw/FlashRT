"""Clock domains across the fast / slow state: the lm_head-shape FP4 GEMM in a loop, one launch every SAMPLE_S seconds
inside an NVTX range "sample" for ncu (run_clock_probe.sh profiles only those launches, clocks not controlled), every
other launch timed with CUDA events. One JSON line per window: time, per-launch us of the production tile
<128,128,256> and of the narrow tile <128,64,512>, and whether the window carried a profiled sample.

usage: python clock_probe.py LIBFP4_SWEEP.so DURATION_S SAMPLE_S OUT.jsonl
"""
from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

import torch

M, N, K = 4, 248320, 5120
LAUNCHES = 4
TILES = {"t128x128x256": 0, "t128x64x512": 10}


def sf_bytes(rows: int, k: int) -> int:
    return (rows + 127) // 128 * 128 * ((k // 16 + 3) // 4 * 4)


def main() -> None:
    lib = ctypes.CDLL(sys.argv[1])
    lib.fp4_sweep_run.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
                                  ctypes.c_void_p]
    duration, sample_s, out_path = float(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
    g = torch.Generator().manual_seed(0)
    w = torch.randint(0, 256, (N * K // 2,), dtype=torch.uint8, generator=g).cuda()
    sfw = torch.randint(0x30, 0x40, (sf_bytes(N, K),), dtype=torch.uint8, generator=g).cuda()
    a = torch.randint(0, 256, (128 * K // 2,), dtype=torch.uint8, generator=g).cuda()
    sfa = torch.randint(0x30, 0x40, (sf_bytes(M, K),), dtype=torch.uint8, generator=g).cuda()
    d = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream

    def run(idx: int) -> None:
        lib.fp4_sweep_run(idx, a.data_ptr(), w.data_ptr(), d.data_ptr(), M, N, K, sfa.data_ptr(), sfw.data_ptr(),
                          1.0, stream)

    t0 = time.time()
    next_sample = 0.0
    with out_path.open("w") as out:
        while time.time() - t0 < duration:
            sampled = time.time() - t0 >= next_sample
            if sampled:
                torch.cuda.nvtx.range_push("sample")
                run(TILES["t128x128x256"])
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                next_sample += sample_s
            us: dict[str, float] = {}
            for name, idx in TILES.items():
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(LAUNCHES):
                    run(idx)
                e.record()
                e.synchronize()
                us[name] = s.elapsed_time(e) * 1e3 / LAUNCHES
            out.write(json.dumps({"t": time.time() - t0, "us": us, "sampled": sampled}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
