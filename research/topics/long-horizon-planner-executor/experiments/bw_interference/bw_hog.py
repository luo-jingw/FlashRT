"""DRAM bandwidth hog, on for DUTY x 20 ms of every 20 ms. MODE copy: a 1 GiB -> 1 GiB device copy in 32 MiB
chunks. MODE gemm: the planner's lm_head-shape decode GEMM (NVFP4 weights, M=4, N=248320, K=5120, tile
<128,128,256> from LIBFP4_SWEEP.so), 636 MB of weights streamed from DRAM per launch, as in planner decode.

Joins the replay start barrier (role "hog") so it starts with the executor, runs DURATION_S seconds, and writes one
JSON line per second: achieved GB/s (read + write bytes over wall time) and the fraction of time spent copying.

With GREEN_SMS > 0 the hog runs on a green-context stream of that many SMs (LIBGREEN.so from ../green_ctx), so its
kernels are confined to that SM partition inside the process (no MPS thread percentage needed).

usage: python bw_hog.py RUN_DIR MODE DUTY DURATION_S OUT.jsonl LIBFP4_SWEEP.so GREEN_SMS LIBGREEN.so
"""
from __future__ import annotations

import ctypes
import json
import sys
import time

import torch

from replay_case import StartBarrier

CHUNK = 32 << 20
SPAN = 1 << 30
PERIOD_S = 0.020
M, N, K = 4, 248320, 5120


def sf_bytes(rows: int, k: int) -> int:
    return (rows + 127) // 128 * 128 * ((k // 16 + 3) // 4 * 4)


class GemmStep:
    """One lm_head-shape FP4 GEMM launch; bytes() is the weight + scale bytes it reads."""

    def __init__(self, lib_path: str) -> None:
        self.lib = ctypes.CDLL(lib_path)
        self.lib.fp4_sweep_run.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                           ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                           ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
        g = torch.Generator().manual_seed(0)
        self.w = torch.randint(0, 256, (N * K // 2,), dtype=torch.uint8, generator=g).cuda()
        self.sfw = torch.randint(0x30, 0x40, (sf_bytes(N, K),), dtype=torch.uint8, generator=g).cuda()
        self.a = torch.randint(0, 256, (128 * K // 2,), dtype=torch.uint8, generator=g).cuda()
        self.sfa = torch.randint(0x30, 0x40, (sf_bytes(M, K),), dtype=torch.uint8, generator=g).cuda()
        self.d = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        self.stream = torch.cuda.current_stream().cuda_stream

    def run(self) -> None:
        self.lib.fp4_sweep_run(0, self.a.data_ptr(), self.w.data_ptr(), self.d.data_ptr(), M, N, K,
                               self.sfa.data_ptr(), self.sfw.data_ptr(), 1.0, self.stream)

    def bytes(self) -> int:
        return self.w.numel() + self.sfw.numel()


def main() -> None:
    run_dir, mode, duty = sys.argv[1], sys.argv[2], float(sys.argv[3])
    duration_s, out_path = float(sys.argv[4]), sys.argv[5]
    if mode == "copy":
        src = torch.empty(SPAN, dtype=torch.uint8, device="cuda")
        dst = torch.empty_like(src)
        n_chunks = SPAN // CHUNK

        def step(i: int) -> int:
            c = i % n_chunks
            dst[c * CHUNK:(c + 1) * CHUNK].copy_(src[c * CHUNK:(c + 1) * CHUNK])
            return 2 * CHUNK
    elif mode == "gemm":
        gemm = GemmStep(sys.argv[6])

        def step(i: int) -> int:
            gemm.run()
            return gemm.bytes()
    else:
        raise SystemExit(f"unknown MODE {mode}")
    green_sms = int(sys.argv[7])
    stream = torch.cuda.current_stream()
    if green_sms > 0:
        green = ctypes.CDLL(sys.argv[8])
        green.green_stream_create.restype = ctypes.c_uint64
        green.green_stream_create.argtypes = [ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 3
        got, mn, al = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        h = green.green_stream_create(green_sms, ctypes.byref(got), ctypes.byref(mn), ctypes.byref(al))
        if h == 0:
            raise SystemExit("green stream create failed")
        stream = torch.cuda.ExternalStream(h)
        print(f"[hog] green partition {got.value} SMs", flush=True)
    torch.cuda.set_stream(stream)
    if mode == "gemm":
        gemm.stream = stream.cuda_stream
    for i in range(4):
        step(i)
    torch.cuda.synchronize()
    t0 = StartBarrier(run_dir, "hog").ready_and_wait()
    on_s = duty * PERIOD_S
    i = 0
    win_start, win_bytes, win_busy = time.time(), 0, 0.0
    with open(out_path, "w", encoding="utf-8") as out:
        while time.time() - t0 < duration_s:
            p_start = time.time()
            while time.time() - p_start < on_s:
                win_bytes += step(i)
                stream.synchronize()
                i += 1
            busy = time.time() - p_start
            win_busy += busy
            rest = PERIOD_S - busy
            if rest > 0:
                time.sleep(rest)
            now = time.time()
            if now - win_start >= 1.0:
                out.write(json.dumps({"t": now - t0, "gbs": win_bytes / (now - win_start) / 1e9,
                                      "busy_frac": win_busy / (now - win_start)}) + "\n")
                out.flush()
                win_start, win_bytes, win_busy = now, 0, 0.0


if __name__ == "__main__":
    main()
