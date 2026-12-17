"""Memory latency and bandwidth across the cold / warm switch, one JSON line per window.

Idle IDLE_S seconds (GPU lock held, sampling temperature), then LOAD_S seconds of load. Each load window: the
lm_head-shape FP4 GEMM with <128,128,256> (heats the chip and shows the state), single-thread pointer chase over
footprints of 4 MiB (L2-resident), 128 MiB, 1 GiB and 8 GiB (one 128-byte line per node, random single cycle;
ns per dependent load), and a 1 GiB device copy (GB/s). Temperatures from /sys/class/thermal.

usage: python latency_cycle.py LIBFP4_SWEEP.so LIBCHASE.so IDLE_S LOAD_S OUT.jsonl
"""
from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

M, N, K = 4, 248320, 5120
FOOTPRINTS_MIB = (4, 128, 1024, 8192)
LINE_ELEMS = 16  # 128 B per node of int64
HOPS = 4000
ZONES = {"tj": 0, "cpu": 2, "soc012": 3, "soc345": 4}


def temps() -> dict[str, float]:
    out: dict[str, float] = {}
    for name, z in ZONES.items():
        try:
            out[name] = int(Path(f"/sys/class/thermal/thermal_zone{z}/temp").read_text()) / 1e3
        except OSError:
            out[name] = float("nan")
    return out


def sf_bytes(rows: int, k: int) -> int:
    return (rows + 127) // 128 * 128 * ((k // 16 + 3) // 4 * 4)


def chase_buffer(mib: int, rng: np.random.Generator) -> torch.Tensor:
    nodes = mib * 1024 * 1024 // (8 * LINE_ELEMS)
    perm = rng.permutation(nodes).astype(np.int64)
    nxt = np.zeros(nodes * LINE_ELEMS, dtype=np.int64)
    nxt[perm * LINE_ELEMS] = np.roll(perm, -1) * LINE_ELEMS
    return torch.from_numpy(nxt).cuda()


def main() -> None:
    gemm = ctypes.CDLL(sys.argv[1])
    gemm.fp4_sweep_run.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
                                   ctypes.c_void_p]
    lib = ctypes.CDLL(sys.argv[2])
    lib.chase.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    idle_s, load_s, out_path = float(sys.argv[3]), float(sys.argv[4]), Path(sys.argv[5])
    g = torch.Generator().manual_seed(0)
    w = torch.randint(0, 256, (N * K // 2,), dtype=torch.uint8, generator=g).cuda()
    sfw = torch.randint(0x30, 0x40, (sf_bytes(N, K),), dtype=torch.uint8, generator=g).cuda()
    a = torch.randint(0, 256, (128 * K // 2,), dtype=torch.uint8, generator=g).cuda()
    sfa = torch.randint(0x30, 0x40, (sf_bytes(M, K),), dtype=torch.uint8, generator=g).cuda()
    d = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    rng = np.random.default_rng(0)
    bufs = {mib: chase_buffer(mib, rng) for mib in FOOTPRINTS_MIB}
    res = torch.zeros(1, dtype=torch.int64, device="cuda")
    src = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    stream = torch.cuda.current_stream().cuda_stream
    torch.cuda.synchronize()

    def timed(fn) -> float:
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        return s.elapsed_time(e) * 1e3  # us

    t0 = time.time()
    with out_path.open("w") as out:
        while time.time() - t0 < idle_s:
            time.sleep(1.0)
            out.write(json.dumps({"t": time.time() - t0, "kind": "idle", **temps()}) + "\n")
        t1 = time.time()
        while time.time() - t1 < load_s:
            gemm_us = timed(lambda: [gemm.fp4_sweep_run(0, a.data_ptr(), w.data_ptr(), d.data_ptr(), M, N, K,
                                                         sfa.data_ptr(), sfw.data_ptr(), 1.0, stream)
                                     for _ in range(8)]) / 8
            chase_ns = {str(mib): timed(lambda b=b: lib.chase(b.data_ptr(), 0, HOPS, res.data_ptr(), stream))
                        * 1e3 / HOPS for mib, b in bufs.items()}
            copy_gbs = 2 * (1 << 30) / (timed(lambda: dst.copy_(src)) * 1e-6) / 1e9
            out.write(json.dumps({"t": time.time() - t0, "kind": "load", "gemm_us": gemm_us, "chase_ns": chase_ns,
                                  "copy_gbs": copy_gbs, **temps()}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
