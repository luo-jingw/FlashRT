"""Fast / slow state against temperature: load and idle phases of different lengths, one JSON line per window.

Load phase: the lm_head-shape FP4 GEMM (<128,128,256>, the tile that slows down 1.5x in the slow state) in a loop;
idle phase: no GPU work, sampling only. Every window (load: 4 launches; idle: 1 s) records the per-launch time (load
only) and the thermal zones tj, cpu, soc012, soc345 (millidegrees, /sys/class/thermal).

usage: python thermal_cycle.py LIBFP4_SWEEP.so OUT.jsonl PHASE [PHASE ...]   (PHASE = load:SECONDS or idle:SECONDS)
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


def main() -> None:
    lib = ctypes.CDLL(sys.argv[1])
    lib.fp4_sweep_run.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
                                  ctypes.c_void_p]
    out_path = Path(sys.argv[2])
    phases = [(p.split(":")[0], float(p.split(":")[1])) for p in sys.argv[3:]]
    g = torch.Generator().manual_seed(0)
    w = torch.randint(0, 256, (N * K // 2,), dtype=torch.uint8, generator=g).cuda()
    sfw = torch.randint(0x30, 0x40, (sf_bytes(N, K),), dtype=torch.uint8, generator=g).cuda()
    a = torch.randint(0, 256, (128 * K // 2,), dtype=torch.uint8, generator=g).cuda()
    sfa = torch.randint(0x30, 0x40, (sf_bytes(M, K),), dtype=torch.uint8, generator=g).cuda()
    d = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    t0 = time.time()
    with out_path.open("w") as out:
        for i, (kind, secs) in enumerate(phases):
            end = time.time() + secs
            while time.time() < end:
                us = float("nan")
                if kind == "load":
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    for _ in range(LAUNCHES):
                        lib.fp4_sweep_run(0, a.data_ptr(), w.data_ptr(), d.data_ptr(), M, N, K, sfa.data_ptr(),
                                          sfw.data_ptr(), 1.0, stream)
                    e.record()
                    e.synchronize()
                    us = s.elapsed_time(e) * 1e3 / LAUNCHES
                else:
                    time.sleep(1.0)
                out.write(json.dumps({"t": time.time() - t0, "unix": time.time(), "phase": i, "kind": kind,
                                      "us": us, **temps()}) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
