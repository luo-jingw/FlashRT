"""Does a green-context stream confine kernels to its SM partition, with tensors from PyTorch's primary context?

For SM counts {2, 4, 10, all}: time a compute-bound bf16 matmul (8192^3) and the planner's lm_head-shape FP4 decode
GEMM (bandwidth-bound) on a green-context stream wrapped as torch.cuda.ExternalStream, against the default stream.
Also replays a CUDA graph captured on the default stream into the green stream, and records the SM ids that the
blocks of a probe kernel (direct launch, graph replay, and a graph captured on the green stream replayed on the
green and on the default stream) actually run on. Prints one JSON line per row.

usage: python green_probe.py LIBGREEN.so LIBFP4_SWEEP.so
"""
from __future__ import annotations

import ctypes
import json
import sys

import torch

M, N, K = 4, 248320, 5120


def sf_bytes(rows: int, k: int) -> int:
    return (rows + 127) // 128 * 128 * ((k // 16 + 3) // 4 * 4)


def timed_ms(stream: torch.cuda.Stream, fn, reps: int) -> float:
    with torch.cuda.stream(stream):
        fn()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(stream)
        for _ in range(reps):
            fn()
        e.record(stream)
    e.synchronize()
    return s.elapsed_time(e) / reps


def main() -> None:
    green = ctypes.CDLL(sys.argv[1])
    green.green_stream_create.restype = ctypes.c_uint64
    green.green_stream_create.argtypes = [ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 3
    green.smid_launch.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    hits = torch.zeros(256, dtype=torch.int32, device="cuda")

    def smids(stream: torch.cuda.Stream, fn) -> list[int]:
        hits.zero_()
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            fn()
        stream.synchronize()
        return [i for i, v in enumerate(hits.tolist()) if v > 0]

    def launch_probe() -> None:
        green.smid_launch(torch.cuda.current_stream().cuda_stream, hits.data_ptr(), 400)

    probe_graph = torch.cuda.CUDAGraph()
    pcap = torch.cuda.Stream()
    with torch.cuda.stream(pcap):
        launch_probe()
        pcap.synchronize()
        with torch.cuda.graph(probe_graph, stream=pcap):
            launch_probe()
    torch.cuda.synchronize()
    fp4 = ctypes.CDLL(sys.argv[2])
    fp4.fp4_sweep_run.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
                                  ctypes.c_void_p]
    torch.cuda.init()
    x = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
    y = torch.randn(8192, 8192, dtype=torch.bfloat16, device="cuda")
    g = torch.Generator().manual_seed(0)
    w = torch.randint(0, 256, (N * K // 2,), dtype=torch.uint8, generator=g).cuda()
    sfw = torch.randint(0x30, 0x40, (sf_bytes(N, K),), dtype=torch.uint8, generator=g).cuda()
    a = torch.randint(0, 256, (128 * K // 2,), dtype=torch.uint8, generator=g).cuda()
    sfa = torch.randint(0x30, 0x40, (sf_bytes(M, K),), dtype=torch.uint8, generator=g).cuda()
    d = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")

    def run_fp4() -> None:
        fp4.fp4_sweep_run(0, a.data_ptr(), w.data_ptr(), d.data_ptr(), M, N, K, sfa.data_ptr(), sfw.data_ptr(), 1.0,
                          torch.cuda.current_stream().cuda_stream)

    def run_mm() -> None:
        torch.mm(x, y)

    ref = torch.mm(x, y)
    cap = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(cap):
        run_mm()
        cap.synchronize()
        with torch.cuda.graph(graph, stream=cap):
            run_mm()
    torch.cuda.synchronize()
    default = torch.cuda.Stream()
    rows = [{"stream": "default", "sms": torch.cuda.get_device_properties(0).multi_processor_count,
             "mm_ms": timed_ms(default, run_mm, 10), "fp4_ms": timed_ms(default, run_fp4, 20),
             "graph_mm_ms": timed_ms(default, graph.replay, 10),
             "smids_direct": smids(default, launch_probe), "smids_graph": smids(default, probe_graph.replay)}]
    for want in (2, 4, 10):
        got, mn, al = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        h = green.green_stream_create(want, ctypes.byref(got), ctypes.byref(mn), ctypes.byref(al))
        if h == 0:
            rows.append({"stream": "green", "want": want, "error": "create failed"})
            continue
        gs = torch.cuda.ExternalStream(h)
        green_graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(gs):
            launch_probe()
            gs.synchronize()
            with torch.cuda.graph(green_graph, stream=gs):
                launch_probe()
        gs.synchronize()
        with torch.cuda.stream(gs):
            out = torch.mm(x, y)
        gs.synchronize()
        rows.append({"stream": "green", "want": want, "sms": got.value, "min_part": mn.value, "align": al.value,
                     "mm_ms": timed_ms(gs, run_mm, 10), "fp4_ms": timed_ms(gs, run_fp4, 20),
                     "graph_mm_ms": timed_ms(gs, graph.replay, 10),
                     "mm_max_abs_diff": float((out.float() - ref.float()).abs().max()),
                     "smids_direct": smids(gs, launch_probe), "smids_graph": smids(gs, probe_graph.replay),
                     "smids_green_graph_on_green": smids(gs, green_graph.replay),
                     "smids_green_graph_on_default": smids(default, green_graph.replay)})
    for r in rows:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
