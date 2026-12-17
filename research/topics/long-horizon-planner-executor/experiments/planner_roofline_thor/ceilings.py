"""Thor ceilings for the planner roofline: DRAM bandwidth and tensor-core throughput.

Each ceiling is measured `repeats` times; each sample times `iters` back-to-back launches with CUDA events after a
warm-up. Inputs are larger than L2, so every launch streams from DRAM.

- dram_copy: `dst.copy_(src)` on a 1 GiB bf16 tensor; bytes = 2 x size (read + write).
- dram_read: `src.sum()` on the same tensor; bytes = size (the scalar write is negligible).
- fp4 GEMM: `fp4_w4a16_gemm_sm120_bf16out` (the planner's prefill GEMM) over a shape sweep (FP4_SHAPES); FLOP = 2MNK.
  The ceiling `fp4_tc` is the highest median over the sweep, i.e. the best this kernel reaches on Thor.
- bf16 GEMM: `torch.matmul` bf16 over BF16_SHAPES; the ceiling `bf16_tc` is the highest median.
Every swept shape is also written as its own entry (name `fp4@M,N,K` / `bf16@M,N,K`).

Usage: python ceilings.py OUT_JSON [--repeats 5]
"""
from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch

from flash_rt import flash_rt_kernels as fvk
from flash_rt.hardware.jetson_clock_state import report_jetson_clock_state


@dataclass(frozen=True)
class Ceiling:
    name: str
    value: float                 # median over samples
    unit: str                    # "GB/s" | "TFLOPS"
    samples: tuple[float, ...]
    shape: str


def _time_ms(fn: Callable[[], None], iters: int) -> float:
    """Mean ms per launch over `iters` launches, after 3 warm-up launches."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _swz_bytes(rows: int, cols: int) -> int:
    """Swizzled NVFP4 scale-factor bytes, as in Qwen36TorchFrontendRtx._swz_bytes."""
    return ((rows + 127) // 128) * ((cols // 16 + 3) // 4) * 512


def _nvfp4(rows: int, cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random bf16 matrix quantized to swizzled NVFP4 with the planner's quantize kernel."""
    x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
    packed = torch.empty(rows, cols // 2, device="cuda", dtype=torch.uint8)
    sf = torch.zeros(_swz_bytes(rows, cols), device="cuda", dtype=torch.uint8)
    fvk.quantize_bf16_to_nvfp4_swizzled(x.data_ptr(), packed.data_ptr(), sf.data_ptr(), rows, cols,
                                        torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return packed, sf


def _ceiling(name: str, unit: str, shape: str, amount: float, fn: Callable[[], None], repeats: int,
             iters: int) -> Ceiling:
    """amount: bytes for GB/s, FLOP for TFLOPS."""
    scale = 1e9 if unit == "GB/s" else 1e12
    samples = tuple(amount / (_time_ms(fn, iters) * 1e-3) / scale for _ in range(repeats))
    return Ceiling(name, statistics.median(samples), unit, samples, shape)


# Planner prefill GEMM shapes (N, K) at 1024 / 4096 prompt rows, plus square shapes.
FP4_SHAPES: tuple[tuple[int, int, int], ...] = tuple(
    (M, N, K) for M in (1024, 4096) for N, K in ((10240, 5120), (17408, 5120), (5120, 17408), (5120, 6144))
) + ((2048, 2048, 2048), (4096, 4096, 4096), (8192, 8192, 8192))
BF16_SHAPES: tuple[tuple[int, int, int], ...] = ((1024, 17408, 5120), (4096, 4096, 4096), (8192, 8192, 8192))


def measure_ceilings(repeats: int) -> list[Ceiling]:
    out: list[Ceiling] = []
    n = 1 << 29                                        # 1 GiB of bf16
    src = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    dst = torch.empty_like(src)
    size = n * 2
    out.append(_ceiling("dram_copy", "GB/s", "1 GiB bf16", 2 * size, lambda: dst.copy_(src), repeats, 10))
    out.append(_ceiling("dram_read", "GB/s", "1 GiB bf16", size, lambda: src.sum(), repeats, 10))
    del src, dst
    torch.cuda.empty_cache()

    s = torch.cuda.current_stream().cuda_stream
    fp4: list[Ceiling] = []
    for M, N, K in FP4_SHAPES:
        a, sfa = _nvfp4(M, K)
        b, sfb = _nvfp4(N, K)
        d = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)

        def gemm(a=a, b=b, d=d, sfa=sfa, sfb=sfb, M=M, N=N, K=K) -> None:
            fvk.fp4_w4a16_gemm_sm120_bf16out(a.data_ptr(), b.data_ptr(), d.data_ptr(), M, N, K, sfa.data_ptr(),
                                             sfb.data_ptr(), 1.0, s)
        fp4.append(_ceiling(f"fp4@{M},{N},{K}", "TFLOPS", f"M={M} N={N} K={K}", 2.0 * M * N * K, gemm, repeats, 10))
        del a, b, d, sfa, sfb
    best = max(fp4, key=lambda c: c.value)
    out.append(Ceiling("fp4_tc", best.value, "TFLOPS", best.samples, best.shape))
    bf16: list[Ceiling] = []
    for M, N, K in BF16_SHAPES:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        y = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
        bf16.append(_ceiling(f"bf16@{M},{N},{K}", "TFLOPS", f"M={M} N={N} K={K}", 2.0 * M * N * K,
                             lambda x=x, y=y: torch.matmul(x, y), repeats, 10))
        del x, y
    best = max(bf16, key=lambda c: c.value)
    out.append(Ceiling("bf16_tc", best.value, "TFLOPS", best.samples, best.shape))
    return out + fp4 + bf16


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    clock = report_jetson_clock_state()
    ceilings = measure_ceilings(args.repeats)
    for c in ceilings:
        print(f"{c.name:20s} {c.value:9.1f} {c.unit:7s} {c.shape:28s} samples {[round(v, 1) for v in c.samples]}")
    args.out.write_text(json.dumps({"device": torch.cuda.get_device_name(),
                                    "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
                                    "clock_state": clock.to_dict(),
                                    "ceilings": [asdict(c) for c in ceilings]}, indent=1))


if __name__ == "__main__":
    main()
