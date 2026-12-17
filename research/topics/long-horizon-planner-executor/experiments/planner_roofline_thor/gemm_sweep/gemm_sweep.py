"""NVFP4 GEMM instance sweep over the planner's decode shapes (Thor).

For every (shape, instance) cell: per-launch time with the weights cycled through enough
copies to exceed L2, weight bytes per launch, achieved GB/s, and the output difference
against the production instance for that shape on identical inputs.

Usage: python gemm_sweep.py LIB.so OUT.json
"""

import ctypes
import json
import statistics
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

L2_CYCLE_BYTES = 512 * 1024 * 1024
GPC_FREQ = Path("/sys/class/devfreq/gpu-gpc-0/cur_freq")


class ClockSampler:
    """Samples the GPC clock (MHz) every 2 ms on a thread between start() and stop()."""

    def __init__(self) -> None:
        self.samples: list[float] = []
        self._run = False
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while self._run:
            self.samples.append(int(GPC_FREQ.read_text()) / 1e6)
            time.sleep(0.002)

    def start(self) -> None:
        self.samples = []
        self._run = True
        self._thread = threading.Thread(target=self._loop)
        self._thread.start()

    def stop(self) -> tuple[float, float]:
        self._run = False
        assert self._thread is not None
        self._thread.join()
        return (min(self.samples), statistics.median(self.samples)) if self.samples else (float("nan"),) * 2
LAUNCHES_PER_REP = 20
REPS = 7
WARMUP = 5


@dataclass(frozen=True)
class Shape:
    name: str
    m: int
    n: int
    k: int
    production: str
    launches_per_call: int


# Decode shapes of one planner call at 8 frames (gemm_shapes_decode_n8.json grids).
SHAPES: list[Shape] = [
    Shape("gate_up", 4, 34816, 5120, "t128x128x256", 256),
    Shape("down", 4, 5120, 17408, "t128x128x256", 256),
    Shape("o_proj/out_proj", 4, 5120, 6144, "t128x128x256", 256),
    Shape("gdn_qkv", 4, 10240, 5120, "t128x128x256", 192),
    Shape("gdn_z", 4, 6144, 5120, "t128x128x256", 192),
    Shape("attn_q_gate", 4, 12288, 5120, "t128x128x256", 64),
    Shape("attn_kv", 4, 1024, 5120, "t128x128x256", 128),
    Shape("mtp_gate/up", 1, 17408, 5120, "t128x256x128", 24),
    Shape("lm_head_verify", 4, 248320, 5120, "t128x256x128", 4),
    Shape("lm_head_draft", 1, 248320, 5120, "t128x256x128", 12),
    # Dispatch threshold probes (not in the 8-frame call).
    Shape("gate_up_m16", 16, 34816, 5120, "t128x128x256", 0),
    Shape("gate_up_m64", 64, 34816, 5120, "t128x128x256", 0),
    Shape("down_m64", 64, 5120, 17408, "t128x128x256", 0),
]


@dataclass(frozen=True)
class Cell:
    shape: str
    m: int
    n: int
    k: int
    instance: str
    stages: int
    status: int
    us_per_launch: float
    us_spread: float
    weight_mb: float
    gbs: float
    max_abs_diff_vs_production: float
    exact_fraction_vs_production: float
    gpc_mhz_min: float
    gpc_mhz_median: float


def sf_bytes(rows: int, k: int) -> int:
    rows_pad = (rows + 127) // 128 * 128
    kb = (k // 16 + 3) // 4 * 4
    return rows_pad * kb


def make_weight(n: int, k: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    packed = torch.randint(0, 256, (n * k // 2,), dtype=torch.uint8, generator=gen).cuda()
    # ue4m3 scales in [0.5, 2): exponent bits 0x30..0x40 keep values finite.
    sf = torch.randint(0x30, 0x40, (sf_bytes(n, k),), dtype=torch.uint8, generator=gen).cuda()
    return packed, sf


class SweepLib:
    def __init__(self, path: Path) -> None:
        self.lib = ctypes.CDLL(str(path))
        self.lib.fp4_sweep_name.restype = ctypes.c_char_p
        self.lib.fp4_sweep_run.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p,
        ]
        self.names = [self.lib.fp4_sweep_name(i).decode() for i in range(self.lib.fp4_sweep_count())]

    def stages(self, i: int) -> int:
        return int(self.lib.fp4_sweep_stages(i))

    def run(self, i: int, act: torch.Tensor, w: torch.Tensor, d: torch.Tensor, m: int, n: int, k: int,
            sf_act: torch.Tensor, sf_w: torch.Tensor, stream: int) -> int:
        return int(self.lib.fp4_sweep_run(i, act.data_ptr(), w.data_ptr(), d.data_ptr(), m, n, k,
                                          sf_act.data_ptr(), sf_w.data_ptr(), 1.0, stream))


def sweep_shape(lib: SweepLib, s: Shape, gen: torch.Generator) -> list[Cell]:
    w_bytes = s.n * s.k // 2 + sf_bytes(s.n, s.k)
    copies = max(1, -(-L2_CYCLE_BYTES // w_bytes))
    weights = [make_weight(s.n, s.k, gen) for _ in range(copies)]
    act = torch.randint(0, 256, (max(s.m, 128) * s.k // 2,), dtype=torch.uint8, generator=gen).cuda()
    sf_act = torch.randint(0x30, 0x40, (sf_bytes(s.m, s.k),), dtype=torch.uint8, generator=gen).cuda()
    stream = torch.cuda.current_stream().cuda_stream

    outputs: dict[str, torch.Tensor] = {}
    timing: dict[str, tuple[int, float, float]] = {}
    clocks: dict[str, tuple[float, float]] = {}
    sampler = ClockSampler()
    for i, name in enumerate(lib.names):
        d = torch.zeros(s.m, s.n, dtype=torch.bfloat16, device="cuda")
        status = lib.run(i, act, weights[0][0], d, s.m, s.n, s.k, sf_act, weights[0][1], stream)
        torch.cuda.synchronize()
        if status != 0:
            timing[name] = (status, float("nan"), float("nan"))
            clocks[name] = (float("nan"), float("nan"))
            continue
        outputs[name] = d.clone()
        for j in range(WARMUP):
            w, sf = weights[j % copies]
            lib.run(i, act, w, d, s.m, s.n, s.k, sf_act, sf, stream)
        per_launch: list[float] = []
        sampler.start()
        for _ in range(REPS):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            for j in range(LAUNCHES_PER_REP):
                w, sf = weights[j % copies]
                lib.run(i, act, w, d, s.m, s.n, s.k, sf_act, sf, stream)
            stop.record()
            stop.synchronize()
            per_launch.append(start.elapsed_time(stop) * 1000.0 / LAUNCHES_PER_REP)
        clocks[name] = sampler.stop()
        timing[name] = (0, statistics.median(per_launch), max(per_launch) - min(per_launch))

    ref = outputs.get(s.production)
    cells: list[Cell] = []
    for i, name in enumerate(lib.names):
        status, us, spread = timing[name]
        diff = float("nan")
        exact = float("nan")
        if status == 0 and ref is not None:
            delta = (outputs[name].float() - ref.float()).abs()
            diff = float(delta.max())
            exact = float((delta == 0).float().mean())
        gbs = w_bytes / (us * 1e-6) / 1e9 if status == 0 else float("nan")
        cells.append(Cell(s.name, s.m, s.n, s.k, name, lib.stages(i), status, us, spread,
                          w_bytes / 1e6, gbs, diff, exact, *clocks[name]))
    del weights
    torch.cuda.empty_cache()
    return cells


def main() -> None:
    lib = SweepLib(Path(sys.argv[1]))
    out = Path(sys.argv[2])
    gen = torch.Generator().manual_seed(0)
    cells: list[Cell] = []
    for s in SHAPES:
        for c in sweep_shape(lib, s, gen):
            cells.append(c)
            print(f"{c.shape:16s} M={c.m} {c.instance:26s} st={c.stages} status={c.status} "
                  f"{c.us_per_launch:9.1f} us ±{c.us_spread:6.1f} {c.gbs:6.1f} GB/s "
                  f"diff={c.max_abs_diff_vs_production:.3g} exact={c.exact_fraction_vs_production:.4f} "
                  f"gpc={c.gpc_mhz_min:.0f}/{c.gpc_mhz_median:.0f} MHz",
                  flush=True)
    meta = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "launches_per_rep": LAUNCHES_PER_REP, "reps": REPS, "l2_cycle_bytes": L2_CYCLE_BYTES,
            "launches_per_call": {s.name: s.launches_per_call for s in SHAPES},
            "production": {s.name: s.production for s in SHAPES}}
    out.write_text(json.dumps({"meta": meta, "cells": [asdict(c) for c in cells]}, indent=1))


if __name__ == "__main__":
    main()
