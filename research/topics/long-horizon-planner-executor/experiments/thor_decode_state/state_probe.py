"""Thor fast / slow state probe: GEMM and copy timings with machine signals, one row per window.

Each window (about 0.5 s): per-launch time of the lm_head-shape FP4 GEMM (M = 4, N = 248320, K = 5120) with the
production tiles and the narrow tile, device-to-device copy bandwidth of 1 GiB, GPC clock, /proc/vmstat deltas
(compaction, migration, THP), CPU ticks of the UVM kernel threads. Power comes from tegrastats (run_probe.sh).

usage: python state_probe.py LIBFP4_SWEEP.so DURATION_S OUT.jsonl
"""
from __future__ import annotations

import ctypes
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

GPC_FREQ = Path("/sys/class/devfreq/gpu-gpc-0/cur_freq")
VMSTAT_KEYS = ("compact_stall", "compact_migrate_scanned", "compact_isolated", "pgmigrate_success", "pgmigrate_fail",
               "thp_fault_alloc", "thp_fault_fallback", "thp_collapse_alloc", "pgmajfault")
INSTANCES = {"t128x128x256": 0, "t128x256x128": 1, "t128x64x512": 10}
M, N, K = 4, 248320, 5120
LAUNCHES = 4
COPY_BYTES = 1 << 30


@dataclass(frozen=True)
class Window:
    t: float
    gemm_us: dict[str, float]
    copy_gbs: float
    gpc_mhz: float
    vmstat_delta: dict[str, int]
    uvm_ticks_delta: int


def vmstat() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        k, v = line.split()
        if k in VMSTAT_KEYS:
            out[k] = int(v)
    return out


def uvm_pids() -> list[int]:
    pids: list[int] = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if "UVM" in (p / "comm").read_text():
                    pids.append(int(p.name))
            except OSError:
                continue
    return pids


def uvm_ticks(pids: list[int]) -> int:
    total = 0
    for pid in pids:
        try:
            f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            total += int(f[11]) + int(f[12])  # utime + stime
        except OSError:
            continue
    return total


def sf_bytes(rows: int, k: int) -> int:
    return (rows + 127) // 128 * 128 * ((k // 16 + 3) // 4 * 4)


def main() -> None:
    lib = ctypes.CDLL(sys.argv[1])
    lib.fp4_sweep_run.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
                                  ctypes.c_void_p]
    duration, out_path = float(sys.argv[2]), Path(sys.argv[3])
    g = torch.Generator().manual_seed(0)
    w = torch.randint(0, 256, (N * K // 2,), dtype=torch.uint8, generator=g).cuda()
    sfw = torch.randint(0x30, 0x40, (sf_bytes(N, K),), dtype=torch.uint8, generator=g).cuda()
    a = torch.randint(0, 256, (128 * K // 2,), dtype=torch.uint8, generator=g).cuda()
    sfa = torch.randint(0x30, 0x40, (sf_bytes(M, K),), dtype=torch.uint8, generator=g).cuda()
    d = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
    src = torch.empty(COPY_BYTES, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    stream = torch.cuda.current_stream().cuda_stream
    pids = uvm_pids()
    t0 = time.time()
    vm_prev, uvm_prev = vmstat(), uvm_ticks(pids)
    with out_path.open("w") as out:
        out.write(json.dumps({"kind": "meta", "uvm_pids": pids, "instances": INSTANCES}) + "\n")
        while time.time() - t0 < duration:
            gemm_us: dict[str, float] = {}
            for name, idx in INSTANCES.items():
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(LAUNCHES):
                    lib.fp4_sweep_run(idx, a.data_ptr(), w.data_ptr(), d.data_ptr(), M, N, K, sfa.data_ptr(),
                                      sfw.data_ptr(), 1.0, stream)
                e.record()
                e.synchronize()
                gemm_us[name] = s.elapsed_time(e) * 1e3 / LAUNCHES
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            dst.copy_(src)
            e.record()
            e.synchronize()
            copy_gbs = 2 * COPY_BYTES / (s.elapsed_time(e) * 1e-3) / 1e9
            vm, uvm = vmstat(), uvm_ticks(pids)
            win = Window(time.time() - t0, gemm_us, copy_gbs, int(GPC_FREQ.read_text()) / 1e6,
                         {k: vm[k] - vm_prev.get(k, 0) for k in vm}, uvm - uvm_prev)
            vm_prev, uvm_prev = vm, uvm
            out.write(json.dumps({"kind": "window", **asdict(win)}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
