"""Per-kernel roofline table for one planner call: nsys times joined with ncu counters.

Both captures profile the same timed call of the replay (run_ncu.sh, run_nsys.sh). Kernels are joined on
(stage, kernel name, grid): nsys gives the launches and time per call (durations summed within the stage); ncu profiles
the first launches of the stage, and its counters per launch of one (name, grid) are scaled by the nsys launch count of
that (name, grid). One kernel name runs several weight shapes (the FP4 GEMM reads a 715 MB lm_head and 18 MB
projections), so a per-name mean over a short sample is biased by the sample's shape mix; the grid identifies the shape.
The two captures are separate runs of the replay, and the timing-dependent memory selection can change the prompt by a
few tokens (1016 vs 1014 prefill rows at n8), so grids match when every dimension agrees within GRID_TOL (1 %); the
counters of the matched ncu grid are used unscaled. Launches with no matching (name, grid) are reported as uncovered_ms (their time, no counters). ncu is not used
for time. Rows are per (stage, name); achieved rates and the floor cover the covered launches only.

Per kernel name:
- dram_bytes = 32 x (lts__d_sectors_fill_sysmem + lts__t_sectors_op_write). Reads are L2 fills from LPDDR5X; writes
  are L2 write sectors, exact for coalesced 16-bit stores and an upper bound for narrow stores (README, phase 2).
- flop = tensor-core ops (fp4, fp8/fp6/fp4 mixed, bf16, fp16 paths) + FP32 SIMT ops (2 x FFMA + FADD + FMUL).
- floor_ms = max(dram_bytes / bw, fp4_ops / fp4_peak, (bf16 + fp16 + fp8 ops) / bf16_peak, fp32_ops / fp32_peak), with
  the ceilings of ceilings.json (bw = dram_read; fp32_peak = SMs x 128 lanes x 2 x GPC clock, computed).
- headroom_ms = (time_ms - uncovered_ms) - floor_ms.

usage: PYTHONPATH=../robocerebra_replay python kernel_table.py SCENARIO NSYS.sqlite NCU.csv[,NCU.csv...] CEILINGS.json OUT.json
  (several ncu captures of one stage, e.g. one per prefill chunk, are merged; a (stage, name, grid) seen in more than
  one capture is averaged over all its profiled launches)
"""
from __future__ import annotations

import csv
import sqlite3
import json
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from stage_breakdown import STAGES, Kernel, category, load

SECTOR = 32
GRID_TOL = 0.01


@dataclass(frozen=True)
class Ceilings:
    bw_gbs: float
    fp4_tflops: float
    bf16_tflops: float
    fp32_tflops: float


@dataclass(frozen=True)
class NcuCounters:
    """Per launch (mean over the profiled launches of one kernel name)."""
    kernels: int              # profiled launches
    fill_sectors: float
    write_sectors: float
    fp4_ops: float
    mixed_ops: float          # fp4/fp6/fp8 mixed path (MTP head, FP8 KV attention)
    half_ops: float           # bf16 + fp16 tensor paths
    fp32_ops: float           # 2 x FFMA (FADD / FMUL not counted)
    warps_active_pct: float


@dataclass(frozen=True)
class KernelRow:
    scenario: str
    stage: str
    name: str
    category: str
    launches: int
    time_ms: float
    dram_mb: float
    gflop: float
    intensity: float          # flop / dram byte
    achieved_gbs: float
    achieved_tflops: float
    floor_ms: float
    bound: str                # "memory" | "fp4" | "half" | "fp32"
    headroom_ms: float
    warps_active_pct: float
    uncovered_ms: float       # time of launches whose (name, grid) ncu did not profile


def read_ceilings(path: Path) -> Ceilings:
    d = json.loads(path.read_text())
    c = {x["name"]: x["value"] for x in d["ceilings"]}
    gpc_hz = next(n["cur_hz"] for n in d["clock_state"]["gpu"] if n["name"] == "gpu-gpc-0")
    return Ceilings(c["dram_read"], c["fp4_tc"], c["bf16_tc"], d["sm_count"] * 128 * 2 * gpc_hz / 1e12)


def short(name: str) -> str:
    """Join key for nsys and ncu names, which spell namespaces and template arguments differently
    (`flash_rt::kernels::::f<...>(...)` vs `flash_rt::<unnamed>::f(...)`): template arguments removed, then parameters,
    then the last `::` component. Template variants of one function share a key."""
    prev = None
    while prev != name:
        prev, name = name, re.sub(r"<[^<>]*>", "", name)
    return name.split("(")[0].split("::")[-1].removeprefix("void ").strip()


def nsys_times(path: Path) -> dict[tuple[str, str, str], tuple[int, float, str]]:
    """(stage, short name, grid) -> (launches, ms, category) for the captured call(s), averaged per call. The category
    is taken from the full nsys name (namespaces kept); grid is spelled as ncu spells it, "(x, y, z)"."""
    ranges, _ = load(str(path))
    calls = max(1, sum(1 for r in ranges if r[0] == "prefill"))
    db = sqlite3.connect(str(path))
    out: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0, 0.0])
    cats: dict[tuple[str, str, str], str] = {}
    for start, end, name, gx, gy, gz in db.execute(
            "SELECT k.start, k.end, s.value, k.gridX, k.gridY, k.gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON k.demangledName = s.id"):
        stage = next((t for t, s0, e0 in ranges if s0 <= start < e0), None)
        if stage is None:
            continue
        key = (stage, short(name), f"({gx}, {gy}, {gz})")
        acc = out[key]
        acc[0] += 1
        acc[1] += (end - start) / 1e6
        cats.setdefault(key, category(name))
    return {key: (int(v[0] // calls), v[1] / calls, cats[key]) for key, v in out.items()}


def _num(v: str) -> float:
    v = v.replace(",", "").strip()
    return float(v) if v not in ("", "n/a") else 0.0


def ncu_counters(paths: list[Path]) -> dict[tuple[str, str, str], NcuCounters]:
    acc: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0] * 8)
    for path in paths:
        _accumulate(path, acc)
    return {k: NcuCounters(int(v[0]), *(x / v[0] for x in v[1:8])) for k, v in acc.items()}


def _accumulate(path: Path, acc: dict[tuple[str, str, str], list[float]]) -> None:
    rows = list(csv.reader(path.open()))
    head = rows[0]
    nvtx_cols = [i for i, h in enumerate(head) if "NVTX" in h or "Push/Pop" in h or h.startswith("thread Domain")]
    assert nvtx_cols, f"no NVTX column in {path}; columns: {head[:20]}"
    col = {h: i for i, h in enumerate(head)}
    for r in rows[2:]:
        if len(r) != len(head):
            continue
        ctx = " ".join(r[i] for i in nvtx_cols)
        stage = next((s for s in STAGES if s in ctx), None)
        if stage is None:
            continue
        g = lambda m: _num(r[col[m]]) if m in col else 0.0
        a = acc[(stage, short(r[col["Kernel Name"]]), r[col["Grid Size"]])]
        a[0] += 1
        a[1] += g("lts__d_sectors_fill_sysmem.sum")
        a[2] += g("lts__t_sectors_op_write.sum")
        a[3] += g("sm__ops_path_tensor_src_fp4_dst_fp32.sum")
        a[4] += g("sm__ops_path_tensor_src_fp4_fp6_fp8_dst_fp32.sum")
        a[5] += g("sm__ops_path_tensor_src_bf16_dst_fp32.sum") + g("sm__ops_path_tensor_src_fp16_dst_fp32.sum")
        a[6] += 2 * g("sm__sass_thread_inst_executed_op_ffma_pred_on.sum")
        a[7] += g("sm__warps_active.avg.pct_of_peak_sustained_active")


def match_grid(counters: dict[tuple[str, str, str], NcuCounters], stage: str, name: str,
               grid: str) -> NcuCounters | None:
    """ncu counters of (stage, name) whose grid equals `grid` within GRID_TOL in every dimension; exact match first."""
    if (stage, name, grid) in counters:
        return counters[(stage, name, grid)]
    g = [int(x) for x in grid.strip("()").split(",")]
    for (st, nm, gr), c in counters.items():
        if st != stage or nm != name:
            continue
        h = [int(x) for x in gr.strip("()").split(",")]
        if all(abs(a - b) <= GRID_TOL * max(a, b) for a, b in zip(g, h)):
            return c
    return None


def build_table(scenario: str, nsys_sqlite: Path, ncu_csvs: list[Path], ceilings: Ceilings) -> list[KernelRow]:
    times = nsys_times(nsys_sqlite)
    counters = ncu_counters(ncu_csvs)
    # per (stage, name): launches, time, uncovered time, covered time, bytes, fp4, mixed, half, fp32, warps x time
    agg: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0] * 10)
    cats: dict[tuple[str, str], str] = {}
    for (stage, name, grid), (n, t, cat) in times.items():
        if n == 0:
            continue
        a = agg[(stage, name)]
        cats.setdefault((stage, name), cat)
        a[0] += n
        a[1] += t
        c = match_grid(counters, stage, name, grid)
        if c is None:
            a[2] += t
            continue
        a[3] += t
        a[4] += SECTOR * (c.fill_sectors + c.write_sectors) * n
        a[5] += c.fp4_ops * n
        a[6] += c.mixed_ops * n
        a[7] += c.half_ops * n
        a[8] += c.fp32_ops * n
        a[9] += c.warps_active_pct * t
    rows: list[KernelRow] = []
    for (stage, name), a in sorted(agg.items()):
        n, t, unc, tc, b, fp4, mixed, half, fp32, wt = a
        flop = fp4 + mixed + half + fp32
        floors = {"memory": b / (ceilings.bw_gbs * 1e9) * 1e3,
                  "fp4": fp4 / (ceilings.fp4_tflops * 1e12) * 1e3,
                  "half": (half + mixed) / (ceilings.bf16_tflops * 1e12) * 1e3,
                  "fp32": fp32 / (ceilings.fp32_tflops * 1e12) * 1e3}
        bound = max(floors, key=floors.get) if tc else "uncovered"
        floor = floors.get(bound, 0.0)
        rows.append(KernelRow(scenario, stage, name, cats[(stage, name)], int(n), t, b / 1e6, flop / 1e9,
                              flop / b if b else 0.0, b / (tc * 1e6) if tc else 0.0, flop / (tc * 1e9) if tc else 0.0,
                              floor, bound, tc - floor, wt / tc if tc else 0.0, unc))
    return rows


def print_summary(rows: list[KernelRow]) -> None:
    for stage in STAGES:
        rs = [r for r in rows if r.stage == stage]
        if not rs:
            continue
        print(f"== {stage}: {sum(r.time_ms for r in rs):.1f} ms, {len(rs)} kernel names; uncovered "
              f"{sum(r.uncovered_ms for r in rs):.1f} ms")
        by: dict[str, list[KernelRow]] = defaultdict(list)
        for r in rs:
            by[r.category].append(r)
        print(f"   {'category':18s} {'ms':>8s} {'MB':>8s} {'GFLOP':>8s} {'FLOP/B':>7s} {'GB/s':>6s} {'TFLOPS':>7s} "
              f"{'floor':>7s} {'headroom':>8s}")
        for cat, xs in sorted(by.items(), key=lambda kv: -sum(r.time_ms for r in kv[1])):
            t = sum(r.time_ms for r in xs); mb = sum(r.dram_mb for r in xs); gf = sum(r.gflop for r in xs)
            fl = sum(r.floor_ms for r in xs); tc = t - sum(r.uncovered_ms for r in xs)
            print(f"   {cat:18s} {t:8.1f} {mb:8.1f} {gf:8.1f} {gf * 1e3 / mb if mb else 0:7.1f} "
                  f"{mb / tc if tc else 0:6.0f} {gf / tc if tc else 0:7.1f} {fl:7.1f} {tc - fl:8.1f}")


def main() -> None:
    scenario, nsys_sqlite, ceil_json, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[5])
    ncu_csvs = [Path(x) for x in sys.argv[3].split(",")]
    rows = build_table(scenario, nsys_sqlite, ncu_csvs, read_ceilings(ceil_json))
    print_summary(rows)
    out.write_text(json.dumps([asdict(r) for r in rows], indent=1))


if __name__ == "__main__":
    main()
