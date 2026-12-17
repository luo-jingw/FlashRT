"""Per-kernel duration and thread-block residency bounds of one planner call, by stage, from an nsys SQLite export.

A planner kernel blocks a co-running executor (MPS with priority) for as long as its already-resident thread blocks
run, so the residency of a block matters, not the kernel duration. Bounds per launch:
- upper = kernel duration;
- lower = duration / waves, waves = ceil(grid / (SMS x blocks_per_sm)), blocks_per_sm = min(32, 2048 // threads,
  65536 // (regs x threads)); shared memory is ignored, which can only raise blocks_per_sm, so this stays a lower bound.

usage: python kernel_lengths.py OUT.json NAME=PLANNER.sqlite [NAME=PLANNER.sqlite ...]
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import sys
from dataclasses import asdict, dataclass

SMS = 20
STAGES = ("prefill", "decode")
LONG_MS = 2.0


@dataclass(frozen=True)
class Launch:
    stage: str
    name: str
    dur_ms: float
    grid: int
    threads: int
    regs: int
    lower_ms: float


@dataclass
class NameRow:
    stage: str
    name: str
    launches: int
    total_ms: float
    max_dur_ms: float
    max_lower_ms: float
    grid_min: int
    grid_max: int


@dataclass
class StageSummary:
    stage: str
    wall_ms: float
    kernel_ms: float
    launches: int
    long_launches: int          # lower bound >= LONG_MS
    long_kernel_ms: float
    max_lower_ms: float
    p99_lower_ms: float
    top: list[NameRow]


def short(name: str) -> str:
    s = name.split("(")[0]
    while "<" in s:
        s2 = re.sub(r"<[^<>]*>", "", s)
        if s2 == s:
            break
        s = s2
    return s.strip().split("::")[-1][:60] or name[:60]


def lower_bound(dur_ms: float, grid: int, threads: int, regs: int) -> float:
    per_sm = min(32, 2048 // max(threads, 1), 65536 // max(regs * threads, 1))
    per_sm = max(per_sm, 1)
    waves = math.ceil(grid / (SMS * per_sm))
    return dur_ms / max(waves, 1)


def load(path: str) -> tuple[dict[str, float], list[Launch]]:
    db = sqlite3.connect(path)
    ranges = {}
    for text, s, e in db.execute(
            "SELECT COALESCE(n.text, st.value), n.start, n.end FROM NVTX_EVENTS n "
            "LEFT JOIN StringIds st ON n.textId = st.id WHERE n.end IS NOT NULL"):
        if text in STAGES:
            ranges[text] = (s, e)
    out = []
    for s, e, name, gx, gy, gz, bx, by, bz, regs in db.execute(
            "SELECT k.start, k.end, st.value, gridX, gridY, gridZ, blockX, blockY, blockZ, registersPerThread "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds st ON k.demangledName = st.id"):
        stage = next((g for g, (rs, re_) in ranges.items() if rs <= s < re_), None)
        if stage is None:
            continue
        dur = (e - s) / 1e6
        grid, thr = gx * gy * gz, bx * by * bz
        out.append(Launch(stage, short(name), dur, grid, thr, regs, lower_bound(dur, grid, thr, regs)))
    walls = {g: (e - s) / 1e6 for g, (s, e) in ranges.items()}
    return walls, out


def summarize(walls: dict[str, float], ls: list[Launch]) -> list[StageSummary]:
    res = []
    for g in STAGES:
        xs = [l for l in ls if l.stage == g]
        if not xs:
            continue
        rows: dict[str, NameRow] = {}
        for l in xs:
            r = rows.setdefault(l.name, NameRow(g, l.name, 0, 0.0, 0.0, 0.0, l.grid, l.grid))
            r.launches += 1
            r.total_ms += l.dur_ms
            r.max_dur_ms = max(r.max_dur_ms, l.dur_ms)
            r.max_lower_ms = max(r.max_lower_ms, l.lower_ms)
            r.grid_min, r.grid_max = min(r.grid_min, l.grid), max(r.grid_max, l.grid)
        lows = sorted(l.lower_ms for l in xs)
        long_ = [l for l in xs if l.lower_ms >= LONG_MS]
        top = sorted(rows.values(), key=lambda r: -r.max_lower_ms)[:12]
        for r in top:
            r.total_ms, r.max_dur_ms, r.max_lower_ms = round(r.total_ms, 2), round(r.max_dur_ms, 3), round(r.max_lower_ms, 3)
        res.append(StageSummary(g, round(walls[g], 1), round(sum(l.dur_ms for l in xs), 1), len(xs), len(long_),
                                round(sum(l.dur_ms for l in long_), 1), round(lows[-1], 3),
                                round(lows[int(0.99 * (len(lows) - 1))], 3), top))
    return res


def main() -> None:
    out_path, specs = sys.argv[1], sys.argv[2:]
    result = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        walls, ls = load(path)
        result[name] = [asdict(s) for s in summarize(walls, ls)]
        for s in result[name]:
            print(f"\n== {name} {s['stage']}: wall {s['wall_ms']} ms, kernels {s['kernel_ms']} ms, {s['launches']} launches, "
                  f"lower>= {LONG_MS} ms: {s['long_launches']} launches / {s['long_kernel_ms']} ms, "
                  f"max lower {s['max_lower_ms']}, p99 lower {s['p99_lower_ms']}")
            for r in s["top"][:8]:
                print(f"   {r['name']:<45} n={r['launches']:<4} total={r['total_ms']:<8} maxdur={r['max_dur_ms']:<8} "
                      f"maxlower={r['max_lower_ms']:<8} grid={r['grid_min']}-{r['grid_max']}")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
