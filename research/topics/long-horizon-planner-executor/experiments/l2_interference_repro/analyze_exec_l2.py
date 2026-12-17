"""Per-kernel exposure of the executor tick to L2 pollution and to DRAM bandwidth contention.

Joins the ncu run of one tick alone (per-kernel L2 hit rate) with nsys runs of 20 ticks alone and beside a copy
co-runner, and prints, per L2-hit-rate bucket: share of tick time alone, and time per tick in each nsys run.

usage: python analyze_exec_l2.py NCU_CSV ALONE.sqlite CORUN_L2.sqlite CORUN_DRAM.sqlite
"""
from __future__ import annotations

import collections
import csv
import re
import sqlite3
import sys
from dataclasses import dataclass

BUCKETS = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 101)]


@dataclass
class NcuKernel:
    time_ns: float
    hit_pct: float


def short(name: str) -> str:
    """Join key for ncu and nsys names: ncu drops some namespaces, so all namespace qualifiers are removed."""
    return re.sub(r"[A-Za-z_][A-Za-z0-9_]*::", "", name.split("(")[0]).replace(" ", "")[:60]


def read_ncu(path: str) -> dict[str, NcuKernel]:
    lines = open(path).read().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"ID"'))
    rows = list(csv.reader(line for line in lines[start:] if line.startswith('"')))
    head = rows[0]
    name_i, dur_i, hit_i = (head.index(k) for k in ("Kernel Name", "gpu__time_duration.sum",
                                                    "lts__t_sector_hit_rate.pct"))
    acc: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    for r in rows[2:]:
        if len(r) != len(head):
            continue
        d = float(r[dur_i].replace(",", "") or 0)
        h = float(r[hit_i].replace(",", "") or 0)
        a = acc[short(r[name_i])]
        a[0] += d
        a[1] += d * h
    return {k: NcuKernel(v[0], v[1] / v[0] if v[0] else 0.0) for k, v in acc.items()}


def read_nsys(path: str) -> tuple[dict[str, float], int]:
    con = sqlite3.connect(path)
    q = ("SELECT s.value, k.end - k.start FROM CUPTI_ACTIVITY_KIND_KERNEL k "
         "JOIN StringIds s ON s.id = k.demangledName")
    acc: dict[str, float] = collections.defaultdict(float)
    for name, dur in con.execute(q):
        acc[short(name)] += dur
    ticks = con.execute("SELECT COUNT(*) FROM NVTX_EVENTS WHERE text = 'tick'").fetchone()[0]
    return acc, max(ticks, 1)


def bucket(hit: float) -> int:
    hit = min(max(hit, 0.0), 100.0)
    return next(i for i, (lo, hi) in enumerate(BUCKETS) if lo <= hit < hi)


def main() -> None:
    ncu = read_ncu(sys.argv[1])
    runs = [read_nsys(p) for p in sys.argv[2:5]]
    labels = ["alone", "corun_l2", "corun_dram"]
    print("ticks per run:", [t for _, t in runs])
    per = [[0.0] * len(BUCKETS) for _ in runs]
    unmatched = [0.0] * len(runs)
    for j, (acc, ticks) in enumerate(runs):
        for name, ns in acc.items():
            k = ncu.get(name)
            if k is None:
                unmatched[j] += ns / ticks / 1e6
                continue
            per[j][bucket(k.hit_pct)] += ns / ticks / 1e6
    print(f"{'L2 hit (ncu alone)':>20} " + " ".join(f"{x:>12}" for x in labels) + "  l2/alone  dram/alone")
    for i, (lo, hi) in enumerate(BUCKETS):
        a, b, c = (per[j][i] for j in range(3))
        print(f"{f'{lo}-{min(hi, 100)}%':>20} " + " ".join(f"{x:12.2f}" for x in (a, b, c))
              + f"  {b / a if a else 0:8.2f}  {c / a if a else 0:10.2f}")
    tot = [sum(p) for p in per]
    print(f"{'kernel ms / tick':>20} " + " ".join(f"{x:12.2f}" for x in tot)
          + f"  {tot[1] / tot[0]:8.2f}  {tot[2] / tot[0]:10.2f}")
    print("unmatched ms / tick:", [round(u, 2) for u in unmatched])


if __name__ == "__main__":
    main()
