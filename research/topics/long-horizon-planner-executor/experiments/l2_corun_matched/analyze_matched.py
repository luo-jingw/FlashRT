"""Residency-matched co-runner cells and the executor-pollution ncu cells.

A (nsys): planner prefill time per inference component (same assignment as ../l2_hit_profile/analyze_components.py)
in cells P_none, P_sleep, P_l2, P_dram, P_none2; executor tick time and time per single-pass L2-hit group in cells
E_none .. E_none2 (hit = 1 - DRAM fill / read sectors per kernel name, ../l2_hit_profile/data/E1s/ncu.csv); co-runner
throughput per cell from its own log.
B (ncu): planner prefill read sectors and DRAM fill per component, planner alone vs time-sliced beside the executor
(B_planner_alone, B_coloc_process), next to the cold / warm reference of ../l2_hit_profile (P8c, P8s).

usage: PYTHONPATH=../robocerebra_replay:../l2_hit_profile:../l2_component_sensitivity \
       python3 analyze_matched.py RUN_DIR OUT_JSON
"""
from __future__ import annotations

import csv
import json
import re
import sqlite3
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from analyze_components import COMPONENTS, cell_parts
from analyze_sensitivity import cell_times

HERE = Path(__file__).resolve().parent
PROFILE = HERE.parent / "l2_hit_profile" / "data" / "components.json"
E1S = HERE.parent / "l2_hit_profile" / "data" / "E1s" / "ncu.csv"
PLANNER_SQLITE = "Memory_Exploration_case1/planner_alone/planner.sqlite"
MODES = ("none", "sleep", "l2", "dram", "none2")
BUCKETS = ((0, 20), (20, 40), (40, 60), (60, 80), (80, 101))


@dataclass
class CorunStats:
    batches: int = 0
    median_gbps: float = 0.0
    min_gbps: float = 0.0
    max_gap_s: float = 0.0


@dataclass
class ExecStats:
    ticks: int = 0
    tick_ms_median: float = 0.0
    tick_ms_p99: float = 0.0
    kernel_ms_per_tick: float = 0.0
    bucket_ms_per_tick: list[float] = field(default_factory=list)


def corun_stats(path: Path) -> CorunStats:
    if not path.exists():
        return CorunStats()
    rows = [dict(kv.split("=") for kv in line.split()[1:]) for line in open(path) if line.startswith("batch")]
    if not rows:
        return CorunStats()
    g = [float(r["gbps"]) for r in rows]
    t = [int(r["wall_ns"]) for r in rows]
    gaps = [(b - a) / 1e9 for a, b in zip(t, t[1:])]
    return CorunStats(len(rows), statistics.median(g), min(g), max(gaps) if gaps else 0.0)


def short(name: str) -> str:
    """Join key for ncu and nsys kernel names: namespace qualifiers and parameters removed."""
    return re.sub(r"[A-Za-z_][A-Za-z0-9_]*::", "", name.split("(")[0]).replace(" ", "")[:60]


def exec_hit_by_name(path: Path) -> dict[str, float]:
    lines = open(path).read().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"ID"'))
    rows = list(csv.reader(line for line in lines[start:] if line.startswith('"')))
    head = rows[0]
    ni, ri, fi = (head.index(k) for k in ("Kernel Name", "lts__t_sectors_op_read.sum", "lts__d_sectors_fill_sysmem.sum"))
    acc: dict[str, list[float]] = {}
    for r in rows[2:]:
        if len(r) != len(head) or not r[ni]:
            continue
        a = acc.setdefault(short(r[ni]), [0.0, 0.0])
        a[0] += float(r[ri].replace(",", "") or 0)
        a[1] += float(r[fi].replace(",", "") or 0)
    return {k: 100.0 * (1 - f / rd) if rd else 0.0 for k, (rd, f) in acc.items()}


def exec_stats(path: Path, hit: dict[str, float]) -> ExecStats:
    db = sqlite3.connect(str(path))
    ticks = sorted(db.execute(
        "SELECT n.start, n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id "
        "WHERE COALESCE(n.text, s.value) = 'tick' AND n.end IS NOT NULL"))
    kernels = list(db.execute("SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                              "JOIN StringIds s ON k.demangledName = s.id"))
    if not ticks:
        return ExecStats()
    lens = sorted((e - s) / 1e6 for s, e in ticks)
    buckets = [0.0] * len(BUCKETS)
    total = 0.0
    for s, e, name in kernels:
        if not any(ts <= s < te for ts, te in ticks):
            continue
        d = (e - s) / 1e6
        total += d
        h = min(max(hit.get(short(name), 0.0), 0.0), 100.0)
        buckets[next(i for i, (lo, hi) in enumerate(BUCKETS) if lo <= h < hi)] += d
    n = len(ticks)
    p99 = lens[min(n - 1, int(round(0.99 * (n - 1))))]
    return ExecStats(n, statistics.median(lens), p99, total / n, [b / n for b in buckets])


def main() -> None:
    run, out = Path(sys.argv[1]), sys.argv[2]
    prof = json.load(open(PROFILE))

    # A: planner
    planner = {m: cell_times(run / f"P_{m}" / PLANNER_SQLITE) for m in MODES if (run / f"P_{m}" / PLANNER_SQLITE).exists()}
    corun = {f"{r}_{m}": corun_stats(run / f"{r}_{m}" / "corun.log") for r in ("P", "E") for m in MODES}
    print("== A planner: prefill wall ms per call, co-runner")
    for m, t in planner.items():
        c = corun[f"P_{m}"]
        print(f"{m:6s} calls={t.calls} kernels={t.kernels_per_call} wall={[round(w, 1) for w in t.wall_ms]} "
              f"kernel_total={sum(t.component_ms.values()):.1f}  corun batches={c.batches} "
              f"GB/s median={c.median_gbps:.1f} min={c.min_gbps:.1f} max_gap_s={c.max_gap_s:.2f}")
    alone = [planner[m] for m in ("none", "none2") if m in planner]
    ref = {comp: sum(t.component_ms[comp] for t in alone) / len(alone) for comp in COMPONENTS} if alone else {}
    rows = {}
    print(f"{'component':16s} {'hit%':>5s} {'DRAM GB':>7s} {'none ms':>8s} {'drift':>6s}"
          + "".join(f" {m:>13s}" for m in ("sleep", "l2", "dram")) + f" {'l2-sleep':>9s} {'dram-sleep':>10s}")
    for comp in COMPONENTS:
        if not ref:
            break
        vals = [t.component_ms[comp] for t in alone]
        drift = 100 * (max(vals) - min(vals)) / ref[comp] if ref[comp] else 0.0
        row = {"hit_pct": prof["P8s"][comp]["hit_pct"], "dram_gb": prof["P8s"][comp]["dram_gb"], "none_ms": ref[comp],
               "none_cells_ms": vals, "drift_pct": drift}
        line = f"{comp:16s} {row['hit_pct']:5.0f} {row['dram_gb']:7.2f} {ref[comp]:8.1f} {drift:5.1f}%"
        for m in ("sleep", "l2", "dram"):
            if m in planner:
                v = planner[m].component_ms[comp]
                row[m + "_ms"] = v
                line += f" {v:7.1f} {v / ref[comp] if ref[comp] else 0:4.2f}x"
        if "sleep" in planner:
            for m in ("l2", "dram"):
                if m in planner:
                    line += f" {row[m + '_ms'] - row['sleep_ms']:+9.1f}"
        print(line)
        rows[comp] = row

    # A: executor
    hit = exec_hit_by_name(E1S)
    execs = {m: exec_stats(run / f"E_{m}" / "exec.sqlite", hit) for m in MODES if (run / f"E_{m}" / "exec.sqlite").exists()}
    print("== A executor: ticks, tick ms median / p99, kernel ms per tick, kernel ms per tick by single-pass hit group")
    print("   groups:", [f"{lo}-{min(hi, 100)}%" for lo, hi in BUCKETS])
    for m, e in execs.items():
        c = corun[f"E_{m}"]
        print(f"{m:6s} n={e.ticks} {e.tick_ms_median:6.1f} / {e.tick_ms_p99:6.1f}  kernels {e.kernel_ms_per_tick:6.1f}  "
              f"{[round(b, 1) for b in e.bucket_ms_per_tick]}  corun GB/s median={c.median_gbps:.1f}")

    # B: ncu
    ncu = {}
    for a in ("planner_alone", "coloc_process"):
        p = run / f"B_{a}" / "ncu.csv"
        if p.exists() and p.stat().st_size > 0:
            ncu[a] = {c: {**asdict(v), "hit_pct": v.hit_pct()} for c, v in cell_parts(str(p)).items()}
    if ncu:
        print("== B: read GB / DRAM fill GB per component (P8s warm, P8c cold from ../l2_hit_profile)")
        cols = ["P8s", "P8c"] + list(ncu)
        src = {"P8s": prof["P8s"], "P8c": prof["P8c"], **ncu}
        print(f"{'component':16s}" + "".join(f" {c:>22s}" for c in cols))
        for comp in COMPONENTS:
            print(f"{comp:16s}" + "".join(f" {src[c][comp]['read_gb']:9.2f} {src[c][comp]['dram_gb']:6.2f} "
                                          f"{src[c][comp]['hit_pct']:4.0f}%" for c in cols))
        print(f"{'total':16s}" + "".join(f" {sum(v['read_gb'] for v in src[c].values()):9.2f} "
                                         f"{sum(v['dram_gb'] for v in src[c].values()):6.2f}      " for c in cols))
    json.dump({"planner": {m: asdict(t) for m, t in planner.items()}, "planner_components": rows,
               "executor": {m: asdict(e) for m, e in execs.items()}, "corunner": {k: asdict(v) for k, v in corun.items()},
               "ncu": ncu}, open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
