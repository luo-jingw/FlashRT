"""Join the executor's and the planner's nsys reports of one replay cell (same profile window, aligned by each
session's UTC start) and decompose every executor tick.

Per executor tick (NVTX range "tick"; kernels whose start lies inside it):
  tick_ms     the NVTX range
  lead_ms     tick start -> first executor kernel start (CPU work, launch, and any wait before the first kernel)
  busy_ms     union of the executor's kernel intervals
  gap_ms      first kernel start -> last kernel end, minus busy: the executor's GPU work is queued but not running
  tail_ms     last kernel end -> tick end
  ratio       sum of kernel durations / the same kernels' median durations in the reference cell (by position in
              the tick's kernel sequence; only ticks with the reference's kernel count)
  busy_ovl    fraction of busy time during which a planner kernel is also running
  gap_ovl     fraction of gap time during which a planner kernel is running
  phase       the planner NVTX phase (preprocess / vit / prefill / decode) containing the tick's midpoint, else "idle"
Per cell, also the planner kernels that run during executor gaps, ranked by the gap time they cover.

usage: python analyze_profile.py CELL_DIR REFERENCE_CELL_DIR OUT.json
CELL_DIR holds executor.nsys-rep and, for co-location arms, planner.nsys-rep (exported to .sqlite when missing).
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

PHASES = ("preprocess", "vit", "prefill", "decode")


@dataclass
class Report:
    t0_ns: int
    k_start: np.ndarray
    k_end: np.ndarray
    k_name: np.ndarray
    ranges: dict[str, np.ndarray]  # NVTX text -> (n, 2) absolute ns


@dataclass
class TickRow:
    phase: str
    tick_ms: float
    lead_ms: float
    busy_ms: float
    gap_ms: float
    tail_ms: float
    ratio: float
    busy_ovl: float
    gap_ovl: float
    n_kernels: int


def load_report(rep: Path) -> Report:
    db = rep.with_suffix(".sqlite")
    if not db.exists():
        subprocess.run(["nsys", "export", "--type", "sqlite", "-o", str(db), str(rep)], check=True,
                       stdout=subprocess.DEVNULL)
    c = sqlite3.connect(db)
    t0 = int(c.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0])
    names = dict(c.execute("select id, value from StringIds"))
    k = np.array(c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall(),
                 dtype=np.int64).reshape(-1, 3)
    ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for s, e, text, tid in c.execute("select start, end, text, textId from NVTX_EVENTS where end is not null"):
        label = text if text is not None else names.get(tid, "")
        ranges[label].append((s + t0, e + t0))
    name_arr = np.array([names.get(int(i), "") for i in k[:, 2]], dtype=object)
    return Report(t0, k[:, 0] + t0, k[:, 1] + t0, name_arr,
                  {lab: np.array(v, dtype=np.int64) for lab, v in ranges.items()})


class Coverage:
    """Union of intervals; covered(a, b) = length of [a, b] inside the union (vectorised)."""

    def __init__(self, starts: np.ndarray, ends: np.ndarray) -> None:
        order = np.argsort(starts)
        s, e = starts[order], ends[order]
        ms, me = [], []
        for a, b in zip(s.tolist(), e.tolist()):
            if ms and a <= me[-1]:
                me[-1] = max(me[-1], b)
            else:
                ms.append(a)
                me.append(b)
        self.s = np.array(ms, dtype=np.int64)
        self.e = np.array(me, dtype=np.int64)
        self.c = np.concatenate([[0], np.cumsum(self.e - self.s)])

    def upto(self, x: np.ndarray) -> np.ndarray:
        if len(self.s) == 0:
            return np.zeros_like(x)
        k = np.searchsorted(self.s, x, side="right") - 1
        kk = np.clip(k, 0, None)
        part = np.clip(np.minimum(x, self.e[kk]) - self.s[kk], 0, None)
        return np.where(k >= 0, self.c[kk] + part, 0)

    def covered(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.upto(b) - self.upto(a)


def phase_of(t: int, planner: Report | None) -> str:
    if planner is None:
        return "alone"
    for ph in PHASES:
        r = planner.ranges.get(ph)
        if r is not None and len(r):
            i = np.searchsorted(r[:, 0], t, side="right") - 1
            if i >= 0 and r[i, 1] >= t:
                return ph
    return "idle"


def tick_kernels(ex: Report) -> list[tuple[tuple[int, int], np.ndarray]]:
    out = []
    for s, e in ex.ranges.get("tick", np.zeros((0, 2), dtype=np.int64)):
        lo, hi = np.searchsorted(ex.k_start, [s, e])
        out.append(((int(s), int(e)), np.arange(lo, hi)))
    return out


def reference_durations(ref: Report) -> np.ndarray:
    seqs = [ref.k_end[idx] - ref.k_start[idx] for _, idx in tick_kernels(ref) if len(idx)]
    n = int(np.median([len(x) for x in seqs]))
    return np.median(np.stack([x for x in seqs if len(x) == n]), axis=0)


def analyze(cell: Path, ref_cell: Path) -> dict[str, object]:
    ex = load_report(cell / "executor.nsys-rep")
    ref = load_report(ref_cell / "executor.nsys-rep")
    ref_dur = reference_durations(ref)
    pl_path = cell / "planner.nsys-rep"
    pl = load_report(pl_path) if pl_path.exists() else None
    cov = Coverage(pl.k_start, pl.k_end) if pl is not None else None
    rows: list[TickRow] = []
    gap_by_kernel: dict[str, float] = defaultdict(float)
    for (s, e), idx in tick_kernels(ex):
        if len(idx) == 0:
            continue
        ks, ke = ex.k_start[idx], ex.k_end[idx]
        busy = Coverage(ks, ke)
        busy_ns = int(busy.c[-1])
        first, last = int(ks.min()), int(ke.max())
        gap_s, gap_e = busy.e[:-1], busy.s[1:]
        gap_ns = int((gap_e - gap_s).sum())
        dur = ke - ks
        ratio = float(dur.sum() / ref_dur.sum()) if len(dur) == len(ref_dur) else float("nan")
        busy_ovl = gap_ovl = 0.0
        if cov is not None:
            busy_ovl = float(cov.covered(busy.s, busy.e).sum() / max(busy_ns, 1))
            gap_ovl = float(cov.covered(gap_s, gap_e).sum() / max(gap_ns, 1)) if gap_ns else 0.0
            for a, b in zip(gap_s.tolist(), gap_e.tolist()):
                if b - a < 100_000:
                    continue
                j0 = max(int(np.searchsorted(pl.k_start, a)) - 64, 0)
                j1 = int(np.searchsorted(pl.k_start, b))
                for j in range(j0, j1):
                    o = min(b, int(pl.k_end[j])) - max(a, int(pl.k_start[j]))
                    if o > 0:
                        gap_by_kernel[str(pl.k_name[j])] += o / 1e6
        rows.append(TickRow(phase_of((s + e) // 2, pl), (e - s) / 1e6, (first - s) / 1e6, busy_ns / 1e6,
                            gap_ns / 1e6, (e - last) / 1e6, ratio, busy_ovl, gap_ovl, len(idx)))
    by_phase: dict[str, dict[str, float]] = {}
    for ph in sorted({r.phase for r in rows}):
        rs = [r for r in rows if r.phase == ph]
        by_phase[ph] = {"n": len(rs), **{f: float(np.nanmedian([getattr(r, f) for r in rs]))
                                          for f in ("tick_ms", "lead_ms", "busy_ms", "gap_ms", "tail_ms", "ratio",
                                                    "busy_ovl", "gap_ovl")}}
    top = sorted(gap_by_kernel.items(), key=lambda kv: -kv[1])[:8]
    return {"cell": str(cell), "ticks": len(rows), "by_phase": by_phase,
            "gap_planner_kernels_ms": [{"kernel": k, "ms": round(v, 1)} for k, v in top],
            "rows": [asdict(r) for r in rows]}


def main() -> None:
    res = analyze(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(res, indent=1))
    print(res["cell"], "ticks", res["ticks"])
    for ph, v in res["by_phase"].items():
        print(f"  {ph:10s} n={v['n']:3d} tick {v['tick_ms']:6.1f} lead {v['lead_ms']:5.1f} busy {v['busy_ms']:6.1f} "
              f"gap {v['gap_ms']:6.1f} tail {v['tail_ms']:5.1f} ratio {v['ratio']:.2f} "
              f"busy_ovl {v['busy_ovl']:.2f} gap_ovl {v['gap_ovl']:.2f}")
    for t in res["gap_planner_kernels_ms"]:
        print(f"    gap under {t['kernel'][:60]:60s} {t['ms']:8.1f} ms")


if __name__ == "__main__":
    main()
