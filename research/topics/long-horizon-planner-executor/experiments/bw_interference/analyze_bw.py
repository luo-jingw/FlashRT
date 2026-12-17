"""One row per cell of a run_bw_grid.sh output: SM share, duty, the hog's achieved GB/s (median of its per-second
windows), the executor's infer_ms p50 / p90 / p99, and tj at the cell start. Prints a table and writes OUT.json.

usage: python analyze_bw.py GRID_DIR OUT.json
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class CellRow:
    run: str
    pct: int
    duty: float
    mode: str
    hog_gbs_p50: float
    ticks: int
    infer_p50: float
    infer_p90: float
    infer_p99: float
    tj_start_c: float


def read_cell(run_dir: Path) -> CellRow:
    parts = run_dir.name.split("_")
    pct_s, duty_s = parts[0], parts[1]
    mode = "_".join(parts[2:]) if len(parts) > 2 else "copy"
    infer = [r["infer_ms"] for r in map(json.loads, (run_dir / "executor.jsonl").read_text().splitlines())
             if r["kind"] == "tick"]
    hog = run_dir / "hog.jsonl"
    gbs = [json.loads(l)["gbs"] for l in hog.read_text().splitlines()] if hog.exists() else [0.0]
    state = (run_dir / "state.log").read_text().split()
    tj = next(float(s.split("=")[1]) / 1e3 for s in state if s.startswith("tj_mC="))
    p = np.percentile(infer, [50, 90, 99])
    return CellRow(run_dir.parent.name, int(pct_s[3:]), float(duty_s[4:]), mode, float(np.median(gbs)), len(infer),
                   float(p[0]), float(p[1]), float(p[2]), tj)


def main() -> None:
    grid, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [read_cell(d) for d in sorted(grid.glob("r*/pct*_duty*"), key=lambda d: int(d.parent.name[1:]))
            if (d / "executor.jsonl").exists()]
    print(f"{'run':>4} {'pct':>4} {'duty':>5} {'mode':>12} {'hog GB/s':>9} {'ticks':>6} {'p50':>7} {'p90':>7} {'p99':>7} {'tj':>5}")
    for r in rows:
        print(f"{r.run:>4} {r.pct:>4} {r.duty:>5} {r.mode:>12} {r.hog_gbs_p50:>9.1f} {r.ticks:>6} {r.infer_p50:>7.1f} "
              f"{r.infer_p90:>7.1f} {r.infer_p99:>7.1f} {r.tj_start_c:>5.1f}")
    out.write_text(json.dumps([asdict(r) for r in rows], indent=1))


if __name__ == "__main__":
    main()
