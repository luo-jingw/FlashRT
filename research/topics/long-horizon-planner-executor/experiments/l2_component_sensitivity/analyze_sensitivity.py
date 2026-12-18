"""Planner prefill time per inference component (nsys) alone and beside copy co-runners, joined with each component's
L2 read hit and DRAM reads alone (../l2_hit_profile/data/components.json).

For every captured call, kernels inside the NVTX "prefill" range are assigned to components with the same rule as
the L2 profile (analyze_components.assign). Component time is the sum of kernel durations, averaged over calls; the
prefill wall time is the NVTX range length. The alone reference is the mean of the alone cells; drift is the largest relative spread among them.

usage: PYTHONPATH=../robocerebra_replay:../l2_hit_profile python analyze_sensitivity.py RUN_DIR OUT_JSON
"""
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from analyze_components import COMPONENTS, assign, kernel_key
from stage_breakdown import load

CELLS = ("alone", "l2res", "dram", "alone2", "smhold", "alone3")
ALONE = ("alone", "alone2", "alone3")
CORUN = ("smhold", "l2res", "dram")
SQLITE = "Memory_Exploration_case1/planner_alone/planner.sqlite"
PROFILE = Path(__file__).resolve().parent.parent / "l2_hit_profile" / "data" / "components.json"


@dataclass
class CellTimes:
    calls: int = 0
    wall_ms: list[float] = field(default_factory=list)
    kernels_per_call: list[int] = field(default_factory=list)
    component_ms: dict[str, float] = field(default_factory=dict)


def cell_times(path: Path) -> CellTimes:
    ranges, kernels = load(str(path))
    out = CellTimes(component_ms={c: 0.0 for c in COMPONENTS})
    for text, s, e in ranges:
        if text != "prefill":
            continue
        ks = [k for k in kernels if s <= k.start < e and k.name != "memcpy"]
        roles = assign([kernel_key(k.name) for k in ks])
        for k, r in zip(ks, roles):
            out.component_ms[r] += (k.end - k.start) / 1e6
        out.calls += 1
        out.wall_ms.append((e - s) / 1e6)
        out.kernels_per_call.append(len(ks))
    out.component_ms = {c: v / max(out.calls, 1) for c, v in out.component_ms.items()}
    return out


def main() -> None:
    run, out = Path(sys.argv[1]), sys.argv[2]
    cells = {c: cell_times(run / c / SQLITE) for c in CELLS if (run / c / SQLITE).exists()}
    prof = json.load(open(PROFILE))["P8s"]
    for c, t in cells.items():
        print(f"{c:7s} calls={t.calls} kernels/call={t.kernels_per_call} prefill wall ms={[round(w, 1) for w in t.wall_ms]}")
    alone = [cells[c] for c in ALONE if c in cells]
    ref = {comp: sum(t.component_ms[comp] for t in alone) / len(alone) for comp in COMPONENTS}
    hdr = f"{'component':16s} {'hit%':>5s} {'DRAM GB':>7s} {'alone ms':>8s} {'drift':>6s}"
    for c in CORUN:
        hdr += f" {c + ' ms':>9s} {'x':>5s} {'+ms':>6s}"
    print(hdr)
    rows = {}
    for comp in COMPONENTS:
        vals = [t.component_ms[comp] for t in alone]
        drift = 100 * (max(vals) - min(vals)) / ref[comp] if ref[comp] else 0.0
        line = f"{comp:16s} {prof[comp]['hit_pct']:5.0f} {prof[comp]['dram_gb']:7.2f} {ref[comp]:8.1f} {drift:5.1f}%"
        row = {"hit_pct": prof[comp]["hit_pct"], "dram_gb": prof[comp]["dram_gb"], "alone_ms": ref[comp],
               "alone_cells_ms": vals, "drift_pct": drift}
        for c in CORUN:
            if c in cells:
                v = cells[c].component_ms[comp]
                line += f" {v:9.1f} {v / ref[comp] if ref[comp] else 0:5.2f} {v - ref[comp]:6.1f}"
                row[c + "_ms"] = v
        print(line)
        rows[comp] = row
    tot = {c: sum(t.component_ms.values()) for c, t in cells.items()}
    print("kernel-time total per call:", {c: round(v, 1) for c, v in tot.items()})
    json.dump({"cells": {c: asdict(t) for c, t in cells.items()}, "components": rows}, open(out, "w"), indent=1,
              ensure_ascii=False)


if __name__ == "__main__":
    main()
