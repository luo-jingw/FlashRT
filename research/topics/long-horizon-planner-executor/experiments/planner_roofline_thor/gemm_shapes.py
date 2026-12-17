"""Per-shape table and bandwidth figure for the FP4 GEMM launches of one stage.

The FP4 GEMM kernel (CUTLASS `device_kernel`) runs every weight matrix of the planner, so its per-name row in
kernel_table.py mixes shapes. Here one row per launch grid of that kernel in STAGE: launches and ms per call (nsys),
DRAM MB per launch (ncu, grids matched as in kernel_table.match_grid), achieved GB/s = MB x launches / ms, floor ms at the
measured DRAM read bandwidth, and headroom. The figure draws achieved GB/s per shape as bars with the ceiling as a line;
bar labels give MB per launch, launches and ms.

MATRICES names the weight behind each decode grid of the Qwen3.8-27B planner (hidden 5120, MLP 17408, 48 Gated DeltaNet
layers with 16 QK / 48 V heads x 128, 16 full-attention layers with 24 Q / 4 KV heads x 256, MTP draft layer, vocab
248320). The FP4 weight is N x K x 0.5625 B (4-bit values + one FP8 scale per 16); N = grid y x 128 (x 256 for lm_head
and the MTP MLP), K = bytes / 0.5625 / N; launch counts per call agree (4 verify forwards x layers + 12 MTP draft steps).

usage: PYTHONPATH=../robocerebra_replay python gemm_shapes.py STAGE NSYS.sqlite NCU.csv CEILINGS.json OUT_PREFIX
writes OUT_PREFIX.json, OUT_PREFIX.svg, OUT_PREFIX.png
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kernel_table import SECTOR, match_grid, ncu_counters, nsys_times, read_ceilings  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"
KERNEL = "device_kernel"
INK, MUTED, GRID, BAR = "#212529", "#6c757d", "#e9ecef", "#c8553d"
MATRICES = {"(1, 272, 1)": "MLP gate_up 34816×5120", "(1, 970, 1)": "lm_head 248320×5120",
            "(1, 40, 1)": "down / out_proj / o_proj ×5120", "(1, 80, 1)": "GDN in_proj qkv 10240×5120",
            "(1, 48, 1)": "GDN in_proj z 6144×5120", "(1, 96, 1)": "attn q+gate 12288×5120",
            "(1, 68, 1)": "MTP MLP gate, up 17408×5120", "(1, 8, 1)": "attn k, v 1024×5120"}


@dataclass(frozen=True)
class ShapeRow:
    grid: str
    launches: int
    time_ms: float
    mb_per_launch: float
    achieved_gbs: float
    floor_ms: float
    headroom_ms: float


def build(stage: str, nsys_sqlite: Path, ncu_csv: Path, bw_gbs: float) -> list[ShapeRow]:
    times = nsys_times(nsys_sqlite)
    counters = ncu_counters([ncu_csv])
    rows = []
    for (st, name, grid), (n, t, _) in times.items():
        if st != stage or name != KERNEL or n == 0:
            continue
        c = match_grid(counters, st, name, grid)
        mb = SECTOR * (c.fill_sectors + c.write_sectors) / 1e6 if c else 0.0
        floor = mb * n / bw_gbs if c else 0.0
        rows.append(ShapeRow(grid, n, t, mb, mb * n / t if c else 0.0, floor, t - floor if c else 0.0))
    return sorted(rows, key=lambda r: -r.time_ms)


def figure(rows: list[ShapeRow], bw_gbs: float, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 0.5 * len(rows) + 1.6))
    ys = list(range(len(rows)))[::-1]
    ax.barh(ys, [r.achieved_gbs for r in rows], color=BAR, height=0.62)
    ax.axvline(bw_gbs, color=INK, lw=1.2)
    ax.text(bw_gbs, len(rows) - 0.35, f" DRAM 读实测 {bw_gbs:.0f} GB/s", fontsize=8.5, color=INK, va="bottom")
    for y, r in zip(ys, rows):
        ax.text(r.achieved_gbs + 3, y, f"{r.mb_per_launch:.1f} MB × {r.launches} 次 = {r.time_ms:.1f} ms",
                va="center", fontsize=8.5, color=INK, bbox={"fc": "white", "ec": "none", "pad": 1.0})
    ax.set_yticks(ys, [f"{MATRICES.get(r.grid, '')}  grid {r.grid}" for r in rows], fontsize=8.5)
    ax.set_xlim(0, bw_gbs * 1.45)
    ax.set_xlabel("达到的 DRAM 带宽（GB/s）")
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out.with_suffix(".svg"))
    fig.savefig(out.with_suffix(".png"), dpi=110)
    plt.close(fig)


def main() -> None:
    stage, nsys_sqlite, ncu_csv, ceil_json, prefix = sys.argv[1], *map(Path, sys.argv[2:6])
    bw = read_ceilings(ceil_json).bw_gbs
    rows = build(stage, nsys_sqlite, ncu_csv, bw)
    for r in rows:
        print(f"{r.grid:16s} n={r.launches:4d} {r.time_ms:7.1f} ms {r.mb_per_launch:7.1f} MB/launch "
              f"{r.achieved_gbs:5.0f} GB/s floor {r.floor_ms:6.1f} headroom {r.headroom_ms:6.1f}")
    print(f"total {sum(r.time_ms for r in rows):.1f} ms, {sum(r.mb_per_launch * r.launches for r in rows) / 1e3:.1f} GB, "
          f"floor {sum(r.floor_ms for r in rows):.1f} ms")
    prefix.with_suffix(".json").write_text(json.dumps([asdict(r) for r in rows], indent=1))
    figure(rows, bw, f"{stage}：FP4 GEMM 按权重形状（每次调用）", prefix)


if __name__ == "__main__":
    main()
