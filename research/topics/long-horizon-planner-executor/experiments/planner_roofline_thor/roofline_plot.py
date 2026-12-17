"""Per-kernel roofline figure for one stage of kernel_table.py output.

One numbered point per kernel name among the TOP kernels by time of the stage: x = arithmetic intensity (counted FLOP
per DRAM byte), y = achieved TFLOPS over the covered launches, area proportional to time per call, colour by category.
Roofs: measured DRAM read bandwidth (slope) up to the measured FP4 GEMM throughput, and flat lines for measured BF16
GEMM, computed FP32 SIMT peak and the FP4 nominal dense peak (half the 2070 TFLOPS sparse figure, dashed). A table
beside the plot lists number, kernel, ms, bound and headroom ms. Writes SVG and PNG.

usage: python roofline_plot.py CEILINGS.json OUT_DIR TABLE.json:STAGE:TITLE [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kernel_table import read_ceilings  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"
FP4_NOMINAL_DENSE = 1035.0
TOP = 12
COLORS = {"gemm_fp4_cutlass": "#c8553d", "linear_attention": "#2f6db3", "mlp_act_quant": "#3a8a4f",
          "full_attention": "#7b4fb8", "norm": "#8a8f96", "gemm_bf16_custom": "#d18a1f", "gemm_cublas": "#b0386b",
          "elementwise": "#5c636a", "other": "#adb5bd", "capsule_copy": "#adb5bd"}
INK, MUTED, GRID = "#212529", "#6c757d", "#e9ecef"
LABELS = {"device_kernel": "FP4 GEMM (CUTLASS device_kernel)"}


def plot(ceil_json: Path, table: Path, stage: str, title: str, out: Path) -> None:
    c = read_ceilings(ceil_json)
    rows = [r for r in json.loads(table.read_text()) if r["stage"] == stage and r["gflop"] > 0]
    rows.sort(key=lambda r: -r["time_ms"])
    rows = rows[:TOP]
    fig, (ax, tx) = plt.subplots(1, 2, figsize=(12.6, 5.8), gridspec_kw={"width_ratios": [1.45, 1]})
    xs = [10 ** (k / 20) for k in range(-40, 101)]
    ax.plot(xs, [min(x * c.bw_gbs / 1e3, c.fp4_tflops) for x in xs], color=INK, lw=1.6)
    for peak, lab in ((c.bf16_tflops, f"BF16 GEMM 实测 {c.bf16_tflops:.0f}"),
                      (c.fp32_tflops, f"FP32 SIMT 计算峰值 {c.fp32_tflops:.1f}")):
        ax.plot([peak * 1e3 / c.bw_gbs, xs[-1]], [peak, peak], color=MUTED, lw=1)
        ax.text(xs[-1], peak * 1.12, lab, ha="right", fontsize=8.5, color=MUTED)
    ax.plot([FP4_NOMINAL_DENSE * 1e3 / c.bw_gbs, xs[-1]], [FP4_NOMINAL_DENSE] * 2, color=INK, lw=1, ls="--")
    ax.text(xs[-1], FP4_NOMINAL_DENSE * 1.12, "FP4 标称稠密 1035", ha="right", fontsize=8.5, color=INK)
    ax.text(xs[-1], c.fp4_tflops * 0.72, f"FP4 GEMM 实测 {c.fp4_tflops:.0f}", ha="right", fontsize=8.5, color=INK)
    ax.text(0.5, 0.5 * c.bw_gbs / 1e3 * 0.35, f"DRAM 读 {c.bw_gbs:.0f} GB/s", rotation=31, fontsize=8.5, color=INK, ha="left", va="top")
    for i, r in enumerate(rows, 1):
        x, y = r["intensity"], r["achieved_tflops"]
        ax.scatter([x], [y], s=30 + 4.0 * r["time_ms"], color=COLORS.get(r["category"], "#adb5bd"), alpha=0.85,
                   edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(str(i), (x, y), xytext=(6, 5), textcoords="offset points", fontsize=9, color=INK, zorder=4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.01, xs[-1]); ax.set_ylim(0.01, 2500)
    ax.set_xlabel("算术强度（FLOP / DRAM 字节）"); ax.set_ylabel("达到的算力（TFLOPS）")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    tx.axis("off")
    head = ["#", "kernel", "ms", "上限", "余量 ms"]
    cells = [[str(i), LABELS.get(r["name"], r["name"])[:32], f"{r['time_ms']:.1f}", r["bound"], f"{r['headroom_ms']:.1f}"]
             for i, r in enumerate(rows, 1)]
    tb = tx.table(cellText=cells, colLabels=head, loc="upper left", cellLoc="left", colLoc="left",
                  colWidths=[0.06, 0.56, 0.12, 0.13, 0.13])
    tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 1.35)
    for (ri, ci), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if ri == 0:
            cell.set_text_props(color=MUTED)
        elif ci == 1:
            cell.get_text().set_color(COLORS.get(rows[ri - 1]["category"], INK))
    fig.suptitle(title, fontsize=11.5, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=110)
    plt.close(fig)


def main() -> None:
    ceil_json, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    for spec in sys.argv[3:]:
        table, stage, title = spec.split(":", 2)
        out = out_dir / f"roofline_{Path(table).stem.removeprefix('table_')}.svg"
        plot(ceil_json, Path(table), stage, title, out)
        print(out)


if __name__ == "__main__":
    main()
