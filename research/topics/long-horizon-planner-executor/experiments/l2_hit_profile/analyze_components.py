"""Planner prefill L2 read hit by inference component (projection, GDN core, attention core, MLP, ...).

Kernels are assigned to components (`assign`, applied to `kernel_key` names) from their order within each decoder sublayer. A sublayer ends at `add_out`; a
`residual_add_rms_norm_to_nvfp4` kernel starts a new one (the GDN layer's MLP). Sublayers containing `chunk_h` are GDN
mixers, those containing `kernel_mha` are attention mixers, the rest with a SiLU kernel are MLPs. Kernels before the
first layer norm and after the last `add_out` (embedding, final norm, LM head) are "other". Read hit = 1 - DRAM fill /
read sectors, as in analyze_l2_hit.py.

usage: python analyze_components.py OUT_JSON CELL=NCU_CSV [CELL=NCU_CSV ...]
"""
import json
import re
import sys
from dataclasses import asdict, dataclass, field

from analyze_l2_hit import SECTOR, Kernel, read_rows, to_kernel

COMPONENTS = ("层间 norm 与残差", "GDN 输入投影", "GDN 核心", "GDN 输出投影", "注意力 QKV 投影", "注意力核心",
              "注意力输出投影", "MLP 上投影", "MLP 激活量化", "MLP 下投影", "其他")
GEMM = ("device_kernel", "bf16_matmul_ab96_mtile_pair_kernel")


@dataclass
class Part:
    ms: float = 0.0
    read_gb: float = 0.0
    dram_gb: float = 0.0
    kernels: int = 0
    hist_ms: list[float] = field(default_factory=lambda: [0.0] * 10)

    def add(self, k: Kernel) -> None:
        self.ms += k.ms
        self.read_gb += k.read_sectors * SECTOR / 1e9
        self.dram_gb += k.dram_sectors * SECTOR / 1e9
        self.kernels += 1
        rate = max(1.0 - k.dram_sectors / max(k.read_sectors, 1.0), 0.0)
        self.hist_ms[min(int(rate * 10), 9)] += k.ms

    def hit_pct(self) -> float:
        return 100.0 * max(1.0 - self.dram_gb / max(self.read_gb, 1e-12), 0.0)


def kernel_key(name: str) -> str:
    """Function name without namespaces, template arguments or parameters; ncu and nsys spell the rest differently."""
    prev = None
    while prev != name:
        prev, name = name, re.sub(r"<[^<>]*>", "", name)
    return name.split("(")[0].split("::")[-1].removeprefix("void ").strip()


def is_gemm(key: str) -> bool:
    return key in GEMM


def sublayers(names: list[str]) -> list[tuple[int, int]]:
    """[start, end) index ranges of decoder sublayers."""
    first = names.index("rms_norm_kernel")
    last = len(names) - 1 - names[::-1].index("add_out_kernel")
    spans, start = [], first
    for i in range(first, last + 1):
        if names[i].startswith("residual_add_rms_norm_to_nvfp4") and i > start:
            spans.append((start, i))
            start = i
        if names[i] == "add_out_kernel":
            spans.append((start, i + 1))
            start = i + 1
    return spans


def gdn_roles(names: list[str]) -> list[str]:
    core0 = next(i for i, n in enumerate(names) if n.startswith("causal_conv1d"))
    core1 = names.index("output_o_kernel")
    roles = []
    for i, n in enumerate(names):
        if i < core0:
            roles.append("GDN 输入投影" if is_gemm(n) else "层间 norm 与残差")
        elif i <= core1:
            roles.append("GDN 核心")
        else:
            roles.append("GDN 输出投影")
    return roles


def attention_roles(names: list[str]) -> list[str]:
    core = names.index("kernel_mha")
    roles = []
    for i, n in enumerate(names):
        if i < 2:
            roles.append("层间 norm 与残差")  # input rms_norm and its NVFP4 quantize
        elif i < core:
            roles.append("注意力 QKV 投影")
        elif i == core:
            roles.append("注意力核心")
        elif n == "add_out_kernel":
            roles.append("层间 norm 与残差")
        else:
            roles.append("注意力输出投影")
    return roles


def mlp_roles(names: list[str]) -> list[str]:
    act = next(i for i, n in enumerate(names) if n.startswith("silu_mul"))
    roles = []
    for i, n in enumerate(names):
        if is_gemm(n):
            roles.append("MLP 上投影" if i < act else "MLP 下投影")
        elif i >= act and n != "add_out_kernel":
            roles.append("MLP 激活量化")
        else:
            roles.append("层间 norm 与残差")
    return roles


def assign(names: list[str]) -> list[str]:
    roles = ["其他"] * len(names)
    for s, e in sublayers(names):
        seg = names[s:e]
        if "chunk_h_kernel" in seg:
            r = gdn_roles(seg)
        elif "kernel_mha" in seg:
            r = attention_roles(seg)
        elif any(n.startswith("silu_mul") for n in seg):
            r = mlp_roles(seg)
        else:
            r = ["其他"] * len(seg)
        roles[s:e] = r
    return roles


def cell_parts(path: str) -> dict[str, Part]:
    rows, units = read_rows(path)
    kernels = [to_kernel(r, units) for r in rows]
    roles = assign([kernel_key(k.name) for k in kernels])
    parts = {c: Part() for c in COMPONENTS}
    for k, r in zip(kernels, roles):
        parts[r].add(k)
    return parts


def main() -> None:
    out = sys.argv[1]
    report: dict[str, dict[str, dict]] = {}
    for arg in sys.argv[2:]:
        cell, path = arg.split("=", 1)
        parts = cell_parts(path)
        total = sum(p.ms for p in parts.values())
        print(f"== {cell}: {total:.1f} ms")
        print(f"{'component':16s} {'n':>5s} {'ms':>7s} {'share':>6s} {'read GB':>8s} {'DRAM GB':>8s} {'hit %':>6s}")
        for c, p in parts.items():
            print(f"{c:16s} {p.kernels:5d} {p.ms:7.1f} {100 * p.ms / total:5.1f}% {p.read_gb:8.2f} {p.dram_gb:8.2f} {p.hit_pct():6.1f}")
        report[cell] = {c: {**asdict(p), "hit_pct": p.hit_pct()} for c, p in parts.items()}
    json.dump(report, open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
