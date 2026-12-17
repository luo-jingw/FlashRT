"""Break the planner's profiled calls down by stage and kernel category from an nsys SQLite export.

The planner process (RCR_PROFILE_CALLS, run_replay.sh) captures a few timed calls; `QwenVlBackend.generate` marks
each stage (preprocess, vit, prefill, decode) with an NVTX range and synchronizes the device before closing it, so
every kernel of a stage starts after the range opens and ends before it closes. A kernel is assigned to the stage
whose range contains its start. Per stage: wall time of the range, kernel time summed per category, GPU busy time
(union of kernel intervals) and kernel count, each averaged over the captured calls. Categories follow
../prefill_breakdown_short/categorize.py, with the ViT's own kernels added.

usage: python stage_breakdown.py PLANNER.sqlite [TOP_N]
  (nsys export --type sqlite -o PLANNER.sqlite PLANNER.nsys-rep)
"""
from __future__ import annotations

import re
import sqlite3
import sys
from dataclasses import dataclass, field

STAGES = ("preprocess", "vit", "prefill", "decode")
CATEGORIES = (  # matched against the kernel name with template arguments and parameters removed
    ("linear_attention", r"linear_attention::|gdn|conv1d|tril|wy_|chunk_h|delta"),
    ("full_attention", r"kernel_mha|fmha|xqa|fwd_bf16|flash_attn|split_q_gate|sigmoid_mul|partial_rope|attention"),
    ("gemm_fp4_cutlass", r"cutlass::"),
    ("gemm_cublas", r"nvjet|cublas|sm\d+_xmma|gemm"),
    ("gemm_bf16_custom", r"bf16_matmul|matvec"),
    ("mlp_act_quant", r"silu_mul|gelu|quant|nvfp4"),
    ("norm", r"norm"),
    ("capsule_copy", r"memcpy|copy"),
    ("elementwise", r"add_out|elementwise|fill|cat|split|embed|gather|index|argmax|reduce|softmax|vectorized"))


@dataclass
class Kernel:
    start: int
    end: int
    name: str


@dataclass
class StageSum:
    calls: int = 0
    wall_ns: int = 0
    busy_ns: int = 0
    kernels: int = 0
    by_cat: dict[str, int] = field(default_factory=dict)
    by_name: dict[str, int] = field(default_factory=dict)


def category(name: str) -> str:
    low = re.sub(r"<[^<>]*>", "", re.sub(r"<[^<>]*>", "", name.split("(")[0])).lower()
    for cat, pat in CATEGORIES:
        if re.search(pat, low):
            return cat
    return "other"


def busy(ks: list[Kernel]) -> int:
    total, end = 0, -1
    for k in sorted(ks, key=lambda x: x.start):
        if k.end <= end:
            continue
        total += k.end - max(k.start, end)
        end = k.end
    return total


def load(path: str) -> tuple[list[tuple[str, int, int]], list[Kernel]]:
    db = sqlite3.connect(path)
    ranges = [(t, s, e) for t, s, e in db.execute(
        "SELECT COALESCE(n.text, s.value), n.start, n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id "
        "WHERE n.end IS NOT NULL") if t in STAGES]
    kernels = [Kernel(s, e, name) for s, e, name in db.execute(
        "SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName = s.id")]
    memcpy = [Kernel(s, e, "memcpy") for s, e in db.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY")] \
        if db.execute("SELECT name FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMCPY'").fetchone() else []
    return sorted(ranges, key=lambda r: r[1]), sorted(kernels + memcpy, key=lambda k: k.start)


def main() -> None:
    path = sys.argv[1]
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    ranges, kernels = load(path)
    sums = {st: StageSum() for st in STAGES}
    i = 0
    for text, s, e in ranges:
        while i < len(kernels) and kernels[i].start < s:
            i += 1
        j = i
        ks = []
        while j < len(kernels) and kernels[j].start < e:
            ks.append(kernels[j])
            j += 1
        st = sums[text]
        st.calls += 1
        st.wall_ns += e - s
        st.busy_ns += busy(ks)
        st.kernels += len(ks)
        for k in ks:
            c = category(k.name)
            st.by_cat[c] = st.by_cat.get(c, 0) + k.end - k.start
            short = re.sub(r"<[^<>]*>", "", re.sub(r"<[^<>]*>", "", k.name.split("(")[0]))[:70]
            st.by_name[short] = st.by_name.get(short, 0) + k.end - k.start
    print(f"{path}")
    for name in STAGES:
        st = sums[name]
        if not st.calls:
            continue
        n = st.calls
        kern = sum(st.by_cat.values())
        print(f"  {name:10s} calls {n}  wall {st.wall_ns / n / 1e6:8.1f} ms  busy {st.busy_ns / n / 1e6:8.1f} ms  "
              f"kernel sum {kern / n / 1e6:8.1f} ms  kernels {st.kernels / n:7.0f}")
        for c, v in sorted(st.by_cat.items(), key=lambda x: -x[1]):
            print(f"      {c:18s} {v / n / 1e6:8.1f} ms  {100 * v / max(kern, 1):5.1f} %")
        for k, v in sorted(st.by_name.items(), key=lambda x: -x[1])[:top_n]:
            print(f"        · {k:70s} {v / n / 1e6:7.1f} ms")


if __name__ == "__main__":
    main()
