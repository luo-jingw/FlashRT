"""Group the kernels of one profiled length by category and compare their GPU time with the prefill wall time.

Reads `prefill_<L>.json` (wall times from prefill_kernel_breakdown.py) and `prefill_<L>_cuda_gpu_trace.csv`
(nsys stats, one row per kernel launch). Kernel time is summed per category over the profiled repetitions and
divided by the repetition count; GPU busy time is the union of kernel intervals, so overlapping kernels count once.
The GEMM rate uses 2 x MODEL_PARAMS FLOP per prompt token for all GEMMs (estimate).

usage: python categorize.py OUT_DIR LENGTH [LENGTH ...]
"""
import csv
import json
import re
import sys
from dataclasses import dataclass

MODEL_PARAMS = 27e9
CATEGORIES = (  # matched against "namespace::function" with template arguments and parameters removed
    ("linear_attention", r"linear_attention::|gdn|conv1d|tril|wy_|chunk_h|delta"),
    ("full_attention", r"kernel_mha|fmha|xqa|fwd_bf16|flash_attn|split_q_gate|sigmoid_mul|partial_rope"),
    ("gemm_fp4_cutlass", r"cutlass::"),
    ("gemm_cublas", r"nvjet|cublas|sm\d+_xmma"),
    ("gemm_bf16_custom", r"bf16_matmul|matvec"),
    ("mlp_act_quant", r"silu_mul|quant|nvfp4"),
    ("norm", r"norm"),
    ("elementwise_copy", r"add_out|elementwise|copy|memcpy|fill|cat|split|embed|gather|index|argmax"))


@dataclass
class Row:
    start_ns: int
    dur_ns: int
    name: str


def category(name: str) -> str:
    low = re.sub(r"<[^<>]*>", "", re.sub(r"<[^<>]*>", "", name.split("(")[0])).lower()
    for cat, pat in CATEGORIES:
        if re.search(pat, low):
            return cat
    return "other"


def read_trace(path: str) -> list[Row]:
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            name = r.get("Name") or r.get("name") or ""
            if not name or name.startswith("[CUDA mem"):
                continue
            rows.append(Row(int(float(r["Start (ns)"])), int(float(r["Duration (ns)"])), name))
    return sorted(rows, key=lambda x: x.start_ns)


def busy_ns(rows: list[Row]) -> int:
    total, end = 0, -1
    for r in rows:
        s, e = r.start_ns, r.start_ns + r.dur_ns
        if e <= end:
            continue
        total += e - max(s, end)
        end = e
    return total


def main() -> None:
    out = sys.argv[1]
    for L in sys.argv[2:]:
        meta = json.load(open(f"{out}/prefill_{L}.json"))
        rows = read_trace(f"{out}/prefill_{L}_cuda_gpu_trace.csv")
        reps = meta["reps"]
        span_ms = (rows[-1].start_ns + rows[-1].dur_ns - rows[0].start_ns) / 1e6 / reps
        kern_ms = sum(r.dur_ns for r in rows) / 1e6 / reps
        busy_ms = busy_ns(rows) / 1e6 / reps
        cats: dict[str, list] = {}
        names: dict[str, list] = {}
        for r in rows:
            c = category(r.name)
            cats.setdefault(c, [0.0, 0])
            cats[c][0] += r.dur_ns / 1e6 / reps
            cats[c][1] += 1
            n = names.setdefault(r.name[:110], [0.0, 0, c])
            n[0] += r.dur_ns / 1e6 / reps
            n[1] += 1
        T = meta["context_tokens"]
        print(f"== S={T}: prefill plain {meta['median_plain_ms']:.1f} ms, profiled {meta['median_profiled_ms']:.1f} ms; "
              f"per rep: kernel sum {kern_ms:.1f} ms, GPU busy {busy_ms:.1f} ms, first-to-last kernel {span_ms:.1f} ms; "
              f"kernels per rep {len(rows) / reps:.0f}")
        print(f"   whole model {2 * MODEL_PARAMS * T / (meta['median_plain_ms'] * 1e9):.1f} TFLOP/s on plain wall (estimate)")
        for c, (ms, n) in sorted(cats.items(), key=lambda kv: -kv[1][0]):
            extra = f"  -> {2 * MODEL_PARAMS * T / (ms * 1e9):.0f} TFLOP/s (estimate)" if c == "gemm_fp4_cutlass" else ""
            print(f"   {c:18s} {ms:8.1f} ms {100 * ms / kern_ms:5.1f} %  {n // reps:5d} launches{extra}")
        print("   top kernels: ms/rep launches/rep category name")
        for nm, (ms, n, c) in sorted(names.items(), key=lambda kv: -kv[1][0])[:25]:
            print(f"   {ms:8.2f} {n // reps:5d} {c:16s} {nm}")


if __name__ == "__main__":
    main()
