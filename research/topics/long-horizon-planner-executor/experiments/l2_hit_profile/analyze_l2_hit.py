"""Per-kernel L2 read hit / miss from one ncu raw CSV: category table, GDN kernel detail, time-weighted hit histogram.

Read hit rate = 1 - DRAM fill sectors / L2 read sectors (stores are not counted as hits); lookup_hit_pct is the same rate
from the lookup hit/miss counters and serves as a consistency check. Warm numbers are valid only under
--replay-mode application: under kernel replay with --cache-control none, ncu's memory save/restore around each kernel
disturbs L2 before the first pass, and the later passes are warmed by the earlier ones, so the lookup counters show
miss ~ 0 for kernels that fit in L2 while the DRAM fill counter reads colder than the natural run. Under application
replay, and under --cache-control all, the two rates agree.
Durations are ncu's per-kernel durations, used only as weights. The executor CSV has the tick log printed before the
header, so parsing starts at the line that begins with "ID".

usage: python analyze_l2_hit.py CELL_NAME NCU_CSV OUT_JSON
"""
import csv
import io
import json
import re
import sys
from dataclasses import asdict, dataclass, field

SECTOR = 32
CATEGORIES = (  # matched against the kernel name with template arguments and parameters removed, lower case
    ("gdn", r"linear_attention|gdn|gated_delta|deltanet|conv1d|tril|wy_|chunk_|delta"),
    ("attention", r"kernel_mha|fmha|xqa|fwd_bf16|flash_attn|flash_fwd|attn|softmax|split_q_gate|sigmoid_mul|rope"),
    ("gemm", r"cutlass|nvjet|cublas|gemm|xmma|matmul|matvec"),
    ("norm", r"norm"),
    ("act_quant", r"silu|gelu|geglu|quant|nvfp4|fp8"),
    ("elementwise", r"add|elementwise|copy|memcpy|fill|cat|split|embed|gather|index|argmax|reduce"))


@dataclass
class Kernel:
    name: str
    category: str
    ms: float
    read_sectors: float
    hit: float
    miss: float
    write_sectors: float
    dram_sectors: float
    smem_kb: float
    grid: float


@dataclass
class Group:
    kernels: int = 0
    ms: float = 0.0
    read_gb: float = 0.0
    hit: float = 0.0
    miss: float = 0.0
    dram_gb: float = 0.0
    write_gb: float = 0.0
    smem_kb_max: float = 0.0

    def add(self, k: Kernel) -> None:
        self.kernels += 1
        self.ms += k.ms
        self.read_gb += k.read_sectors * SECTOR / 1e9
        self.hit += k.hit
        self.miss += k.miss
        self.dram_gb += k.dram_sectors * SECTOR / 1e9
        self.write_gb += k.write_sectors * SECTOR / 1e9
        self.smem_kb_max = max(self.smem_kb_max, k.smem_kb)

    def hit_rate(self) -> float:
        return 100.0 * max(1.0 - self.dram_gb / max(self.read_gb, 1e-12), 0.0)

    def lookup_hit_rate(self) -> float:
        return 100.0 * self.hit / max(self.hit + self.miss, 1.0)


@dataclass
class Report:
    cell: str
    total_ms: float
    unknown_rows: int
    categories: dict[str, dict[str, float]] = field(default_factory=dict)
    gdn_kernels: dict[str, dict[str, float]] = field(default_factory=dict)
    histogram_ms: dict[str, list[float]] = field(default_factory=dict)
    check_miss_vs_dram: float = 0.0


def short(name: str) -> str:
    s = name.split("(")[0]
    while re.search(r"<[^<>]*>", s):
        s = re.sub(r"<[^<>]*>", "", s)
    return re.sub(r"^(void |.*::)", "", s.strip())[:60]


def category(name: str) -> str:
    low = short(name).lower() + " " + name.split("(")[0].lower()
    for cat, pat in CATEGORIES:
        if re.search(pat, low):
            return cat
    return "other"


def num(v: str | None) -> float:
    if v is None:  # metric absent from this metric set
        return 0.0
    v = v.replace(",", "").strip()
    try:
        return float(v)
    except ValueError:
        return float("nan")


TIME_TO_MS = {"nsecond": 1e-6, "ns": 1e-6, "usecond": 1e-3, "us": 1e-3, "msecond": 1.0, "ms": 1.0, "second": 1e3}
BYTES_TO_KB = {"byte": 1 / 1024, "Kbyte": 1000 / 1024, "KB": 1000 / 1024, "Kibyte": 1.0, "Mbyte": 1e6 / 1024}


def read_rows(path: str) -> tuple[list[dict[str, str]], dict[str, str]]:
    text = open(path, errors="replace").read()
    i = text.find('"ID"')
    rows = list(csv.DictReader(io.StringIO(text[i:])))
    units = rows[0] if rows and rows[0].get("ID", "") == "" else {}  # the second row holds units
    data = rows[1:] if units else rows
    return [r for r in data if r.get("Kernel Name")], units


def to_kernel(r: dict[str, str], units: dict[str, str]) -> Kernel:
    ms_unit = TIME_TO_MS[units.get("gpu__time_duration.sum", "nsecond")]
    smem = sum(num(r.get(m, "0")) * BYTES_TO_KB[units.get(m, "byte").split("/")[0]]
               for m in ("launch__shared_mem_per_block_dynamic", "launch__shared_mem_per_block_static"))
    return Kernel(name=r["Kernel Name"], category=category(r["Kernel Name"]),
                  ms=num(r["gpu__time_duration.sum"]) * ms_unit,
                  read_sectors=num(r["lts__t_sectors_op_read.sum"]),
                  hit=num(r.get("lts__t_sectors_op_read_lookup_hit.sum")),
                  miss=num(r.get("lts__t_sectors_op_read_lookup_miss.sum")),
                  write_sectors=num(r.get("lts__t_sectors_op_write.sum")),
                  dram_sectors=num(r["lts__d_sectors_fill_sysmem.sum"]),
                  smem_kb=smem, grid=num(r.get("launch__grid_size", "nan")))


def build(cell: str, path: str) -> Report:
    rows, units = read_rows(path)
    kernels = [to_kernel(r, units) for r in rows]
    bad = [k for k in kernels if k.ms != k.ms or k.read_sectors != k.read_sectors]
    kernels = [k for k in kernels if k not in bad]
    cats: dict[str, Group] = {}
    gdn: dict[str, Group] = {}
    hist: dict[str, list[float]] = {"all": [0.0] * 10}
    for k in kernels:
        cats.setdefault(k.category, Group()).add(k)
        if k.category == "gdn":
            gdn.setdefault(short(k.name), Group()).add(k)
        rate = 100.0 * max(1.0 - k.dram_sectors / max(k.read_sectors, 1.0), 0.0)
        b = min(int(rate // 10), 9)
        hist["all"][b] += k.ms
        hist.setdefault(k.category, [0.0] * 10)[b] += k.ms
    miss = sum(k.miss for k in kernels)
    dram = sum(k.dram_sectors for k in kernels)
    def pack(g: Group) -> dict[str, float]:
        d = asdict(g)
        d["read_hit_pct"] = g.hit_rate()
        d["lookup_hit_pct"] = g.lookup_hit_rate()
        return d
    return Report(cell=cell, total_ms=sum(k.ms for k in kernels), unknown_rows=len(bad),
                  categories={c: pack(g) for c, g in sorted(cats.items(), key=lambda x: -x[1].ms)},
                  gdn_kernels={n: pack(g) for n, g in sorted(gdn.items(), key=lambda x: -x[1].ms)},
                  histogram_ms=hist, check_miss_vs_dram=miss / max(dram, 1.0))


def show(rep: Report) -> None:
    print(f"== {rep.cell}: {rep.total_ms:.1f} ms (ncu durations), unparsed rows {rep.unknown_rows}, "
          f"read miss / DRAM fill = {rep.check_miss_vs_dram:.2f}")
    print(f"{'category':14s} {'n':>5s} {'ms':>8s} {'read GB':>8s} {'hit %':>6s} {'lookup':>6s} {'DRAM GB':>8s} {'write GB':>8s} {'smem KB':>8s}")
    for c, g in rep.categories.items():
        print(f"{c:14s} {g['kernels']:5d} {g['ms']:8.1f} {g['read_gb']:8.2f} {g['read_hit_pct']:6.1f} {g['lookup_hit_pct']:6.1f} {g['dram_gb']:8.2f} {g['write_gb']:8.2f} {g['smem_kb_max']:8.1f}")
    if rep.gdn_kernels:
        print("-- gdn kernels")
        for n, g in rep.gdn_kernels.items():
            print(f"{n:40s} {g['kernels']:5d} {g['ms']:8.1f} {g['read_gb']:8.2f} {g['read_hit_pct']:6.1f} {g['lookup_hit_pct']:6.1f} {g['dram_gb']:8.2f} {g['write_gb']:8.2f} {g['smem_kb_max']:8.1f}")
    print("-- time-weighted read-hit histogram (ms per 10 % bin, 0-10 ... 90-100)")
    for c, h in rep.histogram_ms.items():
        print(f"{c:14s} " + " ".join(f"{v:7.1f}" for v in h))


def main() -> None:
    cell, path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    rep = build(cell, path)
    show(rep)
    json.dump(asdict(rep), open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
