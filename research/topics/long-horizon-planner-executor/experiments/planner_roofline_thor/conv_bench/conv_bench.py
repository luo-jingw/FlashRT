"""Old vs new GQA chunk causal conv on Thor: per-launch time, bytes, GB/s, bitwise identity.

Shapes are the planner prefill chunks (conv_dim 10240, k 4): 1016 rows (8 frames) and 2048 rows
(32 frames, first chunk), plus odd S to exercise the tail tile.
Usage: python conv_bench.py libconv_old.so libconv_new.so OUT.json
"""

import ctypes
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

CONV_DIM = 10240
KW = 4
ROWS = [1016, 2048, 1956, 7, 1]
REPS = 7
LAUNCHES = 20


@dataclass(frozen=True)
class Row:
    rows: int
    old_us: float
    new_us: float
    mbytes: float
    old_gbs: float
    new_gbs: float
    q_equal: bool
    k_equal: bool
    v_equal: bool
    state_equal: bool


def load(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path)
    lib.conv_gqa.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
    return lib


def run(lib: ctypes.CDLL, x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor,
        state: torch.Tensor, s: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.empty(s, 2048, dtype=torch.bfloat16, device="cuda")
    k = torch.empty(s, 2048, dtype=torch.bfloat16, device="cuda")
    v = torch.empty(s, 6144, dtype=torch.bfloat16, device="cuda")
    st = state.clone()
    lib.conv_gqa(x.data_ptr(), w.data_ptr(), bias.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
                 st.data_ptr(), 1, s, CONV_DIM, KW, 1, torch.cuda.current_stream().cuda_stream)
    return q, k, v, st


def time_us(lib: ctypes.CDLL, x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor,
            state: torch.Tensor, s: int) -> float:
    q, k, v, st = run(lib, x, w, bias, state, s)
    stream = torch.cuda.current_stream().cuda_stream
    args = (x.data_ptr(), w.data_ptr(), bias.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
            st.data_ptr(), 1, s, CONV_DIM, KW, 1, stream)
    samples: list[float] = []
    for _ in range(REPS):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(LAUNCHES):
            lib.conv_gqa(*args)
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000.0 / LAUNCHES)
    return statistics.median(samples)


def main() -> None:
    old = load(sys.argv[1])
    new = load(sys.argv[2])
    torch.manual_seed(0)
    out: list[Row] = []
    for s in ROWS:
        x = torch.randn(s, CONV_DIM, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(CONV_DIM, KW, dtype=torch.bfloat16, device="cuda") * 0.5
        bias = torch.randn(CONV_DIM, dtype=torch.bfloat16, device="cuda") * 0.1
        state = torch.randn(CONV_DIM, KW - 1, dtype=torch.bfloat16, device="cuda")
        ro = run(old, x, w, bias, state, s)
        rn = run(new, x, w, bias, state, s)
        torch.cuda.synchronize()
        eq = [bool(torch.equal(a, b)) for a, b in zip(ro, rn)]
        to = time_us(old, x, w, bias, state, s)
        tn = time_us(new, x, w, bias, state, s)
        mb = (2 * s * CONV_DIM * 2) / 1e6
        row = Row(s, to, tn, mb, mb * 1e3 / to, mb * 1e3 / tn, *eq)
        out.append(row)
        print(row, flush=True)
    Path(sys.argv[3]).write_text(json.dumps([asdict(r) for r in out], indent=1))


if __name__ == "__main__":
    main()
