"""Known-answer kernels for checking the ncu byte and tensor-op counters on Thor (run under ncu).

- copy: 256 MiB bf16 -> 256 MiB; expected 268 MB read and 268 MB written to DRAM.
- fp4 GEMM (planner MLP up, M=1024 N=17408 K=5120): expected 2MNK = 182.5 GFLOP; operands A 2.6 MB + B 44.6 MB
  (+ scale factors) read, D 35.7 MB bf16 written.
- bf16 matmul M=N=K=4096: expected 137.4 GFLOP.
- fp4 GEMM at a decode verify shape (M=5 N=17408 K=5120): expected B 44.6 MB + its scale factors 5.6 MB read once.
"""
from __future__ import annotations

import torch

from flash_rt import flash_rt_kernels as fvk
from ceilings import _nvfp4

s = torch.cuda.current_stream().cuda_stream
src = torch.randn(1 << 27, device="cuda", dtype=torch.bfloat16)
dst = torch.empty_like(src)
dst.copy_(src)
M, N, K = 1024, 17408, 5120
a, sfa = _nvfp4(M, K)
b, sfb = _nvfp4(N, K)
d = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
fvk.fp4_w4a16_gemm_sm120_bf16out(a.data_ptr(), b.data_ptr(), d.data_ptr(), M, N, K, sfa.data_ptr(), sfb.data_ptr(),
                                 1.0, s)
M = 5
a5, sfa5 = _nvfp4(M, K)
d5 = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
fvk.fp4_w4a16_gemm_sm120_bf16out(a5.data_ptr(), b.data_ptr(), d5.data_ptr(), M, N, K, sfa5.data_ptr(), sfb.data_ptr(),
                                 1.0, s)
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
y = torch.matmul(x, x)
torch.cuda.synchronize()
