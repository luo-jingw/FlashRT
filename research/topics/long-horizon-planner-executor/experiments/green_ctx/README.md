# Green-context SM partition on Thor

## Brief

1. **Why.** `bw_interference` shows that the planner's decode keeps its speed on few SMs while its SM residency is
   what slows the executor; prefill and ViT need all SMs. A per-phase SM share needs one planner process to run
   decode on an SM subset and prefill on all SMs, sharing the weights. MPS thread percentage is fixed per process.
2. **Readings.** Kernels on a green-context stream use only the partition's SM ids → usable; CUDA graphs follow the
   partition of the stream they were captured on or replayed on → decides how decode graphs must be captured;
   works as an MPS client → combinable with the executor's MPS setup.
3. **Prior work.** CUDA driver green-context API (`cuGreenCtxCreate`, `cuDevSmResourceSplitByCount`,
   `cuGreenCtxStreamCreate`), present in the Thor driver (R38.2, CUDA 13.0); PyTorch 2.9.1 has no wrapper
   (`torch.cuda.green_contexts` is documented from 2.10).
   - CUDA programming guide, green contexts: work is confined to the context's SMs but no SMs are reserved for it;
     the graph launch stream "does not determine the SM resources used", the capture stream does
     (https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html).
   - Under MPS, `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE` overrides the green-context split; leave it unset for the
     planner (NVIDIA forum 316336). Kernels the process launches outside the green stream (side streams, library
     streams) still use all SMs (forum report 377440).
   - Nexus (arXiv 2507.06608), Drift / MuxWise (2504.14489), semi-PD (2504.19867), Bullet (2504.19516, libsmctrl):
     prefill / decode SM partitioning inside one LLM server for its own throughput and latency; none partitions an
     LLM to protect a second, deadline-bound process. arXiv 2601.07600 compares MPS, MIG and green contexts for
     isolation on Orin / A100: green contexts give no memory isolation.
4. **Setup.** `green_stream.cu` (stream factory + a kernel recording `%smid` per block), `build_green.sh`,
   `green_probe.py`: tensors from PyTorch's primary context, kernels on a green stream wrapped as
   `torch.cuda.ExternalStream`; 400 probe blocks, bf16 8192³ matmul, the lm_head-shape FP4 GEMM.
5. **Cost and stop.** Minutes, under the GPU lock.
6. **Result.** (`results/probe2_nomps.jsonl`, `probe3_nomps.jsonl`, `probe4_mps.jsonl`, 2026-12-11)
   - The SM resource reports `minSmPartitionSize` 8 and `smCoscheduledAlignment` 8: a request for 2 or 4 SMs gets
     8, for 10 gets 16. Possible partitions of the 20 SMs: 8 or 16.
   - Direct launches on the green stream run on exactly the partition's SM ids (8 of 20: 4, 5, 10, 11, 16–19).
     Tensors allocated in the primary context are used without copies; the matmul result is bit-identical.
   - A CUDA graph captured on an ordinary stream and replayed on the green stream uses all 20 SMs. A graph captured
     on the green stream uses only the partition, replayed on the green stream or on an ordinary stream: the
     partition is fixed at capture.
   - The same holds inside an MPS client (`probe4_mps.jsonl`).
   - Timings: the FP4 decode GEMM on 8 SMs runs as fast as on 20 (2.74 against 2.84 ms); the bf16 matmul is 1.28×
     slower on 8 SMs (16.6 against 13.0 ms).
   - Total: a planner process can run decode on an 8-SM partition by capturing its decode graphs on a green stream
     and keep prefill on all SMs, under MPS, with one copy of the weights. 8 SMs is the smallest partition.
   - Planner output with decode on the 8-SM partition (`results/fixed_base_n8.jsonl`, `fixed_g8_n8.jsonl`;
     `planner_roofline_thor/fixed_calls.py`, 34 fixed snapshots, warm and timed passes, deployment build
     `~/thor_val/rcr/fr`, 2026-12-11): 67 of 68 replies identical. The one difference (t = 20 s, timed pass) is a
     snapshot whose reply the unpartitioned run itself changes between its two passes (ISSUE-127); the partitioned
     run gives the unpartitioned warm-pass reply in both passes. Timed pass p50: prefill 719 / 717 ms, decode 432 /
     470 ms (+8.8 %), L 1283 / 1319 ms (+2.8 %).
