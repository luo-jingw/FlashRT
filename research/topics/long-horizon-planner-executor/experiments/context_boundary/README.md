# Longest planner context beside the executor (Thor)

## Brief

1. **Why.** The planner's context is its memory of the episode: more RECENT frames (MemER samples every 0.5 s,
   two cameras) cover a longer stretch of the task. On Thor the planner shares 128 GB of unified memory, the GPU
   and DRAM bandwidth with the executor. A co-location design has to state how long a context it supports and what
   ends it. Measured so far: up to 6.3k input tokens (45 RECENT steps) beside π0.5, planner CUDA reserved ~25 GB at
   every length, L ~1 s per 1k tokens, executor p99 unchanged. The backend fixes `max_image_tokens=8192` (reached
   near 64 RECENT steps, ~119 tokens per step) and `max_seq=16384`; nothing beyond these was run.
2. **Acceptance.** For each length: the cell completes, or its failure is recorded with the message. The phase is
   done when (a) the longest input that runs beside the executor is found, and (b) the resource that ends it is
   named with its number at the boundary: a configured cap, planner / total memory against 128 GB, or a time limit
   (L, and the executor tick during the planner's prefill). L and instruction staleness are reported per length so
   that a latency-based limit can be read from the same table.
3. **Readings.**
   - memory grows slowly and the run fails only past a configured cap → the caps are the limit; raising them is
     phase 4's cheapest change and L becomes the real limit;
   - planner memory grows with length until allocation fails → name the growing buffer (KV, prefill workspace,
     graph pools) from allocated vs reserved and graph counts; phase 4 targets that buffer;
   - executor tick grows with length (longer prefill, more KV reads in decode) → context length is a co-location
     cost and belongs in the scheduler's model.
4. **Prior work.** robocerebra_replay grid1209ctx (n 1 / 8 / 32 / 45), grid1209ctxpath; bw_interference (decode on
   an 8-SM green partition, the arm used here).
5. **Setup.** robocerebra_replay/run_grid.sh, Memory_Exploration_case1, arm coloc_mps_prio_green8, grid1209dec
   environment; `RCR_N_RECENT` ∈ {64, 96, 128, 192, 256}; `RCR_MAX_IMAGE_TOKENS` and `RCR_MAX_SEQ` (new env in
   planner_process.py) set per length with headroom; the reference n = 8 / 45 from earlier grids and smshare2.
   Recorded: input / image tokens, planner CUDA allocated / reserved, graph captures, tegrastats RAM, L p50 / p99,
   staleness, executor p50 / p99 by planner phase.
6. **Cost and stop.** ~10–25 min per cell (warm-up calls grow with L); ascending lengths; stop raising the length
   at the first failure that is not a configured cap.
7. **Result.** (pending)

## Offline prediction before the sweep (2026-12-16)

Derived from measured data only, as a reference to read the sweep against.
Inputs:
- input tokens ≈ 433 + 126 × RECENT (fit to the 32 and 45 rows of robocerebra_replay round 12);
- the prefix capsule covers ~400 tokens. The RECENT window slides, so every call re-prefills all RECENT frames;
- alone prefill is 0.52 ms per token for the non-attention kernels. Full attention (`kernel_mha`) is 370 ms at 4004 tokens and scales as T² (planner_kernel_lengths, n32 trace);
- co-location adds 20 % to prefill (round 8);
- decode is ~0.7 s;
- KV is 98 KB per token: 16 full-attention layers × 4 KV heads × 256 dim, as BF16 K/V (64 KB) plus the FP8 paged copy (32 KB) plus FA2 scratch (2 KB) (attn_backend_qwen36.py).

| RECENT | input tokens | co-located prefill, linear fit → T² attention (s) | L estimate (s) | KV (GB) | image tokens vs cap 8192 |
|---|---|---|---|---|---|
| 8 | 1.4k | 0.7 | 1.5 | 0.14 | 0.95k |
| 64 | 8.5k | 5.8 → 7.0 | 6.6 → 7.8 | 0.83 | 7.6k (at the cap) |
| 128 | 16.6k | 12.3 → 17.5 | 13 → 18 | 1.6 | 15.2k (over) |
| 256 | 32.7k | 27 → 49 | 28 → 50 | 3.2 | 30.5k (over) |

- The context budget (L p50 + L p99 ≤ 3.2 s, the shortest subtask) is crossed at about 9 RECENT steps when co-located (round 12). Every length in this sweep is 2–15× over that budget.
- Memory is not the limit within 256 steps. KV stays ≤ 3.2 GB. The planner reserved ~25 GB at 6.3k tokens; even if the prefill workspace grows linearly, the total stays far below 128 GB (an estimate, which the sweep checks).
- Predicted outcome:
  - the configured caps stop the run first (`max_image_tokens` near 64 steps, `max_seq` near 126 steps unless raised);
  - with the caps raised, the binding resource is L, through prefill;
  - memory is not reached;
  - the executor tick should not depend on length (round 8: tick p99 110–114 ms from 1 to 45 steps).
- Consequence for phase 4: enlarging the context means cutting the per-call prefill, not memory. The cause is the sliding RECENT window. Dropping the oldest frame changes every later token's KV, so ~all RECENT tokens are re-prefilled on every call. Two candidates:
  1. **Append-only window with periodic reset.** Frames are appended to the cached KV and the window is rebuilt only when it reaches 2N. The amortised per-call prefill is the new frames plus 1/N of a rebuild. This changes what the planner sees (a window of N–2N steps), so it needs a quality check on the replay.
  2. **Image-token pruning before prefill.** This changes the input and is out of the system-only scope.
  Choosing between them is a plan change.

