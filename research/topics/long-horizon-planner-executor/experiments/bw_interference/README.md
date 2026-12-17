# Executor tick vs a co-runner's DRAM bandwidth (Thor)

## Brief

1. **Why.** On Thor the planner and the executor share one LPDDR5X (248 GB/s read). Under MPS with the planner at
   below-normal priority, the π0.5 tick (47 ms alone) rises to 72 ms during planner prefill and 104–107 ms during
   planner decode (robocerebra_replay, coloc_mps_prio). Priority orders kernels, not DRAM traffic, so the residual
   is attributed to DRAM bandwidth (inference). A scheduler that keeps the executor on deadline needs the cost model
   tick = f(co-runner bandwidth), and needs to know whether bandwidth or SM occupancy is what costs.
2. **Readings.**
   - tick rises with the hog's achieved GB/s, about the same at 10 % and 100 % SM share → bandwidth is the cost;
     the curve is the scheduler's cost model.
   - at equal GB/s, 100 % SM share costs much more than 10 % → SM occupancy also counts; the model needs both.
   - tick flat until the hog is near the ceiling → interference is a saturation effect; a bandwidth cap below the
     knee is enough.
   - the real planner decode point (104 ms at its measured GB/s) off the curve → decode costs something a copy does
     not (L2 thrash, GEMM SM use); the copy hog is not a valid stand-in.
3. **Prior work.** robocerebra_replay coloc_mps_prio (above); thor_decode_state (the copy ceiling itself moves
   between 229 and 261 GB/s with the DRAM state). Literature:
   - EdgePace (arXiv 2610.37307, 2026): LLM (≤8B, llama.cpp on the iGPU) beside a deadline-bound foreground on
     unified-memory Jetsons incl. Thor; splits the LLM into sub-layer quanta (~2.3 ms) and gates their submission
     from CPU-PMU demand/stall signals of the foreground CPU threads; no explicit DRAM model. Differs from this
     setting: the foreground here is a GPU model (π0.5) on the same iGPU, so CPU-PMU signals do not see it; the
     planner is 27B, whose decode streams 13.6 GB of weights per forward; the planner's cost is decision latency L,
     not throughput.
   - Sereno (OSDI 2026): phone NPU LLM vs foreground UI; yields at speculative-decoding boundaries.
   - PCCS (MICRO 2021) / HaX-CoNN (PPoPP 2024): slowdown as a piecewise function of external bandwidth on
     Xavier/Orin, measured with a controlled-traffic calibrator — the same method as this grid.
   - BWLOCK++ (ECRTS 2018), BandWatch (RTCSA 2023): bandwidth regulation; BandWatch throttles the iGPU through the
     Tegra X1 MC PTSA registers, the others regulate CPU traffic only.
   - Edge-Inference Governors Need Memory-Clock State (arXiv 2606.16106): Orin latency models must include EMC
     state.
4. **Setup.** π0.5 executor_process.py unchanged (oracle instructions, Memory_Exploration_case1, 0.25 s ticks),
   a private MPS daemon per cell, the hog as a second MPS client at CUDA_MPS_CLIENT_PRIORITY=1 (as the planner in
   coloc_mps_prio). Hog: 1 GiB→1 GiB device copy in 32 MiB chunks, on for duty×20 ms of every 20 ms.
   Grid: no hog; SM share {10 %, 100 %} × duty {0.25, 0.5, 1.0}. Measured per cell: executor infer_ms p50/p90/p99,
   hog achieved GB/s per second, tj, tegrastats.
5. **Cost and stop.** 7 cells × ~7 min, under the GPU lock, skip a cell if another user is on the GPU.
6. **Result.**
   - Grid 1 (`results/bw1/`, `results/bw1_table.json`, 2026-12-11 01:52–02:47, copy hog, Memory_Exploration_case1,
     1377 ticks per cell). Executor infer_ms; hog GB/s is the hog's own achieved rate during the cell.

     | cell | SM share | duty | hog GB/s | p50 | p90 | p99 | tj at start |
     |---|---|---|---|---|---|---|---|
     | r1 | — | 0 | 0 | 50.9 | 51.1 | 51.6 | 60.3 |
     | r2 | 10 % | 0.25 | 45.7 | 55.3 | 56.0 | 56.6 | 49.0 |
     | r3 | 10 % | 0.5 | 98.4 | 54.5 | 55.0 | 56.0 | 49.3 |
     | r4 | 10 % | 1.0 | 194.8 | 65.1 | 65.3 | 65.8 | 51.7 |
     | r5 | 100 % | 0.25 | 51.6 | 52.3 | 53.4 | 53.9 | 57.0 |
     | r6 | 100 % | 0.5 | 101.6 | 58.6 | 61.2 | 62.0 | 50.8 |
     | r7 | 100 % | 1.0 | 198.6 | 82.3 | 82.7 | 83.2 | 52.6 |
     | r8 | — | 0 | 0 | 50.4 | 50.6 | 50.9 | 57.7 |

     - The two no-hog cells agree (50.9 / 50.4); both step from 47 to 51 ms in the middle of the case, which is the
       replay content and is the same for every cell.
     - At ~200 GB/s the hog on 2 SMs adds 14 ms to the p50, the same bandwidth on all SMs adds 32 ms: SM residency of
       the co-runner costs as much as its bandwidth. Below 100 GB/s the cost is 2–8 ms and not monotonic in GB/s at
       10 % share.
     - Planner decode under MPS priority gives a 104–107 ms tick (coloc_mps_prio), more than the all-SM copy at
       199 GB/s (82 ms): a copy is not a stand-in for decode. The DRAM refresh mode was not recorded in these cells
       (thor_decode_state); tj at start 49–60 °C.
   - Grid 2 (`results/bw2/`, `results/bw2_table.json`, 2026-12-11 03:57–04:35, hog = the planner's lm_head-shape
     NVFP4 decode GEMM, 636 MB of weights per launch, duty 1.0):

     | cell | hog | SM share | hog GB/s | p50 | p90 | p99 | tj at start |
     |---|---|---|---|---|---|---|---|
     | r1 | — | — | 0 | 50.2 | 50.4 | 50.6 | 37.6 |
     | r2 | gemm | 10 % | 221.6 | 74.6 | 75.1 | 87.9 | 44.1 |
     | r3 | gemm | 50 % | 220.2 | 85.0 | 85.6 | 86.3 | 63.5 |
     | r4 | gemm | 100 % | 214.8 | 162.4 | 164.0 | 165.1 | 66.8 |
     | r5 | copy | 100 % | 196.3 | 81.7 | 82.7 | 83.5 | 68.4 |
     | r6 | — | — | 0 | 47.0 | 47.2 | 50.4 | 61.4 |

     - The decode GEMM on 2 SMs streams its weights at 222 GB/s, as fast as on all 20 SMs (2.9 ms per launch).
     - At the same ~220 GB/s the executor tick is 75 ms with the GEMM on 2 SMs, 85 ms on 10 SMs and 162 ms on all
       SMs. The copy hog r5 reproduces grid 1 r7 (81.7 against 82.3).
     - The first no-hog cell started cold (tj 38 °C) and runs at 50 ms; the last, warm, at 47 ms: about 3 ms of the
       executor tick depends on the DRAM refresh mode (thor_decode_state).
   - Total: against a decode-shape co-runner the executor's loss is mostly SM residency, not bandwidth. The
     bandwidth-only part (co-runner on 2 SMs at ~220 GB/s) is about +25 ms; the rest grows with the co-runner's SM
     share. Long GEMM launches hold the SMs and MPS client priority does not preempt running blocks (inference).
     Since decode keeps its speed on 2 SMs, a small SM share for the planner during decode costs the planner little.

   - Grid 3 (`results/bw3/`, `results/bw3_table.json`, 2026-12-11 05:17–05:37, the decode GEMM hog confined by a
     green-context stream inside its process instead of an MPS thread percentage; `../green_ctx`):

     | cell | hog partition | hog GB/s | p50 | p90 | p99 | tj at start |
     |---|---|---|---|---|---|---|
     | r1 | green, 8 SMs | 220.9 | 73.5 | 73.8 | 74.3 | 50.5 |
     | r2 | green, 16 SMs | 217.0 | 124.0 | 124.6 | 125.1 | 66.3 |
     | r3 | none (20 SMs) | 214.5 | 162.9 | 163.9 | 164.7 | 68.1 |

     - 8 SMs through a green context protect the executor as well as 2 SMs through MPS (73.5 against 74.6 ms); the
       hog keeps its bandwidth. r3 reproduces grid 2 r4.

## Follow-up: static SM share for the real planner

1. **Why.** Grid 2 says the decode-time interference is mostly SM residency and that decode GEMMs keep full speed
   on few SMs. The real planner also runs attention, GDN and small kernels in decode, and a compute-bound prefill
   that would slow on few SMs. Measure both sides with the real planner before designing a phase-aware share.
2. **Readings.**
   - executor tick falls toward ~75 ms at pct10 and planner decode_ms barely rises → decode can run on a small share;
     prefill_ms rise sets the price of a static share → phase-aware share (small in decode, large in prefill) is the
     design.
   - decode_ms rises a lot at pct10 → the non-GEMM decode kernels need SMs; the share must be chosen per kernel
     class or the share is not the lever.
   - executor tick does not fall → SM share via MPS does not isolate on Thor; the grid-2 result is specific to the
     synthetic hog.
3. **Prior work.** grid1209dec coloc_mps_prio: executor p50 71 / p99 113 ms, planner L p50 1.25 s, decode_ms p50
   506, prefill_ms p50 ~1000.
4. **Setup.** robocerebra_replay/run_grid.sh, Memory_Exploration_case1, the grid1209dec environment
   (RCR_ENFORCE_FORMAT=1, RCR_PREFIX_REUSE=1, RCR_STREAM_DECISION=1), arms coloc_mps_prio, coloc_mps_pct10,
   coloc_mps_pct25, coloc_mps_pct50, coloc_mps_prio (repeat for drift). Output `~/thor_val/rcr/out/smshare1`.
5. **Cost and stop.** 5 cells × ~8 min.
6. **Result.** (`results/smshare1/analysis*.json`, Thor `~/thor_val/rcr/out/smshare1`, 2026-12-11 04:37–05:14;
   the first prio cell is `analysis_first.json`, kept before the repeat overwrote its directory). ms unless noted.

   | arm | exec p50 | p90 | p99 | planner L p50 (s) | prefill p50 | decode p50 | ViT p50 |
   |---|---|---|---|---|---|---|---|
   | coloc_mps_prio (first) | 71 | 108 | 112 | 1.25 | 637 | 509 | 45 |
   | coloc_mps_pct10 | 63 | 75 | 78 | 1.88 | 1210 | 536 | 115 |
   | coloc_mps_pct25 | 64 | 76 | 78 | 2.22 | 1519 | 534 | 120 |
   | coloc_mps_pct50 | 70 | 82 | 87 | 1.91 | 1262 | 523 | 99 |
   | coloc_mps_prio (repeat) | 71 | 107 | 113 | 1.22 | 668 | 502 | 46 |

   - The two prio cells agree. Output tokens p50 17 in every cell.
   - With the planner on 10 % of the SMs, decode is 5 % slower (509 → 536 ms) and the executor p99 falls from
     112 to 78 ms: the decode-overlap ticks are fixed. Prefill (637 → 1210 ms) and ViT (45 → 115 ms) pay, so L rises
     from 1.25 to 1.88 s.
   - pct25 is slower than pct10 in prefill (1519 against 1210 ms); one cell each, not explained.
   - Total: a static SM share trades planner latency for executor tick. Decode needs few SMs, prefill and ViT need
     all of them; the share has to follow the planner's phase (full SMs with priority in prefill / ViT, ~10 % in
     decode). Whether one process can change its SM share between phases on Thor is open.

## Follow-up: planner decode on an 8-SM green partition

1. **Why.** The static share fixes the decode-overlap ticks but doubles prefill. `../green_ctx` shows one process
   can run decode graphs on an 8-SM partition and keep prefill on all SMs.
2. **Readings.** decode-overlap ticks fall to ~70 ms with L within ~5 % of the prio arm → the per-phase partition is
   the mechanism; decode slows much more than the 5 % seen at pct10 → non-GEMM decode kernels need SMs at 8.
3. **Prior work.** smshare1 above; grid 3 (8-SM green hog: 73.5 ms).
4. **Setup.** `harness/sm_partition.py` (`SmPartition.active()` swaps the frontend's capture / replay stream and the
   current stream to the green stream), `QwenVlBackend.decode_partition`, `planner_process.py`
   (`RCR_DECODE_GREEN_SMS`, `RCR_GREEN_LIB`), arm `coloc_mps_prio_green8` in `run_replay.sh`; the grid1209dec
   environment; cells coloc_mps_prio_green8, coloc_mps_prio, coloc_mps_prio_green8 (separate output directory).
5. **Cost and stop.** 3 cells × ~7 min.
6. **Result.** (`results/smshare2a_analysis.json`, `results/smshare2b_analysis.json`, 2026-12-11 05:41–06:03). ms.

   | arm | exec p50 | p90 | p99 | max | L p50 (s) | L p99 (s) | prefill p50 | decode p50 | calls | parse_ok |
   |---|---|---|---|---|---|---|---|---|---|---|
   | coloc_mps_prio | 71 | 108 | 113 | 116 | 1.23 | 1.80 | 670 | 503 | 281 | 1.000 |
   | coloc_mps_prio_green8 | 69 | 71 | 74 | 78 | 1.29 | 1.60 | 670 | 549 | 270 | 0.996 |
   | coloc_mps_prio_green8 (repeat) | 69 | 71 | 75 | 82 | 1.29 | 1.58 | 668 | 553 | 267 | 0.996 |

   Executor tick (total_ms) by the planner phase it overlaps, p50 / p99:

   | arm | ViT | prefill | decode |
   |---|---|---|---|
   | coloc_mps_prio | 61 / 64 | 71 / 75 | 102 / 115 |
   | coloc_mps_prio_green8 | 61 / 64 | 71 / 76 | 68 / 73 |
   | coloc_mps_prio_green8 (repeat) | 61 / 64 | 71 / 78 | 68 / 73 |

   - Decode-overlap ticks fall from 102 / 115 to 68 / 73 ms; executor p99 from 113 to 74–75 ms, reproduced.
   - Planner decode is 9 % slower (503 → 549–553 ms), prefill unchanged, L p50 +0.06 s. Replies are not compared
     call by call (wall-clock replay: snapshots differ between cells); subtask-matches-oracle is 0.210 (prio) against
     0.241 / 0.232 (green8); one unparsable reply in each green8 cell. On fixed snapshots the
     partition leaves the replies unchanged (`../green_ctx/README.md`).
   - The largest remaining overlap is prefill (71 ms against 47 ms alone).

## Follow-up: prefill partition as well

1. **Why.** With decode on 8 SMs the largest overlap is prefill (71 ms). Price the prefill side of the curve.
2. **Readings.** prefill-overlap ticks fall with the prefill partition, prefill time rises; the knee says which
   partition is worth it.
3. **Setup.** `QwenVlBackend.prefill_partition`, `RCR_PREFILL_GREEN_SMS`; arms coloc_mps_prio_pf16_green8 (twice,
   separate directories) and coloc_mps_prio_pf8_green8. Same environment as above.
4. **Result.** (`results/smshare3a_analysis.json`, `results/smshare3b_analysis.json`, 2026-12-11 06:04–06:27). ms.

   | planner partition | exec p50 | p90 | p99 | max | L p50 (s) | L p99 (s) | prefill p50 | decode p50 | ViT p50 |
   |---|---|---|---|---|---|---|---|---|---|
   | none (coloc_mps_prio) | 71 | 108 | 113 | 116 | 1.23 | 1.80 | 670 | 503 | 47 |
   | decode 8 | 69 | 71 | 74 | 78 | 1.29 | 1.60 | 670 | 549 | 45 |
   | prefill 16, decode 8 | 65 | 68 | 70 | 73 | 1.39 | 1.62 | 751 | 551 | 55 |
   | prefill 16, decode 8 (repeat) | 64 | 68 | 70 | 73 | 1.39 | 1.82 | 750 | 551 | 55 |
   | prefill 8, decode 8 | 56 | 67 | 68 | 70 | 2.05 | 2.28 | 1374 | 551 | 71 |

   Executor tick by overlapped phase, p50 / p99: prefill 16 → 65 / 70 (decode 69 / 71); prefill 8 → 57 / 60
   (decode 68 / 70, now the largest).

   - Total: the decode partition buys 39 ms of executor p99 for 0.06 s of L; a 16-SM prefill partition buys 4 ms
     more for 0.10 s; an 8-SM prefill partition 2 ms more for 0.66 s. The decode partition is the knee. The
     remaining tick (68–70 ms against 47 ms alone) is the planner's DRAM traffic plus its 8 SMs (grid 3: an 8-SM
     decode-GEMM hog alone gives 73.5 ms).
   - ViT rises (45 → 55 → 71 ms) with the prefill partition although ViT is not partitioned; not explained.

## Follow-up: the same decode partition with the ImageWAM executor

- `results/smshare_iwam_analysis.json` (2026-12-11 06:32–06:48, `env_imagewam.sh`, ImageWAM alone 64 ms; reference
  `results/iwam_dec_ref_analysis.json`, grid1209iwam/dec, the same arm on 2026-12-09). ms.

  | arm | exec p50 | p90 | p99 | max | L p50 (s) | prefill p50 | decode p50 | decode-overlap tick p50 / p99 |
  |---|---|---|---|---|---|---|---|---|
  | coloc_mps_prio (2026-12-09) | 120 | 218 | 279 | 316 | 1.24 | 616 | 485 | 142 / 306 |
  | coloc_mps_prio | 121 | 217 | 298 | 314 | 1.22 | 608 | 492 | 140 / 311 |
  | coloc_mps_prio_green8 | 95 | 217 | 224 | 225 | 1.25 | 615 | 532 | 97 / 226 |

  - Decode-overlap ticks fall from 140 / 311 to 97 / 226 ms; L p50 +0.03 s. The ~217 ms p90 is unchanged by the
    partition and present without it; which ticks form it (instruction re-encoding by the Qwen3-4B text encoder is a
    candidate, inference) is not checked.
