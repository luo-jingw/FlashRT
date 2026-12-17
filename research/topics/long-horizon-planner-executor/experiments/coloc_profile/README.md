# Why time-slicing and MPS do not meet the executor's tick (Thor)

## Brief

1. **Why.** With the 27B planner beside π0.5 on Thor, the executor tick (47 ms alone) is 118 ms p50 under
   time-slicing (two processes, no MPS), 140 ms p50 / 660–790 ms p99 under MPS, and 102 / 115 ms (p50 / p99 of
   decode-overlap ticks) under MPS with planner priority (robocerebra_replay grid1208, grid1209*, bw_interference).
   Decode on an 8-SM green partition brings it to 68 / 73 ms. The mechanism of each failure is inferred, not
   observed. A per-kernel timeline of both processes over the same seconds separates the two ways a tick grows:
   executor kernels waiting to start, and executor kernels running slower once started.
2. **Readings.**
   - time-slicing: executor kernels run in bursts separated by planner bursts, kernel durations near alone, the
     tick growth is waiting → the driver's time slice (length visible in the burst spacing) sets the tick;
   - MPS without priority: executor kernels overlap planner kernels and start late behind long planner kernels;
     the p99 outliers coincide with a specific planner kernel class (e.g. prefill GEMMs, ViT);
   - MPS with priority: start delays shrink but kernel durations grow during decode (SM residency + bandwidth);
   - green8: residual growth is kernel slowdown only (bandwidth), no start delay.
   Per arm the table gives: tick, executor GPU busy time per tick, sum of start delays, kernel-duration ratio to
   exec_alone, and the planner phase overlapping the delays.
3. **Prior work.** `../bw_interference` (SM residency over bandwidth for a decode-shape co-runner; static and
   per-phase SM shares); `../green_ctx`; CUDA MPS docs (client priority orders CTA dispatch, does not preempt).
4. **Setup.** `robocerebra_replay/run_grid.sh`, Memory_Exploration_case1, grid1209dec environment
   (RCR_ENFORCE_FORMAT=1, RCR_PREFIX_REUSE=1, RCR_STREAM_DECISION=1), RCR_PROFILE_WINDOW=60:80: both processes
   under nsys (cuda, nvtx, graph nodes), profiler range over replay seconds 60–80 (`profile_window.py`), aligned by
   wall clock. Arms exec_alone, coloc_process, coloc_mps, coloc_mps_prio, coloc_mps_prio_green8. `analyze_profile.py`
   joins the two reports.
5. **Cost and stop.** 5 cells × ~8 min; nsys adds launch overhead, so tick values are compared only inside this
   grid, not with earlier grids.
6. **Result.** (`results/*_summary.json`; reports and full per-tick rows on Thor `~/thor_val/rcr/out/prof1`,
   2026-12-11 10:55–11:30; 80 executor ticks per cell, replay seconds 60–80). Medians over the ticks overlapping each
   planner phase; ms. lead = tick start → first executor kernel; busy = union of executor kernel time; gap = time
   between the executor's first and last kernel with no executor kernel running; ratio = executor kernel time /
   the same kernels in exec_alone; busy_ovl / gap_ovl = share of busy / gap time with a planner kernel running.

   | arm | phase (n) | tick | lead | busy | gap | ratio | busy_ovl | gap_ovl |
   |---|---|---|---|---|---|---|---|---|
   | exec_alone | — (80) | 51.8 | 0.8 | 49.9 | 0.9 | 1.01 | — | — |
   | coloc_process | prefill (40) | 123.6 | 4.3 | 109.1 | 9.5 | 2.20 | 1.00 | 0.99 |
   | coloc_process | decode (34) | 122.9 | 4.4 | 109.0 | 9.5 | 2.20 | 0.98 | 0.99 |
   | coloc_mps | prefill (20) | 457.4 | 0.9 | 65.8 | 389.0 | 1.33 | 0.56 | 1.00 |
   | coloc_mps | decode (52) | 142.1 | 1.0 | 68.4 | 71.8 | 1.38 | 0.69 | 0.99 |
   | coloc_mps_prio | prefill (37) | 73.0 | 1.0 | 60.4 | 11.2 | 1.22 | 0.99 | 0.99 |
   | coloc_mps_prio | decode (29) | 110.0 | 1.1 | 77.9 | 30.0 | 1.57 | 0.83 | 0.98 |
   | coloc_mps_prio_green8 | prefill (39) | 72.4 | 0.9 | 59.9 | 11.1 | 1.21 | 0.98 | 0.99 |
   | coloc_mps_prio_green8 | decode (33) | 70.8 | 1.0 | 65.3 | 4.3 | 1.32 | 0.88 | 0.97 |

   Planner kernels running during the executor's gaps (total over the 20 s): coloc_mps — `device_kernel` (the CUTLASS
   FP4 GEMMs) 4578 ms, `kernel_mha` 778, `silu_mul…nvfp4` 602, `output_o_kernel` 489, `causal_conv1d…` 489,
   `chunk_h_kernel` 450; coloc_mps_prio — `device_kernel` 152, `bf16_matvec_warp_kernel_generic` 53,
   `chunk_h_kernel` 51; green8 — `chunk_h_kernel` 55, `device_kernel` 35.
   Ticks with no planner phase have gap_ovl 0 and ticks inside a phase ~0.97–1.0, which checks the cross-report
   alignment at the scale of the gaps.

   - Time-slicing: the tick doubles in every planner phase (123 ms) through executor kernels that take 2.2× their
     time, with almost no gap. A kernel's start–end interval contains the planner's time slices (planner kernels
     "run" during 98–100 % of it): the GPU alternates the two contexts, and the executor gets about half of the GPU
     time whatever the planner does (inference from the interval overlap; context-switch events were not traced).
   - MPS without priority: executor kernels run only 1.3–1.4× slower but wait — 72 ms per tick in decode and 389 ms
     in prefill — mostly behind the planner's FP4 GEMMs and prefill attention. The planner's large grids take the
     SMs first; the executor's kernels start only when blocks retire. This is the 600–800 ms p99 of earlier grids.
   - MPS with planner priority: the prefill wait falls to 11 ms (the executor's blocks are dispatched first as
     planner blocks retire). In decode 30 ms of wait remain, behind the FP4 GEMMs and `bf16_matvec`, plus a 1.57×
     kernel slowdown: decode kernels keep their blocks on all SMs, and priority does not preempt running blocks.
   - green8: decode wait 4 ms, slowdown 1.32× (the shared DRAM and the 8 shared SMs). The prefill phase is now the
     largest (72 ms): 11 ms of wait, mostly behind `chunk_h_kernel` (the GDN chunk-state kernel of prefill), and a
     1.21× slowdown.
   - Total: time-slicing fails by halving the executor's GPU time; MPS fails by queueing the executor behind the
     planner's blocks (priority repairs this only where planner blocks are short); the decode partition removes the
     queueing in decode and leaves a slowdown of ~1.2–1.3× from shared DRAM and SMs plus an 11 ms prefill wait
     behind `chunk_h_kernel`.

## MIG on this Thor

- Status: not runnable on the installed software. The Thor runs L4T R38.2 (driver 580, CUDA 13.0); `nvidia-smi -q`
  shows MIG mode Disabled and `nvidia-smi mig -lgip` lists no profiles. MIG on Jetson Thor starts with JetPack 7.2
  (L4T R39.2, driver 595.78, CUDA 13.2) as a technology preview on T5000 (R39.2 release notes; NVIDIA forum answers
  for 7.0 and 7.1: not supported).
- What R39.2 offers (NVIDIA developer guide "MiG" for R39.2, NVIDIA blog on JetPack 7.2, forum reports): two GPU
  instances, 12 SMs + 8 SMs (profiles 83 + 78), described as "dedicated compute, cache, and memory bandwidth";
  memory capacity is not split; leaving MIG mode needs a reboot; reported hangs at CUDA initialisation on some
  profile combinations. No measurement of MIG isolation on Thor was found.
- Relation to the measured mechanisms: green contexts already give an 8-SM partition for planner decode with no SM
  reservation for the executor and no bandwidth or L2 separation. MIG would add a fixed SM split for both processes
  and a GPU-side L2 / bandwidth split, but the split is static (12 + 8), so the planner's prefill could not use all
  20 SMs. Running it requires reflashing this shared Thor to R39.2.
