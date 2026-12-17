# Planner decode gated by the executor's release schedule (Thor)

## Brief

1. **Why.** With planner decode on an 8-SM green partition, executor ticks that overlap decode are 68 / 73 ms
   (p50 / p99) against 47 ms alone; nsys attributes the rest to a 1.3× slowdown of the executor's kernels while
   decode runs (shared DRAM and the 8 shared SMs), not to queueing (`../coloc_profile`). Both processes know the
   executor's releases (shared t0, fixed period), so the planner can keep its decode steps out of the executor's
   tick: time division of the DRAM within each 0.25 s period, on top of the space division of the SMs. This is the
   system-level step after the partition: the planner yields by the executor's schedule, which a generic LLM
   co-scheduler (EdgePace: CPU-PMU signals, CPU foreground) does not have.
2. **Acceptance.** Against coloc_mps_prio_green8 on the same case and environment, without nsys:
   - executor ticks overlapping planner decode: p99 ≤ 52 ms (within 10 % of the 47 ms alone tick);
   - planner L p50 ≤ 1.42 s (+10 % over the green8 arm's 1.29 s);
   - reported, not targeted: overall executor p99 (bounded by prefill-overlap ticks, ~72 ms, which the gate does not
     touch), decode ms, gate waits per call, staleness p99.
3. **Readings / prediction.** A decode step is ~80 ms; with a 55 ms window, 195 ms of each 250 ms period is free,
   room for two steps instead of three, so decode slows by up to ~1/3 (550 → ~700 ms) and L by ~0.15 s: the L target
   is at risk. W = 55 (alone tick + margin) and W = 70 bracket the window.
   - decode-overlap ticks ≈ alone and L within target → release-aware yielding is the mechanism for decode;
   - ticks fall but L misses → the price is decode throughput; next lever is a shorter step (fewer MTP tokens per
     verify) or yielding only when the executor's slack is small;
   - ticks do not fall → steps overrun the gap (the EWMA estimate is wrong or steps vary), read gate waits and step
     durations.
4. **Prior work.** `../bw_interference` (green8 arm), `../coloc_profile` (decomposition), EdgePace (sub-layer
   quanta gated by CPU-PMU signals of a CPU foreground).
5. **Setup.** `harness/executor_schedule.py`, `harness/decode_gate.py`, gate between decode steps in
   `harness/qwen_backend.py`, `planner_process.py` (`RCR_DECODE_GATE_BUSY_MS`, `RCR_EXECUTOR_PERIOD_S` set by
   run_replay.sh per executor); arms coloc_mps_prio_green8, coloc_mps_prio_green8_gate55,
   coloc_mps_prio_green8_gate70, then the best gate arm again in a separate directory; grid1209dec environment,
   Memory_Exploration_case1. Offline check of the gate rule: windows and waits on synthetic times (done: a step at
   +0.200 s with an 80 ms estimate waits 110 ms to +0.310 s; at +0.170 s it starts and ends at the release).
6. **Cost and stop.** 4 cells × ~8 min.
## Refined prediction from the measured step time (2026-12-16, offline)

- **Step time.** In the n8 nsys trace (`../planner_roofline_thor/results/opt/raw/nsys_opt_n8_a.sqlite`, planner alone, current build), one decode step is three MTP draft forwards (~4.8 ms each, one `bf16_matvec` each) followed by one verify forward (~75 ms). That is **s ≈ 85 ms**, and the call makes 4 steps in 342 ms. On the 8-SM partition with no executor overlap, s is 85–93 ms (decode is about +9 % on 8 SMs).
- **Rule.** The gate admits a step only if it ends before the next release window [r, r + W). Steps cannot be split, so each period of T = 250 ms holds k = ⌊(T − W) / s⌋ steps. The cost of the gate is therefore quantised:
  - k = 2 when s ≤ (T − W) / 2, that is 97.5 ms for W = 55 and 90 ms for W = 70;
  - otherwise k = 1, and decode roughly doubles.
- **Simulation** (500 uniformly random decode start phases, 4 steps per call):

  | W (ms) | s = 85 | s = 93 | s = 100 |
  |---|---|---|---|
  | 55 | 491 / 547 | 517 / 571 | 880 / 980 |
  | 70 | 506 / 562 | 881 / 981 | 895 / 995 |

  The cells are gated decode mean / p90 in ms. For reference, the ungated green8 arm measured decode p50 549 ms with the executor overlapping.
- **Prediction.**
  - gate55: s sits below its 97.5 ms cliff, so decode is about 490–520 ms. That is no slower than ungated, because the steps no longer run beside the executor and lose the overlap slowdown. L ≈ 1.25–1.30 s, and both targets should be met.
  - gate70: s sits at its 90 ms cliff. Steps above 90 ms get one step per period, giving decode ≈ 0.9 s and L ≈ 1.6–1.7 s, so the L target is missed.
  - The original reading in field 3 assumed s ≈ 80 ms with three steps per period. The step time measured here changes that to two steps per period, so the expected cost moves from "about one third slower" to "a cliff at s = (T − W) / k".
- **What it implies for the design.** The gate's price is set by how many whole steps fit in the free part of each period, not by the free fraction (T − W) / T. A release-aware gate therefore needs to control its quantum. The candidates are:
  - gate at the draft/verify boundary inside a step, splitting it into ~15 ms and ~75 ms quanta;
  - pick the MTP draft length K so that k steps fit;
  - shrink W to the measured tick.
  EdgePace makes its quanta small (sub-layer, ~2.3 ms) for the same reason. Here the quantum is bounded below by one CUDA-graph replay. If gate70 lands on the cliff while gate55 does not, that difference is the evidence for this point.

7. **Result.** (2026-12-16 21:09–21:38, after the reboot with the clocks pinned again (ISSUE-129); grid `gate1` + a
   bracketing reference `gate1_ref2`; `results/gate1_analysis.json`, `results/gate1_ref2_analysis.json`). ms unless noted.

   | arm | exec p50 / p99 | decode-overlap tick p50 / p99 | prefill-overlap tick p50 / p99 | L p50 / p99 (s) | decode p50 | gate waits per call (p50), wait ms | active decode ms |
   |---|---|---|---|---|---|---|---|
   | green8 (first) | 70.1 / 78.9 | 69.0 / 78.3 | 71.4 / 79.0 | 1.29 / 1.67 | 552 | 0, 0 | 552 |
   | gate55 | 57.3 / 73.9 | **48.2 / 49.3** | 71.4 / 74.3 | **1.50** / 1.85 | 743 | 3, 234 | 475 |
   | gate70 | 48.2 / 73.8 | **48.1 / 48.7** | 71.2 / 74.6 | **2.00** / 2.25 | 1244 | 5, 766 | 478 |
   | green8 (last) | 70.1 / 75.9 | 69.5 / 73.6 | 71.3 / 76.9 | 1.29 / 1.54 | 552 | 0, 0 | 552 |

   - The two green8 cells agree (L 1.29 s both, decode 552 ms both) and match the pre-reboot arm (1.29 s, 549–553 ms),
     so the gate arms are compared against a stable reference. No tick exceeded 200 ms in any cell.
   - Ticks: both gates bring decode-overlap ticks to the alone level (48–49 ms p99 against 50.8 ms exec_alone this
     session): the first acceptance target is met. Overall executor p99 stays ~74 ms, set by prefill-overlap ticks,
     which the gate does not touch (as stated in field 2).
   - L: gate55 1.50 s and gate70 2.00 s, both above the 1.42 s target. Reading row 2 of field 3: the ticks fall but L
     misses; the price is decode throughput.
   - Where the time goes: active decode falls from 552 to ~476 ms (−14 %) once steps no longer run beside the
     executor; the gate adds 234 ms (gate55) and 766 ms (gate70) of waiting. Calls emit 17 output tokens (p50), about
     6 steps of ~86 ms; the offline prediction assumed 4 steps (the n8 nsys call). With the refined model, 6 steps of
     85 ms give 741 ms (W = 55; measured 743) and the cliff for W = 70 (two steps need s ≤ 90 ms, and steps vary
     around 86 ms, so many periods hold one step; measured 1244 ms).
   - Conclusion: release-aware yielding at step granularity removes the decode overlap completely, and its cost is the
     step quantisation the model predicts: decode ≈ ⌈n / k⌉ periods. At T = 250 ms, k is at most 2 (the verify forward
     alone is ~75 ms), so 6 steps cost three periods. The step-count error in the offline prediction is corrected here;
     the cliff itself was predicted correctly.
   - Next levers, all quantum- or slack-related: (a) yield only when the executor's slack requires it (the 200 ms
     deadline is met without the gate, `../../notes/executor_objective_analysis.md`), (b) a finer quantum (pausing
     between draft and verify needs a frontend change in `qwen36_thor.py`, outside this plan), (c) shorter periods,
     where the gate starves decode (`../colocation_frontier_model/`, experiment 2 of the chain).
