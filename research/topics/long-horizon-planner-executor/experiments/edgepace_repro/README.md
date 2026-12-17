# EdgePace 策略在 Thor 共置上的对照组（按论文重写）

## 立项

1. **为什么做，和主线的关系。** EdgePace（arXiv 2610.37307）是和我们最接近的已有工作：统一内存上，LLM 与周期性实时
   任务同片运行，按截止期余量和输出新鲜度暂停 LLM，含 Thor。它没有公开代码。把它的策略放进我们的回放，用它自己的
   指标（前台超时率、结果新鲜度）和我们的上下文长度比较，回答两件事：在它的框架里我们的场景表现如何；它的机制在长的
   多帧上下文下是否失效、失效在哪。
2. **重写的规则**（`../../harness/freshness_gate.py`，对应其 Algorithm 1）：
   - 截止期紧迫度 U：decode 的一步会和执行器下一个忙窗口 [release, release + W) 重叠时 U = 1，暂停到窗口结束；
   - 新鲜度标志 F：L_fresh = 快照时间 + 3.2 s − 现在 − 估计剩余（剩余步数 × 步长，均为跨调用的 EWMA），
     L_fresh ≤ 0 时 F = 1，强制运行（对应其 F = 1 时强制 ADMIT）。
   与原文的差别：
   - 暂停粒度是 decode 的一步（约 85 ms），不是子层（约 2.3 ms），因为 prefill 内的暂停点需要改规划器前端；
   - prefill 不暂停；
   - 不用 CPU PMU 的访存压力信号 D、S，因为我们的前台在 GPU 上；
   - ρ 退化为 U。
3. **测量量与预先写好的判读。** 每格：执行器超时率（> 200 ms）与 tick p99；指令滞后 p99；新鲜度达标率（滞后
   ≤ 3.2 s 的 tick 比例）；L p50；强制运行的步数（`gate_forced`）。

   | 结果 | 说明什么 | 下一步 |
   |---|---|---|
   | 8 张帧时三组都 0 超时、达标率接近 1；EdgePace 组的 L 介于 green8 和 gate55 之间 | 短上下文下，它的策略在我们的场景里可用，新鲜度兜底起作用 | 看长上下文 |
   | 12 / 32 张帧时 EdgePace 组几乎每步都被强制运行，tick 和 L 都退化成 green8 | 新鲜度预算一开始就不够：瓶颈是 prefill 随上下文增长，暂停类策略只能在“保执行器”和“保新鲜”之间二选一 | 复用（减少 prefill）是 EdgePace 框架之外的必要条件 |
   | 长上下文时 EdgePace 组仍明显好于 green8 | 暂停仍有余地 | 细化到 prefill 内部的暂停点（需改前端，回到 plan） |
4. **已有工作。** `../decode_gate/`（gate55 / gate70：decode 重叠的 tick 回到单独水平，L 1.50 / 2.00 s）；
   EdgePace §4.3–4.4（Thor 上前台 miss 降 48.9–56.6%，吞吐保留 72.7–93.2%，评测为 246 token 输入、≤16 token 输出）。
5. **设置。** `robocerebra_replay/run_grid.sh`，Memory_Exploration_case1，grid1209dec 环境，时钟固定（ISSUE-129）；
   `RCR_N_RECENT` ∈ {8, 12, 32}；每个长度四组：coloc_mps_prio（基线）、coloc_mps_prio_green8、
   coloc_mps_prio_green8_gate55、coloc_mps_prio_green8_edgepace55；最后复跑 8 张帧的 green8 作为同一会话的参照。
   所有组的通用设置一致：回答前缀、前缀复用、流式下发（`RCR_ENFORCE_FORMAT=1 RCR_PREFIX_REUSE=1
   RCR_STREAM_DECISION=1`）、最近帧对齐 0.5 s 网格（第十四轮起的代码默认）、graph 修复、CPU 时钟固定。基线组重跑的
   原因：12-09 的 grid1209ctx 早于网格对齐，和复现的各组不可直接比较。每格开始前等待 GPU 上没有其他用户的进程。
6. **代价与停止。** 13 格，每格约 8–12 分钟，约 2–2.5 小时（不含等 GPU 空闲的时间）。参照格与第一格的 L 相差超过 5% 时，以同一会话的数据为准并记录。
7. **结果。** （待填）
