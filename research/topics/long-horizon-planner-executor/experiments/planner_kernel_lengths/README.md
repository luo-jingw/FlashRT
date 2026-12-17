# 规划器 kernel 时长与线程块驻留时间（离线，Thor nsys）

## 立项

1. **为什么做，和主线的关系。** 主线是"一块 Thor 上同时跑规划器和执行器，执行器每个 tick 守住时限，同时规划器
   单次调用耗时 L 尽量小"。把 decode 限在 8 SM green context 之后，执行器仍比单独运行慢 1.2–1.3×，prefill 期间
   每个 tick 还要在规划器的 `chunk_h_kernel` 后面等约 11 ms（`../coloc_profile/`）。MPS 加优先级时，执行器新到的
   线程块排在规划器待发射的线程块前面，但要等**已经在 SM 上运行**的规划器线程块结束，所以等待时间由规划器线程块的
   驻留时间决定，而不是 kernel 时长。LithOS（SOSP'25）把剩余的等待归因于不可抢占的长 kernel，并靠切分 kernel
   解决。不知道规划器有哪些线程块驻留很长，就无法判断阶段 3 是否要做 kernel 切分、该切哪几个。
2. **测量量与预先写好的判读。** 每个 kernel 实例：时长、grid、block、每线程寄存器数；线程块驻留时间的上下界：
   上界 = kernel 时长；下界 = 时长 / 波数，波数 = ⌈grid / (20 SM × 每 SM 最多驻留块数)⌉，每 SM 最多驻留块数按
   线程数（≤ 2048）、寄存器（65536）和硬件上限 32 取最小（忽略共享内存限制，所以是下界）。按阶段（prefill / decode）
   和 kernel 名汇总：驻留下界 ≥ 2 ms 的 kernel、它们的调用次数、总时长，以及随上下文长度（8 / 32 张最近帧）的变化。

   | 结果 | 说明什么 | 下一步 |
   |---|---|---|
   | prefill 中少数 kernel（如 `chunk_h`）驻留下界接近 11 ms，且随上下文变长 | 剩余等待来自少数长驻留线程块，与 LithOS 的结论同构 | 阶段 3 加入"切分这些 kernel"（按 chunk 拆成多次 launch），先估算切分后的 tick |
   | 长驻留来自很多 kernel，分布宽 | 单点切分收益小 | 走 prefill 也限 SM 的方案（已测 pf16/pf8），不做切分 |
   | 所有 kernel 驻留下界都 ≪ 11 ms | 假设错误：等待不是线程块驻留造成的（可能是 MPS 调度粒度、内存或 CPU） | 阶段 3 的 nsys 拆解改为看 MPS 客户端切换与执行器 CPU 侧 |
   | decode 中存在驻留 ≥ 2 ms 的 kernel | 即使限 SM，decode 期间执行器仍会被它们阻塞（若共享 SM） | 让路窗口需覆盖该 kernel 的驻留时间 |
3. **已有工作。** `../coloc_profile/`：green8 时 prefill 期间每 tick 等待约 11 ms，主要在 `chunk_h_kernel` 后面
   （时间重叠统计，不是驻留时间）。`../planner_roofline_thor/`：每类 kernel 的耗时与 roofline，未统计 grid 与驻留。
   LithOS Figure 10：训练和长 prompt LLM 的 kernel 时长可达数毫秒到 30 ms 以上（A100，数据中心负载，参照用）。
4. **设置。** 输入为 `../planner_roofline_thor/results/opt/raw/` 中当前构建的 planner 单独运行 nsys：
   `nsys_opt_n8_a.sqlite`（8 张最近帧）、`nsys_opt_n32_a.sqlite`（32 张）、对照 `nsys_base_n8_a/b`（优化前构建，
   用于看两次采集之间的波动）。每个文件含一次被测调用，阶段由 NVTX 区间划分（`../robocerebra_replay/stage_breakdown.py`）。
   脚本 `kernel_lengths.py`。
5. **代价与停止。** 纯离线，几分钟。数据只有单次调用；若 n8 两次采集（base a/b）的同名 kernel 时长差超过 20 %，
   结论只取量级。
6. **结果。** （`results/kernel_lengths.json`，2026-12-16，输入为 2026-12-10/11 的 Thor nsys）

   | 采集 | 阶段 | kernel 总时长 ms | launch 数 | 驻留下界最大 ms | 驻留下界 p99 ms | 下界 ≥ 2 ms 的 launch | 最长的 kernel（时长 = 驻留上界）|
   |---|---|---|---|---|---|---|---|
   | 8 张，当前构建 | prefill | 520 | 1665 | 0.50（`chunk_h`）| 0.49 | 0 | `kernel_mha` 3.5 ms，grid 最大 3800 |
   | 8 张，当前构建 | decode | 337 | 6232 | 0.27（`bf16_matvec`）| 0.10 | 0 | FP4 GEMM 2.9 ms |
   | 32 张，当前构建 | prefill | 2442 | 4893 | 0.98（`chunk_h`）| 0.94 | 0 | `kernel_mha` 13.2 ms，grid 最大 7680 |
   | 32 张，当前构建 | decode | 672 | 12464 | 0.28 | 0.10 | 0 | FP4 GEMM 3.1 ms |
   | 8 张，优化前 a / b | prefill | 579 / 546 | 1663 / 1665 | 0.51 / 0.50 | 0.45 / 0.49 | 0 | — |

   - 没有一个 kernel 的线程块驻留下界达到 2 ms。最长的是 `chunk_h_kernel`：grid 96，8 张时下界 0.5 ms，32 张时
     1.0 ms，随上下文线性增长。上界里唯一超过 10 ms 的是 32 张时的 `kernel_mha`（13 ms），但它的 grid 有数千个块，
     单个块很短。同一配置两次采集（优化前 a / b）的下界差在 10 % 以内。
   - 因此 `../coloc_profile/` 中 green8 prefill 期间每 tick 约 11 ms 的等待（定义为 tick 内执行器各 kernel 之间
     空隙的总和，单独运行时 0.9 ms），不是被一个长驻留线程块挡住，而是执行器每个 kernel 启动时都要等规划器
     当时驻留的线程块退出，许多次亚毫秒等待累加起来（推断：单次等待受上表的驻留时间约束，每 tick 的空隙个数需要
     Thor 上的原始 sqlite 才能直接统计）。
   - 判读对应第三行的变体：等待来自线程块驻留，但驻留时间短而分散，没有可切分的少数长 kernel。LithOS 式的切分
     对这里帮助有限。prefill 侧限 SM 的已测结果（`../bw_interference/`："prefill 16, decode 8" 只再降 4 ms p99，
     L 多 0.10 s）也说明，只要规划器和执行器在时间上重叠，共享 DRAM 和 SM 就会留下约 1.2–1.3× 的减速。
   - 结论：阶段 3 不加入 kernel 切分。剩余的干扰要靠时间上错开（阶段 2 的 decode 让路），并把 prefill 让路
     （在层边界暂停）作为下一步候选。待补：Thor 恢复后，用 `../coloc_profile/analyze_profile.py` 的原始数据统计
     每 tick 的空隙个数与单次空隙时长分布，直接验证"许多次短等待"。
