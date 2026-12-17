# 规划器与执行器每个 kernel 的 L2 读命中分布（Thor）

## 实验说明

1. **为什么做，和主线的关系**：统一问题是“规划器每次调用搬多少字节、什么时候搬”（`plan.md` 当前计划）。要决定字节省在哪，需要知道哪些 kernel 的读请求落到 DRAM。两个具体问题：
   - GDN（线性注意力）的 L2 读 miss 率大不大；如果大，递归状态或分块状态能否放进 shared memory 而不经 L2 / DRAM。
   - L2 命中在 kernel 之间怎样分布，比现有的 5 档分桶更细。现有的执行器分桶（`../l2_interference_repro/README.md`）用的是 `lts__t_sector_hit_rate`，它把每次写都算作命中（SoCC'25 §4.3），会高估命中率；规划器的 roofline 捕获（`../planner_roofline_thor/`）没有命中计数，且每个 kernel 前清空 L2。

2. **指标与判读**：每个 kernel 的读扇区、读命中、读 miss（`lts__t_sectors_op_read{,_lookup_hit,_lookup_miss}`）、写扇区、DRAM 填充扇区（`lts__d_sectors_fill_sysmem`）、L1 命中率、每 block 的 shared memory 与寄存器、grid / block、ncu 测得的耗时（只用作分布的权重）。读命中率 = hit / (hit + miss)。按类别汇总；按读命中率 10 % 一档画耗时加权分布；warm 与 cold 之差是跨 kernel 的复用。

   | 结果 | 说明什么 | 下一步 |
   |---|---|---|
   | GDN 各 kernel 的读 miss 率高（warm 下 ≥ 50 %），且占 prefill DRAM 字节的大头 | GDN 的字节真正来自 DRAM，片上驻留有价值 | 按 kernel 拆出读的是哪类数据（输入 q/k/v、分块状态 h、递归状态），对照 shared memory 容量估算可省的字节 |
   | GDN 的读 miss 率低（warm 下 < 20 %） | 状态已基本留在 L2，放进 shared memory 省不了 DRAM 字节 | 不做 shared memory 方向；GDN 的耗时归因到并行度或计算 |
   | GDN 的 warm 与 cold 命中率差别大 | 跨 kernel 复用（例如 chunk_h 写、output_o 读的分块状态）靠 L2 维持，共置时会被冲掉 | 这类数据是 L2 隔离要保护的对象，写入线二 |
   | 执行器用只读口径后，高命中组的比例明显下降 | 之前的分桶被写命中抬高 | 用新口径重画分桶，复核共置减速的归因 |
   | 读 hit + miss 与读扇区、或 miss 与 DRAM 填充对不上（差 > 2 倍且无法解释） | 计数口径不可用 | 停下报告，不出结论 |

3. **已有工作**：
   - `../planner_roofline_thor/README.md`：8 张 prefill 581 ms，线性注意力 91 ms 余量；ncu 清空 L2 后的字节是上界；decode 的 `gated_deltanet_recurrent_inout`（每层递归状态 48 × 128 × 128 fp32 = 3.1 MB）按冷计数达到 403 GB/s，超过 DRAM 上限，说明运行时状态部分留在 L2。
   - `../l2_interference_repro/README.md`：π0.5 一个 tick，命中 < 20 % 的 kernel 占 39 %；口径含写命中。
   - SoCC'25（arXiv 2501.16909 §4.3）：NCU 把写算作命中，纯拷贝 kernel 命中率稳定在约 50 %。
   - Thor 设备属性（本次读取）：20 个 SM，每 SM shared memory 228 KB（合计 4.5 MB），L2 32 MB。

4. **设置**：
   - 规划器：RoboCerebra 回放，Memory_Exploration/case1 第 10 次调用，规划器单独运行，部署配置（前缀 KV 复用、格式约束、决策不流式），沿用 `../planner_roofline_thor/run_ncu.sh`。
   - 单元：P8w（8 帧 prefill，warm，全部 kernel）、P8c（同上，cold）、D8w（8 帧 decode，warm，前 420 个 kernel）、P32w（32 帧 prefill，warm，前 420 个 kernel，约 16 层）、E1w（π0.5 一个稳态 tick，warm）。
   - warm = `--cache-control none`（保留前一个 kernel 留下的 L2 内容）；cold = `--cache-control all`。在一个小 GEMM 上核对过：13 个计数与 5 个计数给出相同的命中数（1301 万扇区），读 miss 与 DRAM 填充一致（52.8 万 vs 53.0 万），warm 结果不受多遍重放自身预热的影响。
   - 时钟：沿用用户设定的 jetson_clocks（CPU 2601 MHz、GPU 1575 MHz），`state.log` 记录。

5. **代价与停止条件**：占用共享 Thor，GPU 锁下逐单元运行；预计 2–4 小时（ncu 每个 kernel 多遍重放）。停下报告：计数口径对不上（判读表最后一行）；某单元因 ncu 失败没有数据时，记录后继续其余单元。

6. **结果**（做完后填）：
