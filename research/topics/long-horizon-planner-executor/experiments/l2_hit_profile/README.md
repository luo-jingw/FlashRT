# 规划器与执行器每个 kernel 的 L2 读命中分布（Thor）

## 实验说明

1. **为什么做，和主线的关系**：统一问题是“规划器每次调用搬多少字节、什么时候搬”（`plan.md` 当前计划）。要决定字节省在哪，需要知道哪些 kernel 的读请求落到 DRAM。两个具体问题：
   - GDN（线性注意力）的 L2 读 miss 率大不大；如果大，递归状态或分块状态能否放进 shared memory 而不经 L2 / DRAM。
   - L2 命中在 kernel 之间怎样分布，比现有的 5 档分桶更细。现有的执行器分桶（`../l2_interference_repro/README.md`）用的是 `lts__t_sector_hit_rate`，它把每次写都算作命中（SoCC'25 §4.3），会高估命中率；规划器的 roofline 捕获（`../planner_roofline_thor/`）没有命中计数，且每个 kernel 前清空 L2。

2. **指标与判读**：每个 kernel 的读扇区、读命中、读 miss（`lts__t_sectors_op_read{,_lookup_hit,_lookup_miss}`）、写扇区、DRAM 填充扇区（`lts__d_sectors_fill_sysmem`）、L1 命中率、每 block 的 shared memory 与寄存器、grid / block、ncu 测得的耗时（只用作分布的权重）。读命中率 = 1 − DRAM 填充扇区 / 读扇区（不含写；采集方式见第 4 条）。按类别汇总；按读命中率 10 % 一档画耗时加权分布；warm 与 cold 之差是跨 kernel 的复用。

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
   - 单元：P8（8 帧 prefill，全部 kernel；warm 与 cold）、D8（8 帧 decode，前 420 个 kernel）、P32（32 帧 prefill，全部 kernel）、E1（π0.5 一个稳态 tick）。
   - warm = `--cache-control none`（保留前一个 kernel 留下的 L2 内容）；cold = `--cache-control all`。
   - 采集方式决定 warm 数据是否有效（2026-12-17 在 Thor 上核对，`data/`）：
     - 13 个计数需要 4 遍 kernel 重放。重放前后 ncu 保存、恢复显存，会扰动 L2；后几遍又被前几遍预热。结果：footprint 放得进 L2 的 kernel，lookup miss ≈ 0，而 DRAM 填充偏冷。例：6 MB 的 GEMM lookup miss 220 扇区，实际 13.1 万；执行器一个 tick 的 DRAM 填充 8.19 GB，实际 6.32 GB。
     - application replay（每遍重跑整个进程）在执行器上 miss 与 DRAM 填充一致（6.32 vs 6.32 GB），但在规划器上卡在第 33 个 kernel，无法使用。
     - `metrics_1pass.txt`（耗时、读扇区、DRAM 填充）只需 1 遍、不重放。执行器上与 application replay 逐 kernel 一致：3117 个 kernel 的 DRAM 填充绝对差合计 0.02 GB。
     - 因此 warm 结果取单遍单元（P8s、D8s、P32s、E1s），读命中率 = 1 − DRAM 填充 / 读扇区；cold 单元 P8c 每遍清空 L2，13 个计数自洽（miss / 填充 = 1.00）。写扇区、shared memory、寄存器与缓存状态无关，取自 P8w。
     - P8w、D8w、P32w、E1w 的命中率无效，只保留其中与缓存状态无关的计数。
   - 时钟：沿用用户设定的 jetson_clocks（CPU 2601 MHz、GPU 1575 MHz），`state.log` 记录。

5. **代价与停止条件**：占用共享 Thor，GPU 锁下逐单元运行；预计 2–4 小时（ncu 每个 kernel 多遍重放）。停下报告：计数口径对不上（判读表最后一行）；某单元因 ncu 失败没有数据时，记录后继续其余单元。

6. **结果**（2026-12-17，Thor，jetson_clocks，GPU 空闲；`data/<单元>/summary.json`，`python3 analyze_l2_hit.py`）：

   **规划器 prefill，按类别**（读命中率 = 1 − DRAM 填充 / 读扇区；写为 L2 写扇区，是 DRAM 写的上界）

   | 类别 | 8 帧 ms | 8 帧 warm 命中 | 8 帧 cold 命中 | 8 帧 DRAM 读 GB（warm / cold） | 8 帧 L2 写 GB | 32 帧 ms | 32 帧 warm 命中 | 32 帧 DRAM 读 GB |
   |---|---|---|---|---|---|---|---|---|
   | GEMM | 215 | 91.9 % | 91.0 % | 18.4 / 20.4 | 9.7 | 725 | 95.5 % | 41.2 |
   | GDN（不含 output_o） | 128 | 73.1 % | 64.7 % | 3.5 / 4.5 | 7.7 | 508 | 64.8 % | 17.8 |
   | 激活量化 | 87 | 32.4 % | 7.3 % | 5.0 / 6.8 | 2.6 | 331 | 24.6 % | 21.9 |
   | 注意力 | 68 | 93.4 % | 89.6 % | 0.8 / 1.3 | 2.9 | 409 | 94.9 % | 5.1 |
   | GDN output_o | 40 | 71.8 % | 68.7 % | 2.4 / 2.6 | 2.3 | 152 | 69.0 % | 10.3 |
   | norm | 39 | 61.8 % | 17.3 % | 1.5 / 3.3 | 2.5 | 155 | 35.5 % | 10.2 |
   | 合计 | 590 | | | 32.8 / 40.7 | 28.6 | 2323 | | 112.6 |

   **GDN 各 kernel（8 帧）**

   | kernel | ms | warm 命中 | cold 命中 | DRAM 读 GB | L2 写 GB | 平均 DRAM 带宽（读 + 写上界） | shared memory / block |
   |---|---|---|---|---|---|---|---|
   | chunk_h | 44.6 | 74.4 % | 65.5 % | 1.61 | 3.95 | 125 GB/s | 96.5 KB |
   | output_o | 39.7 | 71.8 % | 68.7 % | 2.37 | 2.31 | 118 GB/s | 40 KB |
   | conv1d（分块并行） | 35.4 | 77.1 % | 77.0 % | 1.00 | 1.00 | 57 GB/s | 0 |
   | solve_tril | 22.0 | 97.5 % | 73.0 % | 0.01 | 0.31 | 15 GB/s | 32.5 KB |
   | pack_recompute_rhs | 17.5 | 36.9 % | 36.6 % | 0.81 | 1.21 | 115 GB/s | 0 |
   | wy_norm_qk | 6.2 | 96.5 % | 0.2 % | 0.01 | 1.20 | 196 GB/s | 0 |

   32 帧时，wy_norm_qk 的 warm 命中回到 0.1 %，wy_cumsum 4.2 %，与 8 帧的 cold 相同。

   **耗时加权的命中分布**（ms，每档 10 %）

   | 单元 | 0–10 | 10–20 | 20–30 | 30–40 | 40–50 | 50–60 | 60–70 | 70–80 | 80–90 | 90–100 |
   |---|---|---|---|---|---|---|---|---|---|---|
   | 规划器 8 帧 prefill warm | 67 | 4 | 23 | 35 | 10 | 28 | 5 | 120 | 5 | 294 |
   | 规划器 8 帧 prefill cold | 148 | 1 | 25 | 33 | 11 | 6 | 86 | 58 | 2 | 234 |
   | 规划器 32 帧 prefill warm | 460 | 10 | 22 | 121 | 50 | 27 | 340 | 149 | 1 | 1143 |
   | 规划器 8 帧 decode warm（前 420 个 kernel） | 3.4 | 0.4 | 0.3 | 10.5 | 15.0 | 0.5 | 0.3 | 0.7 | 0.5 | 1.5 |
   | 执行器一个 tick warm | 11.1 | 11.9 | 0.1 | 0.9 | 2.2 | 2.0 | 4.5 | 3.8 | 16.5 | 13.6 |

   - 规划器 8 帧 prefill 的 0–10 % 档主要是 `silu_mul_merged_to_nvfp4`（MLP 中间激活，57 ms，warm 下仍为 0 %）。
   - decode 的 GDN 递归 kernel 命中 94 %，耗时 1.1 ms，占 decode 前 420 个 kernel 的 3 %；decode 的时间在 GEMM（命中 40 %，权重 5.9 GB 来自 DRAM，206 GB/s）。
   - 执行器：命中 < 20 % 的 kernel 占 35 %（nvjet FP8 GEMM、geglu），≥ 80 % 的占 45 %（cutlass GEMM、注意力、norm）。旧分桶（`../l2_interference_repro/`）为 < 20 % 占 39 %、60–80 % 占 46 %、≥ 80 % 约 0。

   **规划器 prefill，按推理组件**（`analyze_components.py`，`data/components.json`）。按 kernel 在层内的位置归类：子层以 `add_out` 结束，`residual_add_rms_norm_to_nvfp4` 开始 GDN 层的 MLP；含 `chunk_h` 的子层是 GDN，含 `kernel_mha` 的是全注意力。8 帧 prefill 为 1014 个 token（norm kernel 的 grid）。

   | 组件 | 8 帧 ms | 时间占比 | 8 帧 cold 命中 | 8 帧 warm 命中 | 32 帧 warm 命中 | 8 帧 warm DRAM 读 GB |
   |---|---|---|---|---|---|---|
   | 层间 norm 与残差 | 39.0 | 7 % | 14 % | 65 % | 45 % | 1.77 |
   | GDN 输入投影 | 47.4 | 8 % | 94 % | 94 % | 97 % | 2.82 |
   | GDN 核心 | 180.5 | 31 % | 61 % | 70 % | 61 % | 7.09 |
   | GDN 输出投影 | 29.4 | 5 % | 81 % | 89 % | 88 % | 1.68 |
   | 注意力 QKV 投影 | 43.8 | 7 % | 76 % | 79 % | 87 % | 2.96 |
   | 注意力核心 | 55.4 | 9 % | 98 % | 98 % | 99 % | 0.19 |
   | 注意力输出投影 | 9.7 | 2 % | 81 % | 87 % | 87 % | 0.65 |
   | MLP 上投影 | 74.7 | 13 % | 93 % | 93 % | 97 % | 6.52 |
   | MLP 激活量化 | 65.9 | 11 % | 8 % | 11 % | 9 % | 4.96 |
   | MLP 下投影 | 35.6 | 6 % | 92 % | 93 % | 96 % | 3.41 |
   | 其他 | 8.1 | 1 % | 31 % | 29 % | 31 % | 0.74 |

   - 投影 GEMM 与注意力核心命中 76–98 %，冷热与上下文长度影响小：同一块权重或 KV 被多个 tile 复用，DRAM 读接近权重本身。
   - MLP 激活量化命中约 10 %，冷热与 32 帧相同：输入是上投影的输出（1014 × 34816 × 2 B ≈ 71 MB / 层），大于 L2；占 8 帧 DRAM 读的 15 %。
   - 层间 norm 与残差 14 % → 65 %（cold → warm），32 帧 45 %；GDN 核心 61 % → 70 %，32 帧 61 %：这两类靠上一个 kernel 留在 L2 的输出，复用随上下文消失。

   **对照判读表**
   - 第 1 行（GDN miss ≥ 50 % 且占 DRAM 大头）：不符。warm 下 GDN 读 miss 27 %（8 帧）、35 %（32 帧）；GDN 的 DRAM 读占 prefill 的 11 %（8 帧）、16 %（32 帧）。
   - 第 2 行（miss < 20 %）：不符。实测落在两行之间，没有对应行。
   - 第 3 行（GDN warm 与 cold 差别大）：8 帧符合。小 GDN kernel 的输入来自上一个 kernel 的输出，warm 下留在 L2（wy_norm_qk 0.2 % → 96.5 %，solve_tril 73 % → 97.5 %）；整个 prefill 的 DRAM 读从 40.7 GB 降到 32.8 GB（19 %）。32 帧时这部分复用消失。
   - 第 4 行（执行器高命中组比例下降）：不符，方向相反。≥ 80 % 组从约 0 升到 45 %。旧分桶偏低的原因是多遍重放扰动 L2，不是写命中抬高。
   - 第 5 行（计数对不上）：多遍重放的 warm 单元出现（E1w miss / 填充 = 0.32）。原因已查明并换用单遍采集，见第 4 条；结论只用单遍和 cold 单元。

   **结论**
   - GDN 不适合改成把状态放进 shared memory。依据有三条：
     - chunk_h 已经把状态块放在 shared memory 里（推断：每 block 用 96.5 KB，单头状态 128 × 128 fp32 = 64 KB）；
     - GDN kernel 的平均 DRAM 带宽（含写的上界）≤ 125 GB/s，低于 Thor 上测到的 283 GB/s，读 miss 不是它们的限制；
     - 离开芯片的主要是 chunk_h 的写（8 帧、1014 个 token 时共 3.95 GB L2 写扇区，约 82 MB / 层）与卷积输出，远大于 shared memory 合计 4.5 MB 和 L2 32 MB。
     置信度：中。DRAM 写只有 L2 写扇区这个上界，Thor 没有 `dram__*` 计数。
   - prefill 里跨 kernel 的 L2 复用真实存在，取决于相邻 kernel 之间的中间张量能否放进 L2。8 帧时省下 19 % 的 DRAM 读；32 帧时每层中间张量超过 L2，这部分复用消失（推断：依据是同一批 kernel 在 32 帧时回到 cold 命中率，中间张量大小没有直接测量）。共置时执行器占用 L2，会更早失去这部分复用，这正是 L2 隔离要保护的对象。
   - 执行器的 L2 暴露比旧分桶显示的更大：45 % 的时间在命中 ≥ 80 % 的 kernel 上。旧结论“L2 污染只伤高命中的那一半”方向不变，但这一半的实际命中率更高。
   - 去向：本 README；规划器 prefill 跨 kernel 复用随上下文消失写入 `plan.md` 线二；旧执行器分桶需用单遍口径重画，记入 `issues.md`。
