# Thor decode 快慢状态

## Brief

1. 为什么：规划器在 Thor 上 decode 每步在约 85 ms 与 105–140 ms 两种状态间切换，每种持续几十次调用（ISSUE-126）。
   8 张最近帧时同一版本 decode 每 token 在 24 ms 与 50 ms 之间，影响大于 roofline 项目全部 kernel 优化之和，
   并决定 L 的 p99；共置时规划器的延迟可预测性取决于它。原因不明，无法判断是机器状态、调度还是统一内存的行为。
2. 测什么（Thor，GPU 锁内，planner 单独）：每 0.5 s 一个窗口，记录
   - 生产 tile（<128,128,256>、<128,256,128>）与窄 tile（<128,64,512>）的 `lm_head` 形状 GEMM 每次耗时；
   - 1 GiB 设备内拷贝的带宽（只受内存系统影响，不受 SM 侧影响）；
   - GPC 时钟（`/sys/class/devfreq/gpu-gpc-0/cur_freq`）、`/proc/vmstat` 的 compact / pgmigrate / thp 增量、
     UVM 内核线程 CPU 时间、tegrastats 的 VDD_GPU 与 VDD_CPU_SOC_MSS。

   | 结果 | 说明 | 下一步 |
   |---|---|---|
   | 独立循环里不出现慢状态 | 慢状态需要规划器的负载形态（突发、CUDA graph、分配） | 在回放中带同样的采样 |
   | 慢状态时拷贝带宽与 GEMM 同比下降 | 内存系统侧（EMC 频率或内存竞争） | 看 MSS 功耗、vmstat 是否同步变化 |
   | 慢状态时拷贝不变、宽 tile 变慢、窄 tile 不变 | SM 侧（时钟或调度） | 看 GPC 时钟是否同步变化 |
   | 慢状态与 compaction / 迁移计数的突增同时出现 | 统一内存的页面活动 | 区分 THP 设置与 GPU 内存钉页 |
3. 已有：`planner_roofline_thor/` 第 5 阶段与 `gemm_sweep/`（三轮扫描，前两轮慢、第三轮快）；ISSUE-126；
   文献与社区调研（见下文"调研"）。
4. 设置：`state_probe.py`（复用 `planner_roofline_thor/gemm_sweep/libfp4_sweep.so`），`run_probe.sh` 同时启 tegrastats。
5. 成本与停止：一次 10 分钟；若出现慢状态即按读法表判读，不出现则转回放内采样。
6. 结果（第一轮，`results/probe1.jsonl`，2026-12-10 23:42 起 10 分钟，GPU 此前空闲约 15 分钟）：
   - 不需要规划器即可复现：前约 100 s 为慢状态，之后切到快状态并保持到结束（500 s）。
   - 慢 → 快：`lm_head` 形状 GEMM 每次 <128,128,256> 4.51 → 2.90 ms，<128,256,128> 7.89 → 3.07 ms，
     <128,64,512> 2.98 → 2.76 ms；1 GiB 拷贝 237 → 261 GB/s。
   - GPC 时钟全程 1575 MHz；UVM 线程 CPU 时间、compaction、页面迁移在两种状态下都为 0。
   - 功耗（tegrastats）：慢状态 VDD_GPU 约 26 W、VDD_CPU_SOC_MSS 约 18 W；切换后 37 W、23–24 W。
   - 读法：对应表中"拷贝基本不变、宽 tile 变慢、窄 tile 基本不变"一行，且排除规划器负载、统一内存页面活动与
     GPC 降频。并行度低的 kernel 慢 2.5 倍而满并行拷贝只慢 9 %，是访存延迟变长而非带宽封顶的特征（推断）；
     快状态下 GPU 与内存子系统功耗都更高，说明有一个未暴露的时钟或电源状态在负载持续约 100 s 后上调（推断）。
   - 第二轮（`results/clock1_*`，ncu `--clock-control none`，快状态）：GPC、SM、L2（lts）、SYS、FE 时钟均为
     1575 MHz；内存控制器通道（mcc）计数在 Thor 上不可用。慢状态的时钟样本见第三轮。
   - 第三轮（`results/clock2_*`、`results/bpmp1_clock_rates.log`，GPU 空闲 15 分钟后 4 分钟负载，同时以 root
     只读采样 BPMP 全部 504 个时钟，约 1.1 s 一次）：前 64 s 慢（<128,128,256> 4.41 ms），之后快（2.81 ms）。
     空闲、慢、快三段中没有任何一个时钟的值变化（EMC 4266 MHz，mcf / scf 1503 MHz，gpu_gpc / gpu_sys 1575 MHz）。
     ncu 在慢状态下单独测的 launch 同样慢（4.2–5.0 ms，快状态 2.75–3.0 ms），读字节数相同（22.35 M sector）。
     切换时各温度传感器约 52–55 °C；第一轮切换时约 51–52 °C，那一轮升温慢、切换晚（117 s 对 64 s）。
   - 第四轮（`results/thermal1_cycle.jsonl`，负载 / 空闲交替，GPU 锁全程持有）：

     | 阶段 | 前一段空闲 | 负载开始时 tj | 状态 |
     |---|---|---|---|
     | 负载 150 s | 上一任务结束后约 7 分钟 | 56 °C | 全程快（2.77 ms） |
     | 负载 90 s | 30 s（tj 降到 55 °C） | 61 °C | 全程快 |
     | 负载 150 s | 180 s（tj 降到 48 °C） | 54 °C | 全程快 |
     | 负载 150 s | 600 s（tj 降到 43 °C） | 47 °C | 前 45 s 慢（4.38 ms），tj 升到约 53–55 °C 时转快 |

     最后一段切换时 BPMP 时钟同样无变化；Linux 温控区在 80 °C 以下没有触发点。
   - 结论：慢状态是一个与温度相关、带滞后的硬件或固件状态，不是时钟。芯片从冷态（约 43–47 °C 以下）开始负载时
     进入慢状态，升到约 52–55 °C 时转快；转快后降到 48 °C 仍保持快。下沿在 43–48 °C 之间，或取决于空闲时长
     （3–10 分钟之间），本轮无法区分。机制未确定。
   - 第五轮（`results/latency1_cycle.jsonl`，空闲到 tj 39 °C 后负载 240 s）：130 s 内慢（GEMM 4.40 ms，拷贝
     229 GB/s），tj 约 52 °C 时转快（2.84 ms，262 GB/s）。单线程指针追逐（4 MiB、128 MiB、1 GiB、8 GiB，因 GEMM 与
     拷贝在两次测量间冲掉 L2，全部为 DRAM 访问）在两种状态下都是 537–546 ns，不变。
   - 读法修正：单次访存的延迟（含地址转换）不变；变的是有并发请求时的吞吐，并发度中等的 GEMM 降 35 %，满并行
     拷贝降 13 %。慢状态在内存系统处理并发请求的方式上（例如内存控制器的排队、仲裁或调度参数），不在单次访问
     延迟上（推断）。
   - 回放中的对应（`planner_roofline_thor/results/opt/raw/replay_*` 与 tegrastats）：规划器回放冷启动时 tj 已到
     51–61 °C 仍处于慢状态（140 ms/步）近 50 次调用；另有一次在 tj 74–76 °C 时进入每步 104 ms 的第三种状态，
     而同样温度的另一次回放没有。tj 不是唯一决定量；内存控制器实际依据的温度（如 DRAM 自身温度）不可见（推断）。
   - 第六轮（`results/latency2/cycle.jsonl` 与 `results/emc1/`，2026-12-11 01:41 起，tj 36 °C 冷启动，空闲 30 s
     后负载 900 s；同时以 root 只读采样 BPMP debugfs 的 `emc/dram_temp_range`、`emc/over_temp_state`、
     `actmon/mc_all_avg_activity`，0.5 s 一次）：
     - EMC 时序表全程为 `Nominal table`，没有进入 derated 表。
     - 冷态时 DRAM 报 MR4 5–6（JEDEC LPDDR5：低温，允许拉长刷新间隔），固件处于 `refresh interval * 2`；MR4 升到 7
       时切到 `nominal refresh interval`。
     - GEMM 4518 → 2824 us、拷贝 230 → 261 GB/s 的切换在这次变化后 1.0 s（用 MC 活动计数对齐两路时钟，误差约
       1 s），tj 51.8 °C。指针追逐延迟 537–545 ns 不变。负载结束后冷却，约 1110 s 时 MR4 回到 6、模式回到
       `refresh interval * 2`。
   - 总结：慢状态与固件的 "refresh interval * 2" 模式一一对应，该模式由 DRAM 自身温度（MR4 ≤ 6）选择。相对 tj 的
     "滞后"与"tj 不是唯一决定量"由 DRAM 温度滞后于 SoC 传感器解释（推断）。刷新更少本身不应损失带宽，故这一模式
     很可能同时带有其他内存控制器设置（推断，固件不公开）。机制调查到此为止。
   - 对共置工作的含义：可用的 DRAM 吞吐不是常数，冷 DRAM 时拷贝少 12 %、decode GEMM 慢 37 %。Thor 上的计时需在
     MR4 ≥ 7（持续负载数分钟后）进行，并随数据记录该模式。

## 调研

- 未找到描述 Thor 上同一现象的来源。相关的已确认来源：
  - Thor 的 EMC 由 BPMP 按客户端带宽请求与 actmon 利用率调整（高于 30 % 上调、低于 20 % 下调），档位
    665.6 / 2750 / 3200 / 4266 MHz，读数只在 debugfs（需 root）；SMMU 时钟随 EMC 档位变化
    （NVIDIA Jetson Thor 开发者指南 R38.2，Platform Power and Performance）。
  - Thor 是首个 UVM 全一致的 Jetson，使用 OpenRM 驱动（CUDA 13.0 for Jetson Thor 博客；R38.4 开发者指南）。
  - Orin 上 EMC 状态使访存型 GEMV 延迟变化达 45 %，BPMP 的带宽管理可覆盖用户锁定的 EMC，且读回值不反映实际值
    （arXiv:2606.16106）；JExplore（arXiv:2502.15773）发现 EMC 是推理时间最敏感的旋钮。
  - Grace Hopper 上页大小与访问计数迁移使 GPU 侧性能变化 2–4 倍，且随迭代变化（arXiv:2407.07850）。
- 与第一轮结果对照：页面活动（无 UVM、compaction 活动）与 GPC 降频（时钟不变）不成立；EMC 降到 3200 MHz 时拷贝约
  180 GB/s（社区测量），与慢状态的 237 GB/s 不符；其他用户占用 GPU 不能解释单一 kernel 慢 2.5 倍而拷贝只慢 9 %。

