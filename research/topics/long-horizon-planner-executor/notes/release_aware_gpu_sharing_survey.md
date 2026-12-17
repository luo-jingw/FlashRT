# 新颖性调研：单 GPU 上周期实时执行器 + best-effort LLM 规划器的「空间分区 + 释放感知步级时间门控」

调研日期 2026-12-16。来源标注：**[全文]** = 下载 PDF 并用 pdftotext 读了相关章节；**[部分]** = 读了摘要、引言和关键段落；**[二手]** = 未拿到全文，只核对了题目、作者和出处（Crossref），内容依据摘要或其他论文的转述，引用前需要再核对。

被检查的方案（下文统称「本方案」）：
- **空间**：planner decode 限制在 8-SM 的 green context 分区里（Thor 共 20 SM）。
- **时间**：decode 门控。如果一个 decode step（一次 CUDA graph replay，约 85 ms，不可分割）会和执行器下一个释放窗口 [r, r+W) 重叠，就先 hold 住这个 step。两边进程共享 t0 和周期 T，所以门控是「释放感知、以 step 为粒度」的时间划分。
- **量化代价**：每个周期能放进 floor((T−W)/s) 个完整 step；当 T−W < s 时 LLM 被饿死。

---

## 1. 论文卡片

### A. 实时 GPU 调度（RT 社区）

**[1] TimeGraph** — Kato et al., USENIX ATC 2011 **[全文]**
- 问题：多任务共享 GPU 时，GPU command 不可抢占，实时任务的响应时间不可控。
- 机制：在驱动层按优先级调度 GPU command group，再加上 GPU 资源预留 (C, T)。§5.1 有两种策略：Posterior Enforcement（budget > 0 时就可以提交，超支部分从下个周期扣除）；Apriori Enforcement（先预测 command group 的执行时长，**放得进剩余 budget 才提交**，见 Fig. 6b）。
- 释放感知：否。它看的是 budget 和 replenish，不看对方任务的释放时刻。粒度是 command group。
- 和本方案的关系：AE 是「不可分割单元放得进才放」这一 fit-check 思想的早期版本，但对照的是 budget，不是对方的释放窗口。没有分析量化代价，也没有空间分区。

**[2] GPUSync** — Elliott, Ward, Anderson, RTSS 2013 **[二手]**
- 用 k-exclusion lock 把 GPU 访问当作非抢占临界区，给出阻塞上界。属于反应式、基于锁的方案，粒度是一段 GPU 访问。不释放感知，也没有空间分区。

**[3] Server-based GPU access** — Kim, Patel, Wang, Rajkumar, RTCSA 2017（JSA 2018 扩展版）**[二手]**
- 由一个 GPU server 任务代理所有 GPU 请求，按优先级排队，并给出响应时间分析。属于反应式（priority），粒度是一次 GPU 请求，不释放感知。

**[4] GPES** — Zhou, Tong, Liu, RTAS 2015 **[二手]**
- 把 kernel 切成 sub-kernel 来模拟抢占，切片大小决定抢占延迟。这是「切小量子来降低阻塞」的 GPU 早期工作。属于反应式（priority），粒度是 sub-kernel。切片大小分析的是抢占延迟和开销，**不是**「量子与空闲窗口」的吞吐量化。

**[5] Deadline-based GPU scheduling with preemption** — Capodieci, Cavicchioli, Bertogna, Paramakuru, RTSS 2018 **[部分]**
- 在 NVIDIA hypervisor 上用特权 guest 实现 GPU 的 EDF + CBS（Constant Bandwidth Server），借助 Tegra 的 channel/TSG timeslice 抢占（见 "timeslice length, interleaving level" 一节）。
- 属于反应式（EDF 按 deadline 抢占）加带宽隔离，粒度是 timeslice 或硬件抢占点。不释放感知 best-effort 门控，没有空间分区。

**[6] Jetson/NVIDIA 内部机制系列** — Amert et al., RTSS 2017 (TX2)；Bakita & Anderson, RTAS 2023（libsmctrl，硬件计算分区）；Bakita & Anderson, RTAS 2024（揭示 TSG/timeslice 内部机制）**[全文]**
- RTSS'17 说明了 TX2 上多进程靠 time slicing 复用 GPU，同一进程内 kernel 按 FIFO 非抢占地阻塞后续 kernel（"Non-preemptive execution" 一节）。
- RTAS'23 用 SM mask 做空间分区（libsmctrl），这是本方案 green-context 分区的前身。RTAS'24 Fig. 6 记录了 TSG timeslice 的轮转（约 20 片 / 80 ms 的例子）。
- 释放感知：否。它们提供的是机制和测量，是本方案空间部分的直接 prior art。

**[7] RTGPU** — Zou et al., IEEE TPDS 2023（arXiv 2101.10463）**[部分]**
- 用 persistent threads 做 SM 级"虚拟 SM"分区，配合 federated scheduling 和固定优先级，给出硬实时分析。空间分区加分析，但对象是 RT 任务之间，不是 RT 与 best-effort 之间，也不按释放时刻门控。

**[8] Wang et al. 2024（Tegra timeslice ioctl）+ GCAPS** — Wang, Liu, Wong, Kim；arXiv 2401.16529 (2024)；GCAPS 发表于 ECRTS 2024 (LIPIcs 11) **[全文]**
- 用 Tegra 驱动的 ioctl 改 runlist 和 TSG timeslice，实现「RT 任务的 GPU 段一到达就抢占低优先级或 best-effort」。
- 有完整的响应时间分析：GCAPS 的 runlist 更新延迟 ε = α + θ（Def. 2）；低优先级阻塞上界 (η_i^g + 1)·ε（arXiv 版 §5 "Blocking time"）。
- 属于反应式（到达即抢占），粒度是 TSG timeslice（硬件抢占）。**不需要**释放感知，因为硬件抢占让阻塞只有 ε 量级。
- 这对本方案是重要对照：如果 Thor 上能用 TSG 抢占，阻塞可以压到 ε，不必在 step 粒度上 hold。

### B. ML 系统（GPU 共享 / 抢占）

**[9] REEF** — Han et al., OSDI 2022 **[部分]**
- 实时 DNN 任务到达时，在微秒级 kill 掉 best-effort kernel 并之后恢复（restore），再用 dynamic kernel padding 把 best-effort kernel 塞进 RT kernel 的空闲 CU。属于反应式（到达即抢占），粒度是 kernel（kill 后重跑）。不释放感知，空间上是 padding 而不是分区。

**[10] Orion** — Strati, Ma, Klimovic, EuroSys 2024 **[全文]**
- 按 kernel 的计算/访存画像，以及 SM_THRESHOLD，决定能否和 high-priority 的 kernel 同跑。§5.1.1 / Algorithm：**只有当已提交、未完成的 best-effort kernel 总时长没有超过 high-priority 请求延迟的 DUR_THRESHOLD 比例时，才提交下一个 BE kernel**。这样做是因为 BE kernel 一旦提交就无法被抢占。
- 这其实是「用非抢占量子的长度来约束阻塞」，但约束对象是 HP 请求延迟的一个比例，**不看 HP 的释放时刻**。属于反应式加量子长度上限，粒度是 kernel。

**[11] LithOS** — Coppock et al., SOSP 2025（arXiv 2504.15465）**[全文]**
- TPC 粒度的空间调度（TPC Stealing），加上 Kernel Atomizer：把 kernel 切成若干 thread-block 子集（atom），atom 时长由 atom_duration 调节，用来限制 HoL 阻塞，见 Algorithm 1 附近。
- 有空间分区，也有 sub-kernel 时间粒度，但策略是按优先级、反应式的，**不释放感知**。atom_duration 在调节「阻塞 vs 开销」，不涉及吞吐量化。

**[12] XSched** — Shen et al., OSDI 2025 **[全文]**
- 跨 XPU 的抢占式调度框架，分 Lv1/Lv2/Lv3 三级抢占。Lv3 在 Tegra 上借用 [8] 的 timeslice 中断接口。策略有 fixed priority、bandwidth partition（timeslice ∝ 带宽）、K-EDF 等。
- 属于反应式（priority/deadline hint）。粒度：Lv1/Lv2 是 command，Lv3 是硬件抢占。不释放感知。

### C. 边缘统一内存：LLM 与实时任务共置（最接近的一组）

**[13] Sereno** — Xin, Shi, Dong, Mi, OSDI 2026 **[全文]**
- 手机上前台 app 和后台 LLM 争内存带宽。§5.1 把 speculative decoding 的 draft 阶段按 Transformer 层切成亚毫秒子图，作为 yield 点。根据实时 contention score 调整让出强度。
- 属于反应式（看 contention 信号），粒度是 draft 子图（sub-ms）。**不看前台的释放时刻或 deadline**，EdgePace §1 也明确批评了这一点。没有空间分区。

**[14] EdgePace** — Mei et al., arXiv 2610.37307 (v4, 2026-12) **[全文]**
- 平台和本方案高度重合：Jetson Orin Nano / AGX Orin / **Thor**，以及 OnePlus 13；场景是「传感器处理 + LLM 反馈环」。
- **释放感知**：§3.3 第 1 步，前台 producer 发布 release、deadline 和历史响应时间。调度器据此算出前台 slack L_fg（到 deadline 的剩余时间减去预计剩余工作），再结合 PMU 压力和 LLM 新鲜度预算，从 BYPASS / ADMIT / HOLD 三档里选一档。HOLD 时每 1 ms 复查一次（Algorithm 1）。
- **量子大小分析**：§3.1 指出「已提交的量子必须跑完才能 yield」，所以量子必须远小于前台 deadline。Qwen2.5-1.5B 上，层级量子平均 44 ms（p95 89 ms），token 级 decode 量子平均 21 ms（p95 76 ms），都会吃掉甚至超过 33 ms 帧预算；sublayer 量子平均 2.26 ms。这里分析的是**响应性/阻塞**，没有给出 floor((T−W)/s) 式的吞吐量化。
- 限制：前台是 **CPU** 任务，干扰路径是统一内存带宽，没有 GPU 空间分区，也没有 GPU 上的 RT 执行器。

**[15] Ripple** — Zhang & Ma, arXiv 2611.01067 (2026-10) **[全文]**
- 平台是 DGX Spark (GB10, UMA)；场景是机器人 CPU 实时任务 + LLM/VLM。
- **释放感知**：§3 "System model" 里写明 PT 的释放时刻和 deadline 已知，"release time and deadlines are set in stone"。每个 CPU job 的 deadline slack 换算成 GPU 字节 allowance，按 grant（若干连续 layer unit）准入。
- **fit-check**：best-effort grant 只有在下一个 due time 之前能跑完时才放行（§3 "Main idea"）。
- **空间 + 时间结合**：§4 "Dynamic SM Regulation" 和 Related Work 都写到，通过 CUDA green context 对 LLM decode 做 per-grant 的 SM narrowing，原文是 "combines per-grant SM control through green contexts with temporal admission"。
- **理论**：声称给出了 best-effort 推理吞吐的第一个理论上界。但这个上界是把每个 unit 替换成同体积的恒速访存流（"fluid" 化，见 Evaluation 里的 diamonds），**正好消掉了离散量子效应**。Fig. 9 的 "budget wait" 和 grant 间隙是量化损失的经验体现，文中没有闭式分析。
- 限制：RT 任务在 **CPU** 上，约束是带宽字节数，不是 GPU 计算时间；粒度是 layer，不是整 step。

**[16] Dubot（VLA–MPC 共置）** — Guo et al., ISCA '27 预印本 (arXiv 2611.30177, 2026-11) **[部分]**
- 平台是 Jetson Orin 和 **Thor**。周期 MPC（500 Hz，deadline 为释放后 2 ms）和 VLA 推理放在同一块 GPU 上。
- 先离线把 VLA 切成 stage（一个算子，或大 linear 的一个分块），再用约束优化给每个 stage 选共置机制（**空间分区** / block 级共置 / intra-block 融合），并把 MPC job 按**释放时刻 r_j = j·t_P** 指派给 stage，见式 (17)(22)「MPC job 只能在释放之后、且 VLA action 可用之后开始」。
- 是**离线、释放感知、空间 + 时间**的 GPU 共置。但 RT 一侧是小 MPC，大模型一侧是 VLA 而不是 best-effort LLM。它的目标是缩短 VLA 延迟，没有门控和饿死分析。

**补充（机制层，不单列卡片）**
- Martín, Flich, Hernández, arXiv 2601.07600 (2026) **[部分]**：在 A100 和 Orin 上比较 MPS、MIG、Green Context 的隔离效果。结论是 GC 可以细粒度分 SM，但**没有内存隔离**。
- GPCPlace, arXiv 2611.24458 (2026) **[部分]**：green context 会把负载分散到各个 GPC，两个分区的请求在 GPC→L2 的 crossbar 端口上排队，所以"分区 ≠ 无干扰"。这说明本方案的空间分区单独用不够，门控有存在的理由。

### D. 经典实时理论：非抢占量子、释放感知插空

**[T1] Slack stealing** — Lehoczky & Ramos-Thuel, RTSS 1992；Thuel & Lehoczky, RTSS 1994 **[二手]**
- 利用已知的周期任务调度，在线计算可用 slack，用来服务 aperiodic / best-effort 工作。这是「用 RT 任务的已知时刻表给 best-effort 让时间」的最早形式。原文假设 best-effort 可抢占，因此没有量子问题。

**[T2] Precautious-RM** — Nasri & Kargahi, Real-Time Systems 2014；**非工作保持的非抢占调度** — Nasri & Fohler, RTNS 2015 / ECRTS 2016 **[二手]**
- 非抢占调度里**主动插入空闲**：如果现在启动一个非抢占 job 会挡住即将释放的高优先级 job，就不启动。这正是本方案 gate 的「release-aware hold」，只是对象是 RT 任务之间。非工作保持带来的利用率损失，正是本方案 floor 量化的来源。

**[T3] 有限抢占 / 延迟抢占理论**
- Baruah, ECRTS 2005，"The limited-preemption uniprocessor scheduling of sporadic task systems" **[二手]**：在 EDF 下计算每个任务允许的最大非抢占块长度 Q_i。
- Bertogna & Baruah, IEEE TII 2010 **[二手]**：limited-preemption EDF 的可调度性分析，以及 Q_i 的计算。
- Yao, Buttazzo, Bertogna, RTCSA 2010（固定抢占点）；RTS 2011 **[二手]**：固定优先级下的阻塞容忍度 β_i，以及最大非抢占区长度 Q_k = min_{i<k} β_i。
- Bril, Lukkien, Verhaegh, ECRTS 2007 / RTS 2009（TU/e CS-Report 06-34）**[全文]**：FPDS（fixed-priority with deferred preemption）。式 (17) 给出阻塞 B_i = 低优先级任务最长子作业。§4.3 证明旧分析过于乐观，修正方法是在 level-i active period 内检查所有作业（§5、§6）。
- Buttazzo, Bertogna, Yao, IEEE TII 2013，有限抢占综述 **[二手]**。

**[T4] TSN 时间感知整形器 IEEE 802.1Qbv** — Craciunas et al., RTNS 2016；Thiele & Ernst, ETFA 2016（帧抢占 802.1Qbu）**[二手]**
- 门控列表按周期开关队列。为了不让不可分割的 best-effort 帧侵入受保护窗口，在窗口前设 **guard band**，长度等于最大帧传输时间。guard band 造成的带宽损失，以及用帧抢占缩小不可分割单元来回收带宽，是 TSN 的标准分析内容。
- 从结构上看，这**和本方案的 gate 与量化代价同构**：受保护窗口 W、周期 T、不可分割单元 s、每周期浪费 (T−W) mod s。这是最强的跨领域 prior art。

---

## 2. 逐题回答

### Q1/Q2：谁按 RT 的释放时刻做时间划分？粒度多大？有没有量子分析？是否空间 + 时间？

- **反应式**（priority / 到达即抢占 / contention 信号）：TimeGraph、GPUSync、Kim'17、GPES、Capodieci'18、Wang'24/GCAPS、REEF、Orion、LithOS、XSched、Sereno。这一类是 GPU 文献的主流。
- **释放感知 / slack 感知**：
  - EdgePace：用 release + deadline + 历史响应时间算 slack，CPU 前台，粒度 sublayer。
  - Ripple：用 release + deadline 算字节 allowance，CPU 前台，粒度 layer grant，**加上 green context 的 SM narrowing**。
  - Dubot：离线按 MPC 释放时刻指派，GPU 上，粒度 stage，有空间分区。
  - 经典理论里的 slack stealing、Precautious-RM / CW-EDF，以及 TSN 802.1Qbv。
- **量子大小效应**：
  - 关注的是**阻塞/响应性**（量子必须小于 deadline 或 slack）：EdgePace §3.1、Orion DUR_THRESHOLD、LithOS atom_duration、GPES、有限抢占理论里的 Q_i/β_i。
  - 关注的是**吞吐量化**（每个周期只能放 floor((T−W)/s) 个，T−W<s 时饿死）：在 GPU/LLM 文献里**没有找到闭式分析**。Ripple 的理论上界恰好把离散性 fluid 化掉了。TSN 的 guard band 分析在结构上就是同一回事。
- **空间分区 + 释放感知时间门控**：Ripple（CPU-RT，带宽）和 Dubot（GPU-RT，离线）已经各自覆盖了一半以上。

### Q3：可以借用的可调度性结论

把执行器视为高优先级周期任务 τ_E（C_E = 47 ms，T = 250 ms，D = 200 ms），把 planner 的每个 decode step 视为低优先级的非抢占子作业，长度为 s（WCET 记 s_max）。

1. **不门控，纯时间共享 + 非抢占 step**（FPDS / 有限抢占）：B_E = s_max（Bril 式 17）。单个高优先级任务时 R_E = C_E + s_max。可调度条件是 s_max ≤ β_E = D_E − C_E（Yao/Buttazzo/Bertogna 的阻塞容忍度，Baruah'05 的 Q 计算）。代入数值：85 ≤ 153，**即使不门控，单靠非抢占也能满足 deadline**。所以门控的价值在于消除共跑干扰和起始抖动，不在于保 deadline。论文里要把这一点说清楚。
2. **释放感知门控**（Precautious 式插空）：如果门控用 s_max 判断「t + s_max ≤ 下一次 r」，执行器的阻塞为 0，R_E = C_E^{iso}。如果门控用预测值 ŝ，阻塞上界是 max(0, s_actual − ŝ)，即预测误差的上界。
3. **空间分区 + 共跑**（8 SM 给 decode，12 SM 给执行器）：没有阻塞项，但 C_E 要换成干扰下的 C_E^{co}（内存带宽和 GPC crossbar 争用，见 GPCPlace、2601.07600）。门控的作用就是在 [r, r+W) 内把 C_E^{co} 拉回 C_E^{iso}，保证条件是 W ≥ R_E^{iso}。
4. **planner 的供给**：每周期 floor((T−W)/s_max)·s_max，长期吞吐率 = floor((T−W)/s)·s/T。这相当于一个周期性、非工作保持的 server（类比 TDMA 时隙里塞非抢占作业，或 TSN guard band）。饿死条件是 T−W < s_max。上面这些结论都可以直接从 FPDS/有限抢占和 TSN 的分析里推出来，**不需要新理论**。

### Q4：判定（严格）

| 本方案的组成 | 判定 | 依据 |
|---|---|---|
| green context 把 LLM decode 限制在 SM 分区里 | **已有** | libsmctrl (RTAS'23)、Ripple 的 green-context SM narrowing（专门针对 LLM decode）、Dubot 在 Thor 上的空间分区、LithOS 的 TPC 分区 |
| 按 RT 释放时刻 hold best-effort 工作（release-aware gate） | **已有（概念）** | slack stealing (RTSS'92)、Precautious-RM (RTS'14)、Nasri-Fohler (ECRTS'16)、TSN 802.1Qbv；LLM 场景下有 EdgePace（Thor 上的 HOLD 档）和 Ripple（release/deadline → allowance） |
| 空间分区 + 释放感知时间准入的组合 | **基本已有** | Ripple 原文写的就是 "combines per-grant SM control through green contexts with temporal admission"（RT 在 CPU）；Dubot 是 GPU 上的离线版本 |
| 不可分割单元必须放进窗口的 fit-check | **已有** | TimeGraph AE、Orion DUR_THRESHOLD、Ripple「ends by the next due time」、TSN guard band |
| 可调度性 / 阻塞界 | **已有** | FPDS（Bril'09）、有限抢占（Baruah'05、Bertogna-Baruah'10、Yao'10、Buttazzo'13 综述）可以直接套用 |
| **RT 执行器本身是 GPU 上的周期 DNN，和 LLM decode 共享同一块小 GPU（20 SM）**，并且是**在线、step 粒度（CUDA-graph replay 不可分割）**的门控 | **较新（场景）** | EdgePace、Ripple 的 RT 方都在 CPU 上；Dubot 是离线 MILP，而且大模型一侧不是 best-effort LLM；Wang/GCAPS/XSched 是反应式 |
| **吞吐量化代价 floor((T−W)/s) 和饿死条件 T−W < s，在 LLM decode 场景下的闭式刻画与实测** | **在 GPU/LLM 文献里新，但有强类比** | 没找到 GPU/LLM 论文做过这个闭式分析（Ripple 把离散性 fluid 化了；EdgePace 只讲阻塞）。但它和 TSN guard band 损失、非工作保持非抢占调度的利用率损失在结构上相同，**不能单独当理论贡献**，只能作为「把已知结构用到 LLM step 上，并据此推导 step 切分 / graph 分段设计」的分析性贡献 |

**总结**：机制层面（空间分区、释放感知 hold、fit-check、阻塞界）全部有 prior art，其中 Ripple 和 EdgePace 是必须正面对比的最近邻工作，EdgePace 还跑在 Thor 上。能站住的差异有三点：
1. GPU 上的 RT 执行器和 LLM 共享同一块 GPU 的计算与内存，不是 CPU 前台加带宽干扰；
2. 以 CUDA-graph step 为不可分割单元，由此推出量子与空闲窗口的量化代价，以及何时必须拆 step（与 EdgePace/Ripple 的 sublayer/layer 切分形成对照：本方案的不可分割性来自 graph replay，代价可以闭式计算）；
3. 用 Thor 上的实测说明，在小 GPU 上「分区 + 门控」相对「仅分区」或「反应式 TSG 抢占（GCAPS/XSched Lv3）」的取舍。

需要补的对照实验有两组：GCAPS/XSched 式的 TSG timeslice 抢占（反应式基线）；EdgePace/Ripple 式的更细粒度量子（把 s 切小后，floor 损失应当消失）。

---

## 3. 覆盖表

| 论文 | 释放/slack 感知 | 粒度 | 空间+时间 | 量子大小分析 | LLM | 统一内存边缘 |
|---|---|---|---|---|---|---|
| TimeGraph (ATC'11) | 否（budget） | command group | 否 | fit-check（AE），无量化 | 否 | 否 |
| GPUSync (RTSS'13) | 否（锁） | GPU 访问段 | 否 | 阻塞界 | 否 | 否 |
| Kim et al. (RTCSA'17) | 否（priority） | GPU 请求 | 否 | 阻塞界 | 否 | 否 |
| GPES (RTAS'15) | 否 | sub-kernel | 否 | 切片 ↔ 抢占延迟 | 否 | 否 |
| Capodieci (RTSS'18) | 否（EDF+CBS） | timeslice | 否 | 否 | 否 | 是（Tegra） |
| Amert'17 / Bakita'23/'24 | 否（机制） | kernel / TSG | 只有空间（libsmctrl） | 否 | 否 | 是（Jetson） |
| RTGPU (TPDS'23) | 否 | 虚拟 SM | 空间+RT 分析 | 否 | 否 | 否 |
| Wang'24 / GCAPS (ECRTS'24) | 否（到达即抢占） | TSG timeslice | 否 | 阻塞 ε | 否 | 是（Tegra） |
| REEF (OSDI'22) | 否 | kernel（kill/restore） | padding | 否 | 否 | 否 |
| Orion (EuroSys'24) | 否 | kernel | SM 阈值 + 时长阈值 | 只看阻塞（DUR_THRESHOLD） | 否 | 否 |
| LithOS (SOSP'25) | 否 | atom（sub-kernel） | 是（TPC） | 只看阻塞（atom_duration） | 部分 | 否 |
| XSched (OSDI'25) | 否 | command / 硬件 | 否 | 否 | 部分 | 部分（Tegra Lv3） |
| Sereno (OSDI'26) | 否（contention） | draft 子图 | 否 | 否 | 是 | 是（手机） |
| EdgePace (arXiv'26) | **是**（CPU 前台 slack） | sublayer | 否 | 只看阻塞（§3.1） | 是 | **是（含 Thor）** |
| Ripple (arXiv'26) | **是**（CPU 释放/deadline） | layer grant | **是**（green context） | fit-check；上界 fluid 化 | 是 | 是（GB10） |
| Dubot (ISCA'27 预印本) | **是**（离线，MPC 释放） | stage | **是** | 否 | 否（VLA） | **是（Thor）** |
| Slack stealing (RTSS'92) | **是** | 可抢占 | 否 | 否 | 否 | 否 |
| Precautious-RM / Nasri-Fohler | **是**（插空） | 整 job（非抢占） | 否 | 隐含（利用率损失） | 否 | 否 |
| FPDS / 有限抢占理论 | 否（但给阻塞界） | 非抢占子作业 | 否 | **是**（Q_i, β_i 对阻塞） | 否 | 否 |
| TSN 802.1Qbv/Qbu | **是**（门控表） | 帧 | 否 | **是**（guard band 带宽损失） | 否 | 否 |
| **本方案** | 是（GPU RT 释放） | **整 decode step（graph）** | 是 | 是（吞吐量化 + 饿死） | 是 | 是（Thor） |
