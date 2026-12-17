# 统一内存 SoC 上“数据放在哪、怎么放”对性能的影响：调研与可复现基线选择

调研日期：2026-12-17。只读：curl + pdftotext 读全文，gh api 读仓库目录与 README，未执行任何下载内容。
对照场景：Jetson AGX Thor（统一 LPDDR5X，实测读约 248 GB/s，20 SM，GPU L2 32 MB，L4T R38.2，CUDA 13.0，驱动 580），MPS 下两个 GPU 进程共置：27B 混合 planner（GDN + full attention，NVFP4 权重约 14 GB/forward 流过）与 π0.5 执行器（47 ms/tick，周期 250 ms）。已测：planner 访存型 kernel 共置时慢 25–62 %，计算型 GEMM 慢 9 %；planner prefill 期间执行器慢 1.5×；green context 把 planner decode 限到 8 SM 后仍残留 1.2–1.3×。
标记：[文献] 有原文出处；[文档] NVIDIA 官方文档；[推断] 本文推理，未经测量。

---

## Q1 哪些“存储位置 / 存储方式”特性影响性能

### (a) GPU L2 竞争与污染；L2 分区 / page coloring

- **L2 污染只伤“本来就靠 L2 命中”的 kernel，流式 kernel 主要伤在带宽。** H100 上两个 copy kernel 各占一个 green context（64/68 SM，互不重叠）：每个实例数据 ≤ 8 MB 时无减速；16 MB 时合计工作集 64 MB 超过 50 MB L2，减速峰值 2.15×；> 26 MB 后单独运行也已失去 L2 局部性，减速回落到约 1.12×。[文献] Elvinger et al., "Understanding GPU Resource Interference One Level Deeper", SoCC'25, arXiv 2501.16909v3, §4.3, Fig. 3。
- **SM 不重叠也有带宽干扰，量级与我们的残留一致。** 同文 Table 1：Llama-3.1-8B decode（64 SM green context）与 copy kernel（68 SM）共置，copy kernel 线程块从 0 增到 136，P90 TBT 16.9 → 22 ms，最多约 1.3×；作者指出 LLM decode kernel 基本不受益于 L2 局部性，大部分数据来自主存，因此对 L2/内存带宽干扰敏感。[文献] SoCC'25 §4.3, Table 1。
  - [推断] 我们 green context 后 1.2–1.3× 的残留，与该表的 1.3× 同量级，机制解释一致：SM 已隔离，剩下的是 L2 带宽、DRAM 带宽（以及下一条的 crossbar 端口）。
- **NCU 口径陷阱**：`lts__t_sector_hit_rate.pct` 把每次 store 计为命中，纯 copy kernel 的命中率会稳定在约 50 %。[文献] SoCC'25 §4.3 及其引用的 NVIDIA 论坛帖 [21]。
- **GPC→L2 crossbar 端口竞争**：同一 GPC 内的 SM 共用一个通往 L2 的 crossbar 端口；Green Context 默认把负载散到多个 GPC，前台请求会在共用端口排在后台请求后面；打包到独立 GPC 又会限制端口数从而限带宽。GPCPlace 在两者间按画像选择，相对 Green Context 平均 1.15×、最大 2.38×。实验平台为 14 款独立显卡，全文无 Jetson/Thor。[文献] Wang et al., GPCPlace, arXiv 2611.24458, §II-B/§II-C。无公开代码（全文唯一 github 链接是 NVIDIA/open-gpu-doc）。
- **GPU page coloring（软件分 L2/DRAM 通道）**：
  - FGPU（Jain et al., RTAS 2019, DOI 10.1109/RTAS.2019.00011）：逆向 GPU 物理地址→通道映射，4 KiB 粒度着色，在 GTX 1080 等独显上同时分区 L2 与 DRAM。[文献，经 SGDRC §3.2 转述；FGPU 全文本次未取到]
  - SGDRC（PPoPP'25, arXiv 2407.13996）：指出 FGPU 只支持 4 KiB 着色、对新架构不适用、逆向对噪声敏感（Pascal/Ampere 约 1 %/5 % 冲突样本是假阳性）；静态分通道会缩小每个任务可用 L2、增加 L2 miss（FGPU 自己的实验已显示）。SGDRC 用 DNN 学习通道哈希，并在 **nvidia-uvm 内核模块**里改显存分配做着色（约 2K LOC）。[文献] SGDRC §3.2、§5、Fig. 10。
  - [推断] 两者都针对独显 VRAM 通道。Thor 的 GPU 内存来自 SoC LPDDR5X，由 Linux + NVIDIA RM 分配，SGDRC 修改的 nvidia-uvm 显存分配路径不覆盖 Thor 的 cudaMalloc；LPDDR5X 通道/bank 哈希未公开。本周内在 Thor 上做 GPU page coloring 不现实。
  - 检索未找到任何在 Jetson iGPU L2 上实现 page coloring 并给出实测的工作。
- **L2 持久化（“锁”）在 Orin 上的实测**：Jetson AGX Orin 64 GB，CUDA access policy window 锁 3 MB L2：同 GPU 其他 SM 干扰下 WCET 降 9.38–55.69 %（8 个关键 SM 场景）；单应用 inter-SM 干扰下 10.24–28.35 %；ARM 核造成的 LPDDR5 干扰下最多 16.6–19.17 %。部分收益其实来自减少 inter-SM 干扰而非避开 DRAM 干扰（data resetting 基准）。[文献] Mascareñas González et al., "Exploring iGPU Memory Interference Response to L2 Cache Locking", WCET 2023, OASIcs vol. 114, §4.1–4.3、§5。代码：github.com/ISAE-PRISE/gcalasy（GPL-3.0）。
  - MPS 限制：MPS 下持久化 L2 比例只能在启动时设定（CUDA Programming Guide §4.15，见本仓库 `notes/linear_attention_recompute_storage_survey.md` §4）。[文档]

### (b) DRAM bank / channel 干扰与 bank-aware 分配

- Tegra 上 CPU 与 iGPU 共享 DRAM 的干扰早有系统测量：TX2 上内存密集 CPU 任务使 GPU kernel 最多约 3× 变慢（BWLOCK++：在关键 GPU kernel 期间对 CPU 做带宽限流）。[文献] Ali & Yun, "Protecting real-time GPU kernels on integrated CPU-GPU SoC platforms", ECRTS 2018, arXiv 1712.08738, Abstract/§1。
- TX2/Xavier 上 CPU 内存访问延迟在其他引擎干扰下增加 1.87×–3.8×（Fig. 7），随机读放大更严重。[文献] Capodieci et al., "Contending memory in heterogeneous SoCs: Evolution in NVIDIA Tegra embedded platforms", RTCSA 2020, §VI。
- Thor 社区报告：VIC 与 GPU 共用 EMC 带宽，版主答复“Jetson 是共享内存系统，结果符合预期”。[论坛，非同行评审] forums.developer.nvidia.com/t/383865。
- bank-aware 分配（CPU 侧 PALLOC 一类）需要知道物理地址→bank 映射；Thor 未公开。[推断] 对 GPU 进程不可操作；本场景主竞争是总带宽，不是 bank 冲突（我们已测的减速与 EdgePace/Ripple 的带宽结论一致）。证据弱，本周不作为方向。
- Orin 的系统级缓存（SLC，Technical Brief 称 4 MB）GPU 是否可用、能否控制：NVIDIA 版主答“不能透露更多缓存细节”。Thor 是否有 SLC 未找到公开说明。[论坛] forums.developer.nvidia.com/t/314129。

### (c) Jetson 上的分配类型：device / pinned / registered / pageable / managed（直接影响 GPU 是否经过 L2 缓存）

[文档] CUDA for Tegra App Note v13.0，Table 1 与 §3.1、§3.2、§4.1：

| 分配方式 | CPU | iGPU（Thor） |
|---|---|---|
| device memory（cudaMalloc） | 不可直接访问 | **L2 缓存** |
| pinned（cudaMallocHost / cuMemHostAlloc） | 缓存（CC ≥ 7.2，I/O coherent） | **不经 L2 缓存（Uncached）** |
| registered（malloc + cudaHostRegister） | 缓存 | 支持 sysmem full coherency 时 **L2 缓存**（Thor 起支持；`cudaHostRegisterIoMemory` 时不缓存） |
| pageable（malloc/mmap，`pageableMemoryAccess=1`） | 缓存 | Thor 起可直接访问且 **L2 缓存**（经 full coherency） |
| managed（cudaMallocManaged，`concurrentManagedAccess=1`） | 缓存 | 由 UVM 驱动决定；**当前只选 GPU uncached + IO coherent，映射后行为等同 pinned**；页在首次 fault 时才映射，可用 `cudaMemPrefetchAsync` 预先填充 |

- full coherency“可能有硬件限制与一致性开销”，官方建议分别 benchmark 有无 full coherency。[文档] §3.2。
- 13.0 文档：full coherent 的 registered/pageable 内存“可能优于 pinned 与 unified memory”。[文档] §4.1。
- CUDA 13.0 Thor 发布博客：Thor 上 `pageableMemoryAccessUsesHostPageTables=1`（GPU 经主机页表访问 pageable 内存，类似 Grace Hopper ATS）。[文档] NVIDIA 博客 "What's New in CUDA Toolkit 13.0 for Jetson Thor"。
- 带宽数字：文档没有给出各类型的 GPU 读带宽；本次未找到 Thor 上分配类型带宽的公开测量。[缺口，需自测]

### (d) 页大小 / GPU TLB 覆盖

- Grace Hopper（同样 GPU 经主机页表访问系统内存）：64 KB 系统页比 4 KB 页分配/释放快 4.6–38×（平均 15.9×）；但部分 Rodinia 计算阶段 4 KB 反而快 1.1–2.1×，作者归因于迁移粒度。研究对象是迁移与首触，不是稳态流式读。[文献] Schieffer et al., "Harnessing Integrated CPU-GPU System Memory for HPC: a first look into Grace Hopper", ICPP 2024, arXiv 2407.07850, §5.2, Fig. 6–7。
- [推断] Thor 是单一物理内存，无 CPU↔GPU 页迁移，GH200 的结论只部分适用。cudaMalloc 权重走 GPU 自己的页表（大页），TLB 覆盖不太可能是 14 GB 权重流的瓶颈；如果快照放在 malloc/pageable 内存经主机页表访问，页大小取决于 L4T 内核配置（未核实），GPU TLB miss 可能成为问题。未找到 Thor 上的证据，列为待测，不作结论。

### (e) “把 KV/状态卸载到 CPU 内存”在统一内存上的含义

- 数据中心工作的出发点都是 PCIe：CachedAttention（ATC'24, arXiv 2403.19708）把多轮对话 KV 存到主机内存/磁盘，层间预加载与 PCIe Gen4 x16 传输重叠（§3–4）；Pensieve（EuroSys'25, arXiv 2312.05516）把 KV 分层缓存在 GPU/CPU，按块合并小传输以用好 PCIe（§4–5）；HCache（EuroSys'25, arXiv 2410.05004）从 hidden state 重算 KV，用计算换 I/O，因为 PCIe/SSD 带宽低于重算速度（§3、§6.3）。[文献]
- [推断] 在 Thor 上：
  1. “卸载到主机”不释放容量：CPU 与 GPU 是同一个 128 GB 池，卸载只改变缓存属性/一致性属性，不改变占用。
  2. 恢复没有 PCIe 传输时间，但若照搬“pinned 主机缓冲 + cudaMemcpy 回设备”的代码路径，会变成 DRAM→DRAM 拷贝：读 + 写各一遍，占用的正是执行器在用的共享带宽。
  3. 若直接让 kernel 读 pinned/managed 缓冲（零拷贝），按 (c) 该访问不经 GPU L2 缓存；快照被多次读取（例如每层多 kernel 复用）时会反复打到 DRAM。
  4. HCache 的“计算换 I/O”在 Thor 上变成“计算换共享 DRAM 带宽”，而两者都与执行器共享，权衡点要重新测。

### (f) 共置下延迟敏感 GPU 任务 L2 命中率下降的报告

- SoCC'25 §4.3 Fig. 3：直接报告了 L2 命中率与共置减速的关系（独显 H100，copy kernel）。
- WCET 2023：在 Orin 上以执行时间间接体现 L2 被其他 SM 冲刷，用锁 L2 缓解。
- 未找到在 Jetson/Thor 上、对真实 DNN 执行器报告“共置前后 L2 命中率”的工作。[缺口]

---

## Q2 哪些问题只在本场景出现（独显 / 单模型不会遇到）

| # | 问题 | 为什么独显或单模型没有 | 证据等级 |
|---|---|---|---|
| 1 | 快照的分配类型决定 GPU 是否经 L2 缓存：pinned / managed 在 Thor 上对 GPU 不缓存，device / registered / pageable 缓存 | 独显上主机内存只经 PCIe 访问，不存在“同一 DRAM、不同缓存属性”的选择 | [文档] Tegra App Note Table 1 |
| 2 | 卸载不腾容量，恢复不走 PCIe，代价变成与执行器共享的 DRAM 带宽 | 独显上 HBM 与主机 DRAM 是两套带宽，卸载/恢复只占 PCIe | [文献 + 推断] (e) |
| 3 | GPU 两进程 + CPU + 其他引擎（相机/VIC/ISP）共用一条 LPDDR5X 带宽 | 独显上 CPU 和相机走主机 DRAM，不抢 HBM | [文献] BWLOCK++、RTCSA 2020、Thor 论坛 |
| 4 | SM 隔离后的残留（L2 带宽、DRAM、crossbar 端口）在周期性实时任务上表现为 deadline 风险 | 单模型无共置；数据中心共置一般看吞吐/P90 而非周期 deadline | [文献] SoCC'25 Table 1、GPCPlace；[推断] 与我们 1.2–1.3× 的对应 |
| 5 | MPS 下 L2 持久化比例只能在服务启动时为所有客户端设定，无法按进程/按阶段给执行器保留 L2 | 单进程可在 stream / graph 节点上随时设定 | [文档] CUDA Guide §4.15 |
| 6 | 执行器 250 ms 周期中约 81 % 空闲（47 ms 忙），快照保存/恢复的流量可以放进空闲窗口 | 无周期性前台就无“相位” | [推断] 由已测时序推出 |
| 7 | 混合模型：GDN 状态每层定长（48 层合计约 75 MB bf16，大于 32 MB L2），KV 随长度增长；两者分配类型与读取次数不同，应分别决定放哪 | 纯 Transformer 只有 KV | [推断] 尺寸见 `notes/linear_attention_recompute_storage_survey.md` |

不属于本场景特有、或证据不足的：DRAM bank 冲突（映射未公开，无工具）、GPU page coloring（只有独显实现）、TLB（只有 GH200 迁移场景证据）。

---

## Q3 本周可在 Thor 上复现的基线

### 选定：eth-easl/gpu-util-interference（SoCC'25 配套微基准）

- 链接：https://github.com/eth-easl/gpu-util-interference ；论文 arXiv 2501.16909（SoCC'25）。
- 许可：MIT。最近推送 2025-02-11。
- 依赖：CMake ≥ 3.22、C++17、CUDA（作者验证 12.5/12.6）；纯 CUDA C++，无 Python 依赖（`mm_pytorch/` 子目录除外）。`CMakeLists.txt` 用旧式 `find_package(CUDA REQUIRED)`，由 `cmake_minimum_required(3.22)` 保持旧策略，预计可用。
- Thor 适配：`CMAKE_CUDA_ARCHITECTURES 110`；参数按 Thor 改：`num_tb` = 10（20 SM 的一半），L2 实验字节数从 4 MB 扫到 64 MB（L2 32 MB），mem_bw 用 MPS 每进程 50 % SM。
- 要跑的：
  1. `inter_sm/l2_cache`：`l2_cache <mode> <num_tb> <threads> <itrs> <bytes>`，mode 1 单独、mode 3 共置（同进程两 stream），扫 bytes。
  2. `inter_sm/memory_bandwidth`：先 `mem_bw 1 ...` 测可达带宽，再按脚本在两个 MPS 进程、各 50 % SM 下逐步增加干扰线程块，比较单独与共置延迟。
- 指标定义（论文 §2/§4 与 README）：
  - 减速 = 共置延迟 / 单独延迟；
  - L2 命中率 `lts__t_sector_hit_rate.pct`（store 计为命中，纯 copy 约 50 % 封顶）；
  - L2 吞吐 `lts__throughput.avg.pct_of_peak_sustained_elapsed`；
  - 内存带宽利用率（Thor 上 `dram__*` 为 n/a，需改用 `lts__t_sectors_aperture_sysmem*` 推算，见 PROJECT.md）。
- 预计工作量：编译与参数适配约半天；两组扫参约半天。
- 读数含义：
  - L2 实验若在合计工作集约 32 MB 处出现减速峰、之后回落（与 H100 Fig. 3 同形），说明 Thor L2 污染行为与独显一致，执行器只有“单独运行时 L2 命中率高”的 kernel 才会被 planner 污染；若小工作集也减速，说明有 L2 以外的共享瓶颈（crossbar/端口），需看 GPCPlace 方向。
  - mem_bw 曲线给出 Thor 上“干扰强度 → 减速”的基准，用来对照我们已测的 25–62 % 与 1.2–1.3× 残留，判断残留是否已到带宽干扰的物理下限。
- 对我们的直接延伸（方法相同，换负载）[推断]：用该仓库的 copy kernel 作 MPS 干扰进程，跑 π0.5 执行器，用 ncu 采执行器每个 kernel 单独与共置的 L2 命中率与 sysmem 扇区数。ncu 需 `--cache-control none`（默认会在每次 replay 前清 L2，看不到污染）与 `--clock-control none`。再加一个按 Tegra App Note Table 1 写的分配类型微基准（cudaMalloc / cudaMallocHost / malloc+cudaHostRegister / pageable malloc / cudaMallocManaged，单独与共置下的 GPU 读带宽与 L2 命中率），直接回答 Q2 第 1 条。

### 备选

1. **GCALASY（WCET 2023，Orin L2 锁）**：https://github.com/ISAE-PRISE/gcalasy ，GPL-3.0，2023 年后未更新，Makefile 面向 Orin（sm_87），已在 Jetson 上跑过。未选原因：它回答的是“锁 L2 能否缓解”，属于缓解手段而非现状测量；且我们的执行器与 planner 是 MPS 下两个进程，持久化 L2 比例只能在 MPS 启动时统一设定，与其单进程实验设定不同。适合作为第二步。
2. **SGDRC（PPoPP'25）/ FGPU（RTAS'19）page coloring**：能直接做 L2/通道分区，但实现依赖独显 VRAM 通道逆向与修改 nvidia-uvm 显存分配，Thor 不适用；GPCPlace 无公开代码。BWLOCK++ 需要内核补丁、面向 TX2 的 CPU 限流，不针对 GPU–GPU 共置。

---

## 参考

- Elvinger, Strati, Enright Jerger, Klimovic. Understanding GPU Resource Interference One Level Deeper. SoCC'25. arXiv 2501.16909. 代码 github.com/eth-easl/gpu-util-interference（MIT）。
- Wang et al. GPCPlace: A Runtime System for Mitigating Crossbar Port Contention on SM-Partitioned GPUs. arXiv 2611.24458。
- SGDRC: Software-Defined Dynamic Resource Control for Concurrent DNN Inference on NVIDIA GPUs. PPoPP'25. arXiv 2407.13996。
- Jain, Baek, Wang, Rajkumar. Fractional GPUs: Software-Based Compute and Memory Bandwidth Reservation for GPUs. RTAS 2019. DOI 10.1109/RTAS.2019.00011。
- Martín, Flich, Hernández. Performance Isolation for Inference Processes in Edge GPU Systems. arXiv 2601.07600（Orin：Green Context 无内存隔离）。
- Mascareñas González et al. Exploring iGPU Memory Interference Response to L2 Cache Locking. WCET 2023. 代码 github.com/ISAE-PRISE/gcalasy（GPL-3.0）。
- Ali, Yun. Protecting real-time GPU kernels on integrated CPU-GPU SoC platforms (BWLOCK++). ECRTS 2018. arXiv 1712.08738。
- Capodieci et al. Contending memory in heterogeneous SoCs: Evolution in NVIDIA Tegra embedded platforms. RTCSA 2020。
- NVIDIA. CUDA for Tegra Application Note v13.0（Table 1，§3.1 I/O Coherency，§3.2 Sysmem Full Coherency，§4.1）。https://docs.nvidia.com/cuda/archive/13.0.0/cuda-for-tegra-appnote/index.html
- NVIDIA 博客. What's New in CUDA Toolkit 13.0 for Jetson Thor。
- Schieffer et al. Harnessing Integrated CPU-GPU System Memory for HPC: a first look into Grace Hopper. ICPP 2024. arXiv 2407.07850。
- Gao et al. CachedAttention. USENIX ATC'24. arXiv 2403.19708；Yu, Lin, Li. Pensieve. EuroSys'25. arXiv 2312.05516；Gao, Chen, Shu. HCache. EuroSys'25. arXiv 2410.05004。
