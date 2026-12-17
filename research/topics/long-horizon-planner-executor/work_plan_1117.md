# 规划器 + 执行器共置：11/17–11/18 工作安排

场景：Jetson AGX Thor 上同时运行 27B 规划器和 ImageWAM 执行器。这两天只做系统调研，不跑新实验。优化目标、核心观察和 novelty 从调研结果和已有数据中归纳，不预先设定。

## 原则

1. **不预设目标。** 先调研，再从文献和已有数据中归纳问题、目标和指标。不先写结论再找支撑。
2. **调研要系统。** 先定范围、检索来源和记录字段，再读。每篇按同一张卡片记录。检索过哪些会议、用了哪些关键词都要列出来，覆盖面可以检查。
3. **一次收缩一个问题。** 每一步都有明确方向和产出。实验只在问题收缩之后做，并且每个实验要写清它回答哪个问题。
4. **边做边调整。** 每天结束时对照产出，调整范围和下一步，调整写回本文件。
5. **事实与假设分开。** 结论注明来源（论文中的位置或测量轮次），推测标为假设。

## 调研

### 要回答的问题

- 相关系统论文怎样表述问题、优化目标和指标？
- 它们的核心观察是什么，怎么测出来的？
- 用了什么机制，和哪些基线比，怎么评估？
- 它们的前提（硬件、负载、截止期、内存结构）和 Thor 上的规划器 + 执行器差在哪里？

### 范围

| 类 | 关注点 | 起点论文 |
|---|---|---|
| A. GPU 共享与抢占 | 有截止期的任务与尽力而为的任务共用一块 GPU | REEF、Orion、Clockwork、Paella |
| B. LLM 服务的阶段调度 | prefill / decode 的干扰与调度 | DistServe、Sarathi-Serve |
| C. 边缘 SoC 上的多模型实时推理 | 统一内存、带宽争用、嵌入式 GPU 上的实时调度 | 由检索补充 |
| D. 机器人双系统 | 慢规划器 + 快执行器的部署、同步与异步 | DualVLN、TensorRT-Edge-LLM PR #193、NavGPT-3、OxyGen |

### 检索方法

1. **起点论文的引用。** 从起点论文出发，向前查它引用的论文，向后查引用它的论文。
2. **会议扫描（2022–2026）。**
   - 系统：OSDI、SOSP、EuroSys、ATC、NSDI、ASPLOS、MLSys。
   - 实时与嵌入式：RTSS、RTAS、EMSOFT。
   - 移动与边缘：MobiSys、MobiCom、SenSys。
   - 机器人：CoRL、ICRA、RSS、IROS。
   - 预印本：arXiv。
3. **关键词。** GPU preemption、spatial / temporal sharing、co-location interference、deadline-aware inference、prefill decode disaggregation、chunked prefill、unified memory bandwidth contention、Jetson、multi-DNN real-time、dual-system VLA、asynchronous planning。
4. **筛选。**
   - 纳入：涉及两个以上负载共用加速器，或慢规划器加快执行器。
   - 排除：只讨论单模型的加速。
   - 每类先列 15–30 篇候选，再选 4–6 篇精读。

### 每篇卡片

| 字段 | 内容 |
|---|---|
| 场景 | 硬件、负载、截止期 |
| 目标与指标 | 优化什么，用什么数字衡量 |
| 核心观察 | 驱动设计的现象，以及怎么测出来的 |
| challenge | 为什么现有方法不够 |
| 机制 | 怎么解决 |
| 基线与评估 | 和谁比，用什么负载 |
| 与本场景的关系 | 哪些前提成立、哪些不成立，对应我们的哪条测量 |

### 产出

- 卡片写入 [papers.md](papers.md)。
- 综合写成 [survey.md](survey.md) 的第二轮章节，内容包括：
  - 问题的常见表述；
  - 常用指标；
  - 机制的谱系；
  - 我们的场景落在哪里，空白在哪里。
- 检索记录：会议、关键词、候选清单、取舍理由。

## 日程

| 日期 | Chenwei | Jingwu | 共同 |
|---|---|---|---|
| 11/17 | A、C 类检索，列出候选清单；精读起点论文 | B、D 类检索，列出候选清单；精读起点论文 | 晚上对一次清单：调整范围，补漏 |
| 11/18 | 精读并写卡片 | 精读并写卡片 | 一起写综合；决定下一步收缩到哪个问题，结果写回本文件 |

## 分工

| | Chenwei | Jingwu |
|---|---|---|
| 调研类别 | A（GPU 共享与抢占）、C（边缘 SoC 实时推理） | B（LLM 服务阶段调度）、D（机器人双系统） |
| 理由 | 对应他负责的 Thor 系统测量与共置调度 | 对应规划器本身、它的输出质量和异步协议 |
| 交叉阅读 | Paella（A 类）两人都读，用来对照卡片的写法是否一致 | 同左 |

检索方法和卡片格式两人统一；综合由两人一起写。

## 背景：已有测量

下表列出读论文时判断"前提是否成立"需要的事实，不代表结论。

| 事实 | 来源 |
|---|---|
| 执行器单独运行 37.5 ms，周期 200 ms（严格）/ 533 ms（框架） | B25 |
| 不分 SM 时，执行器主要受规划器 prefill 干扰；按 SM 划分后，剩余干扰来自 decode 占用的带宽 | B25、B26 |
| MPS 客户端优先级（不限 SM）下执行器 0 错过（p99 69.9 ms），规划器 monitor p95 2.52 / 5.02 s（224 / 720） | B27、B28 T5 |
| prefill 只有在 2048 token 边界切分时输出不变，此时一块约 1.17 s；切成 1024 或 512 会改变输出，每块仍需 250–590 ms | B27 T2 |
| CPU 与 GPU 共用同一份内存带宽；在 CPU 上跑模型要慢 113–358 倍 | B28 T1、T3 |
| 同进程共置的秒级停顿只在 `CUDA_DEVICE_MAX_CONNECTIONS` 未设置时出现；ISSUE-098 的同进程单元没有设置这个变量 | B28 T4、ISSUE-098 |

## 附录：术语与编号

### 场景与协议

| 术语 | 含义 |
|---|---|
| 规划器 | Qwen3.8-27B VLM（NVFP4），看图后给出子目标或场景判断 |
| 执行器 | ImageWAM 动作模型，周期性地输出动作块 |
| W-VOLO / W-RC | 评测框架：VoLoAgent / RoboCerebra |
| monitor | 规划器定期检查场景的调用 |
| Δ | monitor 的检查间隔，5.33 s |
| 同步 / 异步 | 同步：机器人停下等待规划器，两个模型不会同时运行。异步：规划器思考时执行器继续动作；共置冲突只出现在异步中 |
| 思考模式 | `enable_thinking`，当前关闭 |
| wrist-224 / 720 | 腕部相机分辨率；monitor 输入约 4.1k / 5.7k token |

### 指标

| 术语 | 含义 |
|---|---|
| L_reply | 从 monitor 调用开始到回复结束 |
| L_decision | 从 monitor 调用开始到决策字段 `action` 可用 |
| P200 / P533 | 执行器截止期：200 ms / 533 ms |
| 错过率 | 执行器调用超过截止期的比例 |
| 决策一致 | 两种条件下同一调用的 `action` 相同的次数 |

### 共置配置

| 术语 | 含义 |
|---|---|
| M1 | 不分 SM，两个模型共享整块 GPU |
| M2-MPS20 | 执行器 16-SM green context + 规划器 MPS 20 %；实际约 4 个 SM 共享 |
| M2-D | MPS 60 / 40，两边不重叠：规划器 8 SM，执行器 12 SM |
| MPS | CUDA 多进程服务，按百分比限制 SM；Thor 上最少 8 SM |
| MPS 客户端优先级 | `CUDA_MPS_CLIENT_PRIORITY`，只有 0 / 1 两档 |
| green context | 进程内的 SM 分区，Thor 上粒度为 8 SM |
| 同进程 / 两进程 | 两个模型在同一 Python 进程内（各用一条 stream）/ 各自一个进程（通过 MPS） |

### 规划器内部

| 术语 | 含义 |
|---|---|
| prefill / decode | 读入整个上下文，计算密集 / 逐 token 生成，带宽密集 |
| prefill 分块 | 每 2048 token 做一次 forward（`FLASHRT_QWEN36_TQ_PREFILL_CHUNK`） |
| 固定前缀复用 | 2048 token 系统提示的 KV 缓存在多次调用之间复用 |
| native / wy / wy_lt | Gated DeltaNet 的三种 prefill 实现：逐 token / WY 分块 / WY 分块加下三角求解优化；wy_lt 让 prefill 快约 40 % |
| 动作块 | 执行器一次输出 16 步动作，每 200 ms 消耗 4 步 |

### 实验与记录

| 编号 | 含义 |
|---|---|
| B25–B28 | Chenwei 的 Thor 实验轮次。B25 共置基线；B26 分区、分解、wy_lt；B27 MPS 优先级、阶段感知调度、prefill 切分；B28 CPU 带宽与停顿 |
| H15 / H16 | Jingwu 的 Thor 实验轮次：共置单元、决策一致 |
| C-#k | Chenwei 的第 k 条发现（`Findings_All_v6.html`，#1–#32） |
| ISSUE-098 | 同进程 green 分区下的秒级停顿 |
| ISSUE-114 | 输出随 SM 数或进程变化 |
| ISSUE-115 | Thor 与 RTX 5090 上的规划器权重有 63 个张量不同 |
