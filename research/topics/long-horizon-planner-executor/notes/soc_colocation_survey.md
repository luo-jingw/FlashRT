# 统一内存 SoC 上 planner（LLM/VLM）与 VLA/WAM/实时策略同片部署：文献调研

调研日期：2026-12-16。全文来源：arXiv PDF（pdftotext 后检索）、USENIX/NeurIPS 页面、厂商页面。只读，不运行任何下载内容。
对照场景：Jetson Thor（20 SM，约 248–273 GB/s LPDDR5X，128 GB），27B Qwen 混合 planner（48 层 Gated DeltaNet + 16 层全注意力，NVFP4），约 1 Hz；旁边 π0.5 策略 47 ms/tick，周期 250 ms。

检索结论先行：在全部检索到的工作中，**没有一篇把线性注意力混合模型（Gated DeltaNet / Mamba / lightning attention）作为 planner，与 VLA/WAM 同片部署在共享内存 SoC 上**。对 18 篇下载全文做关键词检索（deltanet / mamba / linear attention / qwen3.5 / qwen3-next / state space），命中仅为参考文献条目（RoboMamba）或无关语境。所有同片 planner 都是稠密 Transformer（Qwen3-8B、Qwen3-VL-8B、7B VLM、Llama-3.1-8B）或 MoE（GPT-OSS-20B、Qwen3-VL-30B-A3B）。

---

## 一、统一内存上的"LLM + 实时任务"共置调度（系统类，与我们机制最近）

### 1. EdgePace（arXiv 2610.37307，v4 2026-12；已知）
- 硬件：Jetson Orin Nano Super（102 GB/s）、AGX Orin（204.8 GB/s）、Thor（273 GB/s）、OnePlus 13（Snapdragon 8 Elite，84.8 GB/s）。
- 模型：后台 LLM/VLM 为 Qwen3-8B、Qwen3-VL-8B（Thor/AGX Orin）、Qwen2.5-1.5B、Qwen3-VL-2B-Q8、Llama-3.1-8B；前台为多路相机处理、机器人跟踪。均为稠密 Transformer，非线性注意力。
- 共享资源：统一内存带宽（论文核心论点：算力有空余时前台仍因带宽被拖过 deadline）。
- 机制：在 prefill/decode 中插入安全挂起点；低开销监测前台内存需求与 stall；按竞争风险、deadline 余量、输出新鲜度调度。
- 指标：前台 deadline miss 率、LLM 吞吐保留率、输出新鲜度达标。
- 关键数字：Fig.1 内存密集型后台使前台 p95 变慢 1.52×、miss 72.78%；前台 miss 降低 24.1%–96.1%，吞吐保留 64.9%–98.5%；Llama-3.1-8B 对比 Sereno，Thor 上 miss 降 78.1%（§评估）。

### 2. Ripple（arXiv 2611.01067，2026-10；已知）
- 硬件：DGX Spark（GB10，128 GB UMA）。
- 模型：Qwen3-8B（LLM）、Qwen3-VL-8B / Qwen3-VL-30B-A3B-FP8（VLM）；CPU 侧为四组机器人感知/控制任务（Table 2）。无线性注意力。
- 共享资源：DRAM 带宽（§2 结论：LLM 与 VLM 引擎并行时 SM 级干扰很小，DRAM 带宽是明确的竞争点）。平台不暴露带宽计数器。
- 机制：模型推导的每层 GPU 访存字节数 + CPU 完成反馈；推理切为可暂停的层单元，把每个 CPU 任务的 deadline 余量换算成 GPU 字节预算；deadline 感知节拍与收窄 SM 占用。基于 SGLang hook。
- 指标：CPU 任务 deadline miss 率（目标 2%）、VLM deadline、LLM tokens/s。
- 关键数字：Fig.6 是唯一在所有 deadline 设置下同时满足 2% DMR 与 VLM deadline 的方案；基线 Sereno、SiGAMMA（48-SM 阻塞 kernel）、Pause 多数出现接近 100% DMR。

### 3. Sereno（OSDI'26，Xin 等，上海交大）—— 新增
- 硬件：商用手机 SoC（NPU 推理）。
- 模型：端侧 LLM（投机解码，草稿 + 目标模型）与前台 App（UI 渲染）共置；非线性注意力。
- 共享资源：内存带宽；硬件优先 NPU 访存，后台 LLM 继承了这一优先级，挤压前台。
- 机制：纯软件；把投机解码的 draft/verify 边界当作让出点；用 draft 阶段执行块延迟作为带宽占用信号（与物理带宽相关性 R≈0.86）；弹性投机解码调节推理强度。
- 指标：前台卡顿率（jank）、LLM 性能下降。
- 关键数字：相对普通投机解码卡顿率最多降 72.1%，性能损失 6.2%；相对 NPU 推理基线最多降 92.6%（平均 58.5%）。
- 地位：EdgePace 与 Ripple 都以它为主要基线。

### 4. HeteroInfer："Characterizing Mobile SoC for Accelerating Heterogeneous LLM Inference"（SOSP'25，arXiv 2501.14794）—— 新增
- 硬件：手机 SoC（GPU + NPU，统一内存）。
- 模型：单个稠密 LLM；与 GPU 密集型游戏/渲染并发。
- 共享资源：内存带宽、GPU。表征结论：单一处理器只能拿到约 40–45 GB/s，GPU+NPU 并发可提高可用带宽（§3，Fig.5）。
- 机制：GPU–NPU 张量/层级并行，利用统一内存的快速同步。
- 关键数字：prefill/decode 加速 1.50×–2.53×；与游戏并发时帧率不掉，LLM 仅慢 2.2%。

### 5. Agent.xpu（arXiv 2506.24045，v2 2026-01）—— 新增
- 硬件：Intel Core Ultra 5 125H（CPU + Arc iGPU + NPU，DDR5 统一内存）。
- 模型：Llama-3.2-3B / Llama-3.1-8B；同一 LLM 上前台"反应式"请求与后台"主动式"流共存。
- 共享资源：DDR 带宽（论文称"非对称 DDR 竞争"）、iGPU、NPU。
- 机制：异构执行图做算子-加速器绑定；prefill/decode 在 NPU 与 iGPU 间解耦以减少带宽竞争；细粒度抢占 + 余量感知的捎带批处理。
- 指标：反应式延迟、主动式吞吐、能耗。
- 关键数字：反应式延迟降低 ≥91%（91–97%），主动式吞吐 1.2–4.9×。
- 与机器人无关，但"高优先级短请求 + 低优先级长流共享统一内存"的结构与 planner/VLA 对应。

### 6. Dubot："Resource-Aware VLA-MPC Co-Location"（arXiv 2611.30177，ISCA'27 预印本；已知）
- 硬件：Jetson AGX Orin、AGX Thor。
- 模型：OpenVLA / OpenVLA-OFT 等三类 VLA + 高频 MPC（QP 求解）。无 LLM planner，无线性注意力。
- 共享资源：GPU SM（Tensor Core vs CUDA Core 互补）、内存。
- 机制：空间分区、block 级共置、block 内融合三种机制，按算子对选择；共置优化器在依赖、QoS、资源约束下求调度。
- 关键数字：端到端最多 1.4× 加速，QoS 违约最多降 38%。

### 7. GPCPlace（arXiv 2611.24458，2026-11；已知）
- 硬件：14 款 GPU（全文未出现 Jetson/Thor/Orin，为独立显卡）。
- 机制：Green Context 分 SM 后，同一 GPC 的 SM 共享一个通往 L2 的 crossbar 端口，仍有竞争；在"分散"与"打包"到 GPC 之间按画像选择，驱动层 hook 设 SM mask。
- 关键数字：延迟敏感负载平均 1.15×、最大 2.38× 加速（相对 Green Context）。

### 8. Performance Isolation for Inference Processes in Edge GPU Systems（arXiv 2601.07600，v3 2026-07）—— 新增
- 硬件：A100、Jetson Orin（含 Orin Nano 8 SM）。
- 内容：MPS、MIG、Green Context 的隔离能力测量。Green Context 细粒度分 SM、开销低，但**无内存隔离**；Orin Nano 上只能并行两个 Green Context。
- 对我们的意义：SM 分区不能解决统一内存带宽竞争，与 Ripple 的结论一致。

---

## 二、planner/System-2 与策略/System-1 真正同片运行在边缘 SoC 上的工作

### 9. DualVLN on Jetson Thor（NeurIPS'26 workshop "On-Device Intelligence"，Lim 等）—— 新增；DualVLN 原文已知
- 硬件：单块 Jetson Thor。
- 模型：DualVLN（arXiv 2512.08186）—— 7B VLM planner（System 2）+ 扩散轨迹模型（System 1）。planner 以 NVFP4/TensorRT 部署。稠密 Transformer，非线性注意力。
- 共享资源：整片 GPU 与统一内存（两个进程）。
- 机制：TensorRT 移植 + 四种运行时设置（System 1 输出复用次数等）。
- 指标：中位延迟、峰值内存、当前观测年龄 p95（新鲜度）、导航成功率。
- 关键数字：planning 中位延迟 6.8× 加速、look-down planning 7.9×、轨迹生成 3.9×；峰值 RAM 降 58.5%；System 1 输出只用一次（而非最多四次）时观测年龄 p95 从 2.91 s 降到 0.99 s，服务率相近；选定路径成功率 0.556→0.458。结论：推理速度本身不决定新鲜度和导航质量。
- 局限：仿真、小规模、场景在计算期间静止；只有摘要级页面，未找到 arXiv 全文。

### 10. LiteVLA-H（arXiv 2605.00884，2026-05）—— 新增
- 硬件：Jetson AGX Orin。
- 模型：单个 256M 多模态骨干，FP16，按两种速率查询（动作 token 与语义描述），不是两个模型。
- 机制：双速率调度器保护"首个动作"deadline。
- 关键数字（Table 2）：动作分支 50.65 ms（19.74 Hz），语义分支 149.9–164.6 ms（6.08–6.67 Hz）；prefill P≈47.8 ms，每个解码 token 约 1–2 ms，即 prefill 主导。

### 11. GR00T N1 / N1.7（NVIDIA；N1 为 arXiv 2503.14734）—— 新增
- 模型：单一模型内的双系统：VLM（N1.7 用 Cosmos-Reason2-2B，仅保留 28 层中的 16 层文本层）+ 32 层 DiT 动作头。
- 硬件：N1 论文数字在 L40（VLM 10 Hz，16 步动作块 63.9 ms，bf16）；N1.7 在 Jetson AGX Thor 上 TensorRT + 混合 NVFP4 端到端 125→39.9 ms（Jetson AI Lab 教程，MAXN，4 步去噪，单相机）。
- 不是两个独立模型共置，无独立 planner。

### 12. Helix（Figure AI 技术博客，2025-02）—— 新增
- 模型：S2 为 7B 开源 VLM（7–9 Hz），S1 为 80M cross-attention 编解码器（200 Hz）。
- 硬件：机载"双低功耗嵌入式 GPU"，S1、S2 **各占一块 GPU**，S2 异步更新共享潜向量。
- 说明工业界当前做法是物理隔离，而不是同片共享。

### 13. DriveVLM-Dual（CoRL'24；已知）
- 模型：DriveVLM（Qwen-VL，LLM 7.7B）+ 传统端到端规划；部署时 Qwen 小模型（1.8B/4B）。
- 硬件：车上两颗 OrinX，传统栈在 OrinX-1，DriveVLM 在 OrinX-2，**分片而非同片**。

### 14. ProcAgent（arXiv 2607.24770，2026-07）—— 新增
- 硬件：单块 Jetson AGX Orin。
- 模型：GPT-OSS-20B（MoE，作为 agent/规划）+ Qwen2.5-VL-3B（视觉验证）+ 微调 CLIP（帧级 proposer），全部同片。非线性注意力。
- 机制：propose-and-verify 感知栈 + 显式内存预算。
- 关键数字：纯文本查询约 2 s、视觉问题约 8 s 响应。人类任务指导场景，无机器人策略。

### 15. REIS："On-Device Robotic Planning: Eliminating Inference Redundancy"（arXiv 2605.31460，2026）—— 新增
- 硬件：Jetson Orin NX。
- 模型：Qwen3-VL-4B（主）、Qwen2.5-VL-3B、Llama-3.2-3B、Gemma-3-4B 作推理策略。
- 机制：场景门控 + KV 引导的 affordance 路由，只在需要时调用完整推理（System 2）。
- 关键数字：相对周期性推理平均 15.09× 执行加速，准确率降 3.73%（ALFRED）。属于"少调用 planner"一类，不处理与 VLA 的资源共享。

---

## 三、相关但不满足"同片共置"条件的工作（每篇一行）

| 工作 | 一句话 |
|---|---|
| EagleVLA（arXiv 2607.12659，已知） | Jetson Orin 上单 VLA 异步推理 + 未来特征校正 + llama.cpp 引擎，控制频率比 PyTorch 高 14.71×、比 vla.cpp 高 9.20×；单模型。 |
| Characterizing VLA Models（arXiv 2603.02271，已知） | MolmoAct-7B 在 Orin/Thor 上，访存受限的动作生成占端到端延迟最多 75%；单模型。 |
| Offload or Overload（arXiv 2603.18284，已知） | Stretch 机器人全栈（VLMaps、GraphEQA 用 Qwen2.5-VL-3B planner、操作策略）需约 50 GB，32 GB Orin 放不下；Thor 上 VLMaps 比 A100 慢 59%，Orin 慢 383%；只测量，无调度机制。 |
| Beyond LLM Serving（ASPLOS'27，arXiv 2610.05062） | 4 个 VLA 在 RTX 4090/Thor/AGX Orin 上 43,200 次闭环；Thor 计算/带宽比高，降 GPU 频率只省 1–4% 能耗，降 EMC 频率更慢更费电；单 VLA。 |
| VLA-Perf（NVIDIA，arXiv 2602.18397） | 解析模型；§4.10 Table 9：Thor 上 S1 32.3 ms、S2 20.3 ms，同步 19.0 Hz，异步（S2 上限 5 Hz）27.8 Hz，1.46×；未建模两系统间的带宽竞争。 |
| Brain-VPA（arXiv 2612.16461，2026-12） | 无实验的架构论文；Proposition 1 给出带宽可调度条件：共置 planner 每秒最多 (BW−Σ其他模块流量)/(planner 权重字节) 次全权重遍历，7B FP16 在 270 GB/s Thor 上 ≤19.1 次/s。 |
| SkipVLA（arXiv 2609.20648） | 经典运动规划器 + 冻结 VLA；Thor 上单次能耗 1876.6→712.1 J；planner 非 LLM。 |
| Task-level energy of async VLA（arXiv 2612.12567） | Thor 上 π0.5 阻塞 vs 异步执行能耗预注册研究，每次尝试 −144 J；单 VLA。 |
| NavGPT-3（arXiv 2610.10787） | 异步多线程 planner–VLA 运行时；planner 为云端 Claude Opus 5 / GPT-6，VLA（Qwen3-VL 4B/8B）可机载；不同片。 |
| Block-layer CPU–GPU hybrid VLA（arXiv 2608.14586） | 驾驶 VLA（Orion、MindDrive）与 Autoware.Universe 同车共存；LLM 后缀卸到 CPU，延迟 521→408 ms；平台为 48 GB 独立 GPU，非统一内存。 |
| JointServe（arXiv 2610.19822） | 多模型 agent 在显存受限 GPU 上，权重分片与 KV 统一预算、按意图预取；非 SoC、非机器人。 |
| FiS-VLA（arXiv 2506.01953，已知） | System 1 嵌在 System 2 VLM 内部共享参数，RTX 4090 上 117.7 Hz；非边缘、非两模型。 |
| Hi Robot（ICML'25，已知） | PaliGemma 系高层 VLM + π0 低层，两个模型；评测非边缘 SoC，未报同片资源共享。 |
| RoboDual（arXiv 2410.08001） | OpenVLA-7B 通才 + 小 DiT 专才，双系统 4 Hz / 20 Hz；桌面 GPU。 |
| HiRT（CoRL'24，arXiv 2410.05273） | 大 VLM 低频 + 轻量策略高频，9.8 Hz；桌面 GPU。 |

社区非论文信号：vLLM 论坛有 Qwen3.6-27B-NVFP4 在 Jetson Thor 上大 prompt 推理慢的报告，提及 Gated DeltaNet 的 prefill 与 prefix caching 问题；NVIDIA TensorRT-Edge-LLM 基准列出 Qwen3.5-27B 在 Thor 上的 NVFP4 数字。均为单模型，不涉及与策略共置。

---

## 四、对比表

| # | 工作 | 场所/年份 | 硬件 | 模型 A（大） | 模型 B（实时） | 线性注意力混合? | 共享资源 | 机制 | 关键数字 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | EdgePace | arXiv 2610.37307 | Orin Nano/AGX Orin/Thor/OnePlus 13 | Qwen3-8B, Qwen3-VL-8B, Llama-3.1-8B | 多相机处理、机器人跟踪 | 否 | 统一内存带宽 | 挂起点 + 带宽/余量/新鲜度调度 | miss −24.1~96.1%，吞吐保留 64.9~98.5% |
| 2 | Ripple | arXiv 2611.01067 | DGX Spark GB10 | Qwen3-8B, Qwen3-VL-8B/30B-A3B | CPU 感知/控制任务 | 否 | DRAM 带宽 | 层可暂停 + 余量→字节预算 | 唯一稳定满足 2% DMR |
| 3 | Sereno | OSDI'26 | 手机 SoC（NPU） | 端侧 LLM（投机解码） | 前台 UI | 否 | 内存带宽 | draft/verify 让出 + 弹性投机 | jank −72.1%，性能 −6.2% |
| 4 | HeteroInfer | SOSP'25 | 手机 SoC GPU+NPU | 端侧 LLM | 游戏渲染 | 否 | 带宽、GPU | GPU–NPU 并行 | 1.50–2.53×；并发 LLM 慢 2.2% |
| 5 | Agent.xpu | arXiv 2506.24045 | Intel Core Ultra | Llama 3B/8B 后台流 | 同 LLM 前台请求 | 否 | DDR 带宽、iGPU、NPU | prefill/decode 跨 NPU/iGPU 解耦 + 抢占 | 反应延迟 −91~97% |
| 6 | Dubot | ISCA'27 预印本 | Orin, Thor | OpenVLA/-OFT 等 | MPC | 否 | SM、内存 | 空间分区/块共置/块内融合 | 1.4×，QoS 违约 −38% |
| 7 | GPCPlace | arXiv 2611.24458 | 14 款独立 GPU | 吞吐负载 | 延迟敏感负载 | 否 | GPC crossbar 端口 | 分散/打包 SM mask | 平均 1.15×，最大 2.38× |
| 8 | Edge GPU isolation | arXiv 2601.07600 | A100, Orin | DNN 进程 | DNN 进程 | 否 | SM | MPS/MIG/Green Context 测量 | GC 无内存隔离 |
| 9 | DualVLN on Thor | NeurIPS'26 WS | Thor | 7B VLM planner（NVFP4） | 扩散轨迹 S1 | 否 | 整片 | TensorRT + 复用策略 | 观测年龄 p95 2.91→0.99 s |
| 10 | LiteVLA-H | arXiv 2605.00884 | AGX Orin | 256M 骨干（语义） | 同骨干（动作） | 否 | 同一模型 | 双速率调度 | 19.74 Hz / 6.1–6.7 Hz |
| 11 | GR00T N1.7 | NVIDIA 2025–26 | Thor | Cosmos-Reason2-2B（截 16 层） | 32 层 DiT | 否 | 同一模型 | TensorRT + NVFP4 | 39.9 ms |
| 12 | Helix | Figure 2025 | 双嵌入式 GPU | 7B VLM（7–9 Hz） | 80M S1（200 Hz） | 否 | 无（各占一 GPU） | 异步潜向量 | — |
| 13 | DriveVLM-Dual | CoRL'24 | 2× OrinX | Qwen-VL | 传统规划栈 | 否 | 无（各占一片） | 异步双系统 | — |
| 14 | ProcAgent | arXiv 2607.24770 | AGX Orin | GPT-OSS-20B（MoE） | Qwen2.5-VL-3B + CLIP | 否 | 整片、内存预算 | propose-verify + 内存预算 | 2 s / 8 s 响应 |
| 15 | REIS | arXiv 2605.31460 | Orin NX | Qwen3-VL-4B 等 | —（门控少调用） | 否 | — | 场景门控 + KV 路由 | 15.09× |

---

## 五、问题："有没有人在共享内存 SoC 上把线性注意力混合 planner 与 VLA/WAM 共置？"

没有找到。现有同片共置工作的大模型全部是稠密 Transformer 或 MoE；planner 侧最大的是 GPT-OSS-20B（ProcAgent，无实时策略）和 7B VLM（DualVLN on Thor）。共享内存 SoC 上的共置调度论文（EdgePace、Ripple、Sereno、Agent.xpu）都建立在"KV cache + 可在 prefill/decode 边界或层边界暂停"的假设上，没有处理 Gated DeltaNet 这类固定大小递归状态（无 KV 可复用、prefix 一变就要从头重算状态）对暂停点、复用和访存量估计的影响。Ripple 用"每层权重 + KV 字节数"推导 GPU 访存预算，对线性注意力层需要换成状态读写字节。Qwen3.5/3.6 混合模型在 Thor 上只有单模型部署的社区报告和 NVIDIA 基准，没有与策略共置的系统研究。

## 六、最接近的三篇 prior art

1. **EdgePace**：同一类问题（统一内存上 LLM 与周期性实时任务共置）、同一硬件（Thor）、同一主张（瓶颈是带宽而非算力）、同时考虑前台 deadline 与 LLM 输出新鲜度。差异：后台为 8B 稠密模型，前台不是 VLA，没有线性注意力状态。
2. **Ripple**：在 GB10 统一内存上实测"SM 干扰小、DRAM 带宽是竞争点"，并把实时任务的 deadline 余量换算成 GPU 字节预算、按层暂停推理。这是我们"按访存字节而非 SM 分配"的直接方法论先例。差异：实时侧是 CPU 任务，不是 GPU 上的 VLA；模型为稠密/MoE。
3. **DualVLN on Jetson Thor**：唯一在单块 Thor 上真实运行"7B NVFP4 planner + 低层策略"两模型并测新鲜度的工作，工作负载最接近。差异：workshop 级小规模仿真研究，没有调度机制，planner 是稠密 VLM。

次选：Dubot（Thor 上 VLA 与 MPC 的 GPU 细粒度共置机制，但无 planner、以 SM 维度为主）。

## 来源
- EdgePace https://arxiv.org/abs/2610.37307
- Ripple https://arxiv.org/abs/2611.01067
- Sereno https://www.usenix.org/conference/osdi26/presentation/xin
- HeteroInfer https://arxiv.org/abs/2501.14794
- Agent.xpu https://arxiv.org/abs/2506.24045
- Dubot https://arxiv.org/abs/2611.30177
- GPCPlace https://arxiv.org/abs/2611.24458
- Edge GPU isolation https://arxiv.org/abs/2601.07600
- DualVLN on Thor https://neurips.cc/virtual/2026/170076 ；DualVLN https://arxiv.org/abs/2512.08186
- LiteVLA-H https://arxiv.org/abs/2605.00884
- GR00T N1 https://arxiv.org/abs/2503.14734 ；N1.7 on Thor https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/
- Helix https://www.figure.ai/news/helix
- DriveVLM https://arxiv.org/abs/2402.12289
- ProcAgent https://arxiv.org/abs/2607.24770
- REIS https://arxiv.org/abs/2605.31460
- VLA-Perf https://arxiv.org/abs/2602.18397
- Brain-VPA https://arxiv.org/abs/2612.16461
- Beyond LLM Serving https://arxiv.org/abs/2610.05062
- SkipVLA https://arxiv.org/abs/2609.20648
- Async VLA energy https://arxiv.org/abs/2612.12567
- NavGPT-3 https://arxiv.org/abs/2610.10787
- Block-layer hybrid VLA https://arxiv.org/abs/2608.14586
- JointServe https://arxiv.org/abs/2610.19822
- EagleVLA https://arxiv.org/abs/2607.12659 ；Characterizing VLA https://arxiv.org/abs/2603.02271 ；Offload or Overload https://arxiv.org/abs/2603.18284
- FiS-VLA https://arxiv.org/abs/2506.01953 ；Hi Robot https://arxiv.org/abs/2502.19417 ；RoboDual https://arxiv.org/abs/2410.08001 ；HiRT https://arxiv.org/abs/2410.05273
- vLLM 论坛 Qwen3.6-27B on Thor https://discuss.vllm.ai/t/vllm-qwen3-6-27b-extended-latency-on-jetson-thor-128gb-with-large-prompts/2646

## 勘误（2026-12-17，核对原文后）

- EdgePace：Thor 上 Llama-3.1-8B “miss 降 78.1 %” 的对照是不受控的 llama.cpp，不是 Sereno；Sereno-A / B 在 Thor 上的 miss 分别为 26.00 % / 25.15 %。
- Ripple：模型除 Qwen3-8B 外还有 Qwen3-32B-FP8。
- Dubot：PDF 带 ISCA '27 页眉，但 ISBN 是占位符，录用未确认。
- 六个共置系统（EdgePace、Ripple、Sereno、DualVLN on Thor、Dubot、Agent.xpu）均未公开代码（`baselines_facts.md`）。
