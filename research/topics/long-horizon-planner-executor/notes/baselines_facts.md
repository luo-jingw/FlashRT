# 基线事实核查：共置系统与线性注意力状态存储

核查日期 2026-12-16。来源：arXiv PDF 全文（已下载、pdftotext 检索）、USENIX/NeurIPS 页面、GitHub API（仓库元数据、README、源码）、NGC API。只读，未运行任何下载内容。
Thor 记作 sm_110（CUDA 13 下 compute capability 11.0）。

---

## A 组：共享内存 SoC 上的共置系统

### 1. EdgePace
- 论文：https://arxiv.org/abs/2610.37307 《EdgePace: Deadline- and Freshness-Aware LLM Scheduling on Unified-Memory Platforms》，Mei、Pei 等（港中深 / 清华 AIR / 密歇根 / 复旦 / KAUST）。arXiv only，v1 2026-10-27，v3 2026-12-12；未见会议信息。
- 代码：no public code found（论文无仓库链接；GitHub 搜索仅有同名无关仓库）。
- 硬件：Jetson Orin Nano Super、AGX Orin、Thor（273 GB/s，128 GB），OnePlus 13（Snapdragon 8 Elite，NPU）。
- 栈：llama.cpp；外部控制模块 1,702 行 C++（经 C ABI 加载），llama.cpp 后端调度派发路径改约 290 行；PMU 监测；不改算子、KV、kernel。基线：llama.cpp（Unmanaged）、MLC-LLM、TensorRT、MNN、QAIRT、Sereno-A/B（作者把 Sereno 移植到 llama.cpp Q4_0 上运行于 Jetson）。
- 指标（§2.2 原文）：前台 deadline miss rate 与响应时间；LLM 结果送达时的 age，及在 freshness window 内送达的比例；LLM token throughput 与 completion latency；任务质量：多相机为 mean focus regret r̄ = (1/N)Σ(max_z q_{i,z} − q_{i,ẑi})，机器人跟踪为 excess integrated staleness loss ΔS = S − S0，S = Δt·Σℓ_i（mm·s，ℓ 为控制器所用观测中目标位置与当前位置的距离）。
- 负载：Thor 上 Qwen3-8B、Qwen3-VL-8B、Llama-3.1-8B；文本请求每 1.6 s、VLM 每 5 s，输入 246 token，输出 ≤16 token。
- 数字：Fig.1 内存密集后台使前台 p95 1.52×；Fig.7 多相机 miss 降 24.1–96.1%、吞吐保留 64.9–98.5%；Thor Qwen3-8B / Qwen3-VL-8B miss 9.56%→2.94%、23.00%→7.50%，保留 89.5% / 98.5%（Fig.9 跟踪）；Thor Llama-3.1-8B 相对 Unmanaged miss 降 78.1%（降至 2.04%），Sereno-A/B 在 Thor 为 26.00% / 25.15%。
- 修正：已有调研笔记写成“对比 Sereno 降 78.1%”，原文是对比 Unmanaged。

### 2. Ripple
- 论文：https://arxiv.org/abs/2611.01067 《Ripple: Deadline-Aware CPU–GPU Sharing for Embodied Inference》，Jiadong Zhang、Xiaosong Ma。arXiv v1 2026-10-31，未见会议信息。
- 代码：no public code found（同名 GitHub 仓库均为“Ripple-65B”模型部署，无关）。
- 硬件：仅 DGX Spark（ASUS Ascent GX10，GB10，48 SM，128 GB LPDDR5X 273 GB/s）；不含 Thor。
- 栈：SGLang 0.5.12 引擎 hook + 中央调度器；CUDA 13.0、驱动 580.95.05；CUDA green contexts 收窄 SM；VLM 保留可中断的 CUDA graph，LLM eager。
- 模型：LLM 为 Qwen3-32B-FP8 与 Qwen3-8B；VLM 为 Qwen3-VL-30B-A3B-FP8 与 Qwen3-VL-8B；CPU 任务 Costmap / KDNN / SGM / Control / ORB（周期 100 ms，Control 20 ms）。
- 指标：每个 CPU 任务的 deadline miss rate（DMR，上限 2%，报最差任务）、VLM 帧 deadline 是否满足、LLM tokens/s（均值 ± 1σ），并与其理论吞吐上界比较。
- 数字：Fig.6 中唯一在所有 deadline 缩放系数下同时满足 2% DMR 与 VLM deadline 的方案；Sereno、SiGAMMA、SGLang Pause、Unmanaged 多数接近 100% DMR。
- 修正：已有笔记只列了 Qwen3-8B，漏了 Qwen3-32B-FP8。

### 3. Sereno
- 论文：Xin、Shi、Dong、Mi（上海交大 IPADS），《Inference in the Shadows: Taming Memory Bandwidth Contention in Mobile LLM Inference with Sereno》，OSDI '26，pp. 2299–2318。页面 https://www.usenix.org/conference/osdi26/presentation/xin ，PDF https://www.usenix.org/system/files/osdi26-xin.pdf 。
- 代码：no public code found（论文与 USENIX 页面无仓库；GitHub 搜索无结果）。基于开源 PowerServe（https://github.com/powerserve-project/ ）。
- 硬件：OnePlus 13（Snapdragon 8 Elite）为主，OnePlus 12（8 Gen 3）；24 GB LPDDR5X 统一内存；推理在 Hexagon NPU。
- 栈：Qualcomm QNN SDK 2.39 + PowerServe；约 6.4k 行 C++（弹性投机解码 2.8k、带宽控制器 2.7k（PI 控制器）、竞争传感器 0.9k）；草稿模型按单层编译为子图以获得亚毫秒级让出点。
- 负载：Llama-3.1-8B-Instruct W4A16，GSM8K 15 条提示；前台 30 个 App（工具、社交、媒体、游戏），每次一个。
- 指标：jank rate（卡顿帧比例，Perfetto 统计）与 slow rendering rate；LLM 吞吐；整机功耗。
- 数字：相对基线前台 jank 最多降 92.6%（平均 58.5%），LLM 吞吐最多提高 67.9%（平均 26.4%）；相对普通投机解码 jank 最多降 72.1%，性能损失 6.2%。

### 4. DualVLN on Jetson Thor
- 页面：NeurIPS 2026 Workshop “On-Device Intelligence: Foundation Models under Real-World Constraints” poster，https://neurips.cc/virtual/2026/loc/sydney/170076 ；OpenReview https://openreview.net/forum?id=Ei1Wgdo2I0 （OpenReview API 需人机验证，未取得全文）。作者 Yoojin Lim、Choonghan Lee、Yongseung Yu、Jinse Kwon。
- 代码：port 本身 no public code found（GitHub 搜索 dualvln+thor / tensorrt 无结果）。原 DualVLN（arXiv 2512.08186）代码在 InternNav：https://github.com/Sage-PhysicalAI/InternNav （原 InternRobotics/InternNav 已重定向，MIT）。
- 硬件：单块 Jetson Thor；H1 人形机器人导航，物理仿真，模型计算期间场景静止。
- 栈：基线为公开 checkpoint 的原始 PyTorch 执行；移植为 TensorRT，planner（7B，System 2）用 NVFP4，System 1 为扩散轨迹模型；两进程。
- 指标（摘要）：各阶段中位延迟（规划、look-down 规划、轨迹生成，计时边界不同）、空闲之上的峰值 RAM、当前观测年龄 p95、S1 服务率、导航成功率。
- 数字：规划 6.8×、look-down 7.9×、轨迹 3.9×；峰值 RAM 降 58.5%；S1 输出只用一次时观测年龄 p95 2.91→0.99 s；12 条选择路径上成功率 0.556→0.458；48 次运行中原始 / 移植 / 最终设置分别成功 20 / 23 / 22 次。

### 5. Dubot
- 论文：https://arxiv.org/abs/2611.30177 《Resource-Aware VLA–MPC Co-Location for Efficient Embodied AI》，Guo、Lou、Hao、Zhao、Liu、Leng、Gan、Feng、Guo（上海交大 / 中科院计算所）。arXiv v1 2026-11-23。PDF 使用 ISCA '27 模板页眉（ISBN 为占位符），录用未证实。
- 代码：no public code found。
- 硬件：Jetson AGX Orin（1.30 GHz）、AGX Thor（1.53 GHz）。
- 栈：自写 CUDA kernel（与 cuBLAS / CUTLASS 对比延迟相当，Fig.14），支持空间分区、block 级共置、block 内融合；MPC 基于 cuOSQP（QP）和 MPPI-Generic；共置优化器约 1k 行 Python + OR-Tools；Thor 上的 warp specialization 基线用 setmaxnreg；MuJoCo 闭环，LIBERO 与 PushT。
- 模型：OpenVLA、OpenVLA-OFT、UVA（自回归 / 并行解码 / 扩散三类）+ 500 Hz MPC。
- 指标（原文）：(1) 每个 VLA-MPC 控制周期的端到端延迟（报相对串行基线的加速比）；(2) 执行期间能耗（GPU 功率传感器积分）；(3) MPC QoS hit rate，即在 deadline（周期释放后 2 ms）前给出控制结果的 MPC 作业比例。
- 数字：端到端最多 1.4× 加速，QoS 违约最多降 38%；相对已有共置策略最多 1.3×。

### 6. Agent.xpu
- 论文：https://arxiv.org/abs/2506.24045 《Agent.xpu: Efficient Scheduling of Agentic LLM Workloads on Heterogeneous SoC》，Wei 等（北大 / 港大）。arXiv v1 2025-06-30，v2 2026-01-06；未见会议信息。
- 代码：no public code found。
- 硬件：ASUS NUC 14 Pro+，Intel Core Ultra 5 125H（CPU + Arc iGPU + AI Boost NPU），64 GB DDR5，Ubuntu 24.04。
- 栈：OpenVINO 2025.2 的 NPU/iGPU kernel 与低层 API（start_async / wait）；异构执行图（HEG）做算子-加速器绑定。非 CUDA。
- 模型：Llama-3.2-3B / Llama-3.1-8B；基线 OpenVINO（iGPU）、llama.cpp（CPU）、串行 NPU-iGPU。
- 指标（原文）：Normalized Latency = 平均请求端到端延迟 /（输入 + 输出长度）；反应式请求 P90 延迟；iGPU 利用率（按阶段加权）；Energy per Token（J/token）。
- 数字：纯主动负载吞吐相对 OpenVINO（iGPU）1.2–2.4×，相对串行 NPU-iGPU 1.4–4.9×；混合负载反应式延迟降 91–97%，主动吞吐提高 0.3–58%；能耗降 26.8%，iGPU 利用率降 32.5%。

---

## B 组：线性注意力 / 状态存储

### 7. fla（flash-linear-attention）Gated DeltaNet chunk kernel
- 仓库：https://github.com/fla-org/flash-linear-attention （原 sustcsonglin/flash-linear-attention 已重定向），MIT，最新 v0.6.1（2026-12-03）。
- 实现：Triton（另有部分 TileLang、Gluon 后端）；GDN 前向在 `fla/ops/gated_delta_rule/chunk_fwd.py` 等。2026-07 起可选 FlashQLA 作为 GDN 后端。
- 平台：安装 extra 有 cuda / rocm / xpu / npu(Ascend) / cpu。INSTALL.md 只点名 Hopper（sm90）和 Blackwell（sm100 / sm120），建议 Triton ≥ 3.9.0，Blackwell 至少 3.7.1。
- CI：仓库内 GitHub workflow 只有 Ascend A2/A5 的测试与基准，无 NVIDIA GPU 工作流；README 基准在 GB200。
- Jetson / Thor：README、INSTALL 无 Jetson、aarch64、sm_110 字样；issue 搜索 jetson / thor / sm_110 / sm110 均为 0 条。
- 源码对 Thor 的影响（`fla/utils/hardware.py`）：IS_NVIDIA_BLACKWELL 只认 major ∈ {10, 12}，Thor（11,0）不算 Blackwell，因而不注册 Blackwell 的 global_scratch 分配器（注释引 triton#10002，防 NullAllocator 崩溃）；FlashQLA 后端检查要求 SM90 / SM100/103 / SM120，Thor 走默认 Triton 路径。[推断] Thor 上能否正确编译运行需实测。

### 8. FlashQLA
- 论文：https://arxiv.org/abs/2611.32039 《FlashQLA: Efficient Context Parallelism for Gated DeltaNet》，Lin、Zhang 等（浙大 / 阿里巴巴），arXiv v1 2026-11-24。代码 https://github.com/QwenLM/FlashQLA ，MIT，v0.1.4（2026-11）。
- 依赖：TileLang（setup.py 要求 tilelang ≥ 0.1.12），PyTorch ≥ 2.8，CUDA ≥ 12.8（SM121 需 13.0）。不是 CUTLASS / CuTe DSL。手工 warpgroup specialization。
- 架构（已核实）：README 写 SM90、SM100、SM103、SM120、SM121。`flash_qla/ops/gated_delta_rule/chunk/__init__.py` 按 tilelang 的 compute version 分派：9.0 → hopper，10.0/10.3 → blackwell，12.0/12.1 → blackwell_sm120（chunk_size 32），其他直接 `raise ValueError("FlashQLA now support sm90, sm100, sm103, sm120 and sm121 only")`。Thor（11.0）在 import 时即报错。第三方移植有 GB10（Plaaasma/FlashQLA-Blackwell）、Ampere、Ascend，无 SM110。
- 单卡、无 CP：可以。`auto_cp=True` 只在 batch=1 时考虑卡内 CP，并由 kernel 延迟模型判断 CP 是否比 no-CP 足够快；`auto_cp=False` 或模型判定不划算时走普通融合路径。多卡 CP 需显式 `cp_context`。
- 短序列数据（仓库 benchmark，CUDA graph，单 kernel 前向）：27B TP1（h_qk=16，h_v=48，与本 planner 头配置相同）1×2048：RTX 5090 上 FlashQLA 0.143 ms、FLA 0.239 ms（1.67×）；H200 的 Max/397B TP1（h_v=64）1×2048：0.097 vs 0.232 ms（2.39×）。仓库最短单序列为 2048，没有 1K。
- 论文指标：CUDA events，预热后取多次运行中位数，延迟含边界状态预处理和通信；单卡前向 8K–32K 下 1.7–3.1×，反向最多 4.4×；8 卡 Dual CP 最多 4.8×；Qwen3.8-2.4T-A95B 整模型 TTFT 约降 5%（Table 1）。硬件 H200、GB200，另有 5090、RTX PRO 6000 结果文件。

### 9. GLA / FlashLinearAttention 无物化版
- 论文：https://arxiv.org/abs/2312.06635 ，Yang、Wang、Shen、Panda、Kim，ICML 2024（PMLR 235，PDF 页眉为 Proceedings of the 41st ICML）。
- 代码：论文指向 fla。无物化版本即 fla 的 `fused_chunk_gla`（`fla/ops/gla/fused_chunk.py`），Triton 实现。
- 现状：fla 于 2025-11-20（PR #652）废弃 `fused_chunk_gla`，现在调用直接 `raise NotImplementedError`；最后包含它的发布是 v0.4.0（2025-10-27）。物化版 `chunk_gla` 仍在。
- 独立模块仓库 https://github.com/berlino/gated_linear_attention （MIT，最后提交 2024-03），本身从 fla 导入 kernel；README 注明 fused_chunk 模式需 Triton 2.2 + CUDA 12。
- 论文硬件与数字：单 H100；Fig.2 两种 FlashLinearAttention 都快于 FlashAttention-2（batch 32、16 头、head dim 64、C=64）；Fig.6 训练吞吐与显存。

### 10. Lightning Attention-2
- 论文：https://arxiv.org/abs/2401.04658 ，Qin 等（OpenNLPLab），arXiv only（v2 2024-01-15），未见会议信息。
- 代码：https://github.com/OpenNLPLab/lightning-attention ，MIT，最后推送 2025-02；pip 包 `lightning_attn`。Triton 实现（`lightning_attn/ops/triton/lightning_attn2.py` 等），测试环境 triton 2.0.0 / triton-nightly 2.1.0.dev，未声明支持的 GPU 架构。
- 论文硬件：单 A100 80G 测算子速度；训练吞吐在 A100 / A800 集群。指标：前向 / 反向运行时间（ms）、显存、训练吞吐 TGS（tokens per GPU per second）。
- 仓库自带基准（batch 4、32 头、d=128、bf16）前向：n=1024 时 Lightning2 0.586 ms，FlashAttention-2 0.232 ms；交叉点在 2K 到 4K 之间（4096：2.24 vs 2.74 ms）。即 1K 时比 FA2 慢约 2.5×。

### 11. Marconi
- 论文：https://arxiv.org/abs/2411.19379 ，Pan、Wang、Jia、Karakus、Zancato、Dao、Netravali、Wang，MLSys 2025（仓库称 Outstanding Paper Award）。
- 代码：https://github.com/ruipeterpan/marconi ，许可证 CC BY-NC 4.0（GitHub 显示 NOASSERTION），Zenodo DOI 10.5281/zenodo.14970139。纯 Python 的 trace 驱动缓存模拟器（`radix_cache_hybrid.py`、`radix_cache_vllm.py`），在 CloudLab Ubuntu 22.04、Python 3.11.9 上测试，跑全部实验约 12 小时；不含 GPU kernel。
- 指标（原文 §5.1）：token hit rate = 跳过 prefill 的 token 数 / 输入 token 总数（作为节省 FLOP 的代理）；TTFT 的 P5 / P50 / P95。
- 硬件与模型：主结果为 7B 混合模型（Attention / SSM / MLP 层数 4 / 24 / 28）；TTFT 部分用 Jamba-1.5-Mini 在 vLLM 上跑，4×A100-40GB（p4d.24xlarge，8×A100）。基线 vLLM+（block 32）、SGLang+（LRU）。
- 数字：token hit rate 相对 vLLM+ 平均 4.5× / 7.3× / 34.4×（LMSys / ShareGPT / SWEBench）；P95 TTFT 降 36.1–71.1%（103.3–617.0 ms）。

### 12. vLLM / SGLang 混合模型前缀缓存，以及 vLLM 在 Thor 上的支持
- vLLM 文档：自动前缀缓存的 “Hybrid Mamba models” 一节 https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/ ；设计文档 https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/ （Case 3：Mamba 层 + 全注意力，Mamba 状态缓存在 block 边界）。要点：命中只能在 block 边界恢复；`--enable-mamba-shared-prefix-checkpoint` 在共享前缀分叉点额外存 checkpoint，需配合 `--prefix-match-unit`；多轮中 t−2 及更早的 Mamba checkpoint 默认降级淘汰。GDN 在 vLLM 中按 Mamba 类层处理（测试位于 `tests/kernels/mamba/test_gdn_*`；prefill 有 fla-Triton、FlashInfer、CuTe DSL 后端）。
- SGLang 文档：https://docs.sglang.io/docs/advanced_features/hybrid_cache_checkpoints （源文件 `docs/docs/advanced_features/hybrid_cache_checkpoints.mdx`）。`--hybrid-cache-checkpoints-level` 默认 2，只在两请求分叉点和请求末尾存 checkpoint，每路径软上限 1 个；level 3 额外每个 prefill chunk 及每 `--mamba-track-interval` 个解码 token 存一次。文档表格中 Qwen3.8-27B 多轮会话（B300，HiCache）续写命中率 0.993。
- vLLM 上游对 Thor：安装文档只写 compute capability ≥ 7.5，aarch64 镜像面向 Grace-Hopper / Grace-Blackwell（arch list `9.0 10.0+PTX`），未出现 Jetson、Thor、sm_110。
- NVIDIA 容器：NGC `nvcr.io/nvidia/vllm`（多架构，最新 tag 26.11-py3，2026-11-17 更新）的说明文字直接给出 “On Jetson Thor and NVIDIA DGX Spark …” 的 OOM 处理建议，即 NVIDIA 官方容器覆盖 Thor。jetson-containers（https://github.com/dusty-nv/jetson-containers ）的 `packages/llm/vllm/config.py` 默认 vllm 0.21.0、按本机 L4T 从源码构建，README 中的预构建镜像停在 r36.4（JetPack 6 / Orin），未列 Thor 镜像。
- SGLang 对 Jetson：官方文档只有 Jetson AGX Orin 页（JetPack 6.1，经 jetson-containers 构建），未提 Thor。Ripple 的 SGLang hook 方案只在 DGX Spark 上验证过。
