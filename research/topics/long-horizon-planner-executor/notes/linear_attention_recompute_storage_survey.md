# 线性注意力（Gated DeltaNet）prefill：重算成本、状态存放位置与缓存命中——文献与技术调研

对象：27B Qwen 混合模型（48 层 GDN + 16 层 full attention），Jetson Thor（统一 LPDDR5X，实测拷贝带宽 252–255 GB/s，20 SM，L2 32 MB），1016 token prefill 581 ms，其中 GDN kernel 约 28 %（约 163 ms）、约 17 GB DRAM 流量；chunk_h 6.1 GB / 43 ms（96 个线程块、按 chunk 串行），output_o 4.9 GB / 39 ms，causal_conv1d 2.0 GB / 36 ms（56 GB/s），另有 WY / tril solve；各 kernel 实际 56–143 GB/s。跨调用约 70 % 的 prefill token 因相机帧滑窗改变前缀而重算。

标注约定：**[文献]** 为原文结论并给出章节/图表；**[代码]** 为读源码所得；**[推断]** 为基于文献和本机参数的推算，未经测量。

---

## 0. 读过的来源

| 简称 | 来源 | 用到的部分 |
|---|---|---|
| FA | Dao et al., FlashAttention, NeurIPS 2022（arXiv 2205.14135） | §3.2 Theorem 2，Fig. 2 |
| GLA | Yang et al., Gated Linear Attention Transformers with Hardware-Efficient Training, ICML 2024（arXiv 2312.06635） | §3.1–3.3，Alg. 1，Fig. 1–2，App. A |
| DeltaNet | Yang et al., Parallelizing Linear Transformers with the Delta Rule over Sequence Length, NeurIPS 2024（arXiv 2406.06484） | §3.2–3.3（Eq. 8–11），Fig. 1，§5.3 |
| GDN | Yang et al., Gated Delta Networks: Improving Mamba2 with Delta Rule, ICLR 2025（arXiv 2412.06464） | §3（扩展 WY），§4 Throughput / Fig. 3 |
| LA2 | Qin et al., Lightning Attention-2（arXiv 2401.04658） | §3 Alg. 1 |
| SSD | Dao & Gu, Transformers are SSMs（Mamba-2），ICML 2024（arXiv 2405.21060） | §6–7（块分解、成本表），§9.3 / Fig. 10，App. B.3 |
| Marconi | Pan et al., Marconi: Prefix Caching for the Era of Hybrid LLMs, MLSys 2025（arXiv 2411.19379） | §1，§3（Fig. 3），§4，App. A / Table 1 / Fig. 14 |
| Jenga | Zhang et al., Jenga: Effective Memory Management for Serving LLM with Heterogeneity, SOSP 2025（arXiv 2503.18292） | §5.3 Mamba Layer |
| FlashQLA | Lin et al., FlashQLA: Efficient Context Parallelism for Gated DeltaNet（arXiv 2611.32039）及 QwenLM/FlashQLA README | §2.1，§3，§6.1–6.2，§7.2，Table 1，Fig. 10 |
| fla | fla-org/flash-linear-attention 主分支源码 | `ops/gated_delta_rule/chunk_fwd.py`，`ops/common/chunk_delta_h.py`，`ops/common/intracard_cp.py`，`ops/gated_delta_rule/backends/flash_qla.py` |
| vLLM | vLLM 文档 `docs/design/hybrid_kv_cache_manager.md`，`docs/features/automatic_prefix_caching.md` | Hybrid Mamba 前缀缓存 |
| SGLang | `rust/sglang-radix-tree/src/components/mamba.rs`（注释） | Mamba radix cache 组件 |
| Qwen3-Next | Qwen3-Next-80B-A3B-Instruct 模型卡 | 层布局与头配置 |
| CUDA | CUDA Programming Guide v13.5 §4.15 L2 Cache Control | 持久化 L2 窗口 |
| 本仓库 | `PROJECT.md`（Thor ncu 与 DRAM 天花板）、`docs/hyvla05_thor_sm110.md:170`（20 SM，L2 32 MB） | Thor 参数 |

---

## 1. 背景：GDN 的 chunkwise 算法与 fla 的 kernel 划分

- **chunkwise 形式**。线性注意力有三种计算形式：递归形式（FLOPs 最少，但逐元素、用不上 tensor core）、并行形式（二次 FLOPs）、chunkwise 形式（块内用并行形式，块间用递归传递状态；chunk 大小 C 是二者之间的旋钮，C 为 16 的倍数时大部分运算是 matmul）。[文献] GLA §3.2。
- **DeltaNet 的 WY / UT 变换**。delta rule 的状态转移是广义 Householder 矩阵的乘积；用 WY 表示把每个 chunk 的转移压成 W、U 两个 C×d 矩阵，从而不必物化每个时刻的 d×d 状态；再用 UT 变换 T = (I + tril(diag(β)KKᵀ, −1))⁻¹ diag(β)，W = TK、U = TV，把递归的 Eq. 7 变成 matmul，下三角求逆用前代法。状态更新 S[t+1] = S[t] + (U[t] − W[t]S[t])ᵀK[t]（Eq. 8），输出 O[t] = Q[t]S[t] + (Q[t]K[t]ᵀ⊙M)(U[t] − W[t]S[t])（Eq. 9）。[文献] DeltaNet §3.2–3.3。GDN 在此基础上加入数据相关的门控衰减，得到“扩展 WY 表示”。[文献] GDN §3，App. A。
- **fla 的前向流水线（GDN）**。`chunk_gated_delta_rule_fwd` 依次调用：`chunk_gate_cumsum_fwd`（门控累积）→ `chunk_gated_delta_rule_fwd_intra`（产出 w, u, A，即 KKᵀ + tril solve + WY）→ `chunk_gated_delta_rule_fwd_h`（chunk_h：按 chunk 串行传状态，**把每个 chunk 起点的状态 h 写到显存**，形状 `[B, NT, HV, K, V]`，同时写 `v_new`）→ `chunk_fwd_o`（读 h、q、k、v_new 算输出）。默认 `chunk_size=64`。[代码] fla `ops/gated_delta_rule/chunk_fwd.py`，`ops/common/chunk_delta_h.py:649-705`。
- **chunk_h 的并行度**。grid = `cdiv(V, BV) × N × HV`，每个线程块在 chunk 维上串行循环。[代码] `chunk_delta_h.py:687`。按此推算，本机 96 个线程块 = 48 个 value head × 2 个 V 块（BV=64，V=128）。[推断] 这与 FlashQLA README 列出的 Qwen3.5/3.6 头配置 h_v ∈ {64, 48, …} 相符。
- **FlashQLA 对 FLA 基线的描述**：FLA 的多阶段设计“需要在阶段之间物化中间张量，带来额外的 kernel 启动和全局内存访问”；chunk 边界状态是串行依赖的。[文献] FlashQLA §2.1。

---

## 2. Q1：对线性注意力 / GDN，重算在实践中是不是瓶颈？短中长度（1k–8k）下线性注意力层、full attention、MLP 的 prefill 成本对比

### 2.1 文献给出的短序列成本对比

1. **短序列下，线性注意力层并不比 FlashAttention 快**。
   - GLA §3.2：大多数 chunkwise 实现不是 I/O-aware 的，“在中等长度（如 2K–4K）下比 FlashAttention 慢”。I/O-aware 的 FlashLinearAttention 在 H100（batch 32、16 头、head dim 64、C=64）上两种版本都快于 FlashAttention-2。[文献] GLA §3.2–3.3，Fig. 2。
   - SSD（Mamba-2）：SSD 层“从 2K 序列长度开始快于 FlashAttention-2”，16K 时快 6×；交叉点在 2K。[文献] SSD 摘要与 §9.3，Fig. 10。
   - 同一节明确指出，整模型在短序列（如 2K）下 Mamba-2 不一定比 Transformer 训练得快，因为 Transformer 的 L 层里有 L/2 层是高效的 MLP，并建议混入 MLP 层提速。[文献] SSD §9.3。
   - GDN 论文的 1.3B 模型训练吞吐：2K×16 时 Transformer++ 最快（得益于 FlashAttention-2），GDN 与 DeltaNet 吞吐基本相同，略慢于 Mamba2，原因是转移矩阵更具表达力。[文献] GDN §4 “Throughput Comparison”，Fig. 3。
   - DeltaNet 在 head dim 上的扩展性弱于 GLA：状态到状态的依赖要求在 kernel 内对 head 维“边缘化”，训练速度落后于 GLA。[文献] DeltaNet §5.3。
2. **按 FLOPs 看，短序列下 SSM/线性层和 MLP 的量级相当，attention 较小**。Marconi 给出每层 FLOPs：Attention 8LD² + 4L²D，MLP 16LD²，SSM 12LD² + 16LDN + 10L；并指出在 7B 混合模型中，短序列时 attention 层的 FLOPs 少于 SSM 层和 MLP 层，长序列时二次项才占主导。[文献] Marconi App. A，Table 1，Fig. 14。
3. **在大模型推理中，GDN 算子本身只占 TTFT 的一小部分**。FlashQLA 在 Qwen3.8-2.4T-A95B、32K 上下文、TP8 下把 GDN 算子前向从 2.309 ms 降到 0.711 ms（3.25×），但整模型 TTFT 只下降约 5 %，原因是“GDN 计算在 TTFT 中占比较小”。[文献] FlashQLA §7.2，Table 1。

### 2.2 文献给出的重算（前缀复用）成本

- **混合模型的状态是就地更新的，不能回退到任意前缀**，只能精确命中保存过状态的位置。这迫使系统在细粒度 checkpoint（如每 256 token）和内存之间取舍。[文献] Marconi §1。
- **细粒度 checkpoint 的代价**：block size 32 时，25.0 % 的 token block 的 KV 被后续请求复用，而 SSM 状态只有 0.4 % 被复用（相差 65.3×）；block size 128 时复用率 3.3 %。7B 混合模型一个 10K token 序列按 block size 16 存状态要 17.4 GB，是同规模 Transformer 的 3.3×。[文献] Marconi §3，Fig. 3。
- **复用的收益**：Marconi 相对 vLLM / SGLang 扩展版的 token 命中率提升最高 34.4×，P95 TTFT 降低 36.1–71.1 %（103.3–617.0 ms）。[文献] Marconi 摘要、§1。
- **工程系统的做法**：
  - Jenga 对 Mamba 层每 512 token 存一次状态，只能命中 512 的整数倍前缀。[文献] Jenga §5.3。
  - vLLM 把 Mamba 状态缓存在 block 边界，前缀命中只能从 block 边界恢复；`--enable-mamba-shared-prefix-checkpoint` 额外在共享前缀分叉点存 checkpoint；多轮对话中较旧（t−2 及更早）的 Mamba 状态被降级优先淘汰。[文献] vLLM `automatic_prefix_caching.md` “Hybrid Mamba models”，`hybrid_kv_cache_manager.md` “Case 3”。
  - SGLang 的 radix tree 有专门的 Mamba 组件：每个叶子单槽状态、每条根路径上缓存状态数有上限、可按“从最近较浅状态重算 prefill 的成本”给状态排序淘汰。[代码] SGLang `mamba.rs` 注释。

### 2.3 Q1 回答

- **文献层面**：在 1k–8k，GDN 层不是“比 attention 便宜的层”。交叉点约在 2K（SSD Fig. 10），且 GDN 比 Mamba2 更慢（GDN Fig. 3）。在短序列下，全模型成本由 MLP / 投影 GEMM 主导（SSD §9.3，Marconi Fig. 14）。线性注意力的结构性优势是常数大小的状态，不是短序列下的 FLOPs。
- **重算本身是不是瓶颈**：在服务系统文献里，重算之所以被当成问题，是因为它与 prefill 长度成正比、且混合模型无法部分命中（Marconi §1/§3）。复用收益可达数百 ms 的 TTFT（Marconi）。
- **本场景的判断** [推断]：
  1. 70 % 的重算来自相机帧滑窗**改变了前缀**。对任何因果模型，第一个被改动的 token 之后，所有层（包括 16 层 full attention 的 KV 和全部 MLP）都必须重算；这不是 GDN 特有的问题。GDN 额外带来的限制只有两点：状态不能回退到任意前缀（只能在 checkpoint 处命中），以及无法像 KV 那样做部分 token 驱逐。
  2. 因此，重算浪费的是**整个 prefill**（GEMM 约占大头），而 GDN kernel 优化最多只动 28 % 的时间。两条杠杆的作用面不同：减少重算作用于全部 581 ms 中可复用的部分；GDN kernel 优化作用于约 163 ms。
  3. GDN 的“旧 token 丢不掉”在数值上部分被门控衰减缓解：FlashQLA 在 32K 序列上测得 Qwen3.8-27B 有 66.9 % 的头衰减窗口 < 8K token（阈值 e⁻¹⁰），且衰减窗口有头间稳定、随输入变化的特征。[文献] FlashQLA §3.1，Fig. 1–2。但约 1K 的窗口内有多少头能“自然遗忘”，原文正文没有给出数字，需要在本模型上实测；即使近似成立，下游层的输入仍然变了，只能做近似复用，不能做精确复用。

---

## 3. Q2：状态 / chunk 状态的存放位置与方式能否减少 DRAM 读取

### 3.1 文献中的机制与数字

| 机制 | 内容 | 证据 |
|---|---|---|
| **IO-aware 分析框架** | 标准 attention 的 HBM 访问量对 N 是二次的；FlashAttention 为 Θ(N²d²M⁻¹)，且不存在对所有 SRAM 大小都更优的精确算法。GPT-2 medium（N=1024）上 HBM 读写 40.3 GB → 4.4 GB，运行时间 41.7 → 7.3 ms。块越大 HBM 访问越少、越快，“到某一点为止”（之后转为算力受限）。 | [文献] FA §3.2 Theorem 2，Fig. 2 左、中 |
| **不物化 chunk 状态** | FlashLinearAttention 无物化版本：按 n 顺序计算 O[n]，S[n] 留在 SRAM，内存效率高，但只在 batch/head/head-dim 上并行，没有序列维并行。 | [文献] GLA §3.3，Alg. 1，Fig. 1(a) |
| **物化 chunk 状态** | 物化版本：先做块间递归，把所有 S[n] 写到 HBM，再并行算所有 chunk 的 O[n]。并行度更好，内存多约 10–20 %；训练时反向重算状态。 | [文献] GLA §3.3，Fig. 1(b–c) |
| **一次加载、片上复用** | Q[n] 加载到 SRAM 后同时算 Q[n]S 和 (Q[n]K[n]ᵀ⊙M)V[n]，避免重复加载。 | [文献] GLA §3.3 |
| **Lightning Attention-2** | 块内用传统注意力、块间用 kernel trick；KV 状态在块循环中留在 SRAM，块内外输出在 SRAM 中相加后才写回 HBM。GLA 认为它等价于 FlashLinearAttention 的无物化版本。 | [文献] LA2 §3 Alg. 1；GLA App. A |
| **WY 表示避免逐步物化** | DeltaNet 用 WY 表示，不必物化每个时刻的 d×d 状态（否则 I/O 很高）；chunkwise + tensor core 相对递归形式的加速随 L 与 d_head 增大而增大（Fig. 1 中 d_head=256、L=16K 时接近图中纵轴上限约 30×，数值为读图估计）。 | [文献] DeltaNet §1，§3.3，Fig. 1 |
| **只算末状态** | SSD 的 state-passing 模式可以跳过中间隐状态，直接算一个子问题的末状态并传给下一段；这是线性时间但串行。 | [文献] SSD App. B.3.2 |
| **融合状态传播与输出** | FlashQLA 前向：块内运算（KKᵀ + 扩展 WY 三角求解）融合成一个 chunk 级 grid 的 kernel；边界状态就绪后，“递归状态传播与输出计算融合为一个 kernel”，以减少中间物化与 kernel 启动。另做代数化简（把门控因子移出三角求逆）与手工 warp specialization。 | [文献] FlashQLA §6.1–6.3 |
| **融合的实测收益** | 单 GPU，H=16、1M token：只用 kernel 优化（不开 CP）比 FLA 快 1.45×；加 intra-card CP 2.81×；加 decay-aware 准备 3.67×。H200 上 8K–32K 前向 1.7–3.1×，TP 越高（每卡头越少）、序列越长，加速越大。 | [文献] FlashQLA Fig. 10，§7.4，§7.2，Fig. 5 |
| **序列维切分（intra-card CP）** | 把长序列按 chunk 边界切成子序列，先做 pre-scan 得到每段的仿射状态变换，再合并得到各段初始状态，然后各段独立运行。fla 的 `compute_subseq_len`：序列 < 8 个 chunk 不切；目标切分数 `max(4, num_sms // (2 × num_heads))`；最小子序列 128 个 chunk（即 8192 token，C=64）。 | [代码] fla `ops/common/intracard_cp.py:8-13, 132-160`；[文献] FlashQLA §5 |
| **前缀复用的 checkpoint 间隔** | 每 256 token、每 512 token、block 边界、共享前缀分叉点；更密的 checkpoint 带来更多稀疏命中的大条目和缓存抖动，Marconi 只接纳“分叉点”和“最后解码 token”两类状态。 | [文献] Marconi §1、§3–4；Jenga §5.3；vLLM 文档 |
| **按“每字节节省的 FLOPs”淘汰** | KV 条目大小与节省的计算成正比，SSM 状态大小固定；用 FLOP efficiency = 节省的 FLOPs / 状态字节，与 recency 加权作为淘汰分数。 | [文献] Marconi §4.2，Eq. 2，App. A Table 1 |

### 3.2 chunk 大小的取舍（文献 + 推断）

- C 越大：物化的 h 个数 T/C 越少（h 流量 ∝ T/C），串行步数 T/C 越少；块内并行形式的 FLOPs ∝ C²（每 chunk C²d）。C=1 退化为递归形式，C=L 退化为并行形式。[文献] GLA §3.2（C 是插值参数），SSD §6（块大小 Q 的分解与 N=P=Q 时的总成本）。
- FA Fig. 2 中间图的同类现象：块变大时 HBM 访问下降、运行时间下降，直到转为算力受限。[文献] FA Fig. 2。
- 对本机 [推断]：T=1016、C=64 时 NT=16；C=128 时 NT=8，h 流量与串行步数减半，块内 matmul 变为 128×128。是否更快取决于 tril solve（C×C 下三角）和 SMEM 占用，没有文献直接覆盖 SM110，需要实测。

### 3.3 套到本机的字节账 [推断]

假设 h_v=48、d_k=d_v=128、bf16 存储（h_v 由 96 个线程块 / 2 个 V 块反推）：

- 单层 GDN 状态：48 × 128 × 128 × 2 B ≈ 1.57 MB（fp32 为 3.1 MB）；48 层合计 75 MB（fp32 151 MB）。
- chunk_h 物化的 h：每层 NT × 1.57 MB = 16 × 1.57 ≈ 25 MB；48 层写 1.2 GB，chunk_o 再读 1.2 GB，合计约 2.4 GB（若 h 为 fp32 则约 4.8 GB）。
- v_new（T × 48 × 128 × 2 B ≈ 12.5 MB/层）：写一次、读一次，48 层约 1.2 GB。
- chunk_h 的“理想”单层流量约为：读 k（约 4 MB，16 个 QK 头）、w、u（各约 12.5 MB），写 h（25 MB）、v_new（12.5 MB），约 67 MB。实测 6.1 GB / 48 ≈ 127 MB/层，约为理想的 1.9×。可能原因：两个 V 块各自重读整份 k 与 w，或 h / 累加器为 fp32。需要用 ncu 的 `lts__t_sectors_aperture_sysmem*` 按 kernel 拆读写来确认。
- 整个 GDN 层若完全融合（只读 conv 前的 qkv 混合输入约 20 KB/token、g/β，只写 o 约 12 KB/token），必需流量约 32 KB/token/层 → 1016 × 48 × 32 KB ≈ 1.6 GB，在约 250 GB/s 下约 6.4 ms。实测约 17 GB，约为该下界的 10×；GDN 部分实测约 163 ms，平均约 104 GB/s。
- 单层中间量（w、u、A、v_new、h 合计 ≥ 75 MB）超过 32 MB L2，所以在当前多 kernel 划分下，即使相邻 kernel 立即消费，也有大部分会落到 DRAM；融合后，单层每个 CTA 的工作集是 KB 量级，可以留在 SMEM/寄存器。
- 计算下界：每 token 每头约 6·d_k·d_v + 2·C·(d_k+d_v) ≈ 1.3×10⁵ FLOP（乘加记 1），总量约 0.3–0.6 TFLOP；在 BF16 tensor core 上是毫秒级（Thor BF16 峰值未测）。结论：GDN 部分距离带宽与算力的双重下界都有一个数量级的距离，差距来自 kernel 结构（物化、多次读写、串行 chunk 链），而不是硬件上限。

### 3.4 Q2 回答

- **是的，文献明确表明存放位置决定 DRAM 流量**。无物化（状态留在 SRAM，顺序扫 chunk）的流量最少（GLA Alg. 1 无物化版，LA2 Alg. 1），代价是失去序列维并行；物化版本换取并行度，代价是多写读 T/C 份 d×d 状态（GLA §3.3）。融合“状态传播 + 输出”是两者的折中，FlashQLA 正是这样做，并单独测得 kernel 优化带来 1.45×（1M token），8–32K 前向 1.7–3.1×。
- **对本机**：在 1K token 下，fla 的 intra-card CP 不会启用（最小子序列 8192 token），而 96 个线程块已经多于 20 个 SM，序列维并行度不是首要问题 [代码 + 推断]。因此物化版本的“换并行度”在本机收益很小，而它的 h / v_new 流量（约 3.6 GB，约占 GDN 流量的 1/5）是可以去掉的。
- **缓存命中层面**：前缀复用的“命中”是 checkpoint 位置的命中，不是硬件 cache；文献的答案是把 checkpoint 放在会被复用的边界（共享前缀末尾、上一轮末尾），而不是均匀加密（Marconi §3–4）。

---

## 4. Q3：统一内存 SoC 上 L2 / 系统级缓存与状态驻留

- **Thor 参数**：20 SM，L2 32 MB，统一内存约 125.7 GB；集成 GPU 上 ncu 的 `dram__*` 指标为 n/a，DRAM 流量要从 L2 的 system-memory 计数器（`lts__t_sectors_aperture_sysmem*`、`lts__d_sectors_fill_sysmem`）读，DRAM 天花板取实测拷贝带宽 252–255 GB/s。[本仓库] `docs/hyvla05_thor_sm110.md:170`，`PROJECT.md`。
- **L2 持久化 API**：CC ≥ 8.0 可以划出一部分 L2 作为“持久访问”预留区（示例取 `min(0.75 × l2CacheSize, persistingL2CacheMaxSize)`）；用 access policy window（base_ptr、num_bytes、hitRatio、hitProp/missProp）把一段连续地址标为持久，可以设在 stream 上，也可以设在 **CUDA Graph 的 kernel 节点**上；MIG 下不可用，MPS 下只能在启动时设定比例。[文献] CUDA Programming Guide §4.15.1–4.15.2。
- **能放下什么** [推断]：48 层 GDN 末状态 75 MB（bf16）/ 151 MB（fp32）放不进 32 MB L2；单层状态 1.6–3.1 MB 可以；单层物化 h（25 MB）勉强能放下但会挤占 GEMM 权重流。27B FP4 权重约 14 GB 逐层流过 L2，任何预留都会减少 GEMM 可用的 L2；在与 VLA/WAM 共置时，预留还会影响另一个进程。
- **系统级缓存（SLC）**：本次读到的来源里没有 Thor 在 GPU L2 之外是否有 SoC 级缓存、容量多大、GPU 能否使用的公开说明；这一点未找到证据，不作结论。
- **没有找到的文献**：没有找到在 Jetson/统一内存 SoC 上，对线性注意力状态做 L2 持久化并报告字节或加速比的论文。L2 驻留这条在文献层面属于“机制存在、无线性注意力实测”。

---

## 5. 对本场景最有希望的系统级杠杆（按预期收益排序）

| # | 杠杆 | 机制 | 预期效果 [推断] | 证据强度 |
|---|---|---|---|---|
| 1 | **前缀布局 + 稳定前缀末尾的状态 checkpoint** | 把不变的部分（系统提示、任务指令、文本历史）放在前面、滑动帧放在最后；在稳定前缀末尾保存 48 层 GDN 状态（约 75–151 MB）+ conv 状态 + 16 层 full attention 的 KV；下次调用从这里续算。这是 Marconi 的“纯输入共享前缀”和 vLLM 的共享前缀分叉点 checkpoint。 | 节省比例 = 稳定前缀 token / 总 token，作用于整个 prefill（含 GEMM），不只是 GDN。帧本身仍需每次重算；如果 70 % 的重算主要就是帧 token，收益上限就是非帧部分。改变帧在 prompt 中的位置可能影响 planner 的输出，需要另行验证。 | 强（精确复用，机制成熟：Marconi §3–4，Jenga §5.3，vLLM 文档）；收益大小取决于本场景 prompt 构成，需测 |
| 2 | **融合 chunk_h + chunk_o（不物化 h / v_new）** | 每个线程块顺序扫 chunk，状态留在寄存器/SMEM，当场算 O[n]；即 GLA 无物化版、LA2、FlashQLA “状态传播 + 输出融合”。 | 去掉约 2.4 GB h 读写 + 约 1.2 GB v_new 读写（约占 GDN 17 GB 的 20 %）和一次 kernel 边界；chunk_h + output_o 当前合计 82 ms，若流量降到约 1/2，在带宽受限前提下可望减少约 30–40 ms。 | 中：机制有多篇支持，FlashQLA kernel 优化单独 1.45×、8–32K 下 1.7–3.1×；但都在 ≥8K、H200/GB200，FlashQLA 不支持 SM110（仅 SM90/100/103/120/121），1K 长度与 Thor 无直接数据 |
| 3 | **把 causal_conv1d 与块内准备（KKᵀ、tril solve、WY）融合为一个 chunk 级 kernel** | FlashQLA 把 KKᵀ 与扩展 WY 三角求解融合为一个 chunk 级 kernel；再把 conv1d 放进同一 kernel，可省去 conv 输出 q/k/v 的写回与重读。本仓库已有从 conv 输出直接进入 chunk 计算的 GDN kernel 路线（`qwen36_gdn_chunk_from_conv_smem_*`，由环境变量控制）。 | conv1d 当前 2.0 GB / 36 ms、仅 56 GB/s；融合可省约 2 GB 写读，并去掉一个低带宽 kernel；量级上与杠杆 2 相当。 | 中偏弱：KKᵀ + solve 融合有文献（FlashQLA §6.2），conv 融合是推断 |
| 4 | **chunk 大小 64 → 128 的扫描** | h 个数与串行步数减半，块内 matmul 变大（C² 增长）。 | 在未融合时直接减少约一半 h 流量（约 1.2 GB）并缩短串行链；融合后收益主要来自串行步数。可能被 tril solve 与 SMEM 限制抵消。 | 弱到中：GLA §3.2 / SSD §6 给出取舍，FA Fig. 2 给出同类曲线；没有 GDN 在 SM110 上的数据 |
| 5 | **L2 持久化窗口（CUDA Graph kernel 节点属性）** | 对跨 kernel 复用的小对象（单层状态、融合后剩余的中间量）设 access policy window。 | 在完成 2/3 之前收益有限（单层中间量 ≥ 75 MB > 32 MB L2）；之后剩余的跨 kernel 中间量较小，可能有小幅收益；同时会挤占 GEMM 权重流的 L2，共置时还影响另一进程。 | 弱：只有 API 文档（CUDA §4.15），无线性注意力实测 |

不推荐作为本场景主杠杆的方向：

- **intra-card CP / 序列维切分**：fla 在 < 8192 token 时不切分，Thor 上 96 个线程块已多于 20 个 SM。[代码] fla `intracard_cp.py`；FlashQLA 的收益集中在“每卡头数少、序列长”的设置（§7.2）。
- **均匀加密的状态 checkpoint**（如每 256 token）：在前缀从头部改变的滑窗场景下命中不到；Marconi 测得细粒度 SSM checkpoint 复用率仅 0.4–3.3 %（§3，Fig. 3）。
- **基于衰减窗口的近似状态复用**：FlashQLA 的衰减统计（Qwen3.8-27B 66.9 % 的头 < 8K）支持“旧 token 对部分头影响很小”，但 1K 窗口下的比例和对 planner 输出的影响都未知，且下游层输入已变，属于近似方法，需要单独验证。

---

## 6. 建议的下一步测量（每项一个可观测量）

1. 按 kernel 拆读 / 写字节（`lts__t_sectors_aperture_sysmem_op_read/write`），核对 chunk_h 的 127 MB/层与 67 MB 理想值之间的差额来自哪里（V 块重读、fp32、还是 A/w/u 额外读）。
2. 统计 70 % 重算 token 中帧 token 与非帧 token 的构成，给出杠杆 1 的节省上限。
3. 在 Thor 上对一层 GDN 做“无物化 chunk_h + chunk_o 融合”原型，记录单层延迟、DRAM 字节、与现路径的数值误差（输出和末状态的相对 L2）。
4. 同一层扫描 C ∈ {64, 128}，记录延迟和字节。
