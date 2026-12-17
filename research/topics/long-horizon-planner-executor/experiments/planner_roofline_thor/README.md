# 规划器 prefill 与 decode 在 Thor 上的 roofline

Qwen3.8-27B（NVFP4）规划器单次调用的 prefill 与 decode，按 kernel 类别对照 Jetson AGX Thor 实测的带宽与算力上限，
找出离上限最远、可以只改实现（输出不变）来缩短的部分，实现并对比。

交付四项：

1. profiling 结果：每类 kernel 的耗时、计算量、DRAM 读写量；
2. 关键部分的 roofline 图与分析：每类 kernel 在 roofline 上的位置、离上限多远、可省多少 ms；
3. 优化方式与取舍：候选方法、预计收益、代价与风险，选出要做的；
4. 优化前后对比：kernel、prefill / decode、L、指令滞后 p99、共置时执行器 tick。

## 总结

| 场景（单独运行，第 10 次调用） | 耗时 ms | 硬件下限 ms | 余量 ms | 最大的三项余量 |
|---|---|---|---|---|
| prefill，8 张最近帧（1016 token） | 581 | 318 | 236 | 线性注意力 91、MLP 激活与量化 56、全注意力 52 |
| prefill，32 张最近帧（4004 token） | 2319 | 1285 | 1024 | 线性注意力 375、全注意力 323、MLP 激活与量化 212 |
| decode，8 张最近帧（14 token） | 560 | 319 | 242 | FP4 GEMM 216（带宽利用 56 %） |

- prefill 的 FP4 GEMM 已在该 kernel 实测上限的 90–96 %；余量都在 GEMM 以外的 kernel 和 decode 的权重读取上。
- 三处实现问题：decode 小 M GEMM 只用到 56 % 带宽（lm_head 39 %）；prefill 全注意力用的是 decode kernel（XQA），
  32 张时余量 304 ms；GDN 分块里的块矩阵乘走 FP32 SIMT。
- 优化顺序（第 4 阶段）：A decode GEMM 配置 → C prefill FMHA → E 因果卷积 → D SwiGLU 融进 GEMM → B 草稿缩词表；
  预计 8 张每次调用合计省约 250–300 ms（L 约 1.2 s），32 张时 prefill 的 C、E、D 合计省约 500 ms。

## 实验说明

1. **为什么做，和主线的关系**：主线是"一块 Thor 上同时跑规划器和执行器，执行器零超时下最小化指令滞后"。部署配置下
   指令滞后由规划器单次调用耗时 L 的序列决定（`../robocerebra_replay/README.md`"上下文预算的估计"），L 的 53 % 是
   prefill、40 % 是 decode（8 张最近帧、共置，第十一轮）。第十三轮 nsys 只给出每类 kernel 的耗时，不知道每类是受带宽
   还是受算力限制、离上限多远，因此无法判断该优化哪一类、能省多少。本项目补上这一步，只做不改变输出的系统层优化。

2. **指标与判读**：
   - 上限：Thor 实测 DRAM 带宽（GB/s）；FP4 tensor core、BF16 tensor core 的实测峰值（TFLOPS）。各测 5 次取中位。
   - 每个 kernel：耗时（nsys，不剖析时的墙钟，取第 10–14 次调用平均）；DRAM 读写字节（ncu，L2 系统内存扇区计数）；
     计算量（FLOP，由形状解析计算，ncu 的 tensor 指令数作交叉检查）；算术强度 = FLOP / 字节；达到的带宽与算力占上限
     的比例；可省时间 = 实测耗时 − max(字节 / 带宽上限, FLOP / 算力上限)。
   - 场景：8 张最近帧（部署配置）与 32 张最近帧的 prefill；8 张时 decode 的一次 verify 前向。
   - 端到端：prefill p50、decode p50、L p50 / p99、模拟指令滞后 p99、共置时执行器 tick p50 / p99。

   | 结果 | 说明什么 | 下一步 |
   |---|---|---|
   | 访存型 kernel（MLP 激活与量化、因果卷积、归一化、逐元素）达到的带宽远低于实测上限，合计可省 ≥ 100 ms | prefill 有不改输出的实现空间，且集中在访存 | 融合进相邻 GEMM 的 prologue / epilogue，或重写为满带宽的 kernel |
   | 线性注意力的 `chunk_h` / `output_o` 两个上限都远未达到 | 受单请求小 M 的并行度限制，不是硬件上限 | 改分块并行方式（更多头 × 块的并行、块大小）|
   | FP4 GEMM 已接近算力或带宽上限 | 最大的一块已到顶，prefill 只能靠减少 token | 优化只做其余类别；结论写入取舍分析 |
   | decode 每次前向接近"读一遍权重"的带宽下限 | decode 已到硬件上限，只能靠每次前向多接受 token | 优化转向 MTP 接受长度 |
   | 所有类别都接近上限（可省合计 < 5 % 的 prefill）| 推翻假设：实现层没有明显空间 | 停在交付 1、2，系统层工作转向共置调度 |

3. **已有工作**：
   - 第十三轮 nsys 分解（`../robocerebra_replay/README.md`）：8 张单独 prefill 553 ms，线性注意力 164、FP4 GEMM 147、
     MLP 激活与量化 96、全注意力 68 ms；decode 每次 verify 前向约 87 ms，82 % 是 FP4 GEMM。
   - `../prefill_breakdown_short/`：合成文本 1k / 2k 的 prefill 类别占比，与图像提示相同。
   - `../gdn_wy_thor/`：线性注意力 WY 分块在 Thor 上数值与 5090 一致；整段 prefill 的 logits 对逐层微小差别极敏感，
     判断换 kernel 是否可用要看逐层输出与决策，不看 logits。
   - `docs/groot_n16_thor_sm110.md` §6.1：Thor 实测拷贝带宽 252–255 GB/s（标称约 273 GB/s），GPC 1575 MHz；GR00T
     的 FP4 GEMM 在 L2 冷时为 170–239 GB/s，已带宽受限。这是不同模型、M = 51 的结果，本项目 prefill 的 M 约为 1k，
     不能直接沿用为结论，只作参照。
   - 未见在 Thor 上对混合线性注意力大模型做 roofline 的公开工作（未系统检索）。

4. **设置**：
   - 机器：Jetson AGX Thor（`thor`），共享，所有 GPU 任务经 `$RCR_LOCK`；不锁频（共享机器规则），每次记录
     `jetson_clock_state` 与 GPU 是否空闲。
   - 模型与前端：HF 官方 Qwen3.8-27B NVFP4（`PLANNER_CKPT`），官方 FP8 MTP 头；`Qwen36VlTorchFrontendThor`。
   - 负载：回放 Memory_Exploration/case1 的部署配置（MPS + 低优先级 + 回答前缀，前缀 KV 复用、最近帧网格对齐），
     规划器单独运行；剖析第 10 次调用（前缀命中、记忆非空的典型调用），8 张与 32 张最近帧各一。
   - 计时与计数分开：耗时取 nsys（ncu 会串行化并重放 kernel，耗时不可用）；字节与指令数取 ncu。
   - 对照：优化前的同一 commit、同一会话。共置下的干扰沿用第十三轮"共置使 prefill 各类别慢 10–35 %"的 nsys 结果，
     交付 4 再测一次共置。

5. **代价与停止条件**：
   - 机时：上限微基准约 15 分钟；ncu 两个场景各一次调用，按限定的指标集约 30–60 分钟（ncu 每个 kernel 重放多遍）；
     全部经 GPU 锁，在 Thor 空闲时排队。
   - 停下报告：ncu 拿不到可用的 DRAM 字节计数（L2 系统内存扇区计数与解析估算相差 > 2 倍且无法解释）；实测上限与
     已有记录（252–255 GB/s）相差 > 15 %；某类 kernel 的解析 FLOP 与 ncu 指令数对不上。
   - 优化的实现文件在交付 3 选定方法后才能确定，届时回到 `plan.md` 补第二部分计划。

6. **结果**（交付 1–3，2026-12-10）：
   - 8 张最近帧单独运行：prefill 581 ms 的下限 318 ms，decode 560 ms 的下限 319 ms；32 张 prefill 2319 ms 的下限
     1285 ms。各场景都有 40–44 % 不是硬件上限造成的。
   - 对照预设判读：
     - "访存型 kernel 合计可省 ≥ 100 ms"：成立。8 张 MLP 激活与量化、因果卷积、归一化合计余量约 93 ms，加上 GDN 的
       搬运型 kernel 超过 100 ms；32 张约 360 ms。
     - "`chunk_h` / `output_o` 两个上限都远未达到"：部分成立。二者在 125–143 GB/s，离带宽线约一半，活跃 warp
       15–32 %。
     - "FP4 GEMM 已接近上限"：prefill 成立（实测上限的 90–96 %），但该上限只有标称的 35 %（ISSUE-123）；decode
       不成立，只到带宽的 56 %（ISSUE-124）。
     - "decode 接近读一遍权重的带宽下限"：不成立，余量 216 ms。字节数与"读一遍权重"一致（69.2 GB），慢在带宽利用率。
     - "所有类别都接近上限"：被推翻。
   - 预设之外：prefill 全注意力走的是 decode 用的 XQA kernel，32 张时余量 304 ms（ISSUE-125）；MTP 草稿每步读一遍
     lm_head，一次调用 12 次共 89 ms。
   - 下一步：交付 4 按 A → C → E → D → B 实现与对比（第 4 阶段）。

## 第 1 阶段：Thor 上限

2026-12-10，`run_ceilings.sh`，MAXN，GPC 1575 MHz / NVD 1692 MHz（DVFS 下 min = max = cur），GPU 空闲，20 个 SM。
每项 5 次，每次 10 次连续 launch 取平均（`results/ceilings.json`）。

| 上限 | 实测（中位） | 形状 | 说明 |
|---|---|---|---|
| DRAM 读 | 248 GB/s | 1 GiB bf16 求和 | roofline 的带宽线；已有记录 252–255 GB/s（`docs/groot_n16_thor_sm110.md` §6.1），差 2–3 % |
| DRAM 拷贝 | 231 GB/s | 1 GiB bf16（`copy_`，走 cudaMemcpy） | 读写各一遍 |
| FP4 GEMM | 359 TFLOPS | M=4096 N=17408 K=5120 | 规划器 prefill 用的 `fp4_w4a16_gemm_sm120_bf16out`，扫 11 个形状的最高值 |
| BF16 GEMM | 98 TFLOPS | M=1024 N=17408 K=5120 | `torch.matmul`（cuBLAS） |
| FP32 SIMT | 8.1 TFLOPS | — | 计算值：20 SM × 128 lane × 2 × 1.575 GHz |
| FP4 标称稠密 | 1035 TFLOPS | — | 标称 2070 TFLOPS（稀疏）的一半，图中作虚线 |

FP4 GEMM 各形状（TFLOPS）：

| M | N=10240 K=5120 | N=17408 K=5120 | N=5120 K=17408 | N=5120 K=6144 |
|---|---|---|---|---|
| 1024 | 337 | 341 | 346 | 344 |
| 4096 | 358 | 359 | **75** | 356 |

方阵 2048³ 308、4096³ 348、8192³ **74** TFLOPS。

- 规划器 prefill 的 GEMM 形状在 1k 行时已达该 kernel 上限的 94–96 %。
- 该 kernel 只达到标称稠密峰值的约 35 %。差距来自 kernel 本身还是标称值的口径，未查。
- M=4096、K=17408（MLP down 在约 4k 行时的形状）与 8192³ 掉到约 75 TFLOPS，是其余形状的约五分之一。prefill 按块送入
  时每块的行数决定是否碰到这一形状，第 2 阶段用 32 张的实际 kernel 核对。

## 第 2 阶段方法：ncu 计数在 Thor 上的校准

Thor 的统一内存不提供 `dram__*` 计数。用已知读写量与计算量的 kernel 校准替代计数（`ncu_validate.py`）：

| 计数 | 已知值 | ncu 读数 | 用法 |
|---|---|---|---|
| `lts__d_sectors_fill_sysmem` × 32 B（DRAM 读） | quantize 输入 178.3 MB；FP4 GEMM 操作数约 51 MB | 178.4 MB；53.2 MB | DRAM 读 |
| `lts__t_sectors_op_write` × 32 B（写） | FP4 GEMM 输出 35.7 MB | 35.8 MB | DRAM 写；窄位宽写入偏高（quantize 写出约 50 MB，读数 89 MB），作上界 |
| `sm__ops_path_tensor_src_fp4_dst_fp32` | 2MNK = 182.5 GFLOP | 182.5 GFLOP | FP4 tensor 运算量 |
| `sm__ops_path_tensor_src_bf16_dst_fp32` | 137.4 GFLOP | 138.5 GFLOP | BF16 tensor 运算量 |

ncu 每个 kernel 重放多遍：全部 15 个计数需 13 遍，一次调用（ViT 1624、prefill 1664、decode 6543 个 kernel，第十三轮）
要占 GPU 数小时，已停止。改为保留 9 个计数（5 遍），每个阶段只剖析前 420 个 kernel（约 16 层，含 4 层全注意力，每种
kernel 都出现）。

nsys 与 ncu 按（阶段，kernel 名，grid）对应：ncu 给出每个（名，grid）单次 launch 的计数，乘以 nsys 记录的整次调用中
该（名，grid）的 launch 数。同一个 FP4 GEMM kernel 跑所有权重矩阵（decode 时 18 MB 的投影到 715 MB 的 lm_head），只按
kernel 名取平均会被 420 个样本里的形状比例带偏：decode 按名平均得到 86.9 GB，按 grid 求和为 69.2 GB，与解析值
（4 次 verify × 13.6 GB 主干 + 16 次 lm_head × 0.715 GB + MTP 层 ≈ 69 GB）一致。nsys 与 ncu 是回放的两次运行，记忆
选择与时序有关，提示可差几个 token（8 张时 1016 与 1014 行），grid 各维相差 ≤ 1 % 视为同一形状。没有对应 ncu grid 的
launch 计入 `uncovered_ms`（8 张 prefill 27 ms / 581 ms，主要是 420 个样本之外的 lm_head 与一次 cuBLAS 调用；decode
0.1 ms）。

FLOP 取 ncu 的 tensor 运算计数与 FFMA 指令数（上表已对 2MNK 校准），不逐 kernel 解析计算。tensor 运算按 MMA 实际
执行的行数计：decode 的 M 只有 4–5 行，MMA 按 128 行的 tile 执行，计数约为有效 FLOP 的 25 倍，所以 decode 的 FP4 GEMM
不画 roofline，改按权重形状看带宽（`gemm_shapes.py`）。

ncu 每次重放前清空 L2，字节数是 L2 冷的上界。decode 的 `gated_deltanet_recurrent_inout`（每层递推状态 48 × 128 × 128
fp32 = 3.1 MB）按此计数达到 403 GB/s，超过 DRAM 上限，说明实际运行时状态有一部分留在 L2；带宽超过上限的 kernel 不按
"余量"解读。

## 第 2 阶段：profiling 结果

8 张最近帧，Memory_Exploration/case1 第 10 次调用，规划器单独运行（`results/table_prefill_n8.json`、
`results/table_decode_n8.json`，原始捕获在 `results/raw/`）。

### prefill：581 ms，1016 个新 token（前缀 KV 复用后）

| 类别 | ms | DRAM GB | 达到 | 下限 ms | 余量 ms | 受限于 |
|---|---|---|---|---|---|---|
| FP4 GEMM | 169.6 | 23.2 | 324 TFLOPS（实测上限 90 %） | 138.0 | 15.0 | FP4 算力 |
| 线性注意力 | 164.9 | 17.2 | 104 GB/s | 73.5 | 91.4 | 带宽 / FP32 |
| MLP 激活与量化 | 100.1 | 11.0 | 110 GB/s | 44.2 | 55.6 | 带宽 |
| 全注意力 | 69.0 | 4.1 | 8.8 TFLOPS | 16.7 | 52.2 | 带宽 |
| 归一化 | 25.7 | 3.9 | 157 GB/s | 15.9 | 9.3 | 带宽 |
| BF16 自写 GEMM | 22.1 | 0.6 | 2.3 TFLOPS | 5.9 | 14.5 | FP32 SIMT |
| cuBLAS / 逐元素 | 29.7 | 6.0 | 270–283 GB/s | 24.1 | −2.3 | 带宽（已到顶） |
| 合计（含未覆盖 27 ms） | 581 | | | 318 | 236 | |

逐 kernel（前 13 个，占 92 %；图中只画有计算量的 kernel）：

| # | kernel | ms | 达到 | 下限 ms | 余量 ms | 说明 |
|---|---|---|---|---|---|---|
| 1 | FP4 GEMM | 169.6 | 324 TFLOPS | 138.0 | 15.0 | 16.6 ms 未覆盖（主要是 lm_head）；字节含 bf16 输出：gate_up 每次 100 MB 权重 + 71 MB 输出 |
| 2 | `kernel_mha`（全注意力） | 56.4 | 40 GB/s，10.7 TFLOPS | 9.2 | 47.2 | 活跃 warp 13 %；DRAM 2.3 GB，Q、K、V、O 本身约 0.2 GB |
| 3 | `silu_mul_merged_to_nvfp4` | 47.3 | 90 GB/s | 17.1 | 30.3 | 读 gate_up 的 bf16 输出，写 FP4 |
| 4 | `chunk_h`（GDN 分块状态） | 42.9 | 143 GB/s | 24.7 | 18.2 | 活跃 warp 15 % |
| 5 | `output_o`（GDN 输出） | 39.4 | 125 GB/s | 19.8 | 19.6 | |
| 6 | `causal_conv1d` 分块 | 35.9 | 56 GB/s | 8.1 | 27.8 | 带宽 23 % |
| 7 | `quantize_bf16_to_nvfp4` | 28.9 | 111 GB/s | 12.8 | 15.8 | 167 次 |
| 8 | `solve_tril_b64`（WY 求逆） | 21.6 | 2.3 TFLOPS FP32 | 6.1 | 15.5 | FP32 SIMT |
| 9 | `bf16_matmul_ab96` | 20.5 | 2.3 TFLOPS FP32 | 5.9 | 14.5 | bf16 输入却走 FP32 SIMT，不走 tensor core |
| 10 | `pack_recompute_rhs_row` | 17.8 | 114 GB/s | 8.1 | 9.7 | 纯搬运 |
| 11–13 | 三种 rms_norm | 38.3 | 139–165 GB/s | 23.0 | 14.8 | |

![prefill roofline](results/roofline_prefill_n8.svg)

### prefill，32 张最近帧：2319 ms，4004 个新 token，分两块（2048 + 1956 行）

两块各用一次 ncu 捕获（`run_ncu.sh` 第二次跳过前 1625 个 kernel），合并后未覆盖 9.5 ms
（`results/table_prefill_n32.json`）。下限 1285 ms，余量 1024 ms（44 %），比例与 8 张相同，但构成变了：

| 类别 | 8 张 ms | 32 张 ms | 倍数 | 32 张余量 ms |
|---|---|---|---|---|
| FP4 GEMM | 169.6 | 582.4 | 3.4 | 22.3（345 TFLOPS，上限 96 %） |
| 线性注意力 | 164.9 | 663.3 | 4.0 | 374.5 |
| 全注意力（`kernel_mha` + 其余） | 69.0 | 409.6 | 5.9 | 322.9 |
| MLP 激活与量化 | 100.1 | 387.8 | 3.9 | 212.0 |
| 归一化 | 25.7 | 104.7 | 4.1 | 41.7 |
| BF16 自写 GEMM | 22.1 | 80.5 | 3.6 | 55.9 |
| cuBLAS / 逐元素 | 29.7 | 90.5 | 3.0 | −5.3 |

- 新 token 是 8 张的 3.9 倍。线性部分（GEMM、逐元素、GDN）随 token 数线性增长；全注意力增长 5.9 倍，第二块的
  1956 个 query 要看约 4k 的 KV。
- `kernel_mha` 360.8 ms，15.5 TFLOPS，活跃 warp 15 %，下限 56.7 ms（按 FP8 / BF16 tensor 运算量），余量 304 ms，
  是 32 张时单个 kernel 最大的余量。
- FP4 GEMM 在 2048 行的块上达到 345 TFLOPS；按块送入避开了第 1 阶段 M = 4096、K = 17408 的慢形状。

![prefill roofline 32](results/roofline_prefill_n32.svg)

### decode：560 ms，4 次 verify 前向 + 12 次 MTP 草稿，14 个输出 token

| 类别 | ms | DRAM GB | 达到 | 下限 ms | 余量 ms |
|---|---|---|---|---|---|
| FP4 GEMM | 494.6（88 %） | 69.2 | 140 GB/s（上限 56 %） | 278.8 | 215.8 |
| BF16 自写 GEMM / matvec | 22.0 | 1.5 | 67 GB/s | 5.9 | 16.1 |
| 线性注意力 | 18.8 | 7.6 | L2 冷上界超过上限 | — | — |
| MLP 激活与量化 | 15.6 | 0.3 | 21 GB/s | 1.3 | 14.3 |
| 其余 | 9.3 | | | 2.0 | 7.1 |

FP4 GEMM 按权重形状（`gemm_shapes.py`，`results/gemm_shapes_decode_n8.json`）：

| 权重 | grid | 每次 MB | 次数 | ms | 达到 GB/s | 余量 ms |
|---|---|---|---|---|---|---|
| MLP gate_up 34816×5120 | (1, 272) | 100.8 | 256 | 174.4 | 148 | 70.5 |
| lm_head 248320×5120 | (1, 970) | 725.1 | 16 | 119.4 | 97 | 72.7 |
| down / out_proj / o_proj（N = 5120） | (1, 40) | 34.2 | 536 | 117.4 | 156 | 43.7 |
| GDN in_proj qkv 10240×5120 | (1, 80) | 29.7 | 192 | 31.6 | 180 | 8.7 |
| GDN in_proj z 6144×5120 | (1, 48) | 17.9 | 192 | 20.9 | 164 | 7.1 |
| 注意力 q+gate 12288×5120 | (1, 96) | 35.6 | 76 | 15.1 | 179 | 4.2 |
| MTP MLP gate、up 17408×5120 | (1, 68) | 51.0 | 24 | 13.2 | 93 | 8.3 |
| 注意力 k、v 1024×5120 | (1, 8) | 3.1 | 152 | 2.5 | 185 | 0.6 |

![decode FP4 GEMM](results/gemm_shapes_decode_n8.svg)

- 每次 verify 前向读一遍主干权重（约 13.6 GB）和一遍 lm_head（0.7 GB）；每个 MTP 草稿步再读一遍 MTP 层和 lm_head。
  一次调用 16 次 lm_head 共 11.6 GB、119 ms，其中 12 次来自草稿。
- lm_head 与 MTP MLP 只达到 93–97 GB/s，其余形状 148–185 GB/s；同一 kernel 在这两个形状上效率低一半。

## 第 3 阶段：roofline 分析

8 张最近帧单独运行时，prefill 581 ms 的下限是 318 ms，decode 560 ms 的下限是 319 ms，两段合计有约 480 ms 不是硬件
上限造成的（L 约 1.2 s 的 40 %）。按 roofline 位置分三类：

1. **贴着算力上限**：prefill 的 FP4 GEMM（324 TFLOPS，实测上限的 90 %，余量 15 ms）。prefill 最大的一块已到这个
   kernel 的上限；剩下的问题是上限本身只有标称稠密峰值的 35 %（见下）。
2. **带宽受限但离带宽线远**：
   - decode 的 FP4 GEMM（140 GB/s，上限 56 %，余量 216 ms）。M 只有 4–5 行，GEMM 只是把权重读一遍，时间应由
     带宽决定。gate_up、down 等在 148–156 GB/s，lm_head 与 MTP MLP 只有 93–97 GB/s。
   - prefill 的逐元素与访存类 kernel：`silu_mul_merged_to_nvfp4` 90 GB/s、`causal_conv1d` 56 GB/s、
     `quantize_bf16_to_nvfp4` 111 GB/s、GDN 的 `chunk_h` / `output_o` / `pack_recompute` 114–143 GB/s。cuBLAS 与
     `add_out` 在同一次调用里达到 265–283 GB/s，说明这些 kernel 离带宽线远是实现问题，不是数据通路的限制。
3. **算法本身的位置合理，但用了错误的计算单元或错误的 kernel**：
   - `kernel_mha`（56 ms，下限 9 ms）：prefill 的全注意力走的是 FlashInfer XQA（`csrc/attention/flashinfer_xqa_src/
     mha.cu`），这是为 decode 与投机验证（每个 KV 头少量 query）写的 kernel。1016 个 query 时活跃 warp 13 %，按
     query 分块反复读 KV，DRAM 2.3 GB，而 Q、K、V、O 本身约 0.2 GB。
   - `bf16_matmul_ab96`（20.5 ms）与 `solve_tril_b64`（21.6 ms）走 FP32 SIMT（2.3 TFLOPS），GDN 分块里的 64 × 64
     块矩阵乘可以走 tensor core。

FP4 GEMM 的上限：实测 359 TFLOPS，标称稠密 1035。Thor 上用的已是 tcgen05 路径
（`csrc/gemm/fp4/cutlass_nvfp4_w4a16_gemm_sm100.cu`，128 × 128 × 256 单 SM tile，cluster 1 × 1），不是 sm120 的 warp
级 mma。已有记录：Thor 上 FP8 GEMM 约 240–270 TFLOPS、BF16 约 110 TFLOPS（`docs/chameleon_thor_sm110.md`、
`docs/hyvla05_thor_sm110.md`）。FP4 只有 FP8 的约 1.4 倍，标称比例是 2 倍。2-SM tile（256 行）与 cluster 2 × 1 未试过，
是否能提高上限需要一次 tile 扫描回答。

decode 的 MTP 草稿：12 次草稿步各读一遍 lm_head（0.7 GB）。草稿只决定提议哪些 token，verify 用完整 lm_head，草稿
用缩小的词表不改变输出，只可能改变接受长度。

## 第 4 阶段：优化方式与取舍

8 张与 32 张最近帧、单独运行、每次调用。"上界"是该部分的余量（耗时 − 下限），融合类方法（D）消掉整个 kernel，上界是它的全部耗时；"预计"按以下假设估：访存型 kernel 达到
200 GB/s（本次调用里 decode 最好的 GEMM 形状 185 GB/s、cuBLAS 265–283 GB/s），替换后的注意力 kernel 为下限的 2 倍。
L 约 1.2 s；指令滞后 p99 约为 L p50 + L p99，每次调用都省 ΔL 时指令滞后 p99 约省 2ΔL（交付 4 实测）。

| # | 方法 | 对象（8 张现耗时） | 8 张上界 ms | 8 张预计 ms | 32 张预计 ms | 输出 | 工作量 | 共置带宽 |
|---|---|---|---|---|---|---|---|---|
| A | decode 小 M 的 FP4 GEMM 配置：tile N、split-K / stream-K 扫描，lm_head 单独选配置 | decode FP4 GEMM（495） | 216 | 150（其中 lm_head 60） | 未剖析（decode 960 ms，前向次数多，见 ISSUE-122） | 不用 split-K 时逐位一致；split-K 改变 fp32 累加顺序 | 中：新增 CUTLASS 实例 + 按形状分派 | 字节不变、时间缩短，瞬时带宽压力升高 |
| B | MTP 草稿用缩小的词表（按频率取前 32k） | 12 次草稿 lm_head（89） | 89 | 40–78（视 A 是否先做） | 未剖析 | verify 不变，贪心解码下输出一致；接受长度可能变 | 中：词表子集 + 草稿 lm_head 切片 | 少读 7.6 GB / 调用 |
| C | prefill 全注意力换成 prefill 用的 FMHA（不走 XQA） | `kernel_mha`（56） | 47 | 38 | 248 | 累加顺序不同，非逐位一致；FP8 KV 与否需与现状对齐 | 中：CUTLASS 77 例只有 head_dim 32 / 64 / 128；仓库内 FA4 有 `sm100_hd256_2cta_fmha_forward.py`，在 Thor 上未跑过 | 少读约 2 GB / 调用 |
| D | SwiGLU 融进 gate_up GEMM 的 epilogue，直接输出 FP4 | `silu_mul_merged_to_nvfp4`（47） | 47 | 40 | 160 | silu 用 fp32 累加值而非 bf16 中间值，微小差异 | 中：仿 `cutlass_fp4_gemm_geglu_il_sm100` 改 SiLU，加载时交错 gate / up 权重 | 少读写约 4 GB / 调用 |
| E | `causal_conv1d` 分块 kernel 重写到满带宽 | 36 | 28 | 26 | 98 | 可逐位一致 | 低 | 字节不变 |
| F | GDN 分块链：`bf16_matmul_ab96` 与 `solve_tril` 走 tensor core，`pack_recompute` 并入相邻 kernel，`chunk_h` / `output_o` 提高并行度 | 142 | 78 | 50–65 | 200–250 | tensor core 与 fp32 SIMT 精度不同；`solve_tril` 降精度有风险（`../gdn_wy_thor/`） | 高 | 少量 |
| G | rms_norm 与量化融合 | 量化 + 归一化（67） | 31 | 20 | 80 | 可逐位一致 | 中 | 少读写 |
| H | prefill FP4 GEMM 的 2-SM tile / cluster 扫描 | prefill FP4 GEMM（170） | 未知（上限本身待测） | 0–55 | 0–190 | 逐位一致（同 K 顺序） | 低：与 A 共用扫描 | — |

取舍：

- decode 占 L 的近一半，且 88 % 是一个 kernel 在 4–5 行上读权重；A 一项的预计收益大于 prefill 的 C、D、E 之和，
  而且是 Thor 统一内存下"小 M 读权重达不到带宽"的问题，先做。H 与 A 共用 tile 扫描，一并测。
- prefill 先做 C、E、D：三项合计预计 8 张约 100 ms、32 张约 500 ms，都只改一个 kernel 或一个 epilogue，C 与 D 还
  减少 DRAM 字节，对共置的执行器有利。上下文越长 C 越重要：32 张时全注意力的余量 304 ms 是单个 kernel 最大的。C 的候选是仓库内 FA4 的 head_dim 256 2-CTA 前向，先在 Thor 上测一层（1016 × 约 1500）对 XQA 的耗时与输出差。
- B 收益依赖接受长度，与 A 叠加后剩余收益变小，放在 A 之后，用接受长度与输出一致性判断。
- F 收益可观但工作量与数值风险都最高，G 收益小，暂不做。
- 只提高 GB/s、不减少字节的方法（A、E）在共置时会提高执行器看到的瞬时带宽压力，交付 4 要同时报执行器 tick。

交付 4 的实现顺序：A（含 H 扫描）→ C → E → D → B，每项单独测 kernel、prefill / decode、L 与输出一致性，最后测一次
共置。实现涉及 `csrc/gemm/fp4/`、`csrc/attention/` 与 Qwen3.6 Thor 前端的分派，写入 `plan.md` 第二部分后开始。

## 第 5 阶段：优化实现与对比

### A：decode 小 M 的 FP4 GEMM

1. 为什么：decode 560 ms 里 FP4 GEMM 495 ms，带宽利用 56 %，lm_head 39 %；不知道是哪个 CUTLASS 配置因素限制带宽，
   就无法决定改分派还是写专用 kernel。
2. 测什么：Thor 上每个 decode 形状（M = 4，MTP 与草稿 lm_head 为 M = 1）× 10 个实例的单次耗时（中位数，7 组 × 20 次，
   权重轮换超过 L2）、权重字节、GB/s、与生产实例输出的最大差和逐位相同比例。

   | 结果 | 说明 | 下一步 |
   |---|---|---|
   | 某实例在多数形状上 ≥ 200 GB/s，输出逐位相同 | 配置问题 | 按形状分派该实例，回放测 decode |
   | 只有 split-K 实例更快 | 每 SM 并行度不足（N 方向 tile 太少） | 分派 split-K，报告累加顺序带来的输出差 |
   | 所有实例都 ≤ 180 GB/s | 不是 tile / 调度问题，假设不成立 | ncu 看单 SM 的在途请求与 TMA 发射，考虑专用 GEMV |
3. 已有：本 README 第 2–4 阶段；`csrc/gemm/cutlass_sm100_fp16_sweep.cu` 是同类的 FP16 扫描；CUTLASS 测试里 blockscaled
   1SM 的 N 方向 tile 有 128 / 192 / 256，64 未测。SFA 与 SFB 布局相同，交换 A / B 的实例可直接读生产缓冲。
4. 设置：`gemm_sweep/fp4_sweep.cu`（独立 .so，ctypes 调用，不改生产构建）、`gemm_sweep/gemm_sweep.py`；Thor MAXN，
   GPU 锁内运行，随机 FP4 数据与 [0.5, 2) 的 ue4m3 尺度。
5. 成本与停止：编译约 10 分钟，扫描约 5 分钟；某实例编译不过则从表中去掉并记录原因。

## 文件

| 文件 | 作用 |
|---|---|
| `README.md` | 本说明、结果与结论 |
| `run_ceilings.sh` | Thor 上测带宽与 FP4 / BF16 tensor core 上限 |
| `ceilings.py` | 上限微基准 |
| `run_ncu.sh` | 在回放中对指定调用的一个阶段运行 ncu（可跳过前 SKIP 个 kernel，用于分块 prefill 的后一块），导出 CSV |
| `run_nsys.sh` | 同一配置下的 nsys 捕获，导出 SQLite（耗时来源） |
| `ncu_metrics.txt` | ncu 计数集（9 个，5 遍重放） |
| `ncu_validate.py` | 用已知读写量与计算量的 kernel 校准 ncu 计数 |
| `kernel_table.py` | 按（阶段，kernel 名，grid）合并 nsys 耗时与 ncu 计数，输出每 kernel 的字节、FLOP、算术强度、下限与余量 |
| `gemm_shapes.py` | FP4 GEMM 按权重形状（grid）的字节、带宽与余量，及柱状图 |
| `roofline_plot.py` | 由 `kernel_table.py` 的输出画逐 kernel 的 roofline 图（SVG、PNG） |
| `results/` | 上限、各场景的表与图；`results/raw/` 为 nsys SQLite 与 ncu CSV |
