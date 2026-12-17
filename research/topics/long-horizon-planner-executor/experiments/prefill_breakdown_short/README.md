# ≤ 2k 上下文下规划器 prefill 的 kernel 分解（Jetson Thor）

## 实验说明

1. **为什么做，和主线的关系**：主线问题是"异步下规划器的决策延迟 L 怎样影响任务质量"（`../../tasks_robocerebra.md`）。
   在任务边界内（关思考、上下文 ≤ 2k、短回复），L 的主要部分是 prefill：2k 时 1.12 s，约占整次调用的三分之二
   （`../context_sweep/README.md`，2026-11-19）。按 2 × 27e9 FLOP / token 粗算，prefill 的有效算力在 1k 和 2k 都约
   100 TFLOP/s，与 Thor 整卡 BF16 matmul 的共同上限相同（`THOR_STATUS_SUMMARY.md` `1030` V1）。不知道时间落在哪类
   kernel 上，就无法决定缩短 L 是靠优化 kernel，还是只能减少 token。
2. **指标与判读**：Thor，1 024 与 2 048 token 两个长度，每个长度 3 次不带剖析的 prefill 计时与 3 次 nsys 剖析的 prefill。
   要测的量：每类 kernel（GEMM、线性注意力、全注意力、量化与融合、归一化、逐元素与拷贝、其他）的 GPU 时间与占比；
   kernel 时间之和与 prefill 墙钟之差（GPU 空闲）；GEMM 的有效 TFLOP/s（GEMM FLOP 按 2 × 27e9 × token 数推算）。

   | 结果 | 说明什么 | 下一步 |
   |---|---|---|
   | GEMM 占 prefill 的大部分，且有效 TFLOP/s 明显高于 100 | GEMM 已用上 FP4，慢在其他部分 | 看占比第二的类别 |
   | GEMM 占大部分，有效 TFLOP/s 在 100 左右或更低 | FP4 GEMM 没有跑出高于 BF16 的速度，可能是 kernel 选择或功耗封顶 | 对 GEMM 形状单独测 FP4 与 BF16 的 TFLOP/s，区分两种原因 |
   | 线性注意力或其他非 GEMM 类别占比接近或超过 GEMM | 时间不在矩阵乘上（推翻"prefill 受算力限制"的假设） | 优化对应 kernel |
   | kernel 时间之和明显小于墙钟 | 有 GPU 空闲，时间花在提交或同步上 | 查 prefill 的 CUDA graph 覆盖范围 |

3. **已有工作**：`1110_h7h4bh8` 轮 H4b（`THOR_STATUS_SUMMARY.md`）在 4 079 token 的 monitor prefill 上按 kernel 绑定计时：
   当时线性注意力走逐步递归路径，占 55 %（2 235 ms），fp4 GEMM 是 RTX 5090 的 3.8 倍，整段 55.2 TFLOP/s（推算）。
   之后线性注意力换成分块的 `wy_lt`，整段 prefill 3 994 → 2 294 ms，没有再分解过。本次不同：`wy_lt`、prefill graph 开、
   ≤ 2k、用 nsys 读 kernel 的 GPU 时间而不是同步计时。
4. **设置**：变量为上下文长度（1 024、2 048）。固定量沿用 `../context_sweep/run_thor.sh` 的 2026-11-19 短上下文配置：
   `FLASHRT_QWEN36_THOR_LIN_PREFILL=parent`、`FLASHRT_QWEN36_TQ_PREFILL_GDN_BACKEND=wy_lt`、
   `FLASHRT_QWEN36_TQ_PREFILL_GRAPH=1`、长上下文路径与 FP8 MTP 头（`../context_sweep/context_sweep.py`）；
   提示词为该脚本的合成机器人日志。prefill 的定义同 `context_sweep.py`：`prefill_long_ctx_nvfp4_agent` 一次调用的墙钟，
   含 MTP 提示尾的 prefill。剖析用 `nsys profile --cuda-graph-trace=node`，只截取计时区间。每个长度一个进程，
   在共用 GPU 锁下运行。对照：不带剖析的 prefill 应与 `out_short` 的 0.54 / 1.12 s 一致。
5. **代价与停止条件**：约 15 分钟，占用共用的 Thor（经 GPU 锁）。遇到以下情况停下报告：nsys 无法在用户权限下追踪
   graph 内的 kernel；不带剖析的 prefill 与 `out_short` 相差超过 20 %（配置不一致）。
6. **结果**（2026-12-02，Thor 仓库 commit `992506bb`，GPU 空闲，经 GPU 锁运行；`thor_1202/`）：

   | | 1 024 token | 2 048 token |
   |---|---|---|
   | prefill，不剖析（3 次中位） | 568 ms | 1 150 ms |
   | prefill，剖析（3 次中位） | 581 ms | 1 173 ms |
   | 每次 prefill 的 kernel 数 / GPU 忙碌时间 | 1 639 / 579 ms | 1 639 / 1 170 ms |
   | FP4 GEMM（cutlass） | 169 ms，29 % | 306 ms，26 % |
   | 线性注意力（48 层） | 167 ms，29 % | 340 ms，29 % |
   | MLP 激活与量化 | 101 ms，17 % | 203 ms，17 % |
   | 全注意力（16 层 + MTP） | 68 ms，12 % | 163 ms，14 % |
   | 归一化 | 26 ms，4 % | 56 ms，5 % |
   | BF16 自写矩阵乘 / cuBLAS | 22 / 15 ms | 42 / 37 ms |
   | 逐元素与拷贝 | 11 ms，2 % | 23 ms，2 % |
   | FP4 GEMM 有效算力（推算） | 约 330 TFLOP/s | 约 360 TFLOP/s |

   - 不剖析的 prefill 与 `out_short`（0.54 / 1.12 s）相差 3–5 %，配置一致；剖析只多 2 %。
   - GPU 忙碌时间与墙钟相差不到 1 %：prefill 内没有 GPU 空闲，提交开销不是问题。
   - 判读：对应第 1 行与第 3 行。FP4 GEMM 的有效算力约 330–360 TFLOP/s（按全部 27e9 参数都在这些 GEMM 中推算，是上界），
     明显高于 100 TFLOP/s；整段约 96 TFLOP/s 与 BF16 整卡上限相近只是巧合，"prefill 受算力或功耗封顶"的假设不成立。
     约 70 % 的时间在 GEMM 以外：线性注意力 29 %、MLP 激活与量化 17 %、全注意力 12–14 %。
   - 全注意力只有 17 次调用（`kernel_mha`），长度翻倍时从 55 ms 增加到 136 ms（2.5 倍），是唯一明显超线性增长的类别。
   - 余量（推算）：即使 GEMM 以外的时间减半，2k 的 prefill 约 0.73 s；按 L ≈ 0.15 s + prefill + 约 0.4 s decode，要在 2k 时进 1 s，
     prefill 需约 0.45 s，GEMM 以外的部分要从约 0.84 s 降到约 0.14 s。1k 时（prefill 0.57 s）更接近。
   - 置信度：kernel 时间与占比为实测，可信；分类按 kernel 名字归组（`categorize.py`），个别融合 kernel 的归属有主观成分；
     TFLOP/s 为推算。
   - 去向：本 README；未解释的 `kernel_mha` 超线性增长与 MLP 激活 kernel 的效率待查，记入 `issues.md` 前先在 RTX 5090 上对照。

## 文件

| 文件 | 内容 |
|---|---|
| `prefill_kernel_breakdown.py` | 一个长度：热身、3 次不剖析的 prefill 计时、3 次在 `cudaProfilerStart/Stop` 之间的 prefill |
| `run_thor.sh` | 每个长度一个进程，在 GPU 锁下用 nsys 运行，并导出 kernel 汇总 |
| `categorize.py` | 读 nsys 的逐次 kernel 记录（`*_cuda_gpu_trace.csv`），按类别汇总并与墙钟对照 |
| `thor_1202/` | 2026-12-02 Thor 运行：状态与运行日志、每个长度的计时 JSON、nsys kernel 汇总与逐次记录 CSV（各约 6 MB）、`categorize_out.txt`；`.nsys-rep` 留在 Thor 的 `~/thor_val/runs/1202_prefill_breakdown/out/` |
