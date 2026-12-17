# 边界长度下 prefill 的时间去向，以及让边界上下文变长的途径

## 立项

1. **为什么做，和主线的关系。** 主线的第三个目标是让规划器的上下文尽量长。现有边界（模拟指令滞后 p99 ≤ 最短
   子任务 3.2 s 的最大长度）共置时约 1.8k token（11 张最近帧），单独运行约 2.1k（13 张）
   （`../robocerebra_replay/` 第十二轮，`colocation_chain_slides.html` 第 5 页）。L 的大头是 prefill（约 70 %）。
   要让边界变长，必须先知道边界长度下 prefill 的时间花在计算、访存搬运还是重复工作上，以及共置时哪一类被执行器
   拖慢。通用的 kernel 优化在对比实验各组之间是共享的，不作为本项的手段；本项只找由调用方式和共置带来的、系统层
   可以去掉的部分。
2. **已有数据给出的起点（离线，2026-12-16）。**
   - 规划器单独运行、8 张最近帧（prefill 1016 token）：581 ms，DRAM 读写 66 GB（约 65 MB / token；权重约 14 GB，
     其余约 50 GB 是 kernel 之间的中间结果），FP4 算力 50 TFLOP。访存下限约 266 ms，算力下限约 138 ms：prefill 主要
     受访存限制。按类别：FP4 GEMM 29 %（算力，已近上限），线性注意力 28 %、MLP 激活与量化 17 %、全注意力 12 %、
     norm 等 13 %（均受访存限制）。32 张时（4004 token）DRAM 234 GB，全注意力从 69 涨到 410 ms
     （`../planner_roofline_thor/results/table_prefill_n{8,32}.json`）。
   - 重复计算：共置 green8、8 张时，每次调用 9 张图（8 张最近帧 + 1 张记忆帧）里只有 3 张是新的（ViT 缓存未命中
     的张数），其余因为窗口滑动、位置改变而整段重算；prefill 1024 token 中复用的只有 418 token 的前缀
     （`~/thor_val/rcr/out/gate1/.../coloc_mps_prio_green8/planner.jsonl`）。12 张时约 75 % 的最近帧 token 是重算。
3. **测量量与预先写好的判读。** 12 张最近帧（边界附近），规划器单独 vs 共置（green8）：每次调用的 prefill 墙钟、
   按 kernel 类别的时间（nsys，回放第 60–80 s 内的调用平均），共置 / 单独的比值；每次调用新帧数、prefill token 数。

   | 结果 | 说明什么 | 下一步 |
   |---|---|---|
   | 共置时受访存限制的类别（线性注意力、MLP 激活、norm）慢得多，FP4 GEMM 几乎不变 | 共置的代价来自 DRAM 带宽争用，减少 prefill 的访存量同时减少对执行器的干扰 | 去掉重复计算（访存与计算同比例下降）是首选；量化其对边界和执行器 tick 的预期收益 |
   | 各类别按相同比例变慢 | 共置代价来自 SM 共享而不是带宽 | 重复计算仍是首选，访存方向不再单列 |
   | 全注意力在 12 张时已占显著比例 | 去掉重复计算后，随上下文增长的部分以全注意力为主 | 估算只追加窗口下全注意力随上下文的增长，给出新的边界 |
4. **已有工作。** `../planner_roofline_thor/`（单独运行的 roofline，8 / 32 张）；`../planner_kernel_lengths/`；
   `../coloc_profile/`（同样的 nsys 窗口方法，看的是执行器）；`../../notes/kv_reuse_streaming_survey.md`
   （跨调用复用：只追加窗口是混合模型上唯一精确的做法）。
5. **设置。** `robocerebra_replay/run_grid.sh`，Memory_Exploration_case1，grid1209dec 环境，`RCR_N_RECENT=12`，
   `RCR_PROFILE_WINDOW=60:80`；臂 planner_alone、coloc_mps_prio_green8。时钟固定（ISSUE-129），每格的
   `state.log` 记录时钟。nsys 导出 sqlite 后用 `../robocerebra_replay/stage_breakdown.py` 按类别汇总。
6. **代价与停止。** 2 格，约 20 分钟。
7. **结果。** （待填）
